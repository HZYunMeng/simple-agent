"""Restricted filesystem tools for creating and checking generated code."""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import os
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from .tool_registry import ToolRegistry


class WorkspaceSecurityError(PermissionError):
    """Raised when a requested path violates the workspace policy."""


class WorkspaceTools:
    """File tools confined to one human-selected directory.

    The root is trusted configuration, while every path supplied by the model is
    treated as untrusted.  Model paths must be relative and remain under `root`
    after normalization.  Existing files are never overwritten by this class.
    """

    _SENSITIVE_NAMES = {
        ".env",
        ".git",
        ".ssh",
        ".aws",
        ".azure",
        "credentials",
        "credentials.json",
        "id_rsa",
        "id_ed25519",
    }
    _SENSITIVE_SUFFIXES = {".key", ".pem", ".p12", ".pfx"}

    def __init__(
        self,
        root: str | Path,
        *,
        max_file_bytes: int = 100_000,
        max_entries: int = 200,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.max_file_bytes = max_file_bytes
        self.max_entries = max_entries
        # Maps a resolved file path to the SHA-256 digest observed by read_file.
        # apply_patch uses this as a lightweight stale-read guard.
        self._read_versions: dict[Path, str] = {}

        if not self.root.exists():
            raise ValueError(f"AGENT_WORKSPACE does not exist: {self.root}")
        if not self.root.is_dir():
            raise ValueError(f"AGENT_WORKSPACE is not a directory: {self.root}")
        if max_file_bytes < 1 or max_entries < 1:
            raise ValueError("Workspace limits must be positive integers.")

    @classmethod
    def from_environment(cls) -> WorkspaceTools:
        """Create tools from `AGENT_WORKSPACE`, defaulting to the current folder."""
        return cls(os.getenv("AGENT_WORKSPACE") or Path.cwd())

    def resolve_path(self, relative_path: str, *, allow_root: bool = False) -> Path:
        """Resolve a model path and prove that it remains inside the workspace."""
        if not relative_path.strip():
            if allow_root:
                return self.root
            raise ValueError("Path cannot be empty.")

        requested = Path(relative_path)
        if requested.is_absolute():
            raise WorkspaceSecurityError("Absolute paths are not allowed.")

        target = (self.root / requested).resolve()
        if not target.is_relative_to(self.root):
            raise WorkspaceSecurityError("Path escapes the allowed workspace.")
        if target == self.root and not allow_root:
            raise WorkspaceSecurityError("This operation cannot target the workspace root.")

        relative_parts = target.relative_to(self.root).parts
        for part in relative_parts:
            lowered = part.lower()
            if lowered in self._SENSITIVE_NAMES or Path(lowered).suffix in self._SENSITIVE_SUFFIXES:
                raise WorkspaceSecurityError(f"Sensitive path is not accessible: {part}")
        return target

    def list_directory(self, path: str = ".") -> dict[str, Any]:
        """List one directory without recursively exposing the whole workspace."""
        target = self.resolve_path(path, allow_root=True)
        if not target.exists():
            raise FileNotFoundError(f"Directory does not exist: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        entries: list[dict[str, Any]] = []
        truncated = False
        for child in sorted(target.iterdir(), key=lambda item: item.name.lower()):
            try:
                self.resolve_path(str(child.relative_to(self.root)), allow_root=True)
            except WorkspaceSecurityError:
                continue
            if len(entries) >= self.max_entries:
                truncated = True
                break
            entries.append(
                {
                    "name": child.name,
                    "type": "directory" if child.is_dir() else "file",
                    "size_bytes": child.stat().st_size if child.is_file() else None,
                }
            )
        return {
            "path": self._display_path(target),
            "entries": entries,
            "truncated": truncated,
        }

    def create_directory(self, path: str) -> dict[str, Any]:
        """Create one directory tree, but never treat an existing path as success."""
        target = self.resolve_path(path)
        if target.exists():
            raise FileExistsError(f"Path already exists: {path}")
        target.mkdir(parents=True, exist_ok=False)
        return {"path": self._display_path(target), "created": True}

    def create_file(self, path: str, content: str) -> dict[str, Any]:
        """Create a UTF-8 text file without overwriting or creating parent folders."""
        self.validate_create_file(path, content)
        target = self.resolve_path(path)
        encoded = content.encode("utf-8")

        # Mode "x" is atomic create-only behavior: it still refuses to overwrite
        # if another process creates the file after the existence check above.
        with target.open("x", encoding="utf-8", newline="") as file:
            file.write(content)
        return {
            "path": self._display_path(target),
            "bytes_written": len(encoded),
            "created": True,
        }

    def validate_create_file(self, path: str, content: str) -> None:
        """Validate a file creation request without changing the filesystem."""
        target = self.resolve_path(path)
        encoded = content.encode("utf-8")
        if len(encoded) > self.max_file_bytes:
            raise ValueError(
                f"File is too large: {len(encoded)} bytes; limit is {self.max_file_bytes}."
            )
        if target.exists():
            raise FileExistsError(
                f"File already exists: {path}. Use read_file then replace_file "
                "for a complete rewrite, or apply_patch for a local edit."
            )
        if not target.parent.exists():
            raise FileNotFoundError(
                f"Parent directory does not exist: {target.parent.relative_to(self.root)}"
            )
        if not target.parent.is_dir():
            raise NotADirectoryError(f"Parent path is not a directory: {path}")

    def read_file(self, path: str) -> dict[str, Any]:
        """Read a bounded UTF-8 text file for verification or code understanding."""
        target = self.resolve_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File does not exist: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Not a file: {path}")
        size = target.stat().st_size
        if size > self.max_file_bytes:
            raise ValueError(
                f"File is too large: {size} bytes; limit is {self.max_file_bytes}."
            )
        try:
            # newline="" preserves the file's existing line endings so a later
            # patch does not silently convert an untouched CRLF file to LF.
            with target.open("r", encoding="utf-8", newline="") as file:
                content = file.read()
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8 text: {path}") from exc
        self._read_versions[target] = self._digest(content)
        return {
            "path": self._display_path(target),
            "content": content,
            "size_bytes": size,
        }

    def apply_patch(
        self,
        path: str,
        old_text: str,
        new_text: str,
        expected_occurrences: int = 1,
    ) -> dict[str, Any]:
        """Replace exact text in a previously read file using an atomic write.

        This intentionally supports one conservative patch operation rather than
        arbitrary full-file overwrite.  Exact occurrence checks make ambiguous
        edits fail closed, prompting the Agent to read more context and retry.
        """
        target, current, updated, actual_occurrences = self.validate_apply_patch(
            path,
            old_text,
            new_text,
            expected_occurrences,
        )
        encoded = updated.encode("utf-8")

        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{self._display_path(target)}",
                tofile=f"b/{self._display_path(target)}",
            )
        )

        self._atomic_write_text(target, updated)

        # Require a fresh read before any subsequent patch to this file.
        self._read_versions.pop(target, None)
        return {
            "path": self._display_path(target),
            "replacements": actual_occurrences,
            "bytes_before": len(current.encode("utf-8")),
            "bytes_after": len(encoded),
            "diff": diff,
        }

    def validate_apply_patch(
        self,
        path: str,
        old_text: str,
        new_text: str,
        expected_occurrences: int = 1,
    ) -> tuple[Path, str, str, int]:
        """Validate and calculate a patch without writing it."""
        if expected_occurrences < 1:
            raise ValueError("expected_occurrences must be at least 1.")
        target, current = self._load_freshly_read_file(path, action="modified")

        # Empty old_text normally matches between every character and is too
        # ambiguous for replacement.  The one useful safe exception is a file
        # that was read and is itself empty: inserting its initial content is an
        # exact, unambiguous edit and avoids delete-and-recreate behavior.
        if not old_text:
            if current or expected_occurrences != 1:
                raise ValueError(
                    "old_text can be empty only when the current file is empty "
                    "and expected_occurrences is 1."
                )
            actual_occurrences = 1
            updated = new_text
        else:
            actual_occurrences = current.count(old_text)
            updated = current.replace(old_text, new_text, expected_occurrences)

        if actual_occurrences != expected_occurrences:
            raise ValueError(
                f"Expected {expected_occurrences} occurrence(s) of old_text, "
                f"but found {actual_occurrences}."
            )

        encoded = updated.encode("utf-8")
        if len(encoded) > self.max_file_bytes:
            raise ValueError(
                f"Patched file is too large: {len(encoded)} bytes; "
                f"limit is {self.max_file_bytes}."
            )
        return target, current, updated, actual_occurrences

    def replace_file(self, path: str, content: str) -> dict[str, Any]:
        """Replace all content of a freshly read file without deleting it first."""
        target, current = self.validate_replace_file(path, content)
        encoded = content.encode("utf-8")

        diff = "".join(
            difflib.unified_diff(
                current.splitlines(keepends=True),
                content.splitlines(keepends=True),
                fromfile=f"a/{self._display_path(target)}",
                tofile=f"b/{self._display_path(target)}",
            )
        )
        self._atomic_write_text(target, content)
        self._read_versions.pop(target, None)
        return {
            "path": self._display_path(target),
            "bytes_before": len(current.encode("utf-8")),
            "bytes_after": len(encoded),
            "replaced": True,
            "diff": diff,
        }

    def validate_replace_file(self, path: str, content: str) -> tuple[Path, str]:
        """Validate full replacement without writing, for approval preflight."""
        target, current = self._load_freshly_read_file(path, action="replaced")
        encoded = content.encode("utf-8")
        if len(encoded) > self.max_file_bytes:
            raise ValueError(
                f"Replacement is too large: {len(encoded)} bytes; "
                f"limit is {self.max_file_bytes}."
            )
        return target, current

    def delete_file(self, path: str) -> dict[str, Any]:
        """Delete one unchanged file that was explicitly read beforehand."""
        if self._path_contains_symlink(path):
            raise WorkspaceSecurityError(
                "Symbolic links and paths through symbolic links cannot be deleted."
            )
        target = self.resolve_path(path)
        if target not in self._read_versions:
            raise WorkspaceSecurityError(
                "File must be read with read_file before it can be deleted."
            )
        if not target.exists():
            raise FileNotFoundError(f"File does not exist: {path}")
        if not target.is_file():
            raise IsADirectoryError("delete_file cannot delete directories.")
        try:
            with target.open("r", encoding="utf-8", newline="") as file:
                current = file.read()
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8 text: {path}") from exc
        if self._digest(current) != self._read_versions[target]:
            self._read_versions.pop(target, None)
            raise RuntimeError(
                "File changed after read_file; read it again before deleting it."
            )

        size = target.stat().st_size
        target.unlink()
        self._read_versions.pop(target, None)
        return {
            "path": self._display_path(target),
            "deleted": True,
            "bytes_deleted": size,
        }

    def check_syntax(self, path: str) -> dict[str, Any]:
        """Check supported source/config formats without executing their contents."""
        target = self.resolve_path(path)
        file_data = self.read_file(path)
        content = file_data["content"]
        suffix = target.suffix.lower()

        try:
            if suffix == ".py":
                ast.parse(content, filename=str(target))
                language = "python"
            elif suffix == ".json":
                json.loads(content)
                language = "json"
            elif suffix == ".toml":
                tomllib.loads(content)
                language = "toml"
            else:
                raise ValueError(
                    "Syntax checking currently supports .py, .json, and .toml files."
                )
        except (SyntaxError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
            return {
                "path": self._display_path(target),
                "valid": False,
                "error": type(exc).__name__,
                "message": str(exc),
            }
        return {
            "path": self._display_path(target),
            "valid": True,
            "language": language,
        }

    def register(self, registry: ToolRegistry) -> None:
        """Expose all restricted workspace operations to an Agent registry."""
        registry.register(
            name="list_directory",
            description="List files and folders in one workspace directory.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative directory path; use . for root.",
                    }
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=self.list_directory,
        )
        registry.register(
            name="create_directory",
            description="Create a new directory inside the workspace.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=self.create_directory,
        )
        registry.register(
            name="create_file",
            description=(
                "Create a new UTF-8 text file. Never overwrites an existing file; "
                "create its parent directory first when needed."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=self.create_file,
            preflight=self.validate_create_file,
        )
        registry.register(
            name="read_file",
            description="Read a UTF-8 text file inside the workspace.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=self.read_file,
        )
        registry.register(
            name="apply_patch",
            description=(
                "Replace exact text in an existing workspace file. You must call "
                "read_file on the file first. The edit fails if the old text is "
                "ambiguous or the file changed since it was read."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                    "expected_occurrences": {"type": "integer", "minimum": 1},
                },
                "required": [
                    "path",
                    "old_text",
                    "new_text",
                    "expected_occurrences",
                ],
                "additionalProperties": False,
            },
            handler=self.apply_patch,
            preflight=self.validate_apply_patch,
        )
        registry.register(
            name="replace_file",
            description=(
                "Replace the complete contents of an existing UTF-8 workspace file. "
                "Use this when the user asks to write or rewrite a whole file. You "
                "must call read_file immediately before this tool."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=self.replace_file,
            preflight=self.validate_replace_file,
        )
        registry.register(
            name="check_syntax",
            description="Check syntax of a .py, .json, or .toml workspace file.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=self.check_syntax,
        )
        registry.register(
            name="delete_file",
            description=(
                "Delete one workspace text file after reading it. Directories, "
                "sensitive paths, stale files, and symbolic links are rejected."
            ),
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=self.delete_file,
        )

    def _display_path(self, path: Path) -> str:
        relative = path.relative_to(self.root)
        return "." if relative == Path(".") else relative.as_posix()

    def display_path(self, path: Path) -> str:
        """Return a resolved workspace path in safe, user-facing relative form."""
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise WorkspaceSecurityError("Path is outside the allowed workspace.")
        return self._display_path(resolved)

    @staticmethod
    def _digest(content: str) -> str:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _path_contains_symlink(self, relative_path: str) -> bool:
        """Inspect the unresolved path chain before resolve() follows links."""
        requested = Path(relative_path)
        if requested.is_absolute():
            raise WorkspaceSecurityError("Absolute paths are not allowed.")
        current = self.root
        for part in requested.parts:
            if part in {"", "."}:
                continue
            current = current / part
            if current.is_symlink():
                return True
        return False

    def _load_freshly_read_file(
        self,
        path: str,
        *,
        action: str,
    ) -> tuple[Path, str]:
        target = self.resolve_path(path)
        if target not in self._read_versions:
            raise WorkspaceSecurityError(
                f"File must be read with read_file before it can be {action}."
            )
        if not target.exists():
            raise FileNotFoundError(f"File does not exist: {path}")
        if not target.is_file():
            raise IsADirectoryError(f"Not a file: {path}")
        if target.stat().st_size > self.max_file_bytes:
            raise ValueError(f"File is too large; limit is {self.max_file_bytes} bytes.")
        try:
            with target.open("r", encoding="utf-8", newline="") as file:
                current = file.read()
        except UnicodeDecodeError as exc:
            raise ValueError(f"File is not valid UTF-8 text: {path}") from exc
        if self._digest(current) != self._read_versions[target]:
            self._read_versions.pop(target, None)
            raise RuntimeError(
                f"File changed after read_file; read it again before it can be {action}."
            )
        return target, current

    @staticmethod
    def _atomic_write_text(target: Path, content: str) -> None:
        temporary_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                newline="",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary.write(content)
                temporary.flush()
                os.fsync(temporary.fileno())
                temporary_name = temporary.name
            os.replace(temporary_name, target)
            temporary_name = None
        finally:
            if temporary_name is not None:
                Path(temporary_name).unlink(missing_ok=True)
