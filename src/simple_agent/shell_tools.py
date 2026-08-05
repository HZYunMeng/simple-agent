"""Approval-gated command execution confined to an Agent workspace."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

from .tool_registry import ToolRegistry
from .workspace_tools import WorkspaceSecurityError, WorkspaceTools


class ShellSecurityError(PermissionError):
    """Raised when a command violates the restricted Shell policy."""


class ShellTools:
    """Run allow-listed developer commands without invoking a command shell.

    `subprocess.run` receives an argument list with `shell=False`, so operators
    such as `&&`, pipes, redirects, and command substitution are never parsed.
    Approval is still mandatory because allowed commands can execute project
    code and therefore may have side effects.
    """

    _ALLOWED_PROGRAMS = {"python", "git", "pytest", "ruff", "mypy"}
    _ALLOWED_PYTHON_MODULES = {"unittest", "compileall", "py_compile", "pytest"}
    _READ_ONLY_GIT_COMMANDS = {"status", "diff", "log", "show"}
    _SHELL_TOKENS = {"&&", "||", "|", ">", ">>", "<", ";"}

    def __init__(
        self,
        workspace: WorkspaceTools,
        *,
        max_timeout_seconds: int = 120,
        max_output_characters: int = 20_000,
    ) -> None:
        self.workspace = workspace
        self.max_timeout_seconds = max_timeout_seconds
        self.max_output_characters = max_output_characters
        if max_timeout_seconds < 1 or max_output_characters < 1:
            raise ValueError("Shell limits must be positive integers.")

    def run_shell(
        self,
        program: str,
        arguments: list[str],
        working_directory: str = ".",
        timeout_seconds: int = 60,
    ) -> dict[str, Any]:
        """Run one approved command using an executable and literal arguments."""
        normalized_program = program.strip().lower()
        if normalized_program not in self._ALLOWED_PROGRAMS:
            allowed = ", ".join(sorted(self._ALLOWED_PROGRAMS))
            raise ShellSecurityError(
                f"Program {program!r} is not allowed. Allowed programs: {allowed}."
            )
        if Path(program).name != program or "/" in program or "\\" in program:
            raise ShellSecurityError("Program must be an allow-listed name, not a path.")
        if timeout_seconds < 1 or timeout_seconds > self.max_timeout_seconds:
            raise ValueError(
                f"timeout_seconds must be between 1 and {self.max_timeout_seconds}."
            )
        if not all(isinstance(item, str) for item in arguments):
            raise ValueError("Every command argument must be a string.")

        cwd = self.workspace.resolve_path(working_directory, allow_root=True)
        if not cwd.exists() or not cwd.is_dir():
            raise NotADirectoryError(
                f"Working directory does not exist: {working_directory}"
            )

        self._validate_arguments(normalized_program, arguments)
        executable = shutil.which(normalized_program)
        if executable is None:
            raise FileNotFoundError(f"Allowed program is not installed: {program}")

        command = [executable, *arguments]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        child_environment = self._sanitized_environment()
        try:
            completed = subprocess.run(
                command,
                cwd=cwd,
                env=child_environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                shell=False,
                creationflags=creation_flags,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return {
                "program": normalized_program,
                "arguments": arguments,
                "working_directory": self.workspace.display_path(cwd),
                "exit_code": None,
                "timed_out": True,
                "stdout": self._truncate(self._decode_timeout_output(exc.stdout)),
                "stderr": self._truncate(self._decode_timeout_output(exc.stderr)),
            }

        return {
            "program": normalized_program,
            "arguments": arguments,
            "working_directory": self.workspace.display_path(cwd),
            "exit_code": completed.returncode,
            "timed_out": False,
            "stdout": self._truncate(completed.stdout),
            "stderr": self._truncate(completed.stderr),
        }

    def register(self, registry: ToolRegistry) -> None:
        registry.register(
            name="run_shell",
            description=(
                "Run an approval-gated developer command in the workspace without "
                "shell parsing. Programs are restricted to python, git, pytest, "
                "ruff, and mypy; dangerous Python and Git modes are blocked."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "program": {
                        "type": "string",
                        "enum": sorted(self._ALLOWED_PROGRAMS),
                    },
                    "arguments": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "working_directory": {"type": "string"},
                    "timeout_seconds": {"type": "integer"},
                },
                "required": [
                    "program",
                    "arguments",
                    "working_directory",
                    "timeout_seconds",
                ],
                "additionalProperties": False,
            },
            handler=self.run_shell,
            preflight=self.validate_run_shell,
        )

    def validate_run_shell(
        self,
        program: str,
        arguments: list[str],
        working_directory: str = ".",
        timeout_seconds: int = 60,
    ) -> None:
        """Validate command policy and paths without starting a process."""
        normalized_program = program.strip().lower()
        if normalized_program not in self._ALLOWED_PROGRAMS:
            allowed = ", ".join(sorted(self._ALLOWED_PROGRAMS))
            raise ShellSecurityError(
                f"Program {program!r} is not allowed. Allowed programs: {allowed}."
            )
        if Path(program).name != program or "/" in program or "\\" in program:
            raise ShellSecurityError("Program must be an allow-listed name, not a path.")
        if timeout_seconds < 1 or timeout_seconds > self.max_timeout_seconds:
            raise ValueError(
                f"timeout_seconds must be between 1 and {self.max_timeout_seconds}."
            )
        if not all(isinstance(item, str) for item in arguments):
            raise ValueError("Every command argument must be a string.")
        cwd = self.workspace.resolve_path(working_directory, allow_root=True)
        if not cwd.exists() or not cwd.is_dir():
            raise NotADirectoryError(
                f"Working directory does not exist: {working_directory}"
            )
        self._validate_arguments(normalized_program, arguments)

    def _validate_arguments(self, program: str, arguments: Sequence[str]) -> None:
        for argument in arguments:
            if argument in self._SHELL_TOKENS or "\n" in argument or "\r" in argument:
                raise ShellSecurityError("Shell operators and newlines are not allowed.")
            if Path(argument).is_absolute():
                raise WorkspaceSecurityError("Absolute path arguments are not allowed.")
            if ".." in Path(argument).parts:
                raise WorkspaceSecurityError("Path arguments cannot escape the workspace.")

        if program == "python":
            self._validate_python(arguments)
        elif program == "git":
            self._validate_git(arguments)

    def _validate_python(self, arguments: Sequence[str]) -> None:
        if not arguments:
            raise ShellSecurityError("Interactive Python is not allowed.")
        if arguments[0] in {"-c", "-", "-i"}:
            raise ShellSecurityError("Interactive Python and python -c are not allowed.")
        if arguments[0] == "-m":
            if len(arguments) < 2 or arguments[1] not in self._ALLOWED_PYTHON_MODULES:
                allowed = ", ".join(sorted(self._ALLOWED_PYTHON_MODULES))
                raise ShellSecurityError(f"Allowed Python modules: {allowed}.")
            return
        if arguments[0].startswith("-"):
            raise ShellSecurityError("Unsupported Python interpreter option.")

        script = self.workspace.resolve_path(arguments[0])
        if script.suffix.lower() != ".py":
            raise ShellSecurityError("Python may only run a workspace .py file.")
        if not script.is_file():
            raise FileNotFoundError(f"Python script does not exist: {arguments[0]}")

    def _validate_git(self, arguments: Sequence[str]) -> None:
        if not arguments or arguments[0] not in self._READ_ONLY_GIT_COMMANDS:
            allowed = ", ".join(sorted(self._READ_ONLY_GIT_COMMANDS))
            raise ShellSecurityError(f"Allowed read-only Git commands: {allowed}.")
        forbidden_prefixes = ("--output", "--ext-diff", "--no-index")
        if any(item.startswith(forbidden_prefixes) for item in arguments[1:]):
            raise ShellSecurityError("This Git option is not allowed.")

    def _truncate(self, text: str) -> str:
        if len(text) <= self.max_output_characters:
            return text
        omitted = len(text) - self.max_output_characters
        return f"{text[:self.max_output_characters]}\n... ({omitted} characters omitted)"

    @staticmethod
    def _sanitized_environment() -> dict[str, str]:
        sensitive_markers = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
        environment = {
            name: value
            for name, value in os.environ.items()
            if not any(marker in name.upper() for marker in sensitive_markers)
        }
        environment.pop("GIT_EXTERNAL_DIFF", None)
        environment.pop("GIT_DIFF_OPTS", None)
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)
        environment.pop("PYTHONSTARTUP", None)
        environment["PYTHONNOUSERSITE"] = "1"
        return environment

    @staticmethod
    def _decode_timeout_output(value: str | bytes | None) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value
