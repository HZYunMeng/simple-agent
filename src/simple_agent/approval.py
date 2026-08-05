"""Human approval primitives for tools that change external state."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """A normalized operation shown to a human before execution."""

    tool_name: str
    arguments: Mapping[str, Any]
    summary: str
    fingerprint: str


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """The human's decision for one exact tool call."""

    approved: bool
    reason: str | None = None


class Approver(Protocol):
    """Interface shared by terminal, GUI, API, and test approval handlers."""

    def approve(self, approval_request: ApprovalRequest) -> ApprovalDecision:
        """Ask whether one operation may execute."""
        ...


@dataclass(frozen=True, slots=True)
class ApprovalPolicy:
    """Decide which tools need approval and create bounded summaries."""

    required_tools: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                # Creation is configured to run automatically in this example.
                "apply_patch",
                "replace_file",
                "delete_file",
                "run_shell",
            }
        )
    )
    preview_characters: int = 600

    def requires_approval(self, tool_name: str) -> bool:
        return tool_name in self.required_tools

    def build_request(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> ApprovalRequest:
        """Build a stable fingerprint and a concise human-readable summary."""
        canonical = json.dumps(
            {"tool": tool_name, "arguments": arguments},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        summary = self._summarize(tool_name, arguments)
        return ApprovalRequest(tool_name, dict(arguments), summary, fingerprint)

    def _summarize(self, tool_name: str, arguments: Mapping[str, Any]) -> str:
        path = str(arguments.get("path", "<missing>"))
        if tool_name == "create_directory":
            return f"Operation: Create directory\nPath: {path}"

        if tool_name == "create_file":
            content = str(arguments.get("content", ""))
            size = len(content.encode("utf-8"))
            return (
                f"Operation: Create file\nPath: {path}\nSize: {size} bytes\n\n"
                f"Content preview:\n{self._preview(content)}"
            )

        if tool_name == "apply_patch":
            old_text = str(arguments.get("old_text", ""))
            new_text = str(arguments.get("new_text", ""))
            occurrences = arguments.get("expected_occurrences", "<missing>")
            return (
                f"Operation: Modify file\nPath: {path}\n"
                f"Expected replacements: {occurrences}\n\n"
                f"Old text preview:\n{self._preview(old_text)}\n\n"
                f"New text preview:\n{self._preview(new_text)}"
            )

        if tool_name == "replace_file":
            content = str(arguments.get("content", ""))
            size = len(content.encode("utf-8"))
            return (
                f"Operation: Replace file contents\nPath: {path}\n"
                f"New size: {size} bytes\n\n"
                f"Content preview:\n{self._preview(content)}"
            )

        if tool_name == "delete_file":
            return f"Operation: Delete file\nPath: {path}"

        if tool_name == "run_shell":
            program = str(arguments.get("program", "<missing>"))
            command_arguments = arguments.get("arguments", [])
            working_directory = str(arguments.get("working_directory", "."))
            timeout = arguments.get("timeout_seconds", "<missing>")
            rendered_arguments = json.dumps(command_arguments, ensure_ascii=False)
            return (
                f"Operation: Run command\nProgram: {program}\n"
                f"Arguments: {self._preview(rendered_arguments)}\n"
                f"Working directory: {working_directory}\nTimeout: {timeout} seconds\n\n"
                "Warning: approved commands may execute workspace code."
            )

        return f"Operation: Run {tool_name}\nArguments: {self._preview(str(arguments))}"

    def _preview(self, text: str) -> str:
        if len(text) <= self.preview_characters:
            return text
        omitted = len(text) - self.preview_characters
        return f"{text[:self.preview_characters]}\n... ({omitted} characters omitted)"


class TerminalApprover:
    """Ask for one-time approval in an interactive terminal."""

    def __init__(
        self,
        *,
        input_function: Callable[[str], str] = input,
        output_function: Callable[[str], None] = print,
    ) -> None:
        self._input = input_function
        self._output = output_function

    def approve(self, approval_request: ApprovalRequest) -> ApprovalDecision:
        self._output("\nApproval required")
        self._output(approval_request.summary)
        try:
            answer = self._input("Allow this operation? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            self._output("")
            return ApprovalDecision(False, "Approval input was interrupted.")

        if answer in {"y", "yes"}:
            return ApprovalDecision(True)
        return ApprovalDecision(False, "The user denied this operation.")
