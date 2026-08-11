"""The control loop that turns a language model into a tool-using Agent."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .approval import ApprovalPolicy, Approver
from .conversation import Conversation
from .model_client import ModelClient
from .tool_registry import ToolRegistry


class AgentMaxStepsError(RuntimeError):
    """Raised when the model never reaches a final answer within the safety cap."""


@dataclass(slots=True)
class AgentLoop:
    """Coordinate model decisions, tool execution, and conversation state.

    One step means one model response.  Multiple tools requested in that response
    are all executed before the next step, preserving the ordering expected by
    Chat Completions APIs.
    """

    model: ModelClient
    tools: ToolRegistry
    system_prompt: str = (
        "You are a helpful assistant. Use the available tools when needed. "
        "Use tool results to answer the user's request accurately."
    )
    max_steps: int = 20
    approver: Approver | None = None
    approval_policy: ApprovalPolicy = field(default_factory=ApprovalPolicy)
    conversation: Conversation = field(init=False)
    _denied_approvals: set[str] = field(init=False, default_factory=set)
    _current_user_input: str = field(init=False, default="")

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
        self.conversation = Conversation(self.system_prompt)

    def run(self, user_input: str) -> str:
        """Run one user turn until the model returns text without tool calls.

        Tool failures are converted into structured tool results rather than
        aborting immediately.  The model then gets an opportunity to correct bad
        arguments, choose another tool, or explain the failure to the user.
        """
        # Repeated calls within this user turn can reuse a denial, while a new
        # user request gets a fresh opportunity to approve an operation.
        self._denied_approvals.clear()
        self._current_user_input = user_input
        self.conversation.add_user(user_input)

        for _step in range(self.max_steps):
            response = self.model.complete(
                self.conversation,
                self.tools.definitions(),
            )
            # The assistant request must precede corresponding tool messages in
            # history so future model calls see a valid call/result sequence.
            self.conversation.add_assistant(response.content, response.tool_calls)

            if not response.tool_calls:
                if response.content is None:
                    raise RuntimeError("Model returned neither text nor tool calls.")
                return response.content

            for call in response.tool_calls:
                result = self._execute_tool(call.name, call.arguments)
                self.conversation.add_tool_result(call.id, call.name, result)

        raise AgentMaxStepsError(
            f"Agent did not finish within {self.max_steps} model steps."
        )

    def _execute_tool(self, name: str, arguments: str) -> str:
        """Execute a tool and always return a JSON string suitable for the model."""
        try:
            # Validate schema and non-mutating tool policy before bothering the
            # user with an approval prompt for an operation that cannot run.
            _tool, prepared_arguments = self.tools.prepare(name, arguments)
            denied = self._request_approval(
                name,
                prepared_arguments,
                tool_requires_approval=_tool.approval_required,
            )
            if denied is not None:
                return json.dumps(denied, ensure_ascii=False)
            value = self.tools.execute(name, arguments)
            payload: dict[str, Any] = {"ok": True, "result": value}
        except Exception as exc:
            # Catching at this boundary is intentional: tool exceptions are data
            # for the Agent to reason about.  Production systems should also log
            # the traceback internally and sanitize sensitive error messages.
            payload = {
                "ok": False,
                "error": type(exc).__name__,
                "message": str(exc),
            }
        return json.dumps(payload, ensure_ascii=False, default=str)

    def _request_approval(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        tool_requires_approval: bool = False,
    ) -> dict[str, Any] | None:
        """Return a denial payload, or None when execution may continue."""
        if name == "delete_file" and not self._has_explicit_delete_intent():
            return {
                "ok": False,
                "error": "ToolIntentDenied",
                "message": (
                    "delete_file requires an explicit deletion request from the user. "
                    "Editing, replacing, or rewriting a file is not deletion consent; "
                    "use apply_patch instead."
                ),
            }
        if self.approver is None or not (
            tool_requires_approval or self.approval_policy.requires_approval(name)
        ):
            return None

        request = self.approval_policy.build_request(name, arguments)
        if request.fingerprint in self._denied_approvals:
            return {
                "ok": False,
                "error": "ToolApprovalDenied",
                "message": "This exact operation was already denied in this user turn.",
            }

        decision = self.approver.approve(request)
        if decision.approved:
            return None

        self._denied_approvals.add(request.fingerprint)
        return {
            "ok": False,
            "error": "ToolApprovalDenied",
            "message": decision.reason or "The operation was denied.",
        }

    def _has_explicit_delete_intent(self) -> bool:
        """Require direct deletion language in the current user message."""
        normalized = self._current_user_input.casefold()
        delete_terms = (
            "delete",
            "remove",
            "erase",
            "删除",
            "删掉",
            "移除",
        )
        return any(term in normalized for term in delete_terms)
