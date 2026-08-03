"""Conversation state shared by the model client and the agent loop.

The conversation deliberately stores plain, provider-neutral objects.  Keeping
provider response objects out of this module makes state easy to inspect, test,
serialize later, and pass to a different model implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A single function call requested by the model.

    `arguments` remains a JSON string here because that is what common model
    APIs return.  Parsing and validation belong to ToolRegistry, which owns the
    boundary between untrusted model output and executable Python code.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class Message:
    """One normalized conversation message.

    Only assistant messages use `tool_calls`; only tool messages use
    `tool_call_id` and `name`.  A single type is useful because model APIs expect
    one ordered message list even though fields differ by role.
    """

    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(slots=True)
class Conversation:
    """Mutable, in-memory history for one Agent session."""

    system_prompt: str
    messages: list[Message] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Store the system prompt in the same sequence sent to the model.  This
        # avoids special ordering logic in every ModelClient implementation.
        if not self.messages:
            self.messages.append(Message(role="system", content=self.system_prompt))

    def add_user(self, content: str) -> None:
        """Append a user request after rejecting accidental empty input."""
        if not content.strip():
            raise ValueError("User message cannot be empty.")
        self.messages.append(Message(role="user", content=content))

    def add_assistant(
        self,
        content: str | None,
        tool_calls: tuple[ToolCall, ...] = (),
    ) -> None:
        """Record the model response before any requested tools are executed."""
        self.messages.append(
            Message(role="assistant", content=content, tool_calls=tool_calls)
        )

    def add_tool_result(
        self,
        tool_call_id: str,
        name: str,
        content: str,
    ) -> None:
        """Append the result paired with the model's original call identifier."""
        self.messages.append(
            Message(
                role="tool",
                content=content,
                tool_call_id=tool_call_id,
                name=name,
            )
        )

    def as_openai_messages(self) -> list[dict[str, Any]]:
        """Convert normalized messages to the common Chat Completions shape.

        Conversion lives here rather than in AgentLoop so the loop remains
        independent of transport details.  The method returns new dictionaries;
        callers cannot mutate the canonical conversation by accident.
        """
        result: list[dict[str, Any]] = []
        for message in self.messages:
            item: dict[str, Any] = {"role": message.role}

            if message.content is not None:
                item["content"] = message.content
            elif message.role == "assistant":
                # Tool-calling assistant messages commonly have null content.
                item["content"] = None

            if message.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    }
                    for call in message.tool_calls
                ]

            if message.tool_call_id is not None:
                item["tool_call_id"] = message.tool_call_id
            # `name` is valid on some message roles in compatible APIs, but a
            # modern tool-result message is paired solely by `tool_call_id`.
            # Keeping the name internally is useful for logs without sending an
            # extra field that stricter providers may reject.
            if message.name is not None and message.role != "tool":
                item["name"] = message.name

            result.append(item)
        return result
