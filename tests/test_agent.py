"""Tests for the Agent loop without network access or a real language model."""

from __future__ import annotations

import json
import sys
import unittest
from collections import deque
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simple_agent import (
    AgentLoop,
    AgentMaxStepsError,
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    Conversation,
    ModelClientError,
    ModelResponse,
    OpenAICompatibleClient,
    ToolArgumentError,
    ToolCall,
    ToolRegistry,
)


class ScriptedModel:
    """Return predefined responses while retaining calls for assertions."""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self.responses = deque(responses)
        self.calls: list[tuple[Conversation, Sequence[dict[str, Any]]]] = []

    def complete(
        self,
        conversation: Conversation,
        tools: Sequence[dict[str, Any]],
    ) -> ModelResponse:
        self.calls.append((conversation, tools))
        return self.responses.popleft()


class ScriptedApprover:
    """Return predefined decisions and retain requests for assertions."""

    def __init__(self, decisions: list[ApprovalDecision]) -> None:
        self.decisions = deque(decisions)
        self.requests: list[ApprovalRequest] = []

    def approve(self, approval_request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(approval_request)
        return self.decisions.popleft()


def make_add_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        name="add",
        description="Add two integers.",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
            "additionalProperties": False,
        },
        handler=lambda a, b: a + b,
    )
    return registry


class AgentLoopTests(unittest.TestCase):
    def test_executes_tool_then_returns_final_answer(self) -> None:
        model = ScriptedModel(
            [
                ModelResponse(
                    content=None,
                    tool_calls=(ToolCall("call-1", "add", '{"a": 2, "b": 3}'),),
                ),
                ModelResponse(content="The answer is 5."),
            ]
        )
        agent = AgentLoop(model=model, tools=make_add_registry())

        answer = agent.run("What is 2 + 3?")

        self.assertEqual(answer, "The answer is 5.")
        tool_message = agent.conversation.messages[-2]
        self.assertEqual(tool_message.role, "tool")
        self.assertEqual(tool_message.tool_call_id, "call-1")
        self.assertEqual(json.loads(tool_message.content or "{}")["result"], 5)

    def test_tool_error_is_returned_to_model_for_recovery(self) -> None:
        model = ScriptedModel(
            [
                ModelResponse(
                    None,
                    (ToolCall("bad-call", "add", '{"a": 2}'),),
                ),
                ModelResponse("I could not add because an argument was missing."),
            ]
        )
        agent = AgentLoop(model=model, tools=make_add_registry())

        agent.run("Add this")

        error_payload = json.loads(agent.conversation.messages[-2].content or "{}")
        self.assertFalse(error_payload["ok"])
        self.assertEqual(error_payload["error"], "ToolArgumentError")

    def test_max_steps_stops_an_infinite_tool_loop(self) -> None:
        repeated = ModelResponse(
            None,
            (ToolCall("again", "add", '{"a": 1, "b": 1}'),),
        )
        agent = AgentLoop(
            model=ScriptedModel([repeated, repeated]),
            tools=make_add_registry(),
            max_steps=2,
        )

        with self.assertRaises(AgentMaxStepsError):
            agent.run("Never finish")

    def test_approved_write_tool_executes(self) -> None:
        registry = ToolRegistry()
        created: list[str] = []
        registry.register(
            name="create_file",
            description="Create a file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=lambda path, content: created.append(path) or {"created": True},
        )
        model = ScriptedModel(
            [
                ModelResponse(
                    None,
                    (ToolCall("write-1", "create_file", '{"path":"a.py","content":"x=1"}'),),
                ),
                ModelResponse("Created."),
            ]
        )
        approver = ScriptedApprover([ApprovalDecision(True)])

        answer = AgentLoop(
            model=model,
            tools=registry,
            approver=approver,
            approval_policy=ApprovalPolicy(
                required_tools=frozenset({"create_file"})
            ),
        ).run("Create a.py")

        self.assertEqual(answer, "Created.")
        self.assertEqual(created, ["a.py"])
        self.assertEqual(approver.requests[0].tool_name, "create_file")

    def test_denied_write_is_tool_result_and_does_not_execute(self) -> None:
        registry = ToolRegistry()
        executions: list[str] = []
        registry.register(
            name="create_directory",
            description="Create a directory.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=lambda path: executions.append(path),
        )
        repeated_call = ToolCall(
            "mkdir-1", "create_directory", '{"path":"denied"}'
        )
        model = ScriptedModel(
            [
                ModelResponse(None, (repeated_call,)),
                ModelResponse(None, (repeated_call,)),
                ModelResponse("The operation was denied."),
            ]
        )
        approver = ScriptedApprover(
            [ApprovalDecision(False, "The user denied this operation.")]
        )
        agent = AgentLoop(
            model=model,
            tools=registry,
            approver=approver,
            approval_policy=ApprovalPolicy(
                required_tools=frozenset({"create_directory"})
            ),
        )

        agent.run("Create a directory")

        self.assertEqual(executions, [])
        self.assertEqual(len(approver.requests), 1)
        denial = json.loads(agent.conversation.messages[-2].content or "{}")
        self.assertEqual(denial["error"], "ToolApprovalDenied")

    def test_delete_requires_explicit_user_intent_before_approval(self) -> None:
        registry = ToolRegistry()
        executions: list[str] = []
        registry.register(
            name="delete_file",
            description="Delete a file.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=lambda path: executions.append(path),
        )
        model = ScriptedModel(
            [
                ModelResponse(
                    None,
                    (ToolCall("delete-1", "delete_file", '{"path":"test.py"}'),),
                ),
                ModelResponse("I will edit it with apply_patch instead."),
            ]
        )
        approver = ScriptedApprover([ApprovalDecision(True)])
        agent = AgentLoop(model=model, tools=registry, approver=approver)

        agent.run("Edit test.py to calculate a * b")

        self.assertEqual(executions, [])
        self.assertEqual(approver.requests, [])
        denial = json.loads(agent.conversation.messages[-2].content or "{}")
        self.assertEqual(denial["error"], "ToolIntentDenied")

    def test_explicit_delete_request_can_reach_approval(self) -> None:
        registry = ToolRegistry()
        executions: list[str] = []
        registry.register(
            name="delete_file",
            description="Delete a file.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=lambda path: executions.append(path) or {"deleted": True},
        )
        model = ScriptedModel(
            [
                ModelResponse(
                    None,
                    (ToolCall("delete-2", "delete_file", '{"path":"old.py"}'),),
                ),
                ModelResponse("Deleted."),
            ]
        )
        approver = ScriptedApprover([ApprovalDecision(True)])

        AgentLoop(model=model, tools=registry, approver=approver).run(
            "Delete old.py"
        )

        self.assertEqual(executions, ["old.py"])
        self.assertEqual(len(approver.requests), 1)

    def test_invalid_tool_call_is_rejected_before_approval(self) -> None:
        registry = ToolRegistry()
        registry.register(
            name="apply_patch",
            description="Patch a file.",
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
            handler=lambda **_arguments: None,
        )
        model = ScriptedModel(
            [
                ModelResponse(
                    None,
                    (
                        ToolCall(
                            "bad-patch",
                            "apply_patch",
                            '{"path":"test.py","old_text":"","new_text":"x",'
                            '"expected_occurrences":0}',
                        ),
                    ),
                ),
                ModelResponse("I will use valid arguments."),
            ]
        )
        approver = ScriptedApprover([ApprovalDecision(True)])
        agent = AgentLoop(model=model, tools=registry, approver=approver)

        agent.run("Edit test.py")

        self.assertEqual(approver.requests, [])
        error = json.loads(agent.conversation.messages[-2].content or "{}")
        self.assertEqual(error["error"], "ToolArgumentError")


class ToolRegistryTests(unittest.TestCase):
    def test_rejects_unknown_fields_and_wrong_types(self) -> None:
        registry = make_add_registry()

        with self.assertRaises(ToolArgumentError):
            registry.execute("add", '{"a": true, "b": 2}')
        with self.assertRaises(ToolArgumentError):
            registry.execute("add", '{"a": 1, "b": 2, "c": 3}')

    def test_definitions_have_model_api_shape(self) -> None:
        definition = make_add_registry().definitions()[0]

        self.assertEqual(definition["type"], "function")
        self.assertEqual(definition["function"]["name"], "add")
        self.assertEqual(definition["function"]["parameters"]["type"], "object")


class ConversationTests(unittest.TestCase):
    def test_serializes_assistant_call_and_matching_tool_result(self) -> None:
        conversation = Conversation("System prompt")
        call = ToolCall("call-7", "add", '{"a": 1, "b": 2}')
        conversation.add_assistant(None, (call,))
        conversation.add_tool_result("call-7", "add", '{"ok": true}')

        messages = conversation.as_openai_messages()

        self.assertEqual(messages[1]["tool_calls"][0]["id"], "call-7")
        self.assertEqual(messages[2]["tool_call_id"], "call-7")


class ModelClientTests(unittest.TestCase):
    def test_parses_standard_chat_completion(self) -> None:
        response = OpenAICompatibleClient._parse_response(
            {
                "choices": [
                    {
                        "message": {
                            "content": "Hello",
                            "tool_calls": [],
                        }
                    }
                ]
            }
        )

        self.assertEqual(response.content, "Hello")

    def test_parses_gateway_with_single_choice_object(self) -> None:
        response = OpenAICompatibleClient._parse_response(
            {
                "choices": {
                    "finish_reason": "stop",
                    "message": {
                        "content": "Hello from a compatible gateway",
                        "role": "assistant",
                    },
                }
            }
        )

        self.assertEqual(response.content, "Hello from a compatible gateway")

    def test_parses_null_tool_calls_as_no_tool_calls(self) -> None:
        response = OpenAICompatibleClient._parse_response(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "index": 0,
                        "message": {
                            "content": "Hello! How can I help you today?",
                            "role": "assistant",
                            "tool_calls": None,
                            "reasoning_content": "The user is greeting me.",
                        },
                    }
                ],
                "object": "chat.completion",
            }
        )

        self.assertEqual(response.content, "Hello! How can I help you today?")
        self.assertEqual(response.tool_calls, ())

    def test_surfaces_error_returned_with_success_http_status(self) -> None:
        with self.assertRaisesRegex(ModelClientError, "model_not_found"):
            OpenAICompatibleClient._parse_response(
                {
                    "error": {
                        "message": "Unknown model",
                        "type": "invalid_request_error",
                        "code": "model_not_found",
                    }
                }
            )

    def test_malformed_response_reports_shape_and_preview(self) -> None:
        with self.assertRaisesRegex(ModelClientError, "Top-level fields: output"):
            OpenAICompatibleClient._parse_response(
                {"output": [{"type": "message"}]}
            )


if __name__ == "__main__":
    unittest.main()
