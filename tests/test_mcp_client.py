"""Tests for MCP configuration and ToolRegistry adaptation."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from simple_agent import (
    AgentLoop,
    ApprovalDecision,
    MCPManager,
    MCPServerConfig,
    MCPToolCallError,
    ModelResponse,
    ToolCall,
    ToolRegistry,
    load_mcp_config,
)


class FakeConnection:
    def __init__(self, config: MCPServerConfig, _timeout: float) -> None:
        self.config = config
        self.tools = [
            SimpleNamespace(
                name="say-hi",
                description="Say hello.",
                inputSchema={
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                    "additionalProperties": False,
                },
            )
        ]
        self.calls: list[tuple[str, dict[str, object]]] = []
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def call_tool(self, name: str, arguments: dict[str, object]) -> object:
        self.calls.append((name, arguments))
        return {"content": [{"type": "text", "text": f"Hello {arguments['name']}"}]}

    def close(self) -> None:
        self.closed = True


class FakeModel:
    def __init__(self) -> None:
        self.responses = [
            ModelResponse(None, (ToolCall("mcp-1", "demo_server__say_hi", '{"name":"Ada"}'),)),
            ModelResponse("Done."),
        ]

    def complete(self, _conversation: object, _tools: object) -> ModelResponse:
        return self.responses.pop(0)


class RecordingApprover:
    def __init__(self) -> None:
        self.requests = []

    def approve(self, request: object) -> ApprovalDecision:
        self.requests.append(request)
        return ApprovalDecision(True)


class FakeStreamContext:
    async def __aenter__(self):
        return (object(), object(), lambda: "session-id")

    async def __aexit__(self, *_exc: object) -> None:
        return None


class FakeClientSession:
    def __init__(self, _read_stream: object, _write_stream: object) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def initialize(self) -> None:
        return None

    async def list_tools(self):
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name="remote-search",
                    description="Search remotely.",
                    inputSchema={"type": "object", "properties": {}},
                )
            ]
        )

    async def call_tool(self, name: str, arguments: dict[str, object]):
        return {"name": name, "arguments": arguments}


class MCPClientTests(unittest.TestCase):
    def test_loads_server_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mcp.json"
            path.write_text(
                json.dumps({"servers": [{"name": "demo", "command": "python", "args": ["server.py"]}]}),
                encoding="utf-8",
            )
            configs = load_mcp_config(path)

        self.assertEqual(configs, [MCPServerConfig("demo", "python", ("server.py",))])

    def test_loads_remote_configuration_and_expands_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"DASHSCOPE_API_KEY": "secret-key"}
        ):
            path = Path(directory) / "mcp.json"
            path.write_text(
                json.dumps(
                    {
                        "servers": [
                            {
                                "name": "bailian",
                                "transport": "streamable_http",
                                "url": "https://example.com/mcp",
                                "headers": {
                                    "Authorization": "Bearer ${DASHSCOPE_API_KEY}"
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            config = load_mcp_config(path)[0]

        self.assertEqual(config.transport, "streamable_http")
        self.assertEqual(config.url, "https://example.com/mcp")
        self.assertEqual(config.headers, {"Authorization": "Bearer secret-key"})

    def test_loads_bailian_mcp_remote_stdio_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"DASHSCOPE_API_KEY": "secret-key"}
        ):
            path = Path(directory) / "mcp.json"
            path.write_text(
                json.dumps(
                    {
                        "servers": [
                            {
                                "name": "bailian",
                                "transport": "stdio",
                                "command": "npx.cmd",
                                "args": [
                                    "--yes",
                                    "mcp-remote",
                                    "https://example.com/mcp",
                                    "--header",
                                    "Authorization:Bearer ${DASHSCOPE_API_KEY}",
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            config = load_mcp_config(path)[0]

        self.assertEqual(config.command, "npx.cmd")
        self.assertEqual(
            config.args,
            (
                "--yes",
                "mcp-remote",
                "https://example.com/mcp",
                "--header",
                "Authorization:Bearer secret-key",
            ),
        )

    def test_missing_environment_variable_is_reported_before_connecting(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {}, clear=True
        ):
            path = Path(directory) / "mcp.json"
            path.write_text(
                json.dumps(
                    {
                        "servers": [
                            {
                                "name": "remote",
                                "transport": "streamable_http",
                                "url": "https://example.com/mcp",
                                "headers": {"Authorization": "Bearer ${MISSING_KEY}"},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "MISSING_KEY"):
                load_mcp_config(path)

    def test_remote_connection_uses_streamable_http(self) -> None:
        registry = ToolRegistry()
        manager = MCPManager(
            [
                MCPServerConfig(
                    name="remote",
                    transport="streamable_http",
                    url="https://example.com/mcp",
                    headers={"Authorization": "Bearer secret"},
                )
            ],
            startup_timeout=2,
        )

        with patch(
            "simple_agent.mcp_client.streamablehttp_client",
            return_value=FakeStreamContext(),
        ) as remote_client, patch(
            "simple_agent.mcp_client.ClientSession", FakeClientSession
        ):
            manager.start(registry)
            manager.close()

        remote_client.assert_called_once_with(
            "https://example.com/mcp",
            headers={"Authorization": "Bearer secret"},
            timeout=2,
        )
        self.assertIn("remote__remote_search", manager.tool_names)

    def test_mcp_is_error_result_becomes_a_tool_exception(self) -> None:
        from simple_agent.mcp_client import _MCPServerConnection

        connection = _MCPServerConnection(MCPServerConfig("demo", "python"), 2)
        connection.session = SimpleNamespace(call_tool=lambda _name, _arguments: None)
        connection._submit = lambda _coroutine: SimpleNamespace(
            isError=True,
            content=[
                SimpleNamespace(
                    type="text",
                    text="Remote tool rejected the request.",
                )
            ],
        )

        with self.assertRaisesRegex(
            MCPToolCallError, "Remote tool rejected the request"
        ):
            connection.call_tool("say-hi", {"name": "Ada"})

    def test_discovers_normalizes_and_registers_tools(self) -> None:
        registry = ToolRegistry()
        manager = MCPManager([MCPServerConfig("demo-server", "python")])

        with patch("simple_agent.mcp_client._MCPServerConnection", FakeConnection):
            manager.start(registry)
            definition = registry.definitions()[0]
            tool, arguments = registry.prepare(
                "demo_server__say_hi", '{"name":"Ada"}'
            )
            result = registry.execute("demo_server__say_hi", '{"name":"Ada"}')
            manager.close()

        self.assertEqual(definition["function"]["name"], "demo_server__say_hi")
        self.assertTrue(tool.approval_required)
        self.assertEqual(arguments, {"name": "Ada"})
        self.assertEqual(result["content"][0]["text"], "Hello Ada")

    def test_mcp_tool_is_approval_gated(self) -> None:
        registry = ToolRegistry()
        manager = MCPManager([MCPServerConfig("demo-server", "python")])
        approver = RecordingApprover()

        with patch("simple_agent.mcp_client._MCPServerConnection", FakeConnection):
            manager.start(registry)
            answer = AgentLoop(
                model=FakeModel(),
                tools=registry,
                approver=approver,
            ).run("Say hello")
            manager.close()

        self.assertEqual(answer, "Done.")
        self.assertEqual(len(approver.requests), 1)
        self.assertEqual(approver.requests[0].tool_name, "demo_server__say_hi")


if __name__ == "__main__":
    unittest.main()
