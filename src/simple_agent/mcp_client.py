"""Synchronous bridge from the official async MCP SDK to this Agent.

The rest of simple_agent is intentionally synchronous.  MCP's official Python
SDK is asynchronous, so each configured stdio server gets a dedicated thread
with one persistent asyncio event loop.  ToolRegistry handlers submit
coroutines to that loop and wait for their result.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client

from .tool_registry import ToolRegistry


class MCPClientError(RuntimeError):
    """Raised when an MCP server cannot start or answer a request."""


class MCPToolCallError(MCPClientError):
    """Raised when an MCP server answers but reports that the tool failed."""


def _exception_details(error: BaseException) -> str:
    """Flatten nested exception groups into a useful connection error."""
    if isinstance(error, BaseExceptionGroup):
        nested = [_exception_details(item) for item in error.exceptions]
        return "; ".join(item for item in nested if item) or type(error).__name__
    message = str(error)
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    """Human-authored configuration for one trusted MCP server."""

    name: str
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str] | None = None
    cwd: str | None = None
    transport: str = "stdio"
    url: str | None = None
    headers: Mapping[str, str] | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "MCPServerConfig":
        name = value.get("name")
        transport = value.get("transport", "stdio")
        command = value.get("command")
        args = value.get("args", [])
        if not isinstance(name, str) or not name:
            raise ValueError("MCP server name must be a non-empty string.")
        if transport not in {"stdio", "streamable_http"}:
            raise ValueError(
                f"MCP server {name!r} transport must be 'stdio' or 'streamable_http'."
            )
        if transport == "stdio" and (not isinstance(command, str) or not command):
            raise ValueError(f"MCP server {name!r} needs a command for stdio transport.")
        if transport == "streamable_http" and (
            not isinstance(value.get("url"), str) or not value["url"]
        ):
            raise ValueError(f"MCP server {name!r} needs a url for streamable_http transport.")
        if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
            raise ValueError(f"MCP server {name!r} args must be a string list.")
        env = value.get("env")
        if env is not None and (
            not isinstance(env, dict)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())
        ):
            raise ValueError(f"MCP server {name!r} env must be a string object.")
        cwd = value.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            raise ValueError(f"MCP server {name!r} cwd must be a string.")
        headers = value.get("headers")
        if headers is not None and (
            not isinstance(headers, dict)
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items())
        ):
            raise ValueError(f"MCP server {name!r} headers must be a string object.")
        return cls(
            name=name,
            transport=transport,
            command=command,
            args=tuple(_expand(item) for item in args),
            env=_expand_mapping(env),
            cwd=cwd,
            url=_expand(value.get("url")) if isinstance(value.get("url"), str) else None,
            headers=_expand_mapping(headers),
        )


_ENVIRONMENT_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand(value: str) -> str:
    """Expand explicit ``${NAME}`` references and reject missing secrets."""
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in os.environ:
            raise ValueError(f"Required environment variable {name!r} is not set.")
        return os.environ[name]

    return _ENVIRONMENT_VARIABLE.sub(replace, value)


def _expand_mapping(value: Mapping[str, str] | None) -> dict[str, str] | None:
    if value is None:
        return None
    return {_expand(key): _expand(item) for key, item in value.items()}


def _merged_process_env(extra: Mapping[str, str] | None) -> dict[str, str]:
    """Build the child environment without dropping PATH or Node variables."""
    environment = dict(os.environ)
    if extra is not None:
        environment.update(extra)
    return environment


def load_mcp_config(path: str | Path) -> list[MCPServerConfig]:
    """Load ``{"servers": [...]}`` from a JSON configuration file."""
    config_path = Path(path)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    servers = data.get("servers") if isinstance(data, dict) else None
    if not isinstance(servers, list):
        raise ValueError("MCP config must contain a 'servers' array.")
    return [MCPServerConfig.from_mapping(item) for item in servers]


def _jsonable(value: Any) -> Any:
    """Convert SDK/Pydantic objects and MCP content into plain JSON data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    return str(value)


def _tool_error_message(result: Any) -> str:
    """Extract readable text from an MCP ``CallToolResult`` error response."""
    content = getattr(result, "content", None)
    if content is None and isinstance(result, dict):
        content = result.get("content")
    if not isinstance(content, list):
        return "The MCP server reported that the tool call failed."

    messages: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if text is None and isinstance(item, dict):
            text = item.get("text")
        if isinstance(text, str) and text.strip():
            messages.append(text.strip())
    return "; ".join(messages) or "The MCP server reported that the tool call failed."


class _MCPServerConnection:
    """Own one MCP session and expose blocking methods to the Agent thread."""

    def __init__(self, config: MCPServerConfig, startup_timeout: float) -> None:
        self.config = config
        self.startup_timeout = startup_timeout
        self.loop: asyncio.AbstractEventLoop | None = None
        self.stop_event: asyncio.Event | None = None
        self.session: ClientSession | None = None
        self.tools: list[Any] = []
        self.error: BaseException | None = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._thread_main, name=f"mcp-{config.name}", daemon=True)

    def start(self) -> None:
        self.thread.start()
        if not self.ready.wait(self.startup_timeout):
            raise MCPClientError(f"MCP server {self.config.name!r} did not start in time.")
        if self.error is not None:
            raise MCPClientError(
                f"MCP server {self.config.name!r} failed: "
                f"{_exception_details(self.error)}"
            ) from self.error

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._serve())
        except BaseException as exc:
            self.error = exc
            self.ready.set()

    async def _serve(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.stop_event = asyncio.Event()
        if self.config.transport == "stdio":
            parameters = StdioServerParameters(
                command=self.config.command or "",
                args=list(self.config.args),
                env=_merged_process_env(self.config.env),
                cwd=self.config.cwd,
            )
            stream_context = stdio_client(parameters)
        else:
            stream_context = streamablehttp_client(
                self.config.url or "",
                headers=dict(self.config.headers) if self.config.headers is not None else None,
                timeout=self.startup_timeout,
            )
        async with stream_context as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                self.session = session
                await session.initialize()
                result = await session.list_tools()
                self.tools = list(result.tools)
                self.ready.set()
                await self.stop_event.wait()
        self.session = None

    def _submit(self, coroutine: Any) -> Any:
        if self.loop is None or not self.thread.is_alive() or self.error is not None:
            raise MCPClientError(f"MCP server {self.config.name!r} is not running.")
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        try:
            return future.result(self.startup_timeout)
        except Exception as exc:
            raise MCPClientError(
                f"MCP server {self.config.name!r} request failed: "
                f"{_exception_details(exc)}"
            ) from exc

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        if self.session is None:
            raise MCPClientError(f"MCP server {self.config.name!r} is not ready.")
        result = self._submit(self.session.call_tool(name, arguments))
        is_error = getattr(result, "isError", None)
        if is_error is None and isinstance(result, dict):
            is_error = result.get("isError", result.get("is_error"))
        if is_error:
            raise MCPToolCallError(_tool_error_message(result))
        return _jsonable(result)

    def close(self) -> None:
        if self.loop is not None and self.stop_event is not None and self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.stop_event.set)
            self.thread.join(timeout=self.startup_timeout)


@dataclass
class MCPManager:
    """Start configured stdio servers and register their discovered tools."""

    servers: list[MCPServerConfig]
    startup_timeout: float = 30.0
    _connections: list[_MCPServerConnection] = field(default_factory=list, init=False)
    _tool_names: set[str] = field(default_factory=set, init=False)

    @property
    def tool_names(self) -> frozenset[str]:
        return frozenset(self._tool_names)

    def start(self, registry: ToolRegistry) -> None:
        """Connect, discover, and register every configured MCP tool."""
        try:
            for config in self.servers:
                connection = _MCPServerConnection(config, self.startup_timeout)
                connection.start()
                self._connections.append(connection)
                for tool in connection.tools:
                    raw_name = f"{config.name}__{tool.name}"
                    name = re.sub(r"[^A-Za-z0-9_]", "_", raw_name)
                    if not name or not name[0].isalpha() and not name[0].isdigit():
                        name = f"mcp_{name}"
                    if name in self._tool_names:
                        raise MCPClientError(
                            f"Duplicate MCP tool name after normalization: {raw_name!r}"
                        )
                    schema = _jsonable(getattr(tool, "inputSchema", None))
                    if not isinstance(schema, dict) or schema.get("type") != "object":
                        schema = {"type": "object", "properties": {}}
                    registry.register(
                        name=name,
                        description=(getattr(tool, "description", None) or f"MCP tool {tool.name}"),
                        parameters=schema,
                        handler=self._handler(connection, tool.name),
                        approval_required=True,
                    )
                    self._tool_names.add(name)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _handler(connection: _MCPServerConnection, tool_name: str):
        def call(**arguments: Any) -> Any:
            return connection.call_tool(tool_name, arguments)

        return call

    def close(self) -> None:
        for connection in reversed(self._connections):
            connection.close()
        self._connections.clear()

    def __enter__(self) -> "MCPManager":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
