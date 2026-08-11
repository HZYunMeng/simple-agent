"""Interactive example using the four core simple_agent modules."""

from __future__ import annotations

import ast
import os
import operator
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# Allow this example to run directly from a fresh checkout without installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from simple_agent import (
    AgentLoop,
    MCPManager,
    OpenAICompatibleClient,
    ShellTools,
    TerminalApprover,
    ToolRegistry,
    WorkspaceTools,
    load_mcp_config,
)


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate_node(node: ast.AST) -> int | float:
    """Evaluate arithmetic AST nodes without exposing Python's eval()."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)
        return _BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_evaluate_node(node.operand))
    raise ValueError("Only numbers and +, -, *, /, %, ** operators are allowed.")


def calculator(expression: str) -> int | float:
    """Safely evaluate a basic arithmetic expression."""
    if len(expression) > 200:
        raise ValueError("Expression is too long.")
    tree = ast.parse(expression, mode="eval")
    return _evaluate_node(tree.body)


def get_current_time(timezone: str) -> str:
    """Return the current ISO timestamp in an IANA timezone."""
    try:
        zone = ZoneInfo(timezone)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Unknown timezone {timezone!r}, or the timezone database is missing. "
            "On Windows, install it with: python -m pip install tzdata"
        ) from exc
    return datetime.now(zone).isoformat(timespec="seconds")


def build_tools(workspace: WorkspaceTools | None = None) -> ToolRegistry:
    active_workspace = workspace or WorkspaceTools.from_environment()
    registry = ToolRegistry()
    registry.register(
        name="calculator",
        description="Calculate a basic arithmetic expression.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Arithmetic expression, for example (12 + 3) * 4.",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
        handler=calculator,
    )
    registry.register(
        name="get_current_time",
        description="Get the current time in an IANA timezone.",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "IANA timezone such as Asia/Shanghai or UTC.",
                }
            },
            "required": ["timezone"],
            "additionalProperties": False,
        },
        handler=get_current_time,
    )
    active_workspace.register(registry)
    ShellTools(active_workspace).register(registry)
    return registry


def main() -> None:
    try:
        model = OpenAICompatibleClient()
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}") from exc

    workspace = WorkspaceTools.from_environment()
    tools = build_tools(workspace)
    config_path = os.environ.get("MCP_CONFIG")
    manager = MCPManager(load_mcp_config(config_path)) if config_path else None
    try:
        if manager is not None:
            manager.start(tools)
            print(f"MCP tools connected: {', '.join(sorted(manager.tool_names))}")
        agent = AgentLoop(
            model=model,
            tools=tools,
            approver=TerminalApprover(),
            system_prompt=(
                "You are a helpful coding assistant. Use workspace tools and MCP "
                "tools when appropriate. Paths passed to workspace tools must be "
                "relative. Check the target directory before creating anything, "
                "never overwrite existing files. For an existing file, call "
                "read_file first, then use replace_file when writing or rewriting "
                "the whole file, or apply_patch for a precise local edit. Never "
                "create helper scripts to write files. Read immediately before "
                "deleting. Use run_shell only for verification or explicitly "
                "requested execution. Read changed files and check supported "
                "syntax before finishing. Never delete and recreate a file as a "
                "substitute for editing it. Call delete_file only when the user's "
                "current message explicitly asks to delete or remove a file. "
                "Never retry an operation the user denied."
            ),
        )
        print(f"Simple Agent is ready. Workspace: {workspace.root}")
        print("Type exit to quit.")
        while True:
            try:
                text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text.lower() in {"exit", "quit"}:
                break
            if not text:
                continue
            try:
                print(f"Agent: {agent.run(text)}")
            except Exception as exc:
                print(f"Error: {exc}")
    finally:
        if manager is not None:
            manager.close()


if __name__ == "__main__":
    main()
