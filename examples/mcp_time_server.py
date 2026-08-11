"""A minimal local MCP Server used to learn MCP.

The Agent starts this file as a child process and communicates with it through
standard input/output (the MCP ``stdio`` transport). Do not print ordinary
logs to stdout: stdout is reserved for MCP protocol messages.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from mcp.server.fastmcp import FastMCP


# FastMCP creates the MCP Server object exposed to the MCP client.
mcp = FastMCP("local-time-server")


@mcp.tool()
def get_current_time(timezone: str) -> str:
    """Return the current time for an IANA timezone.

    Examples: ``Asia/Shanghai``, ``UTC``, and ``America/New_York``.
    """
    try:
        zone = ZoneInfo(timezone)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(
            f"Unknown timezone {timezone!r}. Use an IANA name such as "
            "Asia/Shanghai or UTC."
        ) from exc
    return datetime.now(zone).isoformat(timespec="seconds")


if __name__ == "__main__":
    # The default stdio transport reads MCP requests from stdin and writes
    # MCP responses to stdout.
    mcp.run()
