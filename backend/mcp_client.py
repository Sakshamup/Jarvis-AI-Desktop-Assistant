from contextlib import AsyncExitStack
from pathlib import Path
import sys
import os
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from . import diagnostics

SERVER = str(Path(__file__).resolve().parent.parent / "mcp_servers" / "desktop_server.py")

_stack = None
_tools = {}


async def start():
    """Start the desktop MCP server once and keep the session open."""
    global _stack
    try:
        client = MultiServerMCPClient({
            "desktop": {"command": sys.executable, "args": [SERVER],
                        "transport": "stdio", "env": dict(os.environ)},
        })
        _stack = AsyncExitStack()
        session = await _stack.enter_async_context(client.session("desktop"))
        tools = await load_mcp_tools(session)
        _tools.clear()
        _tools.update({t.name: t for t in tools})
        print(f"[JARVIS] MCP tools: {list(_tools)}")
        diagnostics.record_event("mcp", "info", f"Desktop MCP connected ({len(_tools)} tools)")
    except Exception as e:
        print(f"[JARVIS] MCP failed to start: {type(e).__name__}: {e}")
        diagnostics.record_event("mcp", "error", f"Desktop MCP failed: {type(e).__name__}")


async def stop():
    if _stack is not None:
        try:
            await _stack.aclose()
        except Exception:
            pass


def has_tool(name: str) -> bool:
    return name in _tools


def status() -> dict:
    """Return read-only MCP connection and tool list without invoking any tool."""
    return {
        "connected": _stack is not None and len(_tools) > 0,
        "server": "desktop_server.py",
        "tool_count": len(_tools),
        "tools": sorted(_tools.keys()),
    }


def _text(result) -> str:
    """MCP tools return a list of content blocks; pull out the text."""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = [b.get("text", "") if isinstance(b, dict) else str(b) for b in result]
        return " ".join(p for p in parts if p).strip() or "Done."
    return str(result)


async def call_tool(name: str, args: dict) -> str:
    tool = _tools.get(name)
    if tool is None:
        return "That desktop tool isn't available right now."
    return _text(await tool.ainvoke(args))