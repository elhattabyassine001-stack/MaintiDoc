"""Small helper to call the maintenance MCP server through the official MCP client."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Coroutine, TypeVar

from mcp import Client

_T = TypeVar("_T")


class ToolError(RuntimeError):
    pass


def _run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def call_tool(server, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async def invoke() -> dict[str, Any]:
        async with Client(server) as client:
            result = await client.call_tool(tool_name, arguments)
            if result.is_error:
                messages = [item.text for item in result.content if getattr(item, "text", None)]
                raise ToolError("; ".join(messages) or f"{tool_name} failed.")
            if result.structured_content is not None:
                return dict(result.structured_content)
            return {"content": [getattr(item, "text", "") for item in result.content]}

    return _run_sync(invoke())


def list_tools(server) -> list[str]:
    async def invoke() -> list[str]:
        async with Client(server) as client:
            tools = await client.list_tools()
            return [tool.name for tool in getattr(tools, "tools", tools)]

    return _run_sync(invoke())
