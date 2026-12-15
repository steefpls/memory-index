"""What tools/list shows, per connection, and the more_tools / run_tool gateway.

Two lists, picked by ?tools= on the MCP URL:
  - default (no parameter, ?tools=core, or anything unrecognised): every tool
    except HIDDEN_TOOLS, plus the gateway, more_tools and run_tool. Since
    2026-12-11 (Steve's call: vault admin, re-embedding, vacuum and the graph
    analysis tools had 0 calls in the 60 days before, and their descriptions
    loaded into every session). Every agent on the server uses the plain URL.
  - ?tools=all: every tool and no gateway (the plain list before 2026-12-11).

Hidden is not removed. more_tools lists what this connection's list leaves
out, with descriptions and schemas; run_tool calls one. Every tool also stays
callable by name through tools/call in every mode: filtering is list-only.

run_tool refuses a tool that IS in the connection's list: call it directly.
That keeps name-based deny lists honest; a guest's turn goes without run_tool
itself (jarvis-core tool_profiles.json, held). Who a call is for (the private
vault, src/access.py) is decided inside each tool, and run_tool's inner call
runs in the same request, so it is decided the same way.

How it hooks in: in streamable HTTP the query string arrives on every POST,
tools/list included, and the lowlevel server exposes that POST as
request_context.request (a Starlette Request). install() wraps the lowlevel
ListToolsRequest handler rather than FastMCP.list_tools, so the SDK's tool
cache is still refreshed from the FULL list first: that cache is what
tools/call consults for output-schema validation. Only the response is trimmed.

telegram-mcp, discord-mcp and google-workspace-mcp carry the same gateway
(and a third list, ?tools=core, for a workstation); keep the names and
semantics matching.
"""
from typing import Any

from mcp import types

# Listed only through more_tools on the default list (Steve, 2026-12-11).
# Keep in step with MORE_TOOLS_DESCRIPTION.
HIDDEN_TOOLS = frozenset({
    # vault admin
    "create_vault", "delete_vault", "export_vault", "import_vault",
    # maintenance
    "reembed_entity", "reembed_status", "vacuum_store", "stale_candidates",
    # graph analysis
    "analyze_graph", "visualize_graph",
})

ESCAPE_HATCHES = ("more_tools", "run_tool")

QUERY_PARAM = "tools"
MODE_DEFAULT = "default"
MODE_ALL = "all"

MORE_TOOLS_DESCRIPTION = (
    "More memory-index tools, not in your list: vault admin (create, delete, "
    "export, import a vault), re-embedding (reembed_entity, reembed_status), "
    "vacuum_store, stale_candidates (often-returned facts that may be out of "
    "date), and graph analysis (analyze_graph: PageRank, communities, "
    "gaps; visualize_graph). Returns each one's name, description and input "
    "schema, filtered by `query` (name or description, case-insensitive); "
    "call one with run_tool.")
RUN_TOOL_DESCRIPTION = (
    "Call a memory-index tool that is not in your list (see more_tools) by "
    "name, with its arguments as an object. Returns exactly what calling it "
    "directly would. A tool already in your list is called directly.")


def requested_mode(server) -> str:
    """'all' when the current request asked for ?tools=all, else 'default'
    (outside a request too: stdio, startup, tests)."""
    try:
        request = server.request_context.request
    except LookupError:
        return MODE_DEFAULT
    params = getattr(request, "query_params", None)
    if params is None:
        return MODE_DEFAULT
    value = (params.get(QUERY_PARAM) or "").strip().lower()
    return MODE_ALL if value == MODE_ALL else MODE_DEFAULT


def is_listed(name: str, mode: str) -> bool:
    """Whether tools/list shows `name` in `mode`."""
    if mode == MODE_ALL:
        return name not in ESCAPE_HATCHES
    return name not in HIDDEN_TOOLS


def _refused(text: str) -> types.CallToolResult:
    return types.CallToolResult(
        isError=True, content=[types.TextContent(type="text", text=text)])


def install(mcp) -> None:
    """Register the gateway and trim tools/list per request. Call once,
    after every other tool is registered.

    Reaches FastMCP's lowlevel server through mcp._mcp_server: the handler
    table on it (request_handlers) is public API, the attribute holding it is
    not. mcp is pinned to 1.22.0 in pyproject.toml, and
    tests/test_tool_gateway.py fails loudly if either handler moves.
    """
    server = mcp._mcp_server

    @mcp.tool(description=MORE_TOOLS_DESCRIPTION)
    async def more_tools(query: str = "") -> dict:
        needle = query.strip().lower()
        mode = requested_mode(server)
        found = []
        for tool in await mcp.list_tools():
            if tool.name in ESCAPE_HATCHES or is_listed(tool.name, mode):
                continue
            description = tool.description or ""
            if needle and needle not in tool.name.lower() \
                    and needle not in description.lower():
                continue
            found.append({"name": tool.name,
                          "description": description,
                          "input_schema": tool.inputSchema})
        return {"count": len(found), "tools": found}

    @mcp.tool(description=RUN_TOOL_DESCRIPTION)
    async def run_tool(name: str,
                       arguments: dict[str, Any] | None = None) -> types.CallToolResult:
        known = {tool.name for tool in await mcp.list_tools()}
        if name in ESCAPE_HATCHES or name not in known:
            return _refused("Unknown tool: " + repr(name)
                            + ". Call more_tools to see what exists.")
        if is_listed(name, requested_mode(server)):
            return _refused(repr(name) + " is in your tool list: call it "
                            "directly, not through run_tool.")
        # The SDK's own tools/call handler: same argument validation, error
        # wrapping and output handling as a direct call, because it IS one.
        handler = server.request_handlers[types.CallToolRequest]
        result = await handler(types.CallToolRequest(
            method="tools/call",
            params=types.CallToolRequestParams(name=name,
                                               arguments=arguments or {})))
        return result.root

    inner = server.request_handlers[types.ListToolsRequest]

    async def list_tools(req):
        # The inner handler refreshes the SDK's tool cache from the full
        # list; only what goes back to this client is trimmed.
        result = await inner(req)
        mode = requested_mode(server)
        listing = result.root
        tools = [t for t in listing.tools if is_listed(t.name, mode)]
        return types.ServerResult(listing.model_copy(update={"tools": tools}))

    server.request_handlers[types.ListToolsRequest] = list_tools


__all__ = ["ESCAPE_HATCHES", "HIDDEN_TOOLS", "MODE_ALL", "MODE_DEFAULT",
           "MORE_TOOLS_DESCRIPTION", "QUERY_PARAM", "RUN_TOOL_DESCRIPTION",
           "install", "is_listed", "requested_mode"]
