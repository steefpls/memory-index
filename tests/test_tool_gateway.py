"""The default tool list, ?tools=all, and the more_tools / run_tool gateway
(src/tool_gateway.py), through the real streamable-HTTP app with the caller
middleware, as the daemon serves it.

    uv run --extra dev python -m pytest -q tests/test_tool_gateway.py
"""
import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import access, tool_gateway  # noqa: E402
from tests.test_private_vault import NOT_OWNER, OWNER, REFUSED, ToolTestCase  # noqa: E402

HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
PATH = "/mcp/keykeykeykey"


class TestToolGateway(ToolTestCase):
    def rpc(self, calls, verdict=OWNER, query=""):
        """Each (method, params) in `calls` as one POST to PATH + query; the
        JSON-RPC results, in order."""
        import httpx
        from mcp.server.transport_security import TransportSecuritySettings
        from src import inflight

        async def run():
            mcp = self.s.mcp
            mcp.settings.streamable_http_path = PATH
            mcp.settings.json_response = True
            mcp.settings.stateless_http = True
            mcp.settings.transport_security = TransportSecuritySettings(
                enable_dns_rebinding_protection=False)
            mcp._session_manager = None
            app = inflight.wrap(mcp, wrap_app=access.CallerMiddleware)
            transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50123))
            out = []
            async with mcp.session_manager.run(), \
                    httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
                for i, (method, params) in enumerate(calls):
                    r = await http.post(PATH + query, headers=HEADERS, json={
                        "jsonrpc": "2.0", "id": i + 1, "method": method, "params": params})
                    self.assertEqual(r.status_code, 200, r.text)
                    out.append(r.json()["result"])
            return out

        with patch("src.requester.decide", return_value=verdict):
            access.serving(True)
            try:
                return asyncio.run(run())
            finally:
                access.serving(False)

    def names(self, query=""):
        return [t["name"] for t in self.rpc([("tools/list", {})], query=query)[0]["tools"]]

    def call(self, name, arguments, verdict=OWNER, query=""):
        result = self.rpc([("tools/call", {"name": name, "arguments": arguments})],
                          verdict=verdict, query=query)[0]
        return result, "".join(c.get("text", "") for c in result["content"])

    def all_names(self):
        return [t.name for t in asyncio.run(self.s.mcp.list_tools())]

    # -- lists --------------------------------------------------------------

    def test_hidden_names_are_real_tools(self):
        self.assertLessEqual(set(tool_gateway.HIDDEN_TOOLS), set(self.all_names()))
        self.assertEqual(len(tool_gateway.HIDDEN_TOOLS), 10)
        for kept in ("search_memory", "add_observation", "get_entity", "create_entity",
                     "list_vaults", "memory_status", "run_librarian", "merge_entities",
                     "delete_entity", "point_in_time", "get_temporal_neighbors"):
            self.assertNotIn(kept, tool_gateway.HIDDEN_TOOLS)
        for words in ("vault admin", "re-embedding", "vacuum_store", "graph analysis"):
            self.assertIn(words, tool_gateway.MORE_TOOLS_DESCRIPTION)

    def test_the_plain_url_lists_all_but_the_hidden_tools_plus_the_gateway(self):
        everything = self.all_names()
        for query in ("", "?tools=core", "?tools=bogus"):
            self.assertEqual(self.names(query),
                             [n for n in everything if n not in tool_gateway.HIDDEN_TOOLS], query)
        self.assertEqual(len(self.names()), len(everything) - 10)

    def test_tools_all_lists_everything_without_the_gateway(self):
        self.assertEqual(self.names("?tools=all"),
                         [n for n in self.all_names() if n not in tool_gateway.ESCAPE_HATCHES])

    # -- the gateway --------------------------------------------------------

    def test_every_hidden_tool_is_listed_by_more_tools_and_reached_by_run_tool(self):
        result, text = self.call("more_tools", {})
        listed = json.loads(text)["tools"]
        self.assertEqual({t["name"] for t in listed}, set(tool_gateway.HIDDEN_TOOLS))
        # Each tool's body swapped for a stub: a call that answers with the
        # stub's words reached that very tool through its own argument model.
        tools = self.s.mcp._tool_manager._tools
        dummy = {"string": "x", "integer": 0, "number": 0, "boolean": False,
                 "array": [], "object": {}}
        for entry in listed:
            name = entry["name"]
            schema = entry["input_schema"]
            args = {k: dummy.get(schema["properties"][k].get("type"), "x")
                    for k in schema.get("required", [])}
            with patch.object(tools[name], "fn", lambda *a, _n=name, **k: f"stub {_n} ran"):
                result, text = self.call("run_tool", {"name": name, "arguments": args})
            self.assertFalse(result.get("isError"), (name, text))
            self.assertEqual(text, f"stub {name} ran")

    def test_more_tools_filters_by_name_and_description(self):
        _, text = self.call("more_tools", {"query": "_VAULT"})
        found = json.loads(text)["tools"]
        self.assertLessEqual({"create_vault", "delete_vault", "export_vault", "import_vault"},
                             {t["name"] for t in found})
        for t in found:
            self.assertIn("_vault", (t["name"] + t["description"]).lower())
        _, text = self.call("more_tools", {"query": "pagerank"})
        self.assertIn("analyze_graph", {t["name"] for t in json.loads(text)["tools"]})
        _, text = self.call("more_tools", {"query": "zzz no such words"})
        self.assertEqual(json.loads(text)["count"], 0)

    def test_run_tool_refuses_a_listed_tool_and_an_unknown_one(self):
        for query in ("", "?tools=all"):
            result, text = self.call("run_tool", {"name": "list_vaults", "arguments": {}},
                                     query=query)
            self.assertTrue(result.get("isError"))
            self.assertIn("call it directly", text)
        result, text = self.call("run_tool", {"name": "no_such_tool", "arguments": {}})
        self.assertTrue(result.get("isError"))
        self.assertIn("Unknown tool", text)

    def test_the_private_vault_is_guarded_through_run_tool_too(self):
        args = {"vault": "private", "output_path": self.tmpdir}
        _, text = self.call("run_tool", {"name": "export_vault", "arguments": args},
                            verdict=NOT_OWNER)
        self.assertIn(REFUSED, text)
        _, text = self.call("run_tool", {"name": "export_vault", "arguments": args})
        self.assertIn("Exported", text)


if __name__ == "__main__":
    unittest.main()
