"""Searches sent together run together, through the real streamable-HTTP app
with the caller middleware, as the daemon serves it: they overlap, other
tools are answered meanwhile, and each keeps its own caller, so a search for
someone else never sees the private vault because the owner's runs beside it.
"""
import asyncio
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import access  # noqa: E402
from tests.test_private_vault import NOT_OWNER, OWNER, SECRETS, ToolTestCase  # noqa: E402
from tests.test_tool_gateway import HEADERS, PATH  # noqa: E402

EMBED = "src.tools.search._get_query_embeddings_with_guard"
VECTOR = [[0.1] * 8]
WAIT_S = 5


class TestParallelSearch(ToolTestCase):
    def serve(self, client_code):
        """Run `client_code(post)` against the app; post(name, args, who) is
        one tools/call POST on its own connection, returning its text."""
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

            async def post(name, args, who="owner"):
                transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50123))
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1",
                                             timeout=30) as http:
                    r = await http.post(PATH, headers={**HEADERS, "x-who": who}, json={
                        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                        "params": {"name": name, "arguments": args}})
                self.assertEqual(r.status_code, 200, r.text)
                return "".join(c.get("text", "") for c in r.json()["result"]["content"])

            async with mcp.session_manager.run():
                return await client_code(post)

        def decide(peer, headers, **kw):
            return OWNER if headers.get("x-who") == "owner" else NOT_OWNER

        with patch("src.requester.decide", side_effect=decide):
            access.serving(True)
            try:
                return asyncio.run(run())
            finally:
                access.serving(False)

    def test_searches_sent_together_overlap(self):
        # Each search waits inside its embed until all three are there.
        together = threading.Barrier(3)

        def embed(query):
            together.wait(WAIT_S)
            return VECTOR

        async def client(post):
            return await asyncio.gather(*(post("search_memory", {"query": "Steve", "vault": "work"})
                                          for _ in range(3)))
        with patch(EMBED, side_effect=embed):
            for out in self.serve(client):
                self.assertIn("short replies", out)

    def test_other_tools_are_answered_during_a_search(self):
        searching, finish = threading.Event(), threading.Event()
        finished_in_time = []

        def embed(query):
            searching.set()
            finished_in_time.append(finish.wait(WAIT_S))
            return VECTOR

        async def client(post):
            search = asyncio.create_task(post("search_memory", {"query": "Steve", "vault": "work"}))
            while not searching.is_set():
                await asyncio.sleep(0.01)
            vaults = await post("list_vaults", {})
            finish.set()
            return vaults, await search
        with patch(EMBED, side_effect=embed):
            vaults, found = self.serve(client)
        self.assertEqual(finished_in_time, [True])
        self.assertIn("work", vaults)
        self.assertIn("short replies", found)

    def test_each_search_keeps_its_own_caller(self):
        together = threading.Barrier(4)

        def embed(query):
            together.wait(WAIT_S)
            return VECTOR

        async def client(post):
            return await asyncio.gather(*(
                post("search_memory", {"query": "Steve", "output_format": "json"}, who)
                for who in ("owner", "other", "owner", "other")))
        with patch(EMBED, side_effect=embed):
            mine, theirs, mine2, theirs2 = self.serve(client)
        for out in (mine, mine2):
            self.assertIn("knee", out)
        for out in (theirs, theirs2):
            self.assertIn("short replies", out)
            for secret in SECRETS:
                self.assertNotIn(secret, out)

    def test_someone_else_is_refused_the_private_vault(self):
        async def client(post):
            return await post("search_memory", {"query": "knee", "vault": "private"}, "other")
        self.assertIn("only for Steve", self.serve(client))

    def test_search_is_marked_read_only_so_claude_code_sends_it_in_parallel(self):
        tools = {t.name: t for t in asyncio.run(self.s.mcp.list_tools())}
        self.assertTrue(tools["search_memory"].annotations.readOnlyHint)
        self.assertEqual(tools["search_memory"].inputSchema["properties"]["n_results"]["default"], 15)
        self.assertIn("Semantic memory search", tools["search_memory"].description)
        self.assertIsNone(tools["add_observation"].annotations)


class TestTokenizerIsSharedSafely(unittest.TestCase):
    def test_one_thread_at_a_time(self):
        """The Rust tokenizer raises "Already borrowed" when a second thread
        sets its padding or truncation during an encode."""
        import numpy as np
        from src.indexer.embedder import GemmaEmbedder

        busy = threading.Lock()
        clashes = []

        def tokenizer(texts, **kw):
            if not busy.acquire(blocking=False):
                clashes.append(1)
                raise RuntimeError("Already borrowed")
            try:
                threading.Event().wait(0.002)
                ids = [[1, 2]] * len(texts)
                return {"input_ids": np.array(ids), "attention_mask": np.array(ids)}
            finally:
                busy.release()

        e = GemmaEmbedder.__new__(GemmaEmbedder)
        e._tokenizer = tokenizer
        e._ort_session = object()
        e._run = lambda feed: [np.zeros((len(feed["input_ids"]), 4))]
        errors = []

        def work():
            try:
                for _ in range(10):
                    e.embed_queries(["a query"])
                    e(["one", "two"])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
        threads = [threading.Thread(target=work) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual((clashes, errors), ([], []))


if __name__ == "__main__":
    unittest.main()
