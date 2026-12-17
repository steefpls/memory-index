"""Tests for the DeepSeek judge in search (src/indexer/judge.py): it orders
results by its ratings, private facts are never sent, every failure falls
back to the local gate's answer, and the Go key is found where OpenCode
keeps it. No test reaches the network: conftest gives every test no key,
and these give a fake key and a fake answer."""

import json
import os
import re
import sqlite3
import sys
import time
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import src.indexer.judge as judge  # noqa: E402
from tests.test_rerank_gate import FakeGate, GateTestCase  # noqa: E402
from tests.test_search import TEST_THRESHOLDS, FakeCollection, _row  # noqa: E402

_FACT = re.compile(r"^\[(\d+)\] \(([^)]*)\) (.*)$", re.M)


class FakeGo:
    """Stands in for judge._post. Rates each fact by the first keyword of its
    text found in `ratings` (else 0) and keeps every request it was sent."""

    def __init__(self, ratings=None, fail=None, delay=0.0, answer=None):
        self.ratings = ratings or {}
        self.fail = fail
        self.delay = delay
        self.answer = answer
        self.calls = []

    def __call__(self, body, key, timeout):
        self.calls.append((body, key))
        if self.delay:
            time.sleep(self.delay)
        if callable(self.fail):
            self.fail(key)
        elif self.fail is not None:
            raise self.fail
        if self.answer is not None:
            return self.answer
        out = {num: next((s for k, s in self.ratings.items() if k in text), 0)
               for num, _, text in _FACT.findall(self.sent_text(-1))}
        return "```json\n" + json.dumps(out) + "\n```"

    def sent_text(self, i=0):
        return self.calls[i][0]["messages"][1]["content"]


ROWS = [
    _row("o1", "e1", 0.10, "alpha fact"),
    _row("o2", "e1", 0.20, "beta fact"),
    _row("o3", "e2", 0.30, "gamma fact"),
    _row("o4", "e2", 0.40, "delta fact"),
    _row("o5", "e3", 1.20, "epsilon fact"),
]
GATE = {"alpha": 0.05, "beta": 0.9, "gamma": 0.2, "delta": 0.01, "epsilon": 0.6}
# What the local gate returns for ROWS (tests/test_rerank_gate.py TestGateOrder).
LOCAL = ["o2", "o3", "o5"]
RATINGS = {"alpha": 3, "beta": 1, "gamma": 0, "delta": 2, "epsilon": 2}


class JudgeTestCase(GateTestCase):
    rows = ROWS
    keys = ("test-key",)

    def make_go(self):
        return FakeGo(RATINGS)

    def make_gate(self):
        return FakeGate(GATE)

    def setUp(self):
        self.gate = self.make_gate()
        super().setUp()
        self.go = self.make_go()
        self.judge_patches = [
            patch.object(judge, "_keys", lambda: list(self.keys)),
            patch.object(judge, "_post", self.go),
            patch.dict(os.environ, {"MEMORY_INDEX_JUDGE": "on", "MEMORY_INDEX_JUDGE_TIMEOUT": "5"}),
        ]
        for p in self.judge_patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.judge_patches):
            p.stop()
        super().tearDown()

    def search_text(self, **kwargs):
        from src.tools.search import search_memory
        return search_memory("a query", **kwargs)


class TestJudgeRanks(JudgeTestCase):
    def test_orders_by_rating_drops_zero_and_breaks_ties_by_vector_rank(self):
        # alpha 3; delta and epsilon 2 (delta nearer); beta 1; gamma 0 dropped.
        self.assertEqual(self.ids(vault="test"), ["o1", "o4", "o5", "o2"])

    def test_json_names_the_ranker_and_each_rating(self):
        payload = self.search_json(vault="test")
        self.assertEqual(payload["ranked_by"], judge.MODEL)
        self.assertEqual([r["judge"] for r in payload["results"]], [3, 2, 2, 1])

    def test_caps_at_n_results(self):
        self.assertEqual(self.ids(vault="test", n_results=2), ["o1", "o4"])

    def test_one_call_with_every_candidate_its_entity_and_date(self):
        self.search_json(vault="test")
        self.assertEqual(len(self.go.calls), 1)
        facts = _FACT.findall(self.go.sent_text())
        self.assertEqual(len(facts), 5)
        self.assertIn(("2026-01-01", "technology: E1 | alpha fact"),
                      {(d, t) for _, d, t in facts})
        self.assertIn("Search query: a query", self.go.sent_text())

    def test_order_shown_is_the_same_for_the_same_query(self):
        self.search_json(vault="test")
        self.search_json(vault="test")
        self.assertEqual(self.go.sent_text(0), self.go.sent_text(1))

    def test_request_is_flash_without_thinking(self):
        self.search_json(vault="test")
        body, key = self.go.calls[0]
        self.assertEqual(body["model"], "deepseek-v4.1-flash")
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 64 + 12 * 5)
        self.assertEqual(key, "test-key")

    def test_gate_still_runs_for_the_fallback(self):
        self.search_json(vault="test")
        self.assertTrue(self.gate.calls)


class TestNothingAnswers(JudgeTestCase):
    def make_go(self):
        return FakeGo({"alpha": 1, "beta": 1})

    def test_only_same_topic_ratings_is_no_match(self):
        self.assertEqual(self.search_text(vault="test"), "No memory matches 'a query'.")


class TestFallsBackToTheGate(JudgeTestCase):
    def assertLocal(self, **kwargs):
        payload = self.search_json(vault="test", **kwargs)
        self.assertEqual([r["observation_id"] for r in payload["results"]], LOCAL)
        self.assertEqual(payload["ranked_by"], "minilm")
        self.assertTrue(all(r["judge"] is None for r in payload["results"]))

    def test_error(self):
        self.go.fail = RuntimeError("HTTP 500")
        self.assertLocal()

    def test_timeout(self):
        os.environ["MEMORY_INDEX_JUDGE_TIMEOUT"] = "0.5"
        self.go.delay = 2.0
        t0 = time.monotonic()
        self.assertLocal()
        self.assertLess(time.monotonic() - t0, 1.8)

    def test_answer_with_no_json(self):
        self.go.answer = "Fact 1 looks most useful."
        self.assertLocal()

    def test_answer_rating_too_few_facts(self):
        self.go.answer = '{"1": 3, "2": 2}'
        self.assertLocal()

    def test_switched_off(self):
        os.environ["MEMORY_INDEX_JUDGE"] = "off"
        self.assertLocal()
        self.assertEqual(self.go.calls, [])

    def test_no_key(self):
        self.keys = ()
        self.assertLocal()
        self.assertEqual(self.go.calls, [])

    def test_history_search_stays_local(self):
        self.assertLocal(include_superseded=True)
        self.assertEqual(self.go.calls, [])


class TestUnauthorizedKey(JudgeTestCase):
    keys = ("stale-key", "live-key")

    def tearDown(self):
        judge._bad_keys.pop("stale-key", None)
        super().tearDown()

    def test_401_moves_to_the_next_key(self):
        def fail(key):
            if key == "stale-key":
                raise judge._Unauthorized()
        self.go.fail = fail
        self.assertEqual(self.ids(vault="test"), ["o1", "o4", "o5", "o2"])
        self.assertEqual([k for _, k in self.go.calls], ["stale-key", "live-key"])
        self.assertIn("stale-key", judge._bad_keys)


class TestPrivateFactsStayLocal(JudgeTestCase):
    work_rows = ROWS[:3]
    private_rows = [
        _row("p1", "pe1", 0.15, "secret diary entry", vault="private"),
        _row("p2", "pe1", 0.25, "private note entry", vault="private"),
        _row("p3", "pe2", 0.35, "private noise entry", vault="private"),
    ]
    rows = work_rows + private_rows

    def make_gate(self):
        return FakeGate({**GATE, "secret": 0.97, "note": 0.6, "noise": 0.01})

    def setUp(self):
        super().setUp()
        from src.tools.search import _calibration_cache
        _calibration_cache["private"] = dict(TEST_THRESHOLDS)
        self.collections["test"] = FakeCollection(list(self.work_rows))
        self.collections["private"] = FakeCollection(list(self.private_rows))
        vaults = patch("src.tools.search.VAULTS", {"test": object(), "private": object()})
        vaults.start()
        self.patches.insert(0, vaults)  # stopped before the base class's VAULTS patch

    def test_private_text_is_never_sent(self):
        self.search_json()
        sent = self.go.sent_text()
        self.assertEqual(len(_FACT.findall(sent)), 3)
        for word in ("secret", "diary", "private"):
            self.assertNotIn(word, sent)

    def test_private_facts_rank_by_their_gate_score(self):
        payload = self.search_json()
        got = {r["observation_id"]: r["judge"] for r in payload["results"]}
        # secret 0.97 -> 3, note 0.6 -> 2, noise 0.01 -> dropped;
        # alpha 3, beta 1, gamma 0 from the judge.
        self.assertEqual(got, {"p1": 3, "o1": 3, "p2": 2, "o2": 1})
        self.assertEqual([r["observation_id"] for r in payload["results"]], ["o1", "p1", "p2", "o2"])

    def test_private_only_search_never_calls(self):
        payload = self.search_json(vault="private")
        self.assertEqual(self.go.calls, [])
        self.assertEqual(payload["ranked_by"], "minilm")


class TestExactStringHits(JudgeTestCase):
    # Weak vector results (all LOW), so the keyword scan runs and its hit,
    # outside the vector window, is rated beside the pool.
    rows = [
        _row("o1", "e1", 1.10, "alpha fact"),
        _row("o2", "e2", 1.20, "beta fact"),
        _row("k1", "hid", 0.50, "the words a query appear here"),
    ]
    hidden_entities = ("hid",)

    def make_go(self):
        return FakeGo({"a query": 3, "alpha": 2})

    def setUp(self):
        super().setUp()
        # BM25 would also find "query" and fetch the hit's vector; here it
        # finds nothing, as when a hit sits below BM25's top 10.
        bm25 = patch("src.tools.lexical.search", return_value=[])
        bm25.start()
        self.patches.append(bm25)

    def test_keyword_hit_is_rated_and_ranked(self):
        payload = self.search_json(vault="test")
        res = payload["results"]
        self.assertEqual([r["observation_id"] for r in res], ["k1", "o1"])
        self.assertEqual(res[0]["confidence"], "KEYWORD")
        self.assertTrue(res[0]["keyword_match"])


class TestKeysAndDeadline(unittest.TestCase):
    def tearDown(self):
        judge._bad_keys.pop("k1", None)

    def test_a_401_key_is_skipped_for_a_while_not_for_good(self):
        judge._bad_keys["k1"] = 100.0
        self.assertEqual(judge._usable(["k1", "k2"], 100.0 + judge._BAD_KEY_S - 1), ["k2"])
        self.assertEqual(judge._usable(["k1", "k2"], 100.0 + judge._BAD_KEY_S), ["k1", "k2"])

    def test_a_call_past_its_deadline_is_not_sent(self):
        go = FakeGo(RATINGS)
        with patch.object(judge, "_post", go):
            self.assertIsNone(judge._rate({}, ["o1"], ["k"], time.monotonic() - 1))
        self.assertEqual(go.calls, [])

    def test_the_call_gets_only_the_time_left(self):
        seen = []

        def post(body, key, timeout):
            seen.append(timeout)
            return '{"1": 3}'
        with patch.object(judge, "_post", post):
            self.assertEqual(judge._rate({}, ["o1"], ["k"], time.monotonic() + 2.0), {"o1": 3})
        self.assertTrue(0 < seen[0] <= 2.0)


class TestPromptAndParse(unittest.TestCase):
    def test_prompt_caps_long_facts(self):
        text = judge.prompt("q", [("project: X\n" + "y" * 2000, "2026-12-01")], "2026-12-17")
        line = [l for l in text.splitlines() if l.startswith("[1]")][0]
        self.assertTrue(line.endswith(" ..."))
        self.assertLess(len(line), judge.CAP_CHARS + 40)
        self.assertIn("Today is 2026-12-17.", text)

    def test_parse_reads_fenced_json_and_ignores_bad_entries(self):
        got = judge.parse('Sure.\n```json\n{"1": 3, "2": "1", "3": 7, "9": 2, "x": 1}\n```', 3)
        self.assertEqual(got, {1: 3, 2: 1})

    def test_parse_no_json(self):
        self.assertIsNone(judge.parse("no ratings here", 3))


class TestReadKeys(unittest.TestCase):
    """judge._read_keys, as orchestrator-hub's opencode_usage reads them."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.home = Path(self.tmp.name)
        self.base = self.home / ".local" / "share" / "opencode"
        self.base.mkdir(parents=True)
        self.patches = [patch.object(Path, "home", classmethod(lambda cls: self.home)),
                        patch.dict(os.environ, {}, clear=False)]
        for p in self.patches:
            p.start()
        os.environ.pop("OPENCODE_GO_API_KEY", None)

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def write_db(self, rows):
        conn = sqlite3.connect(self.base / "opencode.db")
        conn.execute("CREATE TABLE credential (id TEXT, integration_id TEXT, label TEXT, value TEXT, time_updated INTEGER)")
        conn.executemany("INSERT INTO credential VALUES (?, ?, '', ?, ?)", rows)
        conn.commit()
        conn.close()

    def test_none(self):
        self.assertEqual(judge._read_keys(), [])

    def test_env_then_db_then_auth_json(self):
        os.environ["OPENCODE_GO_API_KEY"] = "env-key"
        self.write_db([("1", "opencode-go", json.dumps({"type": "key", "key": "db-key"}), 2),
                       ("2", "opencode", json.dumps({"type": "key", "key": "zen-key"}), 3)])
        (self.base / "auth.json").write_text(json.dumps({"opencode-go": {"type": "api", "key": "auth-key"}}))
        self.assertEqual(judge._read_keys(), ["env-key", "db-key", "auth-key"])

    def test_same_key_twice_is_tried_once(self):
        self.write_db([("1", "opencode-go", json.dumps({"type": "key", "key": "k"}), 1)])
        (self.base / "auth.json").write_text(json.dumps({"opencode-go": {"key": "k"}}))
        self.assertEqual(judge._read_keys(), ["k"])

    def test_oauth_row_and_broken_auth_json_are_skipped(self):
        self.write_db([("1", "opencode-go", json.dumps({"type": "oauth", "access": "x"}), 1)])
        (self.base / "auth.json").write_text("{not json")
        self.assertEqual(judge._read_keys(), [])


if __name__ == "__main__":
    unittest.main()
