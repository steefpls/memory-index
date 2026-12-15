"""Similar facts shown on save, retiring one stored fact for another, and the
gardener's list of often-returned older facts (src/tools/stale.py)."""

import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tests.test_tools import _make_test_patches, _reset_state

TOPICS = ("tagline", "price", "domain", "login")


def embed(texts):
    """One axis per topic word plus a small shared one: two facts on the same
    topic are near, on different topics far. Unit length, like the model."""
    out = []
    for text in texts:
        v = [1.0 if t in text.lower() else 0.0 for t in TOPICS] + [0.3]
        norm = sum(x * x for x in v) ** 0.5
        out.append([x / norm for x in v])
    return out


class FakeCollection:
    """Chroma's get/add/upsert/delete/query over a dict, squared-L2 distance."""

    def __init__(self):
        self.rows = {}

    def add(self, ids, embeddings, documents=None, metadatas=None):
        self.rows.update(zip(ids, embeddings))

    upsert = add

    def delete(self, ids):
        for i in ids:
            self.rows.pop(i, None)

    def count(self):
        return len(self.rows)

    def get(self, ids, include=()):
        have = [i for i in ids if i in self.rows]
        return {"ids": have, "embeddings": [self.rows[i] for i in have]}

    def query(self, query_embeddings, n_results, include=(), where=None):
        ids, dists = [], []
        for q in query_embeddings:
            near = sorted((sum((a - b) ** 2 for a, b in zip(q, v)), i) for i, v in self.rows.items())
            ids.append([i for _, i in near[:n_results]])
            dists.append([d for d, _ in near[:n_results]])
        return {"ids": ids, "distances": dists}


class StaleCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.collections = {}
        get = lambda name: self.collections.setdefault(name, FakeCollection())  # noqa: E731
        self.patches = _make_test_patches(self.tmpdir) + [
            patch("src.indexer.store.get_collection", side_effect=get),
            patch("src.tools.stale.get_collection", side_effect=get),
            patch("src.indexer.store.get_embedding_function", return_value=embed),
        ]
        for p in self.patches:
            p.start()
        _reset_state()
        from src.config import create_vault
        from src.indexer.store import create_entity
        for name in ("work", "private", "other"):
            create_vault(name)
        self.old_name = create_entity("PropertyMatchPro", "project", "work")
        self.new_name = create_entity("ANJU", "project", "work")

    def tearDown(self):
        from tests.support import close_sqlite
        close_sqlite()
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def add(self, entity, text, days_ago=0):
        from src.indexer.store import add_observation
        when = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
        return add_observation(entity.id, text, created_at=when)


class TestSaveShowsSimilarFacts(StaleCase):
    def save(self, text, **kw):
        from src.tools.entities import tool_add_observation
        return tool_add_observation("ANJU", text, vault="work", **kw)

    def test_the_fact_it_replaces_is_shown_from_another_entity(self):
        old = self.add(self.old_name, "The tagline is 'Tell ANJU your life'")
        answer = self.save("The tagline became 'Ask ANJU'")
        self.assertIn(f"obs={old.id} [PropertyMatchPro,", answer)
        self.assertIn("supersede_observation(old_id, new_id=", answer)

    def test_nothing_is_said_when_nothing_is_close(self):
        self.add(self.old_name, "The price is S$150")
        self.assertNotIn("similar", self.save("The tagline became 'Ask ANJU'"))

    def test_a_retired_fact_is_not_shown(self):
        old = self.add(self.old_name, "The tagline is A")
        answer = self.save("The tagline is B", supersedes=old.id)
        self.assertIn(f"supersedes={old.id}", answer)
        self.assertNotIn("similar", answer)

    def test_another_vaults_fact_is_never_shown(self):
        from src.indexer.store import create_entity
        secret = create_entity("Steven", "person", "private")
        self.add(secret, "The login is written on a card")
        self.assertNotIn("card", self.save("The login moved to magic links"))

    def test_a_supersede_that_did_not_happen_is_said_so(self):
        answer = self.save("The tagline is B", supersedes="nope")
        self.assertIn("'nope' was NOT superseded", answer)
        self.assertNotIn("supersedes=nope", answer)

    def test_a_batch_shows_stored_facts_not_its_own(self):
        from src.tools.entities import tool_add_observations
        old = self.add(self.old_name, "The tagline is A")
        answer = tool_add_observations("ANJU", ["The tagline is B", "The tagline font is serif"], "work")
        self.assertEqual(answer.count("obs="), 1)
        self.assertIn(f"obs={old.id}", answer)

    def test_a_failed_lookup_never_fails_the_save(self):
        with patch("src.tools.stale.get_collection", side_effect=RuntimeError("chroma down")):
            self.assertIn("Observation added to 'ANJU'", self.save("The tagline is B"))


class TestSupersedeObservation(StaleCase):
    def run_tool(self, old, new):
        from src.tools.stale import tool_supersede_observation
        return tool_supersede_observation(old, new)

    def test_it_retires_the_old_fact_and_survives_a_reload(self):
        import src.indexer.store as store
        old, new = self.add(self.old_name, "The tagline is A"), self.add(self.new_name, "The tagline is B")
        self.assertIn("Superseded", self.run_tool(old.id, new.id))
        rows = {o["id"]: o for o in store.db.load_entities_observations()[1]}
        self.assertEqual(rows[old.id]["superseded_by"], new.id)
        self.assertTrue(rows[old.id]["superseded_at"])

    def test_what_it_refuses(self):
        from src.indexer.store import create_entity
        a, b = self.add(self.old_name, "The tagline is A"), self.add(self.new_name, "The tagline is B")
        c = self.add(self.new_name, "The tagline is C")
        other = self.add(create_entity("X", "project", "other"), "The tagline is D")
        self.assertIn("not found", self.run_tool(a.id, "nope"))
        self.assertIn("itself", self.run_tool(a.id, a.id))
        self.assertIn("different vaults", self.run_tool(a.id, other.id))
        self.run_tool(a.id, b.id)
        self.assertIn("already superseded", self.run_tool(a.id, c.id))
        # b -> a would close a loop: a is no longer a current fact.
        self.assertIn("use the current fact", self.run_tool(b.id, a.id))
        self.assertFalse(b.is_superseded)


class TestStaleCandidates(StaleCase):
    def list(self, **kw):
        from src.tools.stale import tool_stale_candidates
        return tool_stale_candidates(**kw)

    def test_often_returned_old_facts_come_first_then_rest_for_a_while(self):
        from src.tools.stale import record_hits
        price = self.add(self.old_name, "The price is S$100", days_ago=90)
        tag = self.add(self.old_name, "The tagline is A", days_ago=90)
        self.add(self.new_name, "The price is S$150")
        new_tag = self.add(self.new_name, "The tagline is B")
        record_hits([price.id, tag.id])
        record_hits([tag.id])
        text = self.list()
        self.assertLess(text.index(tag.id), text.index(price.id))
        self.assertIn("returned 2x", text)
        self.assertIn(f"newer: obs={new_tag.id}", text)
        self.assertIn("No stale candidates", self.list())

    def test_recent_retired_and_uncontested_facts_are_left_out(self):
        from src.indexer.store import supersede_observation
        from src.tools.stale import record_hits
        recent = self.add(self.old_name, "The price is S$100", days_ago=2)
        retired = self.add(self.old_name, "The tagline is A", days_ago=90)
        alone = self.add(self.old_name, "The login is a magic link", days_ago=90)
        self.add(self.new_name, "The price is S$150")
        supersede_observation(retired.id, self.add(self.new_name, "The tagline is B").id)
        record_hits([recent.id, retired.id, alone.id])
        self.assertIn("No stale candidates", self.list())

    def test_limit_leaves_the_rest_for_next_time(self):
        from src.tools.stale import record_hits
        olds = [self.add(self.old_name, f"The {t} is old", days_ago=90) for t in TOPICS]
        for t in TOPICS:
            self.add(self.new_name, f"The {t} is new")
        record_hits([o.id for o in olds])
        self.assertEqual(self.list(limit=3).count("returned 1x"), 3)
        self.assertEqual(self.list(limit=3).count("returned 1x"), 1)

    def test_private_facts_are_not_listed_for_anyone_but_the_owner(self):
        from src import access
        from src.indexer.store import create_entity
        from src.tools.stale import record_hits
        me = create_entity("Steven", "person", "private")
        old = self.add(me, "The login is on a card", days_ago=90)
        self.add(me, "The login is in the safe")
        record_hits([old.id])
        with access.as_verdict(access.Verdict(False, "test")):
            self.assertIn("No stale candidates", self.list())
        self.assertIn("card", self.list())


if __name__ == "__main__":
    unittest.main()
