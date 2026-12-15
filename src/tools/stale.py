"""Facts that have been overtaken: noticed when the new one is saved, and
looked for nightly among the facts search returns most.

Measured 2026-12-15 on the `work` vault: of 80 facts older than 30 days that
real searches had returned, 6 were wrong and 13 partly out of date, because
the fact that replaced them was saved without retiring them. All 1,243 past
replacements were within one entity; a replacement filed under another entity
(a product's old and new name) was never linked.

related_note() closes that at the source. Of those 1,243 replaced facts, the
old one was among the new one's RELATED_N nearest 96.5% of the time, and
92.4% with RELATED_MIN_SIM applied, at which an ordinary save shows 1.25
facts on average and 40% of saves show none.
"""

import logging
from datetime import datetime, timedelta, timezone

from src.config import VAULTS, get_vault
from src.indexer import db
from src.indexer.embedder import get_collection
from src.indexer.store import get_entity, get_observation

logger = logging.getLogger(__name__)

RELATED_N = 3
RELATED_MIN_SIM = 0.75
# A batch of facts shows at most this many similar ones in all.
RELATED_MAX_BATCH = 8
_CLIP = 220

HIT_WINDOW_DAYS = 30
MIN_AGE_DAYS = 30
RECHECK_DAYS = 60


def _similar(vault: str, obs_ids: list[str], per_fact: int, min_sim: float,
             fetch: int = 30) -> dict[str, list[tuple[float, object, object]]]:
    """{observation id: [(similarity, observation, entity), ...]} of the
    nearest active facts in the same vault, from the vectors already stored."""
    cfg = get_vault(vault)
    if cfg is None or not obs_ids:
        return {}
    collection = get_collection(cfg.collection_name)
    got = collection.get(ids=obs_ids, include=["embeddings"])
    ids = list(got["ids"])
    if not ids:
        return {}
    # Superseded rows keep their vectors, so ask for more than are shown.
    res = collection.query(query_embeddings=got["embeddings"],
                           n_results=fetch + len(obs_ids), include=["distances"])
    out: dict[str, list] = {}
    for oid, near, dists in zip(ids, res["ids"], res["distances"]):
        rows = []
        for other, dist in zip(near, dists):
            # Chroma's default distance is squared L2; on unit vectors that
            # is 2 - 2*cosine.
            sim = 1 - dist / 2
            if sim < min_sim or len(rows) >= per_fact:
                break
            if other == oid:
                continue
            obs = get_observation(other)
            ent = get_entity(obs.entity_id) if obs else None
            if obs is None or ent is None or obs.is_superseded:
                continue
            rows.append((sim, obs, ent))
        out[oid] = rows
    return out


def _line(obs, ent, clip: int = _CLIP) -> str:
    text = " ".join((obs.content or "").split())
    if len(text) > clip:
        text = text[:clip].rsplit(" ", 1)[0] + " …"
    return f"obs={obs.id} [{ent.name}, {(obs.created_at or '')[:10]}] {text}"


def related_note(vault: str, created: list) -> str:
    """What to append to a save's answer: the closest facts already stored,
    and how to retire the ones the new fact replaces. '' when nothing is
    close, or when the lookup fails: a save never fails over this."""
    try:
        new_ids = {o.id for o in created}
        near = _similar(vault, [o.id for o in created], RELATED_N + len(new_ids) - 1,
                        RELATED_MIN_SIM)
        best: dict[str, tuple] = {}
        for obs in created:
            rows = [r for r in near.get(obs.id, []) if r[1].id not in new_ids][:RELATED_N]
            for sim, old, ent in rows:
                if old.id not in best or sim > best[old.id][0]:
                    best[old.id] = (sim, old, ent, obs.id)
        if not best:
            return ""
        shown = sorted(best.values(), key=lambda r: -r[0])[:RELATED_MAX_BATCH]
        many = len(created) > 1
        lines = [f"  {_line(old, ent)}" + (f"  (near {new_id})" if many else "")
                 for _, old, ent, new_id in shown]
        by = "<new id>" if many else created[0].id
        return ("\nAlready stored and similar. If the new fact makes one of these wrong today, "
                f"retire it: supersede_observation(old_id, new_id={by}). "
                "Leave it when both are still true.\n" + "\n".join(lines))
    except Exception as e:  # noqa: BLE001 -- advice, never a reason to fail a save
        logger.warning("Similar-fact lookup failed: %s", str(e)[:200])
        return ""


def tool_supersede_observation(old_id: str, new_id: str) -> str:
    """Retire one stored fact in favour of another (see server.py)."""
    from src.indexer.store import supersede_observation
    ok, message = supersede_observation(old_id.strip(), new_id.strip())
    return message if ok else f"Error: {message}"


def record_hits(observation_ids: list[str]) -> None:
    """Count what a search returned, per day. Never raises."""
    try:
        db.add_search_hits(observation_ids, datetime.now(timezone.utc).date().isoformat())
    except Exception as e:  # noqa: BLE001 -- a counter, never a failed search
        logger.warning("Could not count search hits: %s", str(e)[:200])


def tool_stale_candidates(vault: str = "", limit: int = 10) -> str:
    """The most-returned older facts with newer similar ones (see server.py)."""
    from src import access
    limit = min(max(limit, 1), 30)
    if vault and vault not in VAULTS:
        return f"Error: Unknown vault '{vault}'. Use list_vaults() to see available vaults."
    names = {vault} if vault else {v for v in VAULTS if not access.is_hidden(v)}
    now = datetime.now(timezone.utc)
    old_before = (now - timedelta(days=MIN_AGE_DAYS)).isoformat()
    since = (now - timedelta(days=HIT_WINDOW_DAYS)).date().isoformat()
    recheck = (now - timedelta(days=RECHECK_DAYS)).isoformat()

    blocks, checked = [], []
    for oid, hits in db.top_search_hits(since, checked_before=recheck):
        if len(blocks) >= limit:
            break
        obs = get_observation(oid)
        ent = get_entity(obs.entity_id) if obs else None
        if (obs is None or ent is None or obs.is_superseded or ent.vault not in names
                or (obs.created_at or "") >= old_before):
            continue
        try:
            rows = _similar(ent.vault, [oid], 12, 0.7).get(oid, [])
        except Exception as e:  # noqa: BLE001
            return f"Error: similar-fact lookup failed: {str(e)[:200]}"
        newer = [r for r in rows if (r[1].created_at or "") > (obs.created_at or "")][:4]
        checked.append(oid)
        if not newer:
            continue  # nothing later is close: no evidence against it
        blocks.append("\n".join(
            [f"{len(blocks) + 1}. returned {hits}x, {ent.vault}: {_line(obs, ent, 500)}"]
            + [f"     newer: {_line(o, e, 300)}" for _, o, e in newer]))
    db.mark_checked(checked, now.isoformat())
    if not blocks:
        return "No stale candidates: no often-returned older fact has a newer similar one left to check."
    return (f"{len(blocks)} older fact(s) search returns most, each with newer similar facts. Where a newer "
            "one makes the old one wrong today: supersede_observation(old_id, new_id). Otherwise leave it. "
            f"These won't be listed again for {RECHECK_DAYS} days.\n\n" + "\n\n".join(blocks))
