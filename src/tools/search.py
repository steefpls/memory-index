"""Observation-level semantic memory search.

The retrieval unit is the *observation*, not the entity: every matching
observation is ranked flat by calibrated relevance, gated on the calibrated
noise threshold, and returned with its entity as context. Graph expansion
(strategy="associative") is opt-in and only ever admits neighbours that score
on their own merit against the query — no fabricated distances.
"""

import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone

from src.config import VAULTS, get_vault
from src.indexer.embedder import get_collection, get_embedding_function, get_active_backend
from src.indexer.calibration import get_thresholds
from src.indexer.store import get_entity, get_observation
from src.graph.traversal import spread_activation
from src.indexer import judge, reranker

logger = logging.getLogger(__name__)

# Cache loaded calibrations
_calibration_cache: dict[str, dict] = {}
_SEARCH_INIT_GUARD_SECONDS = float(os.environ.get("MEMORY_SEARCH_INIT_TIMEOUT_SECONDS", "90"))

# Serializes the one-time embedding backend load (single CPU backend).
_search_init_lock = threading.Lock()


def invalidate_calibration_cache(vault: str | None = None) -> None:
    if vault is None:
        _calibration_cache.clear()
    else:
        _calibration_cache.pop(vault, None)


# 15, not 5 (2026-12-17, 144 labelled queries, scratch/memeval2): a topic's
# overlapping facts push answers past 5, and must-have recall went 0.53 at 5,
# 0.69 at 10, 0.77 at 15, 0.83 at 20, with junk 0.9 -> 2.5 -> 4.4 -> 6.2 a search
# (~410 -> ~1,140 tokens at 15). Larger rerankers gained at most 0.02.
DEFAULT_N_RESULTS = 15

# Without the relevance gate (src/indexer/reranker.py not loaded), the tool
# never returns fewer than this many observations when the vault has anything
# to offer, even if nothing clears the relevance threshold. Honest LOW / NO
# MATCH labels are attached so the caller can judge for themselves. With the
# gate, a query nothing answers gets one line instead: those padded hits were
# ~470 tokens of noise per miss (scratch/memeval, 2026-10-09).
MIN_RESULTS = 3

# With the gate: BM25's best this many join the gate's pool, and a fact in
# both the vector and the BM25 top RESCUE_RANK is kept whatever the gate says.
LEXICAL_POOL = 10
RESCUE_RANK = 10
_RRF_K = 60


def search_memory(query: str, vault: str = "", n_results: int = DEFAULT_N_RESULTS,
                   entity_type: str = "",
                   since: str = "", before: str = "",
                   date_axis: str = "record",
                   include_superseded: bool = False,
                   strategy: str = "semantic",
                   output_format: str = "text") -> str:
    """Semantic memory search over observations.

    Every matching observation is ranked flat by calibrated relevance (no
    dedupe-to-entity, no sampling of an entity's facts). With the relevance
    gate loaded, the vector ranking's best RERANK_POOL candidates and BM25's
    best LEXICAL_POOL are each read with the query by a cross-encoder; those
    under RERANK_MIN are dropped unless both rankings put them in their top
    RESCUE_RANK, and the rest are ordered by fusing the vector and gate ranks,
    capped at n_results; nothing passing the gate means one "no match" line.
    Meanwhile DeepSeek V4.1 Flash (src/indexer/judge.py) rates the same
    candidates side by side; when it answers in time its ratings order the
    results instead, private facts keeping their gate score on its scale.
    Without the gate, results above the calibrated noise threshold are returned,
    capped at n_results, and if fewer than 3 clear it the best 3 overall come
    back anyway with their honest confidence labels.

    Args:
        query: Natural language query describing what you're looking for.
        vault: Vault to search (empty = search all vaults).
        n_results: Most observations to return (default 15, max 30).
        entity_type: Optional entity type filter.
        since: Only include observations after this ISO date/datetime.
        before: Only include observations before this ISO date/datetime.
        date_axis: Which timestamp since/before filter on — "record" (default,
                   created_at: when the fact was written down) or "event"
                   (occurred_at when known, else created_at: when the fact
                   happened). Same semantics as query_timeline's axis.
        include_superseded: If True, include observations that have been replaced
                            by newer ones. Default False (only current facts).
        strategy: "semantic" (default — vector search only) or "associative"
                  (also probes graph neighbours of the hits, admitting only
                  those whose observations independently clear the threshold).
        output_format: "text" (default, entity-grouped) or "json" (flat list).

    Returns:
        Ranked observations with entity context, confidence band and score.
    """
    output_format = (output_format or "text").lower()
    if output_format not in {"text", "json"}:
        return "Error: output_format must be 'text' or 'json'."

    date_axis = (date_axis or "record").lower()
    if date_axis not in {"record", "event"}:
        return "Error: date_axis must be 'record' or 'event'."

    n_results = min(max(n_results, 1), 30)
    strategy = (strategy or "semantic").lower()
    if strategy not in {"associative", "semantic"}:
        strategy = "semantic"

    # Determine which vaults to search
    if vault:
        if vault not in VAULTS:
            return f"Error: Unknown vault '{vault}'. Use list_vaults() to see available vaults."
        vault_names = [vault]
    else:
        # Every vault this call may see: an all-vault search silently leaves
        # the private vault out for anyone but the owner (src/access.py).
        from src import access
        vault_names = [v for v in VAULTS.keys() if not access.is_hidden(v)]

    if not vault_names:
        return "No vaults configured. Use create_vault() to create one."

    # Get query embeddings
    try:
        query_embeddings = _get_query_embeddings_with_guard(query)
    except TimeoutError:
        return "Search backend is still initializing. Please retry in a few seconds."
    except Exception as e:
        return f"Search error: {e}"

    where_conditions = _build_where_conditions(entity_type)

    # Date bounds are applied in Python, NOT in the vector store's `where`
    # clause: `created_at` is stored as an ISO *string*, and Chroma's `$gte` /
    # `$lt` only accept numeric operands — pushing them down made every
    # date-filtered search raise inside the query and return nothing.
    if since and _parse_bound(since) is None:
        return f"Error: invalid 'since' date '{since}'. Use ISO format (YYYY-MM-DD or full ISO datetime)."
    if before and _parse_bound(before) is None:
        return f"Error: invalid 'before' date '{before}'. Use ISO format (YYYY-MM-DD or full ISO datetime)."
    date_bounds = (_parse_bound(since), _parse_bound(before), date_axis)

    # Over-fetch so the threshold gate and the min-3 rule both have material
    # to work with after superseded observations are dropped.
    fetch_count = max(n_results * 3, MIN_RESULTS * 3)
    gate = reranker.get()
    if gate is not None:
        fetch_count = max(fetch_count, reranker.RERANK_POOL)
    if date_bounds[0] is not None or date_bounds[1] is not None:
        # Post-filtering shrinks the top-k window, so widen it first.
        fetch_count = min(fetch_count * 4, 500)

    all_items: list[dict] = []
    for vault_name in vault_names:
        all_items.extend(_query_vault(
            vault_name, query_embeddings, fetch_count,
            where_conditions, include_superseded,
            date_bounds=date_bounds,
        ))

    if not all_items:
        # No vector hits at all — an exact-substring scan is the only chance.
        keyword_only = _keyword_search(
            query, vault_names, entity_type, include_superseded,
            date_bounds, exclude_ids=set(), limit=n_results,
        )
        if keyword_only:
            if output_format == "json":
                return _format_json(keyword_only, query, strategy=strategy,
                                    above_threshold_count=0)
            return _format_text(keyword_only, query, above_threshold_count=0)
        return f"No results found for '{query}'."

    ranked = _rank(all_items)
    above = [item for item in ranked if item["confidence"] != "NO MATCH"]

    # Opt-in graph expansion. Neighbours are *really* scored against the query
    # embedding and admitted only if they clear the same threshold — a graph
    # hop can surface a fact, it can never manufacture relevance.
    if strategy == "associative":
        graph_items = _score_graph_candidates(
            seed_items=above or ranked,
            query_embeddings=query_embeddings,
            where_conditions=where_conditions,
            include_superseded=include_superseded,
            fetch_count=fetch_count,
            date_bounds=date_bounds,
        )
        if graph_items:
            seen = {item["observation_id"] for item in ranked}
            fresh = [g for g in graph_items if g["observation_id"] not in seen]
            if fresh:
                ranked = _rank(ranked + fresh)
                above = [item for item in ranked if item["confidence"] != "NO MATCH"]

    gated = False
    judged: list[dict] | None = None
    if gate is not None:
        # The gate reads the vector ranking's best and BM25's best. A fact
        # both rank near the top is kept even when the gate scores it low:
        # MiniLM reads questions, and agent queries are often keyword lists
        # it scores ~0 against the very fact they name. Kept facts are ordered
        # by fusing the vector rank with the gate's. Measured on the 86
        # labelled queries against vector order and pool alone (2026-10-28,
        # scratch/memeval score.py prod_gate): must-have recall at 5 0.631 ->
        # 0.668, at 10 0.720 -> 0.771, nDCG@5 0.687 -> 0.725, precision at 5
        # 0.786 -> 0.774.
        lex_ids, ranked = _lexical_candidates(
            query, ranked, vault_names, query_embeddings, where_conditions,
            entity_type, include_superseded, date_bounds,
        )
        pool_size = max(reranker.RERANK_POOL, 2 * n_results)
        pool = list({item["observation_id"]: item for item in
                     ranked[:pool_size] + [i for i in ranked if i["observation_id"] in lex_ids]}.values())
        # DeepSeek rates the same pool, plus exact-string hits, while the gate
        # runs; its order replaces the gate's when it answers in time, and the
        # gate's stands when it doesn't (src/indexer/judge.py). Not for
        # history searches: the judge marks down facts a newer one replaces.
        jpool: list[dict] = []
        jfut, jstart = None, 0.0
        if not include_superseded and judge.available():
            jpool = pool + _keyword_extras(query, pool, ranked, vault_names, entity_type,
                                           date_bounds, n_results)
            remote = [i for i in jpool if i["vault"] not in judge.LOCAL_VAULTS]
            if remote:
                jstart = time.monotonic()
                jfut = judge.submit(query, [(i["observation_id"], _fact_text(i), _fact_date(i))
                                            for i in remote])
        if _apply_gate(gate, query, pool):
            gated = True
            vec_rank = {item["observation_id"]: r for r, item in enumerate(ranked)}
            above = [item for item in pool if item["rerank"] >= reranker.RERANK_MIN]
            if above:
                for item in pool:
                    oid = item["observation_id"]
                    if (item["rerank"] < reranker.RERANK_MIN
                            and vec_rank[oid] < RESCUE_RANK
                            and lex_ids.get(oid, RESCUE_RANK) < RESCUE_RANK):
                        item["rescued"] = True
                        above.append(item)
            gate_rank = {item["observation_id"]: r for r, item in
                         enumerate(sorted(above, key=lambda i: -i["rerank"]))}
            above.sort(key=lambda i: -(1 / (_RRF_K + vec_rank[i["observation_id"]])
                                       + 1 / (_RRF_K + gate_rank[i["observation_id"]])))
            selected = above[:n_results]
            ratings = judge.collect(jfut, jstart)
            if ratings is not None:
                judged = _judged_order(query, gate, jpool, ratings, ranked, lex_ids)
    if not gated:
        if len(above) >= MIN_RESULTS:
            selected = above[:n_results]
        else:
            # Min-3 rule: nothing (or almost nothing) cleared the bar — hand back
            # the best few anyway rather than an empty result, labels intact.
            selected = ranked[:MIN_RESULTS]

    if judged is not None:
        # The judge's pool already held the exact-string hits, so they are
        # ranked by rating like everything else.
        above = judged
        combined = judged[:n_results]
    else:
        # Keyword fallback: vector search is primary, but embeddings
        # systematically miss exact strings (file paths, identifiers, numbers
        # — "prod.pem" is far from everything in vector space). Run an
        # exact-substring scan over the SQLite store when the vector results
        # are all weak (no HIGH/MEDIUM) or the query itself looks like an
        # exact string.
        #
        # keyword_match is a property of the (query, observation) pair, not of
        # the retrieval path: a vector hit that also substring-matches is
        # upgraded in place (real score kept, keyword tag added), and matches
        # the vector pass missed are appended as keyword-only hits with NO
        # fabricated distance.
        keyword_hits: list[dict] = []
        weak = not any(item.get("confidence") in ("HIGH", "MEDIUM")
                       for item in ranked)
        if weak or _looks_like_exact_query(query):
            keyword_hits = _keyword_search(
                query, vault_names, entity_type, include_superseded,
                date_bounds, exclude_ids=set(),
                limit=len(selected) + n_results,
            )
        kw_by_id = {h["observation_id"]: h for h in keyword_hits}
        for item in selected:
            if item["observation_id"] in kw_by_id:
                item["keyword_match"] = True
        selected_ids = {item["observation_id"] for item in selected}
        appended = [h for h in keyword_hits
                    if h["observation_id"] not in selected_ids][:n_results]
        if gated:
            # Exact-string hits answer to the same gate and count toward n_results.
            if appended and _apply_gate(gate, query, appended):
                appended = [h for h in appended if h["rerank"] >= reranker.RERANK_MIN]
            combined = (selected + appended)[:n_results]
        else:
            combined = selected + appended

    from src.tools.stale import record_hits
    record_hits([item["observation_id"] for item in combined])

    ranked_by = (judge.MODEL if judged is not None else
                 "minilm" if gated else "vector")
    if gated and not combined:
        if output_format == "json":
            return _format_json([], query, strategy=strategy, above_threshold_count=0,
                                ranked_by=ranked_by)
        return f"No memory matches '{query}'."
    if output_format == "json":
        return _format_json(combined, query, strategy=strategy,
                            above_threshold_count=len(above), ranked_by=ranked_by)
    text = _format_text(combined, query, above_threshold_count=len(above))
    if gated and len(combined) < n_results:
        # n_results is a ceiling: say so, or a caller asking for 10 and
        # getting 3 retries with 20 and gets the same 3.
        text = (f"note: {len(combined)} of up to {n_results} answer this; "
                f"a bigger n_results won't add more.\n" + text)
    return text


def _lexical_candidates(query: str, ranked: list[dict], vault_names: list[str],
                        query_embeddings, where_conditions: list[dict],
                        entity_type: str, include_superseded: bool,
                        date_bounds: tuple) -> tuple[dict[str, int], list[dict]]:
    """BM25's best LEXICAL_POOL observations as {id: bm25 rank}, and `ranked`
    with any of them the vector pass didn't fetch merged in at their real
    distance. A broken BM25 pass leaves search as it was."""
    from src.tools import lexical

    vault_set = set(vault_names)

    def allowed(oid: str) -> bool:
        obs = get_observation(oid)
        if obs is None or (obs.is_superseded and not include_superseded):
            return False
        ent = get_entity(obs.entity_id)
        if ent is None or ent.vault not in vault_set:
            return False
        if entity_type and ent.entity_type != entity_type:
            return False
        return _in_date_range(obs, date_bounds)

    try:
        ids = lexical.search(query, allowed, LEXICAL_POOL)
    except Exception as e:  # noqa: BLE001 -- BM25 is a helper, never a failure
        logger.warning("BM25 pass failed, search runs vector-only: %s", str(e)[:200])
        return {}, ranked
    lex = {oid: r for r, oid in enumerate(ids)}
    have = {item["observation_id"] for item in ranked}
    missing = {oid for oid in ids if oid not in have}
    if missing:
        # Score them with the real query embedding: an entity-filtered vector
        # query, as the associative pass does. No distance is ever invented.
        by_vault: dict[str, set[str]] = {}
        for oid in missing:
            obs = get_observation(oid)
            ent = get_entity(obs.entity_id) if obs else None
            if ent is not None:  # deleted since BM25 saw it
                by_vault.setdefault(ent.vault, set()).add(ent.id)
        fetched = []
        for vault_name, entity_ids in by_vault.items():
            fetched.extend(_query_vault(
                vault_name, query_embeddings, 200, where_conditions,
                include_superseded, entity_ids=sorted(entity_ids),
                date_bounds=date_bounds,
            ))
        fresh = [item for item in fetched if item["observation_id"] in missing]
        if fresh:
            ranked = _rank(ranked + fresh)
    have = {item["observation_id"] for item in ranked}
    return {oid: r for oid, r in lex.items() if oid in have}, ranked


def _apply_gate(gate, query: str, items: list[dict]) -> bool:
    """Score `items` with the relevance gate, setting item["rerank"]; False
    (and search runs ungated) when the gate fails."""
    if not items:
        return True
    texts = [f"{i.get('entity_type', '')}: {i.get('entity_name', '')}\n{i.get('content', '')}"[:1500]
             for i in items]
    try:
        scores = gate.score(query, texts)
    except Exception as e:  # noqa: BLE001 -- a broken gate must not break search
        logger.warning("Relevance gate failed, search runs ungated: %s", str(e)[:200])
        return False
    for item, s in zip(items, scores):
        item["rerank"] = float(s)
    return True


def _fact_text(item: dict) -> str:
    return f"{item.get('entity_type', '')}: {item.get('entity_name', '')}\n{item.get('content', '')}"


def _fact_date(item: dict) -> str:
    obs = get_observation(item["observation_id"])
    if obs is None:
        return ""
    return ((getattr(obs, "occurred_at", None) or obs.created_at or "")[:10])


def _keyword_extras(query: str, pool: list[dict], ranked: list[dict], vault_names: list[str],
                    entity_type: str, date_bounds: tuple, n_results: int) -> list[dict]:
    """The exact-string hits the judge reads beside the pool, under the
    local path's conditions (weak vector results, or a query that reads as an
    exact string); pool facts that match are tagged keyword_match."""
    weak = not any(item.get("confidence") in ("HIGH", "MEDIUM") for item in ranked)
    if not (weak or _looks_like_exact_query(query)):
        return []
    hits = _keyword_search(query, vault_names, entity_type, False, date_bounds,
                           exclude_ids=set(), limit=len(pool) + n_results)
    in_pool = {item["observation_id"]: item for item in pool}
    for h in hits:
        if h["observation_id"] in in_pool:
            in_pool[h["observation_id"]]["keyword_match"] = True
    return [h for h in hits if h["observation_id"] not in in_pool][:n_results]


def _judged_order(query: str, gate, items: list[dict], ratings: dict[str, int],
                  ranked: list[dict], lex_ids: dict[str, int]) -> list[dict]:
    """`items` the judge rated, best first, each with item["judge"] 0-3.

    Private facts were never sent: their MiniLM score is mapped onto the
    same scale (judge.LOCAL_AS_3 / LOCAL_AS_2; passing the gate or rescue
    is a 1). Rating 0 is dropped, and a 1 ("same topic, doesn't help") is
    kept only when something rates 2 or more, so a query memory can't
    answer still gets one "No memory matches" line. Ties go to the fact
    the vector and BM25 rankings put first. Measured against fusing the
    judge's rank with the vector rank as the gate does: ordering by rating
    gained about twice as much (2026-12-17)."""
    unscored = [i for i in items if i["vault"] in judge.LOCAL_VAULTS and "rerank" not in i]
    if unscored and not _apply_gate(gate, query, unscored):
        for i in unscored:
            i["rerank"] = 0.0
    vec_rank = {item["observation_id"]: r for r, item in enumerate(ranked)}
    for i in items:
        oid = i["observation_id"]
        if i["vault"] in judge.LOCAL_VAULTS:
            g = i.get("rerank", 0.0)
            rescued = (vec_rank.get(oid, RESCUE_RANK) < RESCUE_RANK
                       and lex_ids.get(oid, RESCUE_RANK) < RESCUE_RANK)
            i["judge"] = (3 if g >= judge.LOCAL_AS_3 else 2 if g >= judge.LOCAL_AS_2
                          else 1 if g >= reranker.RERANK_MIN or rescued else 0)
        else:
            i["judge"] = ratings.get(oid, 0)
    if not any(i["judge"] >= 2 for i in items):
        return []

    def prior(i: dict) -> float:
        oid = i["observation_id"]
        return 1 / (_RRF_K + vec_rank.get(oid, 200)) + 1 / (_RRF_K + lex_ids.get(oid, 200))

    return sorted((i for i in items if i["judge"] >= 1), key=lambda i: (-i["judge"], -prior(i)))


def _build_where_conditions(entity_type: str) -> list[dict]:
    """Metadata filter conditions shared by the semantic and graph passes.

    ONLY equality/`$in` predicates belong here. Chroma's range operators
    (`$gte`, `$lt`) require int/float operands, and `created_at` is stored as
    an ISO string — pushing a date bound down raises inside `collection.query`
    and silently yields zero results. Date windows are applied by
    `_in_date_range` after the query instead.
    """
    conditions: list[dict] = []
    if entity_type:
        conditions.append({"entity_type": entity_type})
    return conditions


def _parse_bound(value: str) -> datetime | None:
    """Parse an ISO date/datetime bound into a UTC-aware datetime, or None."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        try:
            dt = datetime.strptime(value, "%Y-%m-%d")
        except (ValueError, TypeError):
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _in_date_range(obs, date_bounds: tuple) -> bool:
    """Apply the since/before window to an observation on the chosen axis.

    Axis "record" tests created_at (when the fact was written down); "event"
    tests effective_at (occurred_at when known, else created_at). An
    observation whose timestamp cannot be parsed is excluded whenever a bound
    is active — it cannot be shown to satisfy the window.
    """
    since_dt, before_dt, axis = date_bounds
    if since_dt is None and before_dt is None:
        return True
    stamp = obs.effective_at if axis == "event" else obs.created_at
    when = _parse_bound(stamp or "")
    if when is None:
        return False
    if since_dt is not None and when < since_dt:
        return False
    if before_dt is not None and when >= before_dt:
        return False
    return True


def _combine_where(conditions: list[dict]) -> dict | None:
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


# Superseding a fact keeps its vector (include_superseded searches need it)
# and the store join in _query_vault drops it, so a vector query's top
# fetch_count can be mostly retired facts on a topic that changed often. On
# 2026-12-17 production held 1,952 superseded vectors: ~15% of a search's raw
# hits (up to 63%), and a replay at fetch 45 lost ~0.8 points of must-have
# recall at 15 results (scratch/memeval2/fold). So when dead vectors leave
# fewer than fetch_count live facts, the query is re-run wider, up to this.
_DEAD_REFETCH_CAP = 1000


def _query_vault(vault_name: str, query_embeddings, fetch_count: int,
                 where_conditions: list[dict], include_superseded: bool,
                 entity_ids: list[str] | None = None,
                 graph_boosted: bool = False,
                 date_bounds: tuple = (None, None, "record")) -> list[dict]:
    """Run one Chroma query and return flat observation items.

    Chroma supplies ids and distances only; every displayed field (content,
    source, entity context, supersession, timestamps) is joined back from the
    authoritative store row. A vector whose store row is missing is dropped —
    a stray embedding can never resurrect a deleted fact.

    Returns at most fetch_count items, nearest first. When superseded or
    missing rows crowd them out, the query is repeated with a wider window
    (doubling, up to _DEAD_REFETCH_CAP) until fetch_count live items come
    back or the vault has no more.

    entity_ids restricts the query to a candidate set (used by the associative
    pass to score graph neighbours with the real query embedding).
    """
    vault_cfg = get_vault(vault_name)
    if vault_cfg is None:
        return []

    try:
        collection = get_collection(vault_cfg.collection_name)
    except Exception:
        return []

    conditions = list(where_conditions)
    if entity_ids:
        conditions.append({"entity_id": {"$in": list(entity_ids)}})

    n = fetch_count
    while True:
        try:
            results = collection.query(
                query_embeddings=query_embeddings,
                n_results=n,
                where=_combine_where(conditions),
                include=["distances"],
            )
        except Exception as e:
            logger.warning("Search error in vault %s: %s", vault_name, e)
            return []

        ids_batches = results.get("ids") or []
        if not ids_batches or not ids_batches[0]:
            return []

        ids = ids_batches[0]
        distances = (results.get("distances") or [[]])[0]

        items: list[dict] = []
        dead = 0
        for i in range(len(ids)):
            obs = get_observation(ids[i])
            if obs is None:
                dead += 1
                continue  # deleted or diverged — the store row is authoritative
            # Skip superseded observations unless explicitly requested
            if obs.is_superseded and not include_superseded:
                dead += 1
                continue
            # since/before window — applied here, not in the `where` clause.
            if not _in_date_range(obs, date_bounds):
                continue
            ent = get_entity(obs.entity_id)
            items.append({
                "observation_id": obs.id,
                "entity_id": obs.entity_id,
                "entity_name": ent.name if ent else "",
                "entity_type": ent.entity_type if ent else "",
                "content": obs.content,
                "source": obs.source,
                "vault": ent.vault if ent else vault_name,
                "distance": distances[i],
                "graph_boosted": graph_boosted,
                "superseded": obs.is_superseded,
                "keyword_match": False,
            })

        if (not dead or len(items) >= fetch_count or len(ids) < n
                or n >= _DEAD_REFETCH_CAP):
            return items[:fetch_count]
        n = min(_DEAD_REFETCH_CAP, n * 2)


def _rank(items: list[dict]) -> list[dict]:
    """Annotate every observation with its calibrated score/band and sort.

    Score is used as the sort key rather than raw distance because it is
    calibrated per vault — the only way cross-vault results compare fairly.
    Within a single vault it is a strictly decreasing function of distance,
    so this is exactly "best distance first".
    """
    for item in items:
        item["score"] = _normalized_score(item["distance"], item["vault"])
        item["confidence"] = _confidence_label(item["distance"], item["vault"])
    return sorted(items, key=lambda x: (-x["score"], x["distance"]))


def _score_graph_candidates(seed_items: list[dict], query_embeddings,
                            where_conditions: list[dict],
                            include_superseded: bool,
                            fetch_count: int,
                            date_bounds: tuple = (None, None, "record")) -> list[dict]:
    """Score graph neighbours of the semantic hits against the real query.

    Spreading activation only *nominates* candidate entities. Their
    observations are then queried with the actual query embedding and admitted
    only if they clear the same noise threshold as a direct hit. Nothing here
    invents a distance, so a well-connected entity cannot outrank a genuine
    semantic match. Returns [] when no neighbour earns its place.
    """
    seed_ids = {item["entity_id"] for item in seed_items if item.get("entity_id")}
    if not seed_ids:
        return []

    try:
        activated = spread_activation(
            seed_ids=seed_ids, decay=0.7, max_hops=3, top_k=10,
        )
    except Exception as e:
        logger.warning("Spreading activation failed: %s", e)
        return []

    candidates_by_vault: dict[str, list[str]] = {}
    for candidate_id in activated:
        if candidate_id in seed_ids:
            continue
        ent = get_entity(candidate_id)
        if ent is None:
            continue
        candidates_by_vault.setdefault(ent.vault, []).append(candidate_id)

    if not candidates_by_vault:
        return []

    scored: list[dict] = []
    for vault_name, entity_ids in candidates_by_vault.items():
        scored.extend(_query_vault(
            vault_name, query_embeddings, fetch_count,
            where_conditions, include_superseded,
            entity_ids=entity_ids, graph_boosted=True,
            date_bounds=date_bounds,
        ))

    return [item for item in scored
            if _confidence_label(item["distance"], item["vault"]) != "NO MATCH"]


def _looks_like_exact_query(query: str) -> bool:
    """True when the query reads as an exact string, not a question.

    Vector search systematically misses these: file names (prod.pem),
    paths (C:\\keys\\, /etc/ssl/), code identifiers (snake_case), version
    numbers and amounts (5.8k). Any hit is a cheap heuristic — a keyword hit
    is only ever APPENDED and labelled, never ranked as a vector result.
    """
    q = query or ""
    if "\\" in q or "/" in q:
        return True
    if re.search(r"\d", q):
        return True
    if re.search(r"\w\.\w", q):
        return True
    if "_" in q:
        return True
    return False


def _keyword_search(query: str, vault_names: list[str], entity_type: str,
                    include_superseded: bool, date_bounds: tuple,
                    exclude_ids: set[str], limit: int) -> list[dict]:
    """Case-insensitive substring match over SQLite content + entity names.

    Same filters as the vector pass (vault scope, entity_type, supersession,
    date window) so a keyword hit is directly comparable. Returns items with
    keyword_match=True and NO distance/score — callers must render them with
    the 'keyword' tag, never with a fabricated relevance number.
    """
    needle = (query or "").strip().lower()
    if not needle or limit <= 0:
        return []
    try:
        from src.indexer.store import snapshot_store
        entities, observations = snapshot_store()
    except Exception as e:
        logger.warning("Keyword search unavailable (store snapshot failed): %s", e)
        return []

    vault_set = set(vault_names)
    hits: list[dict] = []
    for obs in observations.values():
        if obs.id in exclude_ids:
            continue
        if obs.deleted:
            continue
        if obs.is_superseded and not include_superseded:
            continue
        ent = entities.get(obs.entity_id)
        if ent is None or ent.deleted:
            continue
        if ent.vault not in vault_set:
            continue
        if entity_type and ent.entity_type != entity_type:
            continue
        if not _in_date_range(obs, date_bounds):
            continue
        if needle in (obs.content or "").lower() or needle in (ent.name or "").lower():
            hits.append({
                "observation_id": obs.id,
                "entity_id": ent.id,
                "entity_name": ent.name,
                "entity_type": ent.entity_type,
                "content": obs.content,
                "source": obs.source,
                "vault": ent.vault,
                "distance": None,
                "graph_boosted": False,
                "superseded": obs.is_superseded,
                "keyword_match": True,
            })
            if len(hits) >= limit:
                break
    return hits


def start_search_init() -> None:
    """Warm the embedding backend at server startup, off the request path.

    Model load takes seconds; doing it here means the first search does not pay
    for it. Failures are logged and swallowed — the next `_ensure_backend` call
    retries and surfaces the error to the caller that actually needs it.
    """
    if get_active_backend() != "not initialized":
        return

    def _warm():
        try:
            _ensure_backend()
            logger.info("Eager search backend init complete")
        except Exception:
            logger.exception("Eager search backend init failed")

    threading.Thread(target=_warm, daemon=True,
                     name="memory-index-search-init").start()
    logger.info("Eager search init started at server startup")


def _ensure_backend():
    """Return the embedding singleton, initializing it if needed.

    Single-construction is guaranteed by `_embedder_lock` inside
    `embedder.get_embedding_function()` — that is the only lock every caller
    (store writes, calibration, the auto-librarian thread) shares. This lock
    exists purely so a *search* caller can time out with a useful message
    rather than sitting behind a wedged model load forever.
    """
    if get_active_backend() != "not initialized":
        return get_embedding_function()

    if not _search_init_lock.acquire(timeout=_SEARCH_INIT_GUARD_SECONDS):
        raise TimeoutError(
            f"Search backend initialization timed out after "
            f"{_SEARCH_INIT_GUARD_SECONDS:.0f}s."
        )
    try:
        return get_embedding_function()
    finally:
        _search_init_lock.release()


def _get_query_embeddings_with_guard(query: str) -> list[list[float]]:
    """Embed a query, initializing the backend on first use."""
    return _ensure_backend().embed_queries([query])


def _get_thresholds_cached(vault: str) -> dict:
    if vault not in _calibration_cache:
        _calibration_cache[vault] = get_thresholds(vault)
    return _calibration_cache[vault]


def _confidence_label(distance: float, vault: str) -> str:
    thresholds = _get_thresholds_cached(vault)
    if distance < thresholds["HIGH"]:
        return "HIGH"
    elif distance < thresholds["MEDIUM"]:
        return "MEDIUM"
    elif distance < thresholds["LOW"]:
        return "LOW"
    else:
        return "NO MATCH"


def _normalized_score(distance: float, vault: str) -> float:
    """Piecewise normalized relevance score (0-100%).

    Bands are anchored to calibrated thresholds so that real matches
    land in an intuitive range:
      distance 0        → 100%
      distance = HIGH   → 85%   (knowledge p25 — top-quartile match)
      distance = MEDIUM → 55%   (knowledge p75 — typical match)
      distance = LOW    → 15%   (nonsense p25  — noise floor)
      distance > floor  →  0%
    """
    thresholds = _get_thresholds_cached(vault)
    high = thresholds.get("HIGH", 0.6)
    med = thresholds.get("MEDIUM", 1.0)
    low = thresholds.get("LOW", 1.4)
    floor = low * 1.2

    if distance <= 0:
        return 100.0
    elif distance <= high:
        return round(100.0 - (distance / high) * 15.0, 1)
    elif distance <= med:
        t = (distance - high) / (med - high) if med > high else 0
        return round(85.0 - t * 30.0, 1)
    elif distance <= low:
        t = (distance - med) / (low - med) if low > med else 0
        return round(55.0 - t * 40.0, 1)
    elif distance <= floor:
        t = (distance - low) / (floor - low) if floor > low else 0
        return round(max(0.0, 15.0 - t * 15.0), 1)
    else:
        return 0.0


_CONFIDENCE_SHORT = {"HIGH": "HIGH", "MEDIUM": "MED", "LOW": "LOW"}


def _format_text(results: list[dict], query: str,
                 above_threshold_count: int | None = None) -> str:
    """Render the flat ranking, grouping consecutive same-entity hits.

    Ranking stays per-observation; the entity header is purely a token-saving
    device so a run of facts about one entity doesn't repeat its context line.
    Keyword (exact-substring) hits carry no distance — they render with a
    'keyword' tag instead of a score, so they can never be mistaken for a
    calibrated vector result.

    Each fact is shown short (src/tools/brief.py): a long one is cut with the
    observation id that fetches it whole, and the source shrinks to its date.
    JSON output keeps both in full.
    """
    from src.tools.brief import clip, source_tag

    lines: list[str] = []

    n_semantic = sum(1 for r in results if not r.get("keyword_match"))
    n_keyword = len(results) - n_semantic
    if above_threshold_count is not None and above_threshold_count < n_semantic:
        lines.append(
            f"note: {above_threshold_count} result(s) cleared the relevance "
            f"threshold — showing the best {n_semantic} overall."
        )
    if n_keyword:
        lines.append(
            f"note: {n_keyword} keyword (exact-substring) match(es) below, "
            f"tagged 'keyword' — no vector score applies."
        )

    last_key = None
    for i, item in enumerate(results):
        vault = item["vault"]
        key = (item.get("entity_id", ""), vault)
        if key != last_key:
            lines.append(
                f"{item.get('entity_name', '')} ({item.get('entity_type', '')}) · "
                f"{vault} · id={item.get('entity_id', '')}"
            )
            last_key = key

        content = item.get("content", "")
        src = source_tag(item.get("source", ""), content)
        old = " [superseded]" if item.get("superseded") else ""
        shown = clip(content, item.get("observation_id", ""),
                     match=query if item.get("keyword_match") else "")
        if item.get("keyword_match") and item.get("distance") is None:
            lines.append(f"  [{i + 1}] KEYWORD keyword · {shown}{src}{old}")
            continue

        confidence = _confidence_label(item["distance"], vault)
        conf_short = _CONFIDENCE_SHORT.get(confidence, confidence)
        score = _normalized_score(item["distance"], vault)
        boosted = " +graph" if item.get("graph_boosted") else ""
        kw = " keyword" if item.get("keyword_match") else ""

        lines.append(
            f"  [{i + 1}] {score}% {conf_short}{boosted}{kw} · {shown}{src}{old}"
        )

    return "\n".join(lines)


def _format_json(results: list[dict], query: str, strategy: str = "semantic",
                 above_threshold_count: int | None = None,
                 ranked_by: str | None = None) -> str:
    """Flat ranked list of observation objects — no entity nesting.

    Keyword hits set keyword_match=true with confidence "KEYWORD" and null
    distance/relevance_pct: no score is fabricated for them. ranked_by names
    what ordered the results (the judge's model, "minilm" or "vector"), and
    each result's "judge" is its 0-3 rating when the judge ranked them.
    """
    payload = {
        "query": query,
        "strategy": strategy,
        "returned": len(results),
        "above_threshold": above_threshold_count,
        "keyword_matches": sum(1 for r in results if r.get("keyword_match")),
        "ranked_by": ranked_by,
        "results": [],
    }
    for i, item in enumerate(results):
        vault = item["vault"]
        if item.get("keyword_match") and item.get("distance") is None:
            payload["results"].append({
                "rank": i + 1,
                "observation_id": item.get("observation_id", ""),
                "content": item.get("content", ""),
                "source": item.get("source", ""),
                "entity_id": item.get("entity_id", ""),
                "entity_name": item.get("entity_name", ""),
                "entity_type": item.get("entity_type", ""),
                "vault": vault,
                "distance": None,
                "relevance_pct": None,
                "confidence": "KEYWORD",
                "above_threshold": True,
                "graph_boosted": False,
                "superseded": bool(item.get("superseded")),
                "keyword_match": True,
                "rerank": item.get("rerank"),
                "judge": item.get("judge"),
            })
            continue
        confidence = _confidence_label(item["distance"], vault)
        payload["results"].append({
            "rank": i + 1,
            "observation_id": item.get("observation_id", ""),
            "content": item.get("content", ""),
            "source": item.get("source", ""),
            "entity_id": item.get("entity_id", ""),
            "entity_name": item.get("entity_name", ""),
            "entity_type": item.get("entity_type", ""),
            "vault": vault,
            "distance": round(float(item["distance"]), 4),
            "relevance_pct": _normalized_score(item["distance"], vault),
            "confidence": confidence,
            "above_threshold": confidence != "NO MATCH",
            "graph_boosted": bool(item.get("graph_boosted")),
            "superseded": bool(item.get("superseded")),
            "keyword_match": bool(item.get("keyword_match")),
            "rerank": item.get("rerank"),
            "rescued": bool(item.get("rescued")),
            "judge": item.get("judge"),
        })
    return json.dumps(payload, indent=2)
