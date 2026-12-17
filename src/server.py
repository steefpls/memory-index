"""Memory Index MCP server — persistent entity/observation/relation memory.

Provides MCP tools for knowledge management via FastMCP (the plain URL lists
the everyday ones plus more_tools / run_tool, which reach vault admin,
re-embedding, vacuum and graph analysis: src/tool_gateway.py):
- 6 entity tools, 3 observation tools, 2 relation tools
- 2 search/graph tools (calibrated observation-level semantic search with an
  opt-in associative strategy, plus neighbor traversal)
- 3 temporal tools (timeline, point-in-time, temporal neighbors)
- 3 graph analysis tools (PageRank/Louvain/gaps + Librarian clustering + visualization)
- 5 status/vault tools, 2 portability tools, 1 maintenance tool

Storage: entities/observations/relations/vaults in SQLite (data/memory.db,
row-level transactional writes); vectors in ChromaDB. The SQLite row is the
single source of truth for content — search joins Chroma hits back to it.
"""

import functools
import inspect
import logging
import os
import sys
import threading
from pathlib import Path

# Ensure project root is on sys.path when run as `python src/server.py`
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# The settings, in the fleet's one order (src/envload.py): the process
# environment, then every key the box's instance.env sets, then this
# checkout's .env. Before src.config, which reads them at import.
from src import envload  # noqa: E402

_SETTINGS_LINE = envload.load(Path(_project_root))

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from src.config import DATA_DIR, LOG_FILE, PROJECT_ROOT

# --- Logging setup ---
DATA_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(str(LOG_FILE), encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)
logger = logging.getLogger(__name__)


# --- Silence cosmetic streamable-HTTP disconnect tracebacks ---
# The MCP SDK's streamable_http transport logs an ERROR with a full
# anyio.ClosedResourceError traceback every time an HTTP-mode client
# closes its session — which is once per tool call. The exception is
# benign (the writer side of the channel is gone because the request
# completed); silencing it here keeps real errors visible.
class _SuppressClosedResource(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if record.exc_info and record.exc_info[0] is not None:
            try:
                from anyio import ClosedResourceError
            except ImportError:
                return True
            if issubclass(record.exc_info[0], ClosedResourceError):
                return False
        return True


logging.getLogger("mcp.server.streamable_http").addFilter(_SuppressClosedResource())


# --- FastMCP server ---
mcp = FastMCP("memory-index")


def _guarded(*vault_params: str):
    """Every tool: decide who the call is for before any store lock is taken
    (the first decision may ask the hub), and refuse a vault argument that
    names the private vault to anyone but the owner (src/access.py)."""
    def wrap(fn):
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def run(*args, **kwargs):
            from src import access
            access.verdict()
            if vault_params:
                bound = sig.bind_partial(*args, **kwargs).arguments
                for name in vault_params:
                    refusal = access.refuse_vault(bound.get(name) or "")
                    if refusal:
                        return refusal
            return fn(*args, **kwargs)
        return run
    return wrap


def _threaded_tool(**tool_kwargs):
    """Like @mcp.tool(), but each call runs in a worker thread.

    FastMCP runs a plain `def` tool on the server's one event loop, so while
    it runs nothing else is answered, not even a finished call's reply. That
    was fine at 0.3 s a search; waiting 2-3 s for DeepSeek, three searches
    sent together all came back after 6.0 s against 2.4 s for one
    (2026-12-17). Only for a tool whose whole path is thread-safe. The
    caller's identity (src/access.py, a ContextVar) goes with the call: anyio
    copies the context into the thread. The name stays bound to the plain
    function, for direct callers."""
    def register(fn):
        @functools.wraps(fn)
        async def run(*args, **kwargs):
            return await anyio.to_thread.run_sync(functools.partial(fn, *args, **kwargs))
        mcp.tool(**tool_kwargs)(run)
        return fn
    return register


# ========== Entity Tools ==========

@mcp.tool()
@_guarded('vault')
def create_entity(name: str, entity_type: str, vault: str,
                  observations: list[str] | None = None,
                  source: str = "") -> str:
    """Create a named entity with optional initial observations.

    Args:
        name: Entity name (e.g., "Python", "memory-index", "Alice").
        entity_type: Canonical type — one of: person, project, organization,
                     technology, concept, decision, event, preference,
                     pattern, error, solution, reference, location, process,
                     artifact.
        vault: Vault to store in. Created automatically if it doesn't exist.
        observations: Array of observation strings, one atomic fact per item
                      (e.g., ["Fact 1", "Fact 2"]). Contents are stored
                      verbatim — never split — so a fact may contain '|'.
        source: Optional source attribution for observations.
    """
    from src.tools.entities import tool_create_entity
    return tool_create_entity(name, entity_type, vault, observations, source)


@mcp.tool()
@_guarded('vault')
def get_entity(name_or_id: str, vault: str = "",
               offset: int = 0, limit: int = 10,
               full: bool = False,
               include_superseded: bool = False,
               show_ids: bool = False,
               output_format: str = "text") -> str:
    """Get entity details with observations and relations.

    Returns header + counts + all relations + the `limit` most recent
    active observations (newest first). Use offset/limit to paginate, or
    full=True to dump everything in one call. Observation IDs are hidden
    unless show_ids=True (set when you intend to supersede/delete).
    Superseded observations are hidden unless include_superseded=True
    (use temporal tools for history). Sources show as dates; show_ids=True
    shows them in full.

    Args:
        name_or_id: Entity name or ID, or an observation ID (search's
                    "obs=<id>") to get that one fact whole with its source.
        vault: Vault name (helps disambiguate names across vaults).
        offset: Skip this many active observations (newest-first).
        limit: Max active observations to show (default 10, ignored if full).
        full: If True, return every active observation in one call.
        include_superseded: If True, also list superseded observations.
        show_ids: If True, append observation IDs inline (for supersede/delete).
        output_format: "text" (default) or "json". JSON always carries
                       observation IDs and relation IDs — use it when you
                       intend to act on individual rows.
    """
    from src.tools.entities import tool_get_entity
    return tool_get_entity(name_or_id, vault, offset=offset, limit=limit,
                           full=full, include_superseded=include_superseded,
                           show_ids=show_ids, output_format=output_format)


@mcp.tool()
@_guarded('vault')
def update_entity(name_or_id: str, new_name: str = "",
                  new_type: str = "", vault: str = "") -> str:
    """Update an entity's name or type.

    Args:
        name_or_id: Current entity name or ID.
        new_name: New name (leave empty to keep current).
        new_type: New type (leave empty to keep current).
        vault: Vault name (helps disambiguate names).
    """
    from src.tools.entities import tool_update_entity
    return tool_update_entity(name_or_id, new_name, new_type, vault)


@mcp.tool()
@_guarded('vault')
def reembed_entity(name_or_id: str, vault: str = "") -> str:
    """Re-embed all active observations of an entity without changing it.

    Repair path for vectors left stale by a re-embed that died midway, or
    for retrying batches a previous run logged as failed. Progress is logged
    per batch in the daemon log.

    Args:
        name_or_id: Entity name or ID.
        vault: Vault name (helps disambiguate names).
    """
    from src.tools.entities import tool_reembed_entity
    return tool_reembed_entity(name_or_id, vault)


@mcp.tool()
@_guarded()
def reembed_status() -> str:
    """Report the background re-embed job: running progress or last result.

    Big renames and re-embeds run in a worker thread so the caller returns
    at once; poll this to follow progress instead of holding the request.
    """
    from src.tools.entities import tool_reembed_status
    return tool_reembed_status()


@mcp.tool()
@_guarded('vault')
def delete_entity(name_or_id: str, vault: str = "") -> str:
    """Soft delete an entity and its observations.

    Args:
        name_or_id: Entity name or ID.
        vault: Vault name (helps disambiguate names).
    """
    from src.tools.entities import tool_delete_entity
    return tool_delete_entity(name_or_id, vault)


@mcp.tool()
@_guarded('vault')
def merge_entities(source: str, target: str, vault: str = "") -> str:
    """Merge one entity into another: move observations + relations.

    Every observation on the source (IDs stable, timestamps/source kept) is
    re-pointed at the target and re-embedded under the target's name; every
    relation touching the source is re-pointed at the target, deduped by
    (from, to, type). The source is then soft-deleted.

    Args:
        source: Source entity name or ID (emptied, then soft-deleted).
        target: Target entity name or ID (receives everything).
        vault: Vault name (helps disambiguate names).
    """
    from src.tools.entities import tool_merge_entities
    return tool_merge_entities(source, target, vault)


@mcp.tool()
@_guarded('vault')
def list_entities(vault: str = "", entity_type: str = "",
                  offset: int = 0, limit: int = 20) -> str:
    """List entities with optional filters.

    Args:
        vault: Filter by vault (empty = all vaults).
        entity_type: Filter by type (empty = all types).
        offset: Pagination offset.
        limit: Max results (1-50).
    """
    from src.tools.entities import tool_list_entities
    return tool_list_entities(vault, entity_type, offset, limit)


# ========== Observation Tools ==========

@mcp.tool()
@_guarded('vault')
def add_observation(name_or_id: str, content: str,
                    vault: str = "", source: str = "",
                    supersedes: str = "", occurred_at: str = "") -> str:
    """Add an observation (fact) to an existing entity.

    The answer lists similar facts already stored, if any: retire those the
    new one makes wrong with supersede_observation.

    Args:
        name_or_id: Entity name or ID.
        content: The observation text.
        vault: Vault name (helps disambiguate names).
        source: Optional source attribution.
        supersedes: Optional observation ID that this replaces, on any entity
                    in the same vault. The old observation is kept for history
                    but excluded from search.
        occurred_at: Optional ISO date/datetime (YYYY-MM-DD or full ISO) for
                     when the fact actually happened, as distinct from when it
                     was recorded. Leave empty to use the ingestion time.
    """
    from src.tools.entities import tool_add_observation
    return tool_add_observation(name_or_id, content, vault, source, supersedes,
                                occurred_at)


@mcp.tool()
@_guarded('vault')
def add_observations(name_or_id: str, contents: list[str],
                     vault: str = "", source: str = "",
                     occurred_at: list[str] | None = None) -> str:
    """Add multiple observations to a single entity in one call.

    Each array item becomes its own observation (one embedding per fact —
    atomicity preserved per CLAUDE.md), but the MCP round-trip and the
    embed/save work collapse into a single batch.

    Args:
        name_or_id: Entity name or ID.
        contents: Array of observation strings, one atomic fact per item
                  (e.g., ["Fact 1", "Fact 2"]). Contents are stored verbatim —
                  never split — so a fact may contain '|'.
        vault: Vault name (helps disambiguate names).
        source: Optional source attribution applied to all added observations.
        occurred_at: Optional array of ISO date/datetime strings (event time)
                     parallel to contents, same length. Use "" for items with
                     no known event time. Omit to use ingestion time.
    """
    from src.tools.entities import tool_add_observations
    return tool_add_observations(name_or_id, contents, vault, source,
                                 occurred_at)


@mcp.tool()
@_guarded()
def supersede_observation(old_id: str, new_id: str) -> str:
    """Retire a stored fact that another stored fact has made wrong.

    The old one is kept for history but leaves search. Both must be in the
    same vault; they may be on different entities. Use it only when the old
    fact is no longer true, not when the new one just adds to it.

    Args:
        old_id: The observation that is out of date.
        new_id: The observation that states what is true now.
    """
    from src.tools.stale import tool_supersede_observation
    return tool_supersede_observation(old_id, new_id)


@mcp.tool()
@_guarded('vault')
def stale_candidates(vault: str = "", limit: int = 10) -> str:
    """Older facts that search returns most, each with newer similar facts, to
    check for being out of date. Listing one marks it checked for 60 days.
    For the nightly memory gardener.

    Args:
        vault: Vault to check (empty = all vaults).
        limit: Max facts to list (1-30).
    """
    from src.tools.stale import tool_stale_candidates
    return tool_stale_candidates(vault, limit)


@mcp.tool()
@_guarded()
def delete_observation(observation_id: str) -> str:
    """Remove an observation by ID.

    Soft delete — undelete_observation restores it. Anything this observation
    superseded is revived, so deleting a correction reinstates the fact it
    corrected.

    Args:
        observation_id: The observation ID to delete.
    """
    from src.tools.entities import tool_delete_observation
    return tool_delete_observation(observation_id)


@mcp.tool()
@_guarded()
def undelete_observation(observation_id: str) -> str:
    """Restore a deleted observation by ID.

    Supersession state is preserved: undeleting a superseded row restores it
    as superseded, not as an active fact.

    Args:
        observation_id: The observation ID to restore.
    """
    from src import access
    refusal = access.refuse_unless_owner()
    if refusal:
        return refusal
    from src.tools.entities import tool_undelete_observation
    return tool_undelete_observation(observation_id)


# ========== Relation Tools ==========

@mcp.tool()
@_guarded('vault')
def create_relation(from_entity: str, to_entity: str,
                    relation_type: str, vault: str = "",
                    weight: float = 1.0, context: str = "") -> str:
    """Create a directed relation between two entities.

    relation_type must be canonical. Common synonyms are auto-canonicalized
    (direction-flipped forms like created_by swap the endpoints); anything
    else is rejected with the valid list. If nothing fits, use related_to
    and put the nuance in context.

    context is a disambiguator ("the 2024 contract", "which Alex"), not a
    fact store. It never appears in search results and cannot be superseded,
    so a fact written here rots where nothing can see or correct it. Facts
    belong on the entity they are about, as observations.

    Canonical types: related_to; part_of, uses, depends_on, involves,
    applies_to, builds_on, replaces, created, maintains; works_at, worked_at,
    works_on, reports_to, leads, founded, funds, friend_of,
    collaborates_with, learned_from, participated_in; solves, caused_by,
    contradicts, blocks.

    Args:
        from_entity: Source entity name or ID.
        to_entity: Target entity name or ID.
        relation_type: Canonical relation type (or a known synonym).
        vault: Vault name (helps disambiguate entity names).
        weight: Relation strength (0.0 to 1.0, default 1.0).
        context: Optional context/description for the relation.
    """
    from src.tools.relations import tool_create_relation
    return tool_create_relation(from_entity, to_entity, relation_type, vault, weight, context)


@mcp.tool()
@_guarded()
def update_relation(relation_id: str, context: str | None = None,
                    weight: float | None = None) -> str:
    """Edit an existing relation's context or weight in place.

    The relation keeps its ID, endpoints, type and creation date — use this
    to correct a stale context rather than deleting and recreating the edge,
    which loses both. Pass context="" to clear it.

    Relation context is a disambiguator, not a fact store: it never appears
    in search results and cannot be superseded. When you find a fact stored
    in a context, record it as an observation on the entity it is about,
    then trim the context down here.

    Args:
        relation_id: The relation ID to update.
        context: New context, or None to leave unchanged. "" clears it.
        weight: New weight (0.0 to 1.0), or None to leave unchanged.
    """
    from src.tools.relations import tool_update_relation
    return tool_update_relation(relation_id, context, weight)


@mcp.tool()
@_guarded()
def delete_relation(relation_id: str) -> str:
    """Remove a relation by ID.

    Args:
        relation_id: The relation ID to delete.
    """
    from src.tools.relations import tool_delete_relation
    return tool_delete_relation(relation_id)


# ========== Search Tools ==========

# readOnlyHint: Claude Code sends a tool's calls in parallel only when the
# server marks it read-only (code.claude.com/docs/en/mcp), and one at a time
# otherwise. A search changes no fact; it only counts what it returned.
@_threaded_tool(annotations=ToolAnnotations(readOnlyHint=True))
@_guarded('vault')
def search_memory(query: str, vault: str = "", n_results: int = 15,
                   entity_type: str = "",
                   since: str = "", before: str = "",
                   date_axis: str = "record",
                   include_superseded: bool = False,
                   strategy: str = "semantic",
                   output_format: str = "text") -> str:
    """Semantic memory search. Each result is a single observation (fact).

    Every matching observation is ranked flat by calibrated relevance — results
    are individual facts with their entity as context, not entities with a
    sample of their facts. Candidates come from meaning (vector) and from
    shared words (BM25); a relevance check (DeepSeek V4.1 Flash reading them
    side by side; the local MiniLM model for private facts and whenever
    DeepSeek is unavailable) ranks them and drops what doesn't answer the
    query, so a query memory can't answer returns one "No memory matches"
    line, not padding. Leave n_results at the default 15: a topic's many
    related facts often push the answer past 5 (measured 2026-12-17: 15
    finds 90% of the facts a question needs, 5 finds 66%). Ask for 5 only to
    look up one known fact, and 25 when you need everything on a topic.

    Facts are shown short: a long one ends "[+N words, obs=<id>]" and
    get_entity(<id>) returns it whole; a source is shown as its date, and
    only when the fact has none.

    Args:
        query: Natural language query describing what you're looking for.
        vault: Vault to search (empty = search all vaults).
        n_results: The most observations to return (default 15, max 30). A
                   ceiling, not a target: fewer come back when fewer answer
                   the query, and asking for more won't add them.
        entity_type: Optional entity type filter.
        since: Only include observations after this ISO date/datetime
               (e.g., "2026-03-01", "2026-03-13T10:00:00").
        before: Only include observations before this ISO date/datetime.
        date_axis: Which timestamp since/before filter on — "record" (default,
                   when the fact was written down) or "event" (when the fact
                   happened, falling back to record time when unknown). Same
                   semantics as query_timeline's axis.
        include_superseded: Include observations that have been replaced by
                            newer ones (default False). Useful for history queries.
        strategy: "semantic" (default — vector search only) or "associative"
                  (additionally probes graph neighbours of the hits; a
                  neighbour is admitted only if its own observations clear the
                  same relevance threshold, so it never pads results with
                  weakly-related entities).
        output_format: "text" (default — ranked facts grouped under one line of
                       entity context) or "json" (flat ranked list of
                       observation objects, including observation ids).
    """
    from src.tools.search import search_memory as do_search
    return do_search(query, vault, n_results, entity_type,
                     since, before, date_axis, include_superseded,
                     strategy, output_format)


@mcp.tool()
@_guarded('vault')
def get_neighbors(entity_name_or_id: str, vault: str = "",
                  max_depth: int = 1, relation_type: str = "") -> str:
    """Get entities connected to a given entity via graph relations.

    Args:
        entity_name_or_id: Entity name or ID.
        vault: Vault name (helps disambiguate names).
        max_depth: How many hops to traverse (default 1, max 3).
        relation_type: Optional filter by relation type.
    """
    from src.indexer.store import resolve_entity, get_observations
    from src.graph.traversal import get_neighbors as graph_neighbors
    from src.indexer.store import get_entity as store_get_entity

    entity = resolve_entity(entity_name_or_id, vault or None)
    if entity is None:
        return f"Entity not found: '{entity_name_or_id}'"

    max_depth = min(max(max_depth, 1), 3)
    neighbors = graph_neighbors(
        entity.id, max_depth=max_depth,
        relation_type=relation_type or None,
    )

    if not neighbors:
        return f"No neighbors found for '{entity.name}'."

    lines = [f"Neighbors of '{entity.name}' ({len(neighbors)} found):"]
    for nb in neighbors:
        nb_ent = store_get_entity(nb["entity_id"])
        nb_name = nb_ent.name if nb_ent else nb["entity_id"]
        nb_type = f" ({nb_ent.entity_type})" if nb_ent else ""
        obs_count = len(get_observations(nb["entity_id"])) if nb_ent else 0
        size_hint = f", {obs_count} obs" if nb_ent else ""
        direction = "->" if nb["direction"] == "outgoing" else "<-"
        ctx = f" — {nb['context']}" if nb.get("context") else ""
        lines.append(f"  {direction} {nb_name}{nb_type} [{nb['relation_type']}] "
                     f"(depth: {nb['depth']}, weight: {nb['weight']}{size_hint}){ctx}")

    return "\n".join(lines)


# ========== Temporal Tools ==========

@mcp.tool()
@_guarded('vault')
def query_timeline(vault: str = "", start: str = "", end: str = "",
                   entity_type: str = "", limit: int = 50,
                   date_axis: str = "event",
                   include_superseded: bool = False,
                   output_format: str = "text") -> str:
    """Query observations across a time range, ordered chronologically.

    Returns a timeline of facts/events within the specified window,
    grouped by date.

    Args:
        vault: Vault to query (empty = all vaults).
        start: Start date/datetime (ISO format, inclusive). Empty = no lower bound.
        end: End date/datetime (ISO format, exclusive). Empty = no upper bound.
        entity_type: Optional filter by entity type.
        limit: Max results (default 50, max 200).
        date_axis: Which timestamp to window and order on — "event" (default,
                   when facts happened) or "record" (when they were written
                   down). Same semantics as search_memory's axis.
        include_superseded: Also include since-replaced observations, labelled
                            with when they were superseded — shows what the
                            timeline believed, not just what is believed now.
        output_format: "text" (default) or "json".
    """
    from src.tools.temporal import tool_query_timeline
    return tool_query_timeline(vault, start, end, entity_type, limit,
                               date_axis, include_superseded, output_format)


@mcp.tool()
@_guarded('vault')
def point_in_time(entity_name_or_id: str, as_of: str,
                  vault: str = "", output_format: str = "text") -> str:
    """Get what was known about an entity at a specific point in time.

    Reconstructs entity state by including only observations that existed
    at the given timestamp, correctly handling superseding chains — if an
    observation was superseded before as_of, only the replacement is shown.

    Args:
        entity_name_or_id: Entity name or ID.
        as_of: ISO date/datetime — the point in time to query.
        vault: Vault name (helps disambiguate).
        output_format: "text" (default) or "json".
    """
    from src.tools.temporal import tool_point_in_time
    return tool_point_in_time(entity_name_or_id, as_of, vault, output_format)


@mcp.tool()
@_guarded('vault')
def get_temporal_neighbors(entity_name_or_id: str, vault: str = "",
                           direction: str = "both", limit: int = 10,
                           output_format: str = "text") -> str:
    """Get entities temporally adjacent to a given entity.

    Finds graph neighbors and sorts them by observation timestamps,
    showing what was learned before or after the target entity.

    Args:
        entity_name_or_id: Entity name or ID.
        vault: Vault name (helps disambiguate).
        direction: "before", "after", or "both" (default).
        limit: Max results (default 10, max 50).
        output_format: "text" (default) or "json".
    """
    from src.tools.temporal import tool_get_temporal_neighbors
    return tool_get_temporal_neighbors(entity_name_or_id, vault, direction, limit, output_format)


# ========== Graph Analysis Tools ==========

@mcp.tool()
@_guarded('vault')
def analyze_graph(vault: str = "", top_n: int = 20,
                  output_format: str = "text") -> str:
    """Analyze the knowledge graph: PageRank centrality, community detection,
    and knowledge gap identification.

    Returns the most important entities (by PageRank), detected communities
    (Louvain), and under-documented entities that may need more observations.

    Args:
        vault: Optional vault filter for knowledge gaps (empty = all).
        top_n: Number of top PageRank results (default 20).
        output_format: "text" (default) or "json".
    """
    from src.tools.graph_analysis import tool_analyze_graph
    return tool_analyze_graph(vault, top_n, output_format)


@mcp.tool()
@_guarded('vault')
def run_librarian(vault: str = "", eps: float = 0.5,
                  min_samples: int = 2,
                  output_format: str = "text") -> str:
    """Run the Librarian: discover knowledge clusters and structural gaps.

    Analyzes all observation embeddings using DBSCAN clustering to find
    concept groups, then checks the knowledge graph for structural gaps —
    clusters of semantically similar entities that lack graph relations.
    Produces an actionable report suggesting missing connections.

    Args:
        vault: Vault to analyze (required).
        eps: DBSCAN epsilon — max cosine distance within a cluster.
             Lower = tighter clusters (default 0.5).
        min_samples: Min observations to form a cluster (default 2).
        output_format: "text" (default) or "json".
    """
    from src.tools.librarian import tool_run_librarian
    return tool_run_librarian(vault, eps, min_samples, output_format)


@mcp.tool()
@_guarded('vault')
def visualize_graph(vault: str = "") -> str:
    """Generate an interactive knowledge graph visualization and open in browser.

    Builds a self-contained HTML file with Cytoscape.js showing all entities
    as color-coded nodes and relations as directed edges. Click a node to see
    its observations and relations in a side panel.

    Args:
        vault: Optional vault filter (empty = all vaults).
    """
    from src.tools.visualize import tool_visualize_graph
    return tool_visualize_graph(vault)


# ========== Status Tools ==========

@mcp.tool()
@_guarded()
def get_graph_summary() -> str:
    """Get knowledge graph statistics: node/edge counts, components, relation types."""
    from src.tools.status import tool_get_graph_summary
    return tool_get_graph_summary()


@mcp.tool()
@_guarded()
def memory_status() -> str:
    """Health check showing backend status, entity/observation/relation counts per vault."""
    from src.tools.status import tool_memory_status
    return tool_memory_status()


@mcp.tool()
@_guarded()
def list_vaults() -> str:
    """List all memory vaults with entity and observation counts."""
    from src.tools.status import tool_list_vaults
    return tool_list_vaults()


@mcp.tool()
@_guarded('name')
def create_vault(name: str) -> str:
    """Create a new memory vault for isolating knowledge domains.

    Args:
        name: Vault name (alphanumeric + underscores recommended).
    """
    from src.tools.status import tool_create_vault
    return tool_create_vault(name)


@mcp.tool()
@_guarded('name')
def delete_vault(name: str) -> str:
    """Delete a vault and all its entities, observations, relations, and vectors.

    Args:
        name: Vault name to delete.
    """
    from src.tools.status import tool_delete_vault
    return tool_delete_vault(name)


# ========== Import / Export ==========

@mcp.tool()
@_guarded('vault')
def export_vault(vault: str, output_path: str = "") -> str:
    """Export a vault to a portable zip archive.

    The archive contains JSON files with entities, observations, and
    relations. Vector embeddings are not included — they are regenerated
    on import, which keeps the archive small and portable across embedding
    model changes.

    Args:
        vault: Vault name to export.
        output_path: Optional output path. May be a directory (filename
                     auto-generated as <vault>_<timestamp>.zip), an explicit
                     .zip path, or empty (defaults to data/exports/).
    """
    from src import access
    refusal = access.refuse_unless_owner()
    if refusal:
        return refusal
    from src.tools.portability import tool_export_vault
    return tool_export_vault(vault, output_path)


@mcp.tool()
@_guarded()
def vacuum_store(dry_run: bool = False) -> str:
    """Hard-remove stale rows that accumulated despite soft-delete semantics.

    Removes entities whose vault no longer exists, soft-deleted entities,
    observations whose entity is gone, and relations with dangling endpoints.
    Affected Chroma vectors are removed best-effort.

    Args:
        dry_run: If True, report what would be removed without modifying state.
    """
    from src import access
    if not access.private_allowed():
        # It hard-removes rows in every vault, the private one included.
        return access.refusal()
    from src.tools.maintenance import tool_vacuum_store
    return tool_vacuum_store(dry_run)


@mcp.tool()
@_guarded('vault')
def import_vault(input_path: str, vault: str = "") -> str:
    """Import a vault export zip into a target vault. Always additive.

    Existing entities are matched by name and reused. Observations are
    deduped by exact content per entity. Relations are deduped by
    (from, to, relation_type). Nothing in the target vault is removed.

    Args:
        input_path: Path to a zip archive produced by export_vault.
        vault: Target vault name. Defaults to the source vault recorded in
               the archive's manifest. Auto-created if it doesn't exist.
    """
    from src import access
    refusal = access.refuse_unless_owner()
    if refusal:
        return refusal
    from src.tools.portability import tool_import_vault
    return tool_import_vault(input_path, vault)


# --- Startup ---

# Last, after every tool: the plain URL lists all but the rarely used tools
# plus more_tools / run_tool, which reach them; ?tools=all lists everything.
# See src/tool_gateway.py.
from src import tool_gateway  # noqa: E402

tool_gateway.install(mcp)


def _startup_check():
    """Validate state and start search init in background."""
    from src.config import VAULTS
    logger.info("memory-index starting: %d vaults configured", len(VAULTS))
    logger.info(_SETTINGS_LINE)

    # Pre-import heavy C extension libraries (numpy, sklearn, onnxruntime)
    # BEFORE launching the background init thread. On Windows, concurrent
    # first-imports of C extensions can deadlock on the DLL loader lock.
    import numpy  # noqa: F401
    try:
        import sklearn  # noqa: F401
    except ImportError:
        pass

    # Start search backend init eagerly
    def _bg_init():
        try:
            from src.tools.search import start_search_init
            start_search_init()
            from src.indexer import reranker
            reranker.start()
        except Exception as e:
            logger.warning("Background search init failed: %s", e)

    from src import access
    threading.Thread(target=access.in_system(_bg_init), daemon=True,
                     name="memory-index-startup").start()


def _configure_http_transport(port: int, api_key: str) -> None:
    """Mutate FastMCP settings to serve streamable-HTTP on 0.0.0.0:<port>/mcp/<key>.

    Mirrors telegram-mcp's claude_trigger.handler.configure_http_transport.
    Bind 0.0.0.0 (not ::) — Windows IPV6_V6ONLY=1 blocks IPv4 clients.
    json_response + stateless_http are required for Claude Code's MCP client
    (it does GET /mcp/<key> after init without echoing Mcp-Session-Id, which
    a stateful FastMCP rejects).
    """
    # Default 127.0.0.1 keeps macOS dev boxes private (avoids firewall prompts).
    # Hosts that must serve remote clients (e.g. steef-server over Tailscale) MUST
    # set MCP_HOST=0.0.0.0 in their service env, or remote connects get ConnectionRefused.
    mcp.settings.host = os.environ.get("MCP_HOST", "127.0.0.1").strip() or "127.0.0.1"
    mcp.settings.port = port
    mcp.settings.streamable_http_path = f"/mcp/{api_key}"
    mcp.settings.json_response = True
    mcp.settings.stateless_http = True
    # Bearer-authenticated POST /embed: lends the loaded model to other fleet services
    # (orchestrator-hub's run search) so they don't load a second copy.
    from src.embed_http import register as register_embed
    register_embed(mcp, api_key)
    print(
        f"[memory-index] HTTP daemon listening on http://{mcp.settings.host}:{port}/mcp/<api_key>",
        file=sys.stderr,
    )


if __name__ == "__main__":
    _startup_check()
    port_env = os.environ.get("MCP_PORT", "").strip()
    if port_env:
        api_key = os.environ.get("MCP_API_KEY", "").strip()
        if not api_key:
            logger.error("MCP_PORT set but MCP_API_KEY missing — refusing to expose HTTP without auth path.")
            sys.exit(1)
        try:
            port = int(port_env)
        except ValueError:
            logger.error("MCP_PORT must be an integer, got %r", port_env)
            sys.exit(1)
        import asyncio
        _configure_http_transport(port, api_key)
        # FastMCP's own server, wrapped so GET /inflight counts the MCP calls
        # being answered: the hub's deployer waits for them before a restart,
        # so it never cuts a write in half (src/inflight.py). Every request
        # also carries its caller, which decides who may use the private
        # vault (src/access.py); a call that lost its request is refused.
        from src import access
        from src.inflight import serve_streamable_http
        access.serving(True)
        asyncio.run(serve_streamable_http(mcp, wrap_app=access.CallerMiddleware))
    else:
        mcp.run(transport="stdio")
