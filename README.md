# memory-index

Local MCP server for persistent entity/observation/relation memory. Provides semantic search over a knowledge graph via ChromaDB vectors + NetworkX graph layer.

Built for Claude Code / Codex CLI. CPU by default; an NVIDIA card is used when the `cuda` dependency group is installed (see **GPU** below).

## Quick Start

```bat
setup.bat
```

This creates a venv, installs deps, exports the ONNX model (~274MB download on first run), and registers the MCP server.

### Settings

Settings load in the fleet's one order (`src/envload.py`): the process environment wins, then every key the box's `instance.env` sets (`INSTANCE_ROOT`, else `C:\daemon-hub`, else the checkout's parent), then this checkout's `.env`. On a fleet box the MCP port, host and key and the embed device live in `.env`, not in NSSM. The daemon logs one start-up line naming where each setting came from, never a value.

## Tools (31, plus more_tools and run_tool)

The plain `/mcp/<key>` URL lists 22 of them plus `more_tools` and `run_tool`.
Vault admin (`create_vault`, `delete_vault`, `export_vault`, `import_vault`),
re-embedding (`reembed_entity`, `reembed_status`), `vacuum_store` and graph
analysis (`analyze_graph`, `visualize_graph`) are hidden from that list:
`more_tools` shows them with their schemas and `run_tool` calls them.
`?tools=all` lists everything, without the gateway. Steve's call on
2026-12-11: none had been called in 60 days. See `src/tool_gateway.py`.

### Entities & observations

| Tool | Purpose |
|------|---------|
| `create_entity` | Create a named entity with optional initial observations (`observations` is a list of strings) |
| `get_entity` | Entity details with observations and relations (current and superseded shown separately). `output_format="json"` returns the same data with observation AND relation IDs, for callers that intend to act on individual rows |
| `update_entity` | Update an entity's name or type |
| `reembed_entity` | Re-embed an entity's active observations without changing it: the repair for vectors a re-embed left stale |
| `reembed_status` | Progress or last result of the background re-embed (big renames and re-embeds run in a worker thread, so the caller returns at once) |
| `delete_entity` | Soft delete an entity and its observations |
| `merge_entities` | Merge one entity into another: move observations (IDs stable, timestamps kept) + re-point relations deduped by (from, to, type), re-embed under the target's name, soft-delete the source. Export/import preserves the merged state |
| `list_entities` | Paginated list, filter by vault / type |
| `add_observation` | Add one observation to an entity (supports `supersedes` and `occurred_at`) |
| `add_observations` | Add multiple observations to one entity in a single call — one embed pass, one write |
| `supersede_observation` | Retire one stored fact in favour of another already stored, on any entity in the same vault |
| `stale_candidates` | The older facts search returned most in 30 days, each with newer similar facts, for the nightly gardener to check (behind `more_tools`) |
| `delete_observation` | Soft-delete an observation by ID; revives anything it superseded |
| `undelete_observation` | Restore a soft-deleted observation (re-embeds it; supersession state preserved) |

### Relations & graph

| Tool | Purpose |
|------|---------|
| `create_relation` | Create a directed relation between two entities |
| `update_relation` | Edit a relation's context or weight in place (ID, endpoints, type and creation date kept). Context is a disambiguator, not a fact store: it never shows in search |
| `delete_relation` | Remove a relation by ID |
| `get_neighbors` | Entities connected to a given entity, up to `max_depth` hops |
| `analyze_graph` | PageRank centrality, Louvain community detection, under-documented entity (knowledge gap) identification |
| `run_librarian` | Discover knowledge clusters and structural gaps |
| `visualize_graph` | Generate an interactive graph visualization and open it in a browser |
| `get_graph_summary` | Node/edge counts, connected components, relation type distribution |

### Search & time

| Tool | Purpose |
|------|---------|
| `search_memory` | Observation-level search (vector + BM25, then DeepSeek or the local relevance gate ranks them) with calibrated confidence, temporal / type / superseded filters, opt-in graph expansion |
| `query_timeline` | Observations across a time range, ordered chronologically |
| `point_in_time` | What was known about an entity as of a given timestamp |
| `get_temporal_neighbors` | Entities whose observations sit temporally adjacent to a given entity's |

### Vaults, status & portability

| Tool | Purpose |
|------|---------|
| `memory_status` | Health check: backend, entity/observation/relation counts per vault |
| `list_vaults` | List vaults with entity and observation counts |
| `create_vault` | Create a new vault for isolating a knowledge domain |
| `delete_vault` | Delete a vault and all its entities, observations, relations, and vectors |
| `export_vault` | Export a vault to a portable zip archive |
| `import_vault` | Import a vault export zip into a target vault (additive, lossless — supersede history is preserved) |
| `vacuum_store` | Hard-remove stale rows left behind by soft-delete semantics |

### The private vault

A vault named `private` belongs to the box's owner alone (Steve's decision, 2026-10-02). Every tool refuses it to a call that isn't made for the owner: a chat turn for the other owner, the peer assistant or a trusted non-owner, and any job or wake one of those started. Naming it (`vault="private"`, `create_vault`, `export_vault`, ...) gets a plain refusal; everything else acts as if it weren't there: all-vault searches, lists, timelines and graph reads leave it out, and its entities, observations and relations are "not found" by name or ID. Owner chat turns, the owner's own sessions and owner-started hub work (programmes, schedules, the gardener) use it like any vault.

Who a call is for is decided once per HTTP request (`src/access.py`, rules in `src/requester.py`): from the process at the other end of the connection (the `JARVIS_RUN_ID` / `HUB_RUN_ID` the chat daemons and the hub put in every engine's environment) and the hub's record of that run (who sent the message, which run or chat started it). A fleet service calling for someone else (the hub's OpenCode tool gateway) must name the run in `X-Jarvis-Run`; from anyone else that header can only narrow. The hub alone may instead name the machine that asked, in `X-Memory-On-Behalf-Of` (the owner approving a meeting's memory plan from the Minutes app, a request that has no run): that address is judged exactly like a direct connection from it (one of the owner's own machines, never this box, never a tagged device), and the header is ignored from every other caller. A caller from another machine is the owner's only when it is one of the owner's own machines: by default the untagged tailnet devices of the user this box belongs to (a tagged client box has none), or the addresses in `MEMORY_INDEX_OWNER_PEERS`. The Tailscale relay (Funnel and tailnet `serve`) is judged by the address it says it relayed, so the Funnel (claude.ai) doesn't get the private vault unless its addresses are listed there. uvicorn runs with `proxy_headers` off, so no local process can pose as another machine. A broken process chain is refused whatever run ids it carries, and so is a hub run, schedule or programme a chat turn's process started without naming its run. `export_vault`, `import_vault`, `undelete_observation` and `vacuum_store` are the owner's alone. Anything that can't be vouched for is refused. Settings: `MEMORY_INDEX_HUB_URL` (default `http://127.0.0.1:8084`), `MEMORY_INDEX_FLEET_PORTS`, `MEMORY_INDEX_OWNER_PEERS` (comma-separated addresses or CIDRs, or `none`).

It is a fence, not a wall: every agent runs as the same Windows account as memory-index, so a turn that sets out to open `data/memory.db` itself is not stopped by this.

## Data Model

- **Entities** — named nodes: person, project, concept, decision, technology, etc.
- **Observations** — facts attached to entities, embedded in ChromaDB for semantic retrieval
- **Relations** — directed edges (uses, depends_on, solves, part_of, etc.) stored in NetworkX
- **Vaults** — isolated memory collections, one ChromaDB collection each

### Observation Superseding

When facts change over time, new observations can replace old ones:

```
add_observation("Perception", "Migrated to .NET 8", supersedes="<old_obs_id>")
```

- Old observation is tagged as superseded, not deleted
- Default search excludes superseded observations (returns only current facts)
- Use `include_superseded=True` to search historical data
- `get_entity` shows both current and superseded observations separately
- Supports supersede chains (v1 -> v2 -> v3)
- `export_vault` / `import_vault` round-trip superseded rows and remap their pointers, so history survives a migration

### Long-text guard

The embedding window is `EMBED_MAX_TOKENS` (2048). A longer observation is silently cut in the vector while SQLite keeps the full text — search degrades with no signal. `add_observation` / `add_observations` / `create_entity(observations=...)` therefore measure input with the model's tokenizer (never a character count) and warn when it overflows: "truncated for search, split into smaller atomic facts". The full text is still stored; the warning tells the caller to split.

### Event time vs write time

Every observation records `created_at` (when it was written). An observation may also carry `occurred_at` — when the fact was actually true — set explicitly at write time. Temporal tools order and window on the *effective* timestamp (`occurred_at` when present, else `created_at`), so backfilled history sorts where it belongs rather than clustering at the import date.

`scripts/backfill_occurred_at.py` infers `occurred_at` for existing observations that contain exactly one unambiguous ISO date in their text. It is dry-run by default; pass `--apply` to write.

### Temporal Queries

Search supports `since` and `before` filters using ISO date/datetime:

```
search_memory("framework migration", since="2026-03-01", before="2026-03-14")
```

## Agent Usage

Rules for LLM agents (Claude Code, Codex CLI, etc.) writing to and reading from memory-index. Memory-index does not police these rules — they must be enforced at the agent layer via your `CLAUDE.md` or system prompt.

### CLAUDE.md Snippet

Copy this block verbatim into your `CLAUDE.md` (or `agents.md` / system prompt). Adjust the vault name to match your setup.

````markdown
## MANDATORY: Memory via memory-index MCP

**Use `memory-index` MCP tools as the primary memory system. Default vault: `work`.**

### READ — search before answering (non-negotiable)
Before answering the user's first message in any conversation, call `search_memory` (vault: `work`). Derive the query from what the user is asking about — people, projects, decisions, codebases, anything plausibly stored.
- Always search before claiming you don't know something.
- Re-search when new topics surface mid-conversation, or before making architectural/process suggestions.
- If `search_memory` isn't loaded yet, fetch it with `ToolSearch` first, then search.

### WRITE — search before writing (non-negotiable)
Before `create_entity`, `add_observation`, or `create_relation`, call `search_memory` first. Then choose in order:
1. `add_observation` on an existing entity (most common)
2. `create_relation` between existing entities (fact is implicit in the edge)
3. `create_entity` only if nothing relevant exists

### Atomicity — one observation = one atomic fact
Each observation is embedded individually. Split multi-fact statements into separate `add_observation` calls — one fact per call, always. No JSON arrays, comma-packed lists, or summary bundles. Cleanup is via per-observation supersession (`supersedes=<old_id>`), not by overwriting.

### Attribution — facts about X live on X
Ask: what is the *subject* of this fact? That entity is where the observation lives. Use relations to connect across entities rather than duplicating facts on both sides.

### Source + date discipline
Always populate the `source` field — chat date, filename, PR number, meeting context. Convert relative dates ("yesterday", "last Thursday") to absolute ISO dates in observation content.

### Entity types
`person`, `project`, `concept`, `decision`, `error`, `solution`, `technology`, `pattern`, `preference`, `organization`, `event`, `reference`

### What NOT to save
- Ephemeral state ("currently debugging X")
- Facts derivable from code, git, or files
- Anything already in CLAUDE.md
- Conversation transcripts — record the *outcome*, not the discussion

### Before recommending from memory
A memory naming a file, function, or flag is a claim it existed when written. Verify before acting: check the file exists, grep for the symbol. If a recalled memory conflicts with what you observe now, trust what you observe and update the stale memory.
````

### Read before answering

Call `search_memory` before responding to questions that could plausibly involve stored context — people, projects, decisions, preferences, prior work. Never claim "I don't know" about the user's world without searching first. Re-search mid-conversation when new topics surface or before making recommendations that depend on prior decisions.

### Search before writing

Before `create_entity`, `add_observation`, or `create_relation`, call `search_memory` first. Then choose, in order of preference:

1. `add_observation` on an existing entity (most common — entity exists, fact is new)
2. `create_relation` between existing entities (the fact is implicit in the edge)
3. `create_entity` only if nothing relevant exists

Never duplicate facts. If fact X already lives on entity Y, link via relation — don't restate.

### Atomicity — one observation = one atomic fact

Observations are embedded individually. A packed observation ("Likes X, works at Y, based in Z") produces one embedding that represents none of those facts well, and semantic search degrades at the fact level.
- One fact per `add_observation` call. Five facts → five calls (or one `add_observations` call with five list items — same granularity, one round trip).
- No JSON arrays, comma-packed lists, or "consolidated" mega-observations.
- Self-contained facts may rely on parent entity context — on entity `Alice`, the observation "Based in Singapore" is fine.
- Cleanup happens via per-observation supersession (`supersedes=<old_id>`), never via bundling.

### Attribution — facts about X live on X

Ask: what is the *subject* of this fact? That's where the observation lives.

- "Project P forks library L" → on entity `P`.
- "Alice built P in one afternoon" → on entity `Alice` (the fact is about Alice's velocity).
- "Company C laid off the QA team" → on entity `C`.
- "Alice's salary at C is $X" → on entity `Alice`.

Use relations liberally to connect across entities (`Alice -[works_at]-> C`, `Alice -[created]-> P`) rather than duplicating facts on both sides.

### Source + date discipline

- Populate the `source` field on every observation — chat date, file name, conversation context, web research summary. Sources make observations traceable and trustworthy later.
- Convert relative dates to absolute in observation content. "Yesterday" → actual ISO date. "Last Thursday" → actual ISO date.

### When NOT to write

Skip writing observations that are:

- Ephemeral conversation state ("currently debugging X", "in the middle of Y")
- Derivable from code, git, or files (paths, function names, recent commits)
- Already captured in `CLAUDE.md` or equivalent instruction files
- Conversation transcripts or "we discussed X today" notes — record the *outcome*, not the discussion
- Stale project snapshots ("Project P has N modules as of March") — these rot fast; `git log` is authoritative

### Memory is testimony, not ground truth

A stored observation is a claim someone made at a time, not a verified fact about the present. An observation naming a file, function, config flag, or version number asserts that it existed when the observation was written — nothing more. Before acting on such a memory, verify it: check the path exists, grep for the symbol, read the current config. When a recalled memory conflicts with what you can observe right now, **what you observe wins**, and the stale memory should be superseded rather than left to mislead the next session.

The confidence labels search returns are calibrated distances, not truth values. `HIGH` means "this text is close to your query in embedding space" — it says nothing about whether the claim is still correct.

### Entity type conventions

Canonical types (a closed set, **enforced at the write boundary** — `create_entity` / `update_entity` reject anything else with the valid list):

`person`, `project`, `concept`, `decision`, `error`, `solution`, `technology`, `pattern`, `preference`, `organization`, `event`, `reference`, `location`, `process`, `artifact`

### Relation type conventions

Also a closed, enforced set — one spelling per meaning. Common synonyms are auto-canonicalized at write time, including direction-flipped forms (`created_by` becomes `created` with the endpoints swapped, and the response says so). Anything unknown is rejected with the valid list; `related_to` is the deliberate escape hatch, with the nuance carried in `context`.

- generic: `related_to`
- structure & artifacts: `part_of`, `uses`, `depends_on`, `involves`, `applies_to`, `builds_on`, `replaces`, `created`, `maintains`
- people & organizations: `works_at`, `worked_at`, `works_on`, `reports_to`, `leads`, `founded`, `funds`, `friend_of`, `collaborates_with`, `learned_from`, `participated_in`
- knowledge & causality: `solves`, `caused_by`, `contradicts`, `blocks`

`scripts/canonicalize_relations.py` (dry-run default) collapses pre-enforcement legacy types onto this set, preserving the original spelling in the relation's context.

### Default vault

Unless the agent is explicitly told otherwise, all operations should target a single named vault (e.g. `work`). Multi-vault setups are for domain isolation (personal vs work vs a specific client), not for sharding a single domain.

## Search

**The unit of retrieval is the observation, not the entity.** A result is one fact, rendered with its entity as context — not an entity with a sample of its facts attached. Two facts from the same entity are two results and compete on their own merit; a fact from a sparsely-connected entity is not penalized for its neighbourhood.

Pipeline:

1. Embed the query with EmbeddingGemma-300m (ONNX q8, on the GPU where one is configured), using the retrieval-query prefix
2. Query each in-scope vault's ChromaDB collection for ids + distances (`entity_type` is the only filter pushed into the `where` clause), then **join every hit back to its SQLite store row** — content, source, entity context, supersession, and timestamps all come from the store, so a stray vector can never resurrect a deleted or divergent fact. Superseded and `since`/`before` filters apply on the store row; the date window tests `created_at` by default or event time with `date_axis="event"`.
3. Flatten every matching observation into one list across vaults and rank it by calibrated relevance score (a strictly decreasing function of distance within a vault, and the only key that compares fairly across vaults when searching all of them)
4. Gate on the vault's calibrated noise floor — an observation is *above threshold* when its band is anything other than `NO MATCH`
5. Select results (below)
6. Optionally expand via the graph (below)
7. Render as ranked facts grouped under one line of entity context (`text`), or a flat ranked list of observation objects including observation IDs (`json`)

In `text`, a fact longer than ~300 characters is cut and ends `[+N words, obs=<id>]`; `get_entity(<id>)` returns it whole. A source is shown only as its date, and not at all when the fact already states one (`src/tools/brief.py`). `get_entity` lists facts the same way. On the labelled queries this took search output from ~494 to ~330 tokens, and 1 must-have fact in 58 needed the full text.

### Top-5 / min-3 selection rule

- If **3 or more** observations clear the threshold, return the top `n_results` of them (default 15). An explicitly smaller `n_results` is honoured.
- If **fewer than 3** clear it, return the best 3 overall anyway, with their real `LOW` / `NO MATCH` labels intact and a note that the fallback fired.

The floor exists so a search never returns a bare "no results" when the vault does hold something adjacent — the caller sees the near-misses and judges them, rather than being told nothing exists. It is a floor for the threshold-shortfall case, not an override of a caller who asked for fewer results.

### Relevance gate

With the gate's model present (`src/indexer/reranker.py`, MiniLM-L6 cross-encoder, `MEMORY_INDEX_RERANK=off` disables it) the top-5/min-3 rule above is replaced:

1. Candidates are the vector ranking's best 30 (or `2 × n_results` when that is more) plus BM25's best 10 over entity name + content (`src/tools/lexical.py`). A BM25 candidate the vector pass didn't fetch is scored with the real query embedding through an entity-filtered query, so every result has a real distance. Superseding keeps a fact's vector (history searches use it), so when retired facts crowd a vault's vector hits the query is re-run wider (doubling, up to 1,000) until it has enough live ones: on 2026-12-17 ~15% of a search's raw hits were superseded, up to 63%.
2. The cross-encoder reads each candidate with the query; those under `MEMORY_INDEX_RERANK_MIN` (0.1) are dropped. A candidate in **both** the vector and the BM25 top 10 is kept anyway (`rescued` in `json`): MiniLM reads questions, and agents' keyword-list queries score ~0 against the fact they name. Rescue only happens when something passed the gate, so a query memory can't answer still returns one "No memory matches" line.
3. What is kept is ordered by Reciprocal Rank Fusion of the vector rank and the gate's rank (k=60), then capped at `n_results`. Sorting by the gate alone lost answers; fusing keeps the vector ranking's strength and lets a clear gate verdict move a fact up.

`n_results` is a ceiling: when fewer pass, the text output says so on its first line. Measured on 86 labelled queries (2026-10-28, against the gate keeping vector order): must-have recall at 5 0.631 → 0.668 and at 10 0.720 → 0.771, nDCG@5 0.687 → 0.725, precision at 5 0.786 → 0.774, ~4 more pairs for the gate per search.

The default `n_results` is 15 (was 5) since 2026-12-17. On 150 queries mined from real sessions and judged (144 answerable), a topic's many overlapping facts push answers past rank 5: must-have recall is 0.53 at 5, 0.69 at 10, 0.77 at 15 and 0.83 at 20, with 0.9, 2.5, 4.4 and 6.2 irrelevant facts per search, about 410 tokens at 5 and 1,140 at 15. Larger rerankers in MiniLM's place (MiniLM-L12, GTE ModernBERT, bge-reranker-v2-m3) gained at most 0.02 recall at 5, at 2-25x the time.

### DeepSeek judge

Since 2026-12-17 the gate's ordering is replaced, when it can be, by DeepSeek V4.1 Flash on OpenCode Go (`src/indexer/judge.py`). It is sent all of a search's candidates in one call — the gate's pool plus exact-string hits, each with its entity and date, in a shuffled order — and rates each 0-3 (3 answers the query, 2 useful context, 1 same topic but no help, 0 unrelated). Results are ordered by rating, ties to the fact the vector and BM25 rankings put first. Rating 0 is dropped, and a 1 is kept only when something rates 2 or more, so a query memory can't answer still returns one "No memory matches" line. The json output's `ranked_by` says which ranking a search used, and each result's `judge` is its rating.

The gate couldn't do this because it reads one fact at a time: of the must-haves it missed at 15, 114 of 122 were already among the candidates it scored, outranked by facts on the same topic that don't answer the question. On the 150 labelled queries, must-have recall went 0.53 → 0.66 at 5, 0.69 → 0.83 at 10 and 0.77 → 0.90 at 15, with irrelevant facts in the top 15 at 4.4 → 3.9. On work and business facts alone the gain held on the 50 held-out queries. Ordering by the rating beat fusing it with the vector rank the way the gate's score is fused (about +0.16 against +0.08 at 5). The labels came from LLM judges, which may flatter an LLM ranker.

- **Private facts are never sent.** Facts in the private vault keep their MiniLM score, mapped onto the same scale (0.95 or more is a 3, 0.5 or more a 2, passing the gate or rescue a 1). A search of the private vault alone, or one whose candidates are all private, makes no call.
- **Cost:** about 3,000 input tokens a search, one call, p50 about 2-3 s and p90 about 5 s, against ~0.3 s for the gate alone. On the Go subscription that is about $0.0006 of allowance a search. The gate runs in parallel, so a fallback costs no extra time.
- **Fallback to the gate's ranking** on a timeout (`MEMORY_INDEX_JUDGE_TIMEOUT`, default 8 s), an HTTP error, an answer that rates under 90% of the facts, or no Go key; a key that gets 401 is skipped for the next. History searches (`include_superseded=true`) always use the gate, since the judge marks down facts that newer ones replace.
- **In parallel:** `search_memory` runs in a worker thread (`_threaded_tool` in `src/server.py`), so searches sent together overlap and other tools are answered meanwhile. FastMCP runs a plain `def` tool on the server's one event loop, where three searches sent together all came back after 6.0 s against 2.4 s for one (2026-12-17). At most 4 DeepSeek calls run at once; a search waiting for a slot spends its own 8 s. The tool is marked `readOnlyHint`, because Claude Code sends a tool's calls in parallel only then.
- **Settings:** `MEMORY_INDEX_JUDGE=off` turns it off. The key is `OPENCODE_GO_API_KEY`, else OpenCode's own login under the profile (`~/.local/share/opencode/opencode.db`, then `auth.json`), as orchestrator-hub reads it. The tests never reach the network: `tests/conftest.py` gives every test no key.

### Strategies

- **`semantic`** (default) — vector search only. No graph traversal happens at all.
- **`associative`** (opt-in) — spreading activation over the relation graph *nominates* candidate entities from the semantic hits' neighbourhood. Nomination is not a score: each nominated entity's observations are then queried with the real query embedding and admitted only if they clear the same threshold as a direct hit. Nothing invents a distance, so a well-connected entity cannot outrank a genuine match, and when no neighbour earns its place `associative` degrades silently to `semantic`.

Reciprocal Rank Fusion is not used to merge graph neighbours. RRF is rank-only, so a popularity-ranked graph neighbour could outrank a real semantic hit; scoring graph candidates against the actual query replaced it. (The gate's fusion above is different: both of its rankings score the fact against the query.)

### Keyword fallback

Embeddings systematically miss exact strings — file paths (`prod.pem`, `C:\keys\...`), code identifiers, numbers (`5.8k`). When the vector results are all weak (no `HIGH`/`MEDIUM`) **or** the query itself looks like an exact string, search additionally runs a case-insensitive substring scan over SQLite content + entity names (same vault / type / supersession / date filters as the vector pass). Vector search stays primary and ranked first; keyword hits are merged in clearly labelled — `keyword_match=true` with `confidence="KEYWORD"` and null distance/score in `json`, a `keyword` tag instead of a score in `text`. A vector hit that also substring-matches is labelled `keyword` in place (its real score is kept — nothing is fabricated).

### Calibration

Confidence thresholds (`HIGH` / `MEDIUM` / `LOW`, with everything beyond `LOW` reading as `NO MATCH`) are derived per vault: real observations sampled from the vault act as "should match" probes and gibberish strings as "should not match" probes, and the bands are fitted to the gap between the two distributions. This keeps scores meaningful regardless of the vault's content domain.

- Probes are sampled **uniformly at random across the whole collection**, so thresholds track current content instead of anchoring to whatever was written first
- Auto-recalibrates every 10 observations per vault (~480ms), off the write lock
- Falls back to generic probes if the vault holds fewer than 10 observations
- `scripts/recalibrate.py` forces a recalibration pass

## Storage & concurrency

- Entities, observations, relations, and vault configs live in **SQLite** (`data/memory.db`, WAL mode). Every mutation is a row-level transaction — write cost is O(1) per row, not O(corpus) — and SQLite's file locking makes a second writing process fail loudly instead of silently clobbering the store.
- The working set stays in memory (dicts + a NetworkX graph) for fast reads/traversal; SQLite is the durable source of truth underneath.
- On first startup after upgrading, a **one-time auto-migration** imports the legacy JSON store files (`memory_entities.json`, `memory_graph.json`, `vaults.json`) into the DB and leaves them in place as a frozen backup. They are never written again.
- ChromaDB holds vectors plus only the metadata its `where` filters need (`entity_id`, `entity_type`). Observation content is **not** duplicated into Chroma — search joins hits back to the store row, so the two stores cannot hold divergent copies of a fact.
- All store mutations and reads are guarded by a process-wide `RLock`, so concurrent MCP calls cannot interleave into a lost update. Expensive work (embedding, calibration, clustering) runs *outside* the lock so it never stalls readers.
- Supersession records `superseded_at` on the old row — the pointer plus the stamp form a validity interval (`created_at` → `superseded_at`) that `point_in_time` and `query_timeline(include_superseded=True)` use to answer "what was believed then", not just "what is believed now".

## Backup & restore

`scripts/backup_to_drive.py` runs daily on the server: it exports a vault to a date-stamped zip and uploads it to a Drive folder, keeping 7 days locally and 30 on Drive. The vault, the Google account and the owner's profile (where google_workspace_mcp keeps that account's token) come from `MEMORY_BACKUP_VAULT`, `OWNER_GOOGLE_EMAIL` and `INSTANCE_PROFILE`; unset, they are the original server's (`work`, Steve's account, `C:\Users\steve`). Export is a concurrent reader — it runs as a separate process against the live WAL database while the daemon holds it open.

**A restore preserves history, not just facts.** That property is easy to lose, because import replays rows through the normal write path and every write defaults its timestamps to *now*. Three things are carried across explicitly:

- **`created_at`** on each observation — otherwise every restored row reads as "recorded today" and `point_in_time` returns nothing for any date before the restore.
- **`created_at` / `updated_at`** on entities the import created, written back as the final step, because each observation write bumps its entity's `updated_at`.
- **`superseded_at`**, and critically, its *absence*: a row superseded before the field existed stays unstamped rather than being dated to the restore, which is what lets `point_in_time` keep inferring the cutover from the replacement's `created_at`.

An entity that already exists in the target vault is reused and its own timestamps are left alone — rewriting them would falsify history the target vault legitimately owns.

**What an archive does not contain:** vectors, and the SQLite file itself. Restore re-embeds every observation and recalibrates the vault, so recovery is correct but not instant (about two minutes on the GPU, tens of minutes on a CPU). `occurred_at` and all supersede chains survive; nothing about the graph or the facts is lost.

## Embedding endpoint for other services

When the daemon serves HTTP (`MCP_PORT` + `MCP_API_KEY`), it also answers Bearer-authenticated `POST /embed` so other fleet services can embed text with the model this process already holds, instead of loading a second copy. orchestrator-hub's run search uses it.

```
POST /embed          Authorization: Bearer <key>
                     {"texts": ["...", ...], "kind": "document" | "query"}
→ 200 {"model": "embeddinggemma-300m", "backend": "ONNX + CPU", "dim": 768, "kind": "document", "vectors": [[...], ...]}
```

- `kind` picks the prefix the model expects: `document` (default, how observations are stored) or `query` (how searches are embedded). Vectors are L2-normalised, so a dot product is the cosine.
- At most 64 texts per call, each clipped to 8,000 characters. A wrong key is 401, a model still loading is 503.
- Batches run in a worker thread, one at a time, so a bulk caller never blocks the MCP event loop or piles model runs up next to a live search.

`GET /health` is open (no key) and says which device the embedder runs on and
how much memory the process holds — what the hub's watchdog reads:

```
→ 200 {"ok": true, "model": "embeddinggemma-300m", "backend": "ONNX + CUDA",
       "embed_device": {"requested": "auto", "active": "cuda", "error": null},
       "memory": {"private_mb": 2784.7, "working_set_mb": 1159.1, "threads": 61,
                  "peak_private_mb": 7243.6, "handles": 1187,
                  "gpu": {"dedicated_mb": 564.5, "shared_mb": 56.0, "committed_mb": 620.5},
                  "host_mb": 2164.2,
                  "arena_releases": {"embedder": 412, "reranker": 388}}}
```

`memory` (`src/process_memory.py`) is there so the hub can keep a history and
spot a creep; it never changes `ok`, and is `null` if the figures can't be read.

- `private_mb` is the process's private commit, `peak_private_mb` its highest
  since start, `working_set_mb` what sits in RAM now.
- On Windows the CUDA driver backs GPU allocations with process commit, so
  `private_mb` rises and falls with the ONNX CUDA arenas (about 2.8 GB idle,
  up to ~4.6 GB in a burst on steef-server, 2026-11-17). `gpu` is this
  process's GPU memory from Windows' "GPU Process Memory" counters, and
  `host_mb` is `private_mb − gpu.committed_mb`: the line that should stay
  flat (~2.15 GB). Watch its idle floor for a leak, not a mid-traffic peak.
- `gpu` and `host_mb` are `null` off Windows, for the first few seconds after a
  start (the counter query opens in the background), or where the counters
  are missing.
- `arena_releases` counts how often each CUDA session's idle timer handed its
  arena back (`null` when that session isn't loaded or runs on the CPU).
- The whole block is cached for 5 s and read in a worker thread, so polling
  /health costs nothing extra.

`GET /inflight` is open too and says how many MCP calls are being answered
right now (a POST on `/mcp/<key>`, from arrival until its answer is fully sent)
and how old the oldest is. The hub's deployer asks it right before a restart
and waits while a call is in flight, so a deploy never cuts a write in half
(`src/inflight.py`). The access log leaves it out, and masks the key in
every `/mcp/<key>`, `/upload/<key>` and `/download/<key>` line it does write.

```
→ 200 {"in_flight": 1, "oldest_s": 0.42}
```

## GPU

ONNX Runtime comes from one of two dependency groups. `cpu` is the default,
so `uv sync` / `uv run` on a laptop change nothing. A machine with an NVIDIA
card installs the other group instead and starts the server with the same
flags (the two conflict, so one or the other):

```
uv sync --no-group cpu --extra cuda
uv run --no-group cpu --extra cuda src/server.py
```

`MEMORY_INDEX_EMBED_DEVICE` picks the provider: `auto` (default) takes CUDA
when the build offers it, `cuda` insists and reports a fallback as an error
in `memory_status` and `/health`, `cpu` never touches the card. On
steef-server's GTX 1070 (Pascal) a query embed goes from ~120 ms to ~20 ms
and a full re-embed of the vault from ~25 minutes to under one; vectors match
CPU within 1e-4, so search results do not change.

ONNX Runtime's CUDA arena keeps its peak (~1.2-2.6 GB after a few runs)
until a run asks it to shrink. `MEMORY_INDEX_ARENA_RELEASE_SECONDS` (default
30) is how long after the last embedding run a background thread makes one
tiny run that does, taking the process back to ~410 MiB of VRAM; `0` keeps
the arena for good. Runs inside a burst keep the arena and stay fast (~20 ms
a query); the first query after a release takes ~130 ms while it regrows.

The pins in the `cuda` group are not arbitrary. onnxruntime-gpu 1.29 is the
last line built for CUDA 12 (1.30 moved to CUDA 13, which dropped Pascal)
and only exists on Microsoft's `onnxruntime-cuda-12` package index; cuDNN
9.26 loads on that card and fails at run time, 9.1.1 works. A session that
comes up on CUDA is smoke-tested once at load and falls back to CPU with the
error recorded, so a broken GPU stack shows as a fault, never as a slow day.

The embedder and the relevance gate both run on the card. Every CUDA session
in the process is created and smoke-tested under one lock, so the two take
turns (opened in the same second, one of them used to land on the CPU), and a
failed first GPU run is retried once before the CPU fallback.

## Architecture

Forked from [code-index](https://github.com/you/code-index). Same embedding pipeline shape, simplified to ONNX Runtime only (CPU by default, CUDA as an extra); the model was swapped from CodeRankEmbed (a code retriever) to google/embeddinggemma-300m (768-dim, ONNX q8) for natural-language memory retrieval.

```
src/
├── server.py              # FastMCP, 31 tool registrations
├── config.py              # VaultConfig, vault CRUD, paths
├── envload.py             # Settings: environment, then instance.env, then .env
├── access.py              # Who a request is for, decided once per HTTP request
├── requester.py           # The private vault's rules (process tree + hub run lookup)
├── inflight.py            # GET /inflight, key-masking access log
├── embed_http.py          # Bearer-authenticated POST /embed (reuses the loaded model)
├── indexer/
│   ├── db.py              # SQLite DAL (row-level transactions, legacy-JSON auto-migration)
│   ├── embedder.py        # ONNX embedder singleton (CPU or CUDA) + ChromaDB client
│   ├── reranker.py        # MiniLM-L6 cross-encoder: the search relevance gate
│   ├── judge.py           # DeepSeek V4.1 Flash on OpenCode Go: rates a search's candidates
│   ├── calibration.py     # Per-vault distance thresholds (randomly sampled probes)
│   └── store.py           # Entity/observation CRUD, in-memory cache over SQLite, RLock
├── graph/
│   ├── manager.py         # NetworkX MultiDiGraph over SQLite relation rows
│   └── traversal.py       # Neighbors, spreading activation (nomination only)
├── models/
│   ├── entity.py          # + canonical ENTITY_TYPES (enforced)
│   ├── observation.py     # content, source, created_at, occurred_at, superseded_by/_at
│   └── relation.py        # + canonical RELATION_TYPES and aliases (enforced)
└── tools/
    ├── search.py          # Observation-level ranked search + threshold gate
    ├── lexical.py         # BM25 candidates for the relevance gate
    ├── brief.py           # Short forms of a fact for list views
    ├── entities.py        # Entity/observation tool impls
    ├── relations.py       # Relation tool impls
    ├── temporal.py        # Timeline, point-in-time, temporal neighbors
    ├── graph_analysis.py  # PageRank, Louvain communities, knowledge gaps
    ├── librarian.py       # Cluster + gap discovery
    ├── portability.py     # Vault export/import (lossless supersede history)
    ├── maintenance.py     # vacuum_store
    ├── visualize.py       # Interactive HTML graph
    └── status.py          # Health check, vault management

scripts/
├── download_model.py         # Fetch/export the EmbeddingGemma ONNX model
├── recalibrate.py            # Force per-vault threshold recalibration
├── reembed_all.py            # Re-embed every observation (model change)
├── rebuild_index.py          # Fill the search index from memory.db after a restore
├── backfill_occurred_at.py   # Infer occurred_at from ISO dates in text (dry-run default)
├── canonicalize_relations.py # Collapse legacy relation types onto the canonical set (dry-run default)
├── eval_search.py            # Retrieval eval harness (golden queries, recall@k / MRR)
├── backup_to_drive.py        # Vault backup to Drive
└── daily-backup.bat          # The scheduled task that runs it
```

`deploy.toml` is the test gate the hub's deployer runs before a deploy (a failing test holds it). `backup.toml` tells the fleet backup what this checkout needs after a wipe: `.env`, each vault's calibration and `data/memory.db`; the search index and both models are rebuilt or downloaded again.

## Tests

pytest, with `pytest-xdist` in the `dev` extra:

```bash
uv run --extra dev --frozen python -m pytest -q tests
```

Tests run in random order across xdist workers (up to 6). `TEST_SEED=<n>` replays an order (it is printed first; `off` keeps file order) and `TEST_WORKERS=1` runs serially. Tests never touch the checkout's own `data/`.

561 tests across 25 files, covering entity CRUD and superseding, entity merge, batched observation writes, SQLite persistence and the legacy-JSON migration, concurrency, ontology enforcement, observation-level search ranking, the relevance gate and BM25, the DeepSeek judge and its fallbacks, parallel searches, short fact rendering, keyword fallback, long-text guard, graph traversal and analysis, the librarian, temporal queries on both time axes, vault export/import round-trips, the private vault, settings loading, the embed endpoint, `/inflight`, GPU session handling, backup settings, maintenance, the eval harness, and the tool layer. The embedder is mocked throughout, so the suite runs without the ONNX model or a GPU.
