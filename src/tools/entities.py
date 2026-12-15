"""Entity and observation CRUD tool implementations."""

import json
import logging

from src.config import VAULTS, get_vault, create_vault as config_create_vault
from src.indexer.store import (
    create_entity, get_entity, get_entity_by_name, update_entity,
    reembed_entity, start_reembed, get_reembed_status, REEMBED_BG_THRESHOLD,
    delete_entity, list_entities, resolve_entity,
    add_observation, add_observations, get_observations, delete_observation,
    delete_observation_detailed, undelete_observation, get_observation,
)
from src.graph.manager import get_relations_for_entity, remove_entity_relations
from src.models.entity import ENTITY_TYPES
from src.tools.brief import source_tag
from src.tools.stale import related_note

logger = logging.getLogger(__name__)


def _coerce_str_list(value) -> list[str]:
    """Normalize a list-of-strings param into a clean list.

    Accepts a real list (the supported form) or a bare string, which is
    treated as ONE item. Deliberately does NOT split on any delimiter — a
    fact containing '|' must survive intact.
    """
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    return [str(v).strip() for v in value if str(v).strip()]


def _validate_entity_type(entity_type: str) -> str | None:
    """Return an error string if the type is not canonical, else None."""
    if entity_type.strip().lower() not in ENTITY_TYPES:
        valid = ", ".join(sorted(ENTITY_TYPES))
        return (f"Error: unknown entity_type '{entity_type}'. "
                f"Use one of: {valid}.")
    return None


def _truncation_note(entity_type: str, entity_name: str,
                     contents: list[str]) -> str:
    """Warn when input exceeds the embedding window (tokenizer-checked).

    Long observations are silently cut in the vector while SQLite keeps the
    full text — search then degrades without anyone noticing. The check uses
    the model's tokenizer on the exact string the embedder sees (document
    prefix + "type: name" prefix + content), never a character-count guess.
    Returns "" when everything fits or the tokenizer is unavailable.
    """
    if not contents:
        return ""
    try:
        from src.config import EMBED_DOC_PREFIX, EMBED_MAX_TOKENS
        from src.indexer.embedder import count_tokens
        texts = [f"{EMBED_DOC_PREFIX}{entity_type}: {entity_name}\n{c}"
                 for c in contents]
        counts = count_tokens(texts)
    except Exception:
        return ""
    if not counts:
        return ""
    over = sum(1 for n in counts if n > EMBED_MAX_TOKENS)
    if not over:
        return ""
    return (
        f"\n  Warning: {over} observation(s) exceed EMBED_MAX_TOKENS "
        f"({EMBED_MAX_TOKENS}) and will be truncated for search, split into smaller "
        f"atomic facts. Full text is still stored."
    )


def tool_create_entity(name: str, entity_type: str, vault: str,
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
        observations: List of observation strings, one atomic fact per item
                      (e.g., ["Fact 1", "Fact 2"]). Never split — a fact may
                      contain any character, including '|'.
        source: Optional source attribution for observations.

    Returns:
        Confirmation with entity details.
    """
    if not name or not name.strip():
        return "Error: name is required."
    if not entity_type or not entity_type.strip():
        return "Error: entity_type is required."
    type_error = _validate_entity_type(entity_type)
    if type_error:
        return type_error
    if not vault or not vault.strip():
        return "Error: vault is required."

    # Auto-create vault if needed
    if vault not in VAULTS:
        config_create_vault(vault)

    obs_list = _coerce_str_list(observations) or None

    entity = create_entity(name.strip(), entity_type.strip().lower(), vault.strip(),
                           observations=obs_list, source=source)

    obs_count = len(get_observations(entity.id))
    msg = (f"Entity created: {entity.name} ({entity.entity_type})\n"
           f"  ID: {entity.id}\n"
           f"  Vault: {entity.vault}\n"
           f"  Observations: {obs_count}")
    if obs_list:
        msg += _truncation_note(entity.entity_type, entity.name, obs_list)
    return msg


def _obs_json(obs) -> dict:
    """Serialize an observation for output_format='json'."""
    return {
        "id": obs.id,
        "content": obs.content,
        "source": obs.source or None,
        "created_at": obs.created_at,
        "occurred_at": obs.occurred_at,
        "superseded": obs.is_superseded,
        "superseded_by": obs.superseded_by or None,
        "superseded_at": obs.superseded_at,
    }


def _one_observation(obs_id: str, vault: str, as_json: bool) -> str | None:
    """get_entity on an observation id: that one fact, whole, with its full
    source. This is the fetch behind search's "[+N words, obs=<id>]" marker.
    None when the id is not an observation (the caller reports not-found)."""
    obs = get_observation(obs_id.strip())
    ent = get_entity(obs.entity_id) if obs is not None else None
    if ent is None or (vault and ent.vault != vault):
        return None
    if as_json:
        return json.dumps({
            "entity": {"id": ent.id, "name": ent.name, "type": ent.entity_type, "vault": ent.vault},
            "observation": _obs_json(obs),
        })
    when = f" · happened {obs.occurred_at}" if obs.occurred_at else ""
    lines = [
        f"Observation {obs.id} on {ent.name} ({ent.entity_type}) · id={ent.id} · vault={ent.vault}",
        f"  recorded {obs.created_at}{when}"
        + (f" · superseded by {obs.superseded_by}" if obs.is_superseded else ""),
        f"  {obs.content}",
    ]
    if obs.source:
        lines.append(f"  [src: {obs.source}]")
    return "\n".join(lines)


def tool_get_entity(name_or_id: str, vault: str = "",
                    offset: int = 0, limit: int = 10,
                    full: bool = False,
                    include_superseded: bool = False,
                    show_ids: bool = False,
                    output_format: str = "text") -> str:
    """Get entity details with observations and relations.

    By default returns header + counts + all relations + the `limit` most
    recent active observations. Set full=True to dump everything in one call.
    Observation IDs are hidden by default; pass show_ids=True when you need
    them (e.g. to supersede or delete). Superseded observations are hidden by
    default; pass include_superseded=True to also list them (for full history
    use the temporal tools).

    output_format='json' returns the same data as a machine-readable object —
    every observation carries its ID (regardless of show_ids) and every
    relation carries its relation ID, which the text form never prints. Use it
    when the caller intends to act on individual rows.

    Args:
        name_or_id: Entity name or ID, or an observation ID (that one fact).
        vault: Vault name (helps disambiguate names across vaults).
        offset: Skip this many active observations (newest-first ordering).
        limit: Max active observations to show (default 10, ignored if full=True).
        full: If True, return every active observation, ignoring offset/limit.
        include_superseded: If True, also list superseded observations.
        show_ids: If True, append observation IDs inline (for supersede/delete).
        output_format: "text" (default) or "json".

    Returns:
        Entity details with observations and relations.
    """
    as_json = output_format.strip().lower() == "json"
    entity = resolve_entity(name_or_id, vault or None)
    if entity is None:
        one = _one_observation(name_or_id, vault, as_json)
        if one is not None:
            return one
        if as_json:
            return json.dumps({
                "error": "not_found",
                "message": f"Entity not found: '{name_or_id}'",
            })
        return f"Entity not found: '{name_or_id}'"

    obs_active = get_observations(entity.id)
    obs_active.sort(key=lambda o: o.created_at, reverse=True)
    obs_total = len(obs_active)

    superseded_only: list = []
    if include_superseded:
        all_obs = get_observations(entity.id, include_superseded=True)
        superseded_only = [o for o in all_obs if o.is_superseded]
        superseded_only.sort(key=lambda o: o.created_at, reverse=True)

    relations = get_relations_for_entity(entity.id)

    if full:
        offset_used = 0
        shown_obs = obs_active
    else:
        offset_used = max(0, offset)
        limit_used = max(1, limit)
        shown_obs = obs_active[offset_used:offset_used + limit_used]

    if as_json:
        from src.indexer.store import get_entity as _store_get_entity
        rel_json = []
        for rel in relations:
            outgoing = rel.from_entity == entity.id
            other_id = rel.to_entity if outgoing else rel.from_entity
            other_ent = _store_get_entity(other_id)
            rel_json.append({
                "id": rel.id,
                "direction": "out" if outgoing else "in",
                "other_id": other_id,
                "other_name": other_ent.name if other_ent else other_id,
                "type": rel.relation_type,
                "context": rel.context or None,
                "weight": rel.weight,
            })
        return json.dumps({
            "entity": {
                "id": entity.id,
                "name": entity.name,
                "type": entity.entity_type,
                "vault": entity.vault,
                "created_at": entity.created_at,
                "updated_at": entity.updated_at,
            },
            "observations": [_obs_json(o) for o in shown_obs],
            "observations_total": obs_total,
            "observations_offset": offset_used,
            "superseded": [_obs_json(o) for o in superseded_only],
            "relations": rel_json,
        })

    obs_summary = f"{obs_total} active obs"
    if superseded_only:
        obs_summary += f" (+{len(superseded_only)} superseded)"
    lines = [
        f"Entity: {entity.name} ({entity.entity_type}) · "
        f"id={entity.id} · vault={entity.vault}",
        f"  {obs_summary} · {len(relations)} relations · "
        f"updated {entity.updated_at}",
        "",
    ]

    if shown_obs:
        if full or obs_total <= len(shown_obs):
            lines.append(f"Observations ({obs_total}, newest first):")
        else:
            end = offset_used + len(shown_obs)
            remaining = obs_total - end
            lines.append(
                f"Observations ({offset_used + 1}-{end}/{obs_total}, "
                f"+{remaining} more, offset={end}):"
            )
        for obs in shown_obs:
            # Full sources only when the caller is about to edit (show_ids);
            # otherwise the date, as in search (src/tools/brief.py).
            if show_ids:
                src = f" [src: {obs.source}]" if obs.source else ""
            else:
                src = source_tag(obs.source, obs.content)
            tail = f" (id: {obs.id})" if show_ids else ""
            lines.append(f"  - {obs.content}{src}{tail}")
        lines.append("")
    elif obs_total > 0 and offset_used >= obs_total:
        lines.append(
            f"Observations: offset={offset_used} is past the end "
            f"({obs_total} total)."
        )
        lines.append("")

    if superseded_only:
        lines.append(f"Superseded observations ({len(superseded_only)}):")
        for obs in superseded_only:
            tail = f" (id: {obs.id} -> {obs.superseded_by})" if show_ids else ""
            lines.append(f"  - [old] {obs.content}{tail}")
        lines.append("")

    if relations:
        # Resolve names once so the model can act on them without a second lookup.
        from src.indexer.store import get_entity as _store_get_entity
        lines.append(f"Relations ({len(relations)}):")
        for rel in relations:
            arrow = "->" if rel.from_entity == entity.id else "<-"
            other_id = rel.to_entity if rel.from_entity == entity.id else rel.from_entity
            other_ent = _store_get_entity(other_id)
            other_name = other_ent.name if other_ent else other_id
            ctx = f" — {rel.context}" if rel.context else ""
            lines.append(f"  {arrow} {other_name} [{rel.relation_type}]{ctx}")

    return "\n".join(lines)


def tool_update_entity(name_or_id: str, new_name: str = "",
                       new_type: str = "", vault: str = "") -> str:
    """Update an entity's name or type.

    Args:
        name_or_id: Current entity name or ID.
        new_name: New name (leave empty to keep current).
        new_type: New type (leave empty to keep current).
        vault: Vault name (helps disambiguate names).

    Returns:
        Confirmation or error.
    """
    if new_type:
        type_error = _validate_entity_type(new_type)
        if type_error:
            return type_error

    entity = resolve_entity(name_or_id, vault or None)
    if entity is None:
        return f"Entity not found: '{name_or_id}'"

    new_name_clean = new_name.strip() if new_name else None
    new_type_clean = new_type.strip().lower() if new_type else None

    # Big entities re-embed in the background: the vector refresh takes
    # minutes of CPU, and holding the caller that long hangs clients and
    # starves health checks. The rename itself still applies synchronously.
    if new_name_clean is not None or new_type_clean is not None:
        if len(get_observations(entity.id)) > REEMBED_BG_THRESHOLD:
            updated, _ = update_entity(
                entity.id, name=new_name_clean, entity_type=new_type_clean,
                reembed=False,
            )
            if updated is None:
                return "Error: update failed."
            accepted, detail = start_reembed(entity.id)
            base = (f"Entity updated: {updated.name} ({updated.entity_type}), "
                    f"ID: {updated.id}")
            if accepted:
                return f"{base} — {detail}"
            return (f"{base} — rename applied, but {detail}. "
                    f"Run reembed_entity for '{updated.name}' when it finishes.")

    updated, (reembedded, failed) = update_entity(
        entity.id,
        name=new_name_clean,
        entity_type=new_type_clean,
    )
    if updated is None:
        return "Error: update failed."

    result = f"Entity updated: {updated.name} ({updated.entity_type}), ID: {updated.id}"
    if reembedded or failed:
        result += f" — re-embedded {reembedded} observations"
        if failed:
            result += (f" ({failed} failed — see daemon log for the batch, "
                       f"then re-run reembed_entity to retry)")
    return result


def tool_reembed_entity(name_or_id: str, vault: str = "") -> str:
    """Re-embed all active observations of an entity without changing it.

    Repair path for vectors left stale by a re-embed that died midway, or
    for retrying batches a previous run logged as failed. Big entities run
    in the background (see reembed_status()); progress is logged per batch
    in the daemon log either way.

    Args:
        name_or_id: Entity name or ID.
        vault: Vault name (helps disambiguate names).
    """
    entity = resolve_entity(name_or_id, vault or None)
    if entity is None:
        return f"Entity not found: '{name_or_id}'"

    if len(get_observations(entity.id)) > REEMBED_BG_THRESHOLD:
        accepted, detail = start_reembed(entity.id)
        if accepted:
            return detail
        return (f"{detail}. Run reembed_entity for '{entity.name}' "
                f"when it finishes.")

    _, (reembedded, failed) = reembed_entity(entity.id)
    result = (f"Re-embedded {reembedded} observations for '{entity.name}' "
              f"(ID: {entity.id})")
    if failed:
        result += (f" — {failed} failed, see daemon log for the batch; "
                   f"re-run reembed_entity to retry")
    return result


def tool_reembed_status() -> str:
    """Report the background re-embed job: running progress or last result."""
    st = dict(get_reembed_status())
    if st.get("entity_id") and get_entity(st["entity_id"]) is None:
        # In a vault this call may not see (src/access.py), or gone since.
        st["entity_name"] = "an entity you can't see"
    if st["running"]:
        return (f"Re-embed running for '{st['entity_name']}': batch "
                f"{st['batch']}/{st['batches']} "
                f"({st['done']}/{st['total']} obs, {st['failed']} failed, "
                f"{st['elapsed_s']}s elapsed). Per-batch progress is also in "
                f"the daemon log.")
    if st["started_at"] is None:
        return "No re-embed has run since startup."
    out = (f"Last re-embed for '{st['entity_name']}': {st['done']} ok, "
           f"{st['failed']} failed, {st['total']} total in {st['elapsed_s']}s.")
    if st["error"]:
        out += f" It died midway: {st['error']} — re-run reembed_entity."
    elif st["failed"]:
        out += " Re-run reembed_entity to retry the failed batches."
    return out


def tool_delete_entity(name_or_id: str, vault: str = "") -> str:
    """Soft delete an entity and its observations.

    Args:
        name_or_id: Entity name or ID.
        vault: Vault name (helps disambiguate names).

    Returns:
        Confirmation or error.
    """
    entity = resolve_entity(name_or_id, vault or None)
    if entity is None:
        return f"Entity not found: '{name_or_id}'"

    # Count relations before delete (delete_entity now cleans them up itself)
    rel_count = len(get_relations_for_entity(entity.id))
    success = delete_entity(entity.id)
    if not success:
        return "Error: delete failed."

    return f"Deleted entity '{entity.name}' (ID: {entity.id}), removed {rel_count} relations."


def tool_merge_entities(source: str, target: str, vault: str = "") -> str:
    """Merge one entity into another: move observations + relations.

    Every observation on the source (IDs stable, timestamps/source kept) is
    re-pointed at the target and re-embedded under the target's name; every
    relation touching the source is re-pointed at the target, deduped by
    (from, to, type). The source is then soft-deleted. Export/import after
    a merge sees only the merged state, so restores preserve it.

    Args:
        source: Source entity name or ID (emptied, then soft-deleted).
        target: Target entity name or ID (receives everything).
        vault: Vault name (helps disambiguate names; both must be in the
               same vault).

    Returns:
        Summary of what moved, or an error.
    """
    from src.indexer import store as store_mod

    src_ent = resolve_entity(source, vault or None)
    if src_ent is None:
        return f"Source entity not found: '{source}'"
    tgt_ent = resolve_entity(target, vault or None)
    if tgt_ent is None:
        return f"Target entity not found: '{target}'"

    result = store_mod.merge_entities(src_ent.id, tgt_ent.id)
    if not result.get("ok"):
        return f"Error: {result.get('error', 'merge failed.')}"
    lines = [
        f"Merged '{result['source_name']}' into '{result['target_name']}' "
        f"(vault: {result['vault']}):",
        f"  Observations moved: {result['moved_obs']} "
        f"({result['moved_active']} active)",
        f"  Relations re-pointed: {result['rels_moved']}"
        + (f" ({result['rels_deduped']} duplicates removed)"
           if result["rels_deduped"] else ""),
        "  Source entity soft-deleted.",
    ]
    return "\n".join(lines)


def tool_list_entities(vault: str = "", entity_type: str = "",
                       offset: int = 0, limit: int = 20) -> str:
    """List entities with optional filters.

    Args:
        vault: Filter by vault (empty = all vaults).
        entity_type: Filter by type (empty = all types).
        offset: Pagination offset.
        limit: Max results (1-50).

    Returns:
        Paginated entity list.
    """
    limit = min(max(limit, 1), 50)
    entities, total = list_entities(
        vault=vault or None,
        entity_type=entity_type or None,
        offset=offset,
        limit=limit,
    )

    if not entities:
        return "No entities found."

    lines = [f"Entities ({total} total, showing {offset + 1}-{offset + len(entities)}):"]
    for ent in entities:
        obs_count = len(get_observations(ent.id))
        lines.append(f"  {ent.name} ({ent.entity_type}) [{ent.vault}] - {obs_count} observations")
        lines.append(f"    ID: {ent.id}")

    if offset + len(entities) < total:
        lines.append(f"\nUse offset={offset + len(entities)} for next page.")

    return "\n".join(lines)


def tool_add_observation(name_or_id: str, content: str,
                         vault: str = "", source: str = "",
                         supersedes: str = "",
                         occurred_at: str = "") -> str:
    """Add an observation (fact) to an existing entity.

    Args:
        name_or_id: Entity name or ID.
        content: The observation text.
        vault: Vault name (helps disambiguate names).
        source: Optional source attribution.
        supersedes: Optional observation ID that this replaces. The old
                    observation is kept for history but excluded from search.
        occurred_at: Optional ISO date/datetime for when the fact actually
                     happened. Defaults to empty, meaning "use ingestion time".

    Returns:
        Confirmation or error.
    """
    entity = resolve_entity(name_or_id, vault or None)
    if entity is None:
        return f"Entity not found: '{name_or_id}'"

    obs = add_observation(entity.id, content, source=source,
                          supersedes=supersedes, occurred_at=occurred_at)
    if obs is None:
        return "Error: failed to add observation."

    msg = f"Observation added to '{entity.name}': id={obs.id}"
    not_retired = ""
    if supersedes:
        old = get_observation(supersedes)
        if old is not None and old.superseded_by == obs.id:
            msg += f", supersedes={supersedes}"
        else:
            not_retired = (f"\n  Warning: '{supersedes}' was NOT superseded: no such observation "
                           f"in vault '{entity.vault}'. The new fact is saved.")
    if obs.occurred_at:
        msg += f", occurred_at={obs.occurred_at}"
    msg += not_retired
    msg += _truncation_note(entity.entity_type, entity.name, [content])
    msg += related_note(entity.vault, [obs])
    return msg


def tool_add_observations(name_or_id: str, contents: list[str],
                          vault: str = "", source: str = "",
                          occurred_at: list[str] | None = None) -> str:
    """Add multiple observations to a single entity in one call.

    Each list item becomes its own observation (one embedding per fact —
    atomicity preserved per CLAUDE.md), but the MCP round-trip and the
    embed/save work are collapsed to one batch.

    Args:
        name_or_id: Entity name or ID.
        contents: List of observation strings, one atomic fact per item
                  (e.g., ["Fact 1", "Fact 2"]). Contents are never split, so a
                  fact containing '|' is stored verbatim.
        vault: Vault name (helps disambiguate names).
        source: Optional source attribution applied to all added observations.
        occurred_at: Optional parallel list of ISO date/datetime strings (event
                     time), same length as contents. Use "" for items with no
                     known event time. Omit entirely to use ingestion time.

    Returns:
        Confirmation listing each added observation ID, or error.
    """
    items = _coerce_str_list(contents)
    if not items:
        return "Error: contents is required (a non-empty list of strings)."

    # Validate occurred_at against the RAW contents, before blanks are dropped,
    # so the caller's parallel-list indices are the ones being checked.
    when_list: list[str] | None = None
    if occurred_at is not None:
        raw = contents if isinstance(contents, list) else [contents]
        if isinstance(occurred_at, str):
            occurred_at = [occurred_at]
        if len(occurred_at) != len(raw):
            return (
                f"Error: occurred_at has {len(occurred_at)} entries but contents "
                f"has {len(raw)} — they must match (or omit occurred_at)."
            )
        # Re-pair after dropping blank contents.
        when_list = [
            (occurred_at[i] or "")
            for i, c in enumerate(raw)
            if str(c or "").strip()
        ]

    entity = resolve_entity(name_or_id, vault or None)
    if entity is None:
        return f"Entity not found: '{name_or_id}'"

    created = add_observations(entity.id, items, source=source,
                               occurred_at=when_list)
    if not created:
        return "Error: failed to add observations."

    lines = [f"Added {len(created)} observations to '{entity.name}':"]
    for obs in created:
        when = f"  occurred_at={obs.occurred_at}" if obs.occurred_at else ""
        lines.append(f"  id={obs.id}{when}")
    note = _truncation_note(entity.entity_type, entity.name, items)
    if note:
        lines.append(note.strip())
    return "\n".join(lines) + related_note(entity.vault, created)


def tool_delete_observation(observation_id: str) -> str:
    """Remove an observation by ID.

    The delete is soft — undelete_observation restores it. Anything this
    observation superseded is revived, so deleting a correction puts the fact
    it corrected back in play.

    Args:
        observation_id: The observation ID to delete.

    Returns:
        Confirmation or error.
    """
    ok, revived = delete_observation_detailed(observation_id)
    if not ok:
        return f"Observation not found: '{observation_id}'"
    msg = f"Observation deleted: {observation_id}"
    if revived:
        msg += f", revived {len(revived)} superseded: {', '.join(revived)}"
    return msg


def tool_undelete_observation(observation_id: str) -> str:
    """Restore a deleted observation by ID.

    Args:
        observation_id: The observation ID to restore.

    Returns:
        Confirmation or error.
    """
    obs = undelete_observation(observation_id)
    if obs is None:
        return (f"Cannot undelete '{observation_id}': unknown ID, not "
                f"deleted, or its entity is gone.")
    state = " (still superseded)" if obs.is_superseded else ""
    return f"Observation restored: {observation_id}{state}"
