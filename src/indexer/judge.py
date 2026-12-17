"""DeepSeek V4.1 Flash on OpenCode Go: search's relevance judge.

Search hands the model all of a search's candidates in one call (vector,
BM25 and exact-string hits; each with its entity and date, in a shuffled
order) and it rates each 0-3 for the query. Search then orders by rating.
Reading the candidates side by side is what MiniLM, scoring one fact at a
time, can't do: it can't tell the fact that answers from the nine on the
same topic that don't.

Measured 2026-12-17 (scratch/memeval2/llmjudge, 137 labelled real queries,
private facts removed) against the MiniLM gate on the same candidates:
must-have coverage at 5/10/15 results 0.60/0.72/0.79 -> 0.76/0.90/0.95,
irrelevant facts in the top 15 4.0 -> 3.3; held on the 50 held-out
queries. p50 3.2 s, p90 4.9 s a search, ~2,950 input tokens.

Facts in LOCAL_VAULTS (the private vault) are never sent: search scores
them with the MiniLM gate as before and maps that score onto the same 0-3
scale. A search of the private vault alone never calls the model.

Falls back to the local gate, never fails a search: MEMORY_INDEX_JUDGE=off,
no Go key, a timeout (MEMORY_INDEX_JUDGE_TIMEOUT, 8 s), an HTTP error, or
an answer that rates under 90% of the facts all give None from collect().
The key comes from OPENCODE_GO_API_KEY, else OpenCode's own login under
the profile (opencode.db, then auth.json), as orchestrator-hub reads it.
Nothing here logs the key or the facts.
"""
from __future__ import annotations

import json
import logging
import os
import random
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)

GO_URL = "https://opencode.ai/zen/go/v1/chat/completions"
MODEL = "deepseek-v4.1-flash"
LOCAL_VAULTS = frozenset({"private"})
# A LOCAL_VAULTS fact's MiniLM gate score on the judge's scale: >= LOCAL_AS_3
# is a 3, >= LOCAL_AS_2 a 2, passing the gate (or rescue) a 1. Tuned on the
# 2026-12-17 labels with private facts in: all-vault coverage at 5/10/15
# 0.62/0.76/0.82 -> 0.74/0.87/0.93 against today's search, private
# must-haves in the top 15 0.89 -> 0.86.
LOCAL_AS_3 = 0.95
LOCAL_AS_2 = 0.5
CAP_CHARS = 1200
# The share of facts an answer must rate to be used.
MIN_RATED = 0.9
# Calls in flight at once; a search waiting for a slot spends its own timeout.
MAX_CONCURRENT = 4
_KEY_TTL_S = 300.0
# A key that got 401 is skipped this long, not for good: one bad answer
# from Go mustn't turn the judge off until the service restarts.
_BAD_KEY_S = 600.0

SYSTEM = ("You check search results for a long-term memory that coding agents query. "
          "You get the agent's search query and the stored facts the search found, numbered. "
          "Rate how much each fact helps whoever asked. Reply with JSON only.")

_pool = ThreadPoolExecutor(max_workers=MAX_CONCURRENT, thread_name_prefix="memory-index-judge")
_key_lock = threading.Lock()
_key_cache: tuple[float, list[str]] = (0.0, [])
_bad_keys: dict[str, float] = {}  # key -> when it got 401


def enabled() -> bool:
    return (os.environ.get("MEMORY_INDEX_JUDGE", "on").strip().lower() or "on") != "off"


def available() -> bool:
    """On, and this box has a Go key to try."""
    return enabled() and bool(_keys())


def timeout_s() -> float:
    try:
        return max(0.5, float(os.environ.get("MEMORY_INDEX_JUDGE_TIMEOUT", "8")))
    except ValueError:
        return 8.0


def _read_keys() -> list[str]:
    """Every Go key this box has, best first: the env, then OpenCode v2's
    opencode.db (read-only), then v1's auth.json. A stale auth.json key next
    to a live opencode.db one is normal after a re-login."""
    keys: list[str] = []
    env = os.environ.get("OPENCODE_GO_API_KEY", "").strip()
    if env:
        keys.append(env)
    base = Path.home() / ".local" / "share" / "opencode"
    db = base / "opencode.db"
    if db.is_file():
        try:
            conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True, timeout=2.0)
            try:
                cols = {row[1] for row in conn.execute("PRAGMA table_info(credential)")}
                if {"integration_id", "value"} <= cols:
                    order = " ORDER BY time_updated DESC" if "time_updated" in cols else ""
                    for (raw,) in conn.execute(
                            f"SELECT value FROM credential WHERE integration_id = 'opencode-go'{order}"):
                        value = json.loads(raw) if isinstance(raw, (str, bytes)) else None
                        if isinstance(value, dict) and value.get("type", "key") == "key":
                            key = value.get("key")
                            if isinstance(key, str) and key.strip():
                                keys.append(key.strip())
            finally:
                conn.close()
        except (sqlite3.Error, ValueError):
            pass
    try:
        block = json.loads((base / "auth.json").read_text(encoding="utf-8")).get("opencode-go")
        if isinstance(block, dict) and isinstance(block.get("key"), str) and block["key"].strip():
            keys.append(block["key"].strip())
    except (OSError, ValueError, AttributeError):
        pass
    return list(dict.fromkeys(keys))


def _keys() -> list[str]:
    global _key_cache
    with _key_lock:
        at, keys = _key_cache
        if time.monotonic() - at > _KEY_TTL_S:
            keys = _read_keys()
            _key_cache = (time.monotonic(), keys)
        return _usable(keys, time.monotonic())


def _usable(keys: list[str], now: float) -> list[str]:
    """`keys` without those that got 401 in the last _BAD_KEY_S."""
    return [k for k in keys if k not in _bad_keys or now - _bad_keys[k] >= _BAD_KEY_S]


def prompt(query: str, facts: list[tuple[str, str]], today: str) -> str:
    """facts: (text, date) in the order shown. The wording is the one measured."""
    lines = [f"Today is {today}.", f"Search query: {query}", "", "Facts found:"]
    for i, (text, when) in enumerate(facts, 1):
        t = text.replace("\n", " | ", 1).replace("\n", " ")
        if len(t) > CAP_CHARS:
            t = t[:CAP_CHARS] + " ..."
        lines.append(f"[{i}] ({when}) {t}")
    lines += ["",
              "Rate every fact for this query:",
              "3 = answers the query, or is a fact the asker needs",
              "2 = useful context for the answer",
              "1 = on the same topic but doesn't help answer it",
              "0 = unrelated, or only shares words with the query",
              "Agent queries are often keyword lists: judge what the agent was looking for, not word overlap. "
              "A fact that a newer fact in this list replaces gets at most 1.",
              f'Answer with one JSON object giving all {len(facts)} ratings, e.g. {{"1": 0, "2": 3}}.']
    return "\n".join(lines)


def parse(content: str, n: int) -> dict[int, int] | None:
    """{fact number: rating} from the model's answer, or None."""
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None
    try:
        raw = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(raw, dict):
        return None
    out: dict[int, int] = {}
    for k, v in raw.items():
        try:
            i, s = int(k), int(v)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= n and 0 <= s <= 3:
            out[i] = s
    return out


class _Unauthorized(Exception):
    pass


def _post(body: dict, key: str, timeout: float) -> str:
    """One chat completion; the answer's text. Raises on any failure, and
    _Unauthorized on a 401 so the next key gets a try. Go asks direct callers
    for a session id and a User-Agent of their own."""
    req = urllib.request.Request(GO_URL, data=json.dumps(body).encode("utf-8"), method="POST", headers={
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": "daemon-hub/memory-index",
        "x-opencode-session": "memory-index-search",
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise _Unauthorized() from None
        raise
    return data["choices"][0]["message"]["content"]


def submit(query: str, facts: list[tuple[str, str, str]]) -> Future | None:
    """Start rating facts [(observation_id, text, date)] for `query` off the
    request thread, or None when the judge is off or has no key. Callers
    must not pass LOCAL_VAULTS facts."""
    if not facts or not enabled():
        return None
    keys = _keys()
    if not keys:
        return None
    order = list(range(len(facts)))
    random.Random(query).shuffle(order)
    shown = [facts[i] for i in order]
    text = prompt(query, [(t, d) for _, t, d in shown], date.today().isoformat())
    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "max_tokens": 64 + 12 * len(shown),
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "stream": False,
    }
    ids = [oid for oid, _, _ in shown]
    return _pool.submit(_rate, body, ids, keys, time.monotonic() + timeout_s())


def _rate(body: dict, ids: list[str], keys: list[str], deadline: float) -> dict[str, int] | None:
    t0 = time.monotonic()
    for key in keys:
        left = deadline - time.monotonic()
        if left <= 0:
            # Waited for a slot past the search's own timeout (a slow Go):
            # the search has its answer already, so don't spend a call.
            return None
        try:
            content = _post(body, key, left)
        except _Unauthorized:
            with _key_lock:
                _bad_keys[key] = time.monotonic()
            continue
        except Exception as e:  # noqa: BLE001 -- any failure means the local ranking
            why = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else type(e).__name__
            logger.warning("judge failed, local ranking: %s", why)
            return None
        rated = parse(content, len(ids))
        if rated is None or len(rated) < MIN_RATED * len(ids):
            logger.warning("judge rated %d of %d facts, local ranking",
                           0 if rated is None else len(rated), len(ids))
            return None
        logger.info("judge rated %d facts in %.1fs", len(ids), time.monotonic() - t0)
        return {ids[i - 1]: s for i, s in rated.items()}
    logger.warning("judge has no working Go key, local ranking")
    return None


def collect(fut: Future | None, started: float) -> dict[str, int] | None:
    """The ratings, or None if they aren't there within the timeout counted
    from `started` (time.monotonic() when the search submitted)."""
    if fut is None:
        return None
    try:
        return fut.result(timeout=max(0.0, timeout_s() - (time.monotonic() - started)))
    except FutureTimeout:
        logger.warning("judge took over %.0fs, local ranking", timeout_s())
        return None
    except Exception as e:  # noqa: BLE001
        logger.warning("judge failed, local ranking: %s", type(e).__name__)
        return None
