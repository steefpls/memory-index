"""ChromaDB + EmbeddingGemma-300m embedding setup.

Uses the onnx-community q8 export, whose graph bakes in mean pooling, the
dense projections, and L2 normalization — the session outputs a finished
`sentence_embedding` tensor directly.

CPU by default. MEMORY_INDEX_EMBED_DEVICE picks the ONNX execution provider:
"auto" (default) takes CUDA when this venv's onnxruntime build offers it (the
`cuda` dependency group in pyproject) and CPU otherwise; "cuda" insists, and
a fallback to CPU is then reported as an error through get_embed_device() and
the /health route so a broken GPU stack never hides as a slow one; "cpu"
never touches the card. On steef-server's GTX 1070 a query embed drops from
~120 ms to ~20 ms and a full re-embed of the vault from tens of minutes to
under one, with vectors identical to CPU within 1e-4.
"""

import logging
import os
import gc
import threading
import time
from contextlib import nullcontext

import chromadb
from chromadb.api.types import EmbeddingFunction, Documents, Embeddings

from src.config import (
    CHROMA_DIR,
    EMBED_ONNX_DIR,
    EMBED_ONNX_FILENAME,
    EMBED_PT_MODEL,
    EMBED_QUERY_PREFIX,
    EMBED_DOC_PREFIX,
    EMBED_MAX_TOKENS,
)

logger = logging.getLogger(__name__)

# Largest single ONNX inference batch. A rename re-embed once passed ~900
# texts in one call and OOM-killed the daemon mid-request (no traceback —
# the process died inside the session run). Batching here is the last line
# of defence; callers with progress reporting (e.g. store re-embed) batch
# on their own side too.
EMBED_BATCH_SIZE = 32

# Upper bound on rows*cols per ONNX session run. Padding expands every row
# to the longest in its chunk, so one 2000-token observation inside a
# 32-row batch means 32x2048 cells through a 300M model — that OOM-killed
# the daemon a second time (batch 8/29, again with no traceback) after
# count-only batching was already in place. Chunking by cells bounds
# attention memory no matter how long individual texts are.
_EMBED_CELL_BUDGET = 8192

EMBED_DEVICE = (os.environ.get("MEMORY_INDEX_EMBED_DEVICE", "auto").strip().lower()
                or "auto")
_CUDA = "CUDAExecutionProvider"
_CPU = "CPUExecutionProvider"


def providers_for(device: str, available: list[str]) -> tuple[list, str | None]:
    """The ONNX providers to ask for, and an error when `cuda` was demanded
    but this build cannot give it. Pure, so it is testable without a GPU.

    kSameAsRequested makes the CUDA arena grow by exactly what a run needs
    rather than doubling. It does not make it give anything back: the arena
    keeps its peak (2.9 GB live on 2026-09-25, against ~400 MiB for the
    session and weights) until a run asks it to shrink; see _ArenaReleaser.
    """
    if device not in ("auto", "cuda", "cpu"):
        return [_CPU], f"MEMORY_INDEX_EMBED_DEVICE={device!r} is not one of auto, cuda, cpu"
    if device == "cpu":
        return [_CPU], None
    if _CUDA in available:
        return [(_CUDA, {"arena_extend_strategy": "kSameAsRequested"}), _CPU], None
    if device == "cuda":
        return [_CPU], ("this onnxruntime build has no CUDA provider (available: "
                        + ", ".join(available) + "); install the `cuda` dependency group")
    return [_CPU], None


# Every CUDA session in the process (the embedder and the reranker's gate) is
# created and smoke-tested under this lock, one at a time. At the 2026-10-10
# 00:00 restart the gate's warm-up thread opened its CUDA session in the same
# second as the embedder's; the embedder's first run then failed with
# NOT_IMPLEMENTED (RequireCudnnHandle) and it stayed on the CPU for the life
# of the process. At the 23:10 start the gate was still downloading its model,
# so the two never overlapped and both came up on CUDA.
_cuda_open_lock = threading.Lock()
_dlls_preloaded = False
# A failed CUDA smoke test is retried this many times, after this pause,
# before the session falls back to the CPU.
_CUDA_RETRIES = 1
_CUDA_RETRY_PAUSE = 2.0


def open_session(path: str, sess_opts, providers: list, smoke, label: str):
    """An ONNX session on `providers`, proven by `smoke(session)` when CUDA.

    Returns (session, error): error says why a wanted CUDA session is not the
    one returned. Serialised by _cuda_open_lock (see above).
    """
    global _dlls_preloaded
    import onnxruntime as ort

    if providers[0] == _CPU:
        return ort.InferenceSession(path, sess_opts, providers=providers), None
    with _cuda_open_lock:
        # onnxruntime-gpu finds the CUDA/cuDNN DLLs from the nvidia-* wheels
        # only when told to look; a plain CPU build has nothing to preload.
        if not _dlls_preloaded and hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception as e:  # pragma: no cover - depends on the venv
                logger.debug("preload_dlls: %s", e)
        _dlls_preloaded = True
        err = None
        for attempt in range(_CUDA_RETRIES + 1):
            session = None
            try:
                session = ort.InferenceSession(path, sess_opts, providers=providers)
                if session.get_providers()[0] != _CUDA:
                    raise RuntimeError("the session came up on " + session.get_providers()[0])
                # A CUDA session can be created and still die on its first run
                # (cuDNN 9.26 on Pascal: CUDNN_STATUS_EXECUTION_FAILED), so
                # prove it here rather than on the first search of the day.
                smoke(session)
                if err:
                    logger.warning("%s: CUDA came up on retry %d after: %s", label, attempt, err)
                return session, None
            except Exception as e:
                err = f"CUDA session failed, using CPU: {str(e)[:300]}"
                del session
                gc.collect()
                if attempt < _CUDA_RETRIES:
                    logger.warning("%s: %s; retrying", label, err)
                    time.sleep(_CUDA_RETRY_PAUSE)
        logger.error("%s: %s", label, err)
        return ort.InferenceSession(path, sess_opts, providers=[_CPU]), err


def _release_seconds() -> float:
    raw = os.environ.get("MEMORY_INDEX_ARENA_RELEASE_SECONDS", "").strip()
    try:
        return max(0.0, float(raw)) if raw else 30.0
    except ValueError:
        logger.warning("MEMORY_INDEX_ARENA_RELEASE_SECONDS=%r is not a number; using 30", raw)
        return 30.0


# Seconds with no embedding run after which a CUDA session gives its arena
# back to the card (see _ArenaReleaser); 0 never releases it.
ARENA_RELEASE_SECONDS = _release_seconds()


def run_config_for(provider: str, shrink: bool = False) -> dict[str, str]:
    """RunOptions entries for a run of a session led by `provider`. Pure, so
    it is testable without a GPU.

    `shrink` asks a CUDA run to hand the arena's free chunks back to the card
    when it ends. Only the load-time smoke run and the idle release run ask
    for it. Shrinking on every run (2026-09-25, 77a664c) kept the process at
    ~410 MiB but made every run allocate its ~1.6 GB of working memory afresh,
    so a single query went from ~72 to ~138 ms. CPU memory is never touched.
    """
    if shrink and provider == _CUDA:
        return {"memory.enable_memory_arena_shrinkage": "gpu:0"}
    return {}


def _run_options(session, shrink: bool = False):
    """The RunOptions for `session` (see run_config_for), or None for none."""
    config = run_config_for(session.get_providers()[0], shrink)
    if not config:
        return None
    import onnxruntime as ort
    opts = ort.RunOptions()
    for key, value in config.items():
        opts.add_run_config_entry(key, value)
    return opts


class _ArenaReleaser:
    """Gives a CUDA session's arena back to the card once runs go quiet.

    The arena keeps its peak (~2 GB after one query, 2.9 GB live after two
    days) until a run asks it to shrink. Normal runs don't, so a burst of
    searches stays fast; `after` seconds past the last run, a background
    thread makes one tiny run that does, and the process drops back to
    ~410 MiB. Every session run goes through `lock`, so the release run never
    overlaps a real one, and a run during the wait pushes the release back.
    """

    def __init__(self, release, after: float):
        self._release = release
        self._after = after
        self.lock = threading.Condition(threading.Lock())
        self._last_run = 0.0
        self._dirty = False
        self._closed = False
        self.releases = 0
        self._thread = threading.Thread(target=self._loop, name="arena-release",
                                        daemon=True)
        self._thread.start()

    def ran(self) -> None:
        """Record a run; call with `lock` held."""
        self._last_run = time.monotonic()
        if not self._dirty:
            self._dirty = True
            self.lock.notify_all()

    def _loop(self) -> None:
        with self.lock:
            while not self._closed:
                if not self._dirty:
                    self.lock.wait()
                    continue
                left = self._last_run + self._after - time.monotonic()
                if left > 0:
                    self.lock.wait(left)
                    continue
                self._dirty = False
                try:
                    self._release()
                    self.releases += 1
                except Exception as e:
                    logger.warning("CUDA arena release failed: %s", str(e)[:200])

    def close(self) -> None:
        with self.lock:
            self._closed = True
            self.lock.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=5)


class _FastTokenizerWrapper:
    """Lightweight tokenizer using the `tokenizers` library directly.

    Avoids importing the heavy `transformers` package (~25s on Windows cold start,
    sometimes deadlocks in background threads).
    """

    def __init__(self, tokenizer_json_path: str):
        from tokenizers import Tokenizer
        self._tok = Tokenizer.from_file(tokenizer_json_path)

    def __call__(self, texts: list[str], return_tensors: str = "np",
                 padding: bool = True, truncation: bool = True,
                 max_length: int = EMBED_MAX_TOKENS) -> dict:
        import numpy as np

        if truncation:
            self._tok.enable_truncation(max_length=max_length)
        else:
            self._tok.no_truncation()

        if padding:
            # Gemma pad token id is 0 (<pad>)
            self._tok.enable_padding(pad_id=0)
        else:
            self._tok.no_padding()

        encoded = self._tok.encode_batch(texts)

        ids = np.array([e.ids for e in encoded], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)

        return {"input_ids": ids, "attention_mask": mask}


_client: chromadb.ClientAPI | None = None
_embedding_fn: "GemmaEmbedder | None" = None
_active_backend: str = "not initialized"
# Why the last attempt to build the embedder failed; None once one succeeds.
# /health reports it, because a server whose model won't load still answers
# every probe while every search and write fails (2026-09-23: a half-removed
# onnxruntime package, "has no attribute 'SessionOptions'", for ~25 minutes).
_load_error: str | None = None

# Separate tokenizer instance for length checks (never truncated). It must NOT
# be the embedder's own tokenizer: _FastTokenizerWrapper mutates truncation
# settings on the shared instance per call, so sharing it would race.
_counter_tok = None
_counter_tok_failed = False
_counter_lock = threading.Lock()

# The embedder and the Chroma client are process-wide singletons whose
# construction is expensive (a full EmbeddingGemma-300m ONNX session, ~hundreds
# of MB resident). Every one of store.add_observation(s),
# store._reembed_entity_observations, calibration.calibrate_collection, the
# background auto-librarian thread and search all call get_embedding_function()
# directly, and FastMCP's HTTP transport serves those concurrently — an
# unsynchronized check-then-set let two callers each build a session, with one
# leaked and unreferenced. These locks make construction happen exactly once.
_embedder_lock = threading.Lock()
_client_lock = threading.Lock()


class GemmaEmbedder(EmbeddingFunction[Documents]):
    """EmbeddingGemma-300m embeddings (308M params, 768-dim), ONNX q8.

    The ONNX graph outputs L2-normalized sentence embeddings directly.
    Falls back to PyTorch CPU if the ONNX model is not found.
    """

    _releaser: "_ArenaReleaser | None" = None
    # Held around every use of the tokenizer. Each call sets the shared
    # instance's padding and truncation, and the Rust object refuses that
    # ("Already borrowed") while another thread is encoding: 227 of 320
    # embeds failed with 8 threads before this (2026-12-17). Searches run in
    # worker threads, beside POST /embed and saves.
    _tok_lock = threading.Lock()

    def __init__(self):
        self._ort_session = None
        self._run_opts = None
        self._releaser = None
        self._tokenizer = None
        self._pt_model = None
        self.backend = "not initialized"
        # "cuda" or "cpu" once loaded; device_error says why a wanted CUDA
        # session is not the one running.
        self.device: str | None = None
        self.device_error: str | None = None

        onnx_path = EMBED_ONNX_DIR / EMBED_ONNX_FILENAME
        if onnx_path.exists():
            self._init_onnx(str(onnx_path))
        else:
            self._init_pytorch()

    def _init_onnx(self, onnx_path: str):
        """Load the ONNX model on the provider MEMORY_INDEX_EMBED_DEVICE asks for."""
        logger.info("ONNX init: importing onnxruntime (device=%s)", EMBED_DEVICE)
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        # No persist-optimized-graph flow here: the q8 model uses external
        # weight data, and session creation is only a few seconds.
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # CPU thread tuning (the CPU provider also runs whatever CUDA leaves)
        cores = os.cpu_count() or 4
        usable = max(2, int(cores * 0.5))
        sess_opts.intra_op_num_threads = usable
        sess_opts.inter_op_num_threads = max(1, usable // 4)

        # Tokenizer first: the CUDA smoke test below needs it.
        tokenizer_json = EMBED_ONNX_DIR / "tokenizer.json"
        if tokenizer_json.exists():
            self._tokenizer = _FastTokenizerWrapper(str(tokenizer_json))
        else:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(str(EMBED_ONNX_DIR))

        providers, err = providers_for(EMBED_DEVICE, list(ort.get_available_providers()))
        want_cuda = providers[0] != _CPU
        session, cuda_err = open_session(onnx_path, sess_opts, providers, self._smoke,
                                         "EmbeddingGemma")
        err = err or cuda_err
        self._ort_session = session
        self._run_opts = _run_options(session)
        self._start_releaser(session)
        self.device = "cuda" if session.get_providers()[0] == _CUDA else "cpu"
        self.device_error = err
        if err and not want_cuda:
            logger.warning("EmbeddingGemma: %s", err)

        self.backend = "ONNX + " + self.device.upper()
        logger.info("EmbeddingGemma loaded: %s (%d threads)", self.backend, usable)

    def _smoke(self, session) -> None:
        """One tiny inference through `session`; raises when the provider is broken."""
        import numpy as np
        dummy = self._tokenizer(["warmup"], return_tensors="np", padding=True,
                                truncation=True, max_length=EMBED_MAX_TOKENS)
        feed = {"input_ids": dummy["input_ids"].astype(np.int64),
                "attention_mask": dummy["attention_mask"].astype(np.int64)}
        session.run(["sentence_embedding"], feed, _run_options(session, shrink=True))

    def _start_releaser(self, session) -> None:
        """Start the idle arena release for a CUDA session (see _ArenaReleaser)."""
        release_opts = _run_options(session, shrink=True)
        if release_opts is None or ARENA_RELEASE_SECONDS <= 0:
            return
        import numpy as np
        tiny = self._tokenizer(["release"], return_tensors="np", padding=True,
                               truncation=True, max_length=EMBED_MAX_TOKENS)
        feed = {"input_ids": tiny["input_ids"].astype(np.int64),
                "attention_mask": tiny["attention_mask"].astype(np.int64)}
        self._releaser = _ArenaReleaser(
            lambda: session.run(["sentence_embedding"], feed, release_opts),
            ARENA_RELEASE_SECONDS)

    def _run(self, feed: dict):
        """One run of the ONNX session. Every run goes through here, so the
        idle arena release sees it and never overlaps it."""
        releaser = self._releaser
        with releaser.lock if releaser is not None else nullcontext():
            out = self._ort_session.run(["sentence_embedding"], feed, self._run_opts)
            if releaser is not None:
                releaser.ran()
        return out

    def _init_pytorch(self):
        """Fallback: load via sentence-transformers (PyTorch CPU).

        Prefixes are applied manually before encode(), so encode() must not
        also apply the model's built-in prompts.
        """
        from sentence_transformers import SentenceTransformer
        logger.warning(
            "ONNX model not found at %s — using PyTorch CPU (slower, and %s is "
            "a gated repo requiring HF login). Run scripts/download_model.py "
            "to fetch the ONNX model.",
            EMBED_ONNX_DIR, EMBED_PT_MODEL,
        )
        self._pt_model = SentenceTransformer(EMBED_PT_MODEL)
        self.backend = "PyTorch CPU (no ONNX download)"
        logger.info("EmbeddingGemma loaded: %s", self.backend)

    def warmup(self):
        """Run a single dummy inference to initialize the session."""
        if self._ort_session is not None:
            import numpy as np
            dummy = self._tokenize(["warmup"])
            feed = {
                "input_ids": dummy["input_ids"].astype(np.int64),
                "attention_mask": dummy["attention_mask"].astype(np.int64),
            }
            try:
                self._run(feed)
            except Exception as e:
                logger.warning("Warmup failed: %s", e)
            logger.info("EmbeddingGemma warmup complete")

    def _onnx_embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts via ONNX Runtime CPU. The graph pools and normalizes.

        Large inputs run as sequential bounded chunks: one giant batch
        (hundreds of rows, or a few rows padded out by one monster text)
        blows CPU RAM inside a single session run and has twice OOM-killed
        the daemon with no traceback. Small callers take the single-batch
        fast path unchanged. Returned embeddings align with the input order.
        """
        if not texts:
            return []

        lengths = self._embed_lengths(texts)
        # Greedy pack, input order preserved: a chunk closes when adding the
        # next row would breach the row cap or the cell budget.
        chunks: list[list[int]] = []
        cur: list[int] = []
        cur_max = 0
        for idx, ln in enumerate(lengths):
            ln = max(int(ln), 1)
            if cur and (len(cur) + 1 > EMBED_BATCH_SIZE
                        or (len(cur) + 1) * max(cur_max, ln) > _EMBED_CELL_BUDGET):
                chunks.append(cur)
                cur = []
                cur_max = 0
            cur.append(idx)
            cur_max = max(cur_max, ln)
        if cur:
            chunks.append(cur)

        if len(chunks) == 1 and len(chunks[0]) == len(texts):
            return self._onnx_embed_batch(list(texts))

        out: list[list[float] | None] = [None] * len(texts)
        for chunk in chunks:
            embs = self._onnx_embed_batch([texts[i] for i in chunk])
            for pos, emb in zip(chunk, embs):
                out[pos] = emb
        return [e for e in out if e is not None]

    def _embed_lengths(self, texts: list[str]) -> list[int]:
        """Truncated token length per text (no padding, no inference)."""
        tok = self._tokenizer
        with self._tok_lock:
            if isinstance(tok, _FastTokenizerWrapper):
                tok._tok.enable_truncation(max_length=EMBED_MAX_TOKENS)
                tok._tok.no_padding()
                return [len(e.ids) for e in tok._tok.encode_batch(list(texts))]
            enc = tok(list(texts), padding=False, truncation=True,
                      max_length=EMBED_MAX_TOKENS)["input_ids"]
            return [len(row) for row in enc]

    def _tokenize(self, texts: list[str]) -> dict:
        """Padded, truncated model input for one batch."""
        with self._tok_lock:
            return self._tokenizer(texts, return_tensors="np",
                                   padding=True, truncation=True,
                                   max_length=EMBED_MAX_TOKENS)

    def _onnx_embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Run one bounded inference batch through the ONNX session."""
        import numpy as np

        inp = self._tokenize(list(texts))
        ids = inp["input_ids"].astype(np.int64)
        mask = inp["attention_mask"].astype(np.int64)
        feed = {"input_ids": ids, "attention_mask": mask}

        try:
            out = self._run(feed)[0]  # (batch, 768)
        except Exception as e:
            # Fallback: embed one at a time
            logger.warning("Batch embed failed, falling back to individual: %s", str(e)[:120])
            results = []
            for text in texts:
                inp1 = self._tokenize([text])
                ids1 = inp1["input_ids"].astype(np.int64)
                mask1 = inp1["attention_mask"].astype(np.int64)
                out1 = self._run({"input_ids": ids1, "attention_mask": mask1})[0]
                results.append(out1[0].tolist())
            return results

        return [out[i].tolist() for i in range(out.shape[0])]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self._ort_session is not None:
            return self._onnx_embed(texts)
        embeddings = self._pt_model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def __call__(self, input: Documents) -> Embeddings:
        """Embed documents with the document prefix. Called by ChromaDB at add time."""
        return self._embed([EMBED_DOC_PREFIX + t for t in input])

    def embed_queries(self, queries: list[str]) -> list[list[float]]:
        """Embed queries with the retrieval query prefix. Used at query time."""
        return self._embed([EMBED_QUERY_PREFIX + q for q in queries])

    def close(self) -> None:
        """Stop the arena release and drop model/session references."""
        releaser, self._releaser = self._releaser, None
        if releaser is not None:
            releaser.close()
        self._ort_session = None
        self._run_opts = None
        self._tokenizer = None
        self._pt_model = None
        self.backend = "released"


def get_embedding_function() -> GemmaEmbedder:
    """Get or create the singleton GemmaEmbedder (one instance, whichever device).

    Thread-safe: the double-checked lock means concurrent first-callers (a
    search racing a write, say) block on one construction instead of each
    building — and leaking — their own ONNX session.
    """
    global _embedding_fn, _active_backend, _load_error
    fn = _embedding_fn
    if fn is not None:
        return fn
    with _embedder_lock:
        if _embedding_fn is None:
            try:
                built = GemmaEmbedder()
            except Exception as e:
                _load_error = f"{type(e).__name__}: {e}"
                raise
            _load_error = None
            _active_backend = built.backend
            _embedding_fn = built
        return _embedding_fn


def release_embedding_function() -> None:
    """Release the embedding singleton."""
    global _embedding_fn, _active_backend
    with _embedder_lock:
        if _embedding_fn is not None:
            try:
                _embedding_fn.close()
            finally:
                _embedding_fn = None
                _active_backend = "not initialized"
                gc.collect()


def get_active_backend() -> str:
    """Return active backend if initialized, else 'not initialized'."""
    return _active_backend


def get_load_error() -> str | None:
    """Why the embedder failed to load on its last attempt, or None."""
    return _load_error


def get_embed_device() -> dict:
    """What was asked for and what is running, for memory_status and /health.

    `active` is None until the first embed loads the model; `error` is set
    when a wanted CUDA session is not the one answering, so a GPU stack that
    broke on a package bump shows up as a fault instead of as slower searches.
    """
    fn = _embedding_fn
    return {
        "requested": EMBED_DEVICE,
        "active": getattr(fn, "device", None) if fn is not None else None,
        "error": getattr(fn, "device_error", None) if fn is not None else None,
    }


def count_tokens(texts: list[str]) -> list[int] | None:
    """Count tokens per text with the model's tokenizer, WITHOUT truncation.

    Used by the long-text guard: anything over EMBED_MAX_TOKENS is silently
    cut by the embedder while SQLite keeps the full text, so callers must be
    told to split. Returns None when the tokenizer is unavailable (model not
    downloaded) — callers then skip the check rather than guessing from
    character counts, which do not predict wordpiece lengths.
    """
    global _counter_tok, _counter_tok_failed
    if _counter_tok is None and not _counter_tok_failed:
        with _counter_lock:
            if _counter_tok is None and not _counter_tok_failed:
                try:
                    from tokenizers import Tokenizer
                    tok_path = EMBED_ONNX_DIR / "tokenizer.json"
                    if not tok_path.exists():
                        _counter_tok_failed = True
                    else:
                        _counter_tok = Tokenizer.from_file(str(tok_path))
                except Exception as e:
                    logger.warning("Token counter unavailable: %s", e)
                    _counter_tok_failed = True
    tok = _counter_tok
    if tok is None:
        return None
    try:
        with _counter_lock:
            tok.no_truncation()
            tok.no_padding()
            enc = tok.encode_batch(list(texts))
        return [len(e.ids) for e in enc]
    except Exception as e:
        logger.warning("Token counting failed: %s", e)
        return None


def get_chroma_client() -> chromadb.ClientAPI:
    """Get or create the singleton ChromaDB PersistentClient (thread-safe)."""
    global _client
    client = _client
    if client is not None:
        return client
    with _client_lock:
        if _client is None:
            CHROMA_DIR.mkdir(parents=True, exist_ok=True)
            _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return _client


def get_collection(collection_name: str) -> chromadb.Collection:
    """Get or create a ChromaDB collection without attaching an embedder."""
    client = get_chroma_client()
    return client.get_or_create_collection(name=collection_name)
