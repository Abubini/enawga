"""
LangSmith tracing for the RAG platform.

Fail-safe by design: when tracing is off, the `langsmith` package is missing, or LangSmith is unreachable, every
helper below quietly does nothing and the app behaves exactly as it did before.

  traced(...)       decorator for async functions (embedding, search, rerank ...). Records only when it runs inside
                    a trace, unless root=True (then it starts its own trace, e.g. an ingestion job).
  span(...)         `with` block that records one step inside the current trace (or starts a trace with root=True).
  start_trace(...)  a trace that outlives the function that created it (a chat turn: the answer streams later).
  annotate(...)     attach extra metadata (fallbacks, errors, counts) to the step that is running right now.
"""
import contextlib
import functools
import logging
import os
import random
import re
from typing import Any, Callable

from app.config import settings

logger = logging.getLogger(__name__)

APP_VERSION = "1.1.0"
_BASE = settings.LANGSMITH_PROJECT or "rag-platform"
PROJECT_CHAT = f"{_BASE}-{settings.APP_ENV}-chat"
PROJECT_INGEST = f"{_BASE}-{settings.APP_ENV}-ingest"

ENABLED = False
if settings.LANGSMITH_TRACING and settings.LANGSMITH_API_KEY:
    try:
        # The SDK reads os.environ, but pydantic only loads .env into `settings`, so export what the SDK needs.
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.LANGSMITH_API_KEY
        os.environ["LANGSMITH_ENDPOINT"] = settings.LANGSMITH_ENDPOINT
        os.environ.setdefault("LANGSMITH_PROJECT", PROJECT_CHAT)
        if settings.LANGSMITH_WORKSPACE_ID:
            os.environ["LANGSMITH_WORKSPACE_ID"] = settings.LANGSMITH_WORKSPACE_ID
        from langsmith import run_helpers as _rh
        from langsmith.run_trees import RunTree
        ENABLED = True
    except Exception as exc:   # package not installed / import problem: run untraced
        logger.warning(f"LangSmith tracing is OFF ({type(exc).__name__}: {exc})")
elif settings.LANGSMITH_TRACING:
    logger.warning("LANGSMITH_TRACING is true but LANGSMITH_API_KEY is empty: tracing is OFF")


# ── What may leave the server ─────────────────────────────────────────────────
MAX_STR = 12_000
_SECRET_KEY = re.compile(r"(^|_)(token|secret|password|passwd|api_?key|authorization|cookie|credential)s?$", re.I)
_CONTENT_KEY = re.compile(
    r"question|message|query|text|content|answer|history|chunks|passages|rewritten|translated|variants|"
    r"completion|response|output|prompt|preview", re.I)
_NOT_CONTENT = re.compile(r"(lang|langs|languages|count|chars|len|_ms|_id|_ids|kind|kinds|type)$", re.I)


def _hide(key: str) -> bool:
    return bool(settings.LANGSMITH_HIDE_CONTENT and _CONTENT_KEY.search(key) and not _NOT_CONTENT.search(key))


def _r(x: Any):
    return round(float(x), 4) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _is_vector(x: Any) -> bool:
    return isinstance(x, (list, tuple)) and len(x) > 16 and all(isinstance(n, (int, float)) for n in x[:8])


def summarize_chunks(chunks: list) -> list[dict]:
    """Which passages were found, from where, and how they scored (the most useful thing when debugging answers)."""
    rows = []
    for c in list(chunks)[:30]:
        if not isinstance(c, dict):
            continue
        text = c.get("text") or ""
        row = {
            "id": c.get("id"), "source_file": c.get("source_file"), "page": c.get("page"), "lang": c.get("lang"),
            "score": _r(c.get("score")), "rrf_score": _r(c.get("rrf_score")),
            "rerank_score": _r(c.get("rerank_score")), "relevance_score": _r(c.get("relevance_score")),
            "chars": len(text),
            "preview": "<hidden>" if settings.LANGSMITH_HIDE_CONTENT else text[:300],
        }
        rows.append({k: v for k, v in row.items() if v is not None})
    return rows


def _scrub(value: Any, key: str = "", depth: int = 0) -> Any:
    """Make anything safe to send: no secrets, no raw bytes, no 1024-number vectors, optional content hiding."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    key = (key or "").replace("-", "_")
    if key and _SECRET_KEY.search(key):
        return "<redacted>"
    if depth > 6:
        return f"<{type(value).__name__}>"
    hide = _hide(key)
    if isinstance(value, str):
        if hide:
            return f"<hidden: {len(value)} chars>"
        return value if len(value) <= MAX_STR else value[:MAX_STR] + f"… [+{len(value) - MAX_STR} chars]"
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"
    if isinstance(value, dict):
        if hide:
            return f"<hidden: {len(value)} fields>"
        return {str(k): _scrub(v, str(k), depth + 1) for k, v in list(value.items())[:100]}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if items and _is_vector(items):
            return f"<vector dim={len(items)}>"
        if items and all(_is_vector(x) for x in items[:3]):
            return f"<{len(items)} vectors, dim={len(items[0])}>"
        if items and all(isinstance(x, dict) and "text" in x for x in items[:3]):
            return summarize_chunks(items)
        if hide:
            return f"<hidden: {len(items)} items>"
        if len(items) > 30 and all(isinstance(x, str) for x in items[:5]):
            return {"count": len(items), "chars": sum(len(x) for x in items if isinstance(x, str))}
        return [_scrub(x, key, depth + 1) for x in items[:50]]
    return f"<{type(value).__name__}>"   # sessions, requests, clients ... never serialise arbitrary objects


def scrub_inputs(inputs: Any) -> dict:
    try:
        return _scrub(inputs if isinstance(inputs, dict) else {"input": inputs})
    except Exception:
        return {"note": "inputs not captured"}


def scrub_outputs(outputs: Any) -> dict:
    try:
        return _scrub(outputs if isinstance(outputs, dict) else {"output": outputs})
    except Exception:
        return {"note": "outputs not captured"}


def _scrub_meta(meta: dict) -> dict:
    return {str(k): _scrub(v, str(k)) for k, v in (meta or {}).items()}


def _fmt_error(error: Any) -> str:
    if isinstance(error, BaseException):
        return f"{type(error).__name__}: {error}"[:2000]
    return str(error)[:2000]


def _add_meta(run: Any, meta: dict) -> None:
    try:
        run.add_metadata(meta)
    except AttributeError:
        run.extra.setdefault("metadata", {}).update(meta)


# ── Handles: one object per run, same API whether tracing is on or off ───────
class _NullHandle:
    id = None

    def child(self, *args, **kwargs): return self
    def meta(self, **kv): pass
    def output(self, **kv): pass
    def tag(self, *names): pass
    def fail(self, error): pass
    def finish(self, error=None): pass

    @contextlib.contextmanager
    def activate(self):
        yield


NULL = _NullHandle()


class _Handle:
    def __init__(self, run: Any):
        self._run = run
        self._done = False
        self._outputs: dict = {}
        self._meta: dict = {}
        self._tags: list = []
        self._error: Any = None

    @property
    def id(self) -> str:
        return str(self._run.id)

    def child(self, name: str, run_type: str = "chain", inputs: dict | None = None,
              metadata: dict | None = None, tags: list | None = None):
        try:
            run = self._run.create_child(
                name=name, run_type=run_type, inputs=scrub_inputs(inputs or {}),
                extra={"metadata": _scrub_meta(metadata or {})}, tags=tags,
            )
            run.post()
            return _Handle(run)
        except Exception as exc:
            logger.debug(f"LangSmith child run failed: {exc}")
            return NULL

    def meta(self, **kv): self._meta.update(kv)
    def output(self, **kv): self._outputs.update(kv)
    def tag(self, *names): self._tags.extend(n for n in names if n)
    def fail(self, error): self._error = error

    def finish(self, error: Any = None) -> None:
        """Close the run (safe to call twice). Never raises."""
        if self._done:
            return
        self._done = True
        try:
            if self._meta:
                _add_meta(self._run, _scrub_meta(self._meta))
            if self._tags:
                try:
                    self._run.add_tags(self._tags)
                except Exception:
                    pass
            err = error or self._error
            self._run.end(
                outputs=scrub_outputs(self._outputs) if self._outputs else None,
                error=_fmt_error(err) if err else None,
            )
            self._run.patch()
        except Exception as exc:
            logger.debug(f"LangSmith finish failed: {exc}")

    @contextlib.contextmanager
    def activate(self):
        """Inside this block, @traced functions and span() nest under this run."""
        try:
            ctx = _rh.tracing_context(parent=self._run)
        except Exception:
            yield
            return
        with ctx:
            yield


def start_trace(name: str, *, inputs: dict, metadata: dict | None = None, tags: list | None = None,
                project: str | None = None, sample: bool = True):
    """Start a root trace. Finish it yourself with .finish(). `sample=True` applies LANGSMITH_SAMPLE_RATE."""
    if not ENABLED:
        return NULL
    if sample and random.random() >= settings.LANGSMITH_SAMPLE_RATE:
        return NULL
    try:
        run = RunTree(
            name=name, run_type="chain", inputs=scrub_inputs(inputs),
            extra={"metadata": _scrub_meta({"env": settings.APP_ENV, "app_version": APP_VERSION, **(metadata or {})})},
            tags=[*(tags or []), settings.APP_ENV], project_name=project or PROJECT_CHAT,
        )
        run.post()
        return _Handle(run)
    except Exception as exc:
        logger.debug(f"LangSmith start_trace failed: {exc}")
        return NULL


@contextlib.contextmanager
def span(name: str, *, run_type: str = "chain", inputs: dict | None = None, metadata: dict | None = None,
         tags: list | None = None, root: bool = False, project: str | None = None):
    """Record one step. Nests under the current trace; with root=True starts its own trace when there is none."""
    parent = _rh.get_current_run_tree() if ENABLED else None
    if not ENABLED or (parent is None and not root):
        yield NULL
        return
    try:
        meta = _scrub_meta(metadata or {})
        if parent is not None:
            run = parent.create_child(name=name, run_type=run_type, inputs=scrub_inputs(inputs or {}),
                                      extra={"metadata": meta}, tags=tags)
        else:
            run = RunTree(name=name, run_type=run_type, inputs=scrub_inputs(inputs or {}),
                          extra={"metadata": {"env": settings.APP_ENV, "app_version": APP_VERSION, **meta}},
                          tags=[*(tags or []), settings.APP_ENV], project_name=project or PROJECT_CHAT)
        run.post()
    except Exception as exc:
        logger.debug(f"LangSmith span failed: {exc}")
        yield NULL
        return
    handle = _Handle(run)
    try:
        with handle.activate():
            yield handle
    except BaseException as exc:   # includes client disconnects (CancelledError); always re-raised
        handle.finish(error=exc)
        raise
    else:
        handle.finish()


def traced(name: str | None = None, run_type: str = "chain", *, root: bool = False, project: str | None = None,
           tags: list | None = None, process_inputs: Callable | None = None):
    """Decorator for ASYNC functions. Secrets/bytes/vectors are scrubbed from inputs and outputs automatically."""
    def decorator(fn):
        if not ENABLED:
            return fn

        def _inputs(inputs):
            try:
                return scrub_inputs(process_inputs(inputs) if process_inputs else inputs)
            except Exception:
                return {"note": "inputs not captured"}

        try:
            options = {"name": name or fn.__name__, "run_type": run_type,
                       "process_inputs": _inputs, "process_outputs": scrub_outputs}
            if tags:
                options["tags"] = list(tags)
            if root and project:
                options["project_name"] = project
            traced_fn = _rh.traceable(**options)(fn)
        except Exception as exc:   # e.g. an old SDK without process_inputs: better untraced than leaking raw data
            logger.warning(f"Could not trace {fn.__name__}: {exc}")
            return fn
        if root:
            return traced_fn

        @functools.wraps(fn)
        async def only_inside_a_trace(*args, **kwargs):
            if _rh.get_current_run_tree() is None:
                return await fn(*args, **kwargs)
            return await traced_fn(*args, **kwargs)
        return only_inside_a_trace
    return decorator


def annotate(**metadata) -> None:
    """Add metadata to the step running right now (e.g. reranker_fallback=True). No-op outside a trace."""
    if not ENABLED:
        return
    try:
        run = _rh.get_current_run_tree()
        if run is not None:
            _add_meta(run, _scrub_meta(metadata))
    except Exception:
        pass


def flush() -> None:
    """Send anything still queued. Call on shutdown so the last traces aren't lost."""
    if not ENABLED:
        return
    try:
        from langsmith.run_trees import get_cached_client
        get_cached_client().flush()
    except Exception as exc:
        logger.debug(f"LangSmith flush failed: {exc}")


if __name__ == "__main__":   # python -m app.core.observability   -> sends one test trace
    logging.basicConfig(level=logging.INFO)
    print(f"tracing enabled: {ENABLED} | chat project: {PROJECT_CHAT} | ingest project: {PROJECT_INGEST}")
    if not ENABLED:
        raise SystemExit("Tracing is OFF: set LANGSMITH_TRACING=true and LANGSMITH_API_KEY in .env, and pip install langsmith")
    root = start_trace("langsmith_smoke_test", inputs={"question": "does tracing work?"},
                       metadata={"session_id": "smoke-test"}, tags=["smoke-test"], sample=False)
    step = root.child("retrieve", inputs={"query": "demo"})
    step.output(chunks=3)
    step.finish()
    root.output(answer="yes")
    root.finish()
    flush()
    print(f"sent trace {root.id}: open LangSmith > Tracing > project '{PROJECT_CHAT}'")