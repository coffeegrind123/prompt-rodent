"""One tagging request, shared by the HTTP service (rodent/server.py) and the
Hugging Face Space (space/app.py): input checks, the per-request DeepSeek key,
one request at a time through the pipeline, and DeepSeek's answers turned into
a status and an error code.

The key is used for this request only. It is never logged, only its masked
form.
"""
from __future__ import annotations

import logging
import threading
import traceback
from typing import Any, Dict, Optional, Tuple

from rodent import llm, pipeline

MAX_TEXT = 4000

log = logging.getLogger("rodent")

# The models are loaded once and shared; a request takes a few seconds, so a
# queue is simpler and no slower than contention.
_lock = threading.Lock()


def mask(key: str) -> str:
    return f"{key[:5]}…{key[-4:]}" if key else "(none)"


def tag(text: Any, *, key: Optional[str], use_llm: bool = True, more_explicit: bool = False,
        debug: bool = False) -> Tuple[int, Dict[str, Any]]:
    """Run one request. Returns an HTTP-style status and the payload: the
    pipeline's output (plus "llm" usage) on 200, {"error", "code"?} otherwise.

    `key` falls back to RODENT_DEEPSEEK_KEY when empty.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
        return 400, {"error": f"text must be a non-empty string of at most {MAX_TEXT} characters",
                     "code": "RODENT_BAD_TEXT"}
    key = (key or "").strip() or llm.default_key()
    if use_llm and not key:
        return 401, {"error": "No DeepSeek API key", "code": "DEEPSEEK_NO_KEY"}
    if use_llm and not llm.can_call():
        return 503, {"error": "A proxy is required and none is configured", "code": "DEEPSEEK_PROXY_UNCONFIGURED"}

    with _lock:
        state = llm.begin_request(key)
        try:
            out = pipeline.run(text, use_llm=use_llm, more_explicit=more_explicit)
        except Exception as e:
            log.error("pipeline failed: %s", e)
            traceback.print_exc()
            return 500, {"error": f"{type(e).__name__}: {e}"}

    log.info("tags: %d chars -> %d tags in %.2fs, %d LLM calls, key %s, usage %s", len(text), len(out["tags"]),
             out["timings"].get("total", 0), state.calls, mask(key), state.usage)
    if llm.HTTP_UNAUTHORIZED in state.statuses:
        return 401, {"error": "DeepSeek rejected the API key (HTTP 401)", "code": "DEEPSEEK_BAD_KEY"}
    if llm.HTTP_PAYMENT_REQUIRED in state.statuses:
        return 402, {"error": "The DeepSeek account has no balance left (HTTP 402)", "code": "DEEPSEEK_NO_BALANCE"}
    if use_llm and state.calls and not any(s == 200 for s in state.statuses):
        return 502, {"error": f"Every DeepSeek call failed (statuses {sorted(set(state.statuses))})",
                     "code": "DEEPSEEK_HTTP"}
    if not debug:
        out.pop("log", None)
    out["llm"] = {"calls": state.calls, "usage": state.usage}
    return 200, out
