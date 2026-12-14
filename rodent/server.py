"""HTTP front of the prompt-rodent pipeline.

POST /tags   {"text": "...", "llm": true, "more_explicit": false}   header X-DeepSeek-Key: <key> (or RODENT_DEEPSEEK_KEY)
  200 {"tags": [...], "stages": {...}, "timings": {...}, "llm": {"calls", "usage"}}
  400 bad request, 401 key rejected, 402 no balance, 502 DeepSeek failed,
  503 still loading, or a proxy is required and none is configured
GET  /health  200 once the models are loaded

Requests run one at a time: the models share one GPU and the pipeline is a
few seconds long, so a queue is simpler and no slower than contention.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rodent import llm, pipeline
from rodent.assets import verify_assets

PORT = int(os.environ.get("RODENT_PORT", "8790"))
KEY_HEADER = "X-DeepSeek-Key"
MAX_BODY = 64 * 1024
MAX_TEXT = 4000

log = logging.getLogger("rodent")
_lock = threading.Lock()
_ready = threading.Event()


def _mask(key: str) -> str:
    return f"{key[:5]}…{key[-4:]}" if key else "(none)"


class Handler(BaseHTTPRequestHandler):
    server_version = "prompt-rodent/1"

    def log_message(self, fmt, *args):  # the default writes every request to stderr
        return

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200 if _ready.is_set() else 503, {"ready": _ready.is_set()})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/tags":
            self._send(404, {"error": "not found"})
            return
        if not _ready.is_set():
            self._send(503, {"error": "loading models", "code": "RODENT_LOADING"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            self._send(400, {"error": "body missing or too large"})
            return
        try:
            req = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeDecodeError):
            self._send(400, {"error": "body is not JSON"})
            return
        text = req.get("text") if isinstance(req, dict) else None
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            self._send(400, {"error": f"text must be a non-empty string of at most {MAX_TEXT} characters"})
            return
        use_llm = req.get("llm", True) is not False
        more_explicit = req.get("more_explicit", False) is True
        key = (self.headers.get(KEY_HEADER) or "").strip() or llm.default_key()
        if use_llm and not key:
            self._send(401, {"error": "No DeepSeek API key", "code": "DEEPSEEK_NO_KEY"})
            return
        if use_llm and not llm.can_call():
            self._send(503, {"error": "A proxy is required and none is configured", "code": "DEEPSEEK_PROXY_UNCONFIGURED"})
            return

        with _lock:
            state = llm.begin_request(key)
            try:
                out = pipeline.run(text, use_llm=use_llm, more_explicit=more_explicit)
            except Exception as e:
                log.error("pipeline failed: %s", e)
                traceback.print_exc()
                self._send(500, {"error": f"{type(e).__name__}: {e}"})
                return

        log.info("tags: %d chars -> %d tags in %.2fs, %d LLM calls, key %s, usage %s", len(text), len(out["tags"]),
                 out["timings"].get("total", 0), state.calls, _mask(key), state.usage)
        if llm.HTTP_UNAUTHORIZED in state.statuses:
            self._send(401, {"error": "DeepSeek rejected the API key (HTTP 401)", "code": "DEEPSEEK_BAD_KEY"})
            return
        if llm.HTTP_PAYMENT_REQUIRED in state.statuses:
            self._send(402, {"error": "The DeepSeek account has no balance left (HTTP 402)", "code": "DEEPSEEK_NO_BALANCE"})
            return
        if use_llm and state.calls and not any(s == 200 for s in state.statuses):
            self._send(502, {"error": f"Every DeepSeek call failed (statuses {sorted(set(state.statuses))})",
                             "code": "DEEPSEEK_HTTP"})
            return
        if not req.get("debug"):
            out.pop("log", None)
        out["llm"] = {"calls": state.calls, "usage": state.usage}
        self._send(200, out)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    verify_assets()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log.info("listening on %d, loading models", PORT)
    pipeline.warm()
    _ready.set()
    log.info("ready (classifier %s, rewriter %s)", pipeline.CLASSIFIER_DIR, pipeline.T5_DIR)
    threading.Event().wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
