"""HTTP front of the prompt-rodent pipeline.

POST /tags   {"text": "...", "llm": true, "more_explicit": false}   header X-DeepSeek-Key: <key> (or RODENT_DEEPSEEK_KEY)
  200 {"tags": [...], "stages": {...}, "timings": {...}, "llm": {"calls", "usage"}}
  400 bad request, 401 key rejected, 402 no balance, 502 DeepSeek failed,
  503 still loading, or a proxy is required and none is configured
GET  /health  200 once the models are loaded

Requests run one at a time (rodent/service.py, shared with the Space).
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rodent import pipeline, service
from rodent.assets import verify_assets

PORT = int(os.environ.get("RODENT_PORT", "8790"))
KEY_HEADER = "X-DeepSeek-Key"
MAX_BODY = 64 * 1024
MAX_TEXT = service.MAX_TEXT

log = logging.getLogger("rodent")
_ready = threading.Event()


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
        if not isinstance(req, dict):
            self._send(400, {"error": "body must be a JSON object"})
            return
        status, payload = service.tag(
            req.get("text"),
            key=self.headers.get(KEY_HEADER),
            use_llm=req.get("llm", True) is not False,
            more_explicit=req.get("more_explicit", False) is True,
            debug=bool(req.get("debug")),
        )
        self._send(status, payload)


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
