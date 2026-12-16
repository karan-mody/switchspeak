"""A tiny web demo using only the standard library.

GET  /            -> the demo page (index.html)
GET  /api/health  -> {"ok": true, "models": [...]}
POST /api/tag     -> {"text": "...", "model": "default"} => tokens + stats

The same index.html also works with no server at all (e.g. on GitHub Pages):
if /api/health is unreachable, the page loads Python in the browser with
Pyodide and runs SwitchSpeak there.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources

from ..registry import cached_tagger
from ..stats import compute_stats, switch_point_indices

WEB_MODELS = ("default", "baseline")
MAX_CHARS = 2000


def tag_payload(text: str, model: str = "default") -> dict:
    if model not in WEB_MODELS:
        raise ValueError(f"model must be one of {WEB_MODELS}")
    text = text[:MAX_CHARS]
    tagger = cached_tagger(model)
    tokens = tagger.tag(text)
    return {
        "model": tagger.name,
        "tokens": [t.to_dict() for t in tokens],
        "switch_points": switch_point_indices(tokens),
        "stats": compute_stats(tokens).to_dict(),
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = "SwitchSpeak"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj: dict) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = resources.files(__package__).joinpath("index.html").read_bytes()
            self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
        elif self.path == "/api/health":
            self._json(HTTPStatus.OK, {"ok": True, "models": list(WEB_MODELS)})
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/tag":
            return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 64_000)
            req = json.loads(self.rfile.read(length) or b"{}")
            self._json(HTTPStatus.OK, tag_payload(str(req.get("text", "")), str(req.get("model", "default"))))
        except (ValueError, json.JSONDecodeError) as e:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})

    def log_message(self, fmt, *args):  # quieter logs
        pass


def make_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), _Handler)


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    httpd = make_server(host, port)
    print(f"SwitchSpeak demo running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
