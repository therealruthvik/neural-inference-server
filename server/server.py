"""
HTTP inference server — implements the InferenceService proto contract over JSON.

Endpoints:
  POST /predict        InferenceRequest  → InferenceResponse
  GET  /models         list loaded model IDs
  GET  /models/<id>    ModelInfo for one model
  GET  /health         HealthResponse

Usage:
  bazel run //:server           # port 8080 (default)
  bazel run //:server -- 9090   # custom port
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

from engine.runner import InferenceRunner

_runner = InferenceRunner()


def _bootstrap_models() -> None:
    """Load the default model registry at startup."""
    models = [
        ("classifier_v1", 128,  256,  10),
        ("embedder_v1",   512, 1024,  64),
        ("detector_v1",    64,  128,   5),
        ("regressor_v1",  256,  512,   1),
    ]
    for model_id, inp, hid, out in models:
        _runner.load_model(model_id, inp, hid, out)


class InferenceHandler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args) -> None:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        print(f"[{ts}] {fmt % args}", file=sys.stderr, flush=True)

    def _json(self, code: int, body: dict) -> None:
        payload = json.dumps(body, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n)) if n else {}

    # ── GET ───────────────────────────────────────────────────────────────────

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/")

        if path == "/health":
            self._json(200, _runner.health())

        elif path == "/models":
            self._json(200, {"models": _runner.list_models()})

        elif path.startswith("/models/"):
            model_id = path[len("/models/"):]
            info = _runner.get_model_info(model_id)
            if info:
                self._json(200, info)
            else:
                self._json(404, {"error": f"Model '{model_id}' not found"})

        else:
            self._json(404, {"error": "Not found"})

    # ── POST ──────────────────────────────────────────────────────────────────

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/")

        if path == "/predict":
            body     = self._body()
            model_id = body.get("model_id", "")
            inputs   = body.get("inputs",   [])
            result   = _runner.predict(model_id, inputs)
            self._json(200 if result["success"] else 400, result)

        else:
            self._json(404, {"error": "Not found"})


def main() -> None:
    host = "127.0.0.1"
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080

    _bootstrap_models()
    loaded = _runner.list_models()

    srv = HTTPServer((host, port), InferenceHandler)
    print(f"Inference server  →  http://{host}:{port}", flush=True)
    print(f"Models loaded     →  {loaded}", flush=True)
    print("Press Ctrl-C to stop.\n", flush=True)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        srv.server_close()


if __name__ == "__main__":
    main()
