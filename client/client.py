"""
Python SDK for InferenceService — implements the proto contract over JSON/HTTP.

Designed to mirror what a grpc-generated stub would look like so swapping to
real gRPC later is a drop-in replacement at the call site.
"""

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class InferenceResponse:
    model_id:      str
    outputs:       list[float]
    latency_ms:    float
    success:       bool
    error_message: str


@dataclass
class ModelInfo:
    model_id:     str
    version:      str
    input_shape:  list[int]
    output_shape: list[int]
    framework:    str


class InferenceClient:
    """Synchronous HTTP client for the inference server."""

    def __init__(
        self,
        host:    str   = "127.0.0.1",
        port:    int   = 8080,
        timeout: float = 5.0,
    ) -> None:
        self._base = f"http://{host}:{port}"
        self._timeout = timeout

    # ── Transport ─────────────────────────────────────────────────────────────

    def _get(self, path: str) -> dict:
        with urllib.request.urlopen(
            self._base + path, timeout=self._timeout
        ) as resp:
            return json.loads(resp.read())

    def _post(self, path: str, body: dict) -> dict:
        data = json.dumps(body, separators=(",", ":")).encode()
        req  = urllib.request.Request(
            self._base + path,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            return json.loads(resp.read())

    # ── InferenceService RPC surface ──────────────────────────────────────────

    def predict(self, model_id: str, inputs: list[float]) -> InferenceResponse:
        raw = self._post("/predict", {"model_id": model_id, "inputs": inputs})
        return InferenceResponse(
            model_id      = raw.get("model_id", model_id),
            outputs       = raw.get("outputs", []),
            latency_ms    = raw.get("latency_ms", 0.0),
            success       = raw.get("success", False),
            error_message = raw.get("error_message", ""),
        )

    def health(self) -> dict:
        return self._get("/health")

    def list_models(self) -> list[str]:
        return self._get("/models").get("models", [])

    def get_model_info(self, model_id: str) -> ModelInfo:
        raw = self._get(f"/models/{model_id}")
        return ModelInfo(
            model_id     = raw["model_id"],
            version      = raw["version"],
            input_shape  = raw["input_shape"],
            output_shape = raw["output_shape"],
            framework    = raw["framework"],
        )

    # ── Utility ───────────────────────────────────────────────────────────────

    def wait_for_ready(self, retries: int = 20, delay: float = 0.3) -> bool:
        """Poll /health until the server responds or retries are exhausted."""
        for _ in range(retries):
            try:
                self.health()
                return True
            except (urllib.error.URLError, ConnectionRefusedError):
                time.sleep(delay)
        return False
