"""
InferenceRunner — manages loaded models and executes forward passes.

This is the single entry point for all inference logic. The HTTP server
and the benchmark both talk exclusively to this class, never directly to
model internals.
"""

import time

from engine.model import TwoLayerNet


class InferenceRunner:
    def __init__(self) -> None:
        self._models: dict[str, TwoLayerNet] = {}
        self._start_time = time.time()

    # ── Model management ──────────────────────────────────────────────────────

    def load_model(
        self,
        model_id: str,
        input_size: int,
        hidden_size: int,
        output_size: int,
    ) -> None:
        self._models[model_id] = TwoLayerNet(input_size, hidden_size, output_size)

    def list_models(self) -> list[str]:
        return list(self._models.keys())

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, model_id: str, inputs: list[float]) -> dict:
        if model_id not in self._models:
            return {
                "success": False,
                "error_message": f"Model '{model_id}' not loaded",
                "model_id": model_id,
                "outputs": [],
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()
        outputs = self._models[model_id].forward(inputs)
        latency_ms = (time.perf_counter() - t0) * 1_000

        return {
            "model_id": model_id,
            "outputs": outputs,
            "latency_ms": round(latency_ms, 4),
            "success": True,
            "error_message": "",
        }

    # ── Introspection ─────────────────────────────────────────────────────────

    def get_model_info(self, model_id: str) -> dict | None:
        if model_id not in self._models:
            return None
        model = self._models[model_id]
        return {
            "model_id": model_id,
            "version": "1.0.0",
            "input_shape": [model.input_size],
            "output_shape": [model.output_size],
            "framework": "pure-python",
        }

    def health(self) -> dict:
        return {
            "healthy": True,
            "models_loaded": len(self._models),
            "uptime_seconds": round(time.time() - self._start_time, 2),
        }
