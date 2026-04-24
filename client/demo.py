"""
End-to-end demo: exercises every server endpoint and prints a readable report.

Usage:
  bazel run //:demo                       # 127.0.0.1:8080
  bazel run //:demo -- 127.0.0.1 9090    # custom host:port
"""

import random
import sys

from client.client import InferenceClient


def main() -> None:
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080

    client = InferenceClient(host=host, port=port)

    print(f"Connecting to http://{host}:{port} …")
    if not client.wait_for_ready():
        print("Server not reachable. Run:  bazel run //:server")
        sys.exit(1)

    # ── Health ────────────────────────────────────────────────────────────────
    h = client.health()
    print(f"\nHealth   →  healthy={h['healthy']}  "
          f"models={h['models_loaded']}  uptime={h['uptime_seconds']}s")

    # ── Model registry ────────────────────────────────────────────────────────
    models = client.list_models()
    print(f"\nModels ({len(models)}):")
    for mid in models:
        info = client.get_model_info(mid)
        print(f"  {mid:<22}  in={info.input_shape}  out={info.output_shape}"
              f"  v{info.version}  ({info.framework})")

    # ── Predictions ───────────────────────────────────────────────────────────
    print(f"\nPredictions:")
    for mid in models:
        info    = client.get_model_info(mid)
        inputs  = [random.gauss(0, 1) for _ in range(info.input_shape[0])]
        resp    = client.predict(mid, inputs)

        if resp.success:
            top_i  = resp.outputs.index(max(resp.outputs))
            top_p  = resp.outputs[top_i]
            print(f"  {mid:<22}  top={top_i}  conf={top_p:.4f}  "
                  f"latency={resp.latency_ms:.3f}ms")
        else:
            print(f"  {mid:<22}  FAILED — {resp.error_message}")


if __name__ == "__main__":
    main()
