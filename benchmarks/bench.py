"""
Latency and throughput benchmark for the inference server.

Measures per-model RPS, p50/p95/p99 latency after a configurable warm-up.

Usage:
  bazel run //:bench                         # 127.0.0.1:8080, 500 req/model
  bazel run //:bench -- 127.0.0.1 8080 1000 # custom host/port/count
"""

import random
import statistics
import sys
import time

from client.client import InferenceClient


def _run_model(
    client: InferenceClient,
    model_id: str,
    input_size: int,
    n: int,
    warmup: int,
) -> dict:
    inputs = [random.gauss(0, 1) for _ in range(input_size)]
    errors = 0

    # Warm-up — let the server JIT any one-time work
    for _ in range(warmup):
        client.predict(model_id, inputs)

    latencies_ms: list[float] = []
    t_wall = time.perf_counter()

    for _ in range(n):
        t0 = time.perf_counter()
        resp = client.predict(model_id, inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1_000)
        if not resp.success:
            errors += 1

    elapsed = time.perf_counter() - t_wall
    s = sorted(latencies_ms)

    return {
        "model_id":       model_id,
        "requests":       n,
        "errors":         errors,
        "rps":            round(n / elapsed, 1),
        "p50_ms":         round(statistics.median(s), 3),
        "p95_ms":         round(s[int(0.95 * len(s))], 3),
        "p99_ms":         round(s[int(0.99 * len(s))], 3),
        "mean_ms":        round(statistics.mean(s), 3),
        "stddev_ms":      round(statistics.stdev(s) if len(s) > 1 else 0.0, 3),
    }


def main() -> None:
    host   = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    port   = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
    n      = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    warmup = max(10, n // 20)

    client = InferenceClient(host=host, port=port)
    print(f"Connecting to http://{host}:{port} …")
    if not client.wait_for_ready():
        print("Server not reachable. Run:  bazel run //:server")
        sys.exit(1)

    models = client.list_models()
    print(f"\nBenchmark: {len(models)} models × {n} requests (warmup={warmup})\n")

    hdr = f"{'Model':<22} {'RPS':>7} {'p50ms':>7} {'p95ms':>7} {'p99ms':>7} {'mean':>7} {'±':>6} {'err':>4}"
    print(hdr)
    print("─" * len(hdr))

    totals: dict[str, float] = {"rps": 0.0}

    for mid in models:
        info   = client.get_model_info(mid)
        result = _run_model(client, mid, info.input_shape[0], n, warmup)
        totals["rps"] += result["rps"]

        print(
            f"{result['model_id']:<22} "
            f"{result['rps']:>7.1f} "
            f"{result['p50_ms']:>7.3f} "
            f"{result['p95_ms']:>7.3f} "
            f"{result['p99_ms']:>7.3f} "
            f"{result['mean_ms']:>7.3f} "
            f"{result['stddev_ms']:>6.3f} "
            f"{result['errors']:>4}"
        )

    print("─" * len(hdr))
    print(f"{'TOTAL aggregate RPS':<22} {totals['rps']:>7.1f}")


if __name__ == "__main__":
    main()
