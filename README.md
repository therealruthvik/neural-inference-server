# neural-inference-server

A lightweight neural network inference server written in pure Python — no ML framework dependencies. Runs a two-layer dense network (ReLU → softmax) over a JSON/HTTP API modelled on a Protocol Buffers service contract.

## Architecture

```
HTTP request → server (JSON/HTTP)
                    ↓
             InferenceRunner        ← single entry point for all inference
                    ↓
             TwoLayerNet
             input → DenseLayer(ReLU) → DenseLayer(softmax) → class probabilities
```

The service contract is defined in [`proto/inference.proto`](proto/inference.proto) (`InferenceService`). The client SDK mirrors a gRPC stub interface so switching to real gRPC is a drop-in replacement at the call site.

A C++ matrix library (`lib/matrix_ops`) with `matmul`, `relu`, `softmax`, and `add` ops exists as the planned acceleration path (row-major layout ready for CUDA), but is not yet wired into the Python engine.

## Requirements

- [Bazel](https://bazel.build/) 7.1.0 (pinned via `.bazelversion`)
- Python 3.11 (managed by Bazel — no manual install needed)

## Quick Start

```bash
# Start the inference server (port 8080)
bazel run //:server

# Run the end-to-end demo (server must be running)
bazel run //:demo

# Run the latency benchmark (server must be running)
bazel run //:bench
```

## API

| Method | Endpoint        | Description                        |
|--------|-----------------|------------------------------------|
| POST   | `/predict`      | Run inference on a loaded model    |
| GET    | `/models`       | List loaded model IDs              |
| GET    | `/models/<id>`  | Get model metadata                 |
| GET    | `/health`       | Server health + uptime             |

### Example

```bash
curl -s http://127.0.0.1:8080/health | python3 -m json.tool

curl -s -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"model_id": "classifier_v1", "inputs": [0.5, -1.0, 0.3, ...]}' \
  | python3 -m json.tool
```

## Pre-loaded Models

| Model ID         | Input | Hidden | Output |
|------------------|-------|--------|--------|
| `classifier_v1`  | 128   | 256    | 10     |
| `embedder_v1`    | 512   | 1024   | 64     |
| `detector_v1`    | 64    | 128    | 5      |
| `regressor_v1`   | 256   | 512    | 1      |

## Tests

```bash
bazel test //...                    # all tests (Python + C++)
bazel test //engine:runner_test     # Python unit tests
bazel test //lib:matrix_ops_test    # C++ GoogleTest suite
```

## Adding a New Model

Use the Bazel macros in `tools/defs.bzl`:

```python
load("//tools:defs.bzl", "model_library", "model_smoke_test")

model_library(name = "my_model_impl", srcs = ["my_model.py"])

model_smoke_test(
    name        = "my_model_smoke",
    model_id    = "my_model_v1",
    input_size  = 256,
    hidden_size = 512,
    output_size = 20,
)
```
