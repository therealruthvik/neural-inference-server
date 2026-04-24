"""
Two-layer dense neural network — forward pass only (no training).

Architecture mirrors inference-only deployments common in production:
  input → DenseLayer(ReLU) → DenseLayer(softmax) → class probabilities

Weights are Xavier-initialised at construction time. In a real deployment,
load_weights() would deserialise from a checkpoint file.
"""

import math
import random


class DenseLayer:
    """Fully-connected layer with configurable activation."""

    def __init__(self, in_features: int, out_features: int, activation: str = "relu"):
        # Xavier uniform initialisation: keeps gradient variance stable at init
        scale = math.sqrt(2.0 / in_features)
        self.weights: list[list[float]] = [
            [random.gauss(0.0, scale) for _ in range(out_features)]
            for _ in range(in_features)
        ]
        self.bias: list[float] = [0.0] * out_features
        self.activation = activation

    def forward(self, x: list[float]) -> list[float]:
        out_size = len(self.bias)
        out = list(self.bias)

        for i, xi in enumerate(x):
            row = self.weights[i]
            for j in range(out_size):
                out[j] += xi * row[j]

        if self.activation == "relu":
            out = [max(0.0, v) for v in out]
        elif self.activation == "softmax":
            max_v = max(out)
            exp_v = [math.exp(v - max_v) for v in out]
            total = sum(exp_v)
            out = [v / total for v in exp_v]

        return out


class TwoLayerNet:
    """
    Dense network: input → hidden(ReLU) → output(softmax).

    The softmax output can be interpreted directly as class probabilities,
    which is what the benchmarks use for top-1 accuracy reporting.
    """

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        self.model_id = f"dense_{input_size}x{hidden_size}x{output_size}"
        self.input_size = input_size
        self.output_size = output_size
        self._layer1 = DenseLayer(input_size,  hidden_size, activation="relu")
        self._layer2 = DenseLayer(hidden_size, output_size, activation="softmax")

    def forward(self, x: list[float]) -> list[float]:
        if len(x) != self.input_size:
            raise ValueError(
                f"Expected input of size {self.input_size}, got {len(x)}"
            )
        h = self._layer1.forward(x)
        return self._layer2.forward(h)
