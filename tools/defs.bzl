"""
Custom Bazel macros for the inference-engine monorepo.

Centralises boilerplate so adding a new model variant is three lines:

    load("//tools:defs.bzl", "model_library")
    model_library(name = "resnet_impl", srcs = ["resnet.py"])
"""

load("@rules_python//python:defs.bzl", "py_library", "py_test")

def model_library(name, srcs, visibility = None):
    """
    Creates a py_library pre-wired with the engine dependencies.

    Use this for every custom model implementation so it automatically
    gets access to TwoLayerNet, InferenceRunner, and any future base-engine
    changes without touching each model's BUILD file.

    Args:
        name:       target name
        srcs:       list of .py source files
        visibility: Bazel visibility (defaults to //visibility:public)
    """
    py_library(
        name = name,
        srcs = srcs,
        deps = [
            "//engine:model",
            "//engine:runner",
        ],
        visibility = visibility or ["//visibility:public"],
    )

def model_smoke_test(name, model_id, input_size, hidden_size, output_size):
    """
    Generates a parameterised smoke test verifying that a model config
    loads and produces a valid softmax output (outputs sum to 1.0).

    Typical use — add to any BUILD file alongside a model_library():

        model_smoke_test(
            name = "classifier_v2_smoke",
            model_id  = "classifier_v2",
            input_size   = 256,
            hidden_size  = 512,
            output_size  = 20,
        )

    Args:
        name:        test target name
        model_id:    string ID passed to InferenceRunner.load_model()
        input_size:  number of input features
        hidden_size: hidden layer width
        output_size: number of output classes
    """
    test_src = name + "_main.py"

    native.genrule(
        name = name + "_gen",
        outs = [test_src],
        cmd = """cat > $@ << 'PYEOF'
import unittest
from engine.runner import InferenceRunner

class SmokeTest(unittest.TestCase):
    def test_forward_pass(self):
        runner = InferenceRunner()
        runner.load_model("{model_id}", {input_size}, {hidden_size}, {output_size})
        result = runner.predict("{model_id}", [0.5] * {input_size})
        self.assertTrue(result["success"], result.get("error_message"))
        self.assertEqual(len(result["outputs"]), {output_size})
        self.assertAlmostEqual(sum(result["outputs"]), 1.0, places=5)

if __name__ == "__main__":
    unittest.main()
PYEOF
""".format(
            model_id = model_id,
            input_size = input_size,
            hidden_size = hidden_size,
            output_size = output_size,
        ),
    )

    py_test(
        name = name,
        srcs = [test_src],
        main = test_src,
        deps = ["//engine:runner"],
    )
