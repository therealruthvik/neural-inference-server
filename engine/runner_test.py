import unittest

from engine.runner import InferenceRunner


class RunnerTest(unittest.TestCase):

    def setUp(self):
        self.runner = InferenceRunner()
        self.runner.load_model("m4x8x3", input_size=4, hidden_size=8, output_size=3)

    # ── predict ───────────────────────────────────────────────────────────────

    def test_predict_output_size(self):
        result = self.runner.predict("m4x8x3", [1.0, 2.0, 3.0, 4.0])
        self.assertTrue(result["success"])
        self.assertEqual(len(result["outputs"]), 3)

    def test_predict_softmax_sums_to_one(self):
        result = self.runner.predict("m4x8x3", [0.5, -1.0, 2.0, 0.0])
        self.assertAlmostEqual(sum(result["outputs"]), 1.0, places=5)

    def test_predict_all_outputs_positive(self):
        result = self.runner.predict("m4x8x3", [1.0, 1.0, 1.0, 1.0])
        for v in result["outputs"]:
            self.assertGreater(v, 0.0)

    def test_latency_reported(self):
        result = self.runner.predict("m4x8x3", [0.0, 0.0, 0.0, 0.0])
        self.assertGreaterEqual(result["latency_ms"], 0.0)

    def test_unknown_model_failure(self):
        result = self.runner.predict("no_such_model", [1.0])
        self.assertFalse(result["success"])
        self.assertIn("not loaded", result["error_message"])

    def test_wrong_input_size_raises(self):
        with self.assertRaises(ValueError):
            self.runner.predict("m4x8x3", [1.0, 2.0])  # expects 4 inputs

    # ── model info ────────────────────────────────────────────────────────────

    def test_get_model_info_shapes(self):
        info = self.runner.get_model_info("m4x8x3")
        self.assertIsNotNone(info)
        self.assertEqual(info["input_shape"],  [4])
        self.assertEqual(info["output_shape"], [3])

    def test_get_model_info_unknown_returns_none(self):
        self.assertIsNone(self.runner.get_model_info("ghost"))

    # ── health ────────────────────────────────────────────────────────────────

    def test_health_reports_loaded_count(self):
        h = self.runner.health()
        self.assertTrue(h["healthy"])
        self.assertEqual(h["models_loaded"], 1)

    def test_multiple_models(self):
        self.runner.load_model("m2x4x2", input_size=2, hidden_size=4, output_size=2)
        self.assertEqual(self.runner.health()["models_loaded"], 2)
        result = self.runner.predict("m2x4x2", [1.0, -1.0])
        self.assertTrue(result["success"])
        self.assertEqual(len(result["outputs"]), 2)


if __name__ == "__main__":
    unittest.main()
