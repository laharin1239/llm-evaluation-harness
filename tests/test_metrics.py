import unittest

from llm_eval_harness.dataset import Example
from llm_eval_harness.metrics import (
    classification_metrics,
    exact_sign_test,
    normalize_label,
    paired_comparison,
)


class MetricsTests(unittest.TestCase):
    def test_normalizes_label_and_rejects_unexpected_output(self) -> None:
        labels = {"bug", "feature"}
        self.assertEqual(normalize_label("Bug\n", labels), "bug")
        self.assertEqual(normalize_label("feature - please add it", labels), "feature")
        self.assertEqual(normalize_label("maybe a bug", labels), "INVALID")

    def test_exact_sign_test_uses_paired_discordances(self) -> None:
        self.assertEqual(exact_sign_test(0, 0), 1.0)
        self.assertAlmostEqual(exact_sign_test(0, 5), 0.0625)
        self.assertAlmostEqual(exact_sign_test(1, 9), 0.021484375)

    def test_classification_metrics_track_invalid_predictions(self) -> None:
        examples = [
            Example("1", "a", "bug", {}),
            Example("2", "b", "feature", {}),
        ]
        result = classification_metrics(examples, ["bug", "INVALID"], {"bug", "feature"})
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["per_label"]["feature"]["recall"], 0.0)
        self.assertEqual(result["confusion_matrix"]["feature"]["INVALID"], 1)

    def test_paired_comparison_counts_only_changed_correctness(self) -> None:
        examples = [
            Example("1", "a", "bug", {}),
            Example("2", "b", "bug", {}),
            Example("3", "c", "bug", {}),
        ]
        result = paired_comparison(examples, ["bug", "bug", "feature"], ["bug", "x", "bug"])
        self.assertEqual(result["baseline_only_correct"], 1)
        self.assertEqual(result["candidate_only_correct"], 1)


if __name__ == "__main__":
    unittest.main()
