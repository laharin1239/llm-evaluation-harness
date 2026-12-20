import unittest

from llm_eval_harness.cli import _synthetic_examples
from llm_eval_harness.gates import evaluate_gates
from llm_eval_harness.metrics import paired_comparison
from llm_eval_harness.runner import evaluate


class GateTests(unittest.TestCase):
    def test_accuracy_gain_does_not_hide_bug_recall_regression(self) -> None:
        from llm_eval_harness.cli import SyntheticDemoProvider

        examples = _synthetic_examples()
        labels = {example.expected for example in examples}
        provider = SyntheticDemoProvider(sorted(labels))
        baseline = evaluate(provider, examples, labels, "baseline {input}", workers=4)
        candidate = evaluate(
            provider, examples, labels, "[CANDIDATE] {input}", workers=4
        )
        comparison = paired_comparison(
            examples, baseline.predictions, candidate.predictions
        )
        gates = evaluate_gates(
            baseline.metrics,
            candidate.metrics,
            comparison,
            baseline.slices,
            candidate.slices,
            max_accuracy_drop=0.02,
            max_recall_drop=0.05,
            max_slice_drop=0.05,
            alpha=0.05,
        )
        self.assertEqual(baseline.metrics["accuracy"], 0.575)
        self.assertEqual(candidate.metrics["accuracy"], 0.68)
        self.assertAlmostEqual(
            baseline.metrics["per_label"]["bug"]["recall"], 0.957142857
        )
        self.assertAlmostEqual(
            candidate.metrics["per_label"]["bug"]["recall"], 0.814285714
        )
        self.assertFalse(gates["passed"])
        self.assertTrue(any("bug" in failure for failure in gates["failures"]))


if __name__ == "__main__":
    unittest.main()
