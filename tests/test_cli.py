import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_eval_harness.cli import main


class FakeProvider:
    def generate(self, prompt: str) -> str:
        return "feature" if "[candidate]" in prompt else "bug"


class CliTests(unittest.TestCase):
    def test_evaluate_returns_two_and_writes_report_when_gate_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "data.jsonl"
            dataset.write_text(
                "\n".join(
                    json.dumps(
                        {"id": str(index), "input": "ticket", "expected": "bug"}
                    )
                    for index in range(2)
                ),
                encoding="utf-8",
            )
            baseline = root / "baseline.txt"
            baseline.write_text("Classify: {input}", encoding="utf-8")
            candidate = root / "candidate.txt"
            candidate.write_text("[candidate] Classify: {input}", encoding="utf-8")
            output = root / "report"

            with patch("llm_eval_harness.cli.OllamaProvider", return_value=FakeProvider()):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = main(
                        [
                            "evaluate",
                            "--dataset",
                            str(dataset),
                            "--baseline-prompt",
                            str(baseline),
                            "--candidate-prompt",
                            str(candidate),
                            "--output",
                            str(output),
                            "--no-cache",
                        ]
                    )

            report = json.loads((output / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(result, 2)
            self.assertFalse(report["gates"]["passed"])
            self.assertTrue((output / "report.html").is_file())

    def test_invalid_dataset_returns_one(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.jsonl"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                result = main(
                    [
                        "evaluate",
                        "--dataset",
                        str(missing),
                        "--baseline-prompt",
                        "baseline.txt",
                        "--candidate-prompt",
                        "candidate.txt",
                    ]
                )

        self.assertEqual(result, 1)
        self.assertIn("error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
