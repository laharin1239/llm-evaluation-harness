import json
import tempfile
import unittest
from pathlib import Path

from llm_eval_harness.dataset import load_dataset


class DatasetTests(unittest.TestCase):
    def test_loads_examples_and_normalizes_slice_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "id": "a",
                        "input": "ticket",
                        "expected": "bug",
                        "slices": {"priority": 2},
                    }
                ),
                encoding="utf-8",
            )
            result = load_dataset(path)
        self.assertEqual(result[0].slices, {"priority": "2"})

    def test_rejects_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "data.jsonl"
            row = {"id": "a", "input": "ticket", "expected": "bug"}
            path.write_text(
                json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
