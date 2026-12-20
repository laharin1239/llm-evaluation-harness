import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Example:
    id: str
    input: str
    expected: str
    slices: dict[str, str]


def load_dataset(path: Path) -> list[Example]:
    examples: list[Example] = []
    seen_ids: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read dataset {path}: {exc}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row: Any = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
        for field in ("id", "input", "expected"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(
                    f"{path}:{line_number}: {field!r} must be a non-empty string"
                )
        example_id = row["id"].strip()
        if example_id in seen_ids:
            raise ValueError(f"{path}:{line_number}: duplicate id {example_id!r}")
        seen_ids.add(example_id)

        raw_slices = row.get("slices", {})
        if not isinstance(raw_slices, dict):
            raise ValueError(f"{path}:{line_number}: 'slices' must be an object")
        slices: dict[str, str] = {}
        for name, value in raw_slices.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"{path}:{line_number}: slice names must be strings")
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(
                    f"{path}:{line_number}: slice values must be scalar"
                )
            slices[name] = str(value)
        examples.append(
            Example(
                id=example_id,
                input=row["input"],
                expected=row["expected"].strip(),
                slices=slices,
            )
        )

    if not examples:
        raise ValueError(f"{path}: dataset contains no examples")
    return examples

