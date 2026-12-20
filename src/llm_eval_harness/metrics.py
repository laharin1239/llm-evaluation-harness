import math
from collections import Counter, defaultdict
from typing import Any

from .dataset import Example

INVALID_LABEL = "INVALID"


def normalize_label(output: str, labels: set[str]) -> str:
    """Accept an exact label or a label followed by brief explanatory text."""
    normalized = output.strip().strip("`\"'").lower()
    valid = {label.lower(): label for label in labels}
    if normalized in valid:
        return valid[normalized]
    first_line = normalized.splitlines()[0].strip() if normalized else ""
    first_line = first_line.strip("`\"'").rstrip(" .,:;")
    if first_line in valid:
        return valid[first_line]
    for label, canonical in sorted(
        valid.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if first_line.startswith(label) and len(first_line) > len(label):
            if first_line[len(label)] in " -:,.(":
                return canonical
    return INVALID_LABEL


def classification_metrics(
    examples: list[Example], predictions: list[str], labels: set[str]
) -> dict[str, Any]:
    if len(examples) != len(predictions):
        raise ValueError("Prediction count must match example count")
    total = len(examples)
    correct = sum(
        example.expected.casefold() == prediction.casefold()
        for example, prediction in zip(examples, predictions)
    )
    per_label: dict[str, dict[str, float | int]] = {}
    confusion: dict[str, dict[str, int]] = {
        label: {predicted: 0 for predicted in sorted(labels | {INVALID_LABEL})}
        for label in sorted(labels)
    }
    f1_scores: list[float] = []

    for example, prediction in zip(examples, predictions):
        actual = example.expected
        if actual not in confusion:
            raise ValueError(f"Unknown expected label {actual!r}")
        predicted_key = prediction if prediction in confusion[actual] else INVALID_LABEL
        confusion[actual][predicted_key] += 1

    for label in sorted(labels):
        true_positive = confusion[label][label]
        support = sum(confusion[label].values())
        predicted_positive = sum(
            confusion[actual].get(label, 0) for actual in confusion
        )
        precision = true_positive / predicted_positive if predicted_positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        f1_scores.append(f1)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    return {
        "examples": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        "per_label": per_label,
        "confusion_matrix": confusion,
    }


def slice_metrics(
    examples: list[Example], predictions: list[str], labels: set[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for index, example in enumerate(examples):
        for name, value in example.slices.items():
            grouped[name][value].append(index)

    result: dict[str, dict[str, dict[str, Any]]] = {}
    for name, values in sorted(grouped.items()):
        result[name] = {}
        for value, indices in sorted(values.items()):
            result[name][value] = classification_metrics(
                [examples[index] for index in indices],
                [predictions[index] for index in indices],
                labels,
            )
    return result


def exact_sign_test(baseline_only: int, candidate_only: int) -> float:
    """Two-sided exact sign test on paired, discordant outcomes."""
    if baseline_only < 0 or candidate_only < 0:
        raise ValueError("Discordant-pair counts cannot be negative")
    discordant = baseline_only + candidate_only
    if discordant == 0:
        return 1.0
    tail = min(baseline_only, candidate_only)
    probability = sum(math.comb(discordant, i) for i in range(tail + 1))
    return min(1.0, 2 * probability / (2**discordant))


def paired_comparison(
    examples: list[Example], baseline: list[str], candidate: list[str]
) -> dict[str, float | int]:
    if len(examples) != len(baseline) or len(examples) != len(candidate):
        raise ValueError("Both prediction sets must match the example count")
    baseline_only = 0
    candidate_only = 0
    for example, old, new in zip(examples, baseline, candidate):
        old_correct = old.casefold() == example.expected.casefold()
        new_correct = new.casefold() == example.expected.casefold()
        baseline_only += old_correct and not new_correct
        candidate_only += new_correct and not old_correct
    return {
        "baseline_only_correct": baseline_only,
        "candidate_only_correct": candidate_only,
        "discordant_pairs": baseline_only + candidate_only,
        "exact_sign_test_p_value": exact_sign_test(baseline_only, candidate_only),
    }

