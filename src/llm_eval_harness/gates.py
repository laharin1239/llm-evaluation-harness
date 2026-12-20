from typing import Any


def evaluate_gates(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    comparison: dict[str, Any],
    baseline_slices: dict[str, dict[str, dict[str, Any]]],
    candidate_slices: dict[str, dict[str, dict[str, Any]]],
    max_accuracy_drop: float,
    max_recall_drop: float,
    max_slice_drop: float,
    alpha: float,
) -> dict[str, Any]:
    for name, value in (
        ("max_accuracy_drop", max_accuracy_drop),
        ("max_recall_drop", max_recall_drop),
        ("max_slice_drop", max_slice_drop),
        ("alpha", alpha),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")

    failures: list[str] = []
    checks: list[dict[str, Any]] = []
    accuracy_delta = candidate["accuracy"] - baseline["accuracy"]
    accuracy_ok = accuracy_delta >= -max_accuracy_drop
    checks.append(
        {
            "name": "overall_accuracy",
            "passed": accuracy_ok,
            "delta": accuracy_delta,
            "allowed_drop": max_accuracy_drop,
        }
    )
    if not accuracy_ok:
        failures.append(
            f"Accuracy dropped {abs(accuracy_delta):.1%}, "
            f"exceeding the {max_accuracy_drop:.1%} allowance."
        )

    for label, old in baseline["per_label"].items():
        new = candidate["per_label"][label]
        delta = new["recall"] - old["recall"]
        passed = delta >= -max_recall_drop
        checks.append(
            {
                "name": "label_recall",
                "label": label,
                "passed": passed,
                "delta": delta,
                "allowed_drop": max_recall_drop,
            }
        )
        if not passed:
            failures.append(
                f"Recall for {label!r} dropped {abs(delta):.1%}, "
                f"exceeding the {max_recall_drop:.1%} allowance."
            )

    for dimension, old_values in baseline_slices.items():
        for value, old in old_values.items():
            new = candidate_slices.get(dimension, {}).get(value)
            if new is None:
                failures.append(f"Candidate is missing slice {dimension}={value}.")
                checks.append(
                    {
                        "name": "slice_accuracy",
                        "slice": f"{dimension}={value}",
                        "passed": False,
                        "delta": None,
                    }
                )
                continue
            delta = new["accuracy"] - old["accuracy"]
            passed = delta >= -max_slice_drop
            checks.append(
                {
                    "name": "slice_accuracy",
                    "slice": f"{dimension}={value}",
                    "passed": passed,
                    "delta": delta,
                    "allowed_drop": max_slice_drop,
                }
            )
            if not passed:
                failures.append(
                    f"Accuracy for slice {dimension}={value} dropped "
                    f"{abs(delta):.1%}, exceeding the {max_slice_drop:.1%} allowance."
                )

    p_value = comparison["exact_sign_test_p_value"]
    significant_regression = accuracy_delta < 0 and p_value < alpha
    checks.append(
        {
            "name": "paired_sign_test",
            "passed": not significant_regression,
            "p_value": p_value,
            "alpha": alpha,
            "significant_regression": significant_regression,
        }
    )
    if significant_regression:
        failures.append(
            f"Paired sign test indicates a significant accuracy regression "
            f"(p={p_value:.4g}, alpha={alpha:.4g})."
        )

    return {"passed": not failures, "checks": checks, "failures": failures}

