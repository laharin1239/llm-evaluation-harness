import html
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import Example
from .runner import Evaluation


def _latency_summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    percentile_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "mean_ms": statistics.mean(values) if values else 0.0,
        "p95_ms": ordered[percentile_index] if ordered else 0.0,
    }


def write_report(
    output_dir: Path,
    examples: list[Example],
    model: str,
    baseline_prompt: str,
    candidate_prompt: str,
    baseline: Evaluation,
    candidate: Evaluation,
    comparison: dict[str, Any],
    gates: dict[str, Any],
    synthetic: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "synthetic_demo": synthetic,
        "model": model,
        "dataset": {"examples": len(examples)},
        "prompts": {
            "baseline_sha256": baseline.prompt_sha256,
            "candidate_sha256": candidate.prompt_sha256,
        },
        "baseline": {
            "metrics": baseline.metrics,
            "slices": baseline.slices,
            "latency": _latency_summary(baseline.latencies_ms),
        },
        "candidate": {
            "metrics": candidate.metrics,
            "slices": candidate.slices,
            "latency": _latency_summary(candidate.latencies_ms),
        },
        "comparison": comparison,
        "gates": gates,
        "examples": [
            {
                "id": example.id,
                "expected": example.expected,
                "baseline_prediction": baseline.predictions[index],
                "candidate_prediction": candidate.predictions[index],
                "slices": example.slices,
            }
            for index, example in enumerate(examples)
        ],
    }
    json_path = output_dir / "report.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    badge = "PASS" if gates["passed"] else "FAIL"
    notice = (
        '<p class="notice">Synthetic illustration only — no model was evaluated.</p>'
        if synthetic
        else ""
    )
    failure_items = "".join(
        f"<li>{html.escape(item)}</li>" for item in gates["failures"]
    ) or "<li>No regression gates failed.</li>"
    per_label_rows = ""
    labels = sorted(baseline.metrics["per_label"])
    for label in labels:
        old = baseline.metrics["per_label"][label]
        new = candidate.metrics["per_label"][label]
        per_label_rows += (
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{old['support']}</td>"
            f"<td>{old['recall']:.1%}</td>"
            f"<td>{new['recall']:.1%}</td>"
            f"<td>{new['recall'] - old['recall']:+.1%}</td>"
            "</tr>"
        )

    slice_rows = ""
    for dimension, values in sorted(baseline.slices.items()):
        for value, old in sorted(values.items()):
            new = candidate.slices.get(dimension, {}).get(value)
            if new is None:
                continue
            slice_rows += (
                "<tr>"
                f"<td>{html.escape(dimension)}={html.escape(value)}</td>"
                f"<td>{old['examples']}</td>"
                f"<td>{old['accuracy']:.1%}</td>"
                f"<td>{new['accuracy']:.1%}</td>"
                f"<td>{new['accuracy'] - old['accuracy']:+.1%}</td>"
                "</tr>"
            )

    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>LLM Evaluation Report</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#172033}}
h1,h2{{line-height:1.2}} .badge{{font-weight:700;color:{'#087443' if gates['passed'] else '#b42318'}}}
.notice{{padding:1rem;background:#fff3cd;border-left:4px solid #e0a800}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{padding:.55rem;border-bottom:1px solid #ddd;text-align:left}}
th{{background:#f4f6f9}} code{{overflow-wrap:anywhere}}
</style>
<body>
<h1>LLM Evaluation Report <span class="badge">{badge}</span></h1>
{notice}
<p>Model: <code>{html.escape(model)}</code> · Dataset: {len(examples)} examples ·
Accuracy: {baseline.metrics['accuracy']:.1%} → {candidate.metrics['accuracy']:.1%}
({candidate.metrics['accuracy'] - baseline.metrics['accuracy']:+.1%})</p>
<p>Paired exact sign test: p={comparison['exact_sign_test_p_value']:.4g}
({comparison['discordant_pairs']} discordant pairs)</p>
<h2>Label recall</h2>
<table><thead><tr><th>Label</th><th>Support</th><th>Baseline</th><th>Candidate</th><th>Change</th></tr></thead>
<tbody>{per_label_rows}</tbody></table>
<h2>Slice accuracy</h2>
<table><thead><tr><th>Slice</th><th>Examples</th><th>Baseline</th><th>Candidate</th><th>Change</th></tr></thead>
<tbody>{slice_rows}</tbody></table>
<h2>Regression gates</h2><ul>{failure_items}</ul>
<p>Prompt SHA-256: baseline <code>{baseline.prompt_sha256}</code> ·
candidate <code>{candidate.prompt_sha256}</code></p>
</body></html>"""
    html_path = output_dir / "report.html"
    html_path.write_text(page, encoding="utf-8")
    return json_path

