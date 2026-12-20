import argparse
import json
import re
import sys
from pathlib import Path

from .dataset import Example, load_dataset
from .gates import evaluate_gates
from .metrics import paired_comparison
from .providers import CachedProvider, OllamaProvider, Provider
from .report import write_report
from .runner import evaluate


class SyntheticDemoProvider:
    def __init__(self, labels: list[str]) -> None:
        self.labels = labels

    def generate(self, prompt: str) -> str:
        match = re.search(r"\bCASE-(\d{4})\b", prompt)
        if match is None:
            raise ValueError("Synthetic demo prompt is missing its example ID")
        index = int(match.group(1))
        category = (index - 1) // 70
        offset = (index - 1) % 70
        is_candidate = "[CANDIDATE]" in prompt
        if category == 0:
            correct = offset < (57 if is_candidate else 67)
        elif category == 1:
            correct = offset < (40 if is_candidate else 24)
        else:
            correct = offset < (39 if is_candidate else 24)
        expected = self.labels[category]
        if correct:
            return expected
        return self.labels[(category + 1) % len(self.labels)]


def _synthetic_examples() -> list[Example]:
    labels = ["bug", "feature", "question"]
    examples: list[Example] = []
    for index in range(1, 201):
        category = (index - 1) // 70
        label = labels[category]
        examples.append(
            Example(
                id=f"demo-{index:04d}",
                input=f"CASE-{index:04d} synthetic support ticket",
                expected=label,
                slices={
                    "category": label,
                    "difficulty": "edge" if index % 4 == 0 else "standard",
                },
            )
        )
    return examples


def run_demo(output: Path) -> int:
    examples = _synthetic_examples()
    labels = {example.expected for example in examples}
    provider = SyntheticDemoProvider(sorted(labels))
    baseline_template = "Classify as {labels}. Input: {input}"
    candidate_template = "[CANDIDATE] Classify as {labels}. Input: {input}"
    baseline = evaluate(provider, examples, labels, baseline_template, workers=4)
    candidate = evaluate(provider, examples, labels, candidate_template, workers=4)
    comparison = paired_comparison(examples, baseline.predictions, candidate.predictions)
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
    report_path = write_report(
        output,
        examples,
        "synthetic-demo (no LLM)",
        baseline_template,
        candidate_template,
        baseline,
        candidate,
        comparison,
        gates,
        synthetic=True,
    )
    print(f"Synthetic illustration — no model was evaluated.")
    print(
        f"Accuracy: {baseline.metrics['accuracy']:.1%} -> "
        f"{candidate.metrics['accuracy']:.1%}"
    )
    for label in sorted(labels):
        old = baseline.metrics["per_label"][label]["recall"]
        new = candidate.metrics["per_label"][label]["recall"]
        print(f"Recall ({label}): {old:.1%} -> {new:.1%}")
    print(f"Gates: {'PASS' if gates['passed'] else 'FAIL'}")
    print(f"Report: {report_path.resolve()}")
    return 0


def _load_prompt(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read prompt {path}: {exc}") from exc


def run_evaluation(args: argparse.Namespace) -> int:
    examples = load_dataset(args.dataset)
    labels = {example.expected for example in examples}
    baseline_template = _load_prompt(args.baseline_prompt)
    candidate_template = _load_prompt(args.candidate_prompt)
    provider: Provider = OllamaProvider(args.model, args.ollama_url, args.timeout)
    cached: CachedProvider | None = None
    if not args.no_cache:
        cached = CachedProvider(
            provider,
            args.output / ".eval_cache.sqlite3",
            namespace=f"{args.model}@{args.ollama_url}",
        )
        provider = cached
    try:
        baseline = evaluate(
            provider, examples, labels, baseline_template, workers=args.workers
        )
        candidate = evaluate(
            provider, examples, labels, candidate_template, workers=args.workers
        )
    finally:
        if cached is not None:
            cached.close()

    comparison = paired_comparison(examples, baseline.predictions, candidate.predictions)
    gates = evaluate_gates(
        baseline.metrics,
        candidate.metrics,
        comparison,
        baseline.slices,
        candidate.slices,
        max_accuracy_drop=args.max_accuracy_drop,
        max_recall_drop=args.max_recall_drop,
        max_slice_drop=args.max_slice_drop,
        alpha=args.alpha,
    )
    report_path = write_report(
        args.output,
        examples,
        args.model,
        baseline_template,
        candidate_template,
        baseline,
        candidate,
        comparison,
        gates,
    )
    print(json.dumps({"gates": gates, "report": str(report_path.resolve())}, indent=2))
    return 0 if gates["passed"] else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval",
        description="Benchmark prompt versions with paired statistics and regression gates.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo_parser = subparsers.add_parser(
        "demo", help="Run the deterministic synthetic regression demonstration"
    )
    demo_parser.add_argument("--output", type=Path, default=Path("results/demo"))
    demo_parser.set_defaults(handler=lambda args: run_demo(args.output))

    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate two prompt files against a JSONL dataset"
    )
    eval_parser.add_argument("--dataset", type=Path, required=True)
    eval_parser.add_argument("--baseline-prompt", type=Path, required=True)
    eval_parser.add_argument("--candidate-prompt", type=Path, required=True)
    eval_parser.add_argument("--model", default="qwen2.5:3b")
    eval_parser.add_argument("--ollama-url", default="http://localhost:11434")
    eval_parser.add_argument("--timeout", type=int, default=120)
    eval_parser.add_argument("--workers", type=int, default=1)
    eval_parser.add_argument("--output", type=Path, default=Path("results/latest"))
    eval_parser.add_argument("--no-cache", action="store_true")
    eval_parser.add_argument("--max-accuracy-drop", type=float, default=0.02)
    eval_parser.add_argument("--max-recall-drop", type=float, default=0.05)
    eval_parser.add_argument("--max-slice-drop", type=float, default=0.05)
    eval_parser.add_argument("--alpha", type=float, default=0.05)
    eval_parser.set_defaults(handler=run_evaluation)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

