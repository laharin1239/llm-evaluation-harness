import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from .dataset import Example
from .metrics import classification_metrics, normalize_label, slice_metrics
from .providers import Provider


@dataclass
class Evaluation:
    predictions: list[str]
    raw_outputs: list[str]
    latencies_ms: list[float]
    metrics: dict[str, Any]
    slices: dict[str, dict[str, dict[str, Any]]]
    prompt_sha256: str


def render_prompt(template: str, example: Example, labels: set[str]) -> str:
    try:
        return template.format(input=example.input, labels=", ".join(sorted(labels)))
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid prompt template: {exc}") from exc


def evaluate(
    provider: Provider,
    examples: list[Example],
    labels: set[str],
    template: str,
    workers: int = 1,
) -> Evaluation:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    prompts = [render_prompt(template, example, labels) for example in examples]

    def run_one(prompt: str) -> tuple[str, float]:
        started = time.perf_counter()
        output = provider.generate(prompt)
        return output, (time.perf_counter() - started) * 1000

    outputs = [""] * len(examples)
    latencies = [0.0] * len(examples)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(run_one, prompt): index
            for index, prompt in enumerate(prompts)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                outputs[index], latencies[index] = future.result()
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(
                    f"Generation failed for example {examples[index].id!r}: {exc}"
                ) from exc

    predictions = [normalize_label(output, labels) for output in outputs]
    return Evaluation(
        predictions=predictions,
        raw_outputs=outputs,
        latencies_ms=latencies,
        metrics=classification_metrics(examples, predictions, labels),
        slices=slice_metrics(examples, predictions, labels),
        prompt_sha256=hashlib.sha256(template.encode("utf-8")).hexdigest(),
    )

