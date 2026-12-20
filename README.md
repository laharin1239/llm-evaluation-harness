# LLM Evaluation Harness

A lightweight command-line tool for checking whether a prompt change improves
an LLM task without causing hidden regressions. It runs the same labelled
examples through a **baseline prompt** and a **candidate prompt**, compares
their predictions, applies regression gates, and writes HTML and JSON reports.

The included example is support-ticket classification (`bug`, `feature`, or
`question`). The harness is general-purpose for classification tasks where
each input has one expected label.

> **Demo notice:** `llm-eval demo` uses fixed synthetic predictions. It does not
> call an LLM and its numbers are only an illustration of why per-label and
> per-slice checks matter. Run `evaluate` to measure a real model.

![Synthetic evaluation report preview](report-preview.png)

## Why use it?

An overall score can improve while an important class gets worse. The harness
helps answer questions like:

- Did the revised prompt improve accuracy?
- Did it start missing more bug reports?
- Did performance regress for a particular data slice, such as a channel or
  severity level?
- Is the measured accuracy regression statistically significant on the same
  paired examples?

For example, the synthetic demo improves overall accuracy from 57.5% to 68.0%,
but bug recall falls from 95.7% to 81.4%. The demo therefore reports a gate
failure instead of treating the overall accuracy increase as an automatic win.

## How it works

1. Load a JSONL dataset containing each example's input and expected label.
2. Fill `{input}` and `{labels}` in each prompt template.
3. Generate one prediction per example with both prompts. Real evaluations use
   a local Ollama model at temperature zero.
4. Compare predictions with the expected labels and calculate overall,
   per-label, and optional slice metrics.
5. Apply regression gates and write `report.html` and `report.json`.

The two prompts use the **same examples**, so the paired comparison looks at
which individual examples changed from correct to incorrect or vice versa.

## Quick start

Requirements:

- Python 3.11 or newer
- For real evaluations only: [Ollama](https://ollama.com/) running locally and
  the model you choose already pulled

From the project directory, on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

On macOS or Linux, activate the environment with:

```sh
source .venv/bin/activate
```

### Try the offline demo

```powershell
llm-eval demo
```

No Ollama server is needed. The report is written to
`results/demo/report.html` and `results/demo/report.json`. The demo's expected
gate failure is intentional.

### Evaluate prompts with Ollama

Start Ollama, then pull a model if it is not already available:

```powershell
ollama pull qwen2.5:3b
```

Run the evaluation:

```powershell
llm-eval evaluate `
  --dataset data/sample.jsonl `
  --baseline-prompt prompts/baseline.txt `
  --candidate-prompt prompts/candidate.txt `
  --model qwen2.5:3b `
  --output results/qwen-prompt-comparison
```

Open `results/qwen-prompt-comparison/report.html` in a browser to inspect the
results. The equivalent module command, useful if the console script is not on
your `PATH`, is:

```powershell
python -m llm_eval_harness demo
```

## Inputs

### Dataset

The dataset is UTF-8 JSON Lines: one JSON object per line. `id`, `input`, and
`expected` are required non-empty strings. `slices` is optional and contains
metadata used to compare subsets of examples.

```json
{"id":"ticket-001","input":"The export button crashes","expected":"bug","slices":{"severity":"high","source":"web"}}
{"id":"ticket-002","input":"Please add spreadsheet export","expected":"feature","slices":{"severity":"low","source":"email"}}
```

Expected labels are derived from the dataset. Every example should have a
unique ID. Slice values can be strings, numbers, or booleans.

### Prompt templates

Provide two plain-text prompt files: a baseline and a candidate. The harness
substitutes:

- `{input}` — the example's input text
- `{labels}` — the sorted set of expected labels

The model should return one label. An unrecognized response is counted as
`INVALID`, and therefore incorrect.

## Outputs and metrics

Each run writes:

- **HTML report** — readable summary of the comparison and gate failures
- **JSON report** — detailed metrics, slice results, paired test, prompt hashes,
  latency summaries, and per-example predictions
- **SQLite cache** — generated responses, stored in the output directory and
  reused for repeat runs unless disabled

Reported metrics include accuracy, per-label precision/recall/F1, macro F1,
confusion matrix, accuracy and classification metrics for each slice, and a
paired exact sign test on examples whose correctness changed.

Default regression gates allow at most a 2 percentage-point overall accuracy
drop, a 5-point recall drop for any label, and a 5-point accuracy drop for any
slice. A statistically significant accuracy regression also fails a gate.
Configure limits with `--max-accuracy-drop`, `--max-recall-drop`,
`--max-slice-drop`, and `--alpha` (values from 0 to 1).

Evaluation exit codes:

- `0` — all gates passed
- `2` — one or more gates failed; reports are still written
- `1` — invalid input or a provider/runtime error

The synthetic `demo` command exits `0` when it successfully writes its
illustrative report, even though its example gates intentionally fail.

## Options

Run `llm-eval evaluate --help` for the full list. Common options:

| Option | Default | Description |
| --- | --- | --- |
| `--model` | `qwen2.5:3b` | Ollama model name |
| `--ollama-url` | `http://localhost:11434` | Ollama server URL |
| `--timeout` | `120` | Request timeout in seconds |
| `--workers` | `1` | Concurrent example generations |
| `--output` | `results/latest` | Directory for reports and cache |
| `--no-cache` | off | Do not use the SQLite response cache |

Use the same dataset when comparing prompt versions. Changing the data changes
the evaluation and can make metric deltas misleading. Remove the specific
`.eval_cache.sqlite3` file in the output folder, or pass `--no-cache`, to force
fresh generations.

## Development

The runtime uses only the Python standard library. Setuptools is needed to
install the package.

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
```

GitHub Actions runs the unit tests across Python 3.11–3.14. The tests cover
dataset validation, metric and gate behavior, response caching, and CLI exit
codes without requiring Ollama.

## Architecture

```text
JSONL dataset + baseline/candidate templates
                  |
             CLI (cli.py)
                  |
        evaluation runner (runner.py)
          /                 \
   Ollama provider      response cache
          \                 /
     metrics + slices + regression gates
                  |
        HTML and JSON reports
```

Core modules are in `src/llm_eval_harness/`:

- `dataset.py` — JSONL loading and validation
- `providers.py` — Ollama HTTP client and SQLite cache
- `runner.py` — prompt rendering, generation, and per-example evaluation
- `metrics.py` — classification metrics and paired comparison
- `gates.py` — configurable regression checks
- `report.py` — HTML and JSON output
- `cli.py` — `demo` and `evaluate` commands

## Limitations

- The built-in Ollama provider expects a locally reachable Ollama-compatible
  `/api/generate` endpoint.
- The task is single-label classification; it does not evaluate free-form
  answer quality, retrieval quality, or multi-turn behavior.
- Results depend on the dataset, expected labels, model, and prompt. A small or
  unrepresentative dataset does not establish real-world model quality.
- Statistical tests and thresholds are signals for review, not a substitute
  for domain-specific acceptance criteria or human review.
- The demo's fixed predictions are synthetic and must not be presented as
  actual model benchmark results.

## License

MIT. See [LICENSE](LICENSE).
