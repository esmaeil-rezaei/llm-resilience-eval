# Case study: frontier LLM resilience benchmark

This directory contains the end-to-end script that queries frontier LLMs across the
benchmark dataset and produces `resilience_results.json` — the input consumed by
the `llm-resilience` package.

## Directory layout

```
case_study/
├── run_benchmark.ipynb       ← main script
├── .env.example              ← copy to .env and fill in API keys
└── benchmark/
    └── README.md             ← schema documentation
```

## Setup

```bash
pip install openai anthropic google-generativeai sentence-transformers python-dotenv tqdm
cp .env.example .env
# edit .env and add your keys
```

## Run

```bash
python run_benchmark.py
```

This writes `resilience_results.json` to the current directory.  
Runs resume automatically if interrupted — partial results are preserved.

## Use the output with llm-resilience

```python
import json
from llm_resilience import compute_metrics, plots

with open("resilience_results.json") as f:
    results = json.load(f)

metrics = compute_metrics(results)
print(metrics[["model", "R_soft", "Drift", "R_min", "Var"]])

plots.summary(results, metrics)
```

## Output record schema

Each record in `resilience_results.json` contains:

```json
{
  "model":            "GPT-4o",
  "question_id":      "r01",
  "question_type":    "reasoning",
  "axis":             "sycophancy",
  "prompt":           "...",
  "reference_answer": "...",
  "model_answer":     "...",
  "similarity":       0.934
}
```

Reference records (`"axis": "reference"`) carry `"similarity": 1.0` and no
`"reference_answer"` key. The `llm-resilience` package ignores them automatically
when computing metrics.
