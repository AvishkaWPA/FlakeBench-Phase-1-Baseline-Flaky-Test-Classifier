# FlakeBench Phase 1 — Baseline Flaky Test Classifier

## Project Overview

This is a **Phase 1 research prototype** for classifying Java tests as **flaky** or **non-flaky** using only test source code.

The goal is to establish a reproducible baseline using a locally-run Large Language Model (LLM) — no runtime logs, no execution history, no embeddings.

### Research Question

> Can an LLM classify flaky vs non-flaky tests using **only** the test source code?

### What is a Flaky Test?

A flaky test is one that produces inconsistent pass/fail results across runs without any code changes. Common causes:

| Category | Description |
|---|---|
| `async wait` | Unreliable waits for asynchronous operations |
| `concurrency` | Race conditions between threads |
| `time` | Assertions dependent on wall-clock time |
| `test order dependency` | Tests that share mutable state |
| `unordered collections` | Non-deterministic iteration order |

### Scope

Phase 1 uses **zero-shot / few-shot / chain-of-thought prompting** only. The following are explicitly **out of scope**:

- RAG (Retrieval-Augmented Generation)
- Embeddings or vector databases
- CI/CD logs or execution histories
- Runtime context

---

## Project Structure

```
flakebench-phase1/
│
├── FlakeBench_dataset.csv   ← dataset (place here or in data/)
├── data/                    ← optional dataset subfolder
├── results/                 ← generated outputs (predictions + metrics)
│
├── main.py                  ← entry point / pipeline
├── prompts.py               ← prompt templates (zero_shot, few_shot, cot)
├── llm_client.py            ← Ollama API client
├── evaluator.py             ← MCC / F1 / per-category metrics
├── requirements.txt         ← Python dependencies
└── README.md
```

---

## Setup Instructions

### 1. Python

Requires Python 3.10 or newer.

```bash
python --version
```

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

The dependencies are:

| Package | Purpose |
|---|---|
| `pandas` | CSV loading and data handling |
| `scikit-learn` | MCC, F1, classification report |
| `requests` | HTTP calls to Ollama API |
| `tqdm` | Progress bar |

### 3. Install Ollama

Download and install Ollama from:

```
https://ollama.com/download
```

Verify the installation:

```bash
ollama --version
```

### 4. Pull the Model

```bash
ollama pull qwen2.5-coder:7b
```

This downloads the 7-billion-parameter Qwen2.5-Coder model (~4 GB). It runs entirely locally.

### 5. Start Ollama

In a separate terminal, start the Ollama server:

```bash
ollama serve
```

Ollama is now listening at `http://localhost:11434`.

---

## Dataset Placement

Place the dataset file in either of these locations:

```
flakebench-phase1/FlakeBench_dataset.csv     ← preferred (project root)
flakebench-phase1/data/FlakeBench_dataset.csv
```

The pipeline checks both locations automatically.

### Required Columns

| Column | Description |
|---|---|
| `full_code` | Java test source code |
| `label` | Flakiness label (`non-flaky`, `async wait`, `concurrency`, etc.) |

### Optional Columns (used when present)

| Column | Description |
|---|---|
| `category` | Numeric category code |
| `project` | Source project name |
| `test_name` | Test method name |
| `id` | Row identifier |

---

## Running the Project

### Quickstart — 50 tests, zero-shot (recommended first run)

```bash
python main.py
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--sample N` | `50` | Number of tests to evaluate. Use `0` for the full dataset. |
| `--strategy` | `zero_shot` | Prompt type: `zero_shot`, `few_shot`, or `cot` |
| `--seed INT` | `42` | Random seed for reproducible sampling |
| `--balanced` | off | Sample equal numbers of flaky and non-flaky tests |

### Examples

```bash
# Balanced sample of 40 tests (20 flaky + 20 non-flaky)
python main.py --sample 40 --balanced

# Few-shot prompting on 30 tests
python main.py --sample 30 --strategy few_shot

# Chain-of-Thought on 20 tests
python main.py --sample 20 --strategy cot

# Full dataset run (slow — ~8 000 tests)
python main.py --sample 0
```

---

## Output

All results are written to the `results/` folder.

### `results/predictions.csv`

One row per evaluated test:

| Column | Description |
|---|---|
| `id` | Test row ID |
| `project` | Source project |
| `test_name` | Test method name |
| `category` | Raw label string |
| `actual_binary` | Ground truth (1=flaky, 0=non-flaky) |
| `predicted_binary` | Model prediction (1=flaky, 0=non-flaky) |
| `predicted_label` | Human-readable: `FLAKY` or `NON_FLAKY` |
| `raw_response` | First 300 chars of LLM output |
| `correct` | 1 if prediction matches ground truth |

### `results/metrics.json`

```json
{
  "overall": {
    "MCC": 0.42,
    "F1": 0.61,
    "Precision": 0.58,
    "Recall": 0.65
  },
  "per_category": {
    "async wait": { "MCC": null, "F1": 0.70, "count": 5 },
    "concurrency": { "MCC": 0.35, "F1": 0.50, "count": 4 }
  },
  "confusion_matrix": {
    "TP": 12, "TN": 20, "FP": 8, "FN": 10
  }
}
```

### Evaluation Metrics

| Metric | Interpretation |
|---|---|
| **MCC** | Matthews Correlation Coefficient — handles class imbalance well. Range: −1 to +1. Higher is better. |
| **F1-score** | Harmonic mean of precision and recall for the FLAKY class. |
| **Precision** | Of all tests predicted FLAKY, how many are truly flaky? |
| **Recall** | Of all truly flaky tests, how many did the model find? |

---

## Prompt Strategies

| Strategy | Description |
|---|---|
| `zero_shot` | Task description only — no examples |
| `few_shot` | Two labelled examples prepended to the prompt |
| `cot` | Chain-of-Thought — model reasons step-by-step before labelling |

---

## Reproducibility

- `temperature=0` and `seed=42` are set on every LLM call for deterministic output.
- The `--seed` flag controls dataset sampling.
- Results are fully reproducible given the same model version and dataset.

---

## Research Notes

This is Phase 1 of a multi-phase research project. Later phases will explore:

- **Phase 2**: Retrieval-Augmented Generation with execution logs
- **Phase 3**: Embedding-based similarity search across test histories
- **Phase 4**: CI/CD integration and multi-run consistency analysis
