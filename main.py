import argparse
import os
import sys
import time

import pandas as pd
from tqdm import tqdm

from evaluator import (
    confusion_stats,
    evaluate,
    full_report,
    per_category_evaluate,
    save_metrics,
    save_predictions,
)
from llm_client import check_ollama_available, classify_test, parse_prediction, truncate_code
from prompts import PROMPT_STRATEGIES, create_prompt

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_PATH = "data/FlakeBench_dataset.csv"
RESULTS_DIR = "results"

REQUIRED_COLUMNS = {"full_code", "label"}
OPTIONAL_COLUMNS = {"category", "project", "test_name", "id"}

# Map raw dataset label strings → binary (1 = flaky, 0 = non-flaky)
FLAKY_LABELS = {
    "async wait",
    "concurrency",
    "time",
    "test order dependency",
    "unordered collections",
}


# ---------------------------------------------------------------------------
# Dataset loading & validation
# ---------------------------------------------------------------------------

def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the FlakeBench CSV."""
    if not os.path.exists(path):
        # Try data/ subdirectory as fallback
        alt = os.path.join("data", os.path.basename(path))
        if os.path.exists(alt):
            path = alt
        else:
            sys.exit(
                f"[ERROR] Dataset not found at '{path}' or '{alt}'.\n"
                "  Place FlakeBench_dataset.csv in the project root or data/ folder."
            )

    df = pd.read_csv(path)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        sys.exit(
            f"[ERROR] Dataset is missing required columns: {missing}\n"
            f"  Found columns: {df.columns.tolist()}"
        )

    # Drop rows where test code or label is absent
    before = len(df)
    df = df.dropna(subset=["full_code", "label"])
    dropped = before - len(df)
    if dropped:
        print(f"[WARN] Dropped {dropped} rows with missing full_code or label.")

    # Add missing optional columns with defaults
    if "category" not in df.columns:
        df["category"] = "unknown"
    if "project" not in df.columns:
        df["project"] = "unknown"
    if "test_name" not in df.columns:
        df["test_name"] = df.index.astype(str)
    if "id" not in df.columns:
        df["id"] = df.index

    return df.reset_index(drop=True)


def binarise_label(label: str) -> int:
    """Convert string label to 1 (flaky) or 0 (non-flaky)."""
    return 1 if label.strip().lower() in FLAKY_LABELS else 0


def sample_dataset(
    df: pd.DataFrame,
    n: int,
    balanced: bool,
    seed: int,
) -> pd.DataFrame:
    """
    Sample *n* rows from *df*.

    If *balanced* is True, attempt to sample n//2 flaky and n//2 non-flaky.
    Falls back gracefully when the flaky minority is smaller than n//2.
    """
    if n == 0:
        return df.copy()

    df = df.copy()
    df["_binary"] = df["label"].apply(binarise_label)

    if balanced:
        flaky = df[df["_binary"] == 1]
        non_flaky = df[df["_binary"] == 0]
        half = n // 2
        n_flaky = min(half, len(flaky))
        n_non_flaky = min(n - n_flaky, len(non_flaky))
        sampled = pd.concat([
            flaky.sample(n=n_flaky, random_state=seed),
            non_flaky.sample(n=n_non_flaky, random_state=seed),
        ]).sample(frac=1, random_state=seed)  # shuffle
    else:
        n = min(n, len(df))
        sampled = df.sample(n=n, random_state=seed)

    return sampled.drop(columns=["_binary"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    print("=" * 60)
    print("  FlakeBench Phase 1 — Baseline LLM Classifier")
    print("=" * 60)

    # -- Check Ollama --
    if not check_ollama_available():
        sys.exit(1)

    # -- Load data --
    print(f"\n[1/5] Loading dataset: {DATASET_PATH}")
    df = load_dataset(DATASET_PATH)
    print(f"      Total rows: {len(df):,}  |  "
          f"Flaky: {df['label'].apply(binarise_label).sum():,}  |  "
          f"Non-flaky: {(df['label'].apply(binarise_label) == 0).sum():,}")

    # -- Sample --
    df = sample_dataset(df, n=args.sample, balanced=args.balanced, seed=args.seed)
    n_flaky = df["label"].apply(binarise_label).sum()
    print(f"\n[2/5] Sample size: {len(df)}  (flaky={n_flaky}, non-flaky={len(df)-n_flaky})")
    print(f"      Prompt strategy: {args.strategy}")

    # -- Classify --
    print(f"\n[3/5] Running LLM classification …")
    y_true: list[int] = []
    y_pred: list[int] = []
    records: list[dict] = []

    for _, row in tqdm(df.iterrows(), total=len(df), unit="test"):
        code = truncate_code(str(row["full_code"]))
        prompt = create_prompt(code, strategy=args.strategy)
        actual_binary = binarise_label(str(row["label"]))

        try:
            raw = classify_test(prompt)
            pred_binary = parse_prediction(raw)
        except RuntimeError as exc:
            print(f"\n[WARN] LLM call failed for test '{row['test_name']}': {exc}")
            raw = "ERROR"
            pred_binary = 0  # default to non-flaky on failure

        y_true.append(actual_binary)
        y_pred.append(pred_binary)

        records.append({
            "id": row["id"],
            "project": row["project"],
            "test_name": row["test_name"],
            "category": row["label"],          # raw label string (e.g. "async wait")
            "actual_binary": actual_binary,
            "predicted_binary": pred_binary,
            "predicted_label": "FLAKY" if pred_binary == 1 else "NON_FLAKY",
            "raw_response": raw[:300],          # cap to avoid huge CSVs
            "correct": int(actual_binary == pred_binary),
        })

    # -- Evaluate --
    print(f"\n[4/5] Computing evaluation metrics …")
    metrics = evaluate(y_true, y_pred)
    confusion = confusion_stats(y_true, y_pred)

    # Per-category (only for rows that are actually flaky — the interesting subset)
    flaky_mask = [t == 1 for t in y_true]
    flaky_records = [r for r, m in zip(records, flaky_mask) if m]
    if flaky_records:
        cat_true = [r["actual_binary"] for r in flaky_records]
        cat_pred = [r["predicted_binary"] for r in flaky_records]
        cat_names = [r["category"] for r in flaky_records]
        per_cat = per_category_evaluate(cat_true, cat_pred, cat_names)
    else:
        per_cat = {}

    # -- Print results --
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)
    print(f"  Samples evaluated : {len(y_true)}")
    print(f"  MCC               : {metrics['MCC']:.4f}")
    print(f"  F1-score (flaky)  : {metrics['F1']:.4f}")
    print(f"  Precision (flaky) : {metrics['Precision']:.4f}")
    print(f"  Recall (flaky)    : {metrics['Recall']:.4f}")
    print(f"\n  Confusion Matrix")
    print(f"    TP={confusion['TP']}  TN={confusion['TN']}  "
          f"FP={confusion['FP']}  FN={confusion['FN']}")
    print("\n  Classification Report")
    print(full_report(y_true, y_pred))

    if per_cat:
        print("  Per-Category Metrics (flaky subset only)")
        for cat, m in per_cat.items():
            mcc_str = f"{m['MCC']:.4f}" if m["MCC"] is not None else "N/A"
            print(f"    {cat:<30}  MCC={mcc_str}  F1={m['F1']:.4f}  n={m['count']}")

    # -- Save --
    print(f"\n[5/5] Saving results to '{RESULTS_DIR}/' …")
    pred_path = save_predictions(records, out_dir=RESULTS_DIR)
    metrics_path = save_metrics(
        metrics,
        per_category=per_cat,
        confusion=confusion,
        out_dir=RESULTS_DIR,
    )
    print(f"  Predictions  → {pred_path}")
    print(f"  Metrics      → {metrics_path}")
    print("\nDone.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 — Baseline Flaky Test Classification using LLM"
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=50,
        help="Number of tests to evaluate (0 = full dataset). Default: 50",
    )
    parser.add_argument(
        "--strategy",
        choices=list(PROMPT_STRATEGIES.keys()),
        default="zero_shot",
        help="Prompt strategy to use. Default: zero_shot",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling. Default: 42",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Sample equal numbers of flaky and non-flaky tests",
    )
    return parser.parse_args()


if __name__ == "__main__":
    start = time.time()
    run(parse_args())
    elapsed = time.time() - start
    print(f"\nTotal runtime: {elapsed:.1f}s")
