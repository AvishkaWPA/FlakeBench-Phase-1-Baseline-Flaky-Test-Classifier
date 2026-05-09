import json
import os
from typing import Dict, List, Optional

import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def evaluate(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    """
    Compute MCC and F1-score (positive class = 1 / FLAKY).

    Parameters
    ----------
    y_true : list of int
        Ground-truth labels (1 = flaky, 0 = non-flaky).
    y_pred : list of int
        Predicted labels.

    Returns
    -------
    dict
        {"MCC": float, "F1": float, "Precision": float, "Recall": float}
    """
    # Guard: need at least one positive example to compute F1
    zero_div = 0  # return 0 when no positive predictions exist

    mcc = matthews_corrcoef(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=zero_div)
    precision = precision_score(y_true, y_pred, zero_division=zero_div)
    recall = recall_score(y_true, y_pred, zero_division=zero_div)

    return {
        "MCC": round(float(mcc), 4),
        "F1": round(float(f1), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
    }


def per_category_evaluate(
    y_true: List[int],
    y_pred: List[int],
    categories: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    Compute MCC and F1 for each flakiness category separately.

    Parameters
    ----------
    y_true, y_pred : list of int
        Overall labels.
    categories : list of str
        Category string for each sample (e.g. 'async wait', 'concurrency').

    Returns
    -------
    dict
        {category_name: {MCC, F1, Precision, Recall, count}}
    """
    df = pd.DataFrame({"true": y_true, "pred": y_pred, "cat": categories})
    results: Dict[str, Dict] = {}

    for cat, group in df.groupby("cat"):
        gt = group["true"].tolist()
        gp = group["pred"].tolist()
        n = len(gt)

        # Only compute metrics when both classes are present
        if len(set(gt)) < 2:
            results[str(cat)] = {
                "MCC": None,
                "F1": round(float(f1_score(gt, gp, zero_division=0)), 4),
                "Precision": round(float(precision_score(gt, gp, zero_division=0)), 4),
                "Recall": round(float(recall_score(gt, gp, zero_division=0)), 4),
                "count": n,
                "note": "only one class present — MCC undefined",
            }
        else:
            results[str(cat)] = {
                **evaluate(gt, gp),
                "count": n,
            }

    return results


def confusion_stats(y_true: List[int], y_pred: List[int]) -> Dict[str, int]:
    """Return TP, TN, FP, FN counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}


def full_report(y_true: List[int], y_pred: List[int]) -> str:
    """Return scikit-learn classification_report as a formatted string."""
    return classification_report(
        y_true, y_pred, target_names=["NON_FLAKY", "FLAKY"], zero_division=0
    )


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def save_predictions(
    records: List[Dict],
    out_dir: str = "results",
    filename: str = "predictions.csv",
) -> str:
    """
    Save per-sample prediction records to CSV.

    Each record should have keys:
      id, project, test_name, category, actual, predicted_label, raw_response, correct

    Returns the output file path.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def save_metrics(
    metrics: Dict,
    per_category: Optional[Dict] = None,
    confusion: Optional[Dict] = None,
    out_dir: str = "results",
    filename: str = "metrics.json",
) -> str:
    """
    Save evaluation metrics to a JSON file.

    Returns the output file path.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)

    payload: Dict = {"overall": metrics}
    if per_category:
        payload["per_category"] = per_category
    if confusion:
        payload["confusion_matrix"] = confusion

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return path
