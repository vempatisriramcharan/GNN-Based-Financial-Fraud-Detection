"""
Evaluation Metrics & Threshold Optimization
===========================================
Calculates fraud detection metrics prioritizing PR-AUC, Recall, and F1 under extreme imbalance.
Optimizes decision thresholds strictly on the validation set.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)


def find_optimal_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    target_metric: str = "f1"
) -> Tuple[float, float]:
    """
    Sweeps decision thresholds in [0.05, 0.95] on validation probabilities
    to find the threshold that maximizes the target metric (default F1).

    Returns:
        best_threshold, best_metric_val
    """
    if len(y_val) == 0 or len(val_probs) == 0:
        return 0.5, 0.0

    thresholds = np.linspace(0.05, 0.95, 91)
    best_thresh = 0.5
    best_score = -1.0

    for thresh in thresholds:
        preds = (val_probs >= thresh).astype(int)
        if target_metric == "f1":
            score = f1_score(y_val, preds, zero_division=0)
        elif target_metric == "recall":
            score = recall_score(y_val, preds, zero_division=0)
        elif target_metric == "precision":
            score = precision_score(y_val, preds, zero_division=0)
        else:
            score = f1_score(y_val, preds, zero_division=0)

        if score > best_score:
            best_score = score
            best_thresh = float(thresh)

    return round(best_thresh, 3), round(best_score, 4)


def compute_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
    split_name: str = "test"
) -> Dict[str, Any]:
    """
    Computes comprehensive evaluation metrics given ground truth and predicted probabilities.

    Metrics:
    - ROC-AUC
    - PR-AUC (Average Precision)
    - Precision
    - Recall (Sensitivity)
    - Specificity
    - F1 Score
    - Confusion Matrix [TN, FP, FN, TP]
    """
    y_true = np.asarray(y_true, dtype=int)
    y_probs = np.asarray(y_probs, dtype=float)

    if len(y_true) == 0 or len(y_probs) == 0:
        return {
            "split": split_name,
            "threshold": threshold,
            "auc_roc": 0.0,
            "pr_auc": 0.0,
            "f1_score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "confusion_matrix": {"true_positive": 0, "false_positive": 0, "true_negative": 0, "false_negative": 0},
            "class_distribution": {"fraud_count": 0, "licit_count": 0, "fraud_percentage": 0.0},
            "pr_curve_sample": []
        }

    # Threshold predictions
    y_pred = (y_probs >= threshold).astype(int)

    pos_count = int((y_true == 1).sum())
    neg_count = int((y_true == 0).sum())

    # Multi-class safe ROC and PR-AUC
    try:
        roc_auc = float(roc_auc_score(y_true, y_probs)) if pos_count > 0 and neg_count > 0 else 0.5
    except Exception:
        roc_auc = 0.5

    try:
        pr_auc = float(average_precision_score(y_true, y_probs)) if pos_count > 0 else 0.0
    except Exception:
        pr_auc = 0.0

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # Sample Precision-Recall curve points for dashboard visualization (downsampled to ~25 points)
    p_curve, r_curve, th_curve = precision_recall_curve(y_true, y_probs)
    step = max(1, len(p_curve) // 25)
    pr_points = [
        {"recall": round(float(r), 4), "precision": round(float(p), 4)}
        for p, r in zip(p_curve[::step], r_curve[::step])
    ]

    return {
        "split": split_name,
        "threshold": round(float(threshold), 3),
        "auc_roc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1_score": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "confusion_matrix": {
            "true_positive": int(tp),
            "false_positive": int(fp),
            "true_negative": int(tn),
            "false_negative": int(fn)
        },
        "class_distribution": {
            "fraud_count": pos_count,
            "licit_count": neg_count,
            "fraud_percentage": round(100.0 * pos_count / max(1, pos_count + neg_count), 2)
        },
        "pr_curve_sample": pr_points
    }
