"""Evaluation metrics, anomaly flag helpers, and subset evaluation utilities."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

ANOMALY_FLAG_COLS: tuple[str, ...] = (
    "anomaly_carrier_before_approval",
    "anomaly_delivery_before_carrier",
    "missing_approval",
    "missing_carrier",
    "has_timestamp_anomaly",
)


def compute_timestamp_anomaly_flags(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Compute timestamp anomaly flags strictly for evaluation and auditing.

    Uses the exact definitions validated in ``notebooks/03_data_preprocessing.ipynb``
    and ``notebooks/05_baseline_modeling.ipynb``. These flags must **never** be
    added to model feature matrices.

    Parameters
    ----------
    orders_df:
        DataFrame containing ``order_id``, ``order_approved_at``,
        ``order_delivered_carrier_date``, and ``order_delivered_customer_date``.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``order_id`` and the boolean columns listed in
        ``ANOMALY_FLAG_COLS``.
    """
    required_cols = {
        "order_id",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
    }
    missing = required_cols - set(orders_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")

    approved = pd.to_datetime(orders_df["order_approved_at"], errors="coerce")
    carrier = pd.to_datetime(orders_df["order_delivered_carrier_date"], errors="coerce")
    delivered = pd.to_datetime(orders_df["order_delivered_customer_date"], errors="coerce")

    carrier_before_approval = carrier < approved
    delivery_before_carrier = delivered < carrier
    missing_approval = approved.isna()
    missing_carrier = carrier.isna()
    has_timestamp_anomaly = carrier_before_approval | delivery_before_carrier

    return pd.DataFrame(
        {
            "order_id": orders_df["order_id"].values,
            "anomaly_carrier_before_approval": carrier_before_approval.to_numpy(dtype=bool),
            "anomaly_delivery_before_carrier": delivery_before_carrier.to_numpy(dtype=bool),
            "missing_approval": missing_approval.to_numpy(dtype=bool),
            "missing_carrier": missing_carrier.to_numpy(dtype=bool),
            "has_timestamp_anomaly": has_timestamp_anomaly.to_numpy(dtype=bool),
        }
    )


def evaluate_regression(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute regression metrics for Task A (MAE, RMSE, R²).

    Parameters
    ----------
    y_true:
        Ground-truth continuous target values.
    y_pred:
        Predicted continuous target values.

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``n_samples``, ``mae``, ``rmse``, and ``r2``.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot evaluate regression metrics on empty arrays.")

    r2_val = float(r2_score(yt, yp)) if len(yt) >= 2 else float("nan")
    return {
        "n_samples": float(len(yt)),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmse": float(root_mean_squared_error(yt, yp)),
        "r2": r2_val,
    }


def select_f1_threshold(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    num_grid: int = 199,
) -> tuple[float, float]:
    """Select the probability threshold in ``[0.01, 0.99]`` maximizing F1-score.

    Intended to be called on the validation set to report threshold-dependent
    metrics. For constant scores (e.g., dummy baseline), returns ``(0.5, f1)``.

    Parameters
    ----------
    y_true:
        Binary ground-truth labels (0 or 1).
    y_score:
        Predicted positive-class probabilities or scores.
    num_grid:
        Number of evenly spaced candidate thresholds in ``[0.01, 0.99]``.

    Returns
    -------
    tuple[float, float]
        ``(best_threshold, best_f1)``.
    """
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    if yt.shape != ys.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_score {ys.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot select threshold on empty arrays.")

    if np.allclose(ys, ys[0]):
        preds = (ys >= 0.5).astype(int)
        return 0.5, float(f1_score(yt, preds, zero_division=0))

    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.01, 0.99, num_grid):
        preds = (ys >= thr).astype(int)
        score = float(f1_score(yt, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)

    return best_thr, best_f1


def evaluate_classification(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute binary classification metrics for Task B.

    Returns ranking metrics (``roc_auc``, ``pr_auc``) alongside class prevalence
    and threshold-dependent metrics (``precision``, ``recall``, ``f1``, and
    confusion matrix counts ``tn``, ``fp``, ``fn``, ``tp``).

    Parameters
    ----------
    y_true:
        Binary ground-truth labels (0 or 1).
    y_score:
        Predicted positive-class probabilities or continuous scores.
    threshold:
        Decision threshold applied to ``y_score`` to compute binary predictions.

    Returns
    -------
    dict[str, Any]
        Dictionary containing sample count, prevalence, ranking metrics,
        threshold metrics, and confusion matrix counts.
    """
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    if yt.shape != ys.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_score {ys.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot evaluate classification metrics on empty arrays.")

    n_samples = int(len(yt))
    n_pos = int(yt.sum())
    prevalence = float(n_pos / n_samples)

    unique_classes = np.unique(yt)
    if len(unique_classes) == 2:
        roc_auc = float(roc_auc_score(yt, ys))
        pr_auc = float(average_precision_score(yt, ys))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    y_pred = (ys >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, y_pred, labels=[0, 1]).ravel()

    return {
        "n_samples": n_samples,
        "n_positives": n_pos,
        "prevalence": prevalence,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold": float(threshold),
        "precision": float(precision_score(yt, y_pred, zero_division=0)),
        "recall": float(recall_score(yt, y_pred, zero_division=0)),
        "f1": float(f1_score(yt, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_by_subset(
    y_true: np.ndarray | pd.Series,
    y_pred_or_score: np.ndarray | pd.Series,
    is_anomaly_mask: np.ndarray | pd.Series,
    task: Literal["regression", "classification"],
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Evaluate predictions across ``all``, ``clean``, and ``has_timestamp_anomaly``.

    Parameters
    ----------
    y_true:
        Ground-truth targets.
    y_pred_or_score:
        Predicted values (regression) or positive-class probabilities (classification).
    is_anomaly_mask:
        Boolean array where ``True`` indicates ``has_timestamp_anomaly``.
    task:
        Either ``"regression"`` or ``"classification"``.
    threshold:
        Decision threshold used only when ``task == "classification"``.

    Returns
    -------
    pd.DataFrame
        One row per non-empty subset (``all``, ``clean``, ``has_timestamp_anomaly``).
    """
    if task not in {"regression", "classification"}:
        raise ValueError(f"Unsupported task: {task!r}")

    yt = np.asarray(y_true)
    yp = np.asarray(y_pred_or_score)
    mask = np.asarray(is_anomaly_mask, dtype=bool)
    if not (len(yt) == len(yp) == len(mask)):
        raise ValueError(
            "Length mismatch among y_true, y_pred_or_score, and is_anomaly_mask."
        )

    subsets: list[tuple[str, np.ndarray]] = [
        ("all", np.ones(len(yt), dtype=bool)),
        ("clean", ~mask),
        ("has_timestamp_anomaly", mask),
    ]

    rows: list[dict[str, Any]] = []
    for subset_name, sub_mask in subsets:
        if not sub_mask.any():
            continue
        if task == "regression":
            metrics: dict[str, Any] = evaluate_regression(yt[sub_mask], yp[sub_mask])
        else:
            metrics = evaluate_classification(
                yt[sub_mask], yp[sub_mask], threshold=threshold
            )
        rows.append({"subset": subset_name, **metrics})

    return pd.DataFrame(rows)
