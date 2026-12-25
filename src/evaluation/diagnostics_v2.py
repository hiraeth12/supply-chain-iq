"""Extended diagnostic helpers for Notebook 10 (train/val only, non-breaking)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


def fit_decile_edges(
    y_train: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> np.ndarray:
    """Fit deduplicated quantile bin edges strictly on training target values."""
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 (got {n_bins}).")

    arr = pd.to_numeric(pd.Series(y_train), errors="coerce").dropna().to_numpy(dtype=np.float64)
    if len(arr) == 0:
        raise ValueError("Cannot fit decile edges on empty or all-NaN values.")

    edges = np.unique(np.quantile(arr, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 2:
        raise ValueError("All training values are identical; cannot create quantile bins.")
    return edges


def compute_decile_mae_bias(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    train_edges: np.ndarray,
) -> pd.DataFrame:
    """Compute MAE and bias (``mean(y_pred - y_true)``) per train-fit actual decile.

    Outer edges are extended to ``-inf`` and ``+inf`` so out-of-range
    validation rows are assigned to the lowest or highest bin rather than dropped.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot compute decile summary on empty arrays.")

    edges = np.asarray(train_edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("train_edges must be a 1-D array with at least 2 values.")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("train_edges must be strictly increasing.")

    n_bins = len(edges) - 1
    cut_edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
    labels = [
        f"({edges[i]:.2f}, {edges[i + 1]:.2f}]" if i > 0 else f"[{edges[i]:.2f}, {edges[i + 1]:.2f}]"
        for i in range(n_bins)
    ]

    bin_idx = pd.cut(yt, bins=cut_edges, labels=False, include_lowest=True, right=True)
    df = pd.DataFrame(
        {
            "bin_order": np.asarray(bin_idx, dtype=int),
            "y_true": yt,
            "y_pred": yp,
            "error": yp - yt,
            "abs_error": np.abs(yp - yt),
        }
    )

    label_map = {idx: lbl for idx, lbl in enumerate(labels)}
    summary = (
        df.groupby("bin_order", as_index=False, sort=True)
        .agg(
            n_orders=("y_true", "size"),
            actual_mean=("y_true", "mean"),
            pred_mean=("y_pred", "mean"),
            mae=("abs_error", "mean"),
            bias=("error", "mean"),
        )
    )
    summary["bin_label"] = summary["bin_order"].map(label_map)
    return summary[["bin_order", "bin_label", "n_orders", "actual_mean", "pred_mean", "mae", "bias"]]


def compute_monthly_bias(
    timestamps: pd.Series | np.ndarray,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Compute mean actual, mean predicted, mean error (pred - actual), and MAE per month."""
    ts = pd.to_datetime(pd.Series(timestamps), errors="coerce")
    if ts.isna().any():
        raise ValueError(f"timestamps contains {int(ts.isna().sum())} invalid/missing value(s).")
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if not (len(ts) == len(yt) == len(yp)):
        raise ValueError("Length mismatch among timestamps, y_true, and y_pred.")

    work = pd.DataFrame(
        {
            "purchase_ym": ts.dt.to_period("M").astype(str).to_numpy(),
            "y_true": yt,
            "y_pred": yp,
            "error": yp - yt,
            "abs_error": np.abs(yp - yt),
        }
    )
    return (
        work.groupby("purchase_ym", as_index=False, sort=True)
        .agg(
            n_orders=("y_true", "size"),
            actual_mean=("y_true", "mean"),
            pred_mean=("y_pred", "mean"),
            mean_error=("error", "mean"),
            mae=("abs_error", "mean"),
        )
        .sort_values("purchase_ym")
        .reset_index(drop=True)
    )


def compute_skill_score(mae_model: float, mae_dummy: float) -> float:
    """Compute MAE skill score relative to dummy: ``1 - (mae_model / mae_dummy)``."""
    if mae_dummy <= 0 or np.isnan(mae_dummy) or np.isnan(mae_model):
        return float("nan")
    return float(1.0 - (mae_model / mae_dummy))


def compute_explicit_win_counts(
    cv_df: pd.DataFrame,
    *,
    baseline_variant: str = "H0",
    candidate_variants: Sequence[str],
    metric_col: str,
    model_col: str = "model",
    variant_col: str = "variant",
    fold_col: str = "fold",
    higher_is_better: bool = True,
    atol: float = 1e-12,
) -> pd.DataFrame:
    """Count per-fold wins/ties/losses vs ``baseline_variant`` with explicit model & variant columns."""
    needed = {model_col, variant_col, fold_col, metric_col}
    missing = needed - set(cv_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")
    if cv_df.empty:
        raise ValueError("Input DataFrame is empty.")

    fold_means = (
        cv_df.groupby([model_col, variant_col, fold_col], as_index=False, dropna=False)[metric_col]
        .mean()
    )

    rows: list[dict[str, Any]] = []
    for model_name, m_df in fold_means.groupby(model_col, sort=False):
        base_df = m_df[m_df[variant_col] == baseline_variant][[fold_col, metric_col]].rename(
            columns={metric_col: "_base"}
        )
        if base_df.empty:
            continue

        for cand in candidate_variants:
            if cand == baseline_variant:
                continue
            cand_df = m_df[m_df[variant_col] == cand][[fold_col, metric_col]].rename(
                columns={metric_col: "_cand"}
            )
            paired = base_df.merge(cand_df, on=fold_col, how="inner").dropna()
            if paired.empty:
                continue

            deltas = (paired["_cand"] - paired["_base"]).to_numpy(dtype=np.float64)
            ties = int(np.sum(np.abs(deltas) <= atol))
            if higher_is_better:
                wins = int(np.sum(deltas > atol))
                losses = int(np.sum(deltas < -atol))
            else:
                wins = int(np.sum(deltas < -atol))
                losses = int(np.sum(deltas > atol))

            rows.append(
                {
                    "model": model_name,
                    "baseline_variant": baseline_variant,
                    "variant": cand,
                    "metric": metric_col,
                    "higher_is_better": bool(higher_is_better),
                    "n_folds": int(len(paired)),
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "mean_delta": float(np.mean(deltas)),
                    "min_delta": float(np.min(deltas)),
                    "max_delta": float(np.max(deltas)),
                }
            )

    return pd.DataFrame(rows)
