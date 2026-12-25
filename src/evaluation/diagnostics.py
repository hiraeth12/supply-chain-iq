"""Diagnostic, ranking, stability, and residual-target helpers (train/val only)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


def compute_monthly_estimate_diagnostics(
    df: pd.DataFrame,
    time_col: str = "order_purchase_timestamp",
    estimate_col: str = "estimated_delivery_days",
    duration_col: str = "delivery_duration_days",
    late_col: str = "is_late",
    split_col: str = "split",
    min_month_orders: int = 500,
) -> pd.DataFrame:
    """Aggregate estimate vs actual delivery diagnostics per purchase month.

    Computes order volume, late count/rate, mean and median of both
    ``estimate_col`` and ``duration_col``, row-level ratio
    ``duration_col / estimate_col`` (mean and median over rows with
    ``estimate_col > 0``), and ratio of monthly means/medians.

    Parameters
    ----------
    df:
        Non-test DataFrame containing order timestamps, estimate, duration,
        late indicator, and split label.
    time_col:
        Purchase timestamp column name.
    estimate_col:
        Estimated delivery duration column name (days).
    duration_col:
        Actual delivery duration column name (days).
    late_col:
        Binary late-delivery target column name.
    split_col:
        Split label column name (e.g., ``"train"`` / ``"val"``).
    min_month_orders:
        Threshold below which ``is_small_sample`` is set to ``True``.

    Returns
    -------
    pd.DataFrame
        Monthly summary sorted ascending by ``purchase_ym``.
    """
    required_cols = {time_col, estimate_col, duration_col, late_col, split_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    if min_month_orders < 1:
        raise ValueError(f"min_month_orders must be >= 1 (got {min_month_orders}).")

    work = df[[time_col, estimate_col, duration_col, late_col, split_col]].copy()
    ts = pd.to_datetime(work[time_col], errors="coerce")
    if ts.isna().any():
        n_bad = int(ts.isna().sum())
        raise ValueError(
            f"Column '{time_col}' contains {n_bad} missing or unparseable timestamp(s)."
        )
    work["purchase_ym"] = ts.dt.to_period("M").astype(str)

    est_num = pd.to_numeric(work[estimate_col], errors="coerce")
    dur_num = pd.to_numeric(work[duration_col], errors="coerce")
    work["_est"] = est_num
    work["_dur"] = dur_num
    work["_ratio"] = np.where(est_num > 0, dur_num / est_num, np.nan)

    grouped = work.groupby("purchase_ym", as_index=False, sort=True)
    summary = grouped.agg(
        n_orders=("_dur", "size"),
        n_late=(late_col, "sum"),
        late_rate=(late_col, "mean"),
        estimated_mean=("_est", "mean"),
        estimated_median=("_est", "median"),
        duration_mean=("_dur", "mean"),
        duration_median=("_dur", "median"),
        ratio_mean=("_ratio", "mean"),
        ratio_median=("_ratio", "median"),
        n_valid_ratio=("_ratio", lambda s: int(s.notna().sum())),
        splits_present=(split_col, lambda s: ",".join(sorted(s.astype(str).unique()))),
    )

    summary["ratio_of_means"] = np.where(
        summary["estimated_mean"] > 0,
        summary["duration_mean"] / summary["estimated_mean"],
        np.nan,
    )
    summary["ratio_of_medians"] = np.where(
        summary["estimated_median"] > 0,
        summary["duration_median"] / summary["estimated_median"],
        np.nan,
    )
    summary["is_small_sample"] = summary["n_orders"] < min_month_orders
    return summary.sort_values("purchase_ym").reset_index(drop=True)


def fit_quantile_bins(
    train_values: pd.Series | np.ndarray,
    n_bins: int = 5,
) -> np.ndarray:
    """Compute deduplicated quantile bin edges strictly from training values.

    Parameters
    ----------
    train_values:
        Numeric training values used to compute quantile edges.
    n_bins:
        Target number of quantile bins (must be ``>= 2``).

    Returns
    -------
    np.ndarray
        Sorted unique 1-D array of bin edges with length ``>= 2``.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2 (got {n_bins}).")

    arr = pd.to_numeric(pd.Series(train_values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        raise ValueError("Cannot compute quantile bins from empty or all-NaN values.")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(arr, quantiles))
    if len(edges) < 2:
        raise ValueError("Cannot form at least one bin because all training values are identical.")

    return edges


def compute_estimate_bin_summary(
    df: pd.DataFrame,
    bin_edges: np.ndarray,
    estimate_col: str = "estimated_delivery_days",
    late_col: str = "is_late",
    duration_col: str = "delivery_duration_days",
) -> pd.DataFrame:
    """Summarize order count, late rate, and duration by pre-fit estimate bins.

    Outer bin edges are extended to ``-inf`` and ``+inf`` so out-of-range
    validation observations are assigned to the lowest or highest bin rather
    than dropped.

    Parameters
    ----------
    df:
        DataFrame to summarize (e.g., ``train`` or ``val`` separately).
    bin_edges:
        Sorted unique edges computed strictly from ``train`` via
        :func:`fit_quantile_bins`.
    estimate_col:
        Estimated delivery duration column name.
    late_col:
        Binary late-delivery target column name.
    duration_col:
        Actual delivery duration column name.

    Returns
    -------
    pd.DataFrame
        One row per bin ordered from lowest to highest estimate range.
    """
    required_cols = {estimate_col, late_col, duration_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")

    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2:
        raise ValueError("bin_edges must be a 1-D array with at least 2 values.")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be strictly increasing.")

    n_bins = len(edges) - 1
    interior = edges[1:-1]
    cut_edges = np.concatenate(([-np.inf], interior, [np.inf]))
    labels = [
        f"({edges[i]:.2f}, {edges[i + 1]:.2f}]" if i > 0 else f"[{edges[i]:.2f}, {edges[i + 1]:.2f}]"
        for i in range(n_bins)
    ]

    work = df[[estimate_col, late_col, duration_col]].copy()
    work["_est"] = pd.to_numeric(work[estimate_col], errors="coerce")
    work = work.dropna(subset=["_est"])

    work["bin_order"] = pd.cut(
        work["_est"],
        bins=cut_edges,
        labels=False,
        include_lowest=True,
        right=True,
    )
    label_map = {idx: lbl for idx, lbl in enumerate(labels)}

    grouped = work.groupby("bin_order", as_index=False, sort=True).agg(
        n_orders=("_est", "size"),
        n_late=(late_col, "sum"),
        late_rate=(late_col, "mean"),
        estimated_min=("_est", "min"),
        estimated_median=("_est", "median"),
        estimated_max=("_est", "max"),
        duration_median=(duration_col, "median"),
    )
    grouped["bin_order"] = grouped["bin_order"].astype(int)
    grouped["bin_label"] = grouped["bin_order"].map(label_map)
    grouped["n_below_train_min"] = int((work["_est"] < edges[0]).sum())
    grouped["n_above_train_max"] = int((work["_est"] > edges[-1]).sum())

    cols = [
        "bin_order",
        "bin_label",
        "n_orders",
        "n_late",
        "late_rate",
        "estimated_min",
        "estimated_median",
        "estimated_max",
        "duration_median",
        "n_below_train_min",
        "n_above_train_max",
    ]
    return grouped[cols].sort_values("bin_order").reset_index(drop=True)


def compute_estimate_correlations(
    df: pd.DataFrame,
    estimate_col: str = "estimated_delivery_days",
    duration_col: str = "delivery_duration_days",
    split_col: str = "split",
    splits: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations separately per split.

    Parameters
    ----------
    df:
        DataFrame containing estimate, actual duration, and split label.
    estimate_col:
        Estimated delivery duration column name.
    duration_col:
        Actual delivery duration column name.
    split_col:
        Split column name.
    splits:
        Optional ordered list of split values to include. When ``None``, uses
        unique splits in ``df`` preserving sorted order.

    Returns
    -------
    pd.DataFrame
        One row per split with ``n_valid``, ``pearson_r``, and ``spearman_rho``.
    """
    required_cols = {estimate_col, duration_col, split_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")

    split_values = list(splits) if splits is not None else sorted(df[split_col].dropna().unique())
    rows: list[dict[str, Any]] = []
    for split_name in split_values:
        sub = df[df[split_col] == split_name][[estimate_col, duration_col]].copy()
        sub[estimate_col] = pd.to_numeric(sub[estimate_col], errors="coerce")
        sub[duration_col] = pd.to_numeric(sub[duration_col], errors="coerce")
        sub = sub.dropna()
        n_valid = int(len(sub))
        if n_valid >= 2:
            pearson_r = float(sub[estimate_col].corr(sub[duration_col], method="pearson"))
            spearman_rho = float(sub[estimate_col].corr(sub[duration_col], method="spearman"))
        else:
            pearson_r = float("nan")
            spearman_rho = float("nan")
        rows.append(
            {
                "split": split_name,
                "n_valid": n_valid,
                "pearson_r": pearson_r,
                "spearman_rho": spearman_rho,
            }
        )

    return pd.DataFrame(rows)


def precision_at_k(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    k_frac: float = 0.05,
) -> dict[str, float]:
    """Compute threshold-free ranking precision/recall/lift at the top ``k_frac``.

    Rows are ranked by descending ``y_score`` using deterministic ``mergesort``.
    ``n_top_k = max(1, int(ceil(n_samples * k_frac)))``.

    Parameters
    ----------
    y_true:
        Binary ground-truth labels (0 or 1).
    y_score:
        Predicted positive-class probabilities or continuous risk scores.
    k_frac:
        Fraction of samples selected in the top-k set, in ``(0, 1]``.

    Returns
    -------
    dict[str, float]
        Dictionary containing ``k_frac``, ``n_samples``, ``n_top_k``,
        ``n_positives_total``, ``n_positives_in_top_k``, ``prevalence``,
        ``precision_at_k``, ``recall_at_k``, and ``lift_at_k``.
    """
    if not (0.0 < k_frac <= 1.0):
        raise ValueError(f"k_frac must be in (0, 1] (got {k_frac}).")

    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    if yt.shape != ys.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_score {ys.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot compute precision_at_k on empty arrays.")

    n_samples = int(len(yt))
    n_pos_total = int(yt.sum())
    prevalence = float(n_pos_total / n_samples)

    n_top_k = max(1, int(np.ceil(n_samples * k_frac)))
    order = np.argsort(-ys, kind="mergesort")
    top_idx = order[:n_top_k]

    n_pos_top_k = int(yt[top_idx].sum())
    prec_k = float(n_pos_top_k / n_top_k)
    rec_k = float(n_pos_top_k / n_pos_total) if n_pos_total > 0 else float("nan")
    lift_k = float(prec_k / prevalence) if prevalence > 0 else float("nan")

    return {
        "k_frac": float(k_frac),
        "n_samples": float(n_samples),
        "n_top_k": float(n_top_k),
        "n_positives_total": float(n_pos_total),
        "n_positives_in_top_k": float(n_pos_top_k),
        "prevalence": prevalence,
        "precision_at_k": prec_k,
        "recall_at_k": rec_k,
        "lift_at_k": lift_k,
    }


def compute_variant_win_counts(
    cv_df: pd.DataFrame,
    baseline_variant: str = "V0",
    variants: Sequence[str] = ("V3", "V4"),
    metric_col: str = "roc_auc",
    group_cols: Sequence[str] = ("model",),
    fold_col: str = "fold",
    variant_col: str = "variant",
    higher_is_better: bool = True,
    atol: float = 1e-12,
    variant_output_col: str | None = None,
) -> pd.DataFrame:
    """Count in how many folds each variant beats ``baseline_variant``.

    When multiple seeds exist per ``(group_cols, variant, fold)``, the mean
    metric across seeds is computed per fold before comparing against the
    baseline variant.

    Parameters
    ----------
    cv_df:
        Fold-level evaluation results DataFrame.
    baseline_variant:
        Reference variant label (default ``"V0"``).
    variants:
        Candidate variants to compare against ``baseline_variant``.
    metric_col:
        Numeric metric column name to compare.
    group_cols:
        Grouping columns defining comparable model/setting slices.
    fold_col:
        Column identifying CV folds.
    variant_col:
        Column identifying feature or formulation variants.
    higher_is_better:
        ``True`` for metrics like ROC-AUC/PR-AUC/R², ``False`` for MAE/RMSE.
    atol:
        Absolute tolerance for classifying ties.
    variant_output_col:
        Optional output column name for the candidate variant label. Defaults
        to ``variant_col``, which preserves backward compatibility for default
        calls (``"variant"``) and prevents overwriting ``group_cols["variant"]``
        when ``variant_col`` differs from ``"variant"`` (e.g., ``"formulation"``).

    Returns
    -------
    pd.DataFrame
        Summary with ``n_folds``, ``wins``, ``ties``, ``losses``,
        ``mean_delta``, ``min_delta``, and ``max_delta`` (where delta is
        ``candidate - baseline``).
    """
    needed = set(group_cols) | {fold_col, variant_col, metric_col}
    missing = needed - set(cv_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")
    if cv_df.empty:
        raise ValueError("Input DataFrame is empty.")

    g_cols = list(group_cols)
    out_variant_col = variant_output_col if variant_output_col is not None else variant_col
    if out_variant_col in g_cols:
        raise ValueError(
            f"Output variant column {out_variant_col!r} collides with group_cols={g_cols}. "
            "Pass a distinct variant_output_col."
        )

    agg_cols = [*g_cols, variant_col, fold_col]
    fold_means = (
        cv_df.groupby(agg_cols, as_index=False, dropna=False)[metric_col]
        .mean()
    )

    rows: list[dict[str, Any]] = []
    grouped_iter = (
        fold_means.groupby(g_cols, dropna=False, sort=False)
        if g_cols
        else [((), fold_means)]
    )
    for group_key, g_df in grouped_iter:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        group_info = dict(zip(g_cols, group_key))

        base_df = g_df[g_df[variant_col] == baseline_variant][[fold_col, metric_col]].rename(
            columns={metric_col: "_base"}
        )
        if base_df.empty:
            continue

        for cand in variants:
            if cand == baseline_variant:
                continue
            cand_df = g_df[g_df[variant_col] == cand][[fold_col, metric_col]].rename(
                columns={metric_col: "_cand"}
            )
            paired = base_df.merge(cand_df, on=fold_col, how="inner").dropna()
            if paired.empty:
                continue

            deltas = (paired["_cand"] - paired["_base"]).to_numpy(dtype=float)
            ties = int(np.sum(np.abs(deltas) <= atol))
            if higher_is_better:
                wins = int(np.sum(deltas > atol))
                losses = int(np.sum(deltas < -atol))
            else:
                wins = int(np.sum(deltas < -atol))
                losses = int(np.sum(deltas > atol))

            rows.append(
                {
                    **group_info,
                    "baseline_variant": baseline_variant,
                    out_variant_col: cand,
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


def fit_predict_residual_target(
    model: Any,
    X_train: pd.DataFrame | np.ndarray,
    y_train_duration: np.ndarray | pd.Series,
    est_train: np.ndarray | pd.Series,
    X_val: pd.DataFrame | np.ndarray,
    est_val: np.ndarray | pd.Series,
) -> np.ndarray:
    """Fit a regressor on ``duration - estimate`` and return duration predictions.

    Wrapper for Task A F2 formulation:
    1. ``y_train_residual = y_train_duration - est_train``
    2. ``model.fit(X_train, y_train_residual)``
    3. ``y_val_pred_duration = model.predict(X_val) + est_val``

    Parameters
    ----------
    model:
        Unfitted estimator/pipeline implementing ``fit`` and ``predict``.
    X_train:
        Training feature matrix.
    y_train_duration:
        Actual training delivery duration (days).
    est_train:
        Estimated training delivery duration (days).
    X_val:
        Validation feature matrix.
    est_val:
        Estimated validation delivery duration (days).

    Returns
    -------
    np.ndarray
        Predicted delivery duration on the original ``delivery_duration_days`` scale.
    """
    yt = np.asarray(y_train_duration, dtype=float)
    et = np.asarray(est_train, dtype=float)
    ev = np.asarray(est_val, dtype=float)

    if yt.shape != et.shape:
        raise ValueError(
            f"Shape mismatch between y_train_duration {yt.shape} and est_train {et.shape}."
        )
    if len(yt) != len(X_train):
        raise ValueError(
            f"Length mismatch between X_train ({len(X_train)}) and y_train_duration ({len(yt)})."
        )
    if len(ev) != len(X_val):
        raise ValueError(
            f"Length mismatch between X_val ({len(X_val)}) and est_val ({len(ev)})."
        )
    if np.isnan(yt).any() or np.isnan(et).any():
        raise ValueError("y_train_duration and est_train must not contain NaN values.")
    if np.isnan(ev).any():
        raise ValueError("est_val must not contain NaN values.")

    y_train_residual = yt - et
    model.fit(X_train, y_train_residual)
    pred_residual = np.asarray(model.predict(X_val), dtype=float)
    return pred_residual + ev
