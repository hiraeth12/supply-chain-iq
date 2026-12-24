"""Feature-ablation variant builders and metric summary helpers."""

from __future__ import annotations

from typing import Sequence

import pandas as pd


def build_feature_variants(
    baseline_cols: Sequence[str],
    extra_col: str = "estimated_delivery_days",
) -> dict[str, list[str]]:
    """Construct the five ablation feature sets (V0 through V4).

    - ``V0``: Baseline feature set (expected 27 features).
    - ``V1``: ``V0`` without ``purchase_year``.
    - ``V2``: ``V0`` without ``purchase_year``, ``purchase_month``, ``purchase_day``
      (retains ``purchase_hour``, ``purchase_dayofweek``, ``is_weekend``).
    - ``V3``: ``V0`` + ``extra_col`` (``estimated_delivery_days``).
    - ``V4``: ``V2`` + ``extra_col`` (``estimated_delivery_days``).

    Parameters
    ----------
    baseline_cols:
        Ordered list of baseline predictive feature column names.
    extra_col:
        Name of the additional estimated-delivery feature column.

    Returns
    -------
    dict[str, list[str]]
        Mapping from variant name (``V0``..``V4``) to ordered feature column list.

    Raises
    ------
    ValueError
        If required temporal columns are missing from ``baseline_cols``, if
        ``baseline_cols`` has duplicates, or if ``extra_col`` is already in
        ``baseline_cols``.
    """
    base = list(baseline_cols)
    if len(base) != len(set(base)):
        raise ValueError("baseline_cols contains duplicate column names.")

    required_temporal = {"purchase_year", "purchase_month", "purchase_day"}
    missing = required_temporal - set(base)
    if missing:
        raise ValueError(
            f"Missing required temporal column(s) in baseline_cols: {sorted(missing)}"
        )

    if extra_col in base:
        raise ValueError(
            f"Extra column {extra_col!r} is already present in baseline_cols."
        )

    v0 = list(base)
    v1 = [c for c in base if c != "purchase_year"]
    v2 = [c for c in base if c not in required_temporal]
    v3 = [*v0, extra_col]
    v4 = [*v2, extra_col]

    return {
        "V0": v0,
        "V1": v1,
        "V2": v2,
        "V3": v3,
        "V4": v4,
    }


def summarize_metric_table(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
) -> pd.DataFrame:
    """Aggregate numeric metrics across seeds or folds.

    Computes ``mean``, ``min``, ``max``, and ``range`` (``max - min``) for each
    column in ``metric_cols``, plus ``n_runs`` per group.

    Parameters
    ----------
    df:
        Input results table.
    group_cols:
        Columns defining each group (e.g., ``["variant", "model", "task"]``).
    metric_cols:
        Numeric metric columns to summarize.

    Returns
    -------
    pd.DataFrame
        Flat summary DataFrame with one row per group.

    Raises
    ------
    ValueError
        If required columns are missing or ``df`` is empty.
    """
    if df.empty:
        raise ValueError("Cannot summarize an empty DataFrame.")

    needed = set(group_cols) | set(metric_cols)
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")

    g_cols = list(group_cols)
    grouped = df.groupby(g_cols, dropna=False, sort=False)

    summary = grouped.size().rename("n_runs").reset_index()
    for col in metric_cols:
        agg = grouped[col].agg(["mean", "min", "max"]).reset_index(drop=True)
        summary[f"{col}_mean"] = agg["mean"]
        summary[f"{col}_min"] = agg["min"]
        summary[f"{col}_max"] = agg["max"]
        summary[f"{col}_range"] = agg["max"] - agg["min"]

    return summary
