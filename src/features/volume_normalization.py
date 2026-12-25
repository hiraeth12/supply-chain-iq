"""Vectorized, purchase-time-safe normalized volume features (train/val pool only).

Rules
-----
- Uses **only** ``order_purchase_timestamp`` from other orders in the pool
  (never delivery outcomes such as duration or ``is_late``).
- Counts orders with purchase timestamp strictly before ``t`` and inside
  ``(t - baseline_days, t)`` using ``np.searchsorted(..., side="left")`` for
  the strict upper bound and ``side="right"`` for the strict lower bound.
- Pool must contain **only** ``train`` and ``val`` orders (never ``test``).
- Weekly average baseline = ``baseline_order_count / (baseline_days / 7.0)``.
- Ratios return ``NaN`` when the baseline weekly average is zero or missing.
"""

from __future__ import annotations

from typing import Collection, Sequence

import numpy as np
import pandas as pd

ALLOWED_POOL_SPLITS: tuple[str, ...] = ("train", "val")
DEFAULT_VOLUME_BASELINE_DAYS: int = 90
_NS_PER_DAY: int = 86_400 * 1_000_000_000

VOLUME_COUNT_COLS: tuple[str, ...] = (
    "hist_sys_n_30",
    "hist_sys_n_14",
    "hist_backlog",
    "hist_orders_prior_7d",
)
NORM_VOLUME_RATIO_COLS: tuple[str, ...] = (
    "hist_orders_prior_7d_ratio",
    "hist_backlog_ratio",
)


def _to_int64_ns(series: pd.Series, col_name: str) -> np.ndarray:
    """Convert timestamp Series to int64 nanoseconds, raising on NaT."""
    dt = pd.to_datetime(series, errors="coerce")
    if dt.isna().any():
        n_bad = int(dt.isna().sum())
        raise ValueError(f"Column {col_name!r} contains {n_bad} missing/invalid timestamp(s).")
    return dt.to_numpy(dtype="datetime64[ns]").view("int64")


def compute_normalized_volume_features(
    pool_df: pd.DataFrame,
    *,
    order_id_col: str = "order_id",
    purchase_col: str = "order_purchase_timestamp",
    orders_prior_col: str = "hist_orders_prior_7d",
    backlog_col: str = "hist_backlog",
    split_col: str | None = "split",
    allowed_splits: Sequence[str] = ALLOWED_POOL_SPLITS,
    test_order_ids: Collection[str] | None = None,
    baseline_days: int = DEFAULT_VOLUME_BASELINE_DAYS,
) -> pd.DataFrame:
    """Compute weekly-baseline-normalized volume ratio features indexed by ``order_id``.

    Parameters
    ----------
    pool_df:
        Order-level DataFrame containing ``train`` and ``val`` orders only.
    orders_prior_col:
        Precomputed prior-7-day order count column.
    backlog_col:
        Precomputed in-transit backlog count column.
    baseline_days:
        Lookback window in days used to compute the rolling weekly order
        baseline (default ``90`` days).
    split_col:
        Optional split column validated against ``allowed_splits``.
    allowed_splits:
        Allowed split labels for the pool (default ``("train", "val")``).
    test_order_ids:
        Optional collection of held-out test ``order_id`` values. Raises
        ``ValueError`` if any test ID appears in ``pool_df``.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by unique ``order_id`` with columns:
        ``hist_orders_prior_7d_ratio`` and ``hist_backlog_ratio``.
    """
    if baseline_days <= 0:
        raise ValueError(f"baseline_days must be > 0 (got {baseline_days}).")

    required_cols = {order_id_col, purchase_col, orders_prior_col, backlog_col}
    missing = required_cols - set(pool_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s) in pool_df: {sorted(missing)}")
    if pool_df.empty:
        raise ValueError("pool_df is empty.")
    if pool_df[order_id_col].isna().any():
        raise ValueError(f"Column {order_id_col!r} contains missing values.")
    if pool_df[order_id_col].duplicated().any():
        raise ValueError(f"Column {order_id_col!r} contains duplicate values.")

    if split_col is not None and split_col in pool_df.columns:
        allowed_set = set(allowed_splits)
        actual_splits = set(pool_df[split_col].dropna().astype(str).unique())
        disallowed = actual_splits - allowed_set
        if disallowed:
            raise ValueError(
                f"Disallowed split(s) found in volume pool: {sorted(disallowed)}. "
                f"Allowed: {sorted(allowed_set)}."
            )

    if test_order_ids is not None:
        leaked = set(pool_df[order_id_col]).intersection(set(test_order_ids))
        if leaked:
            raise ValueError(
                f"Test set leakage detected in volume pool: {len(leaked)} test order_id(s)."
            )

    purch_ns = _to_int64_ns(pool_df[purchase_col], purchase_col)
    purch_sorted = np.sort(purch_ns, kind="mergesort")

    # Strict < t using side="left"; strict > (t - baseline_days) using side="right".
    right_idx = np.searchsorted(purch_sorted, purch_ns, side="left")
    left_idx = np.searchsorted(
        purch_sorted,
        purch_ns - int(baseline_days) * _NS_PER_DAY,
        side="right",
    )
    baseline_count = (right_idx - left_idx).astype(np.float64)
    weeks_in_window = float(baseline_days) / 7.0
    weekly_baseline = baseline_count / weeks_in_window

    orders_prior = pd.to_numeric(pool_df[orders_prior_col], errors="coerce").to_numpy(dtype=np.float64)
    backlog = pd.to_numeric(pool_df[backlog_col], errors="coerce").to_numpy(dtype=np.float64)

    valid_denom = weekly_baseline > 0.0
    orders_ratio = np.full(len(pool_df), np.nan, dtype=np.float64)
    backlog_ratio = np.full(len(pool_df), np.nan, dtype=np.float64)
    orders_ratio[valid_denom] = orders_prior[valid_denom] / weekly_baseline[valid_denom]
    backlog_ratio[valid_denom] = backlog[valid_denom] / weekly_baseline[valid_denom]

    return pd.DataFrame(
        {
            "hist_orders_prior_7d_ratio": orders_ratio,
            "hist_backlog_ratio": backlog_ratio,
        },
        index=pd.Index(pool_df[order_id_col].to_numpy(), name="order_id"),
    )
