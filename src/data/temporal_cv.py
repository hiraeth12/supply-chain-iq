"""Expanding-window temporal cross-validation utilities (non-test only)."""

from __future__ import annotations

from typing import Collection

import pandas as pd


def build_expanding_window_folds(
    df: pd.DataFrame,
    time_col: str = "order_purchase_timestamp",
    n_folds: int = 4,
    val_size: int | None = None,
    min_train_size: int = 1,
    test_order_ids: Collection[str] | None = None,
    gap_days: float = 0.0,
) -> list[dict[str, object]]:
    """Build chronological expanding-window folds with equal-sized validation windows.

    Rows are sorted deterministically by ``(time_col, order_id)`` ascending using
    ``mergesort``. For every fold, all training orders precede (or equal in
    timestamp when tie-broken by ``order_id``) every validation order, and
    ``train_order_ids`` and ``val_order_ids`` are strictly disjoint.

    The test set must **never** be passed to this function. When
    ``test_order_ids`` is supplied, an explicit disjointness check is enforced.

    Parameters
    ----------
    df:
        Input DataFrame containing ``order_id`` and ``time_col`` (non-test rows only).
    time_col:
        Timestamp column used for chronological ordering.
    n_folds:
        Number of expanding-window validation folds (must be ``>= 2``).
    val_size:
        Number of rows per validation window. When ``None``, uses
        ``len(df) // (n_folds + 1)`` so all validation windows have equal size
        and the final fold ends at the latest available row.
    min_train_size:
        Minimum required number of rows in the earliest fold's training window.
    test_order_ids:
        Optional collection of held-out test ``order_id`` values to verify zero
        leakage into expanding-window CV.
    gap_days:
        Optional embargo gap in days between the end of the training window and
        the start of the validation window. Default ``0.0`` reproduces the exact
        existing behavior. When ``> 0``, training rows must satisfy
        ``time_col <= val_min_time - Timedelta(days=gap_days)``.

    Returns
    -------
    list[dict[str, object]]
        Ordered list of fold dictionaries containing ``fold`` (1-indexed),
        ``train_order_ids``, ``val_order_ids``, ``n_train``, ``n_val``,
        ``train_min_time``, ``train_max_time``, ``val_min_time``, and
        ``val_max_time``.

    Raises
    ------
    ValueError
        If inputs are invalid, timestamps cannot be parsed, ``order_id`` has
        nulls/duplicates, or any ``test_order_ids`` appear in ``df``.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2 (got {n_folds}).")
    if min_train_size < 1:
        raise ValueError(f"min_train_size must be >= 1 (got {min_train_size}).")
    if gap_days < 0:
        raise ValueError(f"gap_days must be >= 0 (got {gap_days}).")

    required_cols = {"order_id", time_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")

    if len(df) == 0:
        raise ValueError("Input DataFrame is empty.")
    if df["order_id"].isna().any():
        raise ValueError("Column 'order_id' contains missing values.")
    if df["order_id"].duplicated().any():
        raise ValueError("Column 'order_id' contains duplicate values.")

    if test_order_ids is not None:
        leaked = set(df["order_id"]).intersection(set(test_order_ids))
        if leaked:
            raise ValueError(
                f"Test set leakage detected: {len(leaked)} test order_id(s) "
                "present in expanding-window CV input."
            )

    sorted_df = df[["order_id", time_col]].copy()
    sorted_df[time_col] = pd.to_datetime(sorted_df[time_col], errors="coerce")
    if sorted_df[time_col].isna().any():
        n_missing = int(sorted_df[time_col].isna().sum())
        raise ValueError(
            f"Column '{time_col}' contains {n_missing} missing or unparseable timestamp(s)."
        )

    sorted_df = sorted_df.sort_values(
        by=[time_col, "order_id"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    n = len(sorted_df)
    if val_size is None:
        effective_val_size = n // (n_folds + 1)
    else:
        effective_val_size = int(val_size)

    if effective_val_size < 1:
        raise ValueError(
            f"Validation window size must be >= 1 (got {effective_val_size} for n={n}, n_folds={n_folds})."
        )

    first_val_start = n - n_folds * effective_val_size
    if first_val_start < min_train_size:
        raise ValueError(
            f"Not enough rows for earliest training window: got {first_val_start} < min_train_size={min_train_size} "
            f"(n={n}, n_folds={n_folds}, val_size={effective_val_size})."
        )

    folds: list[dict[str, object]] = []
    for k in range(1, n_folds + 1):
        val_start = n - (n_folds - k + 1) * effective_val_size
        val_end = val_start + effective_val_size

        val_slice = sorted_df.iloc[val_start:val_end]
        val_min = val_slice[time_col].iloc[0]

        train_slice = sorted_df.iloc[:val_start]
        if gap_days > 0:
            cutoff = val_min - pd.Timedelta(days=float(gap_days))
            train_slice = train_slice[train_slice[time_col] <= cutoff]
            if len(train_slice) < min_train_size:
                raise ValueError(
                    f"Not enough training rows in fold {k} after applying gap_days={gap_days}: "
                    f"got {len(train_slice)} < min_train_size={min_train_size}."
                )

        train_ids = train_slice["order_id"].tolist()
        val_ids = val_slice["order_id"].tolist()

        if not set(train_ids).isdisjoint(set(val_ids)):
            raise RuntimeError(f"Overlapping order_id detected in fold {k}.")

        train_max = train_slice[time_col].iloc[-1]
        if train_max > val_min:
            raise RuntimeError(
                f"Chronological order violated in fold {k}: "
                f"train_max_time={train_max} > val_min_time={val_min}."
            )
        if gap_days > 0 and train_max > (val_min - pd.Timedelta(days=float(gap_days))):
            raise RuntimeError(
                f"Gap constraint violated in fold {k}: "
                f"train_max_time={train_max}, val_min_time={val_min}, gap_days={gap_days}."
            )

        folds.append(
            {
                "fold": k,
                "train_order_ids": train_ids,
                "val_order_ids": val_ids,
                "n_train": int(len(train_ids)),
                "n_val": int(len(val_ids)),
                "train_min_time": train_slice[time_col].iloc[0],
                "train_max_time": train_max,
                "val_min_time": val_min,
                "val_max_time": val_slice[time_col].iloc[-1],
            }
        )

    return folds
