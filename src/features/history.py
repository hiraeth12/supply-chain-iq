"""Vectorized, leakage-safe historical logistics features (train/val pool only).

Time-Safety Rules (strict anti-leakage)
---------------------------------------
For any order ``X`` with purchase timestamp ``t = order_purchase_timestamp(X)``:

1. **Outcome features** (delivery duration, late indicator) from another order
   ``Y`` may be used **only** if ``order_delivered_customer_date(Y) < t``
   (strictly less than ``t``). Orders delivered at or after ``t`` are excluded
   via ``np.searchsorted(..., side="left")``.
2. **Self-exclusion:** An order's own outcome is never included. Because every
   order in the eligible pool must satisfy ``delivered > purchase``, strict
   ``< t`` automatically excludes ``X``, and an explicit assertion enforces
   this invariant.
3. **Purchase-time features** (volume / backlog) use ``purchase(Y) < t``
   (strictly less than ``t``).
4. **Test-set isolation:** The calculation pool must contain **only** orders
   from ``train`` and ``val`` (never ``test``). Any overlap with
   ``test_order_ids`` or non-allowed split values raises ``ValueError``.

Assumptions (documenting limitations)
-------------------------------------
- ``order_delivered_customer_date`` is assumed to be recorded in real time
  when delivery actually occurred.
- The pool contains only eligible (delivered) orders; canceled or undelivered
  orders are not represented in ``hist_backlog`` or ``hist_orders_prior_7d``.
"""

from __future__ import annotations

from typing import Collection, Sequence

import numpy as np
import pandas as pd

HISTORY_RULES_VERSION = "v1"
DEFAULT_SYS_WINDOWS: tuple[int, ...] = (30, 14)
DEFAULT_SHRINKAGE_K: float = 10.0
DEFAULT_PRIOR_ORDERS_DAYS: int = 7
ALLOWED_POOL_SPLITS: tuple[str, ...] = ("train", "val")

_NS_PER_DAY: int = 86_400 * 1_000_000_000


def get_history_feature_groups(
    sys_windows: Sequence[int] = DEFAULT_SYS_WINDOWS,
) -> dict[str, list[str]]:
    """Return ordered feature names grouped by A (system), B (seller), C (route), D (derived)."""
    system_cols: list[str] = []
    for w in sys_windows:
        w_int = int(w)
        system_cols.extend(
            [
                f"hist_sys_n_{w_int}",
                f"hist_sys_mean_duration_{w_int}",
                f"hist_sys_late_rate_{w_int}",
            ]
        )
    system_cols.extend(["hist_backlog", "hist_orders_prior_7d"])

    seller_cols = [
        "hist_seller_n",
        "hist_seller_mean_duration_shrunk",
        "hist_seller_late_rate_shrunk",
    ]
    route_cols = [
        "hist_route_n",
        "hist_route_mean_duration_shrunk",
        "hist_route_late_rate_shrunk",
    ]
    derived_cols = ["hist_est_minus_route_mean"]

    return {
        "system": system_cols,
        "seller": seller_cols,
        "route": route_cols,
        "derived": derived_cols,
    }


def build_primary_seller_map(
    items_df: pd.DataFrame,
    order_ids: Collection[str] | None = None,
) -> pd.DataFrame:
    """Derive ``primary_seller_id`` per order using the exact rule from Notebook 04.

    Selection rule (deterministic):
    1. Highest item ``price`` within each ``order_id``.
    2. Tie-breaker: smallest ``order_item_id`` (unique within each ``order_id``).

    Parameters
    ----------
    items_df:
        Raw order items DataFrame (``olist_order_items_dataset.csv``).
    order_ids:
        Optional subset of ``order_id`` values to restrict the output.

    Returns
    -------
    pd.DataFrame
        DataFrame with unique ``order_id`` and ``primary_seller_id``.
    """
    required_cols = {"order_id", "order_item_id", "price", "seller_id"}
    missing = required_cols - set(items_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s) in items_df: {sorted(missing)}")

    work = items_df[["order_id", "order_item_id", "price", "seller_id"]].copy()
    if order_ids is not None:
        id_set = set(order_ids)
        work = work[work["order_id"].isin(id_set)].copy()

    if work.empty:
        raise ValueError("No matching order items found to derive primary_seller_id.")

    if work.duplicated(["order_id", "order_item_id"]).any():
        raise ValueError("Duplicate (order_id, order_item_id) detected in items_df.")

    primary = (
        work.sort_values(
            ["order_id", "price", "order_item_id"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        .drop_duplicates(subset=["order_id"], keep="first")[["order_id", "seller_id"]]
        .rename(columns={"seller_id": "primary_seller_id"})
        .reset_index(drop=True)
    )
    return primary


def _to_int64_ns(series: pd.Series, col_name: str) -> np.ndarray:
    """Convert a timestamp column to int64 nanoseconds, raising on missing values."""
    dt = pd.to_datetime(series, errors="coerce")
    if dt.isna().any():
        n_bad = int(dt.isna().sum())
        raise ValueError(f"Column {col_name!r} contains {n_bad} missing/invalid timestamp(s).")
    return dt.to_numpy(dtype="datetime64[ns]").view("int64")


def _compute_group_shrunk_stats(
    purch_ns: np.ndarray,
    deliv_ns: np.ndarray,
    dur: np.ndarray,
    late: np.ndarray,
    group_keys: pd.Series,
    prior_dur: np.ndarray,
    prior_late: np.ndarray,
    shrinkage_k: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute expanding past-only shrunk mean duration and late rate per group."""
    n_rows = len(purch_ns)
    out_n = np.zeros(n_rows, dtype=np.int64)
    out_dur = np.full(n_rows, np.nan, dtype=np.float64)
    out_late = np.full(n_rows, np.nan, dtype=np.float64)

    codes, _ = pd.factorize(group_keys, sort=False)
    # Build stable row-index buckets per group
    order_by_code = np.argsort(codes, kind="mergesort")
    sorted_codes = codes[order_by_code]
    change_pts = np.flatnonzero(np.diff(sorted_codes)) + 1
    splits = np.split(order_by_code, change_pts)

    for row_idx in splits:
        if codes[row_idx[0]] == -1:
            # Missing group key: leave count=0 and shrunk values as NaN
            continue

        g_deliv = deliv_ns[row_idx]
        g_dur = dur[row_idx]
        g_late = late[row_idx]

        # Sort group outcomes by delivery timestamp
        sort_d = np.argsort(g_deliv, kind="mergesort")
        g_deliv_sorted = g_deliv[sort_d]
        g_dur_sorted = g_dur[sort_d]
        g_late_sorted = g_late[sort_d]

        # Prefix sums (index idx corresponds to first idx delivered orders)
        cum_dur = np.empty(len(row_idx) + 1, dtype=np.float64)
        cum_dur[0] = 0.0
        np.cumsum(g_dur_sorted, out=cum_dur[1:])

        cum_late = np.empty(len(row_idx) + 1, dtype=np.float64)
        cum_late[0] = 0.0
        np.cumsum(g_late_sorted, out=cum_late[1:])

        # Strict < purchase timestamp using side="left"
        g_purch = purch_ns[row_idx]
        counts = np.searchsorted(g_deliv_sorted, g_purch, side="left")

        out_n[row_idx] = counts
        has_hist = counts > 0
        if np.any(has_hist):
            idx_h = counts[has_hist]
            rows_h = row_idx[has_hist]
            denom = idx_h.astype(np.float64) + shrinkage_k
            out_dur[rows_h] = (cum_dur[idx_h] + shrinkage_k * prior_dur[rows_h]) / denom
            out_late[rows_h] = (cum_late[idx_h] + shrinkage_k * prior_late[rows_h]) / denom

    return out_n, out_dur, out_late


def compute_history_features(
    pool_df: pd.DataFrame,
    *,
    order_id_col: str = "order_id",
    purchase_col: str = "order_purchase_timestamp",
    delivered_col: str = "order_delivered_customer_date",
    duration_col: str = "delivery_duration_days",
    late_col: str = "is_late",
    seller_id_col: str = "primary_seller_id",
    seller_state_col: str = "primary_seller_state",
    customer_state_col: str = "customer_state",
    estimated_days_col: str = "estimated_delivery_days",
    split_col: str | None = "split",
    allowed_splits: Sequence[str] = ALLOWED_POOL_SPLITS,
    test_order_ids: Collection[str] | None = None,
    sys_windows: Sequence[int] = DEFAULT_SYS_WINDOWS,
    shrinkage_k: float = DEFAULT_SHRINKAGE_K,
    prior_orders_days: int = DEFAULT_PRIOR_ORDERS_DAYS,
) -> pd.DataFrame:
    """Compute vectorized time-safe historical features indexed by ``order_id``.

    Parameters
    ----------
    pool_df:
        Order-level DataFrame containing **only** ``train`` and ``val`` rows
        (never ``test``).
    split_col:
        If not ``None`` and present in ``pool_df``, verifies every row belongs
        to ``allowed_splits``.
    allowed_splits:
        Allowed split labels for the pool (default ``("train", "val")``).
    test_order_ids:
        Optional held-out test ``order_id`` collection. Raises ``ValueError``
        if any ID in ``pool_df`` appears in ``test_order_ids``.
    sys_windows:
        Rolling system window sizes in days (default ``(30, 14)``).
    shrinkage_k:
        Additive smoothing strength toward the time-safe pool prior (default ``10.0``).
    prior_orders_days:
        Lookback window in days for ``hist_orders_prior_7d`` (default ``7``).

    Returns
    -------
    pd.DataFrame
        Feature DataFrame indexed by unique ``order_id`` containing all
        ``hist_*`` columns (A, B, C, D). Missing history stays ``NaN``.
    """
    if shrinkage_k < 0:
        raise ValueError(f"shrinkage_k must be >= 0 (got {shrinkage_k}).")
    if prior_orders_days <= 0:
        raise ValueError(f"prior_orders_days must be > 0 (got {prior_orders_days}).")
    if not sys_windows or any(int(w) <= 0 for w in sys_windows):
        raise ValueError(f"sys_windows must contain positive integers (got {sys_windows}).")

    required_cols = {
        order_id_col,
        purchase_col,
        delivered_col,
        duration_col,
        late_col,
        seller_id_col,
        seller_state_col,
        customer_state_col,
        estimated_days_col,
    }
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
                f"Disallowed split(s) found in history pool: {sorted(disallowed)}. "
                f"Allowed: {sorted(allowed_set)}."
            )

    if test_order_ids is not None:
        leaked = set(pool_df[order_id_col]).intersection(set(test_order_ids))
        if leaked:
            raise ValueError(
                f"Test set leakage detected in history pool: {len(leaked)} test order_id(s)."
            )

    purch_ns = _to_int64_ns(pool_df[purchase_col], purchase_col)
    deliv_ns = _to_int64_ns(pool_df[delivered_col], delivered_col)

    # Explicit invariant: every order is delivered strictly after purchase.
    # Guarantees self-exclusion under strict `delivered < purchase_t` and makes
    # `backlog == n_purch_before - n_deliv_before` exact.
    if not np.all(deliv_ns > purch_ns):
        n_bad = int(np.sum(deliv_ns <= purch_ns))
        raise ValueError(
            f"Time-safety invariant violated: {n_bad} row(s) have "
            f"{delivered_col} <= {purchase_col}."
        )

    dur = pd.to_numeric(pool_df[duration_col], errors="coerce").to_numpy(dtype=np.float64)
    late = pd.to_numeric(pool_df[late_col], errors="coerce").to_numpy(dtype=np.float64)
    est_days = pd.to_numeric(pool_df[estimated_days_col], errors="coerce").to_numpy(dtype=np.float64)

    if np.isnan(dur).any():
        raise ValueError(f"Column {duration_col!r} contains NaN values.")
    if np.isnan(late).any():
        raise ValueError(f"Column {late_col!r} contains NaN values.")

    n_rows = len(pool_df)
    n_int_windows = [int(w) for w in sys_windows]

    # --- Global sorted arrays (for system windows, priors, backlog, volume) ---
    sort_d = np.argsort(deliv_ns, kind="mergesort")
    deliv_sorted = deliv_ns[sort_d]
    dur_sorted = dur[sort_d]
    late_sorted = late[sort_d]

    sys_cum_dur = np.empty(n_rows + 1, dtype=np.float64)
    sys_cum_dur[0] = 0.0
    np.cumsum(dur_sorted, out=sys_cum_dur[1:])

    sys_cum_late = np.empty(n_rows + 1, dtype=np.float64)
    sys_cum_late[0] = 0.0
    np.cumsum(late_sorted, out=sys_cum_late[1:])

    purch_sorted = np.sort(purch_ns, kind="mergesort")

    # Strict < t (side="left")
    sys_right = np.searchsorted(deliv_sorted, purch_ns, side="left")
    purch_before = np.searchsorted(purch_sorted, purch_ns, side="left")

    # Expanding pool prior at time t (all delivered strictly before t)
    prior_dur = np.full(n_rows, np.nan, dtype=np.float64)
    prior_late = np.full(n_rows, np.nan, dtype=np.float64)
    has_pool = sys_right > 0
    if np.any(has_pool):
        r_p = sys_right[has_pool]
        prior_dur[has_pool] = sys_cum_dur[r_p] / r_p.astype(np.float64)
        prior_late[has_pool] = sys_cum_late[r_p] / r_p.astype(np.float64)

    result_data: dict[str, np.ndarray] = {}

    # --- A. System features ---
    for w_days in n_int_windows:
        w_ns = w_days * _NS_PER_DAY
        # Delivered strictly inside (t - W days, t)
        sys_left = np.searchsorted(deliv_sorted, purch_ns - w_ns, side="right")
        sys_n = (sys_right - sys_left).astype(np.int64)
        sys_mean_dur = np.full(n_rows, np.nan, dtype=np.float64)
        sys_late_rate = np.full(n_rows, np.nan, dtype=np.float64)
        valid = sys_n > 0
        if np.any(valid):
            l_v = sys_left[valid]
            r_v = sys_right[valid]
            cnt_v = sys_n[valid].astype(np.float64)
            sys_mean_dur[valid] = (sys_cum_dur[r_v] - sys_cum_dur[l_v]) / cnt_v
            sys_late_rate[valid] = (sys_cum_late[r_v] - sys_cum_late[l_v]) / cnt_v

        result_data[f"hist_sys_n_{w_days}"] = sys_n
        result_data[f"hist_sys_mean_duration_{w_days}"] = sys_mean_dur
        result_data[f"hist_sys_late_rate_{w_days}"] = sys_late_rate

    # Backlog: purchase < t AND delivered >= t (exact since delivered > purchase for all rows)
    result_data["hist_backlog"] = (purch_before - sys_right).astype(np.int64)

    # Prior orders: purchase strictly inside (t - prior_orders_days, t)
    p_left = np.searchsorted(purch_sorted, purch_ns - int(prior_orders_days) * _NS_PER_DAY, side="right")
    result_data["hist_orders_prior_7d"] = (purch_before - p_left).astype(np.int64)

    # --- B. Seller features (primary_seller_id) ---
    seller_keys = pool_df[seller_id_col].astype("object")
    s_n, s_dur, s_late = _compute_group_shrunk_stats(
        purch_ns=purch_ns,
        deliv_ns=deliv_ns,
        dur=dur,
        late=late,
        group_keys=seller_keys,
        prior_dur=prior_dur,
        prior_late=prior_late,
        shrinkage_k=shrinkage_k,
    )
    result_data["hist_seller_n"] = s_n
    result_data["hist_seller_mean_duration_shrunk"] = s_dur
    result_data["hist_seller_late_rate_shrunk"] = s_late

    # --- C. Route features (primary_seller_state -> customer_state) ---
    s_state = pool_df[seller_state_col]
    c_state = pool_df[customer_state_col]
    route_keys = pd.Series(
        np.where(
            s_state.notna() & c_state.notna(),
            s_state.astype(str) + "->" + c_state.astype(str),
            np.nan,
        ),
        index=pool_df.index,
        dtype="object",
    )
    r_n, r_dur, r_late = _compute_group_shrunk_stats(
        purch_ns=purch_ns,
        deliv_ns=deliv_ns,
        dur=dur,
        late=late,
        group_keys=route_keys,
        prior_dur=prior_dur,
        prior_late=prior_late,
        shrinkage_k=shrinkage_k,
    )
    result_data["hist_route_n"] = r_n
    result_data["hist_route_mean_duration_shrunk"] = r_dur
    result_data["hist_route_late_rate_shrunk"] = r_late

    # --- D. Derived ---
    result_data["hist_est_minus_route_mean"] = est_days - r_dur

    out_df = pd.DataFrame(
        result_data,
        index=pd.Index(pool_df[order_id_col].to_numpy(), name="order_id"),
    )
    return out_df
