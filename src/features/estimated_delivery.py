"""Estimated delivery lead-time feature computed at order placement.

Availability assumption (UNVERIFIED)
------------------------------------
This module computes ``estimated_delivery_days`` as the difference between
``order_estimated_delivery_date`` and ``order_purchase_timestamp``.

It assumes ``order_estimated_delivery_date`` is presented to the customer when
the order is placed (checkout) and is not retroactively overwritten after
checkout. Because the Olist dataset does not contain a separate timestamp for
when the estimate was generated or updated, **this assumption has not been
formally verified**. Results using this feature must be interpreted with that
caveat explicitly stated.

Target relationship note
------------------------
The binary target ``is_late`` is derived from the same
``order_estimated_delivery_date`` compared against
``order_delivered_customer_date``. Therefore ``estimated_delivery_days`` is
non-leaking **only** if the estimate is truly fixed at checkout.
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

REQUIRED_ESTIMATED_DAYS_COLS: tuple[str, ...] = (
    "order_id",
    "order_purchase_timestamp",
    "order_estimated_delivery_date",
)


def compute_estimated_delivery_days(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Compute estimated delivery duration in days, indexed by ``order_id``.

    Formula:
        ``(order_estimated_delivery_date - order_purchase_timestamp) / 86400s``

    Parameters
    ----------
    orders_df:
        Raw orders DataFrame containing ``order_id``,
        ``order_purchase_timestamp``, and ``order_estimated_delivery_date``.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by unique ``order_id`` with a single float column
        ``estimated_delivery_days``.

    Raises
    ------
    ValueError
        If required columns are missing, or ``order_id`` has nulls/duplicates.
    """
    missing = set(REQUIRED_ESTIMATED_DAYS_COLS) - set(orders_df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {sorted(missing)}")

    if orders_df["order_id"].isna().any():
        raise ValueError("Column 'order_id' contains missing values.")

    if orders_df["order_id"].duplicated().any():
        raise ValueError("Column 'order_id' contains duplicate values.")

    purchase_ts = pd.to_datetime(orders_df["order_purchase_timestamp"], errors="coerce")
    estimated_ts = pd.to_datetime(
        orders_df["order_estimated_delivery_date"], errors="coerce"
    )

    estimated_days = (estimated_ts - purchase_ts).dt.total_seconds() / 86400.0

    result = pd.DataFrame(
        {"estimated_delivery_days": estimated_days.astype("float64").to_numpy()},
        index=pd.Index(orders_df["order_id"].to_numpy(), name="order_id"),
    )
    return result


def audit_estimated_delivery_days(
    est_df: pd.DataFrame,
    reference_order_ids: Sequence[str] | pd.Index | None = None,
) -> dict[str, object]:
    """Run data-quality checks on ``estimated_delivery_days``.

    Parameters
    ----------
    est_df:
        Output of :func:`compute_estimated_delivery_days` (indexed by ``order_id``
        with column ``estimated_delivery_days``).
    reference_order_ids:
        Optional collection of ``order_id`` values (e.g., from
        ``features_eligible.csv``) to check unmatched orders.

    Returns
    -------
    dict[str, object]
        Dictionary containing counts of nulls, negative values, zero values,
        summary statistics from ``describe()``, and unmatched order counts when
        ``reference_order_ids`` is supplied.
    """
    if "estimated_delivery_days" not in est_df.columns:
        raise ValueError("Column 'estimated_delivery_days' not found in est_df.")

    series = est_df["estimated_delivery_days"]
    valid = series.dropna()

    summary: dict[str, object] = {
        "n_rows": int(len(series)),
        "n_nan": int(series.isna().sum()),
        "n_negative": int((valid < 0).sum()),
        "n_zero": int((valid == 0).sum()),
        "describe": valid.describe().to_dict(),
    }

    if reference_order_ids is not None:
        ref_set = set(reference_order_ids)
        est_set = set(est_df.index)
        summary["n_reference_orders"] = int(len(ref_set))
        summary["n_reference_missing_in_est"] = int(len(ref_set - est_set))
        summary["n_est_not_in_reference"] = int(len(est_set - ref_set))

    return summary
