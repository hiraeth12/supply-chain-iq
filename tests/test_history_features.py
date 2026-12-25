"""Unit tests for src.features.history and fixed win-count helper (NOT executed automatically)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.diagnostics import compute_variant_win_counts
from src.features.history import (
    DEFAULT_SHRINKAGE_K,
    DEFAULT_SYS_WINDOWS,
    compute_history_features,
)


def _naive_history_features(
    pool_df: pd.DataFrame,
    sys_windows: tuple[int, ...] = DEFAULT_SYS_WINDOWS,
    shrinkage_k: float = DEFAULT_SHRINKAGE_K,
    prior_orders_days: int = 7,
) -> pd.DataFrame:
    """Brute-force O(n^2) reference implementation strictly following time-safety rules."""
    purch = pd.to_datetime(pool_df["order_purchase_timestamp"])
    deliv = pd.to_datetime(pool_df["order_delivered_customer_date"])
    dur = pool_df["delivery_duration_days"].to_numpy(dtype=float)
    late = pool_df["is_late"].to_numpy(dtype=float)
    est = pool_df["estimated_delivery_days"].to_numpy(dtype=float)
    seller = pool_df["primary_seller_id"].to_numpy()
    route = (
        pool_df["primary_seller_state"].astype(str)
        + "->"
        + pool_df["customer_state"].astype(str)
    ).to_numpy()
    order_ids = pool_df["order_id"].to_numpy()

    rows: list[dict[str, float]] = []
    for i in range(len(pool_df)):
        t = purch.iloc[i]
        past_deliv_mask = (deliv < t).to_numpy()
        past_deliv_mask[i] = False  # explicit self-exclusion

        row: dict[str, float] = {}
        n_pool = int(past_deliv_mask.sum())
        prior_dur = float(dur[past_deliv_mask].mean()) if n_pool > 0 else np.nan
        prior_late = float(late[past_deliv_mask].mean()) if n_pool > 0 else np.nan

        for w in sys_windows:
            win_mask = past_deliv_mask & (deliv > t - pd.Timedelta(days=w)).to_numpy()
            wn = int(win_mask.sum())
            row[f"hist_sys_n_{w}"] = float(wn)
            row[f"hist_sys_mean_duration_{w}"] = float(dur[win_mask].mean()) if wn > 0 else np.nan
            row[f"hist_sys_late_rate_{w}"] = float(late[win_mask].mean()) if wn > 0 else np.nan

        backlog_mask = ((purch < t) & (deliv >= t)).to_numpy()
        row["hist_backlog"] = float(backlog_mask.sum())

        prior_ord_mask = ((purch < t) & (purch > t - pd.Timedelta(days=prior_orders_days))).to_numpy()
        row["hist_orders_prior_7d"] = float(prior_ord_mask.sum())

        s_mask = past_deliv_mask & (seller == seller[i])
        sn = int(s_mask.sum())
        row["hist_seller_n"] = float(sn)
        if sn > 0:
            row["hist_seller_mean_duration_shrunk"] = (
                float(dur[s_mask].sum()) + shrinkage_k * prior_dur
            ) / (sn + shrinkage_k)
            row["hist_seller_late_rate_shrunk"] = (
                float(late[s_mask].sum()) + shrinkage_k * prior_late
            ) / (sn + shrinkage_k)
        else:
            row["hist_seller_mean_duration_shrunk"] = np.nan
            row["hist_seller_late_rate_shrunk"] = np.nan

        r_mask = past_deliv_mask & (route == route[i])
        rn = int(r_mask.sum())
        row["hist_route_n"] = float(rn)
        if rn > 0:
            row["hist_route_mean_duration_shrunk"] = (
                float(dur[r_mask].sum()) + shrinkage_k * prior_dur
            ) / (rn + shrinkage_k)
            row["hist_route_late_rate_shrunk"] = (
                float(late[r_mask].sum()) + shrinkage_k * prior_late
            ) / (rn + shrinkage_k)
        else:
            row["hist_route_mean_duration_shrunk"] = np.nan
            row["hist_route_late_rate_shrunk"] = np.nan

        row["hist_est_minus_route_mean"] = est[i] - row["hist_route_mean_duration_shrunk"]
        rows.append(row)

    return pd.DataFrame(rows, index=pd.Index(order_ids, name="order_id"))


def _make_synthetic_pool(n: int = 80, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2018-01-01 00:00:00")
    purch = [base + pd.Timedelta(hours=int(h)) for h in rng.integers(0, 24 * 60, size=n)]
    dur = rng.uniform(0.5, 25.0, size=n)
    deliv = [p + pd.Timedelta(days=float(d)) for p, d in zip(purch, dur)]
    est = dur + rng.uniform(-5.0, 10.0, size=n)
    est = np.maximum(est, 1.0)
    return pd.DataFrame(
        {
            "order_id": [f"ord_{i:04d}" for i in range(n)],
            "order_purchase_timestamp": purch,
            "order_delivered_customer_date": deliv,
            "delivery_duration_days": dur,
            "is_late": rng.integers(0, 2, size=n),
            "primary_seller_id": rng.choice(["S1", "S2", "S3"], size=n),
            "primary_seller_state": rng.choice(["SP", "RJ"], size=n),
            "customer_state": rng.choice(["SP", "MG", "BA"], size=n),
            "estimated_delivery_days": est,
            "split": ["train" if i < int(n * 0.7) else "val" for i in range(n)],
        }
    )


def test_vectorized_matches_naive_implementation() -> None:
    pool = _make_synthetic_pool(n=90, seed=7)
    vec = compute_history_features(pool, sys_windows=(30, 14), shrinkage_k=10.0)
    naive = _naive_history_features(pool, sys_windows=(30, 14), shrinkage_k=10.0)

    assert list(vec.columns) == list(naive.columns)
    assert list(vec.index) == list(naive.index)
    pd.testing.assert_frame_equal(
        vec.astype(float),
        naive.astype(float),
        check_dtype=False,
        atol=1e-10,
        rtol=1e-10,
    )


def test_strict_boundary_at_purchase_time() -> None:
    t = pd.Timestamp("2018-02-01 12:00:00")
    pool = pd.DataFrame(
        {
            "order_id": ["y_before", "y_exact", "x_target"],
            "order_purchase_timestamp": [
                t - pd.Timedelta(days=10),
                t - pd.Timedelta(days=5),
                t,
            ],
            "order_delivered_customer_date": [
                t - pd.Timedelta(seconds=1),  # strictly < t -> INCLUDED
                t,                             # exactly == t -> EXCLUDED
                t + pd.Timedelta(days=3),      # after t -> EXCLUDED
            ],
            "delivery_duration_days": [9.99, 5.0, 3.0],
            "is_late": [1, 0, 0],
            "primary_seller_id": ["S1", "S1", "S1"],
            "primary_seller_state": ["SP", "SP", "SP"],
            "customer_state": ["RJ", "RJ", "RJ"],
            "estimated_delivery_days": [12.0, 12.0, 12.0],
            "split": ["train", "train", "val"],
        }
    )
    out = compute_history_features(pool, sys_windows=(30,), shrinkage_k=0.0)
    row = out.loc["x_target"]
    assert row["hist_sys_n_30"] == 1
    assert row["hist_seller_n"] == 1
    assert row["hist_seller_mean_duration_shrunk"] == pytest.approx(9.99)
    assert row["hist_seller_late_rate_shrunk"] == pytest.approx(1.0)
    # y_exact is purchased before t and delivered == t, so it counts in backlog
    assert row["hist_backlog"] == 1


def test_self_exclusion_rejects_non_positive_duration() -> None:
    t = pd.Timestamp("2018-02-01 12:00:00")
    bad_pool = pd.DataFrame(
        {
            "order_id": ["x"],
            "order_purchase_timestamp": [t],
            "order_delivered_customer_date": [t],  # invalid: delivered <= purchase
            "delivery_duration_days": [0.0],
            "is_late": [0],
            "primary_seller_id": ["S1"],
            "primary_seller_state": ["SP"],
            "customer_state": ["SP"],
            "estimated_delivery_days": [10.0],
            "split": ["train"],
        }
    )
    with pytest.raises(ValueError, match="Time-safety invariant violated"):
        compute_history_features(bad_pool)


def test_perturbation_of_future_or_equal_delivery_does_not_affect_past() -> None:
    pool_a = _make_synthetic_pool(n=60, seed=11)
    t_cut = pd.Timestamp("2018-02-01 00:00:00")

    pool_b = pool_a.copy()
    mask_future = pd.to_datetime(pool_b["order_delivered_customer_date"]) >= t_cut
    pool_b.loc[mask_future, "delivery_duration_days"] = 999.0
    pool_b.loc[mask_future, "is_late"] = 1 - pool_b.loc[mask_future, "is_late"]

    feat_a = compute_history_features(pool_a)
    feat_b = compute_history_features(pool_b)

    check_ids = pool_a.loc[pd.to_datetime(pool_a["order_purchase_timestamp"]) <= t_cut, "order_id"]
    pd.testing.assert_frame_equal(
        feat_a.loc[check_ids].astype(float),
        feat_b.loc[check_ids].astype(float),
        atol=1e-12,
        rtol=1e-12,
    )


def test_backlog_counts_in_transit_orders_only() -> None:
    t = pd.Timestamp("2018-03-01 00:00:00")
    pool = pd.DataFrame(
        {
            "order_id": ["done", "in_transit", "target"],
            "order_purchase_timestamp": [
                t - pd.Timedelta(days=10),
                t - pd.Timedelta(days=2),
                t,
            ],
            "order_delivered_customer_date": [
                t - pd.Timedelta(days=1),
                t + pd.Timedelta(days=5),
                t + pd.Timedelta(days=4),
            ],
            "delivery_duration_days": [9.0, 7.0, 4.0],
            "is_late": [0, 1, 0],
            "primary_seller_id": ["S1", "S1", "S2"],
            "primary_seller_state": ["SP", "SP", "MG"],
            "customer_state": ["SP", "SP", "MG"],
            "estimated_delivery_days": [10.0, 10.0, 10.0],
            "split": ["train", "train", "val"],
        }
    )
    out = compute_history_features(pool, sys_windows=(30,))
    target_row = out.loc["target"]
    assert target_row["hist_backlog"] == 1
    assert target_row["hist_sys_n_30"] == 1
    assert target_row["hist_sys_mean_duration_30"] == pytest.approx(9.0)


def test_rejects_test_orders_in_pool() -> None:
    pool = _make_synthetic_pool(n=30, seed=5)
    with pytest.raises(ValueError, match="Test set leakage"):
        compute_history_features(pool, test_order_ids={"ord_0005"})

    pool_with_test_label = pool.copy()
    pool_with_test_label.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="Disallowed split"):
        compute_history_features(pool_with_test_label)


def test_shrinkage_behavior_and_zero_history_nan() -> None:
    t0 = pd.Timestamp("2018-01-01 00:00:00")
    rows = []
    # Pool prior orders from S_OTHER: 100 orders with duration 20.0
    for i in range(100):
        rows.append(
            {
                "order_id": f"other_{i}",
                "order_purchase_timestamp": t0 + pd.Timedelta(minutes=i),
                "order_delivered_customer_date": t0 + pd.Timedelta(days=1, minutes=i),
                "delivery_duration_days": 20.0,
                "is_late": 0,
                "primary_seller_id": "S_OTHER",
                "primary_seller_state": "RJ",
                "customer_state": "BA",
                "estimated_delivery_days": 25.0,
                "split": "train",
            }
        )
    # Seller S_SMALL has 1 past order with duration 5.0
    rows.append(
        {
            "order_id": "small_past",
            "order_purchase_timestamp": t0 + pd.Timedelta(days=2),
            "order_delivered_customer_date": t0 + pd.Timedelta(days=3),
            "delivery_duration_days": 5.0,
            "is_late": 1,
            "primary_seller_id": "S_SMALL",
            "primary_seller_state": "SP",
            "customer_state": "SP",
            "estimated_delivery_days": 10.0,
            "split": "train",
        }
    )
    # Seller S_BIG has 50 past orders with duration 5.0
    for i in range(50):
        rows.append(
            {
                "order_id": f"big_past_{i}",
                "order_purchase_timestamp": t0 + pd.Timedelta(days=2, minutes=i),
                "order_delivered_customer_date": t0 + pd.Timedelta(days=3, minutes=i),
                "delivery_duration_days": 5.0,
                "is_late": 1,
                "primary_seller_id": "S_BIG",
                "primary_seller_state": "MG",
                "customer_state": "MG",
                "estimated_delivery_days": 10.0,
                "split": "train",
            }
        )
    # Target orders at day 10
    t_target = t0 + pd.Timedelta(days=10)
    for oid, sid in [("t_zero", "S_NEW"), ("t_small", "S_SMALL"), ("t_big", "S_BIG")]:
        rows.append(
            {
                "order_id": oid,
                "order_purchase_timestamp": t_target,
                "order_delivered_customer_date": t_target + pd.Timedelta(days=5),
                "delivery_duration_days": 5.0,
                "is_late": 0,
                "primary_seller_id": sid,
                "primary_seller_state": "PR",
                "customer_state": "RS",
                "estimated_delivery_days": 15.0,
                "split": "val",
            }
        )

    out = compute_history_features(pd.DataFrame(rows), shrinkage_k=10.0)
    assert out.loc["t_zero", "hist_seller_n"] == 0
    assert np.isnan(out.loc["t_zero", "hist_seller_mean_duration_shrunk"])
    assert np.isnan(out.loc["t_zero", "hist_seller_late_rate_shrunk"])

    small_val = out.loc["t_small", "hist_seller_mean_duration_shrunk"]
    big_val = out.loc["t_big", "hist_seller_mean_duration_shrunk"]
    # Prior is close to 15.0 (100*20 + 51*5)/151 ~= 14.93; small (n=1) closer to prior, big (n=50) closer to 5.0
    assert big_val < small_val
    assert abs(big_val - 5.0) < abs(small_val - 5.0)


def test_win_counts_preserves_feature_variant_column() -> None:
    cv_df = pd.DataFrame(
        {
            "fold": [1, 1, 2, 2, 1, 1, 2, 2],
            "variant": ["V0", "V0", "V0", "V0", "V3", "V3", "V3", "V3"],
            "formulation": ["F0_L2", "F1_L1", "F0_L2", "F1_L1", "F0_L2", "F1_L1", "F0_L2", "F1_L1"],
            "mae": [5.0, 4.5, 6.0, 6.2, 4.8, 4.2, 5.8, 5.5],
        }
    )
    wins_df = compute_variant_win_counts(
        cv_df,
        baseline_variant="F0_L2",
        variants=("F1_L1",),
        metric_col="mae",
        group_cols=("variant",),
        fold_col="fold",
        variant_col="formulation",
        higher_is_better=False,
    )
    assert "variant" in wins_df.columns
    assert "formulation" in wins_df.columns
    assert set(wins_df["variant"].unique()) == {"V0", "V3"}
    assert set(wins_df["formulation"].unique()) == {"F1_L1"}
    v0_row = wins_df[wins_df["variant"] == "V0"].iloc[0]
    v3_row = wins_df[wins_df["variant"] == "V3"].iloc[0]
    assert v0_row["wins"] == 1 and v0_row["losses"] == 1
    assert v3_row["wins"] == 2 and v3_row["losses"] == 0
