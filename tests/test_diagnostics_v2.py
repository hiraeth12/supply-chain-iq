"""Unit tests for Notebook 10 supporting modules (written, NOT executed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.diagnostics_v2 import compute_decile_mae_bias, fit_decile_edges
from src.features.volume_normalization import compute_normalized_volume_features
from src.models.baselines import build_classification_models
from src.models.preprocessing import QuantileClipper, build_preprocessor


def _naive_normalized_volume(
    pool_df: pd.DataFrame,
    baseline_days: int = 90,
) -> pd.DataFrame:
    purch = pd.to_datetime(pool_df["order_purchase_timestamp"])
    prior_7d = pool_df["hist_orders_prior_7d"].to_numpy(dtype=float)
    backlog = pool_df["hist_backlog"].to_numpy(dtype=float)
    weeks = float(baseline_days) / 7.0

    rows = []
    for i in range(len(pool_df)):
        t = purch.iloc[i]
        mask = ((purch < t) & (purch > t - pd.Timedelta(days=baseline_days))).to_numpy()
        base_weekly = float(mask.sum()) / weeks
        rows.append(
            {
                "hist_orders_prior_7d_ratio": prior_7d[i] / base_weekly if base_weekly > 0 else np.nan,
                "hist_backlog_ratio": backlog[i] / base_weekly if base_weekly > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows, index=pd.Index(pool_df["order_id"].to_numpy(), name="order_id"))


def _make_volume_pool(n: int = 60, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2018-01-01 00:00:00")
    purch = [base + pd.Timedelta(hours=int(h)) for h in rng.integers(0, 24 * 120, size=n)]
    return pd.DataFrame(
        {
            "order_id": [f"ord_{i:04d}" for i in range(n)],
            "order_purchase_timestamp": purch,
            "hist_orders_prior_7d": rng.integers(0, 20, size=n),
            "hist_backlog": rng.integers(0, 30, size=n),
            "delivery_duration_days": rng.uniform(1.0, 20.0, size=n),
            "is_late": rng.integers(0, 2, size=n),
            "split": ["train" if i < int(n * 0.7) else "val" for i in range(n)],
        }
    )


def test_normalized_volume_matches_naive() -> None:
    pool = _make_volume_pool(n=70, seed=19)
    vec = compute_normalized_volume_features(pool, baseline_days=90)
    naive = _naive_normalized_volume(pool, baseline_days=90)
    pd.testing.assert_frame_equal(vec, naive, atol=1e-12, rtol=1e-12)


def test_normalized_volume_strict_purchase_time() -> None:
    t = pd.Timestamp("2018-03-01 12:00:00")
    pool = pd.DataFrame(
        {
            "order_id": ["before", "exact_t", "after_t"],
            "order_purchase_timestamp": [t - pd.Timedelta(seconds=1), t, t + pd.Timedelta(days=1)],
            "hist_orders_prior_7d": [0, 7, 7],
            "hist_backlog": [0, 7, 7],
            "split": ["train", "val", "val"],
        }
    )
    out = compute_normalized_volume_features(pool, baseline_days=7)
    # baseline_days=7 -> weeks=1.0; for exact_t only 'before' counts (baseline=1.0)
    assert np.isnan(out.loc["before", "hist_orders_prior_7d_ratio"])
    assert out.loc["exact_t", "hist_orders_prior_7d_ratio"] == pytest.approx(7.0)
    assert out.loc["exact_t", "hist_backlog_ratio"] == pytest.approx(7.0)


def test_normalized_volume_ignores_outcomes() -> None:
    pool_a = _make_volume_pool(n=40, seed=3)
    pool_b = pool_a.copy()
    pool_b["delivery_duration_days"] = 999.0
    pool_b["is_late"] = 1 - pool_b["is_late"]
    pd.testing.assert_frame_equal(
        compute_normalized_volume_features(pool_a, baseline_days=90),
        compute_normalized_volume_features(pool_b, baseline_days=90),
    )


def test_normalized_volume_rejects_test_ids() -> None:
    pool = _make_volume_pool(n=20, seed=5)
    with pytest.raises(ValueError, match="Test set leakage"):
        compute_normalized_volume_features(pool, test_order_ids={"ord_0002"})

    bad_split = pool.copy()
    bad_split.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="Disallowed split"):
        compute_normalized_volume_features(bad_split)


def test_quantile_clipper_fits_on_train_only() -> None:
    X_train = np.arange(0, 101, dtype=float).reshape(-1, 1)
    X_val = np.array([[-1000.0], [50.0], [10000.0]])
    clipper = QuantileClipper(0.01, 0.99).fit(X_train)
    assert clipper.lower_[0] == pytest.approx(1.0)
    assert clipper.upper_[0] == pytest.approx(99.0)
    clipped = clipper.transform(X_val)
    assert clipped[0, 0] == pytest.approx(1.0)
    assert clipped[1, 0] == pytest.approx(50.0)
    assert clipped[2, 0] == pytest.approx(99.0)


def test_decile_mae_bias_summary_small_example() -> None:
    y_train = np.array([1.0, 2.0, 3.0, 4.0])
    edges = fit_decile_edges(y_train, n_bins=2)  # [1.0, 2.5, 4.0]
    y_true = np.array([1.0, 2.0, 5.0, 6.0])
    y_pred = np.array([2.0, 1.0, 4.0, 8.0])
    # bin 0 (<=2.5): errors [+1, -1] -> mae=1.0, bias=0.0
    # bin 1 (>2.5):  errors [-1, +2] -> mae=1.5, bias=+0.5
    out = compute_decile_mae_bias(y_true, y_pred, edges)
    assert len(out) == 2
    assert out.iloc[0]["mae"] == pytest.approx(1.0)
    assert out.iloc[0]["bias"] == pytest.approx(0.0)
    assert out.iloc[1]["mae"] == pytest.approx(1.5)
    assert out.iloc[1]["bias"] == pytest.approx(0.5)


def test_default_preprocessing_backward_compatible() -> None:
    pre_default = build_preprocessor(["a"], ["b"], scale_numeric=True)
    num_steps = [name for name, _ in pre_default.transformers[0][1].steps]
    assert num_steps == ["imputer", "scaler"]

    pre_clipped = build_preprocessor(["a"], ["b"], scale_numeric=True, clip_quantiles=(0.01, 0.99))
    num_steps_clip = [name for name, _ in pre_clipped.transformers[0][1].steps]
    assert num_steps_clip == ["imputer", "clipper", "scaler"]

    clf_default = build_classification_models(["a"], ["b"])["logistic_regression"]
    lr_steps = [name for name, _ in clf_default.named_steps["preprocess"].transformers[0][1].steps]
    assert lr_steps == ["imputer", "scaler"]
