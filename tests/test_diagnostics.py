"""Unit tests for src.evaluation.diagnostics and optional baseline params (NOT executed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.evaluation.diagnostics import (
    compute_estimate_bin_summary,
    compute_estimate_correlations,
    compute_monthly_estimate_diagnostics,
    compute_variant_win_counts,
    fit_predict_residual_target,
    fit_quantile_bins,
    precision_at_k,
)
from src.models.baselines import build_classification_models, build_regression_models


def test_precision_at_k_small_example() -> None:
    y_true = np.array([1, 0, 1, 0, 0, 0, 0, 1, 0, 0])
    y_score = np.array([0.95, 0.90, 0.85, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10])

    # Top 20% = 2 rows (scores 0.95 -> 1, 0.90 -> 0) -> precision = 0.5, recall = 1/3
    res = precision_at_k(y_true, y_score, k_frac=0.20)

    assert res["n_samples"] == 10.0
    assert res["n_top_k"] == 2.0
    assert res["n_positives_total"] == 3.0
    assert res["n_positives_in_top_k"] == 1.0
    assert res["prevalence"] == pytest.approx(0.3)
    assert res["precision_at_k"] == pytest.approx(0.5)
    assert res["recall_at_k"] == pytest.approx(1.0 / 3.0)
    assert res["lift_at_k"] == pytest.approx(0.5 / 0.3)


def test_precision_at_k_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="k_frac"):
        precision_at_k([0, 1], [0.2, 0.8], k_frac=0.0)
    with pytest.raises(ValueError, match="Shape mismatch"):
        precision_at_k([0, 1], [0.2], k_frac=0.5)
    with pytest.raises(ValueError, match="empty"):
        precision_at_k([], [], k_frac=0.5)


def test_quantile_bins_computed_from_train_only() -> None:
    train_est = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    edges = fit_quantile_bins(train_est, n_bins=2)
    assert np.allclose(edges, np.array([10.0, 30.0, 50.0]))

    val_df = pd.DataFrame(
        {
            "estimated_delivery_days": [5.0, 25.0, 35.0, 100.0],
            "is_late": [1, 0, 0, 1],
            "delivery_duration_days": [12.0, 20.0, 30.0, 110.0],
        }
    )
    summary = compute_estimate_bin_summary(val_df, bin_edges=edges)

    assert len(summary) == 2
    assert list(summary["n_orders"]) == [2, 2]
    assert list(summary["n_late"]) == [1, 1]
    assert summary["n_below_train_min"].iloc[0] == 1
    assert summary["n_above_train_max"].iloc[0] == 1

    # Mutating val extreme values must not change train-derived edges
    edges_again = fit_quantile_bins(train_est, n_bins=2)
    assert np.allclose(edges, edges_again)


def test_compute_monthly_estimate_diagnostics_ratio_and_small_flag() -> None:
    df = pd.DataFrame(
        {
            "order_purchase_timestamp": [
                "2018-01-05 10:00:00",
                "2018-01-10 10:00:00",
                "2018-02-01 10:00:00",
            ],
            "estimated_delivery_days": [10.0, 20.0, 0.0],
            "delivery_duration_days": [15.0, 10.0, 5.0],
            "is_late": [1, 0, 1],
            "split": ["train", "train", "val"],
        }
    )

    out = compute_monthly_estimate_diagnostics(df, min_month_orders=2)

    assert list(out["purchase_ym"]) == ["2018-01", "2018-02"]
    assert list(out["is_small_sample"]) == [False, True]
    assert out.loc[0, "ratio_mean"] == pytest.approx(1.0)
    assert out.loc[0, "ratio_median"] == pytest.approx(1.0)
    assert pd.isna(out.loc[1, "ratio_mean"])
    assert pd.isna(out.loc[1, "ratio_median"])


def test_compute_estimate_correlations_per_split() -> None:
    df = pd.DataFrame(
        {
            "split": ["train", "train", "train", "val", "val", "val"],
            "estimated_delivery_days": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            "delivery_duration_days": [2.0, 4.0, 6.0, 6.0, 4.0, 2.0],
        }
    )
    corr = compute_estimate_correlations(df, splits=["train", "val"])
    assert list(corr["split"]) == ["train", "val"]
    assert corr.loc[0, "pearson_r"] == pytest.approx(1.0)
    assert corr.loc[0, "spearman_rho"] == pytest.approx(1.0)
    assert corr.loc[1, "pearson_r"] == pytest.approx(-1.0)
    assert corr.loc[1, "spearman_rho"] == pytest.approx(-1.0)


def test_compute_variant_win_counts_both_directions() -> None:
    cv_df = pd.DataFrame(
        {
            "model": ["lgbm"] * 9,
            "variant": ["V0", "V0", "V0", "V3", "V3", "V3", "V4", "V4", "V4"],
            "fold": [1, 2, 3, 1, 2, 3, 1, 2, 3],
            "roc_auc": [0.60, 0.65, 0.70, 0.65, 0.65, 0.68, 0.62, 0.70, 0.75],
            "mae": [5.0, 5.0, 5.0, 4.8, 5.2, 4.5, 5.1, 5.0, 4.9],
        }
    )

    wins_auc = compute_variant_win_counts(
        cv_df,
        baseline_variant="V0",
        variants=("V3", "V4"),
        metric_col="roc_auc",
        higher_is_better=True,
    )
    v3_auc = wins_auc[wins_auc["variant"] == "V3"].iloc[0]
    v4_auc = wins_auc[wins_auc["variant"] == "V4"].iloc[0]
    assert (v3_auc["wins"], v3_auc["ties"], v3_auc["losses"]) == (1, 1, 1)
    assert (v4_auc["wins"], v4_auc["ties"], v4_auc["losses"]) == (3, 0, 0)

    wins_mae = compute_variant_win_counts(
        cv_df,
        baseline_variant="V0",
        variants=("V3", "V4"),
        metric_col="mae",
        higher_is_better=False,
    )
    v3_mae = wins_mae[wins_mae["variant"] == "V3"].iloc[0]
    assert (v3_mae["wins"], v3_mae["ties"], v3_mae["losses"]) == (2, 0, 1)


def test_fit_predict_residual_target_restores_original_scale() -> None:
    X_train = np.array([[0.0], [1.0], [2.0]])
    est_train = np.array([10.0, 12.0, 15.0])
    # Residuals are all -2.0
    y_train_duration = est_train - 2.0

    X_val = np.array([[3.0], [4.0]])
    est_val = np.array([20.0, 30.0])

    preds = fit_predict_residual_target(
        DummyRegressor(strategy="mean"),
        X_train=X_train,
        y_train_duration=y_train_duration,
        est_train=est_train,
        X_val=X_val,
        est_val=est_val,
    )
    assert np.allclose(preds, np.array([18.0, 28.0]))

    with pytest.raises(ValueError, match="NaN"):
        fit_predict_residual_target(
            DummyRegressor(strategy="mean"),
            X_train=X_train,
            y_train_duration=y_train_duration,
            est_train=est_train,
            X_val=X_val,
            est_val=np.array([20.0, np.nan]),
        )


def test_builders_backward_compatible_default_and_extra_params() -> None:
    num_cols = ["a", "b"]
    cat_cols = ["c"]

    reg_default = build_regression_models(num_cols, cat_cols, random_state=42)
    reg_none = build_regression_models(
        num_cols, cat_cols, random_state=42, lgbm_extra_params=None
    )
    assert (
        reg_default["lightgbm"].named_steps["model"].get_params()
        == reg_none["lightgbm"].named_steps["model"].get_params()
    )
    assert reg_default["lightgbm"].named_steps["model"].get_params()["n_estimators"] == 300
    assert reg_default["lightgbm"].named_steps["model"].get_params()["learning_rate"] == 0.05
    assert reg_default["lightgbm"].named_steps["model"].get_params()["num_leaves"] == 31

    reg_l1 = build_regression_models(
        num_cols,
        cat_cols,
        random_state=42,
        lgbm_extra_params={"objective": "regression_l1", "bagging_fraction": 0.8},
    )
    l1_params = reg_l1["lightgbm"].named_steps["model"].get_params()
    assert l1_params["objective"] == "regression_l1"
    assert l1_params["bagging_fraction"] == 0.8

    clf_default = build_classification_models(num_cols, cat_cols, random_state=42)
    clf_none = build_classification_models(
        num_cols, cat_cols, random_state=42, lgbm_extra_params=None
    )
    assert (
        clf_default["lightgbm"].named_steps["model"].get_params()
        == clf_none["lightgbm"].named_steps["model"].get_params()
    )

    clf_sub = build_classification_models(
        num_cols,
        cat_cols,
        random_state=42,
        lgbm_extra_params={
            "bagging_fraction": 0.8,
            "feature_fraction": 0.8,
            "bagging_freq": 1,
        },
    )
    sub_params = clf_sub["lightgbm"].named_steps["model"].get_params()
    assert sub_params["bagging_fraction"] == 0.8
    assert sub_params["feature_fraction"] == 0.8
    assert sub_params["bagging_freq"] == 1
