"""Baseline model pipeline factories for Task A (regression) and Task B (classification)."""

from __future__ import annotations

from typing import Sequence

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from src.models.preprocessing import build_preprocessor


def build_regression_models(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    random_state: int = 42,
    use_gpu: bool = False,
    lgbm_extra_params: dict[str, object] | None = None,
) -> dict[str, Pipeline]:
    """Construct unfitted baseline regression pipelines for Task A.

    Models included:
    - ``dummy_median``: predicts the training median.
    - ``ridge``: ``Ridge`` with standardized numeric features.
    - ``lightgbm``: untuned ``LGBMRegressor`` baseline.

    Parameters
    ----------
    numeric_cols:
        Numeric feature column names.
    categorical_cols:
        Categorical feature column names.
    random_state:
        Global random seed for reproducibility.
    use_gpu:
        If ``True``, set LightGBM ``device="gpu"`` (requires GPU runtime and
        GPU-enabled LightGBM build). Defaults to ``False`` (CPU).
    lgbm_extra_params:
        Optional dictionary of extra keyword arguments merged into the
        ``LGBMRegressor`` parameters (e.g., ``objective``, ``bagging_fraction``,
        ``feature_fraction``, ``bagging_freq``). Defaults to ``None``, which
        reproduces the exact baseline configuration.

    Returns
    -------
    dict[str, Pipeline]
        Mapping from model name to unfitted sklearn ``Pipeline``.
    """
    lgbm_params: dict[str, object] = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }
    if use_gpu:
        lgbm_params["device"] = "gpu"
    if lgbm_extra_params:
        lgbm_params.update(lgbm_extra_params)

    return {
        "dummy_median": Pipeline(
            steps=[
                ("model", DummyRegressor(strategy="median")),
            ]
        ),
        "ridge": Pipeline(
            steps=[
                (
                    "preprocess",
                    build_preprocessor(
                        numeric_cols=numeric_cols,
                        categorical_cols=categorical_cols,
                        scale_numeric=True,
                    ),
                ),
                ("model", Ridge(alpha=1.0, random_state=random_state)),
            ]
        ),
        "lightgbm": Pipeline(
            steps=[
                (
                    "preprocess",
                    build_preprocessor(
                        numeric_cols=numeric_cols,
                        categorical_cols=categorical_cols,
                        scale_numeric=False,
                    ),
                ),
                ("model", LGBMRegressor(**lgbm_params)),
            ]
        ),
    }


def build_classification_models(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    random_state: int = 42,
    use_gpu: bool = False,
    lgbm_extra_params: dict[str, object] | None = None,
    lr_clip_quantiles: tuple[float, float] | None = None,
) -> dict[str, Pipeline]:
    """Construct unfitted baseline classification pipelines for Task B.

    Models included:
    - ``dummy_prior``: outputs constant probability equal to training prevalence.
    - ``logistic_regression``: ``LogisticRegression(class_weight="balanced")``
      with standardized numeric features.
    - ``lightgbm``: untuned ``LGBMClassifier`` baseline.

    Parameters
    ----------
    numeric_cols:
        Numeric feature column names.
    categorical_cols:
        Categorical feature column names.
    random_state:
        Global random seed for reproducibility.
    use_gpu:
        If ``True``, set LightGBM ``device="gpu"`` (requires GPU runtime and
        GPU-enabled LightGBM build). Defaults to ``False`` (CPU).
    lgbm_extra_params:
        Optional dictionary of extra keyword arguments merged into the
        ``LGBMClassifier`` parameters (e.g., ``bagging_fraction``,
        ``feature_fraction``, ``bagging_freq``). Defaults to ``None``, which
        reproduces the exact baseline configuration.
    lr_clip_quantiles:
        Optional ``(low, high)`` quantile clipping bounds fit strictly on train
        numeric features before scaling for ``logistic_regression``. Defaults
        to ``None`` (exact previous behavior, no clipping).

    Returns
    -------
    dict[str, Pipeline]
        Mapping from model name to unfitted sklearn ``Pipeline``.
    """
    lgbm_params: dict[str, object] = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
    }
    if use_gpu:
        lgbm_params["device"] = "gpu"
    if lgbm_extra_params:
        lgbm_params.update(lgbm_extra_params)

    return {
        "dummy_prior": Pipeline(
            steps=[
                ("model", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                (
                    "preprocess",
                    build_preprocessor(
                        numeric_cols=numeric_cols,
                        categorical_cols=categorical_cols,
                        scale_numeric=True,
                        clip_quantiles=lr_clip_quantiles,
                    ),
                ),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "lightgbm": Pipeline(
            steps=[
                (
                    "preprocess",
                    build_preprocessor(
                        numeric_cols=numeric_cols,
                        categorical_cols=categorical_cols,
                        scale_numeric=False,
                    ),
                ),
                ("model", LGBMClassifier(**lgbm_params)),
            ]
        ),
    }
