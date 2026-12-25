"""Feature type inference and leak-free preprocessing pipeline builders."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features per column using quantiles fit strictly on training data."""

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99) -> None:
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: np.ndarray | pd.DataFrame, y: object = None) -> "QuantileClipper":
        if not (0.0 <= self.lower_quantile < self.upper_quantile <= 1.0):
            raise ValueError(
                f"Expected 0 <= lower_quantile < upper_quantile <= 1, got "
                f"({self.lower_quantile}, {self.upper_quantile})."
            )
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D array, got shape {arr.shape}.")
        self.lower_ = np.nanquantile(arr, self.lower_quantile, axis=0)
        self.upper_ = np.nanquantile(arr, self.upper_quantile, axis=0)
        return self

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return np.clip(arr, self.lower_, self.upper_)


def infer_feature_columns(
    df: pd.DataFrame,
    exclude_cols: Sequence[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Infer numeric and categorical feature columns from DataFrame dtypes.

    Parameters
    ----------
    df:
        Input DataFrame containing feature columns (and optionally ID/target/flag
        columns listed in ``exclude_cols``).
    exclude_cols:
        Column names to exclude from both returned lists.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(numeric_cols, categorical_cols)`` preserving the original column order.

    Raises
    ------
    ValueError
        If the resulting feature set is empty.
    """
    excluded = set(exclude_cols or ())
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        if col in excluded:
            continue
        dtype = df[col].dtype
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    if not numeric_cols and not categorical_cols:
        raise ValueError("No feature columns remain after applying exclude_cols.")

    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: Sequence[str],
    categorical_cols: Sequence[str],
    scale_numeric: bool = False,
    sparse_output: bool = False,
    clip_quantiles: tuple[float, float] | None = None,
) -> ColumnTransformer:
    """Build a scikit-learn ``ColumnTransformer`` to be fit on training data only.

    - Numeric features: median imputation, optional ``QuantileClipper`` (when
      ``clip_quantiles`` is supplied), optional ``StandardScaler``.
    - Categorical features: constant ``"unknown"`` imputation and
      ``OneHotEncoder(handle_unknown="ignore")`` so unseen validation categories
      do not raise errors.

    Parameters
    ----------
    numeric_cols:
        List of numeric column names.
    categorical_cols:
        List of categorical column names.
    scale_numeric:
        If ``True``, apply ``StandardScaler`` after median imputation (recommended
        for linear models such as Ridge and Logistic Regression).
    sparse_output:
        Passed to ``OneHotEncoder(sparse_output=...)``. Defaults to ``False``.
    clip_quantiles:
        Optional ``(lower_q, upper_q)`` quantiles for ``QuantileClipper`` fit
        strictly on training data. Defaults to ``None`` (exact prior behavior,
        no clipping).

    Returns
    -------
    ColumnTransformer
        Unfitted column transformer ready to be placed inside an sklearn ``Pipeline``.

    Raises
    ------
    ValueError
        If both ``numeric_cols`` and ``categorical_cols`` are empty or overlap.
    """
    num_list = list(numeric_cols)
    cat_list = list(categorical_cols)

    if not num_list and not cat_list:
        raise ValueError("At least one numeric or categorical column must be provided.")

    overlap = set(num_list) & set(cat_list)
    if overlap:
        raise ValueError(
            f"Columns cannot be both numeric and categorical: {sorted(overlap)}"
        )

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if num_list:
        num_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="median")),
        ]
        if clip_quantiles is not None:
            q_low, q_high = clip_quantiles
            num_steps.append(
                ("clipper", QuantileClipper(lower_quantile=q_low, upper_quantile=q_high))
            )
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps=num_steps), num_list))

    if cat_list:
        cat_steps: list[tuple[str, object]] = [
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=sparse_output,
                    dtype=np.float64,
                ),
            ),
        ]
        transformers.append(("cat", Pipeline(steps=cat_steps), cat_list))

    return ColumnTransformer(transformers=transformers, remainder="drop")
