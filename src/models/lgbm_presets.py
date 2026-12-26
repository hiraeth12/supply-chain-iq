"""Fixed LightGBM hyperparameter presets for closing experiments (Notebook 11).

``P_DEFAULT`` matches the exact LightGBM configuration used in Notebook 10
(defaults from ``src/models/baselines.py`` combined with
``LGBM_SUBSAMPLE_PARAMS``). No hyperparameter search or early stopping is
performed here.
"""

from __future__ import annotations

LGBM_SUBSAMPLE_PARAMS: dict[str, object] = {
    "bagging_fraction": 0.8,
    "feature_fraction": 0.8,
    "bagging_freq": 1,
}

LGBM_BASE_PARAMS: dict[str, object] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    **LGBM_SUBSAMPLE_PARAMS,
}

LGBM_PRESETS: dict[str, dict[str, object]] = {
    "P_DEFAULT": dict(LGBM_BASE_PARAMS),
    "P_MODERATE": {
        **LGBM_BASE_PARAMS,
        "num_leaves": 15,
        "min_child_samples": 100,
    },
    "P_STRONG": {
        **LGBM_BASE_PARAMS,
        "num_leaves": 7,
        "min_child_samples": 300,
    },
}


def get_lgbm_preset_params(preset_name: str) -> dict[str, object]:
    """Return a copy of the LightGBM parameter dictionary for ``preset_name``.

    Parameters
    ----------
    preset_name:
        One of ``"P_DEFAULT"``, ``"P_MODERATE"``, or ``"P_STRONG"``.

    Returns
    -------
    dict[str, object]
        Copy of the preset parameter mapping ready to pass as
        ``lgbm_extra_params`` into ``build_regression_models`` or
        ``build_classification_models``.

    Raises
    ------
    ValueError
        If ``preset_name`` is not a registered preset.
    """
    if preset_name not in LGBM_PRESETS:
        raise ValueError(
            f"Unknown LightGBM preset {preset_name!r}. "
            f"Available presets: {sorted(LGBM_PRESETS)}."
        )
    return dict(LGBM_PRESETS[preset_name])
