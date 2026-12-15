"""Model definition, evaluation and the champion/challenger decision.

Plain scikit-learn, so it trains and tests anywhere (local, CI, Databricks) and logs as a
standard MLflow sklearn model that Model Serving can host without custom code.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_pipeline(num_features: list[str], cat_features: list[str], parameters: dict | None = None) -> Pipeline:
    """One-hot encode categorical columns (rare and unseen values grouped), pass numeric ones through."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
                cat_features,
            ),
            ("num", "passthrough", num_features),
        ]
    )
    regressor = HistGradientBoostingRegressor(random_state=42, **(parameters or {}))
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Regression metrics. ``model`` is anything with ``predict`` (a Pipeline or an MLflow pyfunc model)."""
    predictions = model.predict(X)
    return {
        "rmse": float(root_mean_squared_error(y, predictions)),
        "mae": float(mean_absolute_error(y, predictions)),
        "r2": float(r2_score(y, predictions)),
    }


def is_improvement(new: float, current: float | None, higher_is_better: bool = False, min_delta: float = 0.0) -> bool:
    """True if the new model should replace the current champion (or there is no champion yet)."""
    if current is None:
        return True
    return new > current + min_delta if higher_is_better else new < current - min_delta
