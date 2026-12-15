"""MLflow tracking and Unity Catalog model registry helpers.

The caller sets the tracking and registry URIs (``databricks`` / ``databricks-uc`` in jobs,
a local store in tests). Models are promoted with aliases (``@champion``), not stages.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.data.dataset import Dataset
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

logger = logging.getLogger(__name__)

CHAMPION = "champion"


def widen_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Integer columns as int64 and float columns as float64.

    Spark ``int`` columns arrive in pandas as int32, but scoring through a Spark UDF and JSON
    requests to a serving endpoint send int64. MLflow accepts int32 input for an int64 signature,
    not the other way round, so the signature is always built from the widened types.
    """
    widened = {c: "int64" for c in df.select_dtypes("integer").columns}
    widened |= {c: "float64" for c in df.select_dtypes("floating").columns}
    return df.astype(widened)


def log_and_register(
    model,
    X_sample: pd.DataFrame,
    metrics: dict[str, float],
    params: dict,
    registered_model_name: str,
    tags: dict[str, str] | None = None,
    run_name: str = "train",
    datasets: Sequence[tuple[Dataset, str]] = (),
) -> tuple[str, str]:
    """Log params, metrics, input datasets and the sklearn model in one run, and register it.

    ``datasets`` are ``(dataset, context)`` pairs, e.g. from ``features.training_datasets``; they
    record which data the model was trained and tested on. Returns (run_id, version).
    """
    sample = widen_numeric(X_sample.head(5))
    with mlflow.start_run(run_name=run_name, tags=tags or {}) as run:
        for dataset, context in datasets:
            mlflow.log_input(dataset, context=context)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample,
            registered_model_name=registered_model_name,
        )
    return run.info.run_id, str(info.registered_model_version)


def get_alias_version(client: MlflowClient, model_name: str, alias: str = CHAMPION) -> str | None:
    """Version behind an alias, or None if the model or alias does not exist yet (first run)."""
    try:
        return str(client.get_model_version_by_alias(model_name, alias).version)
    except MlflowException as e:
        logger.info("No '%s' alias on %s yet: %s", alias, model_name, e)
        return None


def set_alias(client: MlflowClient, model_name: str, version: str, alias: str = CHAMPION) -> None:
    client.set_registered_model_alias(model_name, alias, version)


def model_uri(model_name: str, alias: str = CHAMPION) -> str:
    return f"models:/{model_name}@{alias}"
