"""Batch scoring and model monitoring (Lakehouse Monitoring, inference-log profile)."""

from __future__ import annotations

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.catalog import MonitorInferenceLog, MonitorInferenceLogProblemType
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dab_project.ml.config import MLConfig

PREDICTION_COL = "prediction"
MODEL_VERSION_COL = "model_version"
TIMESTAMP_COL = "scored_at"


def score(spark: SparkSession, df: DataFrame, cfg: MLConfig, model_uri: str, model_version: str) -> DataFrame:
    """Add predictions from a registered model, plus the model version and scoring time for monitoring."""
    predict = mlflow.pyfunc.spark_udf(spark, model_uri=model_uri, env_manager="local", result_type="double")
    return df.select(
        cfg.id_col,
        cfg.date_col,
        *cfg.features,
        cfg.target,
        predict(F.struct(*cfg.features)).alias(PREDICTION_COL),
        F.lit(str(model_version)).alias(MODEL_VERSION_COL),
        F.current_timestamp().alias(TIMESTAMP_COL),
    )


def append_predictions(spark: SparkSession, scored: DataFrame, table_fqn: str) -> None:
    """Append to the predictions table, with change data feed on (Lakehouse Monitoring reads it incrementally)."""
    scored.write.mode("append").saveAsTable(table_fqn)
    spark.sql(f"ALTER TABLE {table_fqn} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")


def inference_log(cfg: MLConfig) -> MonitorInferenceLog:
    return MonitorInferenceLog(
        problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_REGRESSION,
        timestamp_col=TIMESTAMP_COL,
        granularities=["1 day"],
        prediction_col=PREDICTION_COL,
        model_id_col=MODEL_VERSION_COL,
        label_col=cfg.target,
    )


def ensure_monitor_and_refresh(w: WorkspaceClient, cfg: MLConfig, assets_dir: str) -> str:
    """Create the monitor on the predictions table if needed, otherwise refresh it. Returns what was done.

    Creating a monitor starts its first refresh, so a refresh is only requested for an existing monitor.
    Metrics land in ``<catalog>.<schema>.<predictions_table>_profile_metrics`` / ``_drift_metrics``.
    """
    table = cfg.predictions_table_fqn
    try:
        w.quality_monitors.get(table)
    except NotFound:
        w.quality_monitors.create(
            table_name=table,
            output_schema_name=f"{cfg.catalog}.{cfg.schema}",
            assets_dir=assets_dir,
            inference_log=inference_log(cfg),
        )
        return "created"
    w.quality_monitors.run_refresh(table_name=table)
    return "refreshed"
