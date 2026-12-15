"""Read the feature table and split it for training."""

from __future__ import annotations

import mlflow
from mlflow.data.spark_dataset import SparkDataset
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from dab_project.ml.config import MLConfig


def load_features(spark: SparkSession, cfg: MLConfig) -> DataFrame:
    """Feature table (built by dbt) with only the columns the model needs, and no missing values."""
    cols = [cfg.id_col, cfg.date_col, *cfg.features, cfg.target]
    return spark.table(cfg.feature_table_fqn).select(*cols).dropna(subset=[*cfg.features, cfg.target])


def split_by_date(df: DataFrame, date_col: str, test_days: int) -> tuple[DataFrame, DataFrame]:
    """Time-based split: the last ``test_days`` days are the test set, everything before is training.

    A time split mimics production (train on the past, predict the future) and avoids leaking
    information from later days into training.
    """
    if test_days < 1:
        raise ValueError("test_days must be at least 1")
    max_date = df.agg(F.max(date_col)).first()[0]
    if max_date is None:
        raise ValueError("Cannot split an empty DataFrame")
    cutoff = F.date_sub(F.lit(max_date), test_days)
    return df.filter(F.col(date_col) <= cutoff), df.filter(F.col(date_col) > cutoff)


def latest_days(df: DataFrame, date_col: str, days: int) -> DataFrame:
    """Rows from the last ``days`` days present in ``df`` (used for batch scoring)."""
    max_date = df.agg(F.max(date_col)).first()[0]
    return df.filter(F.col(date_col) > F.date_sub(F.lit(max_date), days))


def training_datasets(train_df: DataFrame, test_df: DataFrame, cfg: MLConfig) -> list[tuple[SparkDataset, str]]:
    """MLflow datasets for the train and test splits, as ``(dataset, context)`` pairs for ``mlflow.log_input``.

    Both point at the feature table, so the run (and the model version registered from it) shows
    table lineage in Unity Catalog. MLflow does not record the table's Delta version on serverless
    (its lookup fails over Spark Connect). The digest fingerprints each split, so two runs can be
    checked for the same data.
    """
    return [
        (mlflow.data.from_spark(df, table_name=cfg.feature_table_fqn, name=f"{cfg.feature_table}_{split}"), context)
        for df, split, context in ((train_df, "train", "training"), (test_df, "test", "testing"))
    ]
