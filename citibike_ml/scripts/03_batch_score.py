"""Score the latest days of the feature table with the @champion model and append to the predictions table.

The label (actual trip duration) is already known for past trips, so the predictions table can be
monitored for both drift and accuracy.
"""

import argparse
import logging

import mlflow
from mlflow import MlflowClient
from pyspark.sql import SparkSession

from dab_project.ml.config import MLConfig
from dab_project.ml.features import latest_days, load_features
from dab_project.ml.monitoring import append_predictions, score
from dab_project.ml.registry import CHAMPION, get_alias_version, model_uri

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("batch_score")

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--env", required=True)
parser.add_argument("--catalog", default=None)
parser.add_argument("--days", type=int, default=1, help="Score the last N days in the feature table")
args = parser.parse_args()

cfg = MLConfig.from_yaml(args.config, args.env, args.catalog)
spark = SparkSession.builder.getOrCreate()
mlflow.set_registry_uri("databricks-uc")

version = get_alias_version(MlflowClient(), cfg.model_fqn, CHAMPION)
if version is None:
    raise RuntimeError(f"{cfg.model_fqn} has no @{CHAMPION} version to score with; run the training task first")

to_score = latest_days(load_features(spark, cfg), cfg.date_col, args.days)
scored = score(spark, to_score, cfg, model_uri(cfg.model_fqn, CHAMPION), version)
append_predictions(spark, scored, cfg.predictions_table_fqn)
logger.info("Appended predictions from %s v%s to %s", cfg.model_fqn, version, cfg.predictions_table_fqn)
