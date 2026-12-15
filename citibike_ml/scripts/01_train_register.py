"""Train the model, register it in Unity Catalog, and promote it to @champion if it beats the current one.

Sets the task value ``model_updated`` (1/0) that the job's condition task reads before deploying.
"""

import argparse
import logging

import mlflow
from mlflow import MlflowClient
from pyspark.sql import SparkSession

from dab_project.ml.config import MLConfig
from dab_project.ml.features import load_features, split_by_date, training_datasets
from dab_project.ml.model import build_pipeline, evaluate, is_improvement
from dab_project.ml.registry import CHAMPION, get_alias_version, log_and_register, model_uri, set_alias

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("train_register")

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--env", required=True)
parser.add_argument("--catalog", default=None)
parser.add_argument("--git_sha", default="local")
parser.add_argument("--branch", default="local")
parser.add_argument("--job_run_id", default="local")
args = parser.parse_args()

cfg = MLConfig.from_yaml(args.config, args.env, args.catalog)
spark = SparkSession.builder.getOrCreate()

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(cfg.experiment_name)

train_df, test_df = split_by_date(load_features(spark, cfg), cfg.date_col, cfg.test_days)
train, test = train_df.toPandas(), test_df.toPandas()
X_train, y_train = train[cfg.features], train[cfg.target]
X_test, y_test = test[cfg.features], test[cfg.target]
logger.info("Train rows: %s, test rows: %s", len(train), len(test))

pipeline = build_pipeline(cfg.num_features, cfg.cat_features, cfg.parameters).fit(X_train, y_train)
metrics = evaluate(pipeline, X_test, y_test)
logger.info("New model metrics: %s", metrics)

# Score the current champion on the same test set, so the comparison is fair.
client = MlflowClient()
champion_version = get_alias_version(client, cfg.model_fqn, CHAMPION)
champion_metric = None
if champion_version:
    champion = mlflow.pyfunc.load_model(model_uri(cfg.model_fqn, CHAMPION))
    champion_metric = evaluate(champion, X_test, y_test)[cfg.metric]
    logger.info("Champion v%s %s: %s", champion_version, cfg.metric, champion_metric)

tags = {"git_sha": args.git_sha, "branch": args.branch, "job_run_id": args.job_run_id, "env": cfg.env}
# Lineage: the run records the feature table for the train and test splits (no Delta version on serverless).
datasets = training_datasets(train_df, test_df, cfg)
_, version = log_and_register(pipeline, X_train, metrics, cfg.parameters, cfg.model_fqn, tags, datasets=datasets)
logger.info("Registered %s version %s", cfg.model_fqn, version)

updated = is_improvement(metrics[cfg.metric], champion_metric, cfg.higher_is_better)
if updated:
    set_alias(client, cfg.model_fqn, version, CHAMPION)
    logger.info("Version %s is the new @%s", version, CHAMPION)
else:
    logger.info("Version %s did not beat the champion; @%s unchanged", version, CHAMPION)

from databricks.sdk.runtime import dbutils  # only available on Databricks

dbutils.jobs.taskValues.set(key="model_updated", value=1 if updated else 0)
dbutils.jobs.taskValues.set(key="model_version", value=version)
