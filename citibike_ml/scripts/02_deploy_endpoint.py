"""Serve the @champion model version on the target's Model Serving endpoint (create or update).

After deploying, a smoke test sends a few real feature rows to the endpoint; the task fails if
the endpoint does not return one finite prediction per row.
"""

import argparse
import logging

import mlflow
from databricks.sdk import WorkspaceClient
from mlflow import MlflowClient
from pyspark.sql import SparkSession

from dab_project.ml.config import MLConfig
from dab_project.ml.registry import CHAMPION, get_alias_version, widen_numeric
from dab_project.ml.serving import deploy_model_endpoint, smoke_test_endpoint, to_records

SMOKE_TEST_ROWS = 5

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("deploy_endpoint")

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--env", required=True)
parser.add_argument("--catalog", default=None)
args = parser.parse_args()

cfg = MLConfig.from_yaml(args.config, args.env, args.catalog)
mlflow.set_registry_uri("databricks-uc")

version = get_alias_version(MlflowClient(), cfg.model_fqn, CHAMPION)
if version is None:
    raise RuntimeError(f"{cfg.model_fqn} has no @{CHAMPION} version to deploy; run the training task first")

w = WorkspaceClient()
action = deploy_model_endpoint(
    w,
    endpoint_name=cfg.endpoint_name,
    model_fqn=cfg.model_fqn,
    version=version,
    inference_catalog=cfg.catalog,
    inference_schema=cfg.schema,
    workload_size=cfg.serving.get("workload_size", "Small"),
    scale_to_zero=cfg.serving.get("scale_to_zero", True),
)
logger.info("Endpoint %s %s with %s version %s", cfg.endpoint_name, action, cfg.model_fqn, version)

# Smoke test with real rows, typed like the model signature (int64/float64, see registry.widen_numeric).
spark = SparkSession.builder.getOrCreate()
sample = spark.table(cfg.feature_table_fqn).select(*cfg.features).dropna().limit(SMOKE_TEST_ROWS).toPandas()
predictions = smoke_test_endpoint(w, cfg.endpoint_name, to_records(widen_numeric(sample)))
logger.info("Smoke test passed: %s predictions from %s, e.g. %s", len(predictions), cfg.endpoint_name, predictions[:3])
