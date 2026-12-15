# Databricks notebook source
# MAGIC %md
# MAGIC # Trip duration model: interactive development
# MAGIC
# MAGIC Explore the features and try model changes with the same framework code the job uses
# MAGIC (`src/dab_project/ml`). When a change works here, move it into the package and
# MAGIC `citibike_ml/ml_config.yml`; the job `citibike_ml_training` then trains, registers and serves it.
# MAGIC
# MAGIC Runs in the workspace (serverless) or locally in VS Code with Databricks Connect (`.venv_dbc`).
# MAGIC It only logs runs to MLflow; it never registers a model or moves `@champion`.

# COMMAND ----------

import os
import sys
from pathlib import Path

# Make <repo>/src importable when running from the workspace (no wheel installed).
try:
    repo_root = Path(__file__).resolve().parents[2]  # local (VS Code / Databricks Connect)
except NameError:
    repo_root = Path(os.getcwd()).parents[1]  # workspace notebook: cwd is citibike_ml/notebooks
sys.path.append(str(repo_root / "src"))

from dab_project.ml.config import MLConfig

ENV = "dev"
cfg = MLConfig.from_yaml(repo_root / "citibike_ml" / "ml_config.yml", ENV)
cfg.feature_table_fqn, cfg.model_fqn, cfg.experiment_name

# COMMAND ----------

# MAGIC %md
# MAGIC ## Explore the features

# COMMAND ----------

try:
    spark
except NameError:
    from databricks.connect import DatabricksSession

    spark = DatabricksSession.builder.serverless().getOrCreate()

from dab_project.ml.features import load_features, split_by_date

features = load_features(spark, cfg)
display(features.limit(10))  # noqa: F821
display(features.select(*cfg.num_features, cfg.target).summary())  # noqa: F821

# COMMAND ----------

# MAGIC %md
# MAGIC ## Train and evaluate (logged to MLflow, not registered)

# COMMAND ----------

import mlflow

from dab_project.ml.model import build_pipeline, evaluate

mlflow.set_tracking_uri("databricks")
mlflow.set_experiment(cfg.experiment_name)

train_df, test_df = split_by_date(features, cfg.date_col, cfg.test_days)
train, test = train_df.toPandas(), test_df.toPandas()

params = {**cfg.parameters}  # try changes here, e.g. {"learning_rate": 0.1}
with mlflow.start_run(run_name="notebook-experiment", tags={"source": "ml_development notebook"}):
    pipeline = build_pipeline(cfg.num_features, cfg.cat_features, params).fit(train[cfg.features], train[cfg.target])
    metrics = evaluate(pipeline, test[cfg.features], test[cfg.target])
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
metrics

# COMMAND ----------

# MAGIC %md
# MAGIC ## Compare with the current champion

# COMMAND ----------

from mlflow import MlflowClient

from dab_project.ml.registry import get_alias_version, model_uri

mlflow.set_registry_uri("databricks-uc")
champion_version = get_alias_version(MlflowClient(), cfg.model_fqn)
if champion_version:
    champion = mlflow.pyfunc.load_model(model_uri(cfg.model_fqn))
    print(f"Champion v{champion_version}:", evaluate(champion, test[cfg.features], test[cfg.target]))
else:
    print("No champion yet: run the job `citibike_ml_training` once.")
