import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from dab_project.ml.model import build_pipeline
from dab_project.ml.registry import get_alias_version, log_and_register, model_uri, set_alias


@pytest.fixture
def local_mlflow(tmp_path):
    """Local tracking + registry store, so no workspace is needed."""
    uri = (tmp_path / "mlruns").as_uri()  # file store: works with mlflow-skinny (no SQLAlchemy)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.set_experiment("test")
    yield MlflowClient(tracking_uri=uri, registry_uri=uri)
    mlflow.set_tracking_uri(None)
    mlflow.set_registry_uri(None)


def test_register_promote_and_load(local_mlflow):
    X = pd.DataFrame({"distance_km": np.linspace(0, 5, 50), "start_station_name": ["A", "B"] * 25})
    y = 4 * X["distance_km"]
    model = build_pipeline(["distance_km"], ["start_station_name"], {"max_iter": 20}).fit(X, y)

    assert get_alias_version(local_mlflow, "trip_duration_model") is None  # nothing registered yet

    datasets = [(mlflow.data.from_pandas(X.assign(y=y), name="trip_features_train"), "training")]
    run_id, version = log_and_register(
        model, X, {"rmse": 0.1}, {"max_iter": 20}, "trip_duration_model", {"git_sha": "abc"}, datasets=datasets
    )
    assert version == "1"
    run = local_mlflow.get_run(run_id)
    assert run.data.tags["git_sha"] == "abc"
    [logged] = run.inputs.dataset_inputs
    assert logged.dataset.name == "trip_features_train"
    assert [t.value for t in logged.tags if t.key == "mlflow.data.context"] == ["training"]

    set_alias(local_mlflow, "trip_duration_model", version)
    assert get_alias_version(local_mlflow, "trip_duration_model") == "1"

    loaded = mlflow.pyfunc.load_model(model_uri("trip_duration_model"))
    assert loaded.predict(X.head(3)).shape == (3,)


def test_score_with_registered_model_in_spark(spark, local_mlflow):
    """Batch scoring path: the @champion model runs as a Spark UDF and adds monitoring columns."""
    from pathlib import Path

    from dab_project.ml.config import MLConfig
    from dab_project.ml.monitoring import score

    cfg = MLConfig.from_yaml(Path(__file__).resolve().parents[1] / "citibike_ml" / "ml_config.yml", "dev")
    rng = np.random.default_rng(1)
    n = 60
    pdf = pd.DataFrame(
        {
            "ride_id": [f"r{i}" for i in range(n)],
            "trip_start_date": pd.to_datetime("2025-03-10").date(),
            "distance_km": rng.uniform(0, 5, n),
            "start_hour": rng.integers(0, 24, n).astype("int32"),
            "start_day_of_week": np.full(n, 2, dtype="int32"),
            "is_weekend": np.zeros(n, dtype="int32"),
            "start_station_name": rng.choice(["A", "B"], n),
            "end_station_name": rng.choice(["C", "D"], n),
            "rideable_type": "classic_bike",
            "member_casual": "member",
        }
    )
    pdf["trip_duration_mins"] = 4 * pdf["distance_km"] + 2
    model = build_pipeline(cfg.num_features, cfg.cat_features, {"max_iter": 20})
    model.fit(pdf[cfg.features], pdf[cfg.target])
    _, version = log_and_register(model, pdf[cfg.features], {}, {}, "m")
    set_alias(local_mlflow, "m", version)

    scored = score(spark, spark.createDataFrame(pdf), cfg, model_uri("m"), version).toPandas()
    assert len(scored) == n
    assert {"prediction", "model_version", "scored_at", cfg.target}.issubset(scored.columns)
    assert (scored["model_version"] == "1").all()
    np.testing.assert_allclose(scored["prediction"], model.predict(pdf[cfg.features]), rtol=1e-6)


def test_widen_numeric():
    from dab_project.ml.registry import widen_numeric

    df = pd.DataFrame({"i": np.array([1], dtype="int32"), "f": np.array([1.0], dtype="float32"), "s": ["a"]})
    assert widen_numeric(df).dtypes.astype(str).to_dict() == {"i": "int64", "f": "float64", "s": "object"}
