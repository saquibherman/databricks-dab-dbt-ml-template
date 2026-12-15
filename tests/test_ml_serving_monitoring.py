from pathlib import Path
from unittest.mock import MagicMock

import pytest
from databricks.sdk.errors import NotFound
from databricks.sdk.service.catalog import MonitorInferenceLogProblemType

from dab_project.ml.config import MLConfig
from dab_project.ml.monitoring import ensure_monitor_and_refresh
from dab_project.ml.serving import deploy_model_endpoint

CFG = MLConfig.from_yaml(Path(__file__).resolve().parents[1] / "citibike_ml" / "ml_config.yml", "dev")


def _deploy(w):
    return deploy_model_endpoint(w, "citibike-trip-duration-dev", CFG.model_fqn, "3", CFG.catalog, CFG.schema)


def test_new_endpoint_is_created_with_inference_table():
    w = MagicMock()
    w.serving_endpoints.get.side_effect = NotFound("missing")
    assert _deploy(w) == "created"
    kwargs = w.serving_endpoints.create_and_wait.call_args.kwargs
    assert kwargs["config"].name == "citibike-trip-duration-dev"  # required by the SDK on serverless
    entity = kwargs["config"].served_entities[0]
    assert (entity.entity_name, entity.entity_version) == ("citibike_dev.ml.trip_duration_model", "3")
    table = kwargs["ai_gateway"].inference_table_config
    assert (table.catalog_name, table.schema_name, table.table_name_prefix) == (
        "citibike_dev",
        "ml",
        "citibike_trip_duration_dev",
    )


def test_existing_endpoint_is_updated():
    w = MagicMock()
    assert _deploy(w) == "updated"
    w.serving_endpoints.create_and_wait.assert_not_called()
    assert w.serving_endpoints.update_config_and_wait.call_args.kwargs["served_entities"][0].entity_version == "3"


def test_monitor_created_on_first_run():
    w = MagicMock()
    w.quality_monitors.get.side_effect = NotFound("missing")
    assert ensure_monitor_and_refresh(w, CFG, "/Workspace/x/monitoring") == "created"
    kwargs = w.quality_monitors.create.call_args.kwargs
    assert kwargs["table_name"] == "citibike_dev.ml.trip_duration_predictions"
    assert kwargs["output_schema_name"] == "citibike_dev.ml"
    log = kwargs["inference_log"]
    assert log.problem_type == MonitorInferenceLogProblemType.PROBLEM_TYPE_REGRESSION
    assert (log.label_col, log.prediction_col, log.model_id_col) == (
        "trip_duration_mins",
        "prediction",
        "model_version",
    )
    w.quality_monitors.run_refresh.assert_not_called()


def test_existing_monitor_is_refreshed():
    w = MagicMock()
    assert ensure_monitor_and_refresh(w, CFG, "/Workspace/x/monitoring") == "refreshed"
    w.quality_monitors.run_refresh.assert_called_once_with(table_name="citibike_dev.ml.trip_duration_predictions")


def test_to_records_gives_plain_json_types():
    import numpy as np
    import pandas as pd

    from dab_project.ml.serving import to_records

    df = pd.DataFrame({"i": np.array([3], dtype="int64"), "f": [1.5], "s": ["A"]})
    assert to_records(df) == [{"i": 3, "f": 1.5, "s": "A"}]
    assert type(to_records(df)[0]["i"]) is int


def _endpoint_returning(predictions):
    w = MagicMock()
    w.serving_endpoints.query.return_value.predictions = predictions
    return w


def test_smoke_test_passes_with_one_number_per_record():
    from dab_project.ml.serving import smoke_test_endpoint

    w = _endpoint_returning([12.5, 3])
    assert smoke_test_endpoint(w, "ep", [{"a": 1}, {"a": 2}]) == [12.5, 3.0]
    assert w.serving_endpoints.query.call_args.kwargs == {"name": "ep", "dataframe_records": [{"a": 1}, {"a": 2}]}


@pytest.mark.parametrize("predictions", [None, [1.0], [1.0, float("nan")], [1.0, "oops"], [1.0, [2.0]]])
def test_smoke_test_fails_on_bad_response(predictions):
    from dab_project.ml.serving import smoke_test_endpoint

    with pytest.raises(RuntimeError):
        smoke_test_endpoint(_endpoint_returning(predictions), "ep", [{"a": 1}, {"a": 2}])


def test_smoke_test_needs_records():
    from dab_project.ml.serving import smoke_test_endpoint

    with pytest.raises(ValueError):
        smoke_test_endpoint(MagicMock(), "ep", [])
