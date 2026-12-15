"""Create or update a Model Serving endpoint for a Unity Catalog model version, and smoke test it."""

from __future__ import annotations

import json
import math
from datetime import timedelta

import pandas as pd
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import (
    AiGatewayConfig,
    AiGatewayInferenceTableConfig,
    EndpointCoreConfigInput,
    ServedEntityInput,
)


def served_entities(
    model_fqn: str, version: str, workload_size: str = "Small", scale_to_zero: bool = True
) -> list[ServedEntityInput]:
    return [
        ServedEntityInput(
            entity_name=model_fqn,
            entity_version=str(version),
            workload_size=workload_size,
            scale_to_zero_enabled=scale_to_zero,
        )
    ]


def deploy_model_endpoint(
    w: WorkspaceClient,
    endpoint_name: str,
    model_fqn: str,
    version: str,
    inference_catalog: str,
    inference_schema: str,
    workload_size: str = "Small",
    scale_to_zero: bool = True,
    timeout_minutes: int = 30,
) -> str:
    """Serve ``model_fqn`` at ``version``. Returns "created" or "updated".

    A new endpoint gets an inference table (every request and response logged to
    ``<inference_catalog>.<inference_schema>.<endpoint>_payload``) through AI Gateway.
    """
    entities = served_entities(model_fqn, version, workload_size, scale_to_zero)
    timeout = timedelta(minutes=timeout_minutes)
    try:
        w.serving_endpoints.get(endpoint_name)
    except NotFound:
        w.serving_endpoints.create_and_wait(
            name=endpoint_name,
            # name is optional in some SDK versions and required in others (e.g. serverless env 4); always pass it.
            config=EndpointCoreConfigInput(name=endpoint_name, served_entities=entities),
            ai_gateway=AiGatewayConfig(
                inference_table_config=AiGatewayInferenceTableConfig(
                    catalog_name=inference_catalog,
                    schema_name=inference_schema,
                    table_name_prefix=endpoint_name.replace("-", "_"),
                    enabled=True,
                )
            ),
            timeout=timeout,
        )
        return "created"
    w.serving_endpoints.update_config_and_wait(name=endpoint_name, served_entities=entities, timeout=timeout)
    return "updated"


def to_records(df: pd.DataFrame) -> list[dict]:
    """Rows as JSON-safe dicts (plain ints, floats and strings), the shape ``dataframe_records`` expects."""
    return json.loads(df.to_json(orient="records"))


def smoke_test_endpoint(w: WorkspaceClient, endpoint_name: str, records: list[dict]) -> list[float]:
    """Send ``records`` to the endpoint and check it returns one finite number per record.

    Raises RuntimeError otherwise, so a deployment that serves but cannot predict fails the job
    instead of passing silently. Returns the predictions.
    """
    if not records:
        raise ValueError("Smoke test needs at least one record")
    predictions = w.serving_endpoints.query(name=endpoint_name, dataframe_records=records).predictions
    if predictions is None or len(predictions) != len(records):
        got = "none" if predictions is None else len(predictions)
        raise RuntimeError(f"Endpoint {endpoint_name}: expected {len(records)} predictions, got {got}")
    try:
        values = [float(p) for p in predictions]
    except (TypeError, ValueError) as e:
        raise RuntimeError(f"Endpoint {endpoint_name} returned non-numeric predictions: {predictions!r}") from e
    if not all(math.isfinite(v) for v in values):
        raise RuntimeError(f"Endpoint {endpoint_name} returned non-finite predictions: {values}")
    return values
