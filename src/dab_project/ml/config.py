"""Settings for the ML workflow, read from ``citibike_ml/ml_config.yml``.

The YAML file has shared settings plus one block per bundle target (dev / test / prod).
``{env}`` in a string value is replaced with the target name, so every target gets its own
MLflow experiment and serving endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class MLConfig:
    env: str
    catalog: str
    schema: str
    feature_table: str
    predictions_table: str
    model_name: str
    experiment_name: str
    endpoint_name: str
    id_col: str
    date_col: str
    target: str
    num_features: list[str]
    cat_features: list[str]
    test_days: int
    metric: str = "rmse"
    higher_is_better: bool = False
    parameters: dict = field(default_factory=dict)
    serving: dict = field(default_factory=dict)

    @property
    def features(self) -> list[str]:
        return [*self.num_features, *self.cat_features]

    def fqn(self, name: str) -> str:
        """Three-level Unity Catalog name for an object in the ML schema."""
        return f"{self.catalog}.{self.schema}.{name}"

    @property
    def feature_table_fqn(self) -> str:
        return self.fqn(self.feature_table)

    @property
    def predictions_table_fqn(self) -> str:
        return self.fqn(self.predictions_table)

    @property
    def model_fqn(self) -> str:
        return self.fqn(self.model_name)

    @classmethod
    def from_yaml(cls, path: str | Path, env: str, catalog: str | None = None) -> MLConfig:
        """Load the config for one target. ``catalog`` (e.g. the bundle's ``${var.catalog}``) wins over the file."""
        raw = yaml.safe_load(Path(path).read_text())
        environments = raw.pop("environments", {})
        if env not in environments:
            raise ValueError(f"Unknown env '{env}'. Expected one of: {', '.join(environments)}")
        merged = {**raw, **(environments[env] or {}), "env": env}
        if catalog:
            merged["catalog"] = catalog
        merged = {k: v.format(env=env) if isinstance(v, str) else v for k, v in merged.items()}
        return cls(**merged)
