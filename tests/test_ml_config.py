from pathlib import Path

import pytest

from dab_project.ml.config import MLConfig

CONFIG = Path(__file__).resolve().parents[1] / "citibike_ml" / "ml_config.yml"


def test_env_block_and_placeholders():
    cfg = MLConfig.from_yaml(CONFIG, "dev")
    assert cfg.catalog == "citibike_dev"
    assert cfg.endpoint_name == "citibike-trip-duration-dev"
    assert cfg.experiment_name == "/Shared/citibike-trip-duration-dev"
    assert cfg.model_fqn == "citibike_dev.ml.trip_duration_model"
    assert cfg.features == [*cfg.num_features, *cfg.cat_features]


def test_catalog_argument_wins_over_file():
    cfg = MLConfig.from_yaml(CONFIG, "test", catalog="my_catalog")
    assert cfg.feature_table_fqn == "my_catalog.ml.trip_features"


def test_env_block_overrides_shared_settings():
    assert MLConfig.from_yaml(CONFIG, "prod").serving["scale_to_zero"] is False
    assert MLConfig.from_yaml(CONFIG, "dev").serving["scale_to_zero"] is True


def test_unknown_env_is_rejected():
    with pytest.raises(ValueError, match="Unknown env"):
        MLConfig.from_yaml(CONFIG, "staging")
