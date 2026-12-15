import datetime

import pytest

from dab_project.ml.features import latest_days, split_by_date


@pytest.fixture
def daily_df(spark):
    start = datetime.date(2025, 3, 1)
    rows = [(f"r{i}", start + datetime.timedelta(days=i)) for i in range(10)]  # 2025-03-01 .. 2025-03-10
    return spark.createDataFrame(rows, "ride_id string, trip_start_date date")


def test_split_by_date_puts_last_days_in_test(daily_df):
    train, test = split_by_date(daily_df, "trip_start_date", test_days=3)
    assert train.count() == 7
    assert sorted(r.ride_id for r in test.collect()) == ["r7", "r8", "r9"]


def test_split_by_date_rejects_zero_days(daily_df):
    with pytest.raises(ValueError):
        split_by_date(daily_df, "trip_start_date", test_days=0)


def test_latest_days(daily_df):
    assert [r.ride_id for r in latest_days(daily_df, "trip_start_date", 1).collect()] == ["r9"]


def test_training_datasets_point_at_feature_table(daily_df):
    from pathlib import Path

    from dab_project.ml.config import MLConfig
    from dab_project.ml.features import training_datasets

    cfg = MLConfig.from_yaml(Path(__file__).resolve().parents[1] / "citibike_ml" / "ml_config.yml", "dev")
    train, test = split_by_date(daily_df, "trip_start_date", test_days=3)
    (train_ds, train_ctx), (test_ds, test_ctx) = training_datasets(train, test, cfg)

    assert (train_ctx, test_ctx) == ("training", "testing")
    assert (train_ds.name, test_ds.name) == ("trip_features_train", "trip_features_test")
    assert train_ds.source.to_dict()["table_name"] == "citibike_dev.ml.trip_features"
    assert train_ds.digest != test_ds.digest  # different rows, different fingerprint
