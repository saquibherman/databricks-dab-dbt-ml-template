import numpy as np
import pandas as pd
import pytest

from dab_project.ml.model import build_pipeline, evaluate, is_improvement

NUM = ["distance_km", "start_hour"]
CAT = ["start_station_name"]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "distance_km": rng.uniform(0, 5, n),
            "start_hour": rng.integers(0, 24, n),
            "start_station_name": rng.choice(["A", "B", "C"], n),
        }
    )
    y = 4 * X["distance_km"] + (X["start_station_name"] == "A") * 3 + rng.normal(0, 0.5, n)
    return X, y


def test_pipeline_learns_signal(data):
    X, y = data
    model = build_pipeline(NUM, CAT, {"max_iter": 100}).fit(X, y)
    metrics = evaluate(model, X, y)
    assert set(metrics) == {"rmse", "mae", "r2"}
    assert metrics["r2"] > 0.9


def test_pipeline_handles_unseen_category(data):
    X, y = data
    model = build_pipeline(NUM, CAT).fit(X, y)
    new = pd.DataFrame({"distance_km": [1.0], "start_hour": [8], "start_station_name": ["never seen"]})
    assert np.isfinite(model.predict(new)).all()


@pytest.mark.parametrize(
    "new, current, higher_is_better, expected",
    [
        (5.0, None, False, True),  # first model always becomes champion
        (4.0, 5.0, False, True),  # lower RMSE wins
        (5.0, 5.0, False, False),  # a tie keeps the champion
        (6.0, 5.0, False, False),
        (0.8, 0.7, True, True),  # e.g. r2
        (0.6, 0.7, True, False),
    ],
)
def test_is_improvement(new, current, higher_is_better, expected):
    assert is_improvement(new, current, higher_is_better) is expected


def test_is_improvement_min_delta():
    assert is_improvement(4.95, 5.0, min_delta=0.1) is False
    assert is_improvement(4.85, 5.0, min_delta=0.1) is True
