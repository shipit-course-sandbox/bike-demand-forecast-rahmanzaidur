"""Sanity tests for the model code.

These tests use their OWN fixed settings, not config.yaml, so that experimenting with
config.yaml never breaks them. Whether a config is good enough is the quality gate's job.
"""

from src.evaluate import compute_metrics, naive_forecast
from src.features import read_rows
from src.train import split_by_time, train_model

DATA_PATH = "data/bike_hours.csv"
GROUPS = ["hour_x_daytype", "month", "year", "holiday", "weather"]
MODEL = {"alpha": 0.01, "max_iter": 1000}


def test_data_loads_in_time_order():
    rows = read_rows(DATA_PATH)
    assert len(rows) > 17000
    assert all(a["datetime"] < b["datetime"] for a, b in zip(rows, rows[1:]))
    assert all(row["casual"] + row["registered"] == row["rentals"] for row in rows)


def test_split_tests_on_the_later_hours():
    train_rows, test_rows = split_by_time(read_rows(DATA_PATH), 0.25)
    assert train_rows[-1]["datetime"] < test_rows[0]["datetime"]
    assert abs(len(test_rows) / (len(train_rows) + len(test_rows)) - 0.25) < 0.001


def test_naive_forecast_is_the_same_hour_last_week():
    rows = read_rows(DATA_PATH)
    train_rows, test_rows = split_by_time(rows, 0.25)
    naive = naive_forecast(rows, train_rows, test_rows)
    week_ago = {row["datetime"]: row["rentals"] for row in rows}["2012-07-03 08:00"]
    assert naive[[row["datetime"] for row in test_rows].index("2012-07-10 08:00")] == week_ago


def test_model_trains_and_beats_floor():
    rows = read_rows(DATA_PATH)
    train_rows, test_rows = split_by_time(rows, 0.25)
    model = train_model(train_rows, GROUPS, MODEL)

    predicted = model.predict(test_rows)
    assert len(predicted) == len(test_rows)
    assert (predicted >= 0).all()

    metrics = compute_metrics([row["rentals"] for row in test_rows], predicted,
                              naive_forecast(rows, train_rows, test_rows))
    # A low floor: it catches broken code, not merely a weaker model.
    assert metrics["skill"] > 0
