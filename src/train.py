"""Train the Bike Demand Forecast model (bike rentals per hour) and save it to artifacts/model.joblib.

Run from the repository root:
    python -m src.train
"""

import argparse
import time
import warnings
from pathlib import Path

import joblib
import yaml
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.features import build_features, read_rows

MODEL_PATH = Path("artifacts/model.joblib")


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_by_time(rows, test_share):
    """Train on the earlier hours, test on the later ones. Never shuffle: in real use the model
    forecasts hours it has never seen, so the test hours must come after the training hours."""
    cut = round(len(rows) * (1 - test_share))
    return rows[:cut], rows[cut:]


def build_model(groups, model_cfg):
    """Three steps in one Pipeline: hours -> features -> scaled features -> Poisson regression."""
    return Pipeline([
        # src/features.py turns each hour into numbers.
        ("features", FunctionTransformer(build_features, kw_args={"groups": groups})),
        # Scale every feature to mean 0 and spread 1, so the solver settles quickly and exactly.
        ("scale", StandardScaler()),
        # Poisson regression: made for counts (never below zero), and effects multiply: rain cuts
        # rentals by a share, not by a fixed number of bikes.
        ("poisson", PoissonRegressor(
            alpha=model_cfg["alpha"],
            max_iter=model_cfg["max_iter"],
            tol=1e-10,  # solve to (almost) the exact optimum, so every computer gets the same model
        )),
    ])


def train_model(rows, groups, model_cfg, target="rentals"):
    """Fit the pipeline. Fails if the solver stops before it has settled (raise model.max_iter then)."""
    model = build_model(groups, model_cfg)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return model.fit(rows, [row[target] for row in rows])


def main():
    parser = argparse.ArgumentParser(description="Train the model.")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rows = read_rows(cfg["data"]["path"])
    train_rows, _ = split_by_time(rows, cfg["data"]["test_share"])

    start = time.perf_counter()
    model = train_model(train_rows, cfg["features"], cfg["model"], cfg["data"]["target"])
    seconds = time.perf_counter() - start

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    poisson = model.named_steps["poisson"]
    print(f"Trained on {len(train_rows)} hours ({train_rows[0]['datetime']} to {train_rows[-1]['datetime']}) "
          f"in {seconds:.1f}s; {poisson.coef_.size} features, {poisson.n_iter_} solver steps. Saved {MODEL_PATH}")


if __name__ == "__main__":
    main()
