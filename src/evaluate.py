"""Evaluate the trained model on the held-out test hours.

Writes:
  metrics.json            numbers (used by CI, the release, and the web app footer)
  forecast_vs_actual.png  one test week: what the model forecast and what really happened
  report.md               the Markdown table CI posts on your pull request

Run from the repository root, after `python -m src.train`:
    python -m src.evaluate            # write the files above
    python -m src.evaluate --gate     # quality gate: fail if the skill is below config's min_skill
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed (CI has no screen)
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402

from src.features import read_rows  # noqa: E402
from src.train import MODEL_PATH, load_config, split_by_time  # noqa: E402

METRICS_PATH = Path("metrics.json")
CHART_PATH = Path("forecast_vs_actual.png")
REPORT_PATH = Path("report.md")


def naive_forecast(rows, train_rows, test_rows, target="rentals"):
    """The forecast any team could make without a model: the same hour one week earlier.

    A few hours are missing from the data (the system was down). When last week's hour is one of them,
    use the training average for that hour on that kind of day (working day or day off) instead.
    """
    by_time = {row["datetime"]: row[target] for row in rows}
    totals = {}
    for row in train_rows:
        key = (row["hour"], row["working_day"])
        total, count = totals.get(key, (0.0, 0))
        totals[key] = (total + row[target], count + 1)

    forecast = []
    for row in test_rows:
        week_ago = datetime.strptime(row["datetime"], "%Y-%m-%d %H:%M") - timedelta(days=7)
        value = by_time.get(week_ago.strftime("%Y-%m-%d %H:%M"))
        if value is None:
            total, count = totals[(row["hour"], row["working_day"])]
            value = total / count
        forecast.append(value)
    return forecast


def compute_metrics(actual, predicted, naive):
    """MAE is the average miss in bikes per hour. Skill compares it with the naive forecast's:
    0.19 means the model misses 19% less than "same hour last week"; below 0 means it does worse."""
    mae = mean_absolute_error(actual, predicted)
    naive_mae = mean_absolute_error(actual, naive)
    return {
        "skill": 1 - mae / naive_mae,
        "mae": mae,
        "naive_mae": naive_mae,
        "r2": r2_score(actual, predicted),
        "rmse": mean_squared_error(actual, predicted) ** 0.5,
        "n_test": len(actual),
    }


def save_chart(test_rows, predicted, path, target="rentals"):
    """The first full week (Monday to Sunday) of the test period: forecast and actual rentals."""
    start = next(row for row in test_rows if row["hour"] == 0 and row["weekday"] == 1)  # weekday 1 = Monday
    monday = datetime.strptime(start["datetime"], "%Y-%m-%d %H:%M")
    hours, actual, forecast = [], [], []
    for row, value in zip(test_rows, predicted):
        offset = (datetime.strptime(row["datetime"], "%Y-%m-%d %H:%M") - monday) / timedelta(hours=1)
        if 0 <= offset < 7 * 24:
            hours.append(offset)
            actual.append(row[target])
            forecast.append(value)
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=120)
    ax.plot(hours, actual, label="actual", color="#1c2430", linewidth=1.2)
    ax.plot(hours, forecast, label="forecast", color="#1f5fbf", linewidth=1.2, linestyle="--")
    ax.set_xticks(range(12, 7 * 24, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_ylabel("bikes per hour")
    ax.set_title(f"Forecast vs actual, week of {start['datetime'][:10]} (test period)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_report(metrics, cfg):
    d = cfg["report"]["decimals"]
    lines = [
        f"## {cfg['report']['title']}",
        "",
        f"| Metric (test period, {metrics['n_test']} hours) | Value |",
        "|---|---|",
        f"| **Skill** vs \"same hour last week\" (headline) | **{metrics['skill']:.{d}f}** |",
        f"| MAE: average miss, bikes per hour | {metrics['mae']:.1f} |",
        f"| MAE of \"same hour last week\" | {metrics['naive_mae']:.1f} |",
        f"| R² | {metrics['r2']:.{d}f} |",
        f"| RMSE | {metrics['rmse']:.1f} |",
        "",
        f"> A forecast of \"same as last week\" would miss by {metrics['naive_mae']:.1f} bikes an hour on average; "
        f"this model misses by {metrics['mae']:.1f}. Skill {metrics['skill']:.1%}: "
        + ("better than last week's numbers." if metrics["skill"] > 0 else "**worse** than last week's numbers."),
        "",
        "<details><summary>Settings used</summary>",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| `features` | `{', '.join(cfg['features'])}` |",
    ]
    lines += [f"| `model.{k}` | `{v}` |" for k, v in cfg["model"].items()]
    lines += ["", "</details>", ""]
    return "\n".join(lines)


def evaluate(config_path):
    cfg = load_config(config_path)
    target = cfg["data"]["target"]
    model = joblib.load(MODEL_PATH)
    rows = read_rows(cfg["data"]["path"])
    train_rows, test_rows = split_by_time(rows, cfg["data"]["test_share"])

    predicted = model.predict(test_rows)
    actual = [row[target] for row in test_rows]
    metrics = compute_metrics(actual, predicted, naive_forecast(rows, train_rows, test_rows, target))
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    save_chart(test_rows, predicted, CHART_PATH, target)
    REPORT_PATH.write_text(build_report(metrics, cfg), encoding="utf-8")
    print(f"skill = {metrics['skill']:.4f}   MAE = {metrics['mae']:.1f} bikes "
          f"(same hour last week: {metrics['naive_mae']:.1f})   R² = {metrics['r2']:.4f}")
    print(f"Wrote {METRICS_PATH}, {CHART_PATH}, {REPORT_PATH}")


def quality_gate(config_path):
    """Return 0 if the skill meets the threshold in config.yaml, 1 otherwise."""
    cfg = load_config(config_path)
    threshold = cfg["quality_gate"]["min_skill"]
    skill = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["skill"]
    if skill < threshold:
        # "::error::" makes GitHub Actions show this line as a red annotation.
        print(f"::error::Quality gate FAILED: skill {skill:.4f} is below the minimum {threshold}.")
        return 1
    print(f"Quality gate passed: skill {skill:.4f} >= {threshold}")
    return 0


def main():
    parser = argparse.ArgumentParser(description="Evaluate the model.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--gate", action="store_true",
                        help="check metrics.json against quality_gate.min_skill")
    args = parser.parse_args()
    if args.gate:
        sys.exit(quality_gate(args.config))
    evaluate(args.config)


if __name__ == "__main__":
    main()
