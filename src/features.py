"""Turn one hour of data into the numbers the model learns from: its features.

Each feature group below is one function that takes an hour (a row of data/bike_hours.csv) and returns
{feature name: number}. The `features:` list in config.yaml picks which groups the model uses.

Try it:  python -m src.features "2012-07-06 08:00"
"""

import csv
import sys

import numpy as np

HOURS = range(24)  # the hours of a day: 0 (midnight) to 23
MONTHS = range(1, 13)
WEATHER_TYPES = (1, 2, 3, 4)  # 1 clear, 2 mist or clouds, 3 light rain or snow, 4 heavy rain or storm


def read_rows(path):
    """Read the CSV into a list of hours (dicts), adding year, month and hour taken from `datetime`."""
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            row = {key: float(value) for key, value in raw.items() if key != "datetime"}
            row["datetime"] = raw["datetime"]  # "2012-07-06 08:00"
            row["year"] = int(raw["datetime"][0:4])
            row["month"] = int(raw["datetime"][5:7])
            row["hour"] = int(raw["datetime"][11:13])
            rows.append(row)
    return rows


def hour_x_daytype(row):
    """One column per hour of a working day and one per hour of a day off: 8 am on a Monday and 8 am on a
    Sunday are very different hours for a bike-share."""
    features = {}
    for h in HOURS:
        features[f"hour_{h:02d}_working"] = float(row["hour"] == h and row["working_day"] == 1)
        features[f"hour_{h:02d}_off"] = float(row["hour"] == h and row["working_day"] == 0)
    return features


def month(row):
    """One column per month: the seasons."""
    return {f"month_{m:02d}": float(row["month"] == m) for m in MONTHS}


def year(row):
    """The year itself: more people used the bikes every year."""
    return {"year": float(row["year"])}


def holiday(row):
    """1 on a public holiday."""
    return {"holiday": float(row["holiday"])}


def weather(row):
    """The weather type (one column each) and the temperature, humidity and wind."""
    features = {f"weather_{w}": float(row["weather"] == w) for w in WEATHER_TYPES}
    features["temp_c"] = float(row["temp_c"])
    features["humidity"] = float(row["humidity"])
    features["wind"] = float(row["wind"])
    return features


GROUPS = {
    "hour_x_daytype": hour_x_daytype,
    "month": month,
    "year": year,
    "holiday": holiday,
    "weather": weather,
}


def features_of(row, groups):
    """All the features of one hour, for the given groups, in a fixed order."""
    features = {}
    for name in groups:
        if name not in GROUPS:
            raise ValueError(f"Unknown feature group {name!r}; known groups: {', '.join(GROUPS)}")
        features.update(GROUPS[name](row))
    return features


def build_features(rows, groups):
    """The feature table for many hours: one row per hour, one column per feature."""
    return np.array([list(features_of(row, groups).values()) for row in rows])


if __name__ == "__main__":
    when = sys.argv[1] if len(sys.argv) > 1 else "2012-07-06 08:00"
    row = next((r for r in read_rows("data/bike_hours.csv") if r["datetime"] == when), None)
    if row is None:
        sys.exit(f"No hour {when!r} in the data; use the form 2012-07-06 08:00")
    print(f"{when}: {row['rentals']:.0f} bikes rented")
    for name, value in features_of(row, GROUPS).items():
        if value:
            print(f"  {name} = {value:g}")
