# Bike Demand Forecast

Bike Demand Forecast is a small machine-learning project that forecasts how many bikes a city's bike-share will rent in
each hour, from the calendar (hour, day, month, holidays) and the weather. The bike-share team uses forecasts like this
to move bikes to the right stations before the riders arrive.

- **Model:** Poisson regression (a regression for counts) on scaled features.
- **Data:** `data/bike_hours.csv`, every hour of 2011 and 2012 in Washington, D.C.: 17,379 hours of rentals with the
  weather of each hour.
- **Headline metric:** skill, how much better the model is than the forecast anyone could make without one: "the same
  hour last week". A skill of 0.20 means the model's average miss is 20% smaller.

## How to run it

```bash
pip install -r requirements.txt
python -m pytest             # run the tests
python -m src.train          # train the model
python -m src.evaluate       # print the metrics
```

All settings live in `config.yaml`.

## Team

- Alex (ML engineer)
