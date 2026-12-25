"""Train and evaluate a daily aggregate demand model from the bundled data."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA = Path(__file__).resolve().parent / "datasets"
SAMPLE = DATA / "final_test_1.csv"


def features(df):
    if df.empty or not {"onpromotion", "oil_prices"} <= set(df):
        raise ValueError("Provide rows with onpromotion and oil_prices.")
    if "date" in df:
        dates = pd.to_datetime(df.date.astype(str), format="%Y-%m-%d")
    elif {"year", "month", "day"} <= set(df):
        dates = pd.to_datetime(df[["year", "month", "day"]])
    else:
        raise ValueError("Supply date (YYYY-MM-DD) or year, month and day.")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Include exactly one row per date, with no missing dates.")
    x = df[["onpromotion", "oil_prices"]].apply(pd.to_numeric).copy()
    if not np.isfinite(x.values).all() or (x < 0).any().any():
        raise ValueError("Prices and promotion counts must be finite and nonnegative.")
    if (x.onpromotion % 1 != 0).any():
        raise ValueError("Promotion counts must be whole numbers.")
    x["year"], x["month"] = dates.dt.year, dates.dt.month
    x["day"], x["weekday"] = dates.dt.day, dates.dt.dayofweek
    return dates, x


def train():
    data = pd.read_csv(DATA / "final_train.csv").sort_values("date")
    dates, x = features(data)
    y = data.sales
    cut = int(len(y) * 0.8)
    model = RandomForestRegressor(n_estimators=120, min_samples_leaf=3, random_state=42)
    model.fit(x.iloc[:cut], y.iloc[:cut])
    actual = y.iloc[cut:]
    predictions = model.predict(x.iloc[cut:])
    baseline = np.full(len(actual), y.iloc[:cut].mean())
    scores = pd.DataFrame([
        {"Model": name, "MAE": mean_absolute_error(actual, pred),
         "RMSE": root_mean_squared_error(actual, pred)}
        for name, pred in [("Training mean", baseline), ("Random forest", predictions)]
    ])
    return model.fit(x, y), dates.max(), scores


def forecast(model, cutoff, rows):
    dates, x = features(rows)
    if (dates <= cutoff).any():
        raise ValueError(f"Use dates after {cutoff.date()}, the last training date.")
    return pd.DataFrame({"date": dates, "predicted_sales": model.predict(x)}).sort_values("date")
