"""Dev trial only (docs/PRICE_DRIVERS_2026_12.md §11): continental residual demand from forecast weather.

crh is forecast load less forecast wind over FR, DE-LU, NL and BE, in GW. Both models take only weather that is
stored with each forecast, so they never see outturn. Fitted by analysis/continental_2026_12/fit.py.
"""
import functools
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "continental_models"
LOAD_COLS = ["hol", "hr", "dow", "doy", "t", "t24"]
WIND_COLS = ["w", "hr"]


@functools.lru_cache(maxsize=1)
def _models():
    return tuple(lgb.Booster(model_file=str(MODEL_DIR / f"{name}.txt")) for name in ("load", "wind"))


def weather_features(index, temp, temp_24h, wind, holidays):
    """Model inputs for a UTC index. holidays: {ISO date: how many of DE, FR, NL and BE have a public holiday}."""
    local = index.tz_convert("Europe/Paris")
    return pd.DataFrame({
        "hol": pd.Series(local.strftime("%Y-%m-%d")).map(holidays).fillna(0).to_numpy(),
        "hr": local.hour, "dow": local.dayofweek, "doy": local.dayofyear,
        "t": temp, "t24": temp_24h, "w": wind,
    }, index=index)


def add_continental_features(df):
    """Add crh, its daily mean crd, and the daily mean, min and max of resid_demand (rd_*), within each forecast."""
    # Stable sort: the rolling mean needs each forecast's half-hours in order.
    df = df.assign(_t=df.index).sort_values(["forecast_id", "_t"], kind="stable")
    index = df.index.tz_convert("UTC")
    # shortcut: the first hours of a forecast average whatever is there, up to 24 h; store past weather if those matter.
    temp_24h = df.groupby("forecast_id")["eu_temp"].rolling(48, min_periods=1).mean().to_numpy()
    X = weather_features(index, df["eu_temp"].to_numpy(dtype=float), temp_24h, df["eu_wind_grid"].to_numpy(dtype=float),
                         json.loads((MODEL_DIR / "holidays.json").read_text()))
    load, wind = _models()
    df["crh"] = load.predict(X[LOAD_COLS]) - wind.predict(X[WIND_COLS])
    df.loc[df["eu_temp"].isna() | df["eu_wind_grid"].isna(), "crh"] = float("nan")
    day = [df["forecast_id"], index.tz_convert("Europe/London").date]
    df["crd"] = df.groupby(day)["crh"].transform("mean")
    for stat in ("mean", "min", "max"):
        df[f"rd_{stat}"] = df.groupby(day)["resid_demand"].transform(stat)
    return df.drop(columns="_t")
