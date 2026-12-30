"""Dev trial only (docs/PRICE_DRIVERS_2026_12.md §13): a price model with a memory of years instead of 60 days.

Trained on public hourly actuals since March 2024, so it needs no stored forecasts. At forecast time every input is a
forecast stored with the run. `manage.py fit_long_memory` refits it weekly on the dev box.
"""
import functools
import json
import logging
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from config.settings import BASE_DIR

logger = logging.getLogger("prices.update")

DATA_DIR = Path(BASE_DIR) / "logs" / "long_memory"  # written by fit_long_memory, not in git
GAS_OFFSET_GBP = 12  # GBP/MWh on top of TTF, as in the "gas" target but with TTF converted to GBP
FEATURES = ["hour", "weekend", "ukhol", "euhol", "demand", "emb_wind", "solar", "nuclear", "resid_demand",
            "peakd", "rd_mean", "rd_min", "crh", "crd"]


@functools.lru_cache(maxsize=1)
def _holidays():
    """{ISO date: [DE, FR, NL, BE and NO countries on holiday, England on holiday]}, 2024-2028."""
    return json.loads((Path(__file__).parent / "continental_models" / "holidays_long.json").read_text())


def add_calendar(df):
    """Add the calendar inputs to a frame with a UTC index."""
    local = df.index.tz_convert("Europe/London")
    holiday = [_holidays().get(d, (0, 0)) for d in local.strftime("%Y-%m-%d")]
    return df.assign(hour=local.hour, weekend=(local.dayofweek >= 5).astype(int),
                     euhol=[h[0] for h in holiday], ukhol=[h[1] for h in holiday])


def predict_long_memory(fc):
    """Day-ahead price, GBP/MWh. fc: one forecast's rows after add_continental_features."""
    meta = json.loads((DATA_DIR / "meta.json").read_text())
    age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(meta["trained_to"])).days
    if age > 16:  # refitted weekly on data up to about 3 days old
        logger.warning("Long-memory model has seen no data for %s days; check fit_long_memory", age)
    X = add_calendar(fc.set_axis(fc.index.tz_convert("UTC")))
    X["peakd"] = X.groupby(X.index.tz_convert("Europe/London").date)["demand"].transform("max")
    model = lgb.Booster(model_file=str(DATA_DIR / "model.txt"))
    gas_gbp = X["gas_ttf"].astype(float) * meta["eur_gbp"]
    return pd.Series(model.predict(X[FEATURES].astype(float)) * (gas_gbp + GAS_OFFSET_GBP).to_numpy(), index=fc.index)
