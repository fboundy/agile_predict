"""Dump dev-box forecasts (lead 0-7 d) and settled prices, 1 Sep - now, for the Dec 2026 price-drivers review.

Run on the dev box: .venv/bin/python manage.py shell < analysis/price_drivers_2026_12/extract.py
"""
import os
import pandas as pd
from prices.models import Forecasts, ForecastData, PriceHistory

OUT = "analysis/price_drivers_2026_12/data"
os.makedirs(OUT, exist_ok=True)
START = "2026-09-01"
COLS = ["forecast_id", "date_time", "day_ahead", "bm_wind", "emb_wind", "solar", "demand", "nuclear", "gas_ttf",
        "eu_wind_cf", "fr_wind", "opmr_national_surplus", "dispatchable_capacity"]

pd.DataFrame(PriceHistory.objects.filter(date_time__gte=START).values("date_time", "day_ahead", "agile")).to_csv(f"{OUT}/prices.csv", index=False)
fcs = pd.DataFrame(Forecasts.objects.filter(created_at__gte=START).values("id", "name", "created_at"))
fcs.to_csv(f"{OUT}/forecasts.csv", index=False)
parts = []
for f in fcs.itertuples():
    rows = pd.DataFrame(ForecastData.objects.filter(forecast_id=f.id, date_time__lte=f.created_at + pd.Timedelta("7D")).values(*COLS))
    parts.append(rows)
pd.concat(parts).to_csv(f"{OUT}/forecast_data.csv.gz", index=False)
print(len(fcs), sum(len(p) for p in parts))
from prices.models import ExternalForecast
pd.DataFrame(ExternalForecast.objects.filter(source_created_at__gte=START, region="G").values(
    "source", "source_created_at", "date_time", "agile_pred", "agile_low", "agile_high")).to_csv(f"{OUT}/external.csv.gz", index=False)
