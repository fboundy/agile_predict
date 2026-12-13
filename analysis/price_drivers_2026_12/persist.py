"""Two quick checks. (1) Does the continental part of the GB price persist for 2-4 days, so the latest known
continental price could stand in as a lagged feature? (2) Did the stored NESO surplus flag 3 Dec at 2-4 d?
Run on the dev box after drivers.py: .venv/bin/python -I analysis/price_drivers_2026_12/persist.py analysis/price_drivers_2026_12/data
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]
h = pd.read_csv(f"{D}/hourly.csv", index_col=0); h.index = pd.to_datetime(h.index, utc=True)
pr = pd.read_csv(f"{D}/prices.csv", parse_dates=["date_time"]).set_index("date_time").day_ahead
pr.index = pd.to_datetime(pr.index, utc=True)
h = h.join(pr.resample("1h").mean().rename("gb"), how="inner")
h["cont"] = h[["FR_price", "NL_price", "BE_price"]].mean(axis=1)
h["resid"] = h.ND - h.WIND - h.NUCLEAR
d = h.resample("1D").mean().dropna(subset=["gb", "cont", "resid"])
# The part of the GB daily price that GB fundamentals + gas don't explain, and the continent's premium.
X = np.column_stack([np.ones(len(d)), d.resid, d.ttf_gbp if "ttf_gbp" in d else np.zeros(len(d))])
d["gb_unexpl"] = d.gb - X @ np.linalg.lstsq(X, d.gb, rcond=None)[0]
d["spread"] = d.cont - d.gb
for c in ("gb_unexpl", "spread", "cont"):
    print(c, {lag: round(d[c].autocorr(lag), 2) for lag in (1, 2, 3, 4)})
print("corr(gb_unexpl today, cont price premium over GB fundamentals 2/3 days earlier):",
      {lag: round(d.gb_unexpl.corr((d.cont - X @ np.linalg.lstsq(X, d.cont, rcond=None)[0]).shift(lag)), 2) for lag in (2, 3)})

ff = pd.read_csv(f"{D}/forecasts.csv", index_col="id"); ff["created_at"] = pd.to_datetime(ff.created_at, utc=True, format="mixed")
fd = pd.read_csv(f"{D}/forecast_data.csv.gz"); fd["date_time"] = pd.to_datetime(fd.date_time, utc=True)
fd = fd.join(ff.created_at, on="forecast_id").join(pr.rename("actual"), on="date_time")
fd["lead"] = (fd.date_time - fd.created_at).dt.total_seconds() / 86400
fd["gbdate"] = fd.date_time.dt.tz_convert("Europe/London").dt.strftime("%Y-%m-%d")
s = fd[fd.gbdate.isin(["2026-11-06", "2026-11-09", "2026-12-02", "2026-12-03", "2026-12-04"]) & (fd.lead >= 1) & (fd.lead < 5)]
print(s.groupby(["gbdate", "forecast_id"]).agg(issued=("created_at", "first"), lead=("lead", "min"), surplus_gw=("opmr_national_surplus", "min"),
      fc_peak=("day_ahead", "max"), actual_peak=("actual", "max"), cf=("eu_wind_cf", "mean"), wind_fc=("bm_wind", "mean")).round(2).to_string())
