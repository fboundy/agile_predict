"""Walk-forward test: would a daily bias correction on a feature known at issue time have cut the 2-4 d error?

For each issue day, fit bias = a + b * x on (forecast, target day) pairs whose target day had settled before
that issue day, then correct that day's forecasts. Same issued forecasts, no retraining, so it is honest.
Run on the dev box after drivers.py: .venv/bin/python -I analysis/price_drivers_2026_12/correct.py analysis/price_drivers_2026_12/data
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]
b = pd.read_csv(f"{D}/daily_bias.csv", parse_dates=["gbdate"])
b["created"] = pd.to_datetime(b.created, utc=True, format="mixed")
b["issue"] = b.created.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
b["resid_fc"] = (b.demand_fc - b.wind_fc - b.nuc_fc) / 1000
MIN_PAIRS = 30

for x in ("cf_fc", "resid_fc"):
    corr = []
    for day, g in b.groupby("issue"):
        hist = b[b.gbdate < day]
        if len(hist) < MIN_PAIRS:
            continue
        slope, icpt = np.polyfit(hist[x], hist.bias, 1)
        corr.append(g.assign(fix=icpt + slope * g[x]))
    c = pd.concat(corr)
    # Daily-mean bias is all a level shift can remove; its RMSE is the part of slot RMSE it acts on.
    print(f"{x:9s} n={len(c)} pairs from {c.issue.min():%d %b}: daily-bias RMSE {np.sqrt((c.bias ** 2).mean()):.1f} -> {np.sqrt(((c.bias - c.fix) ** 2).mean()):.1f} £/MWh;"
          f" days improved {((c.bias - c.fix).abs() < c.bias.abs()).mean():.0%}")
    print(c.groupby(c.gbdate.dt.strftime("%Y-%m")).apply(lambda g: pd.Series({"before": np.sqrt((g.bias ** 2).mean()), "after": np.sqrt(((g.bias - g.fix) ** 2).mean())})).round(1).T.to_string())
