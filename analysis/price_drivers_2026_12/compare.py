"""Dev (full_fr_eu) vs agileforecast.co.uk vs X2R at 2-4 d lead, Agile G p/kWh, since 13 Nov; and the continental-wind bias.

Run on the dev box after extract.py, fetch.py and drivers.py:
  .venv/bin/python -I analysis/price_drivers_2026_12/compare.py analysis/price_drivers_2026_12/data
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]
pd.set_option("display.width", 250)


def agile_g(da, t):  # import, region G, from 1 Oct 2026 (VAT 0%): 0.21 x DA + 12p 16-19h - 3.34p, capped at 95.23p
    peak = (t.dt.tz_convert("Europe/London").dt.hour >= 16) & (t.dt.tz_convert("Europe/London").dt.hour < 19)
    return (0.21 * da + 12 * peak - 3.34).clip(upper=95.23)


pr = pd.read_csv(f"{D}/prices.csv"); pr["date_time"] = pd.to_datetime(pr.date_time, utc=True)
pr["actual"] = agile_g(pr.day_ahead, pr.date_time); pr = pr.set_index("date_time").actual
ff = pd.read_csv(f"{D}/forecasts.csv", index_col="id"); ff["created_at"] = pd.to_datetime(ff.created_at, utc=True, format="mixed")
fd = pd.read_csv(f"{D}/forecast_data.csv.gz"); fd["date_time"] = pd.to_datetime(fd.date_time, utc=True)
fd = fd.join(ff.created_at, on="forecast_id")
dev = pd.DataFrame({"source": "dev", "created": fd.created_at, "date_time": fd.date_time, "pred": agile_g(fd.day_ahead, fd.date_time)})
ex = pd.read_csv(f"{D}/external.csv.gz")
ex = pd.DataFrame({"source": ex.source, "created": pd.to_datetime(ex.source_created_at, utc=True, format="mixed"),
                   "date_time": pd.to_datetime(ex.date_time, utc=True), "pred": ex.agile_pred})
# Prod's own forecasts aren't stored on dev; its API serves the last 20 runs (~5 days).
#   curl -sL "https://agilepredict.com/api/G/?forecast_count=20&high_low=false" -o data/prod_api.json
import json, os
prod = [pd.DataFrame({"source": "prod", "created": pd.Timestamp(f["created_at"]), "date_time": pd.to_datetime([p["date_time"] for p in f["prices"]], utc=True),
                      "pred": [p["agile_pred"] for p in f["prices"]]}) for f in json.load(open(f"{D}/prod_api.json"))] if os.path.exists(f"{D}/prod_api.json") else []
a = pd.concat([dev, ex, *prod]).join(pr, on="date_time", how="inner")
a["lead"] = (a.date_time - a.created).dt.total_seconds() / 86400
a = a[(a.lead >= 2) & (a.lead < 4) & (a.date_time >= "2026-11-15")]
# One forecast per source per target slot per issue day, so sources with more runs a day don't get more weight.
a["issue_day"] = a.created.dt.tz_convert("Europe/London").dt.normalize()
a = a.sort_values("created").groupby(["source", "issue_day", "date_time"]).last().reset_index()
wp = a.pivot_table(index=["issue_day", "date_time"], columns="source", values="pred")
if "prod" in wp:
    p = wp[["dev", "prod"]].dropna().join(pr, on="date_time")
    print(f"== dev vs prod, Agile G p/kWh at 2-4 d, {len(p)} pairs, target {p.index.get_level_values(1).min():%d %b} - {p.index.get_level_values(1).max():%d %b} ==")
    for s in ("dev", "prod"):
        e = p[s] - p.actual
        print(f"  {s:5s} RMSE {np.sqrt((e ** 2).mean()):5.2f}  MAE {e.abs().mean():5.2f}  bias {e.mean():+5.2f}  corr {p[s].corr(p.actual):.2f}")
w = wp[["dev", "agileforecast", "x2r"]].dropna()
w = w.join(pr, on="date_time")
print(f"== Agile G p/kWh at 2-4 d, {len(w)} common (issue day, slot) pairs, target {w.index.get_level_values(1).min():%d %b} - {w.index.get_level_values(1).max():%d %b} ==")
for s in ("dev", "agileforecast", "x2r"):
    e = w[s] - w.actual
    print(f"  {s:5s} RMSE {np.sqrt((e ** 2).mean()):5.2f}  MAE {e.abs().mean():5.2f}  bias {e.mean():+5.2f}  corr {w[s].corr(w.actual):.2f}")
day = w.reset_index().assign(d=lambda t: t.date_time.dt.tz_convert("Europe/London").dt.date)
dm = day.groupby("d").apply(lambda g: pd.Series({s: np.sqrt(((g[s] - g.actual) ** 2).mean()) for s in ("dev", "agileforecast", "x2r")}))
print(f"  target days dev beats agileforecast: {(dm.dev < dm["agileforecast"]).mean():.0%} of {len(dm)}; dev beats x2r: {(dm.dev < dm.x2r).mean():.0%}")
print(dm.round(1).T.to_string())

print("\n== does eu_wind_cf (the forecast dev has) explain the continental-wind bias? ==")
b = pd.read_csv(f"{D}/daily_bias.csv")
days = pd.read_csv(f"{D}/days.csv", parse_dates=["gbdate"]).set_index("gbdate")
print(b[["bias", "cf_fc", "cont_wind"]].corr().round(2).to_string())
print("eu_wind_cf forecast vs actual continental wind, corr at 2-4 d:", round(b.cf_fc.corr(b.cont_wind), 2))
r = b.cont_wind - np.poly1d(np.polyfit(b.cf_fc, b.cont_wind, 1))(b.cf_fc)
print("bias vs the part of continental wind the forecast missed, corr:", round(b.bias.corr(r), 2), " vs the part it caught:", round(b.bias.corr(b.cont_wind - r), 2))
