"""Does the miss on the last confirmed prices predict the miss on the first unconfirmed ones?

The published forecast switches from confirmed prices to the model at 23:00 GB with no link between the two. For each
day D on dev: e = mean (actual - 04:15 forecast) over the last 3 h of D+1, confirmed by the 16:15 run; then the
16:15 run's own error from 23:00 on D+1. Correction = b * e * exp(-h / tau), b and tau fitted on the first half of
days, tested on the second. Run: python analysis/price_drivers_2026_12/carry.py
"""
import sqlite3

import numpy as np
import pandas as pd

c = sqlite3.connect("file:db.sqlite3?mode=ro", uri=True)
ts = lambda s: pd.to_datetime(s, utc=True, format="mixed")
act = pd.read_sql("select date_time, day_ahead from prices_pricehistory", c)
act = act.assign(t=ts(act.date_time)).set_index("t").day_ahead
fs = pd.read_sql("select id, name from prices_forecasts", c)
fs["day"], fs["hm"] = fs.name.str[:10], fs.name.str[11:]
fs = fs[fs.hm.isin(["04:15", "10:15", "16:15"])].pivot_table(index="day", columns="hm", values="id")


def load(i):
    d = pd.read_sql("select date_time, day_ahead, eu_wind_cf from prices_forecastdata where forecast_id=?", c, params=(int(i),))
    return d.assign(t=ts(d.date_time)).set_index("t")


rows, last = [], []
for day, r in fs.iterrows():
    early = r.get("04:15")
    if pd.isna(early) or pd.isna(r.get("16:15")):
        continue
    cut = (pd.Timestamp(day) + pd.Timedelta(days=1, hours=23)).tz_localize("Europe/London").tz_convert("UTC")
    a, b = load(early), load(r["16:15"])
    err = lambda d: act.reindex(d.index) - d.day_ahead
    ea, eb = err(a), err(b)
    if eb[(eb.index < cut) & (eb.index >= cut - pd.Timedelta(hours=3))].abs().max() > 1:
        continue  # prices were not confirmed yet at 16:15
    e = ea[(ea.index < cut) & (ea.index >= cut - pd.Timedelta(hours=3))].mean()
    x = eb[(eb.index >= cut) & (eb.index < cut + pd.Timedelta(hours=48))]
    rows.append(pd.DataFrame({"day": day, "h": (x.index - cut).total_seconds() / 3600, "e": e, "err": x.values}))
d = pd.concat(rows)
print("this run: miss on the last 3 h confirmed", d.e.iloc[-1].round(1) if len(d) else None)
d = d.dropna()
days = sorted(d.day.unique())
half = days[len(days) // 2]
tr, te = d[d.day < half], d[d.day >= half]
print(len(days), "days", days[0], "-", days[-1], "| test from", half)
d["block"] = pd.cut(d.h, [-1, 5.9, 11.9, 23.9, 47.9], labels=["0-6h", "6-12h", "12-24h", "24-48h"])
g = d.groupby(["block", "day"], observed=True)[["e", "err"]].mean().reset_index()
print("correlation of day-mean errors:", g.groupby("block", observed=True)[["e", "err"]].apply(lambda s: round(s.corr().iloc[0, 1], 2)).to_dict())
best = min(((((tr.err - b * tr.e * np.exp(-tr.h / tau)) ** 2).mean(), b, tau) for b in np.arange(0, 1.01, 0.1) for tau in (3, 6, 12, 24, 48, 96)))
b, tau = best[1:]
print(f"fitted b={b:.1f} tau={tau}h")
te = te.assign(new=te.err - b * te.e * np.exp(-te.h / tau), block=d.block[(d.day >= half).values].values)
rm = lambda s: np.sqrt((s ** 2).mean())
print(te.groupby("block", observed=True).apply(lambda s: pd.Series({"RMSE now": rm(s.err), "with carry": rm(s.new), "days better": ((s.new ** 2).groupby(s.day).mean() < (s.err ** 2).groupby(s.day).mean()).mean()}), include_groups=False).round(2).to_string())
big = te[te.e < te.e.quantile(0.2)]
print("days ending with prices well under forecast:", big.day.nunique(), "first 12 h RMSE", round(rm(big.err[big.h < 12]), 1), "->", round(rm(big.new[big.h < 12]), 1))
