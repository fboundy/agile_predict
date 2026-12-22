"""Does a window between 60 days and a year help, and does it help the lows and Christmas?

Same panel, model, weights and weekly walk-forward as forecast_review_2026_11/modelform.py (actual
drivers, LightGBM alone: compare variants only), adding 90/120/180-day windows to its saved 60/365/all.
Run: .venv/bin/python analysis/price_drivers_2026_12/window.py
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

D = "analysis/forecast_review_2026_11/data"
BASE = ["hour", "weekend", "solar", "wind_emb", "demand", "peak", "nuclear", "gas_ttf", "eu_wind_cf", "disp_L2", "days_ago"]
FEATS = {"base": BASE, "resid": BASE + ["resid"]}
p = pd.read_pickle(f"{D}/panel.pkl")
loc = p.index.tz_convert("Europe/London")
p["gbdate"] = loc.tz_localize(None).normalize()
p = p.join(pd.read_pickle(f"{D}/opmr.pkl")[["disp_L2"]], on="gbdate")
p["hour"] = loc.hour + loc.minute / 60
p["weekend"] = (loc.dayofweek >= 5).astype(int)
p["demand"] = p.generation - p.wind_emb - p.solar
p["peak"] = p.groupby("gbdate").demand.transform("max")
p = p.dropna(subset=["day_ahead", "gas_ttf"])

out = []
for T in pd.date_range(pd.Timestamp("2024-10-01", tz=p.index.tz), p.index.max() - pd.Timedelta(days=2), freq="7D"):
    te = p[(p.index >= T + pd.Timedelta(days=2)) & (p.index < T + pd.Timedelta(days=9))].assign(days_ago=0.0)
    tr_all = p[(p.index < T) & (p.index >= T - pd.Timedelta(days=180))].copy()
    tr_all["days_ago"] = (T - tr_all.index).total_seconds() / 86400
    res = pd.DataFrame(index=te.index)
    for win in (60, 90, 120, 180):
        tr = tr_all[tr_all.days_ago <= win]
        y = tr.day_ahead
        w = np.maximum(1, ((y - y.mean()) / y.std()).abs())
        if win != 60:
            w = w * 0.5 ** (tr.days_ago / 365)
        for g, f in FEATS.items():
            m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, n_jobs=2, random_state=0, verbose=-1)
            res[f"{win}/raw/{g}"] = m.fit(tr[f], y, sample_weight=w).predict(te[f])
    out.append(res)
r = pd.concat(out)
old = pd.read_pickle(f"{D}/e4_preds.pkl")
print("60d reproduces the saved run, max abs diff:", (r["60/raw/base"] - old["60/raw/base"]).abs().max().round(3))
r = r.join(old[["day_ahead", "365/raw/base", "all/raw/base"]])
a = r.day_ahead
wk = r.index.tz_localize(None).to_period("W")
mse = lambda c: ((r[c] - a) ** 2).groupby(wk).mean()
xm = (r.index.month == 12) & (r.index.day >= 24) & (r.index.day <= 31)
win = r.index.month.isin([12, 1, 2])
rows = {}
for c in [c for c in r if c != "day_ahead"]:
    e = r[c] - a
    rm = lambda k: np.sqrt((e[k] ** 2).mean())
    rows[c] = dict(RMSE=rm(e.index), wks_won=(mse(c) < mse("60/raw/base")).mean(), low_recall=(r[c][a <= 10] <= 10).mean(),
                   low_prec=(a[r[c] <= 10] <= 10).mean(), low_err=e[a <= 10].mean(), DecFeb=rm(win),
                   Xmas24=rm(xm & (r.index.year == 2024)), Xmas25=rm(xm & (r.index.year == 2025)),
                   Xmas24_bias=e[xm & (r.index.year == 2024)].mean(), Xmas25_bias=e[xm & (r.index.year == 2025)].mean())
print(len(r), "slots,", (a <= 10).sum(), "at or below 10")
print(pd.DataFrame(rows).T.round(2).to_string())
