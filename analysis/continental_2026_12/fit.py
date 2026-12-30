"""Fit the continental load and wind models used by prices/continental.py, from the feature search's reference
(features/scripts/cl.py). Needs `pip install holidays` somewhere on the path; the app itself does not.

Usage: python analysis/continental_2026_12/fit.py ENTSOE_HOURLY_CSV EU_WEATHER_CSV
Inputs: hourly ENTSO-E actuals (MW) and the archived short-lead eu_temp and eu_wind_grid, both from March 2024.
"""
import json
import sys

import holidays
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from prices.continental import LOAD_COLS, MODEL_DIR, WIND_COLS, weather_features

read = lambda p: pd.read_csv(p, index_col=0).pipe(lambda d: d.set_axis(pd.to_datetime(d.index, utc=True)))
e, w = read(sys.argv[1]), read(sys.argv[2]).resample("1h").mean().reindex(read(sys.argv[1]).index)
# NL solar and onshore wind and BE offshore wind are incomplete on ENTSO-E, so the last two are left out of wind.
load = e[[c for c in e if c.endswith("_load_mw")]].sum(axis=1, min_count=4) / 1000
wind = e[["FR_wind_onshore_mw", "DELU_wind_onshore_mw", "DELU_wind_offshore_mw", "NL_wind_offshore_mw", "BE_wind_onshore_mw"]].sum(axis=1, min_count=5) / 1000
years = range(2024, 2029)
cal = [holidays.country_holidays(c, years=years) for c in ("DE", "FR", "NL", "BE")]
hol = {f"{d:%Y-%m-%d}": n for d in pd.date_range("2024-01-01", "2028-12-31") if (n := sum(d.date() in c for c in cal))}
X = weather_features(e.index, w.eu_temp.to_numpy(), w.eu_temp.rolling(24, min_periods=12).mean().to_numpy(), w.eu_wind_grid.to_numpy(), hol)
end = e.index.max() - pd.Timedelta("9D")


def fit(y, cols, leaves, before):
    ok = (X.index < before) & y.notna() & X[cols].notna().all(axis=1)
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=leaves, verbose=-1, n_jobs=1, random_state=0).fit(X.loc[ok, cols], y[ok])


MODEL_DIR.mkdir(exist_ok=True)
(MODEL_DIR / "holidays.json").write_text(json.dumps({d: n for d, n in hol.items() if d >= "2026-10"}))
for name, y, cols, leaves in (("load", load, LOAD_COLS, 24), ("wind", wind, WIND_COLS, 8)):
    cut = end - pd.Timedelta("61D")
    m, q = fit(y, cols, leaves, cut), (X.index >= cut) & (X.index < end) & y.notna()
    err = m.predict(X.loc[q, cols]) - y[q]
    print(f"{name}: last 61 days held out, MAE {err.abs().mean():.1f} GW, bias {err.mean():+.1f}, mean {y[q].mean():.1f}, r {np.corrcoef(m.predict(X.loc[q, cols]), y[q])[0, 1]:.3f}")
    fit(y, cols, leaves, end).booster_.save_model(MODEL_DIR / f"{name}.txt")
