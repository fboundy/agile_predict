"""Should the capacity input come from Elexon for good? (docs/PRICE_DRIVERS_2026_12.md §10)

Walk forward as in replay.py. Each variant trains AND predicts on its own version of the input, as published at
each forecast's issue time: NESO's file as stored, Elexon surplus + peak demand, Elexon surplus alone, or none.
Run on the dev box: .venv/bin/python manage.py shell < analysis/bias_2026_12/capacity.py
"""
import numpy as np, pandas as pd, requests
from prices.forecast_features import build_forecast_frame, build_training_data, latest_prediction_features, resolve_feature_columns, select_daily_training_forecasts
from prices.management.commands.update import fit_day_ahead_ensemble, predict_day_ahead_ensemble
from prices.models import ForecastData, Forecasts, PriceHistory

def fetch(name):
    out = []
    for d in pd.date_range("2026-10-18", pd.Timestamp.now(), freq="7D"):
        r = requests.get(f"https://data.elexon.co.uk/bmrs/api/v1/datasets/{name}/stream", timeout=120,
                         params={"publishDateTimeFrom": f"{d:%Y-%m-%dT00:00Z}", "publishDateTimeTo": f"{d + pd.Timedelta('6D23h59min'):%Y-%m-%dT%H:%MZ}"})
        r.raise_for_status(); out += r.json()
    x = pd.DataFrame(out); x["publishTime"] = pd.to_datetime(x.publishTime, utc=True); x["Date"] = pd.to_datetime(x.forecastDate, utc=True)
    return x.sort_values("publishTime")

sur, dem = fetch("OCNMFD"), fetch("NDFD")
FEATS = resolve_feature_columns("full_fr_eu")
every = pd.DataFrame(list(Forecasts.objects.values()))
_, ff = build_forecast_frame(pd.DataFrame(list(ForecastData.objects.filter(forecast_id=every.id.max()).values())), every)
daily = select_daily_training_forecasts(ff)
keep = ["forecast_id", "date_time", "solar", "emb_wind", "demand", "bm_wind", "nuclear", "gas_ttf", "fr_nuclear", "dispatchable_capacity", "fr_wind", "fr_rad", "eu_wind_cf", "day_ahead"]
df, _ = build_forecast_frame(pd.DataFrame(list(ForecastData.objects.filter(forecast_id__in=list(daily.index)).values(*keep))), every)
prices = pd.DataFrame(list(PriceHistory.objects.filter(date_time__gte="2026-09-01T00:00Z").values("date_time", "day_ahead"))).set_index("date_time").sort_index()
def known(x, t, c):
    x = x[(x.publishTime <= t) & (x.publishTime > t - pd.Timedelta("3D"))].drop_duplicates("Date", keep="last")
    return x.set_index("Date")[c].astype(float)
df["elexon_supply"] = np.nan; df["elexon_surplus"] = np.nan
for fid, t in daily.created_at.items():
    m = df.forecast_id == fid; day = df.index[m].tz_convert("UTC").normalize(); s = known(sur, t, "surplus")
    df.loc[m, "elexon_surplus"] = s.reindex(day).values
    df.loc[m, "elexon_supply"] = (s + known(dem, t, "demand")).reindex(day).values
print("coverage", df[["dispatchable_capacity", "elexon_supply", "elexon_surplus"]].notna().mean().round(3).to_dict())
rest = [f for f in FEATS if f != "dispatchable_capacity"]
V = {"neso": FEATS, "elexon_supply": rest + ["elexon_supply"], "elexon_surplus": rest + ["elexon_surplus"], "none": rest}
out = []
for fid, t in daily.created_at[daily.created_at >= "2026-11-10"].items():
    past = df[df.created_at < t].copy(); past["days_ago"] = (t - past.created_at).dt.total_seconds() / 86400
    ke = t.normalize() + pd.Timedelta(hours=47); fc = df[df.forecast_id == fid].assign(days_ago=0); fc = fc[fc.index >= ke]
    res = pd.DataFrame({"issued": t}, index=fc.index)
    for n, f in V.items():
        X, y = build_training_data(past, daily[daily.created_at < t], prices[prices.index < ke], f, 60)
        res[n] = predict_day_ahead_ensemble(fit_day_ahead_ensemble(X, y, np.maximum(1.0, ((y - y.mean()) / y.std()).abs())), latest_prediction_features(fc, f))
    out.append(res)
r = pd.concat(out); r["act"] = r.index.map(prices.day_ahead); r = r.dropna(subset=["act"])
r["lb"] = pd.cut((r.index - pd.DatetimeIndex(r.issued)).total_seconds() / 86400, [0, 4, 8, 15], labels=["1-4", "4-8", "8+"]).astype(str)
r["per"] = np.where(r.index < pd.Timestamp("2026-12-07", tz="UTC"), "1 to 6 Dec", "2 from 7 Dec"); print(len(r), "slots")
for nm, f in (("MAE", lambda e: e.abs().mean()), ("RMSE", lambda e: (e**2).mean() ** 0.5), ("bias", lambda e: e.mean())):
    print(nm); print(pd.DataFrame({c: (r[c] - r.act).groupby([r.per, r.lb]).apply(f) for c in V}).T.assign(all=[f(r[c] - r.act) for c in V]).round(1).to_string())
wk = r.index.tz_convert("Europe/London").tz_localize(None).to_period("W").start_time.date
print(pd.DataFrame({c: (r[c] - r.act).abs().groupby(wk).mean() for c in V}).round(1).to_string())
day = r.index.tz_convert("Europe/London").date; r = r.reset_index(drop=True); full = r.groupby(["issued", day]).act.transform("size") == 48; q = r[full]; d2 = day[full]
print("extra cost of 6 picked slots", {c: round(q.groupby(["issued", d2]).apply(lambda g: g.act[g[c].nsmallest(6).index].mean() - g.act.nsmallest(6).mean(), include_groups=False).mean(), 2) for c in V})
