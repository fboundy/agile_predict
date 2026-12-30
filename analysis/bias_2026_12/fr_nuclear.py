"""Does French nuclear earn its place? It is the last 3 days' actual carried forward, not a forecast, and ENTSO-E often
fails to supply it (docs/PRICE_DRIVERS_2026_12.md §12). Walk forward as in replay.py, on both targets.

with: as published. blank: same model, input missing at forecast time. without: never in the model.
Run on the dev box: .venv/bin/python manage.py shell < analysis/bias_2026_12/fr_nuclear.py
"""
import numpy as np, pandas as pd
from prices.forecast_features import build_forecast_frame, build_training_data, latest_prediction_features, resolve_feature_columns, select_daily_training_forecasts
from prices.management.commands.update import GAS_OFFSET, fit_day_ahead_ensemble, predict_day_ahead_ensemble
from prices.models import ForecastData, Forecasts, PriceHistory

F = resolve_feature_columns("full_fr_eu"); N = [f for f in F if f != "fr_nuclear"]
every = pd.DataFrame(list(Forecasts.objects.values()))
_, ff = build_forecast_frame(pd.DataFrame(list(ForecastData.objects.filter(forecast_id=every.id.max()).values())), every)
daily = select_daily_training_forecasts(ff)
keep = ["forecast_id", "date_time", "solar", "emb_wind", "demand", "bm_wind", "nuclear", "gas_ttf", "fr_nuclear", "dispatchable_capacity", "fr_wind", "fr_rad", "eu_wind_cf", "day_ahead"]
df, _ = build_forecast_frame(pd.DataFrame(list(ForecastData.objects.filter(forecast_id__in=list(daily.index)).values(*keep))), every)
prices = pd.DataFrame(list(PriceHistory.objects.filter(date_time__gte="2026-09-01T00:00Z").values("date_time", "day_ahead"))).set_index("date_time").sort_index()
out = []
for fid, t in daily.created_at[daily.created_at >= "2026-11-10"].items():
    past = df[df.created_at < t].copy(); past["days_ago"] = (t - past.created_at).dt.total_seconds() / 86400
    ke = t.normalize() + pd.Timedelta(hours=47); fc = df[df.forecast_id == fid].assign(days_ago=0); fc = fc[fc.index >= ke]
    X, y = build_training_data(past, daily[daily.created_at < t], prices[prices.index < ke], F, 60)
    P = latest_prediction_features(fc, F); res = pd.DataFrame({"issued": t, "had": fc.fr_nuclear.notna()}, index=fc.index)
    for tag, target, scale in (("", y, 1.0), ("gas ", y / (X.gas_ttf + GAS_OFFSET), P.gas_ttf + GAS_OFFSET)):
        w = np.maximum(1.0, ((target - target.mean()) / target.std()).abs()); M = fit_day_ahead_ensemble(X, target, w)
        res[tag + "with"] = predict_day_ahead_ensemble(M, P) * scale
        res[tag + "blank"] = predict_day_ahead_ensemble(M, P.assign(fr_nuclear=np.nan)) * scale
        res[tag + "without"] = predict_day_ahead_ensemble(fit_day_ahead_ensemble(X[N], target, w), P[N]) * scale
    out.append(res)
r = pd.concat(out); r["act"] = r.index.map(prices.day_ahead); r = r.dropna(subset=["act"]); V = [c for c in r if c not in ("issued", "had", "act")]
r["lb"] = pd.cut((r.index - pd.DatetimeIndex(r.issued)).total_seconds() / 86400, [0, 4, 8, 15], labels=["1-4", "4-8", "8+"]).astype(str)
r["per"] = np.where(r.index < pd.Timestamp("2026-12-07", tz="UTC"), "1 to 6 Dec", "2 from 7 Dec"); print(len(r), "slots; input present on", round(r.had.mean(), 2))
for nm, f in (("MAE", lambda e: e.abs().mean()), ("RMSE", lambda e: (e**2).mean() ** 0.5), ("bias", lambda e: e.mean())):
    print(nm); print(pd.DataFrame({c: (r[c] - r.act).groupby([r.per, r.lb]).apply(f) for c in V}).T.assign(all=[f(r[c] - r.act) for c in V]).round(1).to_string())
day = r.index.tz_convert("Europe/London").date; rng = np.random.default_rng(0)
for a, b in (("without", "with"), ("gas without", "gas with")):
    d = ((r[a] - r.act).abs() - (r[b] - r.act).abs()).groupby(day).mean().to_numpy(); n = len(d)
    bs = [d[((rng.integers(0, n, n // 5 + 1)[:, None] + np.arange(5)).ravel() % n)[:n]].mean() for _ in range(3000)]
    print(f"{a} vs {b}: {d.mean():+.2f} £/MWh by target day, 95% [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}], better on {(d < 0).mean():.0%} of {n} days")
r = r.reset_index(drop=True); full = r.groupby(["issued", day]).act.transform("size") == 48; q, d2 = r[full], day[full]
print("extra cost of 6 picked slots", {c: round(q.groupby(["issued", d2]).apply(lambda g: g.act[g[c].nsmallest(6).index].mean() - g.act.nsmallest(6).mean(), include_groups=False).mean(), 2) for c in V})
