"""Why do forecasts run high after 7 December, and which training change fixes it?

Walk forward over the forecasts stored on dev: for each day's training-slot forecast F, train on the
forecasts made before F with prices known at F, then predict F's own stored inputs. Variants share rows
and features, so compare them with each other and with "live", the raw output published at the time.
Run on the dev box: .venv/bin/python manage.py shell < analysis/bias_2026_12/replay.py
"""
import numpy as np
import pandas as pd
from prices.forecast_features import build_forecast_frame, build_training_data, latest_prediction_features, resolve_feature_columns, select_daily_training_forecasts
from prices.management.commands.update import fit_day_ahead_ensemble, predict_day_ahead_ensemble
from prices.models import ForecastData, Forecasts, PriceHistory

OUT = "/tmp/bias_replay.pkl"
FEATS = resolve_feature_columns("full_fr_eu")
GAS_OFFSET = 12  # £/MWh, docs/FORECAST_REVIEW_2026_11.md: price / (TTF + 12)

every = pd.DataFrame(list(Forecasts.objects.values()))
_, ff = build_forecast_frame(pd.DataFrame(list(ForecastData.objects.filter(forecast_id=every.id.max()).values())), every)
daily = select_daily_training_forecasts(ff)
keep = ["forecast_id", "date_time", "solar", "emb_wind", "demand", "bm_wind", "nuclear", "gas_ttf", "fr_nuclear",
        "dispatchable_capacity", "fr_wind", "fr_rad", "eu_wind_cf", "day_ahead", "day_ahead_extra_trees"]
raw = pd.DataFrame(list(ForecastData.objects.filter(forecast_id__in=list(daily.index)).values(*keep)))
raw["live"] = raw.day_ahead_extra_trees.fillna(raw.day_ahead)
df, _ = build_forecast_frame(raw.drop(columns="day_ahead_extra_trees"), every)
prices = pd.DataFrame(PriceHistory.objects.filter(date_time__gte="2026-09-01").values("date_time", "day_ahead")).set_index("date_time")

out = []
for fid, t in daily.created_at[daily.created_at >= "2026-11-10"].items():
    past = df[df.created_at < t].copy()
    past["days_ago"] = (t - past.created_at).dt.total_seconds() / 86400
    known_end = t.normalize() + pd.Timedelta(hours=47)
    X, y = build_training_data(past, daily[daily.created_at < t], prices[prices.index < known_end], FEATS, 60)
    fc = df[df.forecast_id == fid].assign(days_ago=0)
    fc = fc[fc.index >= known_end]
    P = latest_prediction_features(fc, FEATS)
    tail = lambda v: np.maximum(1.0, ((v - v.mean()) / v.std()).abs())
    level, level_fc = X.gas_ttf + GAS_OFFSET, P.gas_ttf + GAS_OFFSET
    age = X.days_ago
    res = pd.DataFrame({"issued": t, "live": fc.live}, index=fc.index)
    for name, target, w, scale in (
        ("base", y, tail(y), 1.0),
        ("flat_weights", y, tail(y) * 0 + 1, 1.0),
        ("recent14", y, tail(y) * 0.5 ** (age / 14), 1.0),
        ("recent30", y, tail(y) * 0.5 ** (age / 30), 1.0),
        ("gas", y / level, tail(y / level), level_fc),
        ("gas_recent14", y / level, tail(y / level) * 0.5 ** (age / 14), level_fc),
    ):
        res[name] = predict_day_ahead_ensemble(fit_day_ahead_ensemble(X, target, w), P) * scale
    out.append(res)
    pd.concat(out).to_pickle(OUT)
    print(t, len(X), len(res), flush=True)
