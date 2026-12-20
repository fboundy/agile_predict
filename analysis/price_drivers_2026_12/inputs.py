"""Input quality at 2-4 d lead: GB (NESO) vs continental (DE+FR+NL+BE) wind and demand, 31 Oct - 13 Dec.
Continental demand has no stored forecast, so it is a weekly-CV linear model of the as-forecast
Open-Meteo temperature (previous_day2/3 runs) plus hour-of-week. Run on the dev box from this directory."""
import numpy as np, pandas as pd, requests
from sklearn.linear_model import Ridge

D = "data/"
h = pd.read_csv(D + "hourly.csv", index_col=0, parse_dates=True)
fd = pd.read_csv(D + "forecast_data.csv.gz", parse_dates=["date_time"])
fc = pd.read_csv(D + "forecasts.csv", parse_dates=["created_at"]).rename(columns={"id": "forecast_id"})
fd = fd.merge(fc[["forecast_id", "created_at"]])
fd["lead"] = (fd.date_time - fd.created_at).dt.total_seconds() / 86400
fd = fd[(fd.created_at >= "2026-10-31") & fd.lead.between(2, 4)]
f = fd.groupby(fd.date_time.dt.floor("h"))[["bm_wind", "demand", "eu_wind_cf"]].mean()  # mean over issues
f[["bm_wind", "demand"]] /= 1e3  # MW -> GW, as hourly.csv

act = pd.DataFrame({
    "gb_wind": h.WIND, "gb_dem": h.ND,
    "eu_wind": h[["DE_wind", "FR_wind", "NL_wind", "BE_wind"]].sum(axis=1, min_count=4),
    "eu_load": h[["DE_load", "FR_load", "NL_load", "BE_load"]].sum(axis=1, min_count=4),
})
x = f.join(act, how="inner").dropna()

# As-forecast temperature, 2 and 3 days ahead, at population centres (Paris, Lyon, Ruhr, Berlin, Munich, Randstad, Brussels)
PTS = [(48.86, 2.35), (45.76, 4.84), (51.4, 7.0), (52.52, 13.4), (48.14, 11.58), (52.2, 4.6), (50.85, 4.35)]
def temps(var):
    r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", params={
        "latitude": ",".join(str(a) for a, _ in PTS), "longitude": ",".join(str(b) for _, b in PTS),
        "hourly": var, "models": "ecmwf_ifs025", "timezone": "UTC", "timeformat": "unixtime",
        "start_date": "2026-10-25", "end_date": "2026-12-13"}, timeout=120).json()
    t = pd.DataFrame({i: l["hourly"][var] for i, l in enumerate(r)},
                     index=pd.to_datetime(r[0]["hourly"]["time"], unit="s", utc=True))
    return t.mean(axis=1)
x["t_fc"] = ((temps("temperature_2m_previous_day2") + temps("temperature_2m_previous_day3")) / 2).reindex(x.index)
x["t_act"] = temps("temperature_2m").reindex(x.index)
x = x.dropna()

def load_model(tcol):
    """Weekly leave-one-out CV prediction of continental load from temperature + hour-of-week."""
    how = pd.get_dummies(x.index.dayofweek * 24 + x.index.hour, prefix="h").set_index(x.index).astype(float)
    X = how.assign(hdd=(16 - x[tcol]).clip(lower=0), t=x[tcol])
    wk = x.index.isocalendar().week.values
    pred = pd.Series(index=x.index, dtype=float)
    for w in np.unique(wk):
        m = wk == w
        pred[m] = Ridge(alpha=1).fit(X[~m], x.eu_load[~m]).predict(X[m])
    return pred

def calib(fc_, actual):
    """Weekly-CV linear map from a forecast (e.g. capacity factor) to MW, so errors are in MW."""
    wk = x.index.isocalendar().week.values
    out = pd.Series(index=x.index, dtype=float)
    for w in np.unique(wk):
        m = wk == w
        b, a = np.polyfit(fc_[~m], actual[~m], 1)
        out[m] = a + b * fc_[m]
    return out

def score(name, fc_, actual):
    e = fc_ - actual
    dly = pd.DataFrame({"f": fc_, "a": actual}).resample("D").mean().dropna()
    return {"input": name, "mean GW": actual.mean(), "MAE GW": e.abs().mean(),
            "MAE % of mean": 100 * e.abs().mean() / actual.mean(), "r hourly": np.corrcoef(fc_, actual)[0, 1],
            "r daily": np.corrcoef(dly.f, dly.a)[0, 1], "daily MAE GW": (dly.f - dly.a).abs().mean()}

eu_wind_mw = calib(x.eu_wind_cf, x.eu_wind)
eu_load_fc, eu_load_perfect = load_model("t_fc"), load_model("t_act")
rows = [
    score("GB wind (NESO bm_wind)", x.bm_wind, x.gb_wind),
    score("EU wind (eu_wind_cf, calibrated)", eu_wind_mw, x.eu_wind),
    score("GB demand (NESO, ND basis)", x.demand, x.gb_dem),
    score("EU load (temp-forecast model)", eu_load_fc, x.eu_load),
    score("EU load (same model, actual temp)", eu_load_perfect, x.eu_load),
    score("GB resid (demand - wind)", x.demand - x.bm_wind, x.gb_dem - x.gb_wind),
    score("EU resid (load - wind)", eu_load_fc - eu_wind_mw, x.eu_load - x.eu_wind),
]
print(f"hours: {len(x)}  ({x.index.min():%d %b} - {x.index.max():%d %b})")
print(pd.DataFrame(rows).set_index("input").round(2).to_string())

# Is the wind gap forecast error or the 7-point proxy? Same proxy from analysis (actual) weather.
EU_WIND_POINTS = [(53.6, 9.3), (54.6, 9.2), (54.4, 6.6), (52.9, 5.6), (56.0, 8.6), (51.5, 2.8), (50.2, 2.8)]  # = config.utils
def wind_capacity_factor(v):  # = config.utils (importing it needs Django settings)
    v = np.asarray(v, dtype=float)
    return np.where(v >= 25, 0.0, np.clip((v**3 - 27) / (12**3 - 27), 0, 1))
def eu_cf(points, var):
    r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", params={
        "latitude": ",".join(str(a) for a, _ in points), "longitude": ",".join(str(b) for _, b in points),
        "hourly": var, "models": "ecmwf_ifs025", "timezone": "UTC", "timeformat": "unixtime", "wind_speed_unit": "ms",
        "start_date": "2026-10-25", "end_date": "2026-12-13"}, timeout=120).json()
    s = pd.DataFrame({i: l["hourly"][var] for i, l in enumerate(r)}, index=pd.to_datetime(r[0]["hourly"]["time"], unit="s", utc=True))
    return pd.Series(wind_capacity_factor(s).mean(axis=1), index=s.index).reindex(x.index)
# A denser grid over the main onshore/offshore fleets (N Germany, Brandenburg, NL/BE coast, N France)
GRID = EU_WIND_POINTS + [(52.4, 12.5), (53.0, 11.0), (51.8, 8.5), (49.8, 8.0), (53.3, 7.3), (49.5, 3.5),
                         (48.3, 1.5), (47.5, -1.5), (50.5, 4.5), (52.0, 14.0), (54.2, 12.0), (50.9, 10.0)]
for name, pts, var in [("7-pt proxy, actual weather", EU_WIND_POINTS, "wind_speed_100m"),
                       ("19-pt grid, actual weather", GRID, "wind_speed_100m"),
                       ("19-pt grid, 2-3 d forecast", GRID, None)]:
    cf = eu_cf(pts, var) if var else (eu_cf(pts, "wind_speed_100m_previous_day2") + eu_cf(pts, "wind_speed_100m_previous_day3")) / 2
    ok = cf.notna()
    print(score(name, calib(cf.fillna(cf.mean()), x.eu_wind)[ok], x.eu_wind[ok]))
