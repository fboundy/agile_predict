"""Test what drove GB day-ahead prices Sep - Dec 2026, and how the issued forecasts went wrong.

Run on the dev box after extract.py and fetch.py:
  .venv/bin/python -I analysis/price_drivers_2026_12/drivers.py analysis/price_drivers_2026_12/data
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
CARBON = 0.184 * (60 + 18)  # £/MWh thermal: gas emission factor x (UKA ~£60 + carbon price support £18)

h = pd.read_csv(f"{D}/hourly.csv", index_col=0); h.index = pd.to_datetime(h.index, utc=True)
pr = pd.read_csv(f"{D}/prices.csv", parse_dates=["date_time"]).set_index("date_time").day_ahead
pr.index = pd.to_datetime(pr.index, utc=True)
h = h.join(pr.resample("1h").mean().rename("gb_price"), how="inner").dropna(subset=["gb_price", "ttf_gbp"])
h["gas_cost"] = h.ttf_gbp + CARBON           # fuel + carbon per MWh thermal
h["ratio"] = h.gb_price / h.gas_cost          # implied heat rate (2.0 = a 50%-efficient CCGT sets the price)
h["resid"] = h.ND - h.WIND - h.NUCLEAR        # GW the rest of the system must cover
h["cont_wind"] = h[["FR_wind", "DE_wind", "NL_wind", "BE_wind"]].sum(axis=1, min_count=4)
h["cont_load"] = h[["FR_load", "DE_load", "NL_load", "BE_load"]].sum(axis=1, min_count=4)
h["cont_resid"] = h.cont_load - h.cont_wind  # continental load the wind doesn't cover
h["cont_price"] = h[["FR_price", "NL_price", "BE_price"]].mean(axis=1)
loc = h.index.tz_convert("Europe/London")
h["month"] = loc.strftime("%Y-%m"); h["gbdate"] = loc.tz_localize(None).normalize(); h["hour"] = loc.hour

print("== A. monthly fundamentals (GW, £/MWh) ==")
a = h.groupby("month").agg(price=("gb_price", "mean"), p_min=("gb_price", "min"), p95=("gb_price", lambda s: s.quantile(0.95)),
    sd=("gb_price", "std"), gas=("ttf_gbp", "mean"), heat_rate=("ratio", "median"), wind=("WIND", "mean"), ND=("ND", "mean"),
    nuclear=("NUCLEAR", "mean"), resid=("resid", "mean"), ccgt=("CCGT", "mean"), imports=("ic_net", "mean"),
    cont_wind=("cont_wind", "mean"), cont_load=("cont_load", "mean"), cont_price=("cont_price", "mean"))
a["gb_minus_cont"] = a.price - a.cont_price
print(a.round(2).to_string())

print("\n== B. who sets the price: share of hours by implied heat rate (price / (gas + carbon)) ==")
band = pd.cut(h.ratio, [-np.inf, 1.6, 2.3, 3.0, np.inf], labels=["below gas (<1.6)", "CCGT (1.6-2.3)", "peaker (2.3-3)", "scarcity (>3)"])
print(pd.crosstab(h.month, band, normalize="index").round(2).to_string())

print("\n== C. is the price curve stable once gas is divided out? median heat rate by residual demand (GW) ==")
print(h.pivot_table(index=pd.cut(h.resid, [0, 10, 14, 18, 22, 26, 30, 40]), columns="month", values="ratio", aggfunc="median", observed=True).round(2).to_string())
print("hours per bin:"); print(pd.crosstab(pd.cut(h.resid, [0, 10, 14, 18, 22, 26, 30, 40]), h.month).to_string())


def r2(d, y, cols):
    X = np.column_stack([np.ones(len(d))] + [d[c] for c in cols]); b, *_ = np.linalg.lstsq(X, d[y], rcond=None)
    return round(1 - (d[y] - X @ b).var() / d[y].var(), 3), dict(zip(cols, np.round(b[1:], 3)))


print("\n== D. how much does each driver explain? hourly OLS on price and on heat rate ==")
d = h.dropna(subset=["cont_wind", "cont_price", "cont_resid"])
for y in ("gb_price", "ratio"):
    for cols in (["ttf_gbp"], ["resid"], ["ttf_gbp", "resid"], ["ttf_gbp", "resid", "cont_wind"], ["ttf_gbp", "resid", "cont_wind", "NUCLEAR"], ["ttf_gbp", "resid", "cont_resid"], ["ttf_gbp", "resid", "cont_load", "cont_wind"], ["ttf_gbp", "resid", "cont_price"]):
        if y == "ratio" and "ttf_gbp" in cols:
            cols = [c for c in cols if c != "ttf_gbp"] or ["resid"]
        print(f"  {y:8s} ~ {' + '.join(cols):40s}", *r2(d, y, cols))
print("  by month, R2 of ratio ~ resid | + cont_wind | + cont_resid | + cont_price:")
for m, g in d.groupby("month"):
    print(f"   {m}", r2(g, "ratio", ["resid"])[0], r2(g, "ratio", ["resid", "cont_wind"])[0], r2(g, "ratio", ["resid", "cont_resid"]), r2(g, "ratio", ["resid", "cont_price"])[0])

print("\n== E. continental coupling ==")
c = d.groupby("month").apply(lambda g: pd.Series({"corr_gb_cont": g.gb_price.corr(g.cont_price), "share_gb_above": (g.gb_price > g.cont_price).mean(),
    "mean_spread": (g.gb_price - g.cont_price).mean(), "corr_spread_imports": (g.gb_price - g.cont_price).corr(g.ic_net)}))
print(c.round(2).to_string())

print("\n== F. named days (daily means; peak = max hourly price) ==")
days = h.groupby("gbdate").agg(price=("gb_price", "mean"), peak=("gb_price", "max"), low=("gb_price", "min"), gas=("ttf_gbp", "mean"), wind=("WIND", "mean"),
    wind_min=("WIND", "min"), ND=("ND", "mean"), resid_max=("resid", "max"), nuclear=("NUCLEAR", "mean"), imports=("ic_net", "mean"),
    cont_wind=("cont_wind", "mean"), cont_price=("cont_price", "mean"))
print(days.loc["2026-11-05":"2026-11-10"].round(1).to_string())
print(days.loc["2026-11-23":"2026-12-03"].round(1).to_string())
days.to_csv(f"{D}/days.csv")

print("\n== G. issued dev forecasts at 2-4 d lead ==")
ff = pd.read_csv(f"{D}/forecasts.csv", index_col="id"); ff["created_at"] = pd.to_datetime(ff.created_at, utc=True, format="mixed")
fd = pd.read_csv(f"{D}/forecast_data.csv.gz"); fd["date_time"] = pd.to_datetime(fd.date_time, utc=True)
fd = fd.join(ff.created_at, on="forecast_id").join(pr.rename("actual"), on="date_time", how="inner")
fd["lead"] = (fd.date_time - fd.created_at).dt.total_seconds() / 86400
fd = fd[(fd.lead >= 2) & (fd.lead < 4)].copy()
fd["err"] = fd.day_ahead - fd.actual
fl = fd.date_time.dt.tz_convert("Europe/London")
fd["gbdate"] = fl.dt.tz_localize(None).dt.normalize(); fd["month"] = fl.dt.strftime("%Y-%m")
# Naive benchmark: the same clock time on the last day whose price was known when the forecast was made.
known = pr.copy()
fd["naive"] = [known.get(t - pd.Timedelta(days=int(np.ceil(l)))) for t, l in zip(fd.date_time, fd.lead)]
g = fd.dropna(subset=["naive"]).groupby("month")
print(pd.DataFrame({"n": g.size(), "rmse": g.apply(lambda s: np.sqrt((s.err ** 2).mean())), "bias": g.err.mean(), "sd_actual": g.actual.std(),
    "corr": g.apply(lambda s: s.day_ahead.corr(s.actual)), "naive_rmse": g.apply(lambda s: np.sqrt(((s.naive - s.actual) ** 2).mean()))}).assign(
    skill=lambda t: 1 - t.rmse / t.naive_rmse).round(2).to_string())

print("\n== H. what explains each day's 2-4 d bias? ==")
gas_hist = h.ttf_gbp.resample("1D").mean()
dly = fd.groupby(["forecast_id", "gbdate"]).agg(bias=("err", "mean"), created=("created_at", "first"), wind_fc=("bm_wind", "mean"),
    demand_fc=("demand", "mean"), nuc_fc=("nuclear", "mean"), cf_fc=("eu_wind_cf", "mean"), n=("err", "size")).reset_index()
dly = dly[dly.n >= 40]
act = days[["wind", "ND", "nuclear", "cont_wind", "gas"]]
dly = dly.join(act, on="gbdate")
dly["wind_err"] = dly.wind_fc / 1000 - dly.wind                 # bm_wind is MW; transmission wind forecast vs metered
dly["demand_err"] = dly.demand_fc / 1000 - dly.ND
dly["gas_move"] = dly.gas - [gas_hist.loc[:c.normalize().tz_convert(None).tz_localize("UTC")].tail(60).mean() for c in dly.created]  # target-day gas vs the 60-day training mean
dly["gas_vs_issue"] = dly.gas - [gas_hist.loc[:c.normalize()].iloc[-1] for c in dly.created]  # gas move between issue and target day
dly = dly.dropna(subset=["wind_err", "demand_err", "gas_move", "cont_wind"])
print(f"{len(dly)} (forecast, day) pairs")
print(dly[["bias", "wind_err", "demand_err", "gas_move", "gas_vs_issue", "cont_wind"]].corr().round(2).bias.to_string())
for cols in (["wind_err"], ["demand_err"], ["gas_move"], ["gas_vs_issue"], ["wind_err", "demand_err"], ["wind_err", "demand_err", "gas_move"],
             ["wind_err", "demand_err", "gas_move", "cont_wind"]):
    print(f"  bias ~ {' + '.join(cols):45s}", *r2(dly, "bias", cols))
print("  by month, mean |wind_err|, mean demand_err, mean gas_move, mean bias:")
dly["month"] = dly.gbdate.dt.strftime("%Y-%m")
print(dly.groupby("month")[["wind_err", "demand_err", "gas_move", "bias"]].agg(lambda s: s.abs().mean() if s.name == "wind_err" else s.mean()).round(2).to_string())
dly.to_csv(f"{D}/daily_bias.csv", index=False)
