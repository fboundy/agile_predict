"""Can a component that extrapolates in residual demand beat trees alone on a 60-day window?

Same panel, weights and weekly walk-forward as window.py (actual drivers, LightGBM alone: compare
variants only). Variants, fixed before running:
  tree    trees with residual demand (what is published now, in form)
  lintree LightGBM linear_tree, same features
  stack   ridge on a few physical drivers, trees on what it leaves
  hinge   the same with a convex residual-demand curve (hinges at window quantiles)
  edge    trees, plus slope x distance once residual demand leaves the window's 1-99% range; slope from
          the outer 20% of the window's residual demand, never negative
Added after the first run: edge_lo / edge_hi (one side only) and edge_half (half the slope).
edge_cap: edge_half with the correction held to one standard deviation of the window's prices (the shadow candidate).
Each is also scored with a 2.2 GW day-level error on test residual demand (+err): the spread between dev's stored 2-4 d
forecasts and the last one within 12 h, 59 days to 22 Dec 2026. An extrapolating model multiplies that error.
Run: python analysis/price_drivers_2026_12/extrapolate.py  (needs lightgbm, pandas, scikit-learn)
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

D = "analysis/forecast_review_2026_11/data"
F = ["hour", "weekend", "solar", "wind_emb", "demand", "peak", "nuclear", "gas_ttf", "eu_wind_cf", "disp_L2", "days_ago", "resid"]
LIN = ["resid", "gas_ttf", "eu_wind_cf", "peak", "weekend"]
p = pd.read_pickle(f"{D}/panel.pkl")
loc = p.index.tz_convert("Europe/London")
p["gbdate"] = loc.tz_localize(None).normalize()
p = p.join(pd.read_pickle(f"{D}/opmr.pkl")[["disp_L2"]], on="gbdate")
p["hour"] = loc.hour + loc.minute / 60
p["weekend"] = (loc.day_of_week >= 5).astype(int)
p["demand"] = p.generation - p.wind_emb - p.solar
p["peak"] = p.groupby("gbdate").demand.transform("max")
p = p.dropna(subset=["day_ahead", "gas_ttf"])
rng = np.random.default_rng(0)
noise = pd.Series(rng.normal(0, 2200, p.gbdate.nunique()), index=p.gbdate.unique())


def trees(**kw):
    return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.8, n_jobs=2, random_state=0, verbose=-1, **kw)


out = []
for T in pd.date_range(pd.Timestamp("2024-10-01", tz=p.index.tz), p.index.max() - pd.Timedelta(days=2), freq="7D"):
    te = p[(p.index >= T + pd.Timedelta(days=2)) & (p.index < T + pd.Timedelta(days=9))].assign(days_ago=0.0)
    tr = p[(p.index < T) & (p.index >= T - pd.Timedelta(days=60))].copy()
    tr["days_ago"] = (T - tr.index).total_seconds() / 86400
    y = tr.day_ahead
    w = np.maximum(1, ((y - y.mean()) / y.std()).abs())
    med = tr[LIN].median()
    knots = tr.resid.quantile([0.1, 0.5, 0.8, 0.95]).to_numpy()
    lin = lambda d: d[LIN].fillna(med)
    hin = lambda d: lin(d).assign(**{f"h{i}": (d.resid.fillna(med.resid) - k).clip(lower=0) for i, k in enumerate(knots)})
    fit = {n: make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(f(tr), y, ridge__sample_weight=w) for n, f in (("stack", lin), ("hinge", hin))}
    left = {n: trees().fit(tr[F], y - fit[n].predict(f(tr)), sample_weight=w) for n, f in (("stack", lin), ("hinge", hin))}
    tree, lintree = trees().fit(tr[F], y, sample_weight=w), trees(linear_tree=True).fit(tr[F], y, sample_weight=w)
    lo, hi, q20, q80 = tr.resid.quantile([0.01, 0.99, 0.2, 0.8])
    slope = lambda s: max(0.0, np.polyfit(tr.resid[s], y[s], 1)[0])
    s_lo, s_hi = slope(tr.resid <= q20), slope(tr.resid >= q80)
    res = pd.DataFrame({"day_ahead": te.day_ahead, "resid": te.resid, "out_lo": te.resid < lo, "out_hi": te.resid > hi,
                        "pr_lo": te.day_ahead < y.min(), "pr_hi": te.day_ahead > y.max()})
    for tag, t in (("", te), ("+err", te.assign(resid=te.resid + te.gbdate.map(noise)))):
        base = tree.predict(t[F])
        res["tree" + tag] = base
        res["lintree" + tag] = lintree.predict(t[F])
        res["stack" + tag] = fit["stack"].predict(lin(t)) + left["stack"].predict(t[F])
        res["hinge" + tag] = fit["hinge"].predict(hin(t)) + left["hinge"].predict(t[F])
        up, down = s_hi * (t.resid - hi).clip(lower=0).fillna(0), s_lo * (lo - t.resid).clip(lower=0).fillna(0)
        res["edge" + tag], res["edge_half" + tag] = base + up - down, base + (up - down) / 2
        res["edge_hi" + tag], res["edge_lo" + tag] = base + up, base - down
        res["edge_cap" + tag] = base + ((up - down) / 2).clip(-y.std(), y.std())
        res["pos" + tag] = np.searchsorted(np.sort(tr.resid.dropna()), t.resid) / tr.resid.notna().sum()  # rank in the window
    out.append(res)
r = pd.concat(out)
r.to_pickle("analysis/price_drivers_2026_12/data/extrapolate.pkl")
a, wk = r.day_ahead, r.index.tz_localize(None).to_period("W")
day = r.index.tz_convert("Europe/London").tz_localize(None).normalize()
dmax = a.groupby(day).max()
spike = dmax >= dmax.quantile(0.95)
thr = dmax.quantile(0.95)
print(len(r), "slots; spike-day threshold", round(thr))
print("share of slots, %:", (r[["out_lo", "out_hi", "pr_lo", "pr_hi"]].mean() * 100).round(1).to_dict())
print("priced above the window's max: residual demand also above its range in %.0f%%" % (100 * r.out_hi[r.pr_hi].mean()))
print("priced below the window's min: residual demand also below its range in %.0f%%" % (100 * r.out_lo[r.pr_lo].mean()))
rows = {}
for c in [c for c in r if c.split("+")[0] in ("tree", "lintree", "stack", "hinge", "edge", "edge_half", "edge_hi", "edge_lo", "edge_cap")]:
    ref = "tree+err" if "+" in c else "tree"
    e, rm = r[c] - a, lambda k: np.sqrt(((r[c] - a)[k] ** 2).mean())
    mse = lambda n: ((r[n] - a) ** 2).groupby(wk).mean()
    pk = r[c].groupby(day).max()
    rows[c] = dict(RMSE=rm(a.notna()), MAE=e.abs().mean(), wks_won=(mse(c) < mse(ref))[mse(c) != mse(ref)].mean(), RMSE_out_lo=rm(r.out_lo), bias_out_lo=e[r.out_lo].mean(),
                   RMSE_out_hi=rm(r.out_hi), bias_out_hi=e[r.out_hi].mean(), low_recall=(r[c][a <= 10] <= 10).mean(), low_prec=(a[r[c] <= 10] <= 10).mean(),
                   spike_err=(pk - dmax)[spike].mean(), caught=(pk[spike] >= thr).mean(), false=(pk[~spike] >= thr).sum(), min=r[c].min(), max=r[c].max())
pd.set_option("display.width", 250)
print("actual range", a.min(), a.max())
print(pd.DataFrame(rows).T.round(2).to_string())
