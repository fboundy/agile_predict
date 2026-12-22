"""Can the low/high range widen when residual demand is extreme? Uses extrapolate.py's saved predictions.

Central forecast: "tree+err" (as published, with a realistic residual-demand error). Range today: forecast plus the
10th/90th percentile of recent errors, whatever the state of the system. Variants, fixed before running:
  now    10th/90th percentile of the errors known at T from the previous 8 weekly runs
  edge   now, with the full-slope edge correction added to the outer side only
  state  the percentiles taken separately where residual demand ranks in the window's bottom 10%, middle, top 10%
  both   state plus the edge correction
Pinball: average quantile loss of the two ends; lower is better, and it charges for width as well as misses.
Not modelled: the weather-ensemble widening and the split by horizon, both of which the live range has.
Run: python analysis/price_drivers_2026_12/band.py
"""
import numpy as np
import pandas as pd

r = pd.read_pickle("analysis/price_drivers_2026_12/data/extrapolate.pkl")
f, a = r["tree+err"], r.day_ahead
err = a - f
up, down = (r["edge_hi+err"] - f).clip(lower=0), (f - r["edge_lo+err"]).clip(lower=0)
state = pd.cut(r["pos+err"], [-1, 0.1, 0.9, 2], labels=["low", "mid", "high"]).astype(object)
start = r.index[0]
run = (r.index - start) // pd.Timedelta(days=7)
out = []
for k in range(5, run.max() + 1):
    T = start + pd.Timedelta(days=7 * k - 2)                       # targets start two days after the run
    past = (r.index < T) & (r.index >= T - pd.Timedelta(days=56))
    m = run == k
    if not m.any():
        continue
    q = lambda e: np.percentile(e, [10, 90])
    glob = q(err[past])
    by = {s: q(err[past & (state == s)]) if (past & (state == s)).sum() >= 50 else glob for s in ("low", "mid", "high")}
    st = np.array([by.get(s, glob) for s in state[m]])
    o = pd.DataFrame({"a": a[m], "f": f[m], "state": state[m], "out": ((up + down) > 0)[m]})
    for n, lo, hi in (("now", glob[0], glob[1]), ("state", st[:, 0], st[:, 1])):
        o[n + "_lo"], o[n + "_hi"] = f[m] + np.minimum(lo, 0), f[m] + np.maximum(hi, 0)
        w = {"now": "edge", "state": "both"}[n]
        o[w + "_lo"], o[w + "_hi"] = o[n + "_lo"] - down[m], o[n + "_hi"] + up[m]
    out.append(o)
o = pd.concat(out)
day = o.index.tz_convert("Europe/London").tz_localize(None).normalize()
hour = o.index.tz_convert("Europe/London").hour
dmax = pd.Series(day, index=o.index).map(o.a.groupby(day).max())
groups = {"all": o.a.notna(), "resid bottom 10%": o.state == "low", "middle": o.state == "mid", "resid top 10%": o.state == "high",
          "outside window": o.out, "price <= 10": o.a <= 10, "16-19h, spike days": (dmax >= dmax.quantile(0.95)) & (hour >= 16) & (hour < 19)}
pin = lambda y, q, t: np.maximum(t * (y - q), (t - 1) * (y - q))
rows = []
for g, m in groups.items():
    for n in ("now", "edge", "state", "both"):
        x = o[m]
        lo, hi = x[n + "_lo"], x[n + "_hi"]
        rows.append(dict(slots=g, n=len(x), variant=n, inside=((x.a >= lo) & (x.a <= hi)).mean() * 100, below=(x.a < lo).mean() * 100,
                         above=(x.a > hi).mean() * 100, width=(hi - lo).mean(), pinball=(pin(x.a, lo, .1) + pin(x.a, hi, .9)).mean()))
print(pd.DataFrame(rows).set_index(["slots", "variant"]).round(1).to_string())
