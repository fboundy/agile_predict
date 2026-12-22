"""Score the shadow candidates against the run's own model (docs/FORECAST_REVIEW_2026_11.md §15).

The rule below was fixed on 11 Nov 2026, before the first live shadow run. Do not add a metric or
move a threshold here after seeing results: a candidate that fails this fails.

Run on the dev box: .venv/bin/python manage.py shell < analysis/forecast_review_2026_11/shadow_score.py
(SHADOW_DIR=<dir> scores another set of run files, e.g. the replay.)
"""
import glob
import os

import numpy as np
import pandas as pd
from prices.models import PriceHistory

D = os.environ.get("SHADOW_DIR", "logs/shadow")
CANDS = ["resid", "surplus", "resid_surplus"]
LATE_CANDS = ["eu_inputs"]                # added 20 Dec 2026; same rule, scored only on runs that carry it
TIGHT_MW, LOW, ALARM = 6000, 20, 300      # tight day: stored NESO surplus under 6 GW; low slot: settles <= 20; alarm: forecast >= 300
NEED_TIGHT, NEED_LOW = 10, 5              # event budget (days)

runs = []
for f in sorted(glob.glob(f"{D}/*.csv")):
    r = pd.read_csv(f, index_col=0, parse_dates=True)
    made = pd.to_datetime(os.path.basename(f)[:-4], format="%Y-%m-%d %H%M").tz_localize("GB")
    lead = (r.index - made).total_seconds() / 86400
    runs.append(r[(lead >= 2) & (lead < 4)].assign(run=made))  # 0-1 d is GB60 passthrough, not the model
r = pd.concat(runs)
p = pd.DataFrame(list(PriceHistory.objects.filter(date_time__gte=r.index.min()).values("date_time", "day_ahead")), columns=["date_time", "day_ahead"]).set_index("date_time").day_ahead
gbday = lambda i: i.tz_convert("GB").tz_localize(None).normalize()
r = r.join(p.rename("actual"), how="inner")
if r.empty:
    raise SystemExit("nothing scored yet: no 2-4 d target has settled")
r["day"] = gbday(r.index)


def score(r, CANDS):
    hour = r.index.tz_convert("GB").hour
    cols = ["base"] + CANDS
    e = r[cols].sub(r.actual, axis=0)

    tight = (hour >= 16) & (hour < 19) & r.day.isin(r.day[r.opmr_national_surplus < TIGHT_MW])
    low = r.actual <= LOW
    ordinary = r.day.map(p.groupby(gbday(p.index)).max()) < ALARM
    by_day = lambda m: e[m].abs().groupby(r.day[m]).mean()
    day_mse, hi, lo = (e ** 2).groupby(r.day).mean(), by_day(tight), by_day(low)
    # days a candidate leaves untouched are not contests; only edge_half ever ties
    won = lambda d: (d[CANDS].lt(d.base, axis=0).sum() / d[CANDS].ne(d.base, axis=0).sum()).reindex(cols)
    t = pd.DataFrame({
        "RMSE": np.sqrt((e ** 2).mean()),
        "days_won": won(day_mse),
        "tight_eve_MAE": e[tight].abs().mean(), "tight_days_won": won(hi),
        "low_slot_mean_fc": r.loc[low, cols].mean(), "low_slot_MAE": e[low].abs().mean(), "low_days_won": won(lo),
        "false_alarms": r[ordinary].groupby(["run", "day"])[cols].max().ge(ALARM).sum(),
    })
    pd.set_option("display.width", 250)
    print(f"{D}: {r.run.nunique()} runs, {r.day.nunique()} target days ({r.day.min():%d %b} - {r.day.max():%d %b}), {len(r)} slot forecasts at 2-4 d")
    print(f"event budget: tight days {len(hi)}/{NEED_TIGHT}, low days {len(lo)}/{NEED_LOW}")
    print(t.round(2).to_string())
    ok = (t.RMSE <= t.RMSE.base) & (t.tight_days_won > 0.5) & (t.low_days_won > 0.5) & (t.false_alarms <= t.false_alarms.base)
    budget = len(hi) >= NEED_TIGHT and len(lo) >= NEED_LOW
    for c in CANDS:
        print(f"{c}: {'PASS' if ok[c] else 'FAIL'}" + ("" if budget else " so far (event budget not met; not a verdict)"))


score(r, CANDS)
for c in LATE_CANDS:
    if c in r and r[c].notna().any():
        print()
        score(r[r[c].notna()], [c])

# Added 22 Dec 2026, before its first run (docs/PRICE_DRIVERS_2026_12.md §7). edge_half is a correction to the
# published model, so "base" here is resid. Range rule: over all slots the quantile loss is no higher than the
# published range's, and it holds more of the slots it widens. Budget: 10 days with a widened slot.
if "edge_half" in r and r.edge_half.notna().any():
    x = r[r.edge_half.notna()]
    print("\nedge_half against the published model (shown as base)")
    score(x.assign(base=x.resid), ["edge_half"])
    x = x[x.day_ahead_low.notna()]
    wide = x.edge != 0
    pin = lambda q, t: np.maximum(t * (x.actual - q), (t - 1) * (x.actual - q))
    res = {}
    for n, e in (("published range", 0 * x.edge), ("edge range", x.edge)):
        lo, hi = x.day_ahead_low + e.clip(upper=0), x.day_ahead_high + e.clip(lower=0)
        inside = x.actual.between(lo, hi)
        res[n] = {"inside": inside.mean(), "inside_widened": inside[wide].mean(), "width": (hi - lo).mean(), "loss": (pin(lo, 0.1) + pin(hi, 0.9)).mean()}
    t = pd.DataFrame(res).T
    print(t.round(3).to_string())
    n, (pub, edge) = x.day[wide].nunique(), (t.iloc[0], t.iloc[1])
    ok = edge.loss <= pub.loss and edge.inside_widened > pub.inside_widened
    print(f"edge range: {'PASS' if ok else 'FAIL'}" + ("" if n >= 10 else f" so far ({n}/10 widened days; not a verdict)"))
