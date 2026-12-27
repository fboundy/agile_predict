"""Score replay.py's variants, alone and with a level correction, by period and lead.

Level correction "+lvl": subtract K x the variant's own median miss over the last 7 days of known prices,
using only its forecasts issued earlier at up to 4 days' lead, so it could have been applied live.
Run on the dev box: .venv/bin/python manage.py shell < analysis/bias_2026_12/score.py
"""
import numpy as np
import pandas as pd
from config.utils import day_ahead_to_agile
from prices.models import PriceHistory

r = pd.read_pickle("/tmp/bias_replay.pkl").rename_axis("t").reset_index()
price = pd.Series(dict(PriceHistory.objects.filter(date_time__gte="2026-11-01").values_list("date_time", "day_ahead")))
r["act"] = r.t.map(price)
r["issued"] = pd.to_datetime(r.issued, utc=True)
r["t"] = pd.to_datetime(r.t, utc=True)
r = r.dropna(subset=["act"])
r["lead"] = (r.t - r.issued).dt.total_seconds() / 86400
V = [c for c in r if c not in ("t", "issued", "act", "lead")]
fixes = {(v, k): pd.Series(0.0, index=r.index) for v in V for k in (0.5, 1.0)}
for i, g in r.groupby("issued"):
    end = i.tz_convert("Europe/London").normalize() + pd.Timedelta(hours=47)
    h = r[(r.issued < i) & (r.t < end) & (r.t >= end - pd.Timedelta(days=7)) & (r.lead <= 4)]
    if h.t.dt.date.nunique() < 4:
        continue
    for v in V:
        for k in (0.5, 1.0):
            fixes[v, k][g.index] = k * (h[v] - h.act).median()
for (v, k), f in fixes.items():
    r[f"{v}+lvl{k}"] = r[v] - f
cols = [c for v in V for c in (v, f"{v}+lvl0.5", f"{v}+lvl1.0")]
day = r.t.dt.tz_convert("Europe/London").dt.date
r["per"] = np.where(r.t < "2026-12-07", "1 to 6Dec", "2 from 7Dec")
r["lb"] = pd.cut(r.lead, [0, 4, 8, 15], labels=["1-4", "4-8", "8+"]).astype(str)
print(r.groupby(["per", "lb"]).size().to_dict(), r.issued.min(), r.issued.max())
for stat, f in (("MAE £/MWh", lambda e: e.abs().mean()), ("RMSE", lambda e: np.sqrt((e**2).mean())), ("bias", lambda e: e.mean())):
    print(f"\n== {stat}")
    print(pd.DataFrame({c: (r[c] - r.act).groupby([r.per, r.lb]).apply(f) for c in cols}).T.assign(all=[f(r[c] - r.act) for c in cols]).round(1).to_string())
ix = pd.DatetimeIndex(r.t)
print("\n£1/MWh =", day_ahead_to_agile(pd.Series([100.0, 101.0], index=ix[:2]), region="G").diff().iloc[-1].round(3), "p/kWh in region G")
full = r[r.groupby(["issued", day]).t.transform("size") == 48]
d2 = full.t.dt.tz_convert("Europe/London").dt.date
print("\n== extra cost of the 6 slots each picks as cheapest, £/MWh")
print(pd.DataFrame({c: full.groupby(["per", "issued", d2]).apply(lambda g: g.act[g[c].nsmallest(6).index].mean() - g.act.nsmallest(6).mean(), include_groups=False).groupby("per").mean() for c in V}).T.round(1).to_string())
wk = r.t.dt.tz_convert("Europe/London").dt.tz_localize(None).dt.to_period("W").dt.start_time.dt.date
sel = ["live", "base", "recent14", "gas", "gas_recent14", "base+lvl0.5", "gas+lvl0.5", "gas_recent14+lvl0.5", "gas_recent14+lvl1.0"]
print("\n== weekly MAE"); print(pd.DataFrame({c: (r[c] - r.act).abs().groupby(wk).mean() for c in sel}).round(1).to_string())
