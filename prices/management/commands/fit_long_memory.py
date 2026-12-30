"""Refit the long-memory price model (prices/long_memory.py). Dev crontab, weekly.

The first run downloads everything since March 2024; later runs refetch the last 3 weeks into logs/long_memory/panel.csv.gz.
A source that fails leaves its old rows alone, and the previous model stays if there is nothing to fit.
"""
import json
import time
from xml.etree import ElementTree as ET

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from prices.long_memory import DATA_DIR, FEATURES, GAS_OFFSET_GBP, add_calendar
from prices.models import PriceHistory

START = pd.Timestamp("2024-03-05", tz="UTC")
ZONES = {"FR": "10YFR-RTE------C", "DELU": "10Y1001A1001A82H", "NL": "10YNL----------L", "BE": "10YBE----------2"}
# NL solar and onshore wind and BE offshore wind are incomplete on ENTSO-E; same choice as the continental models.
WIND = [("FR", "B19"), ("DELU", "B19"), ("DELU", "B18"), ("NL", "B18"), ("BE", "B19")]
STEP = {"PT60M": 60, "PT30M": 30, "PT15M": 15}


def entsoe(start, end, **params):
    """Hourly means of one ENTSO-E series in GW, or None after three failures."""
    for attempt in range(3):
        try:
            r = requests.get("https://web-api.tp.entsoe.eu/api", timeout=180, params={
                "securityToken": settings.ENTSOE_API_KEY, "processType": "A16",
                "periodStart": f"{start:%Y%m%d%H00}", "periodEnd": f"{end:%Y%m%d%H00}", **params})
            r.raise_for_status()
            break
        except Exception as exc:
            error = type(exc).__name__  # not the message, which quotes the URL and its key
            time.sleep(10 * (attempt + 1))
    else:
        print(f"ENTSO-E {params} failed: {error}")
        return None
    parts = []
    for ts in ET.fromstring(r.content).findall(".//{*}TimeSeries"):
        if params["documentType"] == "A75" and ts.find("{*}inBiddingZone_Domain.mRID") is None:
            continue  # consumption
        for p in ts.findall("{*}Period"):
            t0, t1 = (pd.Timestamp(p.findtext("{*}timeInterval/{*}" + k)) for k in ("start", "end"))
            step = pd.Timedelta(minutes=STEP[p.findtext("{*}resolution")])
            s = pd.Series({t0 + step * (int(x.findtext("{*}position")) - 1): float(x.findtext("{*}quantity")) for x in p.findall("{*}Point")})
            if ts.findtext("{*}curveType") == "A03":  # leaves out repeated values
                s = s.reindex(pd.date_range(t0, t1 - step, freq=step)).ffill()
            parts.append(s)
    return pd.concat(parts).groupby(level=0).mean().resample("1h").mean() / 1000 if parts else None


def continental(start, end):
    """Load less wind, GW; missing wherever any of its parts is."""
    load = [entsoe(start, end, documentType="A65", outBiddingZone_Domain=z) for z in ZONES.values()]
    wind = [entsoe(start, end, documentType="A75", in_Domain=ZONES[z], psrType=t) for z, t in WIND]
    if any(s is None for s in load + wind):
        return pd.Series(dtype=float)
    return pd.concat(load, axis=1).sum(axis=1, min_count=len(load)) - pd.concat(wind, axis=1).sum(axis=1, min_count=len(wind))


def gb(start, end):
    """National demand (Elexon) and the generation mix (NESO), MW, hourly."""
    sql = (f'SELECT "DATETIME","NUCLEAR","WIND","WIND_EMB","SOLAR" FROM "f93d1835-75bc-43e5-84ad-12472b180a98" '
           f"WHERE \"DATETIME\" >= '{start:%Y-%m-%d}' AND \"DATETIME\" < '{end:%Y-%m-%d}' ORDER BY \"DATETIME\" LIMIT 20000")
    r = requests.get("https://api.neso.energy/api/3/action/datastore_search_sql", params={"sql": sql}, timeout=120)
    r.raise_for_status()
    mix = pd.DataFrame(r.json()["result"]["records"])
    mix = mix.set_index(pd.to_datetime(mix.pop("DATETIME"), utc=True)).astype(float).resample("1h").mean()
    demand = []
    for a in pd.date_range(start, end, freq="28D"):
        r = requests.get("https://data.elexon.co.uk/bmrs/api/v1/demand/outturn/stream", timeout=120, params={
            "settlementDateFrom": f"{a:%Y-%m-%d}", "settlementDateTo": f"{min(a + pd.Timedelta('27D'), end):%Y-%m-%d}"})
        r.raise_for_status()
        demand += r.json()
    demand = pd.DataFrame(demand).drop_duplicates("startTime")
    demand = demand.set_index(pd.to_datetime(demand["startTime"], utc=True))["initialDemandOutturn"].astype(float).resample("1h").mean()
    return mix.rename(columns={"NUCLEAR": "nuclear", "WIND": "wind", "WIND_EMB": "emb_wind", "SOLAR": "solar"}).assign(demand=demand)


def yahoo(symbol):
    r = requests.get(f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}", headers={"User-Agent": "Mozilla/5.0"}, timeout=30,
                     params={"period1": int((START - pd.Timedelta("10D")).timestamp()), "period2": int(time.time()), "interval": "1d"})
    r.raise_for_status()
    j = r.json()["chart"]["result"][0]
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("Europe/London").date).dropna()
    s = s[~s.index.duplicated(keep="last")]
    return s.set_axis(pd.to_datetime(s.index)).asfreq("D").ffill()


def training_frame(panel, prices, gas_gbp):
    """Model inputs and target from hourly actuals. gas_gbp: daily closes; a row uses the close two days earlier,
    the newest one known when its price was forecast a day ahead."""
    df = add_calendar(panel.assign(price=prices).dropna())
    day = df.index.tz_convert("Europe/London").tz_localize(None).normalize()
    df["resid_demand"] = df["demand"] - df["wind"] - df["nuclear"]
    by_day = df.groupby(day)
    df["peakd"], df["crd"] = by_day["demand"].transform("max"), by_day["crh"].transform("mean")
    df["rd_mean"], df["rd_min"] = by_day["resid_demand"].transform("mean"), by_day["resid_demand"].transform("min")
    gas = gas_gbp.reindex(pd.date_range(gas_gbp.index[0], day.max())).ffill().shift(2)
    df["target"] = df["price"] / (gas.reindex(day).to_numpy() + GAS_OFFSET_GBP)
    return df[by_day["price"].transform("size") >= 20].dropna(subset=["target"])


def fit(df):
    age = (df.index.max() - df.index).total_seconds().to_numpy() / 86400
    return lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=24, min_child_samples=30, colsample_bytree=0.8, subsample=0.8,
                             subsample_freq=1, n_jobs=1, verbose=-1, random_state=0).fit(df[FEATURES], df["target"], sample_weight=0.5 ** (age / 365))


class Command(BaseCommand):
    help = "Refit the long-memory price model on public actuals since March 2024 (dev trial)"

    def handle(self, *args, **options):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path, end = DATA_DIR / "panel.csv.gz", pd.Timestamp.now(tz="UTC").normalize()
        columns = ["demand", "wind", "emb_wind", "solar", "nuclear", "crh"]
        panel = pd.read_csv(path, index_col=0) if path.exists() else pd.DataFrame(columns=columns, dtype=float)
        panel.index = pd.to_datetime(panel.index, utc=True)
        start = end - pd.Timedelta("21D") if len(panel) else START
        for a in pd.date_range(start, end - pd.Timedelta("1D"), freq="180D"):
            b = min(a + pd.Timedelta("180D"), end)
            for name, source in (("GB", gb), ("continental", lambda a, b: continental(a, b).rename("crh").to_frame())):
                try:
                    new = source(a, b)
                except Exception as exc:
                    self.stderr.write(f"{name} {a:%Y-%m-%d} failed: {type(exc).__name__}")
                    continue
                panel = new.combine_first(panel)[columns]
        panel = panel[panel.index >= START]
        panel.round(4).to_csv(path)

        prices = pd.Series(dict(PriceHistory.objects.filter(date_time__gte=START).values_list("date_time", "day_ahead")), dtype=float)
        eur_gbp = yahoo("EURGBP=X")
        ttf = yahoo("TTF=F")
        df = training_frame(panel, prices.resample("1h").mean(), ttf * eur_gbp.reindex(ttf.index).ffill())
        if len(df) < 15000:
            raise CommandError(f"Only {len(df)} hours to train on; keeping the previous model")
        held = df.index >= df.index.max() - pd.Timedelta("14D")
        test, model = df[held], fit(df[~held])
        scale = test["price"] / test["target"]
        err = model.predict(test[FEATURES]) * scale - test["price"]
        fit(df).booster_.save_model(DATA_DIR / "model.txt")
        (DATA_DIR / "meta.json").write_text(json.dumps({"trained_to": str(df.index.max()), "eur_gbp": float(eur_gbp.iloc[-1])}))
        self.stdout.write(f"Fitted on {len(df)} hours, {df.index.min():%Y-%m-%d} to {df.index.max():%Y-%m-%d %H:%M}; "
                          f"last 14 days held out, on actual inputs: MAE {err.abs().mean():.1f}, bias {err.mean():+.1f} £/MWh")
