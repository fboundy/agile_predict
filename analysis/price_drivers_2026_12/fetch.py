"""Hourly GB fundamentals, continental wind and day-ahead prices, Sep - Dec 2026, for the price-drivers review.

Run on the dev box with .env loaded (needs ENTSOE_API_KEY):
  .venv/bin/python -I analysis/price_drivers_2026_12/fetch.py analysis/price_drivers_2026_12/data
Writes hourly.csv (UTC index). Units: GW, £/MWh (continental prices converted at the daily EURGBP close).
"""
import os, sys, requests, pandas as pd, numpy as np
from xml.etree import ElementTree as ET
START, END = "2026-09-01", (pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta("1D")).strftime("%Y-%m-%d")
TOKEN, OUT = os.environ["ENTSOE_API_KEY"], sys.argv[1]
ZONES = {"FR": "10YFR-RTE------C", "DE": "10Y1001A1001A82H", "NL": "10YNL----------L", "BE": "10YBE----------2"}


def entsoe(params, need_in_zone=False):
    r = requests.get("https://web-api.tp.entsoe.eu/api", timeout=180, params={"securityToken": TOKEN,
        "periodStart": pd.Timestamp(START).strftime("%Y%m%d0000"), "periodEnd": pd.Timestamp(END).strftime("%Y%m%d0000"), **params})
    if not r.text.lstrip().startswith("<?xml"):
        print("ENTSO-E", params, r.status_code, r.text[:200]); return None
    rec = []
    for ts in ET.fromstring(r.text).findall(".//{*}TimeSeries"):
        if need_in_zone and ts.find("{*}inBiddingZone_Domain.mRID") is None:  # skip consumption series
            continue
        for p in ts.findall("{*}Period"):
            t0 = pd.Timestamp(p.find("{*}timeInterval/{*}start").text)
            step = {"PT60M": 60, "PT30M": 30, "PT15M": 15}[p.find("{*}resolution").text]
            val = "{*}quantity" if p.find("{*}Point/{*}quantity") is not None else "{*}price.amount"
            rec += [(t0 + pd.Timedelta(minutes=step * (int(x.find("{*}position").text) - 1)), float(x.find(val).text)) for x in p.findall("{*}Point")]
    if not rec:
        return None
    # A03 curves omit repeated points, so carry the last value forward within the hour grid.
    return pd.DataFrame(rec).groupby(0)[1].mean().resample("15min").ffill(limit=3).resample("1h").mean()


cols = {}
for k, z in ZONES.items():
    w = [entsoe({"documentType": "A75", "processType": "A16", "in_Domain": z, "psrType": p}, True) for p in ("B18", "B19")]
    w = [s for s in w if s is not None]
    cols[f"{k}_wind"] = sum(s.reindex(w[0].index.union(s.index)) .fillna(0) for s in w) / 1000 if w else None
    cols[f"{k}_price_eur"] = entsoe({"documentType": "A44", "in_Domain": z, "out_Domain": z})
    load = entsoe({"documentType": "A65", "processType": "A16", "outBiddingZone_Domain": z})
    cols[f"{k}_load"] = load / 1000 if load is not None else None
cont = pd.DataFrame({k: v for k, v in cols.items() if v is not None})

def yahoo_hourly(symbol):
    j = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}", params={"period1": int(pd.Timestamp(START).timestamp()) - 864000,
        "period2": int(pd.Timestamp(END).timestamp()), "interval": "1d"}, headers={"User-Agent": "Mozilla/5.0"}, timeout=60).json()["chart"]["result"][0]
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=pd.to_datetime(j["timestamp"], unit="s", utc=True).normalize()).dropna()
    return s[~s.index.duplicated()].reindex(pd.date_range(s.index.min(), pd.Timestamp(END, tz="UTC"), freq="1h")).ffill()


fx = yahoo_hourly("EURGBP=X")
cont["ttf_gbp"] = (yahoo_hourly("TTF=F") * fx).reindex(cont.index)  # £/MWh thermal; tracks GB SAP at r 0.996 in 2026
for c in [c for c in cont if c.endswith("_price_eur")]:
    cont[c.replace("_eur", "")] = cont.pop(c) * fx.reindex(cont.index)

fuel, dem = [], []
for m in pd.date_range(START, END, freq="MS"):
    a, b = m.strftime("%Y-%m-%d"), min(m + pd.offsets.MonthEnd(0), pd.Timestamp(END)).strftime("%Y-%m-%d")
    fuel += requests.get("https://data.elexon.co.uk/bmrs/api/v1/datasets/FUELHH/stream", timeout=120, params={"settlementDateFrom": a, "settlementDateTo": b}).json()
    dem += requests.get("https://data.elexon.co.uk/bmrs/api/v1/demand/outturn/stream", timeout=120, params={"settlementDateFrom": a, "settlementDateTo": b}).json()
fuel = pd.DataFrame(fuel).pivot_table(index="startTime", columns="fuelType", values="generation", aggfunc="mean")
fuel.index = pd.to_datetime(fuel.index, utc=True)
dem = pd.DataFrame(dem).drop_duplicates("startTime").set_index("startTime")["initialDemandOutturn"].rename("ND")
dem.index = pd.to_datetime(dem.index, utc=True)
gb = fuel.join(dem, how="inner") / 1000
gb["ic_net"] = gb.filter(like="INT").sum(axis=1)  # + = net import
gb["ic_fr"] = gb[["INTFR", "INTIFA2", "INTELEC"]].sum(axis=1)
gb = gb.drop(columns=[c for c in gb if c.startswith("INT")]).resample("1h").mean()

df = gb.join(cont, how="left")
df.index.name = "time"
df.to_csv(f"{OUT}/hourly.csv")
print(len(df), df.index.min(), df.index.max()); print(df.notna().sum().to_string())
