# Price drivers review, Sep – Dec 2026

Asked on 13 Dec 2026: what is driving the recent high and hard-to-predict wholesale prices, what are
commentators saying, do their claims hold up in the data, and what should change in AgilePredict?

Scripts: `analysis/price_drivers_2026_12/`. All are run on the dev box, in this order:

1. `extract.py` dumps dev's forecasts at 0–7 d lead, the settled prices, and the external forecasts.
2. `fetch.py` pulls hourly data:
   * Elexon generation by fuel, interconnector flows and national demand.
   * ENTSO-E wind, load and day-ahead prices for FR, DE, NL and BE.
   * TTF and EURGBP closes.
3. `drivers.py`, `compare.py`, `correct.py` and `persist.py` run the tests.

Data dumps are in `data/` (gitignored).

Units: £/MWh day-ahead unless marked p/kWh (Agile G import, VAT 0% since 1 Oct).

* "Gas + carbon" is TTF in £ plus £14.4/MWh thermal, which is 0.184 t/MWh × (UKA ~£60 + carbon price support £18).
* "Heat rate" is price ÷ (gas + carbon). About 2.0 means a 50%-efficient CCGT sets the price.
* "Residual demand" is national demand (ND) − transmission wind − nuclear, from Elexon actuals.

## 1. What the commentators say

| claim | who | sources |
|---|---|---|
| Gas sets the price almost every half hour. Nov day-ahead averaged £200 and never fell below £130 | Modo Energy | [Modo, Nov 2026 BESS](https://modoenergy.com/research/gb-bess-revenues-november-2026-balancing-mechanism-bids-dunkelflaute-virtual-bmus) |
| Gas is expensive: TTF peaked at €104.6 on 31 Oct–1 Nov | trade press, GECF | [AleaSoft](https://aleasoft.com/gas-exceeds-100-electricity-markets-highs-winter/), [FinScans](https://finscans.com/news/2026/11/24/european-gas-prices-surge-163-as-cold-snap-strains-low) |
| — causes: Strait of Hormuz LNG risk, Qatari LNG repairs, Norwegian outages | same as above | same as above |
| — EU storage 63–69% against an 89% five-year average | same as above | same as above |
| Low wind and cold weather cause the spikes: £327 on 2 Dec, wind at 0.7 GW on 9 Nov | market reports, Modo | [Smarter Business 9 Dec](https://smarterbusiness.co.uk/market-reports/uk-energy-market-report-09-december-2026/), [tafs.uz](https://tafs.uz/en/2026/12/04/european-wholesale-electricity-prices-hit-four-year-highs-amid-cold-snap-and-wind-lull) |
| Grid strain: 10 Electricity Margin Notices on 24–27 Nov | NESO, Montel, Modo | [IBTimes](https://www.ibtimes.co.uk/neso-electricity-margin-notices-scottish-grid-constraint-1835636), [Modo EMN](https://modoenergy.com/research/gb-electricity-margin-notices-november-2026-balancing-costs-gas-constraints-bess) |
| — cause: Scottish boundary constraints, not a national shortage | Montel, Modo | same as above |
| Cold, calm continent: continental prices above GB, widest gap since Nov 2022 | Modo | [Modo EMN](https://modoenergy.com/research/gb-electricity-margin-notices-november-2026-balancing-costs-gas-constraints-bess) |
| UK nuclear outages | market roundups | [tilt.now](https://tilt.now/news/story/2026-12-03-uk-wholesale-power-prices-hit-highest-since-2022-as-59pyh4iamcz57ix3xolpylmb8). No dated Nov 2026 outage report found |
| Carbon: UK allowances rising towards EU levels (linking agreed; UKA ~£59–65) | S&P, Energy Aspects | [S&P](https://www.spglobal.com/energy/en/news-research/latest-news/energy-transition/092926-uk-carbon-prices-surge-on-burnham-eu-summit-pledge), [Energy Aspects](https://www.energyaspects.com/resources/insights/eu-uk-ets-linkage-carbon-prices) |
| French wind decides whether a windy GB night goes cheap | an Agile user (this session) | Tested below (§2f) |

## 2. Testing the claims (`drivers.py`)

### 2a. Month by month

| month | price | min | p95 | sd | gas £/MWh th | heat rate | GB wind | ND | nuclear | resid. demand | CCGT | net import | cont. wind | cont. load | cont. price | GB − cont. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Sep | 134 | −6 | 207 | 59 | 64.7 | 1.88 | 9.2 | 23.4 | 3.8 | 10.4 | 6.4 | 1.3 | 23.0 | 117 | 129 | +4 |
| Oct | 146 | −17 | 223 | 57 | 73.1 | 1.83 | 9.7 | 26.1 | 4.5 | 11.8 | 7.4 | 1.7 | 31.1 | 123 | 144 | +2 |
| Nov | 200 | 140 | 274 | 39 | 73.4 | 2.15 | 8.2 | 32.1 | 5.0 | 18.9 | 13.9 | 2.1 | 29.9 | 140 | 189 | +11 |
| Dec 1–12 | 204 | 89 | 337 | 76 | 66.0 | 2.27 | 9.3 | 32.1 | 4.2 | 18.6 | 15.6 | 0.0 | 26.8 | 152 | 219 | −15 |

* **The jump from October to November was not gas.** Gas was flat from October to November and is
  lower in December. Price rose £54 because residual demand rose 7 GW. National demand was up 6 GW
  (winter) while wind was no higher. Gas explains why this winter is dearer than last (TTF is up about
  160% on the year), not the step within the season.
* **Nuclear is not it.** Output was higher in November than in September. December is 0.8 GW lower.
* **Carbon is small.** £5/t on UKA is about £2/MWh on a CCGT.

### 2b. Who sets the price: share of hours by heat rate

| month | below gas (<1.6) | CCGT (1.6–2.3) | peaker (2.3–3) | scarcity (>3) |
|---|---|---|---|---|
| Sep | 30% | 54% | 14% | 1% |
| Oct | 32% | 54% | 13% | 0% |
| Nov | 1% | 63% | 28% | 8% |
| Dec | 2% | 50% | 27% | 20% |

**Confirmed: gas sets the price.** The hours cheaper than gas went from 30% to 1–2% in November. Those
are the cheap Agile slots, and they disappeared. In December, a fifth of hours priced at more than three
times the cost of gas.

### 2c. Once gas is divided out, the price curve barely moves between months

Median heat rate by residual demand. Bins with at least 23 hours:

| residual demand (GW) | Sep | Oct | Nov | Dec |
|---|---|---|---|---|
| 0–10 | 1.51 | 1.41 | 1.87 | 1.82 |
| 10–14 | 1.98 | 1.84 | 1.95 | 1.99 |
| 14–18 | 2.08 | 2.02 | 2.06 | 2.15 |
| 18–22 | 2.31 | 2.27 | 2.22 | 2.29 |
| 22–26 | 2.71 | 2.45 | 2.36 | 2.51 |
| 26–30 | — | 2.66 | 2.78 | 3.25 |
| 30–40 | — | — | 3.06 | 4.36 |

* **Between 10 and 26 GW of residual demand the curve hardly moves.** The system has moved up the same curve.
* **The two ends do move:**
  * Low-residual hours no longer go cheap in winter (1.4–1.5 → 1.8–1.9).
  * The scarcity end steepened in December. Both ends match what happened on the Continent (§2d).

### 2d. How much does each driver explain? (hourly R²)

| model | R² price | R² heat rate |
|---|---|---|
| gas | 0.03 | |
| residual demand | 0.65 | 0.62 |
| + gas | 0.65 | |
| + continental wind | 0.68 | 0.66 |
| + continental load and wind | 0.70 | 0.67 |
| + **continental price** (not usable as a feature; shows the size of the gap) | **0.88** | **0.85** |

R² of heat rate by month:

| model | Sep | Oct | Nov | Dec |
|---|---|---|---|---|
| residual demand | 0.61 | 0.59 | 0.56 | 0.51 |
| + continental wind | 0.62 | 0.71 | 0.58 | 0.55 |
| + continental residual load (load − wind) | 0.61 | 0.66 | 0.63 | 0.59 |
| + continental price | 0.88 | 0.82 | 0.78 | 0.89 |

* **The Continent is the biggest driver the model doesn't fully see.** Adding the continental price
  lifts R² by 0.2–0.4. Continental wind and load recover 15–20% of that over the whole period; by
  month the share ranges from almost none (September) to about half (October).
* In November and December, continental *residual load* beats continental wind alone. That is cold
  weather, as the commentators say.
* Nuclear adds nothing.

### 2e. The link with the Continent

| month | corr GB vs continent | GB above continent | mean GB − continent | corr spread vs net imports |
|---|---|---|---|---|
| Sep | 0.89 | 53% | +4 | 0.60 |
| Oct | 0.90 | 54% | +2 | 0.63 |
| Nov | 0.81 | 61% | +11 | 0.68 |
| Dec | 0.94 | 38% | −15 | 0.32 |

* **Modo's "continent above GB" is true for December, and for some days of 24–27 Nov.** It is not true
  of November as a whole: GB was dearer in 61% of hours.
* December is the month when the Continent dragged GB up.

### 2f. Named days

| day | price | peak | GB wind (min) | ND | max resid. demand | cont. wind | cont. price | note |
|---|---|---|---|---|---|---|---|---|
| 6 Nov | 236 | 313 | 2.8 (1.4) | 31.6 | 31.4 | 17.0 | 231 | GB-only lull |
| 9 Nov | 255 | 410 | 0.7 (0.3) | 32.3 | 34.8 | 8.9 | 282 | GB and continent calm |
| 24 Nov (EMN) | 195 | 231 | 14.7 (11.2) | 35.1 | 21.8 | 19.0 | 207 | windy; net export 3.7 GW |
| 27 Nov (EMN) | 226 | 297 | 12.9 (9.4) | 35.8 | 28.7 | 20.7 | 248 | |
| 3 Dec | 338 | **640** | 4.4 (0.0) | 34.2 | 37.2 | **6.3** | **380** | calm across northwest Europe |

* **EMN days were ordinary day-ahead days.** The price on 24–27 Nov fits its residual demand. The
  constraints were handled in the balancing mechanism (Modo: "the national day-ahead market scheduled
  exports … as if it could"). The October review reached the same conclusion: constraints don't move
  the day-ahead price.
* **The spikes are calm across all of northwest Europe, not just in GB.** On 3 Dec continental wind was
  6.3 GW against a 27–31 GW monthly mean.
* **French wind:** tested on 44 windy GB nights earlier in this session.
  * It is the weakest neighbour at sorting cheap nights from dear ones. AUC = the chance it puts a cheap night above a dear one; 0.5 is a coin toss:

    | signal | AUC |
    |---|---|
    | GB residual demand | 0.92 |
    | German wind | 0.85 |
    | French wind | 0.60 |

  * Since 27 Oct, windy GB nights had the same French wind as before (7.3 vs 7.0 GW) but 5.4 GW more
    demand.

## 3. Why prices have been hard to forecast (`drivers.py` §G–H, `compare.py`, `persist.py`)

Dev's issued forecasts (`full_fr_eu`) at 2–4 d lead:

| month | slots | RMSE | bias | sd of actual | corr | naive RMSE | skill vs naive |
|---|---|---|---|---|---|---|---|
| Oct | 5,738 | 54.2 | −3.2 | 71.4 | 0.66 | 97.4 | 0.44 |
| Nov | 14,400 | 29.2 | −4.3 | 38.9 | 0.69 | 38.3 | 0.24 |
| Dec 1–13 | 5,932 | 62.5 | +3.8 | 76.7 | 0.58 | 93.1 | 0.33 |

Naive = the same clock time on the last day whose price was known at issue.

**November was easy and December is hard.** In November gas set a narrow band. December has
scarcity hours and a pan-European wind lull. December's correlation (0.58) is the lowest of the three
months.

**Most of the error is the day's level, not its shape.** The day-level part (the RMSE of each forecast's
daily mean error) is about 85% of mean squared error in October, 53% in November and 67% in December.

**What explains each day's level miss?** 325 (forecast, target day) pairs, Oct – Dec:

| driver | corr with daily bias | R² alone |
|---|---|---|
| GB wind forecast error (`bm_wind` vs metered) | −0.19 | 0.04 |
| demand forecast error | +0.13 | 0.02 |
| gas move since the training window | −0.22 | 0.05 |
| gas move between issue and target | +0.06 | 0.00 |
| **continental wind (actual)** | **+0.53** | |
| all three GB/gas terms together | | 0.06 |
| all three + continental wind | | **0.37** |

* **The daily miss follows continental wind.** When the Continent is windy, dev forecasts too high; when
  it is calm, too low.
* This is true even though dev has `eu_wind_cf`. The bias correlates +0.41 with that forecast itself,
  and `eu_wind_cf` tracks actual continental wind at r = 0.84 at 2–4 d.
* So the model under-uses the signal it has, and there is extra error from the continental wind forecast
  (r 0.35 with the part of continental wind it missed).

**A quick fix doesn't work (`correct.py`).** A walk-forward daily-bias correction on `eu_wind_cf`, fitted
only on days settled before each issue day, makes things worse:

| | before | after |
|---|---|---|
| daily-level RMSE, all | 34.4 | 37.5 |
| October | 51.9 | 20.4 |
| November | 21.2 | 31.8 |
| December | 51.0 | 50.7 |

The relationship isn't stable from regime to regime. The same holds for residual demand (34.4 → 38.0).
Don't patch it after the fact.

**3 Dec (£644 peak) at 2–4 d:**

| | at 2–4 d | actual |
|---|---|---|
| dev forecast peak | £254–279 | £644 |
| GB wind forecast | 4.9 GW | 4.4 GW |
| `eu_wind_cf` | 0.10–0.26 (lowest of the period) | |
| NESO surplus | 3.6–5.2 GW | |

The inputs were right and they flagged the day. The model can't produce a price it hasn't seen: the
60-day window's maximum was £410 (9 Nov). This is the extreme-range limit found in the November review
(§13), and it remains with the longer window ruled out.

**Lagged continental premium (`persist.py`).** Today's unexplained GB price correlates 0.25–0.28 with
the continental premium 2–3 days earlier. The continental price for D+1 is known when a D+2 to D+4
forecast is made, so it would be usable as a lagged feature. The signal is small.

### Against other forecasters (Agile G p/kWh, 2–4 d, one forecast per source per issue day, common slots)

| | RMSE | MAE | bias | corr |
|---|---|---|---|---|
| dev (`full_fr_eu`) | **7.83** | **5.22** | +0.64 | **0.79** |
| X2R | 10.31 | 6.79 | −4.24 | 0.68 |
| agileforecast.co.uk | 14.20 | 11.49 | +7.31 | 0.60 |

* Target days 15 Nov – 13 Dec; 2,487 slot pairs.
* Dev beat agileforecast.co.uk on 90% of the 29 days and X2R on 62%.
* `ExternalForecast` source `agileforecast` is agileforecast.co.uk, a third party, **not prod**.

**Dev vs prod (`full_fr`).** Prod's forecasts aren't stored anywhere this review can reach; its API
serves the last 20 runs only. On 10–13 Dec (350 slot pairs):

| | RMSE p/kWh | bias | corr |
|---|---|---|---|
| dev | 7.10 | +6.31 | 0.93 |
| prod | 8.71 | +7.23 | 0.90 |

Dev is 18% better, but only four days are covered.

**Live shadow test status (§15 of FORECAST_REVIEW_2026_11), 13 Dec:**

| | value |
|---|---|
| runs | 149 |
| target days | 31 |
| tight days | 11 (budget 10, met) |
| low days | **0 (budget 5)** |

| | RMSE | days won | tight-evening MAE | tight days won |
|---|---|---|---|---|
| base | 45.25 | | 74.6 | |
| + residual demand | 43.84 | 45% | 75.4 | 45% |
| + surplus | 44.15 | 48% | 75.2 | 45% |
| both | 43.75 | 45% | 78.7 | 36% |

* RMSE is 3% better, but the candidates win fewer than half the days and are worse on tight evenings.
  All three fail so far.
* With almost no hours below gas cost in winter (§2b), the low-day budget may not be met before spring.

## 4. Recommendations

In order of evidence ÷ cost:

1. **Put continental wind into prod: switch prod from `full_fr` to `full_fr_eu`.**
   **DONE 2026-12-13: prod v164 (rollback v163)**, branch `deploy/full-fr-eu`. Migration 0056
   backfills eu_wind_cf (last 75 days) and stores `full_fr_eu` as the default feature set, so
   neither EasyCron nor the catch-up jobs need a parameter.
   * Evidence:
     * The Continent is the largest missing driver (§2d).
     * Dev, which has it, is the best forecaster available here: 90% of days against
       agileforecast.co.uk, 62% against X2R, and −18% against prod on the four days that can be
       compared.
   * Prod already collects `eu_wind_cf` (v155, 30 Oct). What's needed:
     * Run `backfill_eu_wind` on prod, so the 60-day window has no nulls before 30 Oct.
     * Add `feature_set=full_fr_eu` to the EasyCron URLs.
     * Close the catch-up gap: `update_worker` catch-up jobs run without `feature_set`.
2. **Start storing prod's own forecasts on dev** (an `ExternalForecast` source that polls
   `agilepredict.com/api/G/`). Without it, every dev-vs-prod comparison rests on the last five days.
3. **Test continental residual load (load − wind) as a shadow candidate on dev.** It beat continental wind
   alone in Nov and Dec (§2d). Two possible sources:
   * Open-Meteo temperature at the existing `EU_WIND_POINTS`, turned into heating degree hours. This
     reuses the current fetch.
   * ENTSO-E's week-ahead load forecast (A65 / A31) for FR, DE, NL and BE. Check how far ahead it is
     published before relying on it.

   Score it under the same fixed rule as §15.
4. **Make the band depend on system state** (November candidate 4). Use `eu_wind_cf` as well as the
   NESO surplus.
   * The 3 Dec inputs flagged the day; the model can't produce the size.
   * Widening the upper band when both are low tells users about the risk without pretending to
     predict £644.
5. **Decide what to do with the shadow test's low-tail budget.** At this time of year it may not fill
   before March or April. The options are to wait, or to judge the candidates on the other three
   measures. On those, all three candidates currently fail. This is the owner's call: the rule says
   no re-scoring on a new metric.

Not recommended, with the reason:

* **Gas features beyond `gas_ttf`:** gas explains about 5% of the daily misses and was flat
  October → December.
* **A gas-normalised target:** it only paid with a long window, which is ruled out.
* **Nuclear, carbon, network constraints or EMN features:** no effect on the day-ahead price (§2a, §2f).
* **More French wind:** the weakest of the neighbours (§2f). `eu_wind_cf` already covers France.
* **An after-the-fact daily bias correction:** worse when tested walk-forward (§3).
* **The lagged continental premium as a feature:** usable but small (r 0.25–0.28). Revisit only if
  candidate 3 fails.

### Caveats

* Actuals are Elexon metered data, not unconstrained wind. Heat rate uses TTF, not NBP, which differ by
  about 0.06 p/kWh in 2026. Carbon is a flat £78/t.
* Danish wind is missing from ENTSO-E after 4 Nov, so "continental" here means FR, DE, NL and BE.
* Dev's forecasts start 18 Sep; the 2–4 d tables start in October.
* Commentator sources are mostly secondary market roundups. The Modo pieces are partly paywalled, so
  only their summaries were read.

## 5. Are continental inputs good enough at 2–4 days? (`inputs.py`, 20 Dec)

Forecasts made 31 Oct – 13 Dec (live `eu_wind_cf` only; earlier rows were backfilled at 1 d lead),
2–4 d lead, 990 hours, against ENTSO-E / Elexon actuals. Continental = DE + FR + NL + BE.
Continental load is a weekly-CV ridge model of Open-Meteo's as-forecast temperature (2–3 d runs,
7 population centres) plus hour of week; wind CFs are mapped to GW with a weekly-CV linear fit.

| Input | Mean GW | MAE % of mean | r hourly | r daily |
|---|---|---|---|---|
| GB wind (NESO) | 8.6 | 19.3 | 0.92 | 0.93 |
| EU wind, current 7-point `eu_wind_cf` | 29.5 | 30.7 | 0.75 | 0.75 |
| EU wind, 7 points, *actual* weather | 29.5 | 31.2 | 0.77 | 0.78 |
| EU wind, 19-point grid, actual weather | 29.5 | 15.8 | 0.95 | 0.96 |
| **EU wind, 19-point grid, 2–3 d forecast** | 29.5 | **17.8** | **0.93** | **0.95** |
| GB demand (NESO) | 32.3 | 3.6 | 0.96 | 0.94 |
| **EU load, temperature-forecast model** | 144.1 | **4.0** | 0.92 | 0.81 |
| EU load, same model, actual temperature | 144.1 | 3.9 | 0.93 | 0.83 |

* The worry that thinner continental forecast data makes the inputs worse does not hold. With a
  denser grid, continental wind at 2–4 d is as good as NESO's GB wind forecast; a temperature model of
  continental load is within 0.4 points of NESO's GB demand forecast.
* The current `eu_wind_cf` is held back by its 7 points, not by forecast error: on actual weather it
  scores the same as on the forecast.
* Weather forecast error adds little to load (3.9% → 4.0%); the load model itself is the limit.
* Not covered: solar (small in Nov–Dec), and the grid points were chosen by hand, not fitted.

**Action:** shadow candidate `eu_inputs` on dev from 20 Dec = run's features + `eu_wind_grid`
(19-point CF) + `eu_temp` (mean temperature, 7 centres), backfilled at 1 d lead over the training
window. The tree model combines them with the time features rather than a fixed residual-load formula.
Scored by `shadow_score.py` with the unchanged rule, on runs that carry it only.

First live run (20 Dec 10:15): `eu_inputs` saved for all 558 slots; mean 143.2 vs base 143.3 £/MWh,
wider spread (sd 24.2 vs 21.3, max 235 vs 217), correlation 0.991 with base.

## 6. Why no negative prices for Christmas, and would a longer window help? (22 Dec 2026)

Residual demand here = NESO ND − `bm_wind` − nuclear (ND is already net of embedded wind and solar).
The 04:15 dev run has it below zero for 142 of the 192 half-hours of 24–27 Dec, lowest −9.9 GW, and
still forecasts £104/MWh at the lowest.

* **The low examples are leaving the window.** All 66 slots at £40 or less in the stored 0.9–2 d rows
  are from 24–27 Oct. Since 1 Nov, 53 slots had residual demand below zero: they averaged £126, minimum
  of any slot £72. The October forecasts pass 60 days, and are deleted, from 22 Dec.
* **The published model has no `bm_wind`** (`full_fr_eu`), so it only infers transmission wind from
  `emb_wind` and `eu_wind_cf`. Boxing Day 03:00–07:00: base £116, `resid` £102, `eu_inputs` £110.
* **Window length**, `analysis/price_drivers_2026_12/window.py` (two-year walk-forward, actual drivers,
  LightGBM alone, so compare rows only; the 60-day row reproduces the November run exactly):

| window | RMSE base | RMSE + residual demand | slots ≤ £10 caught, base | + residual demand |
|---|---|---|---|---|
| 60 d | 21.1 | 19.2 | 24% | 31% |
| 90 d | 20.7 | 19.3 | 23% | 31% |
| 120 d | 20.6 | 19.0 | 20% | 27% |
| 180 d | 20.0 | 18.6 | 28% | 35% |
| 365 d | 19.4 | not run | 32% | not run |
| all | 19.0 | not run | 37% | not run |

  90–120 days buys about 2% and nothing on the lows; it takes 180 days or more. Residual demand on 60
  days beats any base window up to 180 days. The Christmas weeks (24–31 Dec) improve with any longer window
  (2024 RMSE 28.7 → 20–22, 2025 10.6 → 7–8), but that is two events.
* History cannot be recovered: `max_days` both trains and prunes, so a long window only grows from the
  day pruning stops. The owner's decision (22 Dec) is below.

### Changes made on 22 December (owner's decision)

* **Residual demand is now a published input on dev and prod (v166).** `full_fr_eu` gains `resid_demand`
  = demand − metered wind − nuclear. This was a decision ahead of the live test, not a pass: at 194 runs and
  40 target days, `resid` had RMSE 39.5 against 40.8, 16 false alarms against 24, tight evenings 75.4
  against 74.6 with 45% of days won (the rule needs more than 50%), and 0 of the 5 low days needed.
* On the first dev run it was the most important feature (0.20, next `eu_wind_cf` 0.14), and it moved Boxing Day
  03:00–07:00 by only −£2 (£113 → £111).
* Shadow columns keep their meaning: `resid` is now the published forecast, and `base` is refitted
  without residual demand. The scoring rule is unchanged.
* **Dev keeps one forecast per day beyond 60 days** (`KEEP_OLD_TRAINING_FORECASTS`, the one nearest 16:15).
  Training still uses 60 days. From 23 October, so a 90-day window can be tested from late January and
  180 days from late April. Prod still deletes at 60 days.
* The fix for zero Elexon demand (dccfb3e) followed on prod the same day (v167), because zeros would also
  corrupt residual demand. Prod now runs the head of `deploy/full-fr-eu` (a955ea7).

## 7. Extrapolating beyond the training window (`extrapolate.py`, 22 December)

Weekly walk-forward on 60-day windows, Oct 2024 – Nov 2026, actual drivers, LightGBM alone (compare variants only).
"+ error" adds a 2.2 GW day-level error to residual demand, the spread measured on dev between the 2–4 d
forecast and the last one within 12 h (59 days). `edge_half` was added after the first run, so it is a
candidate, not a confirmed result.

| variant | RMSE | RMSE + error | spike-day peak error + error | false spike days + error | bias when residual demand is below range + error |
|---|---|---|---|---|---|
| trees (as published, in form) | 19.2 | 20.6 | −60 | 7 | +19 |
| linear trees | 102.8 | 106.5 | +12 | 80 | +27 |
| ridge trend + trees on the remainder | 19.2 | 22.1 | −41 | 13 | +17 |
| the same with a convex curve | 19.4 | 23.2 | −35 | 20 | +11 |
| edge: trees + slope × distance outside the 1–99% range | 18.9 | 21.0 | −41 | 15 | +9 |
| **edge, half slope** | 19.0 | **20.6** | −51 | 11 | +14 |

* Only 0.7% of slots are priced outside their window's range (0.4% above, 0.3% below); residual demand is
  outside its range for 4.6%. Most of the caution is averaging inside the range, which extrapolation can't fix.
* In 63% of the slots above the window's maximum price, residual demand was also above its range; 51% on the low side.
* Every extrapolating form looks better with perfect inputs than with forecast ones. Full-slope edge
  reached −£104 with the error added, against an actual minimum of −£38, so any live version needs a cap.
* Half-slope edge is the only one that costs nothing overall. Not built; it would need a live shadow test.

### 7.1 Widening the low/high range (`band.py`, 22 December)

The published range is the forecast plus error percentiles that depend on horizon only. Same predictions as above
with the 2.2 GW error; each range uses only the previous eight weeks' errors. `edge` adds the full-slope correction
to the outer side; `state` takes the percentiles separately for residual demand in the bottom 10% / middle / top 10%
of its window; `both` does both. Nominal coverage is 80%; loss is the quantile loss of the two ends (lower is better,
it charges for width).

| slots | now: inside / width / loss | edge | state | both |
|---|---|---|---|---|
| all | 77% / £39 / 7.4 | 77% / £40 / 7.3 | 75% / £38 / 7.2 | 75% / £39 / **7.1** |
| residual demand outside the window's 1–99% | 50% / £40 / 17.5 | 59% / £55 / 15.6 | 61% / £56 / 16.5 | **68% / £71 / 15.0** |
| price at or under £10 | 47% / £38 / 14.0 | 52% / £42 / 13.4 | 62% / £57 / 13.5 | 65% / £61 / **13.3** |
| 16:00–19:00 on the top 5% of days | 44% / £58 / 28.7 | **54% / £70 / 22.4** | 41% / £66 / 29.7 | 50% / £79 / 23.4 |

* Widening on extremes works and costs almost nothing elsewhere. It is still short of 80% on extremes.
* `state` also narrows the middle (83% → 76% inside), which is why its overall coverage falls.
* Not modelled: the weather-ensemble widening and the horizon split in the live range.

### 7.2 Live shadow test, from the 10:15 run on 22 December

Dev's shadow files gain `edge_half` (half slope, correction capped at one standard deviation of training prices),
`edge` (the full correction), `resid_rank`, and the published `day_ahead_low` / `day_ahead_high`. Nothing published
changes. `shadow_score.py` scores, by rules fixed before the first run:

* **`edge_half`**: the existing four-part rule, against the published model. Days it leaves untouched don't count as contests.
* **`edge` range**: passes if its quantile loss over all slots is no higher than the published range's and it holds
  more of the slots it widens; needs 10 days with a widened slot.
* `both` is not scored live yet; `resid_rank` is saved so that it can be, from the same files.

Trial run at 08:26 (file deleted, so not scored): 139 of 464 slots were outside the range, all on the low side, 23–29 December;
largest full correction −£43.

### 7.3 Wider range shown on dev from 22 December 08:48

`WIDEN_RANGE_ON_EXTREMES` (off by default, on in dev's `.env`) applies the `edge` range to dev's displayed low/high.
The central forecast is unchanged. It is applied after the shadow file is written, so §7.2 still scores against the
unwidened range. First run: widened on 141 of 464 slots.

## 8. The jump where confirmed prices end (`carry.py`, 22 December)

Night of 23–24 December: the confirmed price falls to 5.06p (region G) at 22:30, then both sites' forecasts jump back to about 15p
at 23:00 and 17–19p overnight. The 04:15 forecast was £59/MWh too high over the last three confirmed hours, and nothing
in the model uses that.

* **Carrying the miss forward**: add 0.4 × the mean miss over the last 3 confirmed hours, fading with a 48 h time constant.
  Fitted on 24 Oct – 22 Nov, tested on 23 Nov – 21 Dec (58 days in all):

  | hours after the last confirmed price | RMSE now | with carry | days better |
  |---|---|---|---|
  | 0–6 | 16.3 | 13.6 | 72% |
  | 6–12 | 26.7 | 25.5 | 55% |
  | 12–24 | 49.4 | 47.4 | 66% |
  | 24–48 | 45.5 | 44.4 | 79% |

* **Little precedent**: with residual demand under 3 GW, the median price since 23 October is £146 when continental wind is
  under 0.3, £136 at 0.3–0.6, £86 at 0.6–0.9 and £5 above 0.9, but that last group is 32 slots on 4 days. The trees have the
  feature and still average it with ordinary nights.
* **The wider range (§7.3) doesn't help here**: residual demand is low but mostly just inside its training range. What is
  unusual is low residual demand and very high continental wind together.

### 8.1 Published on dev and prod from 22 December (owner's decision)

`carry_last_miss` in `update.py` shifts the forecast and its low/high range equally, after the last confirmed price only.
Prod runs it from v169 (v168 had it but applied nothing: Postgres held `NaN`, not `NULL`, in the reused column).

* The miss is measured from the latest forecast made 40–72 h before confirmed prices end, before that auction's results.
* The uncorrected model output is saved in `day_ahead_extra_trees` (otherwise unused), so the correction doesn't feed on itself.
* The shadow file is written first, so §7.2 still scores uncorrected predictions. Accuracy pages score the corrected ones.
* First runs, region G at 23:00 on 23 December: dev 15.2p → 9.7p (miss −£58.8/MWh), prod 15.1p → 9.9p.
* The backtest only covers the 04:15 forecast's miss applied at 16:15. Other runs use the same rule untested.
* **24 December incident (prod)**: the worker became very slow (06:15 run 5 min, 11:15 an hour, 16:15 stuck after 44 min; normally
  about 75 s; cause unconfirmed, CPU throttling suspected). The 11:15 run then failed in `carry_last_miss`, which queried on a
  connection dropped during fitting. v170 reconnects first. After the restart an update took 75 s.

## 9. Forecasts too high since 7 December (`analysis/bias_2026_12/`, 27 December)

From 7 December the model ran high by about £23/MWh at 1–4 days ahead and £40–49 beyond 4 days. TTF fell from
87 to 68 over the month, and the model, trained on absolute prices, cannot follow gas below its training window.

Walk-forward replay of the daily training-slot forecasts, 10 November – 26 December, six ways of training on the
same rows and features (`replay.py`, `score.py`). MAE in £/MWh against prices known by 27 December:

| | to 6 Dec, 1–4 d | 4–8 d | 8+ d | from 7 Dec, 1–4 d | 4–8 d | 8+ d | all |
|---|---|---|---|---|---|---|---|
| as now, replayed | 24.5 | 25.2 | 29.9 | 28.9 | 43.7 | 51.5 | 35.2 |
| gas-relative: price ÷ (TTF + 12) | 23.7 | 26.2 | 29.4 | 23.6 | 37.0 | 44.7 | 31.8 |
| gas-relative, less half the last 7 days' median miss | 24.0 | 26.5 | 29.5 | 21.0 | 34.8 | 42.5 | 30.7 |

- Equal weights or favouring recent rows (14 or 30 day half-life) changed nothing.
- The gas-relative target cut MAE by about 15% from 7 December and was neutral before. Which slots are picked as
  cheapest is no better (£9.4 extra either way), so it fixes the level, not the shape.
- £20–40 of bias remains after it, so gas is only part of the cause.
- One regime, and the best of several variants was picked after seeing the result, so this needs a live test.
  §13–14 of FORECAST_REVIEW_2026_11 found this target neutral on its own over two years.

**Live shadow test on dev from the first run after 22:45 on 27 December:** column `gas` in `logs/shadow/`, next to
`resid` (the published model before the carry). Rule fixed now, for target days 29 December – 11 January: propose it
for prod if MAE and RMSE are both lower than `resid` at 1–4 and at 4–8 days, and the 6 cheapest slots cost no more.
The level correction needs no extra column; it can be scored from the same files.

## 10. NESO's capacity file went stale on 22 December (30 December)

The Daily OPMR file behind `dispatchable_capacity` was last published on 22 December and ends on 5 January. Slots
beyond it are blank, which the model accepts: a full update with both inputs blank completed on a database copy.
Elexon's OCNMFD surplus matches NESO's National Surplus (r 0.996, 832 pairs, 20 Oct – 22 Dec) and, with NDFD peak
demand, rebuilds the input to 14 days (`fill_opmr_from_elexon`). Missing from Elexon: constrained plant, so the
file's recent mean is used and the rebuilt level is off by about 1.6 GW on average.

Replay of 10 Nov – 29 Dec, same fitted models, only this input changed (21,753 slots):

| capacity input | MAE £/MWh | price change from stored, mean abs |
|---|---|---|
| as stored (NESO) | 35.6 | – |
| rebuilt from Elexon | 35.6 | 0.4 |
| blank | 36.4 | 2.9 (mean +1.4) |

On dev from 30 December.

**Permanent switch (`analysis/bias_2026_12/capacity.py`).** Same replay, but each variant trains and predicts on its
own source (23,346 slots, 10 Nov – 29 Dec):

| source | MAE £/MWh | RMSE | extra cost of the 6 slots picked as cheapest |
|---|---|---|---|
| NESO file | 35.7 | 52.1 | 7.4 |
| Elexon surplus + peak demand | 35.6 | 52.1 | 7.5 |
| Elexon surplus alone | 35.1 | 51.4 | 7.8 |
| no capacity input | 36.0 | 52.5 | 7.5 |

Surplus + peak demand is the same measure as before at the same accuracy, so dev uses it from 30 December
(`get_elexon_capacity`), with stored forecasts rebuilt by `backfill_capacity`. Interconnector and constrained plant
terms are gone, so the level is lower by about 5 GW. Surplus alone was worse beyond 8 days before 7 December.
No accuracy gain is expected; the point is not to depend on NESO's file. Prod still has the fallback (v173). To
move prod: deploy commit d876b81, then run `backfill_capacity` before the next update.

## 11. Continental residual demand: live trial from 30 December (`prices/continental.py`)

From the feature search (report: "Find missing price-driving features", 30 December). Dev only; the published
forecast is unchanged. Two shadow columns, both with the `gas` target and the published features plus:

- `gas_cont`: `crh`, forecast continental load less wind (FR, DE-LU, NL, BE; GW), and `crd`, its daily mean.
- `gas_cont_day`: those, plus the daily mean, min and max of `resid_demand`.

Load and wind come from LightGBM models of the forecast weather already stored (`eu_temp`, `eu_wind_grid`) and the
calendar, fitted on ENTSO-E actuals from March 2024 to 21 December (`analysis/continental_2026_12/fit.py`). Held-out
last 61 days, with near-actual weather: load MAE 4.1 GW on 141 GW, wind 5.1 GW on 30 GW. Refit quarterly.

Look-ahead: rows stored before 20 December hold short-lead weather. That is about right for training rows
(22–46 h ahead), but not for scoring old forecasts at longer leads.

**Rule, fixed by the search before the first run:** the first 14 full target days after it, same slots. Propose a
column for prod only if MAE and RMSE are both below `gas` at 1–4 and at 4–8 days, and the 6 cheapest slots cost no
more. The `gas` trial and its rule (§9) are unchanged. The two fits add about 5 s to a run.

## 12. French nuclear doesn't earn its place (`analysis/bias_2026_12/fr_nuclear.py`, 30 December)

`fr_nuclear` is the last 3 days' actual output carried forward, not a forecast. ENTSO-E failed to supply it on 10 of
24 prod runs from 24 to 30 December (HTTP 599 on the one checked). Dev now retries and falls back to the last stored value.

Replay, 10 Nov – 29 Dec, 23,346 slots, input present on 80% (MAE £/MWh): published features 35.4, never in the model
35.4, same model with the input blanked 34.3. On the `gas` target: 32.2, 32.2 and 31.0. By target day, leaving it
out changes MAE by +0.17 (95% −0.65 to +0.85).

- Leaving it out costs nothing measurable, so it should go. Wait until the `gas` and continental trials are scored,
  because both use the published features and removing it now would change them part way.
- Blanking it only at forecast time looked better still. There is no reason for that to last, so it isn't proposed.
- Prod keeps losing it now and then; on this evidence that does no harm.

## 13. Long-memory model: live trial from the 04:15 run on 31 December (`prices/long_memory.py`)

From the price-driver research of 30 December (reference scripts r9.py and iss5.py in the project's files). Dev only.
Shadow column `gas_cont_long` is the plain average of `gas_cont` (§11) and a second model that remembers since March
2024 instead of 60 days.

- **Training:** LightGBM on hourly actuals (GB demand, wind, solar, nuclear; load less wind for FR, DE-LU, NL and
  BE), target price ÷ (TTF in GBP + 12), rows weighted with a one-year half-life. No stored forecasts needed.
- **Forecasting:** every input is a forecast stored with the run, never an actual. TTF is converted to GBP at the
  rate of the last refit.
- **Refit:** `manage.py fit_long_memory`, dev crontab, Mondays 01:30. It refetches 3 weeks into `logs/long_memory/`.
  Rows need every input, so days with an ENTSO-E gap drop out (DE-LU wind was missing from 27 December at first fit).
- **First fit:** 24,594 hours to 26 December. Last 14 days held out, on actual inputs: MAE 15.6, bias −11.4 £/MWh.

Evidence from the research, not re-run here: two-year test error 5–10% below gas plus continental at 2–7 days. In a
replay of dev forecasts since 16 November, MAE fell from 23.4 to 19.5 at 2–4 days and 30.8 to 24.6 at 5–7. The model
alone read low (−19 and −14). The average cost more on the 6 cheapest slots at 2–4 days: 4.7 against 3.9.

**Rule, fixed before the first run:** the first 14 full target days after it, 1–14 January, same slots. Propose it
for prod only if MAE and RMSE are both below `gas_cont` at 1–4 and at 4–8 days, and the 6 cheapest slots cost no more
than with `gas_cont`. Report bias too. `gas`, `gas_cont` and `gas_cont_day` and their rules are unchanged.
