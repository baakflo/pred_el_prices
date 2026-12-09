# Benchmark comparison, longer horizon and battery value

From 27 September 2026. Moved verbatim from the project plan.

## Roadmap addition (2026-09-27): longer horizon and battery value of lookahead

Next after the website. User's agenda, pinned here:
1. **Extend the forecast horizon** beyond D+1 (energyforecast's API covers D+1 and D+2
   only, see P57; the benchmark beyond that is perfect foresight and battery revenue).
   Weather inputs exist to about +6 days (ENS), load and RES forecasts do not, so the
   longer leads run on surrogates only.
2. **Measure what the extra days are worth to a battery, not in MAE.** A battery earns by
   cycling; knowing that prices are high or low in a week barely changes today's cycle.
   The test: a battery dispatch model (1–2 cycles/day, e.g. 1 MW / 2 MWh, efficiency and
   cycle limits) optimised with a lookahead of 1, 2, 3 … 7 days of forecast prices,
   rolling daily, settled on actual prices. Report realised revenue against perfect
   foresight per lookahead length. Expected shape: most of the value is in D+1, the
   marginal day falls fast, and the longer lookahead matters mainly around multi-day
   events (dunkelflaute, long sunny stretches) and for larger storage durations.
   Predictions to be registered before the run.

### Registered experiment (2026-09-27): nets vs energyforecast.de

energyforecast.de is the commercial benchmark shown on the site. Its pre-gate snapshots
live in the private benchmarks repo (`energyforecast/YYYY/energyforecast_YYYYMMDD[_late].json`,
2026-08-13 onward; 08-27 has only a post-auction file and is excluded). Their forecast
runs up to about a week ahead; the day-ahead comparison uses delivery day D from the
snapshot taken on D−1, preferring the `_late` (09:45 UTC) file and falling back to the
early one. Our side: the nets' morning forecast from `nets_log` (the gate-safe production
replay for days up to 09-24, live from 09-25; reported separately), and LEAR from the
live site log. Hourly resolution, actuals from the ENTSO-E cache, every day on which all
compared series exist.
- **P56.** The nets beat energyforecast on day-ahead MAE by more than 5 EUR/MWh over
  the matched days, and DM on daily MAE (EF − nets) exceeds 2. LEAR already beat them;
  the nets widen that lead.
- **P57.** energyforecast's own error grows with lead: its MAE for D+2 is at least 1.2×
  its D+1 MAE, and D+6 at least 1.5×. (Descriptive; it sizes the horizon extension below.)

**Results (2026-09-27, `_scratch/ef_compare/ef_compare.py`, `runs/ef-compare/summary.json`):**
EF prices in the API are EUR/kWh (×1000, checked against the settled `market` rows in the
same payloads). 39 matched days (38 replay, 1 live: 09-27); nets absent 08-14/15/17 (replay
ENS gaps) and 09-25/26 (bundle first trained 09-25 13:32).

| | MAE | bias | shape MAE (own daily mean removed) | mean daily corr |
|---|---|---|---|---|
| nets | 17.70 | −4.3 | 15.62 | 0.966 |
| energyforecast | 67.76 | −63.4 (97 % of days negative) | 34.51 | 0.748 |
| LEAR (35-day subset) | 27.66 | −7.4 | 21.36 | 0.935 |

- **P56 holds.** Lead 50.1 EUR/MWh, DM (EF − nets) 11.6; nets better on 95 % of days. Most
  of the lead is EF's level bias; on shape alone the lead is 18.9, DM 8.8 (LEAR − nets on
  shape: 6.6, DM 5.4). DM is lag-0, not HAC.
- **P57 not testable.** The archived EF responses cover D+1 and D+2 only (plus one hour),
  not a week. D+2 MAE is 0.97× D+1. EF is no benchmark beyond D+2.
- Caveat for any public claim: quote the shape comparison next to the MAE, since EF's
  offset may be a property of its free API rather than of its model.

### Registered experiment (2026-09-27): ordering within the day

What matters for buy/sell timing is the order of hours, not the level. Same 39 matched
days and three models. Per day: Spearman rank correlation of forecast vs actual hourly
prices; overlap of the k cheapest and k dearest hours (k = 2, 4, 6); spread capture =
(mean actual price of the k hours the forecast ranks dearest − mean actual of the k it
ranks cheapest) / the same with perfect ordering.
- **P58.** Nets: mean daily Spearman ≥ 0.90 and k=4 spread capture ≥ 85 %. Ordering
  follows the shape results: nets > LEAR > EF on both, and EF's capture stays below 75 %.

**Results (2026-09-27, `runs/ef-compare/summary.json` key `ordering`):**

| | mean Spearman | k=4 cheapest / dearest hit | spread capture k=2 / 4 / 6 |
|---|---|---|---|
| nets (39 days) | 0.968 | 93 % / 85 % | 98.6 / 98.4 / 98.9 % |
| LEAR (35 days) | 0.937 | – | – / 97.1 / – % |
| EF (39 days) | 0.750 | 62 % / 56 % | 77.7 / 78.3 / 77.6 % |

Mean perfect k=4 spread 167.8 EUR/MWh. DM on daily k=4 captured spread: nets − EF 6.1
(+33.7 EUR/MWh), nets − LEAR 2.6 (+2.7). Nets at 15 min: Spearman 0.968, capture 97.0 %
(8 quarters) and 98.2 % (16).
- **P58 fails on one leg.** Nets clear both bars and nets > LEAR > EF holds on both
  metrics, but EF captures 78–80 %, above the 75 % ceiling.
- Reading: ordering is the easy part. Even LEAR captures 97 %, so the forecast's value to
  a battery sits in the last few percent and in the days with unusual shapes. This spread
  ignores the time order of buy and sell and cycle limits; the battery dispatch test on
  the roadmap is the proper measure.

### Registered experiment (2026-09-27): battery revenue from pre-auction forecasts

The spread capture above ignores timing, efficiency and cycle limits. Here a battery is
scheduled before the gate on each forecast and settled at the actual day-ahead prices.
Battery: 1 MW / 2 MWh, round-trip efficiency 88 % (split evenly), state of charge 50 % at
the start and end of each delivery day, at most one full cycle per day (2 MWh discharged),
15-minute resolution (the auction's; hourly forecasts repeated per quarter where a model
has no quarters). One LP per day and schedule (scipy HiGHS). Schedules:
perfect foresight (the ceiling); nets q50 (15-min); LEAR; EF; naive = the day before's
actual prices (known at the gate); fixed = charge 11:00–15:00, discharge 18:00–22:00
local. Same matched days as above. Report EUR/day per MW, share of the perfect-foresight
revenue, and the gain of each forecast over naive (the value of the forecast itself).
- **P59.** Nets reach ≥ 90 % of perfect-foresight revenue, LEAR 3–8 points lower (larger
  than its 1.3-point gap in spread capture, because timing now matters), EF < 80 %, naive
  70–85 %, fixed below naive. Nets beat naive by ≥ 10 EUR/day per MW, DM on daily revenue > 2.
- A second configuration, 2 cycles/day, reported without a prediction.

**Results (2026-09-27, `_scratch/ef_compare/battery_value.py`, `runs/ef-compare/battery.json`;
39 days nets/EF, 35 with LEAR; EF used its own 15-min forecast rows):**

| EUR/day per MW | 1 cycle | share | 2 cycles | share |
|---|---|---|---|---|
| perfect foresight | 339.4 | 100 % | 411.4 | 100 % |
| nets | 321.7 | 94.8 % | 394.5 | 95.9 % |
| LEAR (35 days; nets 95.4 % there) | 285.5 | 89.6 % | 342.5 | 89.0 % |
| naive (D−1 actuals) | 286.9 | 84.5 % | 356.8 | 86.7 % |
| EF | 219.0 | 64.5 % | 251.9 | 61.2 % |
| fixed times | 99.5 | 29.3 % | 99.5 | 24.2 % |

DM on daily revenue (1 cycle): nets − naive 3.6, nets − LEAR 4.9, nets − EF 5.6,
LEAR − naive 1.3 (not significant). Sanity: perfect ≥ every schedule on every day; its
settled revenue equals the LP objective.
- **P59 holds** on all legs: nets 94.8 %, LEAR 5.8 points below nets, EF < 80 %, naive
  84.5 % (at the band's top edge), fixed < naive, nets − naive +34.8 EUR/day/MW (DM 3.6).
- Value of the forecast: nets add 34.8 EUR/day/MW over naive (≈ 12.7 kEUR/MW a year);
  perfect knowledge would add only 17.7 more. LEAR's gain over naive (+7.4) is not
  significant; EF loses money against naive.
- The fixed baseline is weaker than intended: with SOC starting at 50 % its 2-hour
  windows round-trip only ~1 MWh. It is no fair "no forecast" benchmark; naive is.

### Registered experiment (2026-09-27): a year of battery value, evening edition

P59 used the morning edition, which publishes ~25 minutes before the gate: too late to
bid in practice. The evening edition (21:50 UTC on D−2) is the usable one. Replay
`pep evening-nets` on a pod over 2025-10-01..2026-09-24 (the 15-minute auction era; PIT
seed b16 before the start; 12Z features `data/dataset/ens_features_12z_2526.parquet`),
saving both editions' logs so the year never needs replaying again
(`runs/replay-2526/`). Battery as in P59 (1 cycle; 2 cycles and 1 h / 4 h durations
reported without predictions). Naive = D−1 actuals, known at the evening run.
- **P60.** Over the year, evening nets earn ≥ 90 % of perfect-foresight revenue and
  ≥ 20 EUR/day/MW over naive (DM > 3). Morning − evening revenue differs by < 1 % of the
  perfect revenue (P53 found no cost). The share is lower in Nov–Feb than in May–Aug by
  ≥ 2 points (fewer solar dips, more scarcity spikes).
- **P61 (loss decomposition, descriptive).** The worst 10 % of days carry ≥ 40 % of the
  revenue nets lose against perfect foresight; the largest losses fall on days with
  negative prices or evening peaks above 250 EUR/MWh.

**Results (2026-09-27, pod replay 12:25–15:44 UTC, ~$3.2; `runs/replay-2526/`: morning and
evening nets logs, 52 weekly bundles, `summary.json`, `battery_year.json` from
`_scratch/ef_compare/year_battery.py`). 353 scored days 2025-10-02..2026-09-24 (08-12..17
skipped for missing ENS features, 10-01 lacks a naive day).**

Forecast scores over the year: morning hourly pinball 4.87, MAE 13.27, cov80 78.9 %;
evening 5.05, 13.69, 76.7 %. The evening edition costs 3.7 % pinball (DM 3.3), unlike the
summer-only P53 test: the cost shows up in winter.

| battery, share of perfect-foresight revenue | perfect EUR/day/MW | evening nets | morning nets | naive |
|---|---|---|---|---|
| 1 cycle, 2 MWh (primary) | 236.7 | **92.2 %** | 92.3 % | 82.0 % |
| 2 cycles, 2 MWh | 284.2 | 91.6 % | 91.6 % | 82.5 % |
| 1 cycle, 1 MWh | 127.0 | 89.7 % | 89.9 % | 80.0 % |
| 1 cycle, 4 MWh | 412.6 | 94.4 % | 94.6 % | 85.0 % |

By month (primary, evening): Oct 77.7 %, Nov 85.2, Dec 80.9, Jan 82.1, Feb 85.6, Mar 95.3,
Apr 94.9, May 96.6, Jun 93.0, Jul 96.9, Aug 96.9, Sep 94.7. Naive falls to 57–64 % in
Nov–Feb, so the forecast's gain over naive is largest in winter.
- **P60 holds.** Evening 92.2 % of perfect; evening − naive +24.3 EUR/day/MW (≈ 8.9 kEUR/MW
  a year), DM 10.6; morning − evening revenue 0.03 % of perfect (DM 0.2): the pinball
  cost of the evening edition does not reach the battery. Nov–Feb 83.5 % vs May–Aug
  95.7 %, a 12-point gap.
- **P61 fails narrowly.** The worst 10 % of days (36) carry 39.5 % of the lost revenue
  (6,491 EUR over the year). 67 % of them have a negative price or a peak > 250 EUR/MWh,
  against 40 % of all days.
- Sanity: perfect ≥ every schedule on every day (0 violations); its settled revenue
  equals the LP objective.

### Registered experiment (2026-09-27): does the distribution earn money?

Everything above schedules the battery on the median. With linear revenue, the
risk-neutral schedule on a set of independent scenarios equals the schedule on the mean
price, so the distribution can only add money through (a) mean vs median (skew, spikes)
and (b) recourse. In the day-ahead auction, recourse exists as an exclusive group of
block orders: the operator submits up to 24 candidate schedules and the auction accepts
at most one, the one with the highest surplus at the clearing prices. For a price-taking
1 MW battery that is the most profitable candidate at the actual prices. Test on the year
replay (evening edition, 1 cycle / 2 MWh, 353 days):
- A: LP on q50 (baseline, 92.2 %). B: LP on the mean of the quantile distribution.
- C: exclusive group of K ∈ {4, 8, 24} schedules, each the LP on one joint price scenario
  drawn from the day's quantiles with a Gaussian copula whose quarter-to-quarter
  correlation is estimated from the PIT values of the previous 90 days (no future data);
  scenario 1 is always q50, so C ≥ A by construction. Settled as the best candidate at
  actual prices.
- **P62.** B is within ±1 point of A. C with K = 24 reaches ≥ 95 % of perfect (+3 points
  over A), with most of the gain in Nov–Feb; K = 4 already takes half of that gain.
  Caveat: the auction weighs block surplus against its limit prices; treating it as
  "best candidate ex post" is the price-taker idealisation.

**Results (2026-09-27, `_scratch/ef_compare/distribution_value.py`,
`runs/replay-2526/distribution_value.json`, 354 days, Ledoit-Wolf correlation):**

| schedule | EUR/day/MW | share of perfect | gain over A |
|---|---|---|---|
| A: q50 | 218.7 | 92.2 % | – |
| B: mean | 219.3 | 92.4 % | +0.6 |
| C, K = 4 | 220.5 | 92.9 % | +1.8 |
| C, K = 8 | 222.1 | 93.6 % | +3.4 |
| C, K = 24 | 224.8 | 94.7 % | +6.1 (DM 9.7) |
| random candidate of 24 | 199.3 | 84.0 % | −19.4 |

Nov–Feb 83.5 → 88.7 % (+5.2 points), May–Aug 95.7 → 97.2 % (+1.5); Oct +7.2 points.
- **P62 fails on magnitude.** B ≈ A (+0.2 points) and the gain sits in winter, as
  predicted; C24 reaches 94.7 % (+2.6 points, not ≥ 95 % / +3), and K = 4 takes 30 % of
  C24's gain, not half. The random-pick control shows the gain comes from selection.
- Scenario calibration is off: the actual daily spread lies inside the scenarios' 5–95 %
  spread range on 68.6 % of days; on 25 % it is below the 5th percentile. The copula
  draws are too jagged on calm days (too little quarter-to-quarter dependence), so a
  smoother scenario generator should raise C further.
- Worth ≈ 2.2 kEUR/MW a year on top of the median schedule, subject to the idealisation.

**P63 results (2026-09-27, `_scratch/ef_compare/loss_anatomy.py`,
`runs/replay-2526/loss_anatomy.json`; total loss 6,491 EUR, 18.4 EUR/day):**
- By side (exact split at actual prices): discharge 82 %, charge 18 %.
- By day type: peak > 250 EUR/MWh 43.7 EUR/day (44 days), negative prices 13.6, neither
  15.3. 12 of the 15 worst days are peak days where q50 flattens the peak (e.g. 01-08:
  actual max 300, forecast 139; 09-22: 648 vs 383).
- By class: weekdays 20.4, weekends 13.5, holidays 19.2 (12 days). By month: Oct 43.3,
  Nov–Jan 18–21, Mar–Sep mostly 9–24.
- Correlation with daily loss (Spearman): |spread error| 0.25, MAE 0.34.
- **P63 fails on two of three legs.** Holidays lose about the average, not 2×; the loss
  tracks MAE slightly more than the spread error and both weakly. It holds that the
  discharge side carries the loss.
- Lever: evening peak height (and its tails), not average accuracy.

### Registered experiment (2026-09-27): anatomy of the lost revenue

On the year replay (evening, primary battery): where do the 6,491 EUR lost against
perfect foresight come from? Break the daily loss down by month, weekday / weekend /
German public holiday, day type (negative prices; peak > 250; neither), and by whether
the forecast misplaced the charge window, the discharge window, or both (quarters of the
nets schedule vs the perfect one). Relate the daily loss to the forecast's error on the
daily spread (max − min of the day).
- **P63.** Holidays and bridge days lose ≥ 2× the per-day average; misplaced discharge
  windows (evening peak timing) carry more loss than misplaced charge windows; the daily
  loss correlates more with the error on the daily spread (ρ ≥ 0.5) than with the day's MAE.

### Registered experiment (2026-09-27): choosing the 24 schedules on purpose

P62 drew 24 random scenarios and scheduled each. Two fixes, same year replay, evening
edition, primary battery:
1. **Scenarios.** Gaussian copula (P62) vs empirical copula (Schaake shuffle): scenario i
   of day D is the day's quantile function evaluated at the PIT trajectory of past day i
   (the ≤ 90 days with h ≤ D−2), so each scenario inherits a real day's shape.
2. **Selection.** Pool = the LP schedules of all scenarios plus q50. Pick K schedules that
   maximise the mean over scenarios of the best pooled schedule's revenue (a p-median /
   facility-location problem; greedy with swap refinement, checked against the exact MILP
   with HiGHS on 20 days). Settled as before: best selected schedule at actual prices.
3. **Risk (CVaR) variant, reported separately.** One schedule maximising expected revenue
   − λ·CVaR(5 %) over the day's scenarios (Rockafellar–Uryasev LP), λ ∈ {0.5, 1, 2};
   report mean revenue and the mean of the worst 5 % of days vs A.
- **P64.** Empirical-copula scenarios cover the actual daily spread in their 5–95 % range
  on ≥ 80 % of days (Gaussian: 68.6 %). Empirical + greedy selection with K = 24 reaches
  ≥ 95.5 % of perfect (Gaussian random draws: 94.7 %), and K = 4 takes ≥ half of that
  gain. Greedy is within 1 % of the MILP optimum. CVaR with λ = 1 raises the worst-5 %-days
  mean by ≥ 10 % for ≤ 1 point of mean share.

**Results (2026-09-27, `_scratch/ef_compare/schedule_selection.py`,
`runs/replay-2526/schedule_selection.json`, 354 days, 90 scenarios per day):**

| share of perfect | K = 4 | K = 8 | K = 24 |
|---|---|---|---|
| Gaussian, first K | 92.9 % | 93.4 % | 94.5 % |
| Gaussian, greedy | 93.9 % | 94.3 % | 94.8 % |
| empirical, first K | 93.6 % | 94.1 % | 95.2 % |
| **empirical, greedy** | **94.6 %** | **95.1 %** | **95.8 %** |

A (q50) 92.2 %. Empirical greedy K = 24: +8.7 EUR/day/MW over A (≈ 3.2 kEUR/MW a year),
DM 9.6; vs Gaussian greedy +2.5, DM 6.6. Nov–Feb 83.5 → 89.7 %, May–Aug 95.7 → 97.9 %.
Spread coverage (5–95 %): empirical 76.6 %, Gaussian 67.5 % (below-p5 18.5 % vs 26.5 %).
- **P64 fails on two legs.** Holds: K = 24 at 95.8 %; K = 4 takes 68 % of the K = 24 gain;
  greedy within 0.02 % of the exact MILP on 20 days (all proved optimal). Fails: coverage
  76.6 % < 80 %; CVaR does not protect: λ = 0.5 / 1 / 2 cost 0.1 / 0.5 / 1.0 points of mean
  share and do 2.8–4.4 % worse than A on A's worst 5 % of days. Per-day CVaR over the
  day's own scenarios does not anticipate which days go wrong.
- Practical reading: 4 well-chosen schedules from empirical scenarios (94.6 %) already beat
  24 random Gaussian ones (94.7 % in P62 with a different draw) almost equally; 8 reach 95 %.
