# Phase 2 start: regime change, hinge-LEAR, tree correction

22 and 23 September 2026. Newest entry first. Moved verbatim from the project plan.

## Status addendum (2026-09-23, afternoon): scarcity inputs for the tree correction — registered

**Why.** The best honest model (GBM on low-hinge gate-safe LEAR, `lear-gbm-de-…094701`)
still misses peaks: on 2020-01..2026-09-21 hours with an actual price above 200 EUR/MWh
(6,123 h) it has MAE 41.7 and bias −13.9 (LEAR under it: 44.1 / −28.8). Its inputs describe
German demand net of wind and solar only. They say nothing about supply: how much capacity is
out, and whether the neighbours can export. A tree cannot learn a scarcity kink from a
variable it never sees. Correction to an earlier claim: TTF and EUA were already features of
`lear-gbm-de`; what is new in step A is using them as a price *level*.

**Arms** (all `lear-gbm-de`, base `lear-de-…093701`, first fit 2020-01, monthly refits;
scored on 2020-01-01..2026-09-21 with `_scratch/phase2_nonlinear/peaks.py`; reference G0 =
`094701` rerun on the rebuilt dataset):
- **G1 (step A, fuel level):** `scale_target=true`. The tree learns LEAR's error in units
  of a gas-plant marginal cost, max(20, 2·TTF + 0.37·EUA) with 2-day-lagged settlements
  (EUA proxy counts 0 before 2021-10). Same features.
- **G2 (step B, neighbours):** G0 or G1, whichever has the lower MAE, plus
  `features=["neighbours"]`. Features: day-ahead residual load (TSO load forecast minus
  wind and solar forecasts) of FR, and summed over FR, NL, BE, AT, PL, CZ, CH, DK1, DK2;
  the regional total including DE; its daily max. Same convention as DE's inputs. Caveat:
  wind/solar day-ahead forecasts are due by 18:00 D−1 under EU 543/2013, so their
  availability before the gate has to be checked live before production use.
- **G3 (step C, outages and margin):** G2 plus `features=[..., "outages"]`. Unavailable
  capacity by fuel type in DE and FR (ENTSO-E 15.1/15.2, planned plus forced), each outage
  message in the version that was current at D−1 10:00 UTC. The version rule must leave
  out later edits and withdrawals, which are the backtest leak here. Plus a margin feature:
  installed dispatchable capacity minus unavailable capacity minus DE residual load. The
  implementation of the version rule is recorded before the run.
- **D3 (fully non-linear):** `direct=true` with G3's feature set and target handling. The
  tree forecasts the price itself from calendar, forecasts, fuels, and price lags (D−1 from
  UTC hours 0–21 only, and D−7). No LEAR involved.

**Predictions** (G0 today: MAE 14.675, rMAE 0.387, h16–18 18.93, >200 MAE 41.7 / bias
−13.9, Sept-2026 h16–18 34.1):
(19) G1 beats G0 by ≥ 0.05 MAE (DM p < 0.05). Its >200 bias shrinks to ≥ −11: a fixed
error in € is wrong when gas costs move 10×.
(20) G2 beats its parent by DM p < 0.05, with h16–18 MAE down ≥ 0.3 and Sept-2026 h16–18
down ≥ 2. Scarcity evenings are regional.
(21) G3 beats G2 by DM p < 0.05, with >200 MAE down ≥ 2 vs G2. Outages are the supply side
that no input has covered so far.
(22) D3 loses to G3 overall by ≥ 0.3 MAE and has a worse >200 bias: trees cannot
extrapolate above their training range, and LEAR's linear base is what lets the stack do so.
D3 still beats LEAR `093701` alone.

**Results so far (same day).** G0 rerun on the rebuilt dataset (`151234`) reproduces `094701`
exactly.

| arm | run | MAE | rMAE | h16–18 | >200 MAE / bias | Sept h16–18 | DM vs G0 |
|---|---|---|---|---|---|---|---|
| G0 | `151234` | 14.675 | 0.387 | 18.93 | 41.7 / −13.9 | 34.1 | — |
| G1 fuel level | `145542` | 14.803 | 0.390 | 19.22 | 42.4 / **−1.0** | 33.1 | −0.8 (p 0.79) |
| G2 neighbours | `151236` | **14.175** | **0.373** | 18.58 | 41.0 / −15.2 | 34.5 | **7.3** |

(19) **missed** on MAE: fuel scaling costs 0.13. Its bias half came true: the >200 bias
nearly vanishes. (20) **half met:** DM 7.3 and h16–18 −0.36 hold, Sept-2026 h16–18 does not
(+0.5). G2 therefore builds on G0.

**Registered after these results, before the run:** arm G2s = G2 + `scale_target=true`.
Prediction (23): G2s is within 0.1 MAE of G2 and keeps most of G1's bias fix
(>200 bias ≥ −5). If so, G3 builds on G2s: a model that stops under-forecasting peaks is
worth a tie on MAE ahead of the quantile step.

Result: G2s (`151653`) scored MAE 14.371, +0.20 over G2 (DM −1.4), with >200 bias −3.3 and
Sept h16–18 32.6. **(23) missed** on the MAE margin; G3 builds on G2. Reading: bias on
hours *selected by a high outcome* is not a defect of a median forecast. Any forecast that
minimises absolute error regresses towards the typical price, so it under-shoots the hours
that turned out extreme. Fuel scaling buys back that bias by forecasting higher peaks on
average, and pays for it on every other hour. What the peaks need is a forecast
distribution, not a shifted median. That is the quantile step's job, and G1/G2s show that
the fuel level is the right unit for its upper quantiles.

**Outage version rule (recorded before any G3 run).** Finding: ENTSO-E re-stamped every
outage message dated before the 2025-10-05..07 platform migration. All revisions of a
January-2024 message carry `createdDateTime` values from those three days (checked on the
probe sample and on four multi-revision messages queried per mRID). Revision contents
survive, their publication times do not. So a true as-of reconstruction exists only from
2025-10 on. Rules, with cutoff c = 10:00 UTC on D−1:
- *Exact* (2025-10 onward, validation only): per message, the latest revision with
  createdDateTime ≤ c; withdrawn messages count only for revisions before the withdrawal.
- *Approximate* (the whole history, used by G3): latest version only.
  - **Planned** messages: counted from the latest schedule. Leak: postponements and
    cancellations published after c.
  - **Forced** messages: counted only if the outage started before c − 1 h (REMIT's
    one-hour publication rule makes it public by c). The unavailable MW at c is held flat
    over all of D, a persistence forecast, so later revisions to its end date never enter.
  - Only generation units (A80) of zones DE_LU and FR; wind and solar outages dropped.
- Features: unavailable MW for DE thermal (nuclear, lignite, hard coal, gas, oil), DE
  total, FR nuclear, FR total. Plus DE margin = installed dispatchable capacity (ENTSO-E
  installed capacity per type, yearly: fossil, nuclear, hydro storage, biomass) − DE
  unavailable dispatchable − DE residual load forecast.
- Validation before trusting G3: on 2025-10..2026-09, the approximate vs the exact
  features hour by hour. Required: correlation ≥ 0.9 and mean |diff| ≤ 10 % of the mean.
  Otherwise the G3 result is reported as optimistic.

**Registered (2026-09-23, before any full run): quantile network `qnn-de`.** The user's
call: the pinball step goes straight to a neural network with 99 percentiles, run after G3,
on the pod, with fixed sensible settings first and an Optuna search only if it performs
reasonably. Design (commit `c3c5313`):
- **Inputs:** one sample per UTC day. LEAR's gate-safe blocks: price lags d−1 (hours 0–21),
  d−2, d−3, d−7. Load, RES and neighbour-sum residual load at d, d−1 (0–21), d−7. TTF and
  EUA (2-day lag). Weekday dummies. 313 inputs, median/MAD + asinh scaled on the training
  window. G3's outage features are added as a second arm if they pass validation.
- **Network:** MLP 256-256, ELU, dropout 0.1. Output 24 hours × 99 percentiles, built from
  a median plus softplus steps outwards, so they never cross. Loss: mean pinball in the
  scaled space. Monotone scaling keeps percentiles valid after the inverse transform.
- **Training:** AdamW, lr 1e-3, weight decay 1e-4, batch 32, ≤ 400 epochs, early stop
  (patience 30) on a random 15 % of training days. Expanding window from 2018-12, monthly
  refits from 2020-01. Each refit trains on days ≤ M−2 only: UTC 22–23 of M−1 belong to
  M's auction. 4 seeds, averaged percentile by percentile.

A smoke test (Jan–Feb 2024, 2 seeds, before a fix to the head's start-up spread) gave
median MAE 6.84 vs G2 9.23 and LEAR 10.72 on the same hours. Too short to trust, and
suspicious enough that the leak tests were written before any further run.

Predictions for 2020-01..2026-09-21:
(24) median MAE < G2's 14.175, DM p < 0.05.
(25) calibration: 80 % central interval covers 75–85 %; the 1st and 99th percentiles are
each exceeded 0.5–3 % of the time (smoke: 11 % below the 1st, so this can miss at the low
end, where the negative hours are).
(26) on hours > 200 EUR/MWh the 90th percentile is exceeded ≤ 35 % of the time, and the
median's bias there is ≥ −10 (G2: −15.2).
Decision: if (24) holds or the median ties G2 within 0.3 MAE with (25) met, run Optuna
(pod, validation year 2025 trained through 2024, 30–60 trials). If not, stop there.

**Result (same day, pod, 20 min, run `qnn-de-20260923-155904`).** Median MAE **16.18**
(rMAE 0.426) vs G2 14.175 and LEAR 16.32; DM vs G2 −8.1. Mean pinball 5.84 (CRPS ≈ 11.7).
**(24) missed**, and not within 0.3, so by the rule above no Optuna yet. **(25) missed:** the
80 % interval covers 69 %, the 98 % interval 93.6 %; the median is exceeded 56.7 % of the
time (biased low). **(26) half:** the 90th percentile is exceeded 33 % of the time on
>200 hours (met), but the median's bias there is −52 (missed). By year (MAE):

| year | QNN | G2 | LEAR | QNN bias |
|---|---|---|---|---|
| 2020 | 4.28 | 4.26 | 4.70 | +0.7 |
| 2021 | 16.42 | 12.43 | 14.19 | −10.2 |
| 2022 | 40.31 | 30.97 | 34.56 | −26.3 |
| 2023 | **13.97** | 15.45 | 18.60 | +1.3 |
| 2024 | 12.09 | 11.43 | 13.50 | −0.8 |
| 2025 | 12.09 | 10.87 | 12.81 | −2.6 |
| 2026 | 13.54 | 13.73 | 15.79 | −3.3 |

Sept 2026: QNN 19.2 (h16–18 30.9) vs G2 22.0 (34.5). Reading: the loss is almost all
2021–22, where the median trails the price rally by 10–26 EUR/MWh. Outside the crisis the
network alone is level with LEAR + trees + neighbours. The failure is structural, not
hyperparameters. Targets are scaled by the training window's median and MAD, which the
expanding window anchors to the cheap 2019–20 levels, and refits come only once a month.
So in 2022 the prices sit far out in the asinh tail, where the output saturates. The
smoke test's 6.84 on Jan–Feb 2024 was two calm months, not a leak.

**Registered (2026-09-23, after that result, before the run): QNN level fix.** One arm, the
same network and settings, three structural changes: `window_days=730` (rolling two years,
so the scaler follows the current level), `refit="week"` (training still ends two days
before each week), and `fuel_scale=true` (target and price lags divided by that day's
max(20, 2·TTF + 0.37·EUA), a positive per-day factor, so percentiles scale back exactly).
Predictions: (27) 2022 MAE drops below 34 (from 40.3) and the 2021–22 bias halves;
(28) overall median MAE ≤ 14.5, i.e. within 0.3 of G2 (14.175); (29) 80 % coverage moves
to ≥ 74 %. If (28) holds, Optuna runs on this configuration.

**Result (pod, ~12 min, run `qnn-de-20260923-170301`).** Median MAE **13.36** (rMAE 0.352)
vs G2 14.175: **DM 4.2, p < 0.001, the best point forecast so far**, and from a network on
its own. Mean pinball 5.84 → 4.94. By year vs G2: 2020 4.23/4.26, 2021 11.42/12.43, 2022
27.48/30.97, 2023 12.78/15.45, 2024 12.19/11.43, 2025 12.12/10.87, 2026 13.43/13.73. Bias
2021/22: +2.9/−2.0 (was −10.2/−26.3). Peaks: >200 MAE 32.4 (G2 41.0), bias −13.8; h16–18
16.6 (G2 18.6); Sept 2026 18.1, h16–18 **25.1** (G2 34.5). (27) **met** (27.5, bias
gone). (28) **met, and then some.** (29) **missed:** 80 % coverage 68.5 %, 98 % 92.4 %.
The bands are still too narrow, although the median is now unbiased (exceeded 50.3 %).
On >200 hours the 90th percentile is exceeded 22 % of the time.

**Registered (before the search): Optuna on the level-fix network (`qnn-tune`).** Objective:
mean pinball over the 99 percentiles in EUR/MWh on **2025** (validation), refits every 4
weeks, 2 seeds, fuel scaling on. Search space: 1–3 layers, width 64–512, dropout 0–0.4,
lr 1e-4–3e-3, weight decay 1e-6–1e-2, batch 16–128, rolling window 1–4 years. TPE sampler
(seed 0), about 60 trials, the level-fix configuration enqueued as trial 0. The winner
then reruns the full weekly backtest with 4 seeds. **Holdout: 2026-01-01..09-21**, never
seen by the search; the full span 2020–26 includes the tuning year and is reported but
marked as such. Predictions: (30) the best trial beats trial 0 on 2025 pinball by ≥ 3 %;
(31) on the 2026 holdout the tuned network beats the level fix on pinball, DM p < 0.05 on
per-day CRPS-approximating pinball; (32) the 80 % coverage stays below 75 %. Pinball
tuning alone will not fix calibration; that needs a separate recalibration step (e.g.
conformal widening), registered separately if (32) holds.

**Results (same evening).** Search `qnn-tune-20260923-172006`, 60 trials, ~45 min on the
pod. Best: 3 × 256, dropout 0.28, lr 5.0e-4, weight decay 8.5e-5, batch 32, window 1,460
days. 2025 pinball 4.391 vs trial 0's 4.744 (−7.4 %). The top trials all used the
four-year window. The full weekly backtest with 4 seeds is `qnn-de-20260923-182551`
(~35 min):

| span | metric | level fix `170301` | tuned `182551` |
|---|---|---|---|
| **holdout 2026-01..09-21** | pinball / median MAE | 5.021 / 13.33 | **4.723 / 12.66** |
| | 80 % / 98 % coverage | 70.0 / 93.5 % | 77.2 / 96.3 % |
| | DM on daily pinball | — | **3.56, p = 0.0002** |
| Sept 2026 (1–21) | pinball / MAE / h16–18 | 6.53 / 18.08 / 25.1 | **5.71 / 16.64 / 25.8** |
| full 2020–26 (contains the tuning year) | pinball / MAE | 4.935 / 13.36 | **4.784 / 13.16** (DM 4.9) |
| | 80 % / 98 % coverage | 68.5 / 92.4 % | 75.6 / 96.2 % |

Against G2, full span: MAE 13.16 vs 14.18 (DM 5.05), >200 MAE 32.7 vs 41.0 with bias
−11.4 vs −15.2, h16–18 16.95 vs 18.58. 2026 alone: 12.75 vs 13.73. By year (tuned / G2):
2020 4.32/4.26, 2021 11.20/12.43, 2022 27.76/30.97, 2023 12.26/15.45, 2024 11.79/11.43,
2025 12.02/10.87. **(30) met** (−7.4 %). **(31) met** (holdout DM 3.56). **(32) missed, in
the good direction:** tuning widened the bands (dropout 0.28, four-year window), and 80 %
coverage rose to 75.6 % overall and 77.2 % on the holdout. Still short of 80 %: the 1st
percentile is undercut 1.5 % of the time, the 99th exceeded 2.2 %, the 90th 12.7 %; on
>200 hours the 90th is exceeded 18 %. **Best model of the project: the tuned quantile
network.** Next: a small calibration step (conformal widening per hour, fitted on a
trailing window) for the last ~3–5 pp of coverage, then the fan-chart page.

**Registered (2026-09-24, before the run): rolling PIT recalibration** (`models/recalibrate.py`)
of `182551`. Weekly: fit on the PIT values of the forecast hours of days up to S−2, trailing
365 days, all hours pooled. Serve level τ from the model's level G⁻¹(τ), with exponential
tails beyond the 1st/99th percentiles. First applied 2021-01-01 (2020 is the first
window). Predictions on the 2026 holdout: (33) 80 % coverage lands in 78–82 % and 98 %
coverage in 97–99 %; (34) mean pinball is not worse than 4.72 + 0.02, since recalibration
should cost pinball only if the past year misleads.

**Result** (`runs/qnn-de-20260923-182551-cal`, `_scratch/phase2_nonlinear/calibrate_run.py`):

| span | pinball raw → cal | 80 % cov | 98 % cov | worst level error |
|---|---|---|---|---|
| 2021–2026-09-21 | 5.349 → 5.352 | 76.4 → **80.0 %** | 96.6 → **97.8 %** | 4.6 → 1.2 pp |
| holdout 2026 | 4.723 → **4.625** | 77.2 → 84.3 % | 96.3 → **98.6 %** | 11.2 → 2.9 pp |
| Sept 2026 | 5.713 → 5.837 | 80.6 → 85.7 % | 98.6 → 100 % | 7.9 → 8.5 pp |

**(33) half:** 98 % coverage in range, 80 % overshoots to 84.3 %. 2026 was calmer than its
trailing year, so the widening learned in 2025 is a bit too much. **(34) met:** pinball
improves by 0.10. Over 2021–26 the percentiles are now within ~1 pp of nominal. The
recalibrated run is the reference for the fan-chart page.

**Outage validation (2026-09-23, before G3): the registered approximation fails.** Exact
pre-gate unavailability was reconstructed from real revision timestamps (617 of 625
multi-revision DE messages complete, nothing pending) for Nov–Dec 2025 (DE) and Nov
2025–Jan 2026 (FR), then compared hour by hour with rule A (the registered one) and rule B
(only outages running at the cutoff, planned or forced, held flat):

| feature | exact mean | rule A: bias / corr / mean abs diff | rule B |
|---|---|---|---|
| DE thermal | 6,706 MW | +1,964 / 0.48 / 31 % | +1,975 / 0.27 / 36 % |
| DE dispatchable | 8,210 | +1,986 / 0.36 / 25 % | +2,119 / 0.13 / 31 % |
| FR nuclear | 9,735 | +1,539 / 0.65 / 17 % | +1,555 / 0.65 / 18 % |
| FR total | 12,172 | +1,889 / 0.65 / 17 % | +2,100 / 0.63 / 19 % |

Required was correlation ≥ 0.9 and ≤ 10 %; both rules miss by far. Cause: German REMIT
publication is late. Among "planned maintenance" messages starting in Nov–Dec 2025, the
median went out 13 h before the start, a quarter after it had begun, and 10 % more than
61 h late. Forced messages: median 0.2 h after the start, 10 % more than two days late. A
message's final version therefore contains outages nobody could see at the gate, whatever
rule filters it. **Pre-2025-10 pre-gate unavailability is not recoverable from ENTSO-E.**
Per the rule above, G3 runs with rule A and its result is an optimistic upper bound: no
gain there means outages are out; a gain is untrustworthy until it is re-measured on
exact data. Clean route: daily 10:00 UTC outage snapshots from now on, plus the exact
reconstruction from 2025-10, then re-test once there is a year or more of it.

**G3 and D3 results (same evening, laptop).**

| arm | run | MAE | h16–18 | >200 MAE / bias | Sept 26 / h16–18 | DM vs G2 |
|---|---|---|---|---|---|---|
| G2 | `151236` | 14.175 | 18.58 | 41.0 / −15.2 | 22.0 / 34.5 | — |
| G3 = G2 + outages (rule A, upper bound) | `175737` | 14.231 | 18.48 | 41.7 / −11.9 | 20.7 / 32.6 | −0.9 (p 0.82) |
| D3 direct trees, G2 features | `180452` | 17.367 | — | — | — | — |

**(21) missed:** even the leaky outage features add nothing overall. They nudge the peak bias
and September, but not beyond noise. Outages stay out of the tree correction. The only
route left is exact snapshots, re-tested once they cover a year. **(22)** D3 loses to the
stack by 3.1 (met), but also to LEAR alone (16.32, missed). Its by-year profile mirrors
the first QNN: fine in calm years (2023 13.2 vs LEAR 18.6), lost in the rally (2022 43.7).
D3 ran on G2's features rather than G3's, since G3's outage columns are not honest. Both
fully non-linear failures in 2021–22 are the level problem that fuel scaling and a
rolling window fixed for the network.

**Decision rule.** The best G arm becomes the point reference for the pinball (quantile)
step. If (21) misses, outages stay out of the production path; the as-of pipeline is the
expensive part.

## Status addendum (2026-09-23): Phase 2 start — bench verified, hinge experiment registered

**Data refreshed** through 2026-09-23 via `pep fetch-{entsoe,smard,energy-charts,fuels,capacity}`
+ `pep build-dataset` (102,705 rows; forecast columns gap-free after SMARD patching; API2 coal
ticker dead since 2025-12-30 — unused by any model, but it freezes `complete_rows`).

**September bench = plain `pep run lear-de`** (`window=371`, academic, 2026-09-01..21): MAE
23.284 (h16–18 39.85, h00–06 11.97). The model inputs are identical to the `postgate_rescore.py` frame except
one hour (2025-10-25 22:00 UTC RES: SMARD-patched 38,684 vs interpolated 40,597 MW); with
that hour interpolated the dataset run reproduces the post-gate forecast **bit-exactly**
(23.187). So no scratch frame needs promoting. **Noise floor, measured:** that single
1.9 GW input hour, 11 months before the test window, moves September MAE by 0.1 and single
hours by up to 25 EUR/MWh (LASSO selection flips). September deltas of a few tenths are not
evidence; verdicts come from DM on the long tier.

**On residual load:** no run in any repo ever trained a model on it. Linear residual load is
redundant in LEAR by construction (L − R lies in the span of L and R already present), so a
non-result would have been expected. A hinge is not in that span.

### Registered experiment (2026-09-23): hinge-LEAR

**Design.** `pep run lear-de --set exog=academic --set hinge=[0.1,0.9]`: plain academic LEAR
plus same-day (lag 0) terms max(0, k_lo − RL) and max(0, RL − k_hi), RL = load − RES
forecast; knots = q10/q90 of RL over each calibration window (re-estimated daily, never
the target day); terms divided by the window's RL MAD and exempt from the asinh scaling
(`models/lear.py::hinge_features`). 247 → 295 weights (n > p at 357 rows). Arms:
long tier window 364, 2019-01-01..2026-09-21 vs plain academic on the same fresh data;
September tier window 371. Informational (inputs only, no fit): over 2025-08-26..2026-08-31
q10 = 5.9 GW, q90 = 47.3 GW, and 88 % of negative-price hours have RL below q10.

**Pre-registered predictions (before any hinge fit):**
1. Long tier, negative hours: sign recall rises by ≥ 10 pp over the baseline, and the depth
   ratio (median forecast / median actual on jointly negative hours) at least halves.
2. Long tier, hours with actual ≥ 0: MAE no worse than baseline + 0.10 EUR/MWh.
3. Long tier overall: rMAE lower by ≥ 0.005, DM (hinge better) p < 0.05.
4. September: hours 16–18 improve by **less than** 3 EUR/MWh on 39.85. The high hinge does
   not fix scarcity evenings, because scarcity is not a function of RL alone (imports,
   outages, the slope moves within the year). Overall September change within ±1.0.

**Registered add-on (2026-09-23, after the September hinge run, before any long-tier
result).** September already showed hours 16–18 at 39.85 → 33.21 (prediction 4 refuted)
and negatives *deeper* (median −26.3 vs −18.8, 34 h). Single-hinge ablations on the long
tier separate the two terms: high-only `hinge=[0.0,0.9]`, low-only `hinge=[0.1,1.0]` (a knot
at quantile 0/1 zeroes that term on the training window). Predictions: (5) high-only
carries ≥ 70 % of the full hinge's MAE gain at hours 16–18; (6) low-only moves sign recall
more than high-only does, and (in light of September) its depth ratio does **not** halve.

**Registered step 3 (2026-09-23, before any fit): gradient-boosted correction of LEAR.**
Target: out-of-sample error of the long-tier LEAR run (actual − forecast). Model: sklearn
HistGradientBoosting, absolute-error loss, expanding window, monthly refits, first
prediction month 2020-01. Features: hour, weekday, day-of-year harmonics, load, RES and
residual load forecasts plus the day's RL max/min, TTF and EUA (2-day lag), LEAR's own
forecast, and LEAR's error at the same hour on D−1 and D−7 (legal: D−1 prices come out of
the D−2 auction). Predictions: (7) on 2020-01..2026-09 it beats its own LEAR base by
≥ 0.02 rMAE, DM p < 0.01; (8) on September 2026 it cuts hours 16–18 by more than the
hinge did; (9) negative-hour depth ratio at least halves — trees can learn the floor that
a hinge could not.

**Registered (2026-09-23, before the run): backtest night-hour leak.** UTC 22–23 of D−1
are local 00:00–01:00 of delivery day D, cleared in the auction being forecast; plain
`lear-de` feeds them to LEAR as lag-1 prices (and as the D−1 training target), production
cannot (`daily_forecast.lear_forecast` heals them from 24h-lag). Evidence so far: the
long-tier plain run has MAE 3.7 at hour 0 UTC, rising monotonically to 10.4 at hour 4.
`--set gate_safe_prices=true` mirrors production's healing for prices only. Predictions:
(10) hour-0 MAE at least doubles and hours 0–1 together lose ≥ 3 EUR/MWh; (11) overall
rMAE worsens by ≥ 0.005 — every lear-de backtest number so far is flattered by that much.

**Registered (2026-09-23, after long-tier hinge and GBM-on-plain results, before this run):
GBM on hinge-LEAR.** Trees extrapolate flat, a hinge extrapolates linearly — on September
evenings GBM-on-plain lost (38.8 vs 36.3) where the hinge won (32.6). Prediction (12):
`lear-gbm-de` with the long hinge run as base keeps GBM-on-plain's overall gain
(MAE ≤ 13.80 on 2020-01..2026-09-21) and lands September hours 16–18 at ≤ 34.

**Registered (2026-09-23, after GBM-on-hinge, before any run): window ensemble.** Result
that motivates it: GBM-on-hinge ties GBM-on-plain overall but September hours 16–18 fall
back to 36.6 — whatever is trained on history cannot see a new scarcity regime, so the
remaining lever is adaptation speed. Arms: plain academic LEAR at windows 56 and 84
(2019-01-01..2026-09-21), averaged hour by hour with the 364 run (epftoolbox-style
ensemble, computed offline). Predictions: (13) the {56, 84, 364} mean beats 364 alone by
≥ 0.01 rMAE overall; (14) it cuts September hours 16–18 by ≥ 3 EUR/MWh vs 364's 36.3.

**Registered (2026-09-23, after the high-only ablation beat both hinges, before this run):**
(15) `lear-gbm-de` on the high-only base beats GBM-on-plain by ≥ 0.05 EUR/MWh MAE on the
common span with DM p < 0.05, keeping depth ratio ≤ 1.6.

**Registered (2026-09-23, after GBM-on-high-only, before this run):** (16) GBM on the
low-only base does **not** beat GBM on high-only (MAE ≥ 13.45): trees already learn the
floor the low hinge gives LEAR, while the high hinge supplies the one thing trees lack —
linear extrapolation above the knot.

**Registered (2026-09-23, before the long run): consistent gate-safe LEAR.** The first
`gate_safe_prices` run healed only the forecast day (production's scheme) and scored rMAE
0.532 vs 0.409 (hour 0: 3.7 → 19.3) — a train/test mismatch: every training row still
carried the target-auction hours, so the model leaned on them and then met stale values.
Redefined (commit after ee88ca8): lag-1 hours 22–23 come from d−2 on EVERY row. September
check (window 371, official inputs): MAE 29.40 vs leaky 23.28 vs **live 29.74**; hours
0–3 at 20–22 vs leaky 5–8 vs live 24–30. Predictions for the long tier: (17) consistent
gate-safe plain lands at rMAE 0.46–0.51 — worse than every published backtest number,
better than the production-style mismatch (0.532); (18) the high-only hinge's gain
survives it (≥ 0.005 rMAE, DM p < 0.05).

**Decision rule.** 1–3 met → hinge-LEAR becomes the linear baseline that step 3 (gradient-
boosted correction of LEAR's out-of-sample error) must beat. 1 met, 3 not → kept as an
ablation. 1 missed → the zero regime needs more than a hinge; recorded as such.

### Results (2026-09-23, same day)

Long tier = 2019-01-01..2026-09-21 on a 32-core RunPod (Python 3.13; laptop runs Python
3.11 — all long-tier arms share the pod, so comparisons are like for like). Step-3 runs on
the laptop (2020-01..). Scored with `pep score-run` / `_scratch/phase2_nonlinear/table.py`.
Reference: plain academic LEAR `lear-de-20260923-081457`, rMAE 0.4085, sign recall 59.6 %,
depth ratio 3.76.

| # | prediction | verdict | numbers |
|---|---|---|---|
| 1 | hinge: recall +10 pp, depth halves | **missed** | recall +7.1 pp; depth 3.76 → **4.35** (deeper) |
| 2 | hinge: no MAE loss on hours ≥ 0 | met | 13.74 → 13.52 |
| 3 | hinge: rMAE −0.005, DM p < 0.05 | **missed narrowly** | −0.0042; DM 2.3, p = 0.010 |
| 4 | Sept 16–18 gain < 3, overall ±1.0 | **refuted** | −6.6 (39.85 → 33.21); overall −1.08 |
| 5 | high-only carries ≥ 70 % of evening gain | met | 116 % (h16–18 18.89 → 18.41); rMAE 0.3976, DM 8.4 |
| 6 | low-only moves recall more; depth not halved | met | recall 65.5 vs 60.0 %; depth 4.19; rMAE 0.3942, DM 9.1 |
| 7 | GBM on plain: −0.02 rMAE, DM p < 0.01 | met | 0.408 → **0.362** (2020–); DM 13.0; wins 66 % of days |
| 8 | GBM beats hinge on Sept 16–18 | **refuted** | GBM 38.8 vs plain 36.3 vs hinge 32.6 |
| 9 | GBM halves the depth ratio | met | 3.96 → **1.42**; recall 60.4 → 68.9 % |
| 10–11 | gate-safe (production scheme): h0 doubles, rMAE +0.005 | met, massively | h0 3.7 → 19.3; rMAE 0.409 → 0.532 (a train/test mismatch — see below) |
| 12 | GBM on hinge: keeps gain, Sept 16–18 ≤ 34 | half | 13.75 (met); Sept 36.6 (missed); ties GBM-on-plain, DM p = 0.61 |
| 13 | window ensemble {56,84,364}: −0.01 rMAE | **missed** | −0.005, DM p = 0.13 |
| 14 | ensemble cuts Sept 16–18 by 3 | **refuted** | 39.9 (w56 47.4, w84 46.9) vs 36.3 |
| 15 | GBM on high-only beats GBM on plain | met | 13.45 vs 13.74, DM 5.0; depth 1.39 |
| 16 | GBM on low-only does not beat GBM on high-only | **missed (literal)** | 13.433 vs 13.452 — a tie, DM p = 0.36 |
| 17 | consistent gate-safe plain at rMAE 0.46–0.51 | **missed (better)** | **0.4432** |
| 18 | high-only gain survives gate-safe | met | 0.4432 → 0.4330, DM 8.9 |

**Reading.** (a) A hinge is not what the zero regime needs (decision rule, prediction 1):
the low term *deepens* negatives. Trees learn the floor (depth 1.4) where no linear term
did. (b) Each hinge alone beats plain LEAR clearly, yet both together are worse than
either — the both-hinge run logged many unconverged Lasso fits (duality gaps 1–3);
suspected optimisation artefact, **open**. (c) September's scarcity evenings defeat
everything trained on history: trees extrapolate flat, short windows lack data; only the
linear high hinge helped (and the trees on top wash it out again). (d) Best model today:
GBM on a single-hinge LEAR base, rMAE 0.354 vs 0.408 — under the leaky convention below.

**Finding: every `lear-de` backtest so far leaks two target-auction prices.** LEAR's UTC
day D−1 hours 22–23 are local 00:00–01:00 of delivery day D, i.e. cleared in the auction
being forecast; plain `lear-de` feeds them in as lag-1 prices (hour-0 MAE 3.7, rising
monotonically with distance from midnight). Production cannot see them and heals them
from 24h-lag *on the forecast day only* — while training on history that has them: a
train/test mismatch. `gate_safe_prices=true` (commit 1a63aae) drops lag-1 hours 22–23 on
every row. Long tier:

| scheme | rMAE | h0 MAE | Sept MAE (1–21) |
|---|---|---|---|
| leaky backtest (all published numbers) | 0.4085 | 3.7 | 23.04 |
| production scheme (heal forecast day only) | 0.5321 | 19.3 | 29.09 |
| **consistent gate-safe** | **0.4432** | 9.6 | 27.31 |

Consequences: (1) published backtest numbers are flattered by ≈ 0.035 rMAE; (2) the
production scheme costs ≈ 0.09 rMAE (≈ 3 EUR/MWh) against the consistent one — the
September production-scheme backtest (29.09) sits next to the real live MAE (29.74);
(3) **the 2026-09-22 surrogate cost is mostly this leak**: the post-gate rescore used the
leaky scheme. September, window 371, official inputs: leaky 23.28 → consistent gate-safe
27.37 → live 29.74, so the real live-input cost is ≈ 2.4, not 6.5, and the "night-wind"
attribution (hours 00–06) is largely the leak (gate-safe night hours 20–22 vs leaky 5–8
vs live 24–30). Step 3's own D−1 error features exclude UTC 22–23 (fixed before scoring;
the fix moved GBM MAE by 0.02).

**Everything re-run gate-safe (the honest numbers).** Long-tier LEAR arms 2019-01..,
GBM arms 2020-01.. (DM vs the first row of each block):

| arm | rMAE | Sept MAE | Sept h16–18 | depth | DM |
|---|---|---|---|---|---|
| LEAR gate-safe `091935` | 0.4432 | 27.31 | 38.2 | 3.83 | — |
| + high hinge `092728` | 0.4330 | 26.97 | 36.9 | 3.52 | 8.9 |
| + low hinge `093701` | 0.4296 | 26.77 | 37.8 | 4.38 | 7.8 |
| GBM on LEAR gate-safe `lear-gbm-de-…092912` (2020–) | 0.3914 | 23.42 | 39.6 | 1.59 | 12.5 |
| GBM on high-hinge gate-safe `…093730` | 0.3867 | 21.48 | 35.5 | 1.58 | 13.5 |
| GBM on low-hinge gate-safe `…094701` | 0.3866 | 21.16 | 34.1 | 1.55 | 13.3 |

(The GBM rows' DM is against LEAR gate-safe on 2020–, where it scores 0.443.) GBM on a
single-hinge base beats GBM on plain LEAR (DM 3.1, p < 0.001); high vs low base is a tie
(DM p = 0.48). **Best honest model: GBM correction on single-hinge gate-safe LEAR, rMAE
0.387** — better than every leaky LEAR number ever published here (0.407).

### Next steps (proposed 2026-09-23, for the user)

1. **SHIPPED 2026-09-23 (public repo `24bbbbb`, CI green):** production `lear_forecast`
   runs `forecast_day(gate_safe=True)`, which drops lag-1 hours 22–23 of prices AND TSO
   forecasts on every row (the production path also lacks the boundary TSO forecasts, so
   the prices-only variant was not enough — a 21-day check had it losing). Replay of the
   production function on a pod, 2024-10-01..2026-09-21 (721 days, pre-gate data,
   official exog; `_scratch/phase2_nonlinear/pod_prod_dryrun.py`): MAE 16.24 → 14.73,
   hour 0 16.5 → 8.0, DM 10.7, 473/721 days won; filling the boundary with a perfect
   surrogate instead ties (DM −0.74). Repos now diverge: nl's `build_xy(gate_safe)` drops
   price lags only — reconcile on the next sync.
2. **Re-stated 2026-09-23 (website `76501c6`),** pod runs with the shipped definition
   (code d8a18e8), long tier 2019-01-01..2026-09-21 (67,704 h): academic-364 MAE 15.21 /
   rMAE 0.442 (`133950`; was 13.9/0.41), w56 17.56/0.511 (`134504`), w84 17.13/0.498
   (`134542`), extended-364 18.08/0.526 (`134644`); naives 34.37 / 27.88. Input costs,
   2024-10-01..2026-08-25, gate-safe vs leaky rerun (leaky reproduces the published
   +0.14/+0.31/+0.43): 12Z +0.18, load surrogate +0.28, evening +0.45 EUR/MWh (runs
   `140326..141251`). Same-horizon 2016–17 gate-safe: w56 4.597, w84 4.469 vs benchmark
   4.593/4.529 — the "our data 4–6 % better" claim was mostly the leak. Still open:
   `promo/peaks-*` (built on leaky arm-C backtest through 2026-08-15) and the 23
   backfilled post-gate days 07-25..08-17 in `history.json`. The 2026-09-22 surrogate-cost
   claim (≈ 2.4, not 6.5) is corrected in the results block above.
3. **Ship candidate:** GBM correction on single-hinge gate-safe LEAR — needs a production
   path (monthly refit of the tree on the rolling backtest's errors) and a live A/B.
4. **Open anomaly:** both hinges together < either alone; rerun with higher Lasso
   `max_iter` to test the optimisation-artefact reading.
5. **Probabilistic step:** the same tree correction with pinball loss (quantiles) is the
   natural bridge to Phase 2 proper.

## Status addendum (2026-09-22): why live MAE doubled — regime, linearity, and a measured surrogate cost

**Observation:** the published 30-day mean has been climbing since early
September (live pre-gate MAE, first 14 live days 19.3 → last 14 live days
36.3 EUR/MWh). Suspicion was surrogate misalignment or a refit that is not
really happening. Both were checked; neither is the driver.

**1. Skill is flat, the market moved.** The naive same-hour-yesterday
benchmark doubled with us (≈29 → ≈55); MAE/naive has stayed between 0.7 and
0.9 every week since mid-August. Level error and shape error grew in step
(|daily bias| 12.8 → 21.9, bias-removed MAE 15.6 → 28.1). September is a new
regime: TSO evening residual load reached 54–57 GW on 09-14 and 09-22 (August
max ≈46), the evening price-vs-residual-load slope tripled (≈3 → ≈8 EUR/MWh
per GW, hours 16–18 UTC), daily means swung 24 → 108 → 226 EUR/MWh over
09-20..09-22 with a 596 EUR/MWh hour, and 697 on 09-14. Errors sit exactly
there: hours 16–18 UTC went from MAE ≈17 to ≈50 (3×), the rest of the day
only 2×. The 09-22 forecast (MAE 93.8, bias −93.8) was additionally dragged
down by the D-1/D-2 lags from the two cheap weekend days; 09-23 recovered to
≈20 once they rolled through.

**2. The refit is real but is not adaptation.** `run_daily` fits a fresh
LassoLarsIC + Lasso per hour every morning (models/lear.py, no cached
coefficients). But the window is a fixed 364 days with uniform weights: one
new day is 0.3 % of the training data, and a linear model fitted across a
whole year carries an averaged merit-order slope. It structurally cannot emit
a 500 EUR/MWh evening when the current slope is 3× the annual average. This
is the model-class limit Phase 2 exists for.

**3. Surrogate cost measured directly: −6.5 EUR/MWh (≈22 %), constant.**
Post-gate rescoring of 2026-09-01..09-21 with the identical LEAR (371-day
calibration = production's 364 training days) but the *official* ENTSO-E load
and wind/solar forecasts instead of own-RES v2 + load-de:

| period | live MAE | post-gate MAE | delta |
|---|---|---|---|
| 09-01..09-08 | 26.7 | 20.1 | −6.6 |
| 09-09..09-21 | 31.6 | 25.1 | −6.5 |

Official inputs win 18/21 days (losses ≤ +1.9, gains up to −24 on 09-05 and
09-19). The delta is identical in both halves of the month, so the surrogates
are not what is getting worse — but the cost is far above the badge numbers
(+0.4 evening, +0.3 load) and worth fixing. Hourly profile (09-09..09-22):
nearly the whole gain is **hours 00–06 UTC** (post-gate MAE 5–22 vs live
24–40) — own-RES night wind, most plausibly the 00Z-vintage handicap against
the TSO's fresher runs. At **hours 17–18 UTC the official inputs are worse**
(63 vs 27 at hour 17): the evening spikes are the linear model, not the
inputs. Caveat: the TSO cache holds the latest revision, not the 18:00 D-1
first publication, so −6.5 is an upper bound on the real pre-gate gap. 09-22
and 09-23 were not scoreable (TSO wind/solar for local day 09-23 still
unpublished at 16:20 UTC).

**4. Two housekeeping findings.**
- `post_gate: true` days that sit inside the live log (08-18, 08-25, 08-28,
  08-31, 09-09) are bit-identical to the live forecast rows: they used
  own-RES + surrogates and were merely generated late. Only 07-25..08-17 are
  true official-exog reconstructions (reproduced within 0.1 EUR/MWh with
  `calibration_window=364`, i.e. the backfill convention). The site legend
  ("calculated after gate closed") and the 30-day-mean exclusion conflate the
  two meanings.
- Nothing scores the surrogates in production: `forecast_log.parquet` keeps
  only the final price, and the 18:00 TSO snapshot (`pep
  archive-entsoe-forecasts`) is written daily and never read back. The
  hypothesis above was untestable from the pipeline's own artifacts.

Scripts and outputs (local only, `_scratch/` is gitignored):
`_scratch/postgate_rescore_2026-09/` (`postgate_rescore.py` main run,
`fetch_patch.py` cache-gap overlay, `score_extra.py`, `sanity_backfilled.py`,
`postgate_win364.py`; `daily_scores_final.csv`, `hourly_profile_0909_0922.csv`,
`postgate_forecast.parquet`) and `_scratch/analyze.py`, `decomp.py`,
`drivers.py` (history.json decomposition, naive benchmark, TSO drivers,
ENS-vs-TSO wind proxy). Paths inside point at the state-repo clone and the
website repo.

### Next steps (agreed 2026-09-22, for the 09-23 full-time session)

1. **Make the surrogate cost a tracked number.** Log own-RES and load-de
   outputs (MW per hour) in `forecast_log.parquet`; add a refresh-slot step
   that scores them against the archived 18:00 TSO snapshot and against the
   next day's actuals, so `history.json` can carry a per-day surrogate error.
2. **Night-wind fix as the cheap win.** Target hours 00–06 UTC: fresher
   vintage (12Z evening edition already exists; ICON-EU-EPS switch is parked
   and would cut download time), or an explicit hour-of-day / lead-time
   feature in res-de. Measure against the 6.5 baseline above.
3. **Fix the `post_gate` semantics** on the site: split into "late-generated,
   live inputs" (counts like live, or at least is labelled so) vs
   "reconstructed with official inputs".
4. **First non-linear run (Phase 2 start).** The evening-spike numbers are the
   brief: 364-day linear fit undershoots every scarcity evening. Start with
   the hinge-at-zero / piecewise residual-load idea already registered
   (2026-08-29 addendum) and a gradient-boosted residual on top of LEAR,
   scored on 2026-09 with the post-gate frame from
   `postgate_rescore.py` so input noise is held constant. Also worth a quick
   ablation: shorter-window ensemble (epftoolbox LEAR uses 56/84/1092/1456)
   to see how much of the level-tracking error a faster window buys.



**Production incident (2026-08-30/31): the ENTSO-E Transparency Platform went
down and took the daily forecast with it.** The TSO day-ahead load forecast
for delivery 2026-08-31 never appeared pre-gate anywhere (SMARD had nothing
either — a source-data stall, not just the platform); by 08-31 morning the
whole platform (web + API) returned 503. Delivery 08-31 is the first missed
day since going live. All other inputs survived: weather (ECMWF/DWD chain),
capacity (energy-charts), price history (cached), and every archive dataset
kept landing. Precedent says this can last: the platform's December 2025
crash ran **seven days**. Conclusion: the TSO load forecast is the daily
forecast's only hard delivery-time dependency on ENTSO-E — so it gets a
fallback, priced the same way the 12Z weather fallback was priced.
