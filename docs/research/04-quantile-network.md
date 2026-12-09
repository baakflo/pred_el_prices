# The quantile network and the road to 24 production networks

From 24 September 2026. Moved verbatim from the project plan.

## Roadmap (2026-09-24): after the quantile network

State: the best model is the tuned, recalibrated quantile network (`qnn-de-20260923-182551`,
`-cal`). Report page `reports/qnn_architecture/` (published as an artifact). Five work items
from the user, in suggested order. Every experiment is registered here before its run.

**Q&A behind the items.**
- *Why scale by a gas plant's cost?* In the hours that set the German price, the
  marginal plant is mostly gas, sometimes coal, and its bid is roughly fuel plus carbon
  cost. When gas went up 10× in 2021–22, the whole price curve scaled with it
  multiplicatively. A network trained in € learns patterns at its training window's
  level and trails a level shift: v1 lagged 2022 by −26 €/MWh. In units of gas cost the
  target is closer to stationary. An evening at 1.3× gas cost and a solar noon at 0.2× look
  the same whether gas costs 20 or 200. In renewable-surplus hours (price near or below
  zero) gas is not marginal and the scaling carries no meaning, but it does no harm there
  either: small numbers stay small. Caveat: the level fix changed three things at once
  (rolling window, weekly refits, fuel scaling). **Ablation owed:** tuned network without
  fuel scaling.
- *How many seeds?* Seed noise in an averaged forecast shrinks like σ/√n. Going from 4 to 9
  seeds removes a third of it, 4 to 16 half. There is no universal number: the papers
  use 4 (Lago et al. 2021, Marcjasz et al. 2023), set by compute, not measurement.
  Measure it (item 1).

**1. Seed count, measured.** On 2025 (validation), 16 seeds per 4-week refit with the
tuned configuration, per-seed percentiles saved. For k = 1…16, the pinball of 50 random
k-subsets averaged, giving a curve of mean pinball and its spread over k. Pick the smallest k
whose expected pinball is within 0.5 % of k = 16 and whose subset spread is below the
DM-detectable difference. Expectation: the knee lies at 8–12. Cost ≈ 16 × 14 fits, about 20
min on a pod. Production cost of k = 12 weekly: 12 fits × ~2 min, parallel, so trivial.

*Registered (2026-09-24, before the run).* Run: `qnn-de` with the tuned configuration
(3×256, dropout .278, lr 4.98e-4, wd 8.55e-5, batch 32, window 1460, fuel scaling), first
fit 2025-01-01, test end 2025-12-31, refit every 4 weeks, 16 seeds, `save_seeds=true`.
Scorer `_scratch/phase2_nonlinear/seed_curve.py`: 50 random k-subsets per k, Vincentized,
mean pinball; fit pinball(k) = L∞ + c/k.
- **P35.** The smallest k within 0.5 % of the 16-seed pinball is between 6 and 12.
- **P36.** Single seeds differ: max − min pinball over the 16 exceeds 1 % of the 16-seed
  pinball, and the 16-seed ensemble beats the average single seed by 1–3 %.
- **P37.** Four seeds (today's setting) are within 1 % of 16: more seeds are a cheap
  cleanup, not a big lever.

*Result (run `qnn-de-20260924-074708`, 2025, 8,760 h).* Mean pinball of k-seed
ensembles (50 random subsets each), gap to 16 seeds, median DM of the subset vs all 16:

| k | pinball | gap to 16 | subset sd | DM vs 16 |
|---|---|---|---|---|
| 1 | 4.587 | +4.86 % | 0.062 | 4.9 |
| 2 | 4.472 | +2.22 % | 0.041 | 3.7 |
| 4 | 4.417 | +0.98 % | 0.028 | 2.4 |
| 6 | 4.405 | +0.69 % | 0.018 | 2.3 |
| 7 | 4.393 | +0.44 % | 0.021 | 1.5 |
| 8 | 4.385 | +0.25 % | 0.017 | 1.1 |
| 10 | 4.381 | +0.15 % | 0.010 | 0.9 |
| 12 | 4.380 | +0.13 % | 0.009 | 1.2 |
| 16 | 4.374 | 0 | – | – |

Fit pinball(k) = 4.361 + 0.226/k, so 16 seeds are still 0.31 % above the infinite
ensemble and 12 seeds 0.44 %. Single seeds range 4.511–4.721.
- P35 **holds**: the smallest k within 0.5 % is 7.
- P36 **half holds**: the single-seed spread is 4.8 % (> 1 %), but the 16-seed ensemble beats
  the average single seed by 4.6 %, above the predicted 1–3 %.
- P37 **holds on the number, not in spirit**: 4 seeds sit 0.98 % above 16, just inside 1 %,
  but the gap is DM-significant (median DM 2.4). The DM drops below 2 from k = 7 on and
  near 1 from k = 8. Caveat: for large k the subsets share most seeds with the 16, so the
  DM column flatters them.

**Decision: 12 seeds** for weekly production refits and for future backtests where compute
allows (8 is the floor). This matches the user's 9–12 and costs 3× today's fits, which is
still minutes per week.

**Fuel-scaling ablation (item 5), queued on the same pod.** The tuned run `182551`
exactly, with `fuel_scale=false` (weekly, 2020-01..2026-09-21, 4 seeds). Scored with
`qnn_compare.py` against `182551`.
- **P38.** Without fuel scaling the network is worse: 2022 median MAE higher by at least
  2 €/MWh, overall pinball worse, and DM on daily pinball over 2020–26 significant (|DM| > 2)
  in favour of scaling. The rolling window and weekly refits alone do not close the 2022
  gap.

*Result (run `qnn-de-20260924-080200`, fuel_scale=false, vs `182551`).* P38 **holds
clearly.** Over 2020–26 pinball is 5.752 without scaling vs 4.784 with, DM 9.38. The 2022
median MAE is 42.25 vs 27.76 (+14.5 €/MWh), and 2021 is 16.01 vs 11.20. Scaling wins
significantly in 2021, 2022, 2023, 2024 and Sept 2026. In calm-price years it costs a
little but not significantly: 2020 pinball 1.523 unscaled vs 1.560, 2025 4.273 vs 4.354
(DM −1.3 and −1.25). The level fix's gain in 2021–22 comes from fuel scaling, not from the
window or the refit rate.

**2. Distributional head (DDNN), the parameter route.** Same inputs and body, head
256 → 24 × 4. Per hour it outputs the parameters of a Johnson's SU distribution (location
ξ, scale λ > 0 via softplus, skew γ, tail weight δ > 0 via softplus), trained by negative
log-likelihood in the scaled space (Marcjasz, Narajewski, Weron, Ziel 2023). The 99
percentiles are then read off the fitted distribution, so it is scored on exactly the same
pinball, coverage and DM as the quantile head. Arms: JSU and Normal (the simple baseline),
each with the tuned body, the same weekly backtest and 4 seeds (or k from item 1).
Hypotheses to register before the run: fewer outputs (96 vs 2,376) means less overfitting
and smoother tails; the price is that the shape is fixed per hour, which may miss bimodal
hours (zero-price vs gas-set). Optional third arm: head outputs both, with the quantile
head regularised toward the JSU.

*Registered (2026-09-24, before the run).* `qnn-de --set head="jsu"` and `head="normal"`
(`models.qnn.DistMLP`, NLL in the scaled space, early stopping on validation NLL,
percentiles = exact quantiles of the fitted distribution). Everything else as in the tuned
run `182551` (body, optimiser settings, weekly refit, 1460-day window, fuel scaling,
4 seeds, Vincentized), but first fit 2024-01-01 to save pod time; compared with
`182551` on the same days (2024-01..2026-09-21) and on the 2026 holdout, with
`qnn_compare.py`. Handicap to keep in mind: the body's hyperparameters were tuned for the
quantile head.
- **P39.** JSU beats Normal on mean pinball over 2024-01..2026-09, DM on daily pinball > 2
  (prices are skewed and heavy-tailed even after asinh scaling).
- **P40.** JSU vs the quantile head: overall pinball within ±2 %, no significant DM on the
  2026 holdout; JSU is better in the tails (mean pinball of q01–q05 and q95–q99) and worse
  or equal in the body (q25–q75).
- **P41.** Before recalibration, JSU's 80 % band coverage is closer to 80 % than the quantile
  head's (the quantile head sat at 75.6 %).

*Registered after seeing the JSU result, before computing it (so weaker evidence):*
- **P42.** A 50/50 Vincentized blend of the JSU and quantile heads (average percentile by
  percentile, then recalibrate) beats both single heads on 2026 holdout pinball, after
  recalibration, by at least 1 % against the better one.

*Result.* Runs: JSU `qnn-de-20260924-075415` (`-clip`: percentiles clipped to the SDAC
limits [−500, 4000] after the fact; 17 of 23,904 hours were outside, one JSU q99 reached
113,038 €/MWh through the sinh inverse; the clip is now in `backtest`), Normal
`qnn-de-20260924-080723`, blend `blend-qnn-jsu`. Reference: quantile head `182551`.

| 2024-01..2026-09-21, raw | pinball | median MAE | cov80 | tail pb | body pb |
|---|---|---|---|---|---|
| quantile head | 4.434 | 12.10 | 75.0 % | 1.355 | 5.613 |
| JSU | **4.380** | **11.74** | 80.3 % | 1.344 | 5.522 |
| Normal | 4.465 | 11.99 | 81.7 % | 1.360 | 5.636 |

| 2026 holdout, recalibrated | pinball | DM vs quantile-cal |
|---|---|---|
| quantile head | 4.625 | – |
| JSU | 4.598 | 0.43 |
| blend JSU + quantile | **4.559** | **2.07** |

- P39 **holds**: JSU beats Normal, DM 4.39 over 2024–26.
- P40 **holds on the numbers, not on the mechanism**: JSU is within 2 % (1.2 % better raw,
  DM 2.28 over 2024–26; holdout DM 0.95, not significant). But it wins in the body
  (q25–q75), not in the tails, which are equal.
- P41 **holds**: raw JSU coverage 80.3 % vs 75.0 %.
- P42 **half holds**: the blend beats both heads, but by 0.85 % against JSU-cal (DM 1.32),
  below the 1 % bar. Caveat: the blend averages 8 networks vs 4 per head, and the seed
  curve puts 4→8 seeds at about 0.7 %, so part of the gain is ensemble size.

**Decision (user, 2026-09-24):** the production candidate is the JSU head plus the quantile
head, blended, 12 seeds, recalibrated. Open check: the blend vs a single head at the same
total network count, which settles the caveat above.

*Registered (2026-09-24, before the run): equal-network check.* Two new runs from 2024-01-01
with `first_seed=4` (seeds 4–7): quantile head and JSU head, otherwise as `182551` and
`075415`. Averaged with the existing seed 0–3 runs they give 8-seed single heads (Q8, J8).
Compared on the calibrated 2026 holdout and 2025 against the 4+4 blend (B8) and the
8+8 blend (B16).
- **P46.** At equal network count the blend still beats the better 8-seed single head,
  but by less than 1 % and without a significant DM (< 2) on the holdout: most of the blend's
  gain is ensemble size, a little is diversity between heads.
- **P47.** B16 beats B8 by 0.2–0.6 % (in line with the seed curve's 8 → 16 step).

*Result (runs `qnn-de-20260924-093154` JSU seeds 4–7, `-094259` quantile seeds 4–7;
combined as `runs/q8`, `jsu8`, `b16`; all recalibrated from 2025-01-01).*

| recalibrated | 2025 pinball | 2026 holdout pinball | holdout tail pb |
|---|---|---|---|
| Q8 (quantile head, 8 nets) | 4.296 | 4.533 | **1.349** |
| J8 (JSU head, 8 nets) | 4.260 | 4.533 | 1.429 |
| B8 (4 + 4 blend) | 4.263 | 4.559 | 1.406 |
| B16 (8 + 8 blend) | **4.250** | **4.502** | 1.371 |

- P46 **mostly holds, and says more than I guessed**: at equal network count the blend
  shows no diversity gain. On the holdout B8 is behind Q8 (DM −1.19, not significant); in 2025
  it is ahead (DM 2.36). Q8 and J8 tie on the holdout (DM −0.01). So the blend's earlier
  edge over the 4-seed quantile head was ensemble size.
- P47 **holds on 2025, not on the holdout**: B16 vs B8 is −0.3 % in 2025 (DM 1.52), in line
  with the seed curve, but −1.25 % on the holdout (DM 4.01). 2026 is noisier and gains more
  from averaging.
- The quantile head keeps the better tails (holdout tail pinball 1.349 vs JSU 1.429); JSU
  is a little better in the body and trains about 3× faster (early stopping on NLL).

**Decision update:** 12 networks in total, blended 6 JSU + 6 quantile. There is no measured
diversity gain, but at the same cost the blend hedges the JSU's weaker tails and the
quantile head's weaker body. The main lever is network count: 16 beats 8 clearly on the
holdout, so if compute is spare, more networks beat any other change tried today.

**3. 15-minute products (a plan, since only ~1 year of 15-minute prices exists).**
SDAC went to 15-minute MTU for day-ahead on 2025-10-01; the ENTSO-E cache keeps native
resolution, so the history is 2025-10 onward (verify in the cache). Our hourly target is
already the mean of four quarter-hours.
- Data: prices at 15 min from the cache. TSO load and wind/solar day-ahead forecasts are
  published at 15 min for DE (check neighbours). Everything before 2025-10 stays hourly.
- Model: *hourly level + quarter-hour shape.* The hourly network keeps its long history.
  A second, small model predicts the four quarter-hour deviations from the hourly value
  (they sum to zero), driven by within-hour ramps of solar and load and the hour of day.
  It trains on the ~1 year that exists; shapes are mostly physical (ramps), so a year is
  plausible. Alternative once there is more data: one network with a 96 × 99 head,
  pretrained on hourly history (targets repeated ×4) and fine-tuned on 15-minute data.
- Percentiles: add the shape to each hourly percentile (a comonotone assumption), then
  recalibrate at 15-minute resolution. Score: 15-minute pinball vs the baseline
  "hourly forecast repeated ×4"; hourly aggregates must not get worse.
- Leakage check: the gate logic is unchanged (the same auction), but the UTC 22–23 exclusion
  becomes 8 quarter-hours.

*Checked (2026-09-24).* The ENTSO-E cache has DE prices at 15 min from 2025-10-01 (hourly
before), and load and wind/solar day-ahead forecasts at 15 min throughout.

*Registered (2026-09-24, before the run): first shape experiment.* Script
`_scratch/phase2_nonlinear/qh_shape.py`. Target: quarter-hour price minus its hourly mean.
Inputs per quarter-hour: quarter index, UTC hour, weekday; the quarter-hour's deviation from
its hourly mean of load, solar and wind forecasts; the ramp of hourly load, solar and
residual load (next hour minus previous); the hourly forecast median and its ramp (from the
blend `blend-qnn-jsu-cal`). Model: HistGradientBoosting with absolute-error loss,
predictions centred to sum to zero within each hour (so hourly means are untouched by
construction). Monthly refits on days ≤ month start − 2, expanding from 2025-10-01; test
2026-01-01..2026-09-21. Quarter-hour percentiles = hourly percentile + predicted deviation
(comonotone). Baseline: hourly percentiles repeated ×4.
- **P43.** The shape is large: the MAE between quarter-hour prices and their own hourly mean
  (an oracle that knows the hourly price) is at least 5 €/MWh on the test span.
- **P44.** The shape model cuts 15-minute pinball against the repeated baseline by at least
  3 %, DM > 2, and captures at least half of the oracle shape MAE (MAE of predicted vs actual
  deviations at most half of P43's number).

*Result (`runs/qh-shape/result.json`, 25,344 quarter-hours, 2026-01..09-21).*
- P43 **holds**: the oracle shape MAE is 8.1 €/MWh. By UTC hour it runs from 1.3 at night to
  13.6–13.7 in the morning ramp (06–07) and 17.6–17.9 in the evening ramp (15–16).
- P44 **holds**: 15-minute pinball 5.80 → 4.88 (−15.9 %), DM 25.1. Shape error MAE 4.3
  (53 % of the oracle shape captured). Median MAE 15.5 → 13.1 €/MWh. The biggest remaining
  errors are in the evening ramp (7.7–8.7 €/MWh in 15–17 UTC).
- Next: the comonotone shift keeps the hourly band width, but quarter-hours are more volatile
  than their hourly mean; recalibrate at 15-min resolution (window < 365 days, since there
  are only 12 months), and try the shape model with quantile loss per quarter-hour.
- **P45 (registered before the run).** Rolling PIT recalibration of the shaped 15-minute
  percentiles (90-day window, weekly steps, scored 2026-04-01..09-21) brings 80 % coverage
  within 3 pp of 80 % and lowers pinball against the uncalibrated shaped forecast.
  *Result: fails, usefully.* On 16,704 quarter-hours the shaped percentiles (built from the
  already recalibrated hourly blend) are calibrated as they stand: cov80 81.6 %, cov98 98.7 %,
  worst level error 1.1 pp. Recalibrating again adds noise: pinball 5.355 → 5.392, DM −2.09.
  No 15-minute recalibration step; the hourly one carries over.
- **P48 (registered before the run).** Level-specific shapes: the same shape model fitted
  with quantile loss at τ = 0.05, 0.25, 0.5, 0.75, 0.95 (each centred within the hour),
  interpolated linearly to the 99 levels (held flat outside 0.05–0.95) and added to the
  hourly percentiles. Expectation: a small gain at most, below 1 % in 15-minute pinball against the single
  median shape, because the shaped forecast is already calibrated; not significant (DM < 2).
  *Result: worse, significantly.* Pinball 4.8767 (median shape) → 4.8945 (level shapes),
  −0.36 %, DM −6.04; cov80 81.3 % → 80.4 %. Five separately fitted quantile models add
  noise to the percentile spacing and no information. **Keep the single median shape.**

**Production-input replay (registered 2026-09-24, before the runs).** The backtests so far
fed the delivery day's TSO wind/solar forecast, which publishes at 18:00 D−1, after the
gate (the known convention caveat). Production instead uses its own RES forecast (ECMWF
ENS 00Z, `daily_forecast.own_res_forecast`, replayed daily: `own_res_history.py`), the TSO
load forecast with the UTC 22–23 hours filled from 24 h earlier, and, for the networks,
neighbour **load** (pre-gate) instead of neighbour residual load (whose wind/solar part is
post-gate). `qnn-replay` trains as the backtest does on history, neighbours as load, and
predicts every day of 2026-07-20..09-22 except the ENS archive gap (08-12..15, 08-17: no
production inputs existed, so no forecast), i.e. 60 days, from production inputs and, for
reference, from TSO inputs. New = 12 JSU + 12 quantile networks; old = quantile networks
0–3 (the tuned model's setup). Recalibration seeded with the backtest history before the
window (`182551` for old, `b16` for new), as a launch would be. Percentiles clipped to
the SDAC limits.
- **P49 (step 1, 15-min with production inputs).** Shape model with RES deviations from
  hourly RES linearly interpolated to 15 min (TSO in training, own RES at prediction), load
  from the 15-min TSO forecast: keeps at least two thirds of its gain, i.e. ≥ 10 %
  15-minute pinball gain against repeated hourly on 2026-01..09-21 (was 15.9 %).
- **P50.** Production inputs cost the new model 3–8 % hourly pinball against TSO inputs over
  the 60 days.
- **P51.** With production inputs, new beats old by 1–3 % hourly pinball over the 60 days;
  DM may not reach 2 on 60 days.
- **P52.** Both networks beat the published site forecast (LEAR, live log from 2026-08-16)
  on median MAE over the days both exist.

*Results (replay `qnn-replay-20260924-120302`, page data `replay_page_data.py`; step 1
`qh_step1.py`).*
- P49 **holds**: with gate-available inputs the shape model still cuts 15-minute pinball
  by 15.1 % against repeated hourly (5.793 → 4.918, DM 23.7; cov80 80.8 %). With the
  post-gate TSO inputs it was 15.9 %. Almost nothing is lost.
- On the 60 replay days, calibrated, production inputs:

| | hourly pinball | median MAE | cov80 | 15-min pinball |
|---|---|---|---|---|
| old (4 quantile nets) | 5.417 | 15.25 | 84.0 % | 5.715 |
| new (12 + 12 nets) | 5.413 | 15.15 | 83.3 % | 5.721 |
| new, fed TSO RES (not possible live) | 5.008 | 13.90 | 83.8 % | – |
| new, hourly repeated ×4 | – | – | – | 6.710 |

- P50 **fails narrowly**: gate-available inputs cost 8.1 % pinball (5.008 → 5.413, DM −2.0),
  just above the 3–8 % registered. Our own RES forecast is the biggest remaining gap, larger
  than any model change tried today.
- P51 **fails**: new and old tie on these 60 days (DM 0.08 hourly, −0.09 at 15 min). The
  backtest's +1.25 % from more networks does not show in 60 days of production inputs; it is
  within noise here.
- P52 **holds by a wide margin**: on the 37 days the live site (LEAR, as it really ran,
  including evening editions and load surrogates) has a forecast, its median MAE is 28.1 vs
  17.1 (old) and 17.0 (new). The live log includes a 93.8 €/MWh MAE day (09-22).
- The 15-minute layer is the clear production win: 6.710 → 5.721 (−14.7 %, DM 15.9).
- **Levers, in order:** (1) the RES forecast (8 % on the table; ICON's better solar, P from
  the 53-day check, is the obvious first move), (2) the 15-minute shape (done, −15 %),
  (3) network count (real in the long backtest, invisible in 60 days).

**4. Weather: ECMWF ENS → DWD ICON.** Production's own RES forecast uses ECMWF ENS 00Z
(open data). It is slow to publish and to download, and at 0.25° it is coarser than ICON-EU (~7 km) / ICON-D2
(~2 km, German domain). DWD open data keeps only about 24 h, so there is **no history
except what we archive**. An ICON-EU-EPS archiver exists (`pep archive-weather`, daily cron
in the public repo), but locally there is one file (2026-07-30). First step: check the
data repo for how many days are archived. Plan:
- Start archiving ICON-D2 (and ICON-EU deterministic) now, alongside ICON-EU-EPS.
- Train res-de on ICON features where the archive allows, otherwise use a bridge. Map
  ICON features onto the ECMWF-trained model's inputs (same aggregates: capacity-weighted
  wind at hub height, GHI over the solar regions), fit a linear bridge on the overlap
  days, and switch only when the bridged RES forecast beats ECMWF on the overlap
  (MAE vs TSO actuals, hours 00–06 separately: the night-wind problem).
- Win condition: an earlier forecast slot (ICON 00Z is out about 2 h before ENS), with
  the RES MAE no worse. Re-score the price model with the new RES.

*First check (2026-09-24, `_scratch/phase2_nonlinear/icon_vs_ecmwf.py`).* ICON-EU-EPS vs
ECMWF ENS, both 00Z ensemble means, 53 delivery days 2026-07-31..09-22, the same ridge per
source (wind: mean speed and mean cubed speed; solar: GHI; hour of day), leave-one-week-out
CV against SMARD actuals. MAE in MW:

| source | wind | wind 00–06 UTC | solar |
|---|---|---|---|
| ICON-EU-EPS (10 m only) | 4,021 | 4,585 | **1,682** |
| ECMWF ENS 100 m | **2,975** | **3,030** | – |
| ECMWF ENS 10 m | 3,584 | 3,769 | 2,793 |
| TSO day-ahead (reference) | 1,399 | 1,274 | 742 |

Wind: ECMWF wins even like-for-like at 10 m (DM 3.2; night 4.9). Solar: ICON wins clearly
(DM −14), plausibly because it is hourly with direct and diffuse radiation, while ECMWF's
`ssrd` is 3-hourly and interpolated. Note: ICON's radiation fields are means since run start,
not instantaneous. **Verdict: no wholesale switch.** Candidate: ICON for solar, ECMWF for
wind, until ICON-D2/ICON-EU model-level winds (37–93 m) have a few months of archive. Caveat:
late summer only, no winter storms or snow.

*Archiver (2026-09-24).* `pipeline/dwd_det.py`, CLI `archive-weather-det`: ICON-D2 and
ICON-EU deterministic, 00Z and 03Z, single-level u/v 10 m, aswdir_s, aswdifd_s, t_2m, clct,
plus u/v on the two model levels above 10 m (D2: ~37 m and ~76 m; EU: ~41 m and ~93 m),
1-degree cell means (ICON-EU over lon 2–20 E, lat 45–57 N, so the neighbours are included).
About 1.4 GB downloaded per day, about 2 MB stored. Wired into `archive-weather.yml`, with
gap detection for the 00Z files. The daily job runs from the public repo, so the archive
starts once this change reaches it.

**5. Owed from 2026-09-23.** Ablation of fuel scaling (above). Daily 10:00 UTC outage
snapshots for a clean outage re-test in a year. The production path for the network
(weekly retrain job, publishing fans on the website, where the page's fan chart and the
"chance above X €" row are the natural UI). Site `history.json` backfill days 07-25..08-17
(leaky). The `promo/peaks-*` re-derivation. The both-hinges anomaly.

**6. Networks in the evening edition (registered 2026-09-25, before the run).** The evening
edition (21:35 UTC on D-2, target D) runs LEAR only today. The networks also need the
summed neighbour load for D, and the neighbours' ENTSO-E forecasts for D do not exist at
21:35. New: a neighbour-load substitute, analogous to the DE load surrogate (`load-de`).
It is one HGB model on the 9-zone sum, per hour, with these inputs, all published by
21:35 on D-2:
- the same hour on D-1 (UTC 22-23 from D-2, the next local day);
- the same hour on D-7;
- hour, weekday of D and of D-1, day of year and DE holiday shares;
- ENS temperature and radiation stats.
It is trained on target days up to D-2, and flagged `neighbour_surrogate`.

The full evening configuration for the nets is:
- 12Z ENS weather of D-2, which feeds own RES and both surrogates;
- DE load surrogate;
- neighbour-load substitute;
- 15-minute shape with the DE surrogate interpolated to quarters instead of the TSO
  15-minute load;
- the same weekly bundle and PIT history as the morning.

Test: `evening-nets` replay on 2026-07-27..09-24 (the 55 days of the production-path
replay). Each week's bundle is trained once and both configurations predict from it.
Reference, morning configuration on the pod replay: hourly pinball 5.55, MAE 15.55,
15-min pinball 5.85. LEAR's measured evening cost was +0.4 EUR/MWh MAE.
- **P53.** The evening configuration costs the nets 2–6 % hourly pinball and +0.3 to
  +1.2 EUR/MWh median MAE against the morning configuration, DM on daily pinball > 2
  (evening worse). The 15-minute pinball cost is at least as large in percent as the
  hourly one (the interpolated load loses the within-hour load detail).
- **P54.** The neighbour-load substitute's MAE against the published 9-zone sum is below
  3 % of the sum's mean, well under the DE surrogate's error in percent terms
  (neighbour load is a large, smooth aggregate).
- **P55.** The evening nets still beat the published site forecast (LEAR, live log) on
  median MAE over the days both exist, by more than 5 EUR/MWh. Most of the nets' lead
  over LEAR survives the evening inputs.

**Results (2026-09-25, pod run, `runs/evening-nets/summary.json`, 55 days, 9 weekly
bundles trained once, both configurations from the same bundles):**

| | hourly pinball | MAE | cov80 | cov98 | 15-min pinball |
|---|---|---|---|---|---|
| morning | 5.550 | 15.55 | 82.4 % | 99.2 % | 5.853 |
| evening | 5.554 | 15.46 | 81.1 % | 99.6 % | 5.857 |

- **P53 fails.** The evening configuration costs +0.07 % hourly pinball (15-min +0.07 %)
  and −0.10 EUR/MWh MAE; DM (evening − morning) on daily pinball 0.03. There is no
  measurable cost. The substitutes are accurate (P54) and the 12Z weather changes own RES by
  a mean absolute 1.04 GW, which the networks absorb.
- **P54 holds.** Neighbour substitute MAE 1,292 MW = 1.25 % of the 9-zone sum; DE load
  surrogate 1.8 %.
- **P55 holds.** On the 39 common days the evening nets' MAE is 17.07 vs LEAR's 27.66,
  a lead of 10.6 EUR/MWh (morning nets 17.28).
- Timing (16 vCPU pod): 73–99 s per weekly bundle, ~7.6 s per day for both configurations.

**Decision:** run the networks in the evening edition, flagged as before; the morning run
replaces them.
