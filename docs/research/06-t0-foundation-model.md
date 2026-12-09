# The t0 foundation model: zero-shot, mix with the networks, fine-tuning

28 September to 16 November 2026. Moved verbatim from the project plan.

### Registered experiment (2026-09-28): the t0 foundation model against the nets

The Forecasting Company's t0-beta (256M-parameter patch transformer, open weights,
zero-shot, 21 quantiles; their notebook `tfc-t0/notebooks/03_electricity_day_ahead_prices`)
reports DE-LU September 2025 MAE 11.3 EUR/MWh with residual load (TSO load − TSO wind/solar
day-ahead forecasts) + holidays, 17.3 with load + weather, 21.0 on prices alone. Our
long-tier backtests on the same month (TSO RES input, the same post-gate convention): nets
14.6–14.9, LEAR-GBM 13.4, LEAR 15.6. So zero-shot t0 beats the nets by ~3 EUR/MWh on equal
(leaky) information. Two questions before anything else is tuned:
1. **Inputs.** Energy-Charts' `public_power_forecast` day-ahead wind/solar may be a later
   vintage than the ENTSO-E TSO forecast in our cache. Compare DE solar + wind (onshore +
   offshore) for Sept 2025, hourly. **P65:** the two series agree to within 2 % of mean
   generation (MAE between them), i.e. the same vintage; t0's edge is not an input artefact.
2. **Head-to-head on gate-safe inputs** (GPU pod), 2025-10-01..2026-09-24 (the saved year
   replay), plus Sept 2025 as a replication. Context = hourly DE-LU prices up to the last
   hour cleared at the gate (local midnight of D), forecast 26 h so that the UTC day D is
   covered; 15-min prices averaged to hours. Arms: (A) prices only; (B) + residual load and
   holidays, residual load = TSO load (gate-available, UTC 22–23 from 24 h earlier) − **own
   RES forecast** for D (`own_res_parts`, 00Z ENS), TSO RES for past days (all published
   before the gate); (C) as B but TSO RES for D (the post-gate convention, their setup).
   Scored on UTC days against the morning nets (`runs/replay-2526/morning`): hourly MAE,
   pinball on t0's 21 levels, DM on daily pinball, battery share of perfect (P60 setup).
   - **P66.** Honest t0 (B) loses to the morning nets on the year: MAE ≥ 5 % higher and DM
     (daily pinball) > 2 in favour of the nets.
   - **P67.** C reproduces the notebook on Sept 2025 (DE-LU MAE 11.3 ± 1.5); over the year
     C − B (the value of the post-gate RES forecast to t0) is ≥ 10 % of B's MAE.
   - **P68.** Battery (1 MW / 2 MWh, P60): nets' share of perfect ≥ t0-B's.
   - **P69.** A (prices only) is ≥ 25 % worse in MAE than the nets.
   Decision rule: if P66 fails (t0-B ties or beats the nets), t0 becomes a production
   candidate (alone or in the Vincentized blend) before any further net tuning.

**Results (2026-09-28).** P65 (`_scratch/t0/p65_compare_forecasts.py`): Energy-Charts and
our ENTSO-E cache agree to 0.66 % (solar), 0.42 % (onshore), 0.00 % (offshore), 0.95 %
(load) of the mean, correlation 1.0000, Aug 2026 alike — same vintage. **P65 holds.**
Head-to-head (`_scratch/t0/{build_inputs,run_t0,score}.py`, `runs/t0-compare/scores.json`;
CPU pod, no GPU in stock, 32 vCPU, t0 inference ~12 min for 3 arms × 389 days, ≈ $0.40).
Year 2025-10-01..2026-09-24, 354 common UTC days, hourly:

| | MAE | pinball (21 levels) | 80 % coverage | battery, hourly schedule |
|---|---|---|---|---|
| morning nets | 13.27 | 4.63 | 78.9 % | 87.1 % (15-min schedule: 92.2 %) |
| t0 A, prices only | 20.73 | 7.29 | 76.8 % | 84.1 % |
| **t0 B, gate-safe** | **12.49** | **4.41** | 74.9 % | 86.4 % |
| t0 C, TSO RES for D | 11.75 | 4.14 | 78.2 % | 87.2 % |

DM (lag-0), B − nets: pinball −1.7, MAE −2.4 (t0 better); C − nets pinball −3.5.
Sept 2025: A 21.9, B 12.7, C 12.2 (notebook DE-LU 11.3; our long-tier nets 14.6–14.9).
- **P66 fails.** Zero-shot t0 on gate-safe inputs beats the nets by 5.9 % MAE and 4.8 %
  pinball (DM −1.7 on pinball, not significant; −2.4 on MAE). Its range is narrower
  (coverage 74.9 %, uncalibrated).
- **P67 half.** C replicates the notebook (12.2 within 11.3 ± 1.5); but C − B is only 5.9 %
  of B's MAE (< 10 %): our own RES forecast costs t0 little.
- **P68 holds narrowly.** Hourly schedules: nets 87.1 % vs t0-B 86.4 %. The nets' 15-min
  shape is worth far more (92.2 %) than the gap between the two hourly models.
- **P69 holds.** A is 56 % worse than the nets: the covariates carry t0.
Decision rule triggers: t0 becomes a production candidate. Next, cheap and local: the
Vincentized blend nets + t0-B, and PIT recalibration of t0-B (its coverage), both on the
saved outputs; then the 15-min shape on top of the blend.

**Contamination check (paper, arXiv 2609.24559, §4.2/§5.6.1):** pretraining = GIFT-Eval
pretrain (rebalanced; energy series incl. AEMO demand and GEFCom load, no price source
named) + four synthetic families, two built for covariate→target dependencies; "every
real series of the corpus ends before 2022". Our test year is out of their corpus as far
as the paper states. Independent ERCOT study there: t0-beta MAE 14.5, TimesFM-3 13.8,
Chronos-2 13.9, t0 80 % coverage 74–75 % ("miss extreme spikes").

### Registered experiment (2026-09-28): blend, calibration, 15-min shape; TimesFM and Chronos-2

Same year, same 354 days, same scoring (`_scratch/t0/score.py`), all on saved outputs
except the two new models (same inputs and arms as t0: A prices only, B gate-safe).
1. **Blend.** Vincentized (quantile-average) nets + t0-B at t0's 21 levels, equal weights.
2. **Recalibration.** t0-B through the nets' rolling PIT recalibration (models/recalibrate,
   same window, only days ≤ D−2 in the PIT history), and the blend likewise.
3. **15-min shape.** The production qh_shape step on top of the best hourly candidate,
   battery on the 15-min schedule against the nets' 92.2 %.
4. **TimesFM and Chronos-2**, zero-shot, arms A and B (covariates through each model's own
   interface), CPU pod.
- **P70.** The blend beats both parents in pinball (DM > 2 vs the better parent, t0-B).
- **P71.** Recalibrated t0-B has 80 % coverage within 77–83 % and pinball no worse than
  raw t0-B.
- **P72.** Best hourly candidate + 15-min shape earns ≥ 92.2 % of perfect (the nets') on the
  15-min battery.
- **P73.** Chronos-2 B and TimesFM B land within ± 5 % of t0-B in MAE (the ERCOT ordering
  does not carry over to a clear winner).
Decision: the best of {nets, t0-B, blend, other FM} after calibration + shape goes into
the live shadow log (not published) before any production switch.

**Results (2026-09-28).** `_scratch/t0/stage2_analysis.py` → `runs/t0-compare/stage2.json`;
`_scratch/fm/run_fm.py` (8-vCPU CPU pod, chronos-forecasting 2.3.2 `amazon/chronos-2`,
timesfm 3.0.2 `google/timesfm-3.0-pytorch`, non-commercial weights; native covariate
interfaces) → `runs/fm-compare/scores.json`. Same 354 days:

| | MAE | pinball21 | cov80 | battery hourly | battery 15-min |
|---|---|---|---|---|---|
| nets | 13.27 | 4.628 | 78.9 % | 87.1 % | 92.19 % |
| t0-B raw / recal | 12.49 / 12.43 | 4.408 / 4.373 | 74.9 / 76.0 % | 86.4 % | – |
| Chronos-2 A / B | 21.34 / 13.46 | 7.514 / 4.739 | 75.9 / 77.6 % | 83.7 / 87.2 % | – |
| TimesFM 3.0 A / B | 21.27 / 13.32 | 7.540 / 4.693 | 78.7 / 74.9 % | 84.2 / 86.3 % | – |
| blend raw (nets + t0-B) | 11.91 | 4.139 | 81.7 % | 87.4 % | – |
| **blend (nets final + t0-B recal)** | **11.88** | **4.128** | 81.9 % | 87.5 % | **92.58 %** |

DM (lag-0, pinball): blend − nets −7.5, blend − t0-B −4.2; recal t0-B − raw −2.6;
Chronos-2 B − nets +0.9, TimesFM B − nets +0.5 (ties). Battery, shaped blend − nets:
+0.9 EUR/day, DM +1.7 (not significant).
- **P70 holds.** The blend beats both parents (DM −4.2 vs t0-B, −7.5 vs the nets): 10.8 %
  lower pinball than the nets, 10.5 % lower MAE.
- **P71 fails** on coverage (74.9 → 76.0 %, band 77–83 %); pinball improves (DM −2.6).
  Suspected: the Sept-2025 warm start is over-covered (82.8 %), the PIT history adapts slowly.
- **P72 holds** narrowly: 92.58 % vs 92.19 %.
- **P73 fails.** Chronos-2 B (+7.7 % MAE vs t0-B) and TimesFM B (+6.6 %) sit outside ± 5 %;
  both tie the nets. t0 is the clear best foundation model here; ERCOT's ordering does not
  carry over.
Decision: the shaped blend (nets final + recalibrated t0-B, equal weights) is the
production candidate; t0-B enters the live shadow log first (branch `t0-shadow`), the
blend is computed from both logs until the forward test has ≥ 4 weeks.

### Result (2026-10-30): t0 covariate study, nothing beats [residual load, holiday]

`_scratch/t0cov/` (gitignored, scp to pod) → `runs/t0-cov-pod/scores.md`; RTX 3090 pod,
~20 min, revision 941e522 (byte-identical weights to c8885416, which upstream deleted; the
baseline reproduces t0-B to 0.004 EUR/MWh). Same 354 days. Pinball, full year: B0
[rl, hol] 4.408; + EUA 4.408 (tie); + outages 4.431, + TTF 4.442, + neighbour load summed
4.442, + weekday/bridge flags 4.444, + TTF + EUA 4.454, TSO RES as history-only rows 4.459,
actual load/generation as history-only rows 4.628, load/wind/solar as separate rows 4.760,
time-permuted control 7.268. Greedy selection on Oct–Mar picked TTF + EUA, which then lost
on Apr–Sep (DM p ≈ 0.003): no extra covariate is kept. Zero-shot t0 cannot use the inputs
the nets get; more rows only hurt. API2 source dead since 2025-12-26; NL/DK neighbour load
looks misaligned (net of embedded PV).

## Roadmap addition (2026-11-02): learned nets + t0 mix, then fine-tuning t0

Agreed with the user 2026-11-02, to start after the current task. Order matters: each step
is the bar the next one has to clear.

**Step 0, prerequisites (cheap, background).**
- Backfill neighbour day-ahead prices (FR NL BE AT PL CZ CH DK_1 DK_2) from 2015 via
  `pred-el-prices fetch-entsoe --zones … --start 2015-01-01` (A44; not cached today, a few
  hours, mostly rate-limit sleep). Needed only for step 3.
- Contamination check: does t0's pretraining set (GIFT-Eval pretraining split, "energy"
  domain; arXiv 2609.24559) contain DE day-ahead prices overlapping 2025-10..2026-09? If
  yes, t0's zero-shot lead in the backtest is partly memorised; the live forward test
  (t0_log since the shadow start) is the clean check either way.
  **Backfill done (2026-11-03):** `data/cache/entsoe/<zone>/day_ahead_prices` for all 9
  zones through 2026-11-03, ~15 MB total, no missing hours except PL 2015-01..2017-03
  (~5,600 h, before the pooled window starts in 2018-12) and AT only from 2018-10 (the
  DE-AT-LU split). ENTSO-E answered intermittently with 400 (code 999 "I/O error") and
  599; the fetch has no retry for those, so the backfill ran through a scratch retry loop.
  **Result (2026-11-03): contamination unlikely.** The t0 report (§4.2, Table 1) names one
  real corpus, the GIFT-Eval pretrain split (rest synthetic, ~84–92 % of draws); its 88
  datasets (GIFT-Eval Table 14) hold load/demand/generation but no price series, and the
  split is a static Nov-2024 artefact. t0-beta's corpora were re-curated to exclude
  fev-bench datasets (incl. the old epftoolbox EPF-DE). Not airtight: §4.2 describes
  t0-alpha and beta's corpus is not restated; no cutoff date is published. TFC's demo
  notebook uses DE-LU prices 2023–2025 only as inference context, not training.

**Step 1, learned mix (the main next experiment).** Today's mix is a blind equal-weight
quantile average. Instead, weight the two models where the data shows which one is
stronger.
- Inputs: nets (99 levels, recalibrated) and t0 (recalibrated, PCHIP to the 99 grid), both
  gate-safe; the mix stays a level-by-level average q_mix = w·q_nets + (1−w)·q_t0 with
  w ∈ [0, 1], so monotonicity is kept for free.
- Variants, simplest first:
  - M0 equal weights (today's production candidate, the bar);
  - M1 one weight per delivery hour (24 weights);
  - M2 per hour × quantile band (e.g. lower tail / centre / upper tail);
  - M3 regime-conditional: w from a small logistic gate on gate-safe features (hour,
    weekday/holiday, residual load level, wind and solar share, D-1 price level, the
    spread between the two models' medians and their band widths);
  - M4 QRA-style linear quantile regression on both models' quantiles (weights need not
    sum to 1, intercept allowed); the free-form upper bound.
- Fitting: minimise mean pinball over a rolling window of past days only (≤ D−2, like the
  PIT recalibration), shrink toward 0.5 and smooth across neighbouring hours/levels so a
  few bad days don't flip the weights. Window lengths 90 / 182 / 365 days.
- Data: both models' backtests exist only for 2025-09..2026-09 (nets replay-2526, t0-B).
  t0 is cheap to back-cast further (~30 s per year on a GPU), the nets are not; so either
  fit inside the year with an equal-weight warm-up, or back-cast the nets for 2024-25
  first (training cost, decide when starting). The live mix_log/nets_log/t0_log add
  forward days.
- Evaluation as in the covariate study: settings chosen on 2025-10..2026-03, reported on
  2026-04..2026-09 and on the live forward days; MAE, pinball, cov80/90, tail hits, DM vs
  M0, battery revenue on the 15-min schedule.
- **Registered 2026-11-03, before the run** (daily pinball over 99 levels, lag-0 DM as in
  stage2; report half = 2026-04-01..2026-09-24; fits use only days ≤ D−2; M0's mix is
  the production mix: nets final + recalibrated t0-B):
  - **P74.** The better of M1/M2 beats M0 on the report half, DM > 2.
  - **P75.** M3's gain over the better of M1/M2 is larger on regime days (top decile of
    wind + solar share of load, or top decile of the nets–t0 median spread) than on the
    remaining days; overall M3 − best(M1, M2) is not significant (|DM| < 2).
  - **P76.** M4 at the 90-day window is worse than M2 at the 90-day window on the report
    half (it overfits).
  - **P77.** The learned weights are not near-uniform: averaged over the report half, the
    nets weight w departs from 0.5 by more than 0.15 in at least 6 of the 24 hours.
  - Secondary, not a pass/fail: battery revenue (15-min schedule) of the best learned mix
    vs M0.

**Results (2026-11-03).** `_scratch/mix/` (prep, fit_m12, fit_m3, fit_m4, report) →
`runs/mix-learned/{scores.json,scores.md,weights.csv}`. Inputs: nets final (morning
replay log; Sept 2025 = PIT seed recalibrated as the replay does, fit history only), t0-B
PCHIP → 99 grid → nets PIT recal (production `t0_on_grid` + `recalibrate_day`). M0
reproduces stage2's blend: 11.881 / 4.128 / 81.97 % (99 levels, PCHIP) vs 11.881 / 4.128 /
81.94 % (stage2 path, 21 levels, reproduced exactly). Chosen on Oct–Mar only (mean daily
pinball99): M1 and M2 90-day window, shrink λ = 1, smoothing μ = 3 (grid λ 0–3, μ 0–30;
90 beat 182 and 365 for every variant but M4: the weights drift with the season), exact
on a 0.02 w grid, refit daily; M3 90 days, ridge 0.1, refit weekly (16 gate-safe features);
M4 per level pooled over hours, unpenalised, 365 days (= expanding), refit weekly.
Fallback to M0: 31 days (M1/M2), 35 (M3/M4, weekly granularity), all Oct–early Nov 2025;
none in the report half (≥ 208 history days on 2026-04-01). Report half, 172 days:

| | MAE | pinball99 | pinball21 | cov80 | cov90 | < q01 / > q99 | pinball99 Oct–Mar |
|---|---|---|---|---|---|---|---|
| nets | 15.28 | 5.577 | 5.301 | 82.3 % | 91.3 % | 0.5 / 0.8 % | 4.199 |
| t0-B recal | 14.41 | 5.417 | 5.171 | 76.7 % | 87.7 % | 1.3 / 1.6 % | 3.812 |
| **M0** equal | 13.83 | 5.090 | 4.844 | 84.3 % | 92.7 % | 0.4 / 0.5 % | 3.635 |
| M1 hour | 13.73 | 5.063 | 4.816 | 83.6 % | 92.4 % | 0.4 / 0.5 % | 3.600 |
| M2 hour × band | 13.72 | 5.062 | 4.815 | 83.6 % | 92.3 % | 0.4 / 0.5 % | 3.600 |
| M3 gate | 13.69 | 5.099 | 4.851 | 83.1 % | 91.9 % | 0.6 / 0.6 % | 3.580 |
| M4 QRA 365 / 90 | 13.65 / 13.76 | 5.068 / 5.098 | 4.822 / 4.854 | 81.8 / 81.7 % | 91.3 / 90.5 % | 0.5 / 0.7, 0.9 / 0.7 % | 3.644 / 3.650 |

DM (lag-0, daily pinball99, report half): M1 − M0 −1.09, M2 − M0 −1.10, M3 − M0 +0.23,
M4 − M0 −0.68, M3 − M2 +1.18, M4(90) − M2(90) +1.16, M2 − M1 −0.66; full year M2 − M0
−1.58, M3 − M0 −0.93 (daily MAE: M3 − M0 −1.63 report, −2.20 year). Battery (15-min,
production qh shift, M2 = best learned): year 92.32 % vs M0 92.46 % (nets 92.19 %), report
half 95.16 vs 95.23 %; DM −1.5 / −0.6 (M2 earns slightly less, not significant).
- **P74 fails.** M2 (better of M1/M2) beats M0 by 0.5 % pinball, 0.8 % MAE, the same small
  gain on both halves, but DM −1.10 (not > 2).
- **P75 fails.** M3 does not gain on regime days, it loses more there (M3 − M2 +0.106 on 31
  regime days vs +0.022 on 141 others; spread-decile days +0.23); the overall half holds
  (DM +1.18). The gate's select-half lead (3.580) did not carry to Apr–Sep.
- **P76 holds.** M4 at 90 days is worse than M2 at 90 days (5.098 vs 5.062, DM +1.16), with
  the worst tails of all mixes (0.9 % below q01); it was already worse than M0 on Oct–Mar.
- **P77 fails**, narrowly: M1's report-half w̄ departs from 0.5 by > 0.15 in 5 hours (UTC
  19–23, w̄ 0.66–0.68; M2 centre band also 5; hour 18 0.649, hour 8 0.357). Where each is
  stronger: nets in the evening and night (UTC 17–23), t0 in the morning ramp (07–09),
  afternoon (14–15) and overnight 00–02; bands barely differ (w̄ 0.489 / 0.487 / 0.493
  lo/mid/hi). The weights are seasonal, not stable: M1's month means run 0.29–0.35 in
  Nov–Feb (hours 0.21–0.52, t0 almost everywhere), 0.56–0.58 in Apr–May, 0.41–0.48 in
  Jun–Sep; in Aug UTC 08–15 at 0.19–0.27 against 18–19 at 0.72–0.73. M3 shifts toward t0 on regime days (w̄ 0.45 vs 0.50).
Decision proposal: keep M0 (equal weights) as the production candidate; nothing learned
clears DM 2 and the battery does not improve. M1 (90 days, λ 1, μ 3; M2 adds nothing) goes
into the shadow log next to M0 as the one learned variant worth a forward test.
Caveats: one year, both backtests on the same year, a single select/report split;
Sept 2025 nets from the seed backtest, t0 raw on 29 Sept days (PIT warm-up).

**Step 2, fine-tune t0 on DE only** (only if worth it after step 1). tfc-t0 ships no
training code: `forward()` is differentiable ("the entry point for fine-tuning"),
`predict()` is inference-only; we write the loss (weighted pinball over the 21 levels, as
in the t0 paper), loader and loop (~200–300 lines). 256M params, full fine-tune ≈ 4 GB,
fits an RTX 3090. Compare depth: quantile head only / LoRA r = 8 on attention (~1 % of
weights) / full. Train on data ≤ 2025-09-30 (~3,900 DE days), rows [rl, hol]; choose on
Oct–Mar, report on Apr–Sep. ~1–2 GPU hours per run.

**Results (2026-11-04).** `_scratch/t0ft/` → `runs/t0-ft/` (eval parquets, t0ft.log,
train_meta.tgz, ckpt_small.tgz with head/LoRA checkpoints; the 1 GB full checkpoint was not
kept, it retrains in ~3 min). L40S pod, 25 min of training for 9 runs, ~$1 incl. two
broken community hosts. 3,431 DE origins 2015-11..2025-03, early stopping on 183 days
2025-04..09; context 8192, loss on the 24 scored hours in t0's normalised space, horizon
RES mixed (own since 2024-06) with σ 0.152 / ρ 0.77 AR(1) noise and +3.7 % bias. Every
run early-stopped within 600–900 steps (≈ 1.5–2 epochs); head lr 3e-4/1e-3, LoRA 1e-4 and
full 1e-5/3e-5 never beat zero-shot on validation (no checkpoint). Pinball99 after PIT
recalibration:

| | select (Oct–Mar) | report (Apr–Sep) | year |
|---|---|---|---|
| t0 zero-shot | 3.812 | 5.417 | 4.592 |
| t0 full lr 3e-6 | 3.779 | 5.280 (DM −1.9) | 4.508 (DM −1.8) |
| t0 LoRA r8 lr 1e-5 | 3.853 | 5.391 | 4.600 |
| t0 head lr 1e-4 | 3.825 | 5.408 | 4.594 |
| M0 equal mix, zero-shot t0 | 3.635 | 5.090 | 4.342 |
| M0 with full-FT t0 | 3.686 (DM +1.6) | 5.065 (DM −0.7) | 4.356 |
| M1 with zero-shot t0 | 3.600 | 5.063 | 4.311 |
| M1 with full-FT t0 | 3.648 | 5.053 | 4.330 |

- Alone, the full fine-tune (lowest lr) is the only variant that helps: −2.5 % pinball on
  the report half, −1.8 % over the year, DM ≈ −1.9 (borderline, not < −2). Head and LoRA
  gain nothing.
- In the mix the gain disappears: chosen on the select half, the mix keeps zero-shot t0
  (M0[full-FT] is worse there, DM +1.6); on the report half M0[full-FT] is −0.5 %, n.s.
  Likely (not verified) the fine-tuned t0 moves toward the nets — same data, same target —
  so the two lose some of the diversity the mix lives on.
- Consistent with the literature: target-market-only fine-tuning barely helps; the gain
  in the Chronos-2 study came from pooled source markets. Decision: no DE-only
  fine-tuned t0 in production; Step 3 (pooled) is the remaining test, cheap now (~minutes
  per run).

**Results Step 3 (2026-11-04).** Pooled DE + 9 neighbours (22.6k origins; neighbours from
2019-05), A100 secure ~1.25 h (~$2.25), 6 runs, patience 10, early stopping on DE val.
Internal val (DE 2025-04..09, zero-shot 3.812): full lr3e-6 3.753, full lr1e-6 3.739,
full lr3e-6 DE×4 **3.731**, LoRA 3.773/3.776, head 3.743. Pinball99 after recalibration:

| | select | report | year |
|---|---|---|---|
| t0 zero-shot | 3.812 | 5.417 | 4.592 |
| t0 pooled full lr3e-6 (DE×1) | 3.585 | 5.242 (DM −1.9) | 4.390 (DM −3.5) |
| t0 pooled full lr3e-6 DE×4 | 3.641 | 5.095 (DM −3.1) | 4.348 (DM −3.9) |
| M0 zero-shot t0 | 3.635 | 5.090 | 4.342 |
| M0 pooled lr3e-6 (DE×1) | 3.580 (DM −1.6) | 5.044 (DM −1.0) | 4.291 (DM −1.8) |
| M0 pooled lr3e-6 DE×4 | 3.592 (DM −1.1) | 4.954 (DM −2.7) | 4.254 (DM −2.8) |
| M1 zero-shot t0 | 3.600 | 5.063 | 4.311 |
| M1 pooled DE×4 | 3.545 | 4.945 | 4.225 |

- Unlike DE-only, every pooled full fine-tune improves the mix in all three periods
  (report −0.9 / −1.1 / −2.7 %, year −1.2 / −0.8 / −2.0 %); LoRA and head do not.
- Protocol choice (select half) = DE×1 lr3e-6: mix −0.9 % on the report half, n.s.
  The internal-val choice (also pre-eval-year, equally legitimate) = DE×4: mix −2.7 %,
  DM −2.7, and t0 alone −5.9 %. The two rules split on a near-tie (select 3.580 vs 3.592).
- Pooled fine-tuned t0 beats the learned-mix bar too (M0[DE×4] 4.954 < M1 5.063).
Decision proposal: promising but not settled by one split; confirm with a refit that
uses data through 2026-03-31 (the select half as training data, as production would)
and judge Apr–Sep again, and/or shadow-log the pooled DE×4 model live before any switch.

**Results refit + Step 4 (2026-11-04).** H100 NVL secure ~2.2 h (~$7; network volume,
slow installs; RunPod budget ran out — LoRA-ALL, the B0-from-2021 control and pooled
Step 4 (fuels + calendar, warm start) did NOT finish; the four DE lr1e-6 Step-4 runs
were skipped for budget). Evals in `runs/t0-ft/eval_combo/` (copied into `eval/`), log
`t0ft_combo.log`, train meta `combo_meta.tgz`; checkpoints not kept. Report half
(2026-04-01..09-24), pinball99 after recalibration:

| | t0 alone | M0 (equal mix) | M1 |
|---|---|---|---|
| zero-shot B0 (today's candidate) | 5.417 | 5.090 | 5.063 |
| refit pooled DE×1 (trained through 2026-03) | 5.240 | 5.035 | 5.034 |
| refit pooled DE×4 (trained through 2026-03) | 5.036 | 4.951 (DM −2.45 vs M0) | 4.924 |
| Step 4 DE, S2 (rl + separate load/wind/solar) | 5.067 | 4.970 | 4.949 |
| Step 4 DE, N_sum (+ neighbour load sum) | 5.041 | 4.931 (DM −2.39) | 4.899 |
| **Step 4 DE, ALL (S2+F_all+K_cal+N_sum)** — chosen on select | 5.065 | **4.926 (DM −2.78)** | **4.899** |
| Step 4 DE, F_all / K_cal | 5.324 / 5.212 | 5.072 / 5.040 | 5.053 / 5.016 |

Year (354 d): M0 zero-shot 4.342 → M0[ALL] 4.194 (−3.4 %), M1[ALL] 4.141 (−4.6 %).
- **Refit confirms Step 3**: retrained through 2026-03, DE×4 again gives the mix −2.7 %
  (4.951 vs 4.954 originally), DE×1 again only −1 %. DE weighting matters.
- **Fine-tuning teaches t0 to use covariates it ignored zero-shot**: every Step-4 row set
  is worse than B0 zero-shot (5.44–5.52) but better after fine-tuning. Clean comparison:
  S2 trains on the same 3,431 origins as Step 2's B0 full fine-tune and lifts the mix
  from 5.065 to 4.970, t0 alone from 5.280 to 5.067. Neighbour load and the separate
  RES parts carry the gain; fuels and calendar add little.
- Caveat: ALL/F_all train only on 2021-10+ (EUA history); the B0-from-2021 control did
  not run, so ALL's gain over S2/N_sum is not separated from the shorter, more recent
  window.
- Best so far: M1 with Step-4-ALL t0, −3.8 % (report) / −4.6 % (year) vs today's
  equal-mix candidate. Next (when budget allows): pooled + DE-only rows (needs neighbour
  RES parts or a neutral PAD row), the B0-from-2021 control, a refit of the Step-4
  winner, then a live shadow log before any production switch.

**Results retrain + missing controls (2026-11-05).** A100 SXM secure (~$1.79/h, ~2.2 h).
Every final `best.pt` is kept: `runs/t0-ft/ckpt/<run>_best.pt` (~1 GB each), with
run_meta/log/done and the eval parquet in `runs/t0-ft/ckpt/<run>/`, and scores in
`runs/t0-ft/eval_1105/`. The retrains are the same configs as 11-04 (same data, new
GPU, non-deterministic). Report half, pinball99 after recalibration:

| | t0 alone | M0 | M1 | 11-04 alone / M0 |
|---|---|---|---|---|
| zero-shot B0 (today's candidate) | 5.417 | 5.090 | 5.063 | |
| retrain Step 4 ALL | 5.052 | **4.927** | **4.900** | 5.065 / 4.926 |
| retrain Step 4 N_sum | 5.184 | 5.008 | 4.996 | 5.041 / 4.931 |
| retrain Step 4 S2 | 5.205 | 5.023 | 5.013 | 5.067 / 4.970 |
| retrain refit pooled DE×4 (through 2026-03) | 5.105 | 4.984 (DM −1.90 vs M0) | 4.964 | 5.036 / 4.951 |
| **B0 rows, origins from 2021-10 (control)** | 5.154 | 4.942 | 4.937 | — |
| pooled Step 4 FK, warm start from pooled DE×4 | 5.061 | 4.967 | 4.936 | — |
| pooled FK zero-shot | 5.505 | 5.138 | 5.092 | — |

Year: M0[ALL] 4.207 and M1[ALL] 4.156, against M0 zero-shot 4.342; M0[B0 from 2021] 4.220.
- **Run-to-run noise is large.** The same config retrained moves the mix by up to
  0.08 (1.5 %) and t0 alone by up to 0.14. Only ALL reproduced (4.927 vs 4.926); N_sum and
  S2 lost about half their gain, and the refit DE×4 kept −2.1 % (DM −1.90). A ranking of
  variants less than ~1.5 % apart is not trustworthy from a single run.
- **The B0-from-2021 control explains most of ALL's gain.** With no extra rows, training
  only on 2021-10+ origins gives a mix of 4.942, against 4.926 for ALL. The full-history
  B0 fine-tune (Step 2) gave no mix gain at all. The extra rows add about −0.3 % in the
  mix and −1.7 % for t0 alone; dropping the pre-2021 regime does most of the work.
- **Pooled FK (fuels + calendar) on top of the pooled DE×4 model adds nothing.** M0 is
  4.967 vs 4.954 for the base (DM +0.52).
- **LoRA-ALL** (r8, lr 1e-5): stopped by hand at step 1500, still creeping. Best val was
  3.824 against 3.873 zero-shot (−1.3 %); full ALL reached 3.630 (−6 %) by step 500. No
  eval was run. Like every LoRA and head run before it, it is not worth pursuing. The
  adapter is kept at `ckpt/s4_ALL_lora_r8_lr1e-5/best.pt` (5 MB).
- Implication: the robust candidates are (a) **ALL** and (b) a B0 fine-tune on 2021+ data
  only. (b) is simpler: no new live inputs, so the same production feature path as today.
  Both reach about −3 % in the mix on the report half and about −3 % over the year.
  Before any switch, retrain each with 2–3 seeds to measure the spread, and shadow-log
  the winner live.

**Seed replicates (2026-11-05, same pod).** Seeds 2 and 3 were added for both candidates
(seed 1 = the 20261103 default), with checkpoints in `ckpt/` (`*_seed2|3_best.pt`) and
scores in `runs/t0-ft/eval_seeds/`. Report half, pinball99, seeds 1 / 2 / 3 (mean):

| | t0 alone | M0 | M1 |
|---|---|---|---|
| zero-shot B0 (today's candidate) | 5.417 | 5.090 | 5.063 |
| **ALL** | 5.052 / 4.964 / 4.961 (4.992) | 4.927 / 4.887 / 4.900 (**4.905**) | 4.900 / 4.842 / 4.846 (**4.863**) |
| B0 from 2021 | 5.154 / 5.139 / 5.131 (5.141) | 4.942 / 4.939 / 4.954 (4.945) | 4.937 / 4.933 / 4.942 (4.937) |

Year (354 d): M0[ALL] 4.207 / 4.205 / 4.200, against M0 zero-shot 4.342 (−3.2 %);
M1[ALL] 4.156 / 4.136 / 4.135 (−4.6 % vs M0, −3.9 % vs M1); M0[B0 from 2021] about 4.234.
- **ALL is the winner, robust across seeds.** Every ALL seed beats every B0-from-2021 seed,
  in the mix and alone, on the select half too (M1 3.453–3.469 vs 3.481–3.520). The choice
  is protocol-clean: made on the select half, confirmed on the report half.
  - Mix vs today's candidate: M0 −3.6 %, DM −3.0 to −3.5 for every seed.
  - M1[ALL] vs today's M0: −4.5 %.
- Seed spread: ALL M0 0.04 (0.8 %); B0 from 2021 only 0.015. The bigger 11-04→11-05
  swings of N_sum/S2 (0.08) were same-seed retrains on different GPUs.
- The extra rows are worth about 0.8 % in the mix and 3 % for t0 alone beyond the 2021+
  window. The 2021+ window by itself is worth about 2.9 % in the mix.
- Next: shadow-log M1[ALL] live (t0 fine-tune with 14 rows; needs the live feature path for
  load/wind_on/wind_off/solar, fuels, calendar and neighbour load sum), with M0[ALL] and
  zero-shot alongside. Pick one seed (seed 2: best select-half alone) or average the three
  checkpoints' quantiles (an ensemble, 3× inference).

**Live shadow log (decided 2026-11-05).** The user: a small gain for the effort, but
shadow-log it for a couple of weeks.
- **Refit for production.** Inputs come from the production state (site-state cache + ENS
  features), built with `data_ft.py build --end 2026-11-04 --out runs/t0-ft/inputs_prod`.
  Origins train through 2026-06-30; early stopping is on 2026-07-01..11-04 (validation
  days never train).
  - The production cache has the RES parts and neighbour loads only from 2022-01, so the
    origins start about a year later than in the study.
  - RTX PRO 6000, about 37 min, about $1.55.
  - Validation pinball: seed 2 **4.847** (step 700), seed 3 4.878, against 5.62 zero-shot.
  - Seed 2 is exported (`export_prod.py`) as release `t0-all` / asset `t0_all.pt` on this
    private repo (sha256 58e5ecf6…).
- **Production code.** pred_el_prices branch `t0-all-shadow` (`163bbb7`):
  - `production/t0_all_shadow.py`, logging to `t0_all_log/`, fail-soft;
  - CLI flag `--t0-all-checkpoint`;
  - a workflow step that fetches the weights with secret `NL_RELEASE_TOKEN`.
- **Skew check.** Production rows vs `run_cov.build_day` on 24 real days (Sep 2026): all 13
  rows equal to float precision.
- **CPU dry run** on production state for delivery 11-05: 38 s. MAE 14.0 vs 17.9 for
  zero-shot t0 on that day (one day, anecdotal).
- **Judge after about 2–3 weeks.** Compare nets, t0, t0-all, M0 = nets+t0 and M0[ALL] =
  nets+t0-all on the morning edition, the same way as the 11-05 live check (21 levels).

**Step 3, pooled fine-tune**: DE + the 9 neighbours (each zone its own price, load and
residual load; ~2,500 days per zone since 2018-12, ~25,000 zone-days), DE up-weighted.
The literature's clearest fine-tuning gain is of this kind (Chronos-2 Gated-LoRA, arXiv
2608.11359: LoRA on 3 pooled source markets −3.3 % MAE vs zero-shot on a held-out market,
target-only fine-tuning barely helped, gains saturated at ~900 days, interval coverage
got worse → keep the PIT recalibration on top).

**Step 4, fine-tune with richer inputs** (fuels, neighbour load), only if 2/3 gain:
fine-tuning is the one way t0 might learn to use the inputs it ignores zero-shot, which
also settles the "nets get more covariates" fairness question.

Risks to design around: train/serve skew in the horizon RES row (history only has TSO
RES; live uses own RES, available since 2024-03; add noise or restrict); the 2021–22
crisis regime (down-weight or ablate); few independent origins (overlapping contexts →
overfitting, favours LoRA/head and pooling); upkeep of own weights (retrain cadence,
pinning, monitoring), so a fine-tune must win clearly, not marginally.

## Parked for the refactor

### t0 zero-shot as surrogate model (backtest 2026-11-14, parked 2026-11-16)

**Question.** The pipeline predicts some inputs itself because they are not available
pre-gate. These are own RES (`daily_forecast.own_res_parts`, never available pre-gate),
the DE load surrogate (`load_surrogate_forecast`) and the neighbour-load surrogate
(`nets.neighbour_load_surrogate`); the last two drive the evening edition and cover outages.
All are per-run HGB models. Can vanilla t0-beta (zero-shot, the same pin as `t0_shadow`)
do better?

**Setup.** Delivery UTC days 2025-09-25..2026-09-24, every 2nd day (183 days). The nl caches
were used, with ENS features extended to 2026-09-25. Context is 8192 h strictly before
Berlin midnight of D, horizon 26 h, CPU.

Arms:
- **A:** production HGB, called directly and retrained per day (710 days of out-of-sample preds).
- **B:** t0 on the target alone.
- **C:** t0 + ENS covariates: t2m/ssrd + holiday for load, ws100 regions for wind, ssrd regions
  for solar.
- **D:** t0 with arm A as a future covariate.

Harness, per-day and hourly predictions and `scores.md` (monthly tables, context test,
control, runtime): `_scratch/t0surr/` (gitignored).

**Results** (MAE in MW; DM p vs A, Newey-West on daily mean |e|):

| target | A (HGB) | B | C | D | best A+t0 average |
|---|---|---|---|---|---|
| DE load | 1295 | 1301 | **1061** (4e-5) | 1133 | A+C 1053 |
| neighbour load | 2209 | 2086 | 1936 | **1874** (0.002) | A+C 1805 |
| wind onshore | **1566** | 4225 | 1861 | 1894 | no gain |
| wind offshore | 462 | 1062 | 520 | 486 | A+D 439 (p 0.054) |
| solar | 904 | 1697 | 1000 | 925 | A+D 805 (p 0.03) |
| RES total | 2152 | 5039 | 2646 | 2339 | A+D 2035 (p 0.007) |

Further findings:
- **Load.** t0 + weather beats the HGB in 12 of 13 months; the exception is April (Easter).
  The likely reason is that t0 sees local D-1 of the TSO forecast, while the HGB's only lag
  is D-7.
- **Control.** Shuffled horizon covariates make arm C collapse, so the gain is not leakage.
- **Runtime.** About 0.84 s per covariate row per day at context 8192 on a laptop CPU, i.e.
  about 4 s/day for load arm C.
- **Not covered.** October and November 2026, and the 15-minute period.

**Why parked.** The gains are moderate (load −12…−18 %, RES only via averaging) and are not
yet shown at price level. They are not worth a production change on their own, so they will
be folded into the planned pipeline refactor.

**For the refactor:**
1. Make surrogates pluggable (HGB / t0-C / average) with a common gate-safe interface.
2. Score surrogates continuously against the 18:00 TSO snapshot (`entsoe-forecasts`
   archive); today nothing reads it back.
3. Run a price-level replay before any switch, mainly for the load surrogates (evening
   edition).
4. Cheap HGB fixes to try first:
   - Add a D-1 lag to the load surrogate.
   - Investigate the solar model's **+500 MW bias** over the whole year.
