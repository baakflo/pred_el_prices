# Linear phase: LEAR reproduction, own data, ablations

30 July to 13 August 2026. Status addenda of days 1 to 5. Moved verbatim from the project plan.

## Status addendum (2026-07-30, end of day 1)

Progress log lives in git history and `reports/`; decisions with reasoning in
`docs/design_notes.md`. State: **Phase 0 complete, Phase 1 LEAR complete.**

Done: data layer (ENTSO-E 5 datasets + SMARD cross-check + fuels, 2015->today,
QA'd: prices cross-validated between portals at corr 1.0); weather archiver
live (ICON-EU-EPS, daily cron); `pep build-dataset` (101k hourly rows,
leakage-safe); LEAR reimplemented and validated on the Lago 2021 EPEX-DE
benchmark (short windows within 1-2%; long windows BEAT published numbers by
4-7% due to sklearn's corrected AIC — see reports/lear_reproduction/); first
baseline on own data (`pep run lear-de`, window 364, 2019-2026: overall rMAE
0.492; worst relative year 2021 rMAE 0.588 = measured cost of implicit drift;
see reports/lear_de/). RunPod CPU workflow validated (template auto-pulls repo;
32-core run = 15 min, see deploy/runpod/).

### Next steps (agreed 2026-07-30)

1. **ECMWF ENS backfill probe (first thing next session):** ECMWF open-data
   forecasts (51-member ENS) on a public AWS bucket since ~2023. If usable,
   backfill a Germany-level ensemble-spread series and run the
   spread-vs-LEAR-error correlation immediately (the Phase 3 go/no-go signal)
   instead of waiting for our own archive to mature. Resolution (0.4/0.25 deg
   vs ICON 13 km) is acceptable because spread features aggregate to country
   scale anyway.
2. Literature sweep on ensemble-weather-in-EPF before claiming novelty:
   demand (Taylor & Buizza 2003) and wind/PV power are mature; direct
   "spread conditions the price distribution's scale" appears under-grazed.
3. Window ablation on own data (~15 pod-min per window) to fill the
   lear_de results table.
4. Distributional model phase: small MLP + Johnson's SU head (softplus links),
   NLL training, per docs/design_notes.md priors. Two-stage design for the
   spread feature (main model without, tiny recalibration layer with) so it
   trains on months, not years, of archive.

### Caveats and open items collected on day 1

- **UTC-day convention:** lear-de uses UTC day blocks; German delivery days
  are local-midnight aligned (1-2 h shift). Harmonize when building the
  evaluation harness; matters for hour-index interpretation.
- **Leakage audit pending:** TSO day-ahead forecasts are formally published
  D-1 evening (after the 12:00 gate) on ENTSO-E/SMARD; using them is the
  benchmark convention but needs an explicit leakage note in any write-up.
  Fuel settlements enter with a 2-day lag (settlement of D-2 for delivery D).
- **Point-forecast peak blindness is structural:** MAE-optimal = conditional
  median, so LEAR/DNN point models systematically under-call spikes. Add a
  dedicated spike-day scorecard (tail calibration, CRPS conditional on
  price > quantile) to the harness; this is where the probabilistic model
  must earn its keep.
- **sMAPE/MAPE are dying metrics** on negative-price data (visible post-2023);
  rely on rMAE + proper scores. rMAE convention: weekly-persistence naive
  (matches published Lago tables; the mixed naive is the harder anchor, also
  logged).
- **Neural phase priors are pre-registered** in docs/design_notes.md:
  fixed ReLU (merit-order piecewise-linearity argument; SwiGLU swap w/
  warm-start when embedding in a larger differentiable system + GAM/A-B test
  receipts); width plateau expected >=64-128 with narrow-net seed variance;
  input is low-rank (~20-40 effective dims of 391) so first layer compresses
  — the anti-superposition regime (dense few factors, surplus width). Run
  effective-rank (participation ratio) diagnostics per test year on trained
  nets; a crisis-period rank rise = capacity recruitment (report-worthy).
  Sparse rare-event detectors (holidays, scarcity, negative-price regimes)
  are the one place superposition-like structure could appear.
- **Seed variance protocol:** seed ensembles (4-8) are the model; report
  variance across full-pipeline reruns; LEAR is the deterministic control.
  Re-run hyperopt at test-year boundaries (hyperparameter staleness).
- **LEAR n<p note:** window 364 on own data = 357 samples vs 391 features;
  lives on lasso sparsity; sklearn needs explicit noise_variance there
  (we use per-hour target variance — deviation from paper, documented).
- **Data watch-list:** EUA proxy starts 2021-10 (stitch Ember for earlier);
  API2 coal ticker stale since 2025-12; pandas 3 vs entsoe-py pin risk;
  ENTSO-E load_forecast gaps (Sep-Dec 2018 + 2022 outage days) are patched
  from SMARD in build-dataset.
- **Infra notes:** repo pulls to pods via deploy/runpod/ template (secret
  GITHUB_PAT, image runpod/base:0.6.3-cpu for CPU work); artifacts come home
  via scp into runs/ (gitignored); reports/ is the public face — every
  analysis becomes a page, no notebooks.

## Status addendum (2026-07-31, day 2)

**ECMWF ENS backfill probe: GO.** The open-data archive on AWS
(`ecmwf-forecasts` S3 bucket, anonymous access) is usable for backfilling a
Germany-level ensemble-spread series:

- **Coverage:** daily 00z ENS runs (leakage-safe: published ~07-08 CET on
  D-1) from **2023-01-18** to today; 3-hourly steps. Layout changed twice
  (`0p4-beta` 0.4 deg → `0p25` Feb 2024 → `ifs/0p25`); handled.
- **Variables:** 10u/10v/2t over the whole archive; **ssrd (solar) only from
  2024-03-10** (plus 100u/100v from ~2024-03-20). So wind/temp spread has
  ~3.5 years of history, solar spread ~2.4 years.
- **Members:** 50 perturbed + control until early files; current `-ef` files
  carry 50 perturbed only (control absent). Spread from 50 members is fine;
  member-0 presence differs across eras (documented in module).
- **Access pattern:** each step is one global ~2.5 GB GRIB, but the `.index`
  sidecar enables HTTP range requests for just our surface fields:
  ~0.8 GB/date (2023, 3 vars) to ~2.7 GB/date (current, 6 vars). S3 throttles
  bursts with 503 Slow Down — pacing + patient backoff required (implemented).
- **Implementation:** `src/pred_el_prices/pipeline/ecmwf.py` +
  `pep backfill-ecmwf --start ... --end ...`. Output schema mirrors the ICON
  archiver (per-member 1-degree-cell means, one Parquet per run) so
  downstream features treat both archives identically. Validated end-to-end
  on 2023-03-15 (3 vars x 51 members) and 2026-07-28 (6 vars x 50 members);
  country-mean spreads physically sane. ssrd is accumulated-since-start;
  de-accumulate downstream.
- **Cost/decision:** ~15 min/date locally (bandwidth + throttling) — the full
  ~1,290-date backfill (~2 TB download, tiny Parquet output) is a **RunPod
  job with parallel date workers**, not a laptop job.

### Next steps (agreed 2026-07-31)

1. Pilot backfill (2-4 weeks of dates) on a pod: verify throughput, tune
   worker count against S3 throttling, sanity-QA the spread series.
2. Full 2023->now backfill on the pod; scp Parquets home into the archive.
3. Spread-vs-LEAR-error correlation (the Phase 4 go/no-go signal): join
   daily wind/temp spread against lear-de per-day absolute error.
4. Then resume prior list: literature sweep on ensemble-weather-in-EPF,
   window ablation, distributional model.

## Status addendum (2026-08-11, day 3)

**Same-horizon comparison vs the academic baseline: done** — see
`reports/lear_same_horizon/`. Test horizon fixed to the epftoolbox 728-day
period (2016-01-04..2017-12-31); windows 56/84/364 x {academic 2-exog,
extended 4-exog} on our data vs published + reproduced numbers. Findings:
(1) our data pipeline beats the benchmark data at matched windows (rMAE
0.482/0.468 vs published 0.506/0.499); (2) best config overall is window
364 + academic exog (MAE 3.614, rMAE 0.396); (3) the extended RES split
*hurts* on this pre-2018 horizon at every window — pre-registered
expectation: it pays off post-2021 (test in the 2019-2026 ablation).

**ECMWF pilot backfill on a 32-core pod: done, QA green.** 28 dates
(2023-02) + QA date archived. Learnings: throughput ~4 min/date/worker in
the 3-var era (~3.5x laptop), zero S3 503s at 4 workers; pods need system
`libeccodes-dev` (now in bootstrap.sh — Linux wheel has no binary); the
pod's old system ecCodes 2.16 decodes byte-identically to the modern
laptop version (validated on 2023-03-15, max diff 0).

**Full 2023->now backfill: running on a cheap pod** (4 vCPU / 8 GB,
~$0.12/h; the job is bandwidth-bound — est. ~2-2.5 days, <10 EUR).
Data-safety: hourly incremental pull to the laptop via
`deploy/runpod/pull_archive.ps1` (Task Scheduler job `pep-pull-ecmwf`);
loss window <=1 h; if the pod dies, push the local archive up and re-run
the same command — per-date Parquets make it fully resumable. Worker
count is disk-capped: each worker holds up to ~2.7 GB GRIB temp (current
era), so 4 workers on a 20 GB container disk.

### Next steps (agreed 2026-08-11)

1. Monitor the backfill via the pull log; when the 2023 era is home, start
   the spread-vs-LEAR-error correlation (overlap 2023-01..2026-07 with
   lear-de daily errors) — no need to wait for the full archive.
   **2023-era result (same day, reports/spread_vs_error): pre-registered
   prediction (Spearman 0.2-0.4) NOT supported** — raw wind-spread vs
   daily-MAE Spearman only +0.13, and *zero* partial correlation once
   plain windiness (ensemble-mean wind) is controlled for; t2m spread
   nothing. Caveat: 10 m wind only in this era. Registered re-test on the
   post-2024-03 span (100 m wind + ssrd spread) once the full archive
   lands; prediction to beat: partial Spearman > +0.15.
2. Window/feature ablation on 2019-2026 (tests the pre-registered
   "extended split pays off post-2021" hypothesis from the day-3 report).
   **Done same day — hypothesis REFUTED** (reports/lear_feature_ablation):
   the academic aggregate wins nearly every year at every window, widest
   gap in 2021-2022 at window 364. New point-forecast floor: **LEAR(364,
   academic exog) rMAE 0.407** (was 0.492 with the split). RES split
   shelved for linear models; revisit only as a neural-phase ablation.
3. Then: literature sweep, distributional model phase.

### Registered experiment (2026-08-11): window-546 ablation rerun

**Motivation.** The day-3 ablation compared exog sets at windows where the
extended model is structurally handicapped: at window 364 it sits at n < p
(391 weights, 357 training rows) while the academic model does not (247).
A selection-churn probe (15 days, June 2024, `_scratch/selection_churn.py`)
showed the mechanism is not LASSO flip-instability (day-to-day support
churn ~0.20 Jaccard in *both* configs) but admitted signal: AIC's alpha
prunes the extended exog block to ~10.6 nonzero columns vs ~29.0 for the
academic. The window-364 verdict may therefore reflect the fitting regime,
not the feature set.

**Design.** `pep run lear-de --set window=546 --set exog={academic,extended}`
(546 days = 1.5 y, 78 weeks; 539 training rows > 391 weights, so both
configs are n > p and `LassoLarsIC` needs no noise_variance fallback).
Same test span 2019-01-01..today, same per-year metrics. Pod job
(`_scratch/pod_run_ablation_w546.sh`) — NOT to be run on the laptop.
Secondary endpoint: rerun the churn probe at 546 for both configs.

**Pre-registered predictions (before any fit):**
1. The extended-vs-academic gap narrows substantially at 546 (from
   0.085 overall rMAE at 364 to under 0.03), because the shrinkage-tax
   asymmetry disappears.
2. Academic still wins or ties overall (rMAE_546_ext >= rMAE_546_acad -
   0.005): collinearity variance and the fixed linear readout remain even
   at n > p.
3. Academic-546 lands within ~0.01 rMAE of academic-364 overall, but is
   worse in the 2021-2022 regime-break years and better in calm years
   (long windows adapt slower).
4. Churn probe at 546: extended's admitted exog columns at least double
   (from ~10.6 toward the academic's ~29).

**Results (2026-08-13, runs lear-de-20260813-{065639 acad, 070141 ext}):**
academic-546 rMAE 0.408 / MAE 13.95; extended-546 rMAE 0.410 / MAE 14.04.
Prediction scorecard: (1) CONFIRMED, gap collapsed 0.085 -> 0.002 (even
below the predicted <0.03) — the window-364 verdict was indeed mostly
shrinkage regime, not feature content; (2) CONFIRMED, academic still
wins by 0.002; (3) HALF-WRONG instructively: academic-546 is within
0.001 of 364 overall as predicted, but the per-year pattern inverts the
story — 546 is *better* in 2021 (-0.019) and 2022 (-0.002) and pays its
whole cost in 2023 (+0.043): long windows hurt on regime *exit* (stale
crisis data), not regime entry; (4) CONFIRMED, extended's admitted exog
went 10.6 -> 46.8 columns (academic stable 29 -> 27.3), churn Jaccard
similar (0.180 vs 0.162). **Verdict: the extended RES split is now
fairly tested at n > p and still doesn't pay — academic exog stays the
config (on-par, simpler). Point-forecast floor unchanged: LEAR(364,
academic) rMAE 0.407.**

### Registered experiment (2026-08-13): benchmark-gap decomposition

**Finding to explain** (analysis in `_scratch/compare_epf_data.py`): our
data beats the epftoolbox DE dataset at matched config on their own
horizon (rMAE 0.482 vs published 0.506) with *bit-identical prices* —
so the gap must come from exog scope: their load forecast is
Amprion-only (34% of zone load, corr 0.983 to ours), their RES forecast
~11% short (consistent with missing offshore; corr 0.994), plus
flattened DST hours. No later data corrections, no alignment bug
(best cross-corr lag 0).

**Design.** Same-horizon LEAR (2016-01-04..2017-12-31, window 364,
academic exog structure), three data variants: (a) ours as-is [done,
0.482]; (b) ours with load replaced by Amprion control-area forecast
(ENTSO-E per-control-area query); (c) ours with RES minus offshore.
Optionally (d) = b+c, expected to approach the published 0.506.

**Pre-registered predictions (before any fit):**
1. Amprion-only load explains the larger share: variant (b) loses at
   least +0.012 rMAE vs (a).
2. Offshore removal is secondary but nonzero: (c) loses +0.003..0.010.
3. Combined (d) lands within 0.008 of the published 0.506 — i.e. exog
   scope (plus the small DST flattening we do not replicate) accounts
   for essentially the whole gap.

## Status addendum (2026-08-13, day 5): ECMWF backfill COMPLETE

**Full archive home and validated: 1,295 of 1,301 dates (2023-01-18..
2026-08-10), integrity QA green** (all files readable, >=50 members,
clean variable-era progression 3 vars -> 4 vars @2024-03-06 (ssrd) ->
6 vars @2024-03-19 (100 m wind)). The 6 missing dates 2023-04-27..
2023-05-02 are an **upstream hole in ECMWF's open-data S3 archive** (no
ENS index in any path layout; failed identically on two independent
runs) — unrecoverable, downstream joins must tolerate the gap. Lesson
for future backfills: per-date failures can be silent; always run a
calendar completeness check before declaring done (the first "done"
state was quietly missing 14 scattered dates beyond the known block).
Pod cost ~52 h x $0.12 ~= $6.30, within the <10 EUR estimate.

**Full-span spread-vs-error re-test: registered prediction REFUTED
(final).** n=862 days (2024-03-20..2026-07-29): partial Spearman(100 m
wind spread, LEAR MAE | wind mean) = **-0.002** (p=0.95) vs the +0.15
bar; even the raw Spearman collapsed (+0.164 interim -> +0.026 final) —
the interim look's p=5.5e-04 did not survive, a textbook
optional-stopping exhibit now documented in
`reports/spread_vs_error_retest/`. Ensemble spread at daily national
aggregation carries no incremental error signal in either era;
hypothesis closed for the linear phase. If ensemble info enters the
neural phase: hourly/regional spread or member-level residual-load
features, scored with CRPS.

## Status addendum (2026-08-12, day 4)

**Spread-vs-error re-test (6-var era): interim run, prediction NOT met.**
Backfill reached 2025-06-03 (~60% of the 6-var era), enough to run the
registered re-test early — see `reports/spread_vs_error_retest/`
(n=441 days, 2024-03-20..2025-06-04). Partial Spearman(100 m wind spread,
LEAR MAE | wind mean) = **+0.088** (p=0.065) vs the registered bar of
+0.15. Better than the 2023-era zero, but weak; ssrd-spread partial is
*negative* (-0.143), read as seasonal confounding, not signal. Final
verdict deferred to the full-span re-run when the backfill lands
(threshold unchanged). Full backfill ETA ~Aug 13 morning (throughput
halved in the 6-var era: ~16-19 dates/h, bandwidth-bound + shared-host
contention).

**Rhine level (Pegel Kaub) data acquired — drought/cooling-water feature
candidate** (motivated by the 2026 drought + 2026-08-12 eclipse price
spike). PEGELONLINE serves only a rolling ~31-day raw window, so:
(1) history 2007-11..2025-12 parsed from the BfG DGJ yearbook PDF into
`data/archive/water/pegel-kaub-dgj.parquet` (daily W+Q, 0 gaps, 0
cross-edition mismatches, golden extremes verified; parser
`_scratch/parse_dgj_kaub.py`); (2) 15-min W+Q now archived daily via
`pep archive-pegel` in the archive-weather GitHub workflow (self-healing
within the 31-day window), plus the current window pulled locally.
Known hole: 2026-01-01..2026-07-12 (no public source until the 2026
yearbook, ~mid-2027) — any rolling-window model using the feature must
handle it. Notable: current level ~11 cm is below the post-1880 record
low (25 cm, Oct 2018). Leakage note: DGJ values are after-the-fact
validated daily means; production would use the raw D-1 morning reading.

**2026 bridge via neighbor-gauge regression: attempted and REJECTED
(2026-08-13).** Düsseldorf open data publishes annually (no 2026);
sole open machine-readable 2026 source found was GKD Bayern (Main at
Kleinheubach, fetcher `_scratch/fetch_gkd_kleinheubach.py`). Best
regression (log-Q lags/rollings + seasonal harmonics) reached only
R2~0.60 on 2023-2025 holdout, and the decisive out-of-sample check on
the Jul/Aug 2026 PEGELONLINE overlap failed: +152 cm bias — the Main
cannot see the Alpine/Upper-Rhine deficit driving the record low, so
the bridge is wrong exactly in the regime the feature targets. Bridge
parquet trashed. Sources checked and capped: PEGELONLINE (31 d), WSV
file share (55 d), Undine (images only), RLP portal API (days), Wayback
(1 snapshot), HVZ BW (no API surface). Recommended fix: one email to
the BfG/WSV Datenstelle (Datenstelle-M1@bafg.de) requesting raw Kaub W
for Jan-Jul 2026; meanwhile drought-feature studies proceed on
2019-2025 (complete, includes 2018 + 2022 droughts).

## Status addendum (2026-08-13, day 5)

**Window-546 ablation rerun: DONE** (32-core pod; artifacts
`runs/lear-de-20260813-{065639,070141,071933}`, job log archived next to
the extended run). Scorecard vs the four pre-registered predictions
(registered 2026-08-11, before any fit):

1. **Gap narrows below 0.03 — MET, emphatically.** Extended-vs-academic
   overall rMAE gap collapses from 0.085 at window 364 to **0.002** at
   546 (academic 0.408, extended 0.410).
2. **Academic still wins or ties — MET.** Academic wins by 0.002, inside
   the registered 0.005 tie band.
3. **Academic-546 ~ academic-364 overall, worse in 2021-22 — PARTIAL.**
   Overall within 0.001 (0.408 vs 0.407), but the predicted year pattern
   is *inverted*: 546 is slightly better in the regime-break years
   (2021: 0.423 vs 0.442; 2022: 0.376 vs 0.378) and worse in 2023
   (0.541 vs 0.498) and 2024 (0.398 vs 0.392). The "long windows adapt
   slower" intuition did not show up at this window scale.
4. **Extended's admitted exog columns at least double — MET, 4.4x.**
   Churn probe at 546: extended admits **46.8** nonzero exog cols/hour
   (was ~10.6 at 364; academic stable at 27.3 vs ~29.0). Day-to-day
   Jaccard churn 0.18/0.16 — selection stability unchanged.

**Interpretation.** Mechanism confirmed: the RES split's loss at 364 was
the n < p shrinkage tax, not the features themselves. At 546 the extended
block is fully admitted — and still doesn't win. That is the strongest
form of the refutation: the features got their fair shot. Point-forecast
floor unchanged: LEAR(364, academic) rMAE 0.407, with academic-546 an
effective tie (0.408).

**Convergence footnote.** The coordinate-descent Lasso stage hits its
2500-epoch cap unconverged in a minority of hour-fits (sampled via
`_scratch/check_convergence.py`: 16% ext-546, 11% acad-364, 7% acad-546,
0.6% ext-364; the LassoLarsIC/LARS stage always converges, max ~1.4k of
2500 steps). Sensitivity rerun of extended-546 with max_iter=10000
(run 071933): overall MAE 14.036 vs 14.037, rMAE identical (0.410),
per-year identical to 3 dp — truncation is immaterial. Cap stays at 2500
(epftoolbox-faithful).
