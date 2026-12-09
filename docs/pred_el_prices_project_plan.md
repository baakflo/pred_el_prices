# German Day-Ahead Electricity Price Forecasting: Implementation Plan

## Context and goal

Solo project by a computational scientist (battery/energy domain background, strong ML) to build a **probabilistic day-ahead electricity price forecaster for the German bidding zone (DE-LU)** that:

1. Reproduces and then beats the open academic benchmarks (LEAR, DNN from Lago et al. 2021, epftoolbox).
2. Produces calibrated **predictive distributions**, not point forecasts, with special attention to spikes and negative prices.
3. Uses **physics-informed features** (residual load, merit order structure, fuel/carbon costs) as the differentiator.
4. Is fully reproducible on free/open data, suitable for public write-ups (LinkedIn/blog series) and later a live daily forecast page.

## Key design principles (agreed in prior discussion)

- **Never learn weather-to-price directly.** Weather uncertainty enters via the TSO day-ahead forecasts (wind, solar, load), which are already capacity-normalized. This makes the model robust to renewable capacity growth.
- **Make non-stationarity explicit instead of implicit.** Fuel (TTF gas) and carbon (EUA) prices as features so the biggest merit order shifts become inputs, not drift. Rolling recalibration window (retrain daily/weekly on trailing 1 to 2 years) for the rest.
- **Residual load is the central engineered feature** (load forecast minus wind forecast minus solar forecast). Price vs residual load approximates the merit order curve (hockey stick). Engineer it explicitly, do not hope the network learns the subtraction.
- **Probabilistic from the start.** Train with proper scoring rules (pinball/quantile loss, or parametric NLL with a skewed heavy-tailed family like Johnson's SU). Evaluate with CRPS, pinball loss, and calibration/reliability diagrams. Point metrics (MAE, rMAE) reported too for benchmark comparability.
- **Honest evaluation is part of the brand.** Rolling out-of-sample test protocol matching the Lago benchmark conventions, statistical significance tests (Diebold-Mariano), all code and data pipeline public.

## Data sources (all free)

| Data | Source | Notes |
|---|---|---|
| Day-ahead prices DE-LU | ENTSO-E Transparency API | Free API key on registration. NOTE: Germany moved to 15-min MTU in 2025; harmonize to hourly for the historical benchmark, keep raw 15-min for later. |
| Load forecast + actual | ENTSO-E | Day-ahead TSO forecast, published pre-auction |
| Wind + solar day-ahead forecasts | ENTSO-E | These are the capacity-normalized weather proxies |
| Generation by type (actuals) | ENTSO-E | For analysis, not as pre-auction features |
| Scheduled exchanges, NTC, outages | ENTSO-E | Cross-border and availability features |
| Cross-check for German data | SMARD.de API, Energy-Charts (Fraunhofer ISE) API | Often cleaner for DE |
| TTF gas, coal, EUA carbon (daily) | Stitched: Ember (free carbon data), EEX public pages, Yahoo Finance proxies | Daily settlement level is sufficient; slow-moving features |
| Neighbor fundamentals (FR load/nuclear outages, Nordic, PL/CZ) | ENTSO-E | Phase 2, ablation experiment |
| Historical weather reanalysis (optional) | ERA5 via Copernicus CDS | Hindsight weather; use with care (not what forecasters knew) |
| Ensemble weather forecasts (later) | DWD ICON-EPS open data, ECMWF open data | Free archives are short; start a cron archiver early |

Python: `entsoe-py` client library for ENTSO-E. Rate limits are annoying; build a local cache (Parquet) once, incremental updates after.

Data volume is trivial: ~10 years hourly, 50 to 100 columns, well under 1 GB. Fits in RAM; everything runs on a laptop.

## Phase 0: Environment and data pipeline

1. Repo scaffold: `src/` (pipeline, features, models, eval), `data/` (gitignored Parquet cache), `reports/` (generated HTML, see Reporting workflow below), `configs/`, tests, CI. **No notebooks anywhere.** All exploration, QA output, and results go through rendered report pages.
2. ENTSO-E downloader with polite pagination, retry, and local Parquet cache. Target: 2015 to present, DE-LU (and DE-AT-LU pre-Oct-2018; handle the bidding zone split explicitly).
3. Data QA: missing hours, DST transitions (23h/25h days: handle in UTC internally, convert for display), the 2025 15-min switch, outlier sanity checks. Write a small data-validation report.
4. Fuel/carbon price stitcher (daily series, forward-filled to hourly).
5. **Weather forecast archiver, build on day one, not optional:** a cron job that fetches and archives, every day, (a) ICON-EPS ensemble fields relevant to wind/solar/temperature over Germany (DWD open data) and (b) the ENTSO-E day-ahead forecasts exactly as published, timestamped. Free archives of forecast data are short, so the only way to have an ensemble training set is to collect it forward. Target: a usable dataset in ~3 months, feeding Phase 4. Make the archiver robust (retries, gap detection, alerting on missed days) since silent gaps are unrecoverable.

Deliverable: one command produces a clean feature/target table from raw APIs.

## Reporting and review workflow (applies to every phase)

- Every unit of work renders **immediately as a webpage**: data QA reports, feature analyses, each individual training run (config, metrics, calibration plots, comparison to baselines), ablations, benchmark tables. No notebooks, no loose PNGs; a run that isn't on a page doesn't exist.
- These pages are the review surface during development and become the polished public write-ups later.
- Style and page conventions: read them from the existing website project at `../website` (relative to this repo). Match its structure and components rather than inventing a new template; a rough default style is fine at first, polishing happens later, but build on the site's conventions from the start.
- Practical shape: static site generation from run artifacts (e.g. each run writes a JSON/Parquet summary plus figures, a small builder renders pages into `reports/`), so the whole history of experiments stays browsable.

## Phase 1: Baselines (reproduce, do not innovate yet)

1. Naive baselines: similar-day (same hour yesterday / 7 days ago).
2. **LEAR** (LASSO-estimated autoregressive with the standard feature set: price lags 1/2/7 days, load forecast, wind+solar forecast, calendar dummies). Use epftoolbox conventions; validate against published numbers on their datasets first, then run on the fresh German data.
3. **DNN benchmark** (Lago-style MLP, hyperparameters via their protocol or Optuna).
4. Evaluation harness: rolling daily re-estimation, out-of-sample windows covering distinct regimes (pre-crisis 2019 to 2020, crisis 2021 to 2022, post-crisis 2023+). Metrics: MAE, rMAE, RMSE, Diebold-Mariano tests. This harness is reused everywhere.

Deliverable: benchmark table on modern German data, including how badly crisis-era shift hurts each model. (This alone is publishable content: "the academic SOTA meets 2022".)

## Phase 2: Probabilistic models (the core contribution)

1. Quantile regression versions: start with **LEAR-quantile / linear quantile regression** as a probabilistic baseline, then gradient boosting (LightGBM with pinball loss, one model per quantile or multi-quantile), then a **multi-quantile neural net** (99 quantiles, shared trunk, monotonicity enforced by sorting or non-crossing penalty).
2. **Distributional net (DDNN-style):** network outputs Johnson's SU parameters, trained by NLL. Compare against quantile approach.
3. Evaluation: CRPS, average pinball loss, empirical coverage of 50%/90% intervals, reliability diagrams, and **tail-specific metrics** (pinball at q95/q99, spike hit-rate where spike = price above a rolling high percentile; separate scoring for negative-price hours).
4. Feature ablations on the physics features: with/without residual load as explicit feature, with/without fuel+carbon, with/without neighbor fundamentals (FR nuclear availability first). Each ablation is a content piece.

Deliverable: a probabilistic model demonstrably better-calibrated than the baselines, with the ablation evidence for which physics features matter.

## Phase 3: Robustness to regime change (the narrative experiment)

Train naive-features model vs structured model (explicit residual load + fuel/carbon inputs) on 2019 to 2020 only; test both frozen on 2022 to 2023. Expected result: naive collapses, structured degrades gracefully. Then show rolling recalibration closes most of the remaining gap. Produce the comparison chart. This is the flagship story: "make the merit order explicit and your model survives a crisis."

## Phase 4: Weather-uncertainty extension (iteration two, only after 1 to 3 are solid)

1. **Ensemble spread as feature:** std/quantiles of wind+solar generation across ICON-EPS members (from the archive started in Phase 0) as additional inputs to the distributional model. Test on spike days: does knowing "today's weather forecast is unusually uncertain" widen the predicted distribution correctly?
2. Optional later: scenario propagation (run each ensemble member through a weather-to-generation model consistent with TSO forecasts, mix the resulting price distributions).

## Phase 5: Going live (credibility engine)

1. Daily automated pipeline: fetch pre-auction data, produce tomorrow's hourly predictive distributions before the 12:00 CET auction, publish timestamped (simple static page or repo commit).
2. Public running scorecard: realized prices vs predicted distributions, cumulative CRPS and coverage, updated daily. Six months of honest timestamped forecasts is the credential.
3. Content cadence: each phase deliverable maps to a LinkedIn post / blog article.

## Guardrails and known pitfalls

- **No data leakage:** every feature must be knowable before the day-ahead auction gate closure (12:00 CET D-1). Actual generation/load are analysis-only, never inputs. Be paranoid about ENTSO-E publication timestamps.
- **Bidding zone history:** DE-AT-LU split Oct 2018; either start the modeling dataset at 2019 or handle the break explicitly.
- **DST and timezones:** store UTC, join carefully; the 23/25-hour days break naive hourly reshaping.
- **Price caps and negative prices:** EPEX day-ahead has technical price bounds; distributions should respect them (censoring or bounded families are acceptable refinements later).
- **Don't over-transform prices:** common tricks (log transform) break on negative prices; use asinh or model raw with heavy-tailed families.
- **Benchmark honestly:** claims of beating SOTA only against reproducible baselines run under identical rolling protocols, with DM tests. No cherry-picked windows.
- **Scope discipline:** Germany-only until Phase 2 is done. Neighbors, intraday markets, 15-min resolution, and BESS dispatch optimization are explicitly out of scope for v1 (dispatch optimization is the natural sequel project).

## Success criteria

1. Reproduced LEAR/DNN numbers within tolerance on the reference datasets.
2. Probabilistic model with correct empirical coverage (within a few percentage points at 50% and 90%) and CRPS improvement over quantile-LEAR, DM-significant.
3. Documented ablation results for residual load, fuel/carbon, and FR availability features.
4. The Phase 3 regime-change chart.
5. Pipeline runs end-to-end unattended for the daily forecast.
---

## Research register

Every experiment is registered before it runs and its result is recorded
next to the prediction. The write-ups are in `docs/research/`:

- [Linear phase: LEAR reproduction, own data, ablations](research/01-linear-phase.md). 30 July to 13 August 2026. Status addenda of days 1 to 5.
- [Pre-gate inputs: own RES forecast, load surrogate, weather vintages](research/02-pre-gate-inputs.md). 15 to 31 August 2026. Newest entry first.
- [Phase 2 start: regime change, hinge-LEAR, tree correction](research/03-phase2-start.md). 22 and 23 September 2026. Newest entry first.
- [The quantile network and the road to 24 production networks](research/04-quantile-network.md). From 24 September 2026.
- [Benchmark comparison, longer horizon and battery value](research/05-benchmark-and-battery.md). From 27 September 2026.
- [The t0 foundation model: zero-shot, mix with the networks, fine-tuning](research/06-t0-foundation-model.md). 28 September to 16 November 2026.
