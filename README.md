# pred_el_prices

Probabilistic day-ahead electricity price forecasting for the German bidding
zone (DE-LU). An open pipeline that publishes a real forecast before every
auction and keeps score in public.

**Live forecast: [predict.baakes-systems-modeling.eu](https://predict.baakes-systems-modeling.eu)**

The site shows tomorrow's price curve with its uncertainty bands, published
before the 12:00 CET auction gate closes. The actual prices appear next to it
the same afternoon, and every day is scored.

## What is published

The published forecast is the average of two versions of
[**t0-beta**](https://huggingface.co/theforecastingcompany/t0-beta), a
time-series foundation model by The Forecasting Company: the original
(zero-shot) and one fine-tuned here on German price data. The fine-tuned version
has a weight of 80 %, or 50 % on Sundays and federal holidays from October to
March. Its inputs
are load, own wind and solar forecasts, the neighbours' load and the calendar.
The original reads residual load and holidays. Neither needs fuel prices. The 21
averaged quantile levels per hour are placed on a 99-level grid and recalibrated
every day on their own past errors, at most 365 days. Quarter-hours shift each
hour by a learned within-hour shape. The fine-tuned weights are in the
[t0-nofuel release](https://github.com/baakflo/pred_el_prices/releases/tag/t0-nofuel).

Earlier days in the record were published by 24 neural networks (12 quantile
and 12 JSU networks) and then by their equal-weight mix with an earlier
fine-tune of t0. The network code stays in the repo.

A linear model (LEAR, Lago et al. 2021) runs alongside as the benchmark and as
the fallback.

Two rules hold for every forecast:

- Every input is knowable before the gate. The forecast is logged before the
  gate and never changed afterwards.
- A degraded run says so. Each day carries flags for late weather, substitute
  inputs and missing models.

## How a day runs

GitHub Actions workflows do everything, started by an external scheduler:

1. Early morning: archive the weather forecasts and grid data that cannot be
   downloaded again later.
2. 09:15 UTC: forecast tomorrow. A retry follows at 09:50.
3. After the auction: fetch the results and score the day.
4. 21:35 UTC: a first forecast for the day after tomorrow.

Every forecast run ends by building and deploying the website.
[docs/architecture.md](docs/architecture.md) has the full timeline and the
data flow on one page.

## Results

Hypotheses are registered before a test runs. Negative results get the same
write-up as positive ones.

| What | Result | Where |
|---|---|---|
| Reproduce LEAR (Lago et al. 2021) | matches the published numbers at all four calibration windows | [report](reports/lear_reproduction/) |
| LEAR on this pipeline's data, 2019–2026 | MAE 15.2 EUR/MWh, rMAE 0.44. This is the benchmark. | [report](reports/lear_feature_ablation/) (see note) |
| Hypothesis: splitting the renewables forecast into wind and solar helps | refuted, the aggregate wins in nearly every year | [report](reports/lear_feature_ablation/) |
| Hypothesis: weather ensemble spread predicts the model's daily error | not supported, in two tests | [report](reports/spread_vs_error/), [re-test](reports/spread_vs_error_retest/) |
| 24 networks, production code replayed over a year (353 days to September 2026) | MAE 13.27, pinball 4.87, the 80 % band covers 78.9 % | [report](reports/qnn_replay/) |
| Mix of the networks and zero-shot t0, same year | MAE 11.88 against 13.27 for the networks alone | [t0 write-up](docs/research/06-t0-foundation-model.md) |
| Fine-tuning t0 | pinball of the mix 3.6 % lower than with zero-shot t0, on 172 days | [t0-all release](https://github.com/baakflo/pred_el_prices/releases/tag/t0-all) |

All rows are backtests or replays. The live record is the scorecard on the
site.

rMAE is the MAE relative to a naive forecast that repeats the same hour of last
week. Pinball loss scores the whole predictive distribution, lower is better.

Note: the LEAR figures were corrected on 23 September 2026. Counting days in
UTC had let the backtest see two prices of the auction it was forecasting. The
LEAR report pages still show the earlier figures (rMAE 0.41).

More report pages, including interactive explainers, are in
[reports/](reports/). The full research record, with every registered
prediction and its outcome, is in [docs/research/](docs/research/). The
[project plan](docs/pred_el_prices_project_plan.md) is the short version.

## Repo map

| Folder | What it holds |
|---|---|
| `src/pred_el_prices/` | The Python package. `pipeline` fetches and caches data, `features` builds the model inputs, `models` holds LEAR and the networks, `production` is the daily and weekly production path, `experiments` the backtests, `eval` and `reporting` the scoring and report pages. |
| `.github/workflows/` | The production workflows and CI. |
| `site/` | The website (Astro). See [site/README.md](site/README.md). |
| `reports/` | Rendered report pages. Every analysis becomes a page; there are no notebooks. |
| `docs/` | The architecture page, the production design note, the project plan and the research write-ups in `docs/research/`. |
| `deploy/runpod/` | Setup for renting a GPU or CPU pod for heavy runs. |
| `configs/` | Data configuration. |
| `tests/` | pytest. |

Local only, not in git: `data/` (caches and archives), `runs/` (run
artifacts), `_scratch/` (study scripts).

Two more repositories belong to the project:

- [pred_el_prices_weather_archive](https://github.com/baakflo/pred_el_prices_weather_archive)
  holds the archived weather and grid data and the production state. DWD
  deletes its open-data files after about a day and ENTSO-E serves only the
  latest version of a forecast, so this archive is the only history that
  exists. The workflows write to it several times a day, which is why it is
  separate from the code.
- A private repository holds daily snapshots of two commercial benchmark
  forecasts. They may not be redistributed.

## Run it

Install and test:

```
uv sync --extra dev
python -m pytest
```

The only credential is a free ENTSO-E API key. Register at
[transparency.entsoe.eu](https://transparency.entsoe.eu), request API access,
and put the key in `~/.config/pred_el_prices/.env` as `ENTSOE_API_KEY=...`.

### Rebuild the dataset and the LEAR backtest

```
uv run pep fetch-entsoe      # prices, load and renewables forecasts (resumable, slow the first time)
uv run pep fetch-smard       # SMARD cross-check series (no key)
uv run pep fetch-capacity    # installed wind and solar capacity
uv run pep build-dataset     # the hourly feature and target table
uv run pep run lear-de       # rolling LEAR backtest, results land in runs/
uv run pep report-qa         # data QA page in reports/data_qa/
```

`uv run pep --help` lists every command.

### Run one forecast

A forecast needs the production state: years of caches, the weather feature
table and the forecast log. The practical way is to use a copy of the archive
repo, as the workflow does.

```
git clone --depth 1 https://github.com/baakflo/pred_el_prices_weather_archive.git state
gh release download t0-nofuel --pattern t0_nofuel_r2.pt --output models/t0_nofuel.pt

uv run --extra nn --extra t0 pep forecast \
  --cache-dir state/site-state/cache \
  --features state/site-state/ens_features.parquet \
  --archive-dir state \
  --out state/site-state/site \
  --site-models nets --primary mix --mix-from 2026-11-12 \
  --t0ft-from 2026-12-13 \
  --t0-all-checkpoint models/t0_nofuel.pt
```

`--t0ft-from` is the first delivery day published by t0 alone. Earlier days
keep what was published for them.

The run updates the caches, forecasts tomorrow and writes the site files to
`state/site-state/site/`. If the state already holds today's forecast, it does
not forecast again: it only updates the caches and refreshes the site files.
Copy `latest.json`, `history.json` and `days/` into `site/public/data/` to see
the result in the local site.

## Data sources and licences

The code is MIT ([LICENSE](LICENSE)). The data comes from third parties.

| Source | Used for | Terms |
|---|---|---|
| [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) | day-ahead prices, load and renewables forecasts for Germany and its neighbours (model input) | free API key; the platform's terms of use |
| [ECMWF open data](https://www.ecmwf.int/en/forecasts/datasets/open-data) | IFS ensemble, the weather input of the forecast | CC BY 4.0 |
| [DWD open data](https://opendata.dwd.de) | ICON ensemble and deterministic runs, archived for later studies | CC BY 4.0 (GeoNutzV) |
| [SMARD](https://www.smard.de) (Bundesnetzagentur) | prices shown on the website, gap filling for load and renewables | CC BY 4.0 |
| [energy-charts.info](https://energy-charts.info) (Fraunhofer ISE) | prices shown on the website (SMARD's series), installed capacity | CC BY 4.0 |
| [PEGELONLINE](https://www.pegelonline.wsv.de) (WSV) | Rhine level at Kaub, archived for later studies | DL-DE-BY-2.0 |
| [t0-beta](https://huggingface.co/theforecastingcompany/t0-beta) (The Forecasting Company) | base weights of the fine-tuned model | Apache 2.0 |

The archive repo carries the attribution for each dataset it redistributes.

## Principles

- UTC internally. Every feature must be knowable before the 12:00 CET gate on
  the day before delivery.
- Proper scoring rules for a probabilistic forecast: pinball loss and
  coverage. MAE only for comparison with benchmarks.
- No notebooks. All exploration and results render as report pages.
- Predictions are registered before a test runs. A refutation is a result.
