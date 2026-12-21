# Architecture: how a day runs

One page on what runs, when, and where the results go. The code is the
authority; each workflow file in `.github/workflows/` carries the reasons for
its timing in its header.

## The parts

```
 cron-job.org                         data sources
 (starts every workflow)              ENTSO-E, SMARD, energy-charts,
        |                             ECMWF, DWD, PEGELONLINE
        v                                      |
 +-----------------------------------------------------------+
 | pred_el_prices (this repo, GitHub Actions)                |
 |   archive-weather.yml   archive-ens-12z.yml               |
 |   publish-forecast.yml  deploy-site.yml                   |
 +-----------------------------------------------------------+
      |  state, archives        |  weights            |  built site
      v                         v                     v
 pred_el_prices_weather_   release on this      Cloudflare Worker
 archive (public repo)     repo: t0-nofuel      predict.baakes-
                                                systems-modeling.eu
```

- **This repo** holds the code, the workflows and the website source in `site/`.
  No bot commits here.
- **[pred_el_prices_weather_archive](https://github.com/baakflo/pred_el_prices_weather_archive)**
  is the only place the bots write to. It holds two things:
  - Weather and ENTSO-E snapshots that cannot be downloaded again later.
  - `site-state/`, the production state: caches, the ENS feature table, the
    forecast logs, the recalibration seeds and the site data in
    `site-state/site/`.
- **The release `t0-nofuel` on this repo** holds the model weights
  (`t0_nofuel_r2.pt`, t0-beta fine-tuned without fuel prices). The workflow
  checks its sha256. The older releases `models-latest` and `t0-all` are no
  longer read.
- **A private repo** keeps daily snapshots of two commercial benchmark
  forecasts, which may not be redistributed. Nothing in production reads them.
- **cron-job.org** starts every workflow by `workflow_dispatch`. GitHub's own
  schedule proved unreliable.

## A day, in UTC

The day-ahead auction gate closes at 12:00 Berlin time, which is 11:00 UTC in
winter and 10:00 UTC in summer. "D" is the delivery day being forecast.

| Time | Workflow | What it does |
|---|---|---|
| 05:45, 07:00, 09:00 | `archive-weather` | Archive the DWD ensemble and deterministic runs, the Rhine level at Kaub, the ENTSO-E forecast snapshot and the two benchmark forecasts. Each attempt is idempotent. |
| 09:15 | `publish-forecast` | The forecast for tomorrow, before the gate. Strict: it needs the real 00Z ECMWF run and the real TSO load forecast. |
| 09:45 | `archive-weather` | Last ENTSO-E snapshot before the gate. |
| 09:50 | `publish-forecast` | Retry. May fall back to yesterday's 12Z weather run and to a load surrogate. Both are flagged on the site. |
| 11:15, 12:15, 15:15 | `publish-forecast` | Refresh only: fetch the auction results, fill in the actual prices, score the day. Never forecasts. |
| 18:30 Berlin time | `archive-weather` | Snapshot after the TSOs' evening wind and solar publication. |
| 20:35, 21:35 | `archive-ens-12z` | Archive the 12Z ECMWF run. |
| 21:35 | `publish-forecast` | Evening edition: a first forecast for the day after tomorrow, from 12Z weather, the load surrogate and a neighbour load substitute. Flagged, and replaced by the next morning's run. |

`train-nets.yml` (the weekly network training) is off: its job runs only when
the repository variable `PEP_TRAIN_NETS` is `true`.

## One forecast run

`publish-forecast.yml`, job `forecast`:

1. Clone the archive repo. Download `t0_nofuel_r2.pt` from the release and check
   its sha256. The t0-beta base weights come from Hugging Face.
2. `pep forecast` updates the caches and the feature table, then produces:
   - **LEAR**, the linear benchmark. It also fills the older top-level fields
     of the site data.
   - **The fine-tuned t0** (`production/t0_all_shadow.py`), 11 input rows, no
     fuel prices. Logged raw to `t0_nofuel_log/`.
   - The zero-shot t0, logged raw to `t0_log/`. Published on Sundays and
     German federal holidays (from `PEP_ZS_OFFDAYS_FROM` on), not recalibrated.
   - A weight average of three fits of the published recipe
     (`t0_nofuel_soup3.pt`), a shadow log only (`t0_soup3_log/`).
3. The site data is built from the logs. From the cut-over day `PEP_T0FT_FROM`
   on, the `nets` block of the site data carries the fine-tuned t0: its 21
   levels on the 99-level grid, recalibrated on its own past forecasts (days up
   to D-2, the last 365 days; the seed `t0ft_pit_seed.parquet` holds
   out-of-sample forecasts of the same recipe). Quarter-hours are the hours
   shifted by the 15-minute shape logged with them (`qh_dev_0..3`); rows
   without it repeat the hour (`flat_quarters`). Earlier days keep what was
   published for them.
4. Everything is pushed to the archive repo. The log of forecasts made before
   the gate is never rewritten.

If the weights are missing or fail the check, the run still publishes LEAR and
the day gets no model block.

Job `deploy-site` then calls `deploy-site.yml`:

1. Fetch `latest.json`, `history.json` and `days/` from the archive repo.
2. Stop if the data is missing or invalid.
3. Build `site/` and deploy it to Cloudflare.

The same workflow runs when a change to `site/` lands on `main`.

## Honest inputs

- Every model input is knowable before the gate. Each published day carries
  `pre_gate` and the weather vintage, so a degraded run is visible as such.
- All times are stored in UTC. Local time appears only on the site.
- Refresh runs add actual prices and scores. They never change a forecast.
