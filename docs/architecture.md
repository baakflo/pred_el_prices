# Architecture: how a day runs

One page on what runs, when, and where the results go. The code is the
authority; each workflow file in `.github/workflows/` carries the reasons for
its timing in its header.

## The parts

```
 cron-job.org                         data sources
 (starts every workflow)              ENTSO-E, SMARD, energy-charts,
        |                             ECMWF, DWD, PEGELONLINE, Yahoo
        v                                      |
 +-----------------------------------------------------------+
 | pred_el_prices (this repo, GitHub Actions)                |
 |   archive-weather.yml   archive-ens-12z.yml               |
 |   publish-forecast.yml  train-nets.yml  deploy-site.yml   |
 +-----------------------------------------------------------+
      |  state, archives        |  weights            |  built site
      v                         v                     v
 pred_el_prices_weather_   releases on this     Cloudflare Worker
 archive (public repo)     repo: models-latest  predict.baakes-
                           and t0-all           systems-modeling.eu
```

- **This repo** holds the code, the workflows and the website source in `site/`.
  No bot commits here.
- **[pred_el_prices_weather_archive](https://github.com/baakflo/pred_el_prices_weather_archive)**
  is the only place the bots write to. It holds two things:
  - Weather and ENTSO-E snapshots that cannot be downloaded again later.
  - `site-state/`, the production state: caches, the ENS feature table, the
    forecast logs and the site data in `site-state/site/`.
- **Two releases on this repo** hold model weights: `models-latest` (`nets.pt`,
  replaced every week) and `t0-all` (`t0_all.pt`, the fine-tuned t0).
- **A private repo** keeps data that may not be redistributed:
  - Daily snapshots of two commercial benchmark forecasts. Nothing in
    production reads them.
  - The cache of gas and carbon prices from Yahoo. The forecast and the weekly
    training copy it into their checkout, and the forecast saves it back.

  None of it is published. The archive repo ignores the fuel folder.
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
| 21:35 | `publish-forecast` | Evening edition: a first forecast for the day after tomorrow, from 12Z weather and the load surrogate. Flagged, and replaced by the next morning's run. |
| Saturday 18:30 | `train-nets` | Retrain the 24 networks on the last four years and upload `nets.pt`. |

## One forecast run

`publish-forecast.yml`, job `forecast`:

1. Clone the archive repo. Copy the fuel price cache in from the private repo.
   Download `nets.pt` and `t0_all.pt` from the releases. The t0-beta base
   weights come from Hugging Face.
2. `pep forecast` updates the caches and the feature table, then produces:
   - **LEAR**, the linear benchmark. It also fills the older top-level fields
     of the site data.
   - **The networks**: 12 quantile networks and 12 JSU networks. Their
     percentiles are averaged over all 24 and then recalibrated.
   - **t0-all**: the fine-tuned t0 foundation model.
   - **The mix**: the equal-weight average of the networks and t0-all, level by
     level over 99 quantile levels. This is the published forecast.
3. Everything is logged to `site-state/site/` and pushed to the archive repo.
   The log of forecasts made before the gate is never rewritten.
4. The refreshed fuel price cache is pushed to the private repo.

If a part is missing, the run degrades and says so: without t0-all the
networks publish alone, without the networks LEAR publishes alone.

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
