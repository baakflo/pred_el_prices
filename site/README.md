# site

The public forecast page, https://predict.baakes-systems-modeling.eu. Astro and
Tailwind, served as static files from a Cloudflare Worker.

## Run it locally

```
npm ci
npm run dev
```

The page loads its numbers in the browser from `public/data/` (`latest.json`,
`history.json`, `days/*.json`). That folder is not in git: the forecast
pipeline writes the files to the archive repo, and the deploy fetches them from
there. Without them the page shows "data unavailable". For layout work, copy
the small sample set:

```
mkdir -p public/data
cp seed/*.json public/data/
```

For the real data, copy `site-state/site/latest.json`, `history.json` and
`days/` from
[pred_el_prices_weather_archive](https://github.com/baakflo/pred_el_prices_weather_archive)
into `public/data/`.

## Deploy

`.github/workflows/deploy-site.yml` builds and deploys. It runs after every
forecast and on every push to `main` that changes `site/`.
