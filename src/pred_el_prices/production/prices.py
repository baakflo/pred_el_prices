"""Clearing-price loaders and best-effort cache refresh helpers for daily runs.

Extracted from daily_forecast.py to keep API/cache maintenance separate from
forecast orchestration and site JSON generation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pred_el_prices.log import get_logger
from pred_el_prices.pipeline import cache
from pred_el_prices.pipeline.entsoe import describe_error, resample_hourly

log = get_logger(__name__)

AREA_SEED_DAYS = 60  # a missing area cache seeds this much (the share window + margin)


def site_prices(cache_dir: Path) -> pd.Series:
    """Auction clearing prices for scoring and calibration (ENTSO-E -> SMARD -> energy-charts)."""
    raw = cache.load(cache_dir, "entsoe/day_ahead_prices")
    merged = (
        resample_hourly(raw)["price_eur_mwh"].dropna()
        if not raw.empty and "price_eur_mwh" in raw.columns
        else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name="price_eur_mwh")
    )
    for dataset, outlet in (
        ("smard_day_ahead_prices", "SMARD"),
        ("energy_charts_prices", "energy-charts"),
    ):
        fallback = cache.load(cache_dir, dataset)
        if fallback.empty or "price_eur_mwh" not in fallback.columns:
            continue
        before = len(merged)
        merged = merged.combine_first(fallback["price_eur_mwh"].dropna())
        if len(merged) > before:
            log.info("INFO: %d price hours filled from %s", len(merged) - before, outlet)
    return merged


def shown_prices(cache_dir: Path) -> pd.Series:
    """Hourly clearing prices shown on the site (energy-charts -> SMARD -> ENTSO-E)."""
    parts = []
    for dataset in ("energy_charts_prices", "smard_day_ahead_prices", "entsoe/day_ahead_prices"):
        df = cache.load(cache_dir, dataset)
        if not df.empty and "price_eur_mwh" in df.columns:
            parts.append(resample_hourly(df)["price_eur_mwh"].dropna())
    if not parts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    p = pd.concat(parts)
    return p[~p.index.duplicated(keep="first")].sort_index()


def refresh_fallback_prices(cache_dir: Path, end: pd.Timestamp) -> None:
    """Best-effort price updates from the keyless outlets (resume from cache tail)."""
    import requests

    from pred_el_prices.pipeline.energy_charts import update_cache as update_ec_cache
    from pred_el_prices.pipeline.smard import update_cache as update_smard_cache
    from pred_el_prices.pipeline.smard import update_quarter_prices

    try:
        update_smard_cache(
            cache_dir, "smard_day_ahead_prices", pd.Timestamp("2015-01-01", tz="UTC"), end
        )
        update_quarter_prices(cache_dir, end)
    except requests.RequestException as e:
        log.warning("WARN: SMARD price refresh failed (%s)", describe_error(e))
    try:
        update_ec_cache(cache_dir, end - pd.Timedelta(days=14), end)
    except requests.RequestException as e:
        log.warning("WARN: energy-charts price refresh failed (%s)", describe_error(e))


def refresh_smard_features(cache_dir: Path, end: pd.Timestamp) -> None:
    """Best-effort top-up of the SMARD load/wind/solar caches (resume from cache tail)."""
    from pred_el_prices.pipeline.smard import update_cache as update_smard_cache

    for dataset in ("smard_load", "smard_wind_solar"):
        try:
            update_smard_cache(cache_dir, dataset, pd.Timestamp("2015-01-01", tz="UTC"), end)
        except Exception as e:  # noqa: BLE001 - insurance only: nothing may cost the run
            log.warning("WARN: SMARD %s refresh failed (%s)", dataset, describe_error(e))


def fetch_neighbour_loads(client, cache_dir: Path, end: pd.Timestamp) -> list[str]:
    """Best-effort top-up of the neighbour load forecasts (network inputs, pre-gate)."""
    import requests

    from pred_el_prices.features.dataset import NEIGHBOUR_ZONES
    from pred_el_prices.pipeline import entsoe as entsoe_pipeline

    done = []
    for zone in NEIGHBOUR_ZONES:
        if cache.last_timestamp(cache_dir, f"entsoe/{zone}/load_forecast") is None:
            log.warning("WARN: no %s load-forecast cache to top up; seed it first", zone)
            continue
        try:
            entsoe_pipeline.backfill(
                client,
                ["load_forecast"],
                pd.Timestamp("2015-01-01", tz="UTC"),
                end,
                cache_dir,
                zone=zone,
            )
        except requests.RequestException as e:
            log.warning(
                "WARN: neighbour load refresh failed at %s (%s); using cached data",
                zone,
                describe_error(e),
            )
            break
        done.append(zone)
    return done


def fetch_control_areas(client, cache_dir: Path, end: pd.Timestamp) -> list[str]:
    """Best-effort top-up of the four German control areas' TSO day-ahead forecasts."""
    import requests

    from pred_el_prices.features.tso_areas import AREA_DATASETS, CONTROL_AREAS
    from pred_el_prices.pipeline import entsoe as entsoe_pipeline

    done = []
    for area in CONTROL_AREAS:
        try:
            for dataset in AREA_DATASETS:
                seeded = cache.last_timestamp(cache_dir, f"entsoe/{area}/{dataset}") is not None
                start = (
                    pd.Timestamp("2015-01-01", tz="UTC")
                    if seeded
                    else end.normalize() - pd.Timedelta(days=AREA_SEED_DAYS)
                )
                entsoe_pipeline.backfill(client, [dataset], start, end, cache_dir, zone=area)
        except requests.RequestException as e:
            log.warning(
                "WARN: control-area refresh failed at %s (%s); using cached data",
                area,
                describe_error(e),
            )
            break
        except Exception as e:  # noqa: BLE001 - insurance only: nothing may cost the run
            log.warning("WARN: control-area refresh failed at %s (%s)", area, describe_error(e))
            continue
        done.append(area)
    return done
