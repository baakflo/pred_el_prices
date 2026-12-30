"""Build the hourly benchmark feature/target table from the local caches.

Leakage rules (auction gate 12:00 CET on D-1):
- TSO day-ahead forecasts (load, wind, solar) for delivery day D are the
  pre-auction weather proxies — used as-is, per the EPF benchmark convention.
- Fuel/carbon settlements of day D-2 are the freshest surely-known prices at
  the gate, so daily series are shifted by 2 days before forward-filling.
- Actuals (load, generation) stay out of this table entirely.

ENTSO-E is the primary source (15-min native, resampled to hourly means);
SMARD (hourly) patches the ENTSO-E gaps — chiefly the Sep-Dec 2018 zone-split
teething and two 2022 outage days — and energy-charts patches the price
target when both miss a day (first seen 2026-09-07). A TSO forecast hour both
outlets miss because a German control area never submitted (2026-10-24) is
rebuilt from the areas that did (features/tso_areas.py). The target index is
defined by the price series. Fuel columns keep NaN before their sources begin (TTF 2017-10,
EUA proxy 2021-10); models must handle or drop those spans.
"""

import json
from pathlib import Path

import pandas as pd

from pred_el_prices.features.tso_areas import fill_de_forecast
from pred_el_prices.pipeline import cache
from pred_el_prices.pipeline.cache import atomic_to_parquet, atomic_write_text
from pred_el_prices.pipeline.entsoe import resample_hourly

# output column -> (entsoe dataset, entsoe column, smard dataset, smard column)
FORECAST_SOURCES = {
    "load_forecast_mw": (
        "entsoe/load_forecast",
        "Forecasted Load",
        "smard_load",
        "load_forecast_mw",
    ),
    "wind_onshore_forecast_mw": (
        "entsoe/wind_solar_forecast",
        "Wind Onshore",
        "smard_wind_solar",
        "wind_onshore_forecast_mw",
    ),
    "wind_offshore_forecast_mw": (
        "entsoe/wind_solar_forecast",
        "Wind Offshore",
        "smard_wind_solar",
        "wind_offshore_forecast_mw",
    ),
    "solar_forecast_mw": (
        "entsoe/wind_solar_forecast",
        "Solar",
        "smard_wind_solar",
        "solar_forecast_mw",
    ),
}

# Neighbouring bidding zones (entsoe-py codes, cached by `fetch-entsoe --zones`).
# Their day-ahead residual load follows the same TSO-forecast convention as DE's.
NEIGHBOUR_ZONES = ["FR", "NL", "BE", "AT", "PL", "CZ", "CH", "DK_1", "DK_2"]

FUEL_COLUMNS = ["ttf_gas_eur_mwh", "api2_coal_usd_t", "eua_proxy_usd"]
FUEL_SETTLEMENT_LAG_DAYS = 2


def build_dataset(cache_root: Path) -> tuple[pd.DataFrame, dict]:
    """Hourly UTC table: target price + leakage-safe features, plus a build summary."""
    raw_prices = cache.load(cache_root, "entsoe/day_ahead_prices")
    prices = (
        resample_hourly(raw_prices)["price_eur_mwh"].dropna()
        if not raw_prices.empty and "price_eur_mwh" in raw_prices.columns
        else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name="price_eur_mwh")
    )
    # The target gets the same fallback ladder as the site prices: all three
    # outlets publish the identical EPEX auction result at the same moment,
    # so patching costs no leakage. SMARD alone carried the 2026-08-30
    # platform outage; on 2026-09-07 SMARD skipped the day's ingestion too
    # and energy-charts was the only outlet still extending the history.
    price_patches: dict[str, int] = {}
    for ds, key in (
        ("smard_day_ahead_prices", "price_hours_from_smard"),
        ("energy_charts_prices", "price_hours_from_energy_charts"),
    ):
        fallback = cache.load(cache_root, ds)
        price_patches[key] = 0
        if not fallback.empty and "price_eur_mwh" in fallback.columns:
            merged = prices.combine_first(fallback["price_eur_mwh"].dropna())
            price_patches[key] = len(merged) - len(prices)
            prices = merged
    index = prices.index
    out = pd.DataFrame({"price_eur_mwh": prices})
    summary: dict = {
        "rows": len(out),
        "first": str(index.min()),
        "last": str(index.max()),
        **price_patches,
    }

    patches: dict = {}
    for col, (e_ds, e_col, s_ds, s_col) in FORECAST_SOURCES.items():
        e_df = cache.load(cache_root, e_ds)
        primary = (
            resample_hourly(e_df[[e_col]])[e_col].reindex(index)
            if not e_df.empty and e_col in e_df.columns
            else pd.Series(float("nan"), index=index, dtype=float)
        )
        s_df = cache.load(cache_root, s_ds)
        fallback = (
            s_df[s_col].reindex(index)
            if not s_df.empty and s_col in s_df.columns
            else pd.Series(float("nan"), index=index, dtype=float)
        )
        gaps = primary.isna() & fallback.notna()
        merged = primary.where(~gaps, fallback)
        # last rung: a TSO that never submitted (2026-10-24, TransnetBW) leaves the
        # aggregate NaN on both outlets; rebuild it from the control areas that did
        merged, area_info = fill_de_forecast(cache_root, col, merged)
        merged = merged.reindex(index)
        out[col] = merged
        patches[col] = {
            "patched_from_smard": int(gaps.sum()),
            "filled_from_areas": int(area_info["filled"]),
            "still_missing": int(merged.isna().sum()),
        }
        if area_info["missing_sets"]:
            patches[col]["areas_missing"] = area_info["missing_sets"]
        if area_info["capped"]:
            patches[col]["area_fill_capped"] = int(area_info["capped"])
    summary["forecast_patches"] = patches

    out["residual_load_forecast_mw"] = (
        out["load_forecast_mw"]
        - out["wind_onshore_forecast_mw"]
        - out["wind_offshore_forecast_mw"]
        - out["solar_forecast_mw"]
    )

    for zone in NEIGHBOUR_ZONES:
        load = cache.load(cache_root, f"entsoe/{zone}/load_forecast")
        res = cache.load(cache_root, f"entsoe/{zone}/wind_solar_forecast")
        if load.empty:
            continue
        load_mw = resample_hourly(load[["Forecasted Load"]])["Forecasted Load"]
        # a zone without wind/solar reporting has none to subtract; an hour
        # missing from the reported forecast stays NaN
        res_mw = (
            resample_hourly(res).sum(axis=1, min_count=1).reindex(load_mw.index)
            if not res.empty
            else 0.0
        )
        out[f"rl_{zone.lower()}_mw"] = (load_mw - res_mw).reindex(index)
        # load alone is published pre-gate (EU 543/2013 art. 6.1(b)); wind/solar
        # forecasts only at 18:00 D-1, so production can use this, not the RL
        out[f"load_{zone.lower()}_mw"] = load_mw.reindex(index)

    if (cache_root / "outages" / "DE_LU" / "latest").exists():
        # registered approximation of pre-gate unavailability; validation on
        # 2025-11..2026-01 found it ~2 GW high (late REMIT reporting), so any
        # model gain from these columns is an optimistic upper bound
        from pred_el_prices.features.outages import outage_features

        out = out.join(outage_features(cache_root, index))

    fuels = cache.load(cache_root, "fuels_daily")
    if not fuels.empty:
        lagged = fuels.copy()
        lagged.index = lagged.index + pd.Timedelta(days=FUEL_SETTLEMENT_LAG_DAYS)
        for col in FUEL_COLUMNS:
            if col in lagged.columns:
                # per column: a ragged settlement row (one ticker NaN, e.g. EUA missing
                # from yfinance's newest row) carries that column's last value forward
                # instead of a NaN; NaN stays only before the source begins
                out[col] = lagged[col].ffill().reindex(index, method="ffill")
        summary["fuel_lag_days"] = FUEL_SETTLEMENT_LAG_DAYS

    summary["columns"] = list(out.columns)
    summary["complete_rows"] = int(out.notna().all(axis=1).sum())
    return out, summary


def write_dataset(cache_root: Path, out_path: Path) -> dict:
    df, summary = build_dataset(cache_root)
    atomic_to_parquet(df, out_path)
    atomic_write_text(out_path.with_suffix(".json"), json.dumps(summary, indent=2))
    return summary
