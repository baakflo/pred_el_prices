"""Raw covariate series for `data_ft.py build-cov` (project env): calendar flags,
gate-safe fuel settlements, ENTSO-E actuals. The gate rule per row (what the horizon may
use) lives in cov_rows.ROWS."""

from pathlib import Path

import pandas as pd

from pred_el_prices.features.holidays import holiday_share
from pred_el_prices.pipeline import cache
from pred_el_prices.pipeline.entsoe import resample_hourly

FUEL_LAG_DAYS = 2  # = features.dataset.FUEL_SETTLEMENT_LAG_DAYS
FUELS = {"ttf": "ttf_gas_eur_mwh", "eua": "eua_proxy_usd", "api2": "api2_coal_usd_t"}
ACT_COLS = {
    "act_wind_on": ["Wind Onshore / Actual Aggregated"],
    "act_wind_off": ["Wind Offshore / Actual Aggregated"],
    "act_solar": ["Solar / Actual Aggregated"],
    "act_lignite": ["Fossil Brown coal/Lignite / Actual Aggregated"],
    "act_hard_coal": ["Fossil Hard coal / Actual Aggregated"],
    "act_gas": ["Fossil Gas / Actual Aggregated"],
    "act_biomass": ["Biomass / Actual Aggregated"],
    "act_hydro": [
        "Hydro Run-of-river and poundage / Actual Aggregated",
        "Hydro Water Reservoir / Actual Aggregated",
    ],
}
PUMPED = ("Hydro Pumped Storage / Actual Aggregated", "Hydro Pumped Storage / Actual Consumption")


def calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Berlin-local day flags. Bridge day: a working day (Mon-Fri, no federal holiday)
    squeezed between a federal holiday and a weekend (Mon before a Tue holiday, Fri
    after a Thu holiday, generally prev=holiday & next=weekend or prev=weekend &
    next=holiday). DE national calendar = holiday_share == 1."""
    local = idx.tz_convert("Europe/Berlin")
    days = pd.DatetimeIndex(sorted(set(local.date)))
    span = pd.date_range(days[0] - pd.Timedelta(days=1), days[-1] + pd.Timedelta(days=1))
    noon = span.tz_localize("Europe/Berlin") + pd.Timedelta(hours=12)
    fed = pd.Series(holiday_share(noon, 0).to_numpy() >= 1.0, index=span.date)
    wkend = pd.Series(span.dayofweek >= 5, index=span.date)
    off = fed | wkend
    work = ~off
    prev_off, next_off = off.shift(1, fill_value=False), off.shift(-1, fill_value=False)
    prev_fed, next_fed = fed.shift(1, fill_value=False), fed.shift(-1, fill_value=False)
    prev_we, next_we = wkend.shift(1, fill_value=False), wkend.shift(-1, fill_value=False)
    bridge = work & prev_off & next_off & ((prev_fed & next_we) | (prev_we & next_fed))
    d = pd.Index(local.date)
    dow = local.dayofweek
    return pd.DataFrame(
        {
            "dow_sat": (dow == 5).astype(float),
            "dow_sun": (dow == 6).astype(float),
            "dow_mon": (dow == 0).astype(float),
            "bridge": bridge.reindex(d).to_numpy().astype(float),
            "hol_fed": fed.reindex(d).to_numpy().astype(float),
        },
        index=idx,
    )


def gate_safe_fuels(cache_dir: Path, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Last non-NaN, non-zero settlement <= D-2 (NaN and zero rows dropped before the
    lagged forward fill); fuel_stale_<f>_d = age of the settlement in use, in days."""
    raw = cache.load(cache_dir, "fuels_daily")
    out = pd.DataFrame(index=idx)
    for name, col in FUELS.items():
        s = raw[col].dropna()
        s = s[s != 0]
        stamp = pd.Series(s.index, index=s.index)
        s.index = s.index + pd.Timedelta(days=FUEL_LAG_DAYS)
        stamp.index = s.index
        out[name] = s.reindex(idx, method="ffill")
        age = idx - pd.DatetimeIndex(stamp.reindex(idx, method="ffill").to_numpy(), tz="UTC")
        out[f"fuel_stale_{name}_d"] = age.total_seconds() / 86400.0
    return out


def actuals(cache_dir: Path, idx: pd.DatetimeIndex) -> pd.DataFrame:
    out = pd.DataFrame(index=idx)
    load = cache.load(cache_dir, "entsoe/load_actual")
    if not load.empty:
        out["act_load"] = resample_hourly(load[["Actual Load"]])["Actual Load"].reindex(idx)
    gen = cache.load(cache_dir, "entsoe/generation")
    if gen.empty:
        return out
    gen = resample_hourly(gen)
    for name, cols in ACT_COLS.items():
        have = [c for c in cols if c in gen.columns]
        if have:
            out[name] = gen[have].sum(axis=1, min_count=len(have)).reindex(idx)
    if all(c in gen.columns for c in PUMPED):
        out["act_pumped_net"] = (gen[PUMPED[0]] - gen[PUMPED[1]]).reindex(idx)
    return out
