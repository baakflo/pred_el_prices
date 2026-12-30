"""Daily archiver for ICON-D2 and ICON-EU deterministic NWP runs (DWD open data).

Alongside the ICON-EU-EPS ensemble (dwd.py), these two higher-resolution
deterministic runs add: wind near hub height (there is no clean "100 m wind"
product on either model - both resolve the boundary layer with several thin
levels instead, so the two lowest model levels above the 10 m diagnostic
level are archived, with their approximate AGL height recorded per row -
see WIND_LEVELS), direct+diffuse solar radiation, 2 m temperature and total
cloud cover. Same ~24 h DWD retention as the EPS archiver: a missed day is
unrecoverable.

Both models publish every 3 h; only the 00Z and 03Z runs are archived here
(the 00Z run is the EPS-equivalent primary; 03Z is a fresher same-morning
backup). ICON-D2 (~2.2 km, German domain) is fully hourly out to +48 h on
both runs. ICON-EU (~7 km, European domain) is hourly to +48 h on the 00Z
run, but its off-hour runs (03/09/15/21Z) coarsen to 6-hourly past +30 h
(missing +33/+39/+45) - STEPS below reflects that by using +48 (the nearest
available step) instead of the nominal +45, so ICON-EU 03Z still covers the
full delivery-day window, just with 3 h of extra look-ahead at the top.

Radiation (aswdir_s, aswdifd_s) is stored as published: ICON's value at step t
is the mean flux since run start (W/m2), not an instantaneous one. Hourly flux
for hour (t-1, t] is t * value(t) - (t-1) * value(t-1); the 03Z ICON-EU steps
past +30 h are 6-hourly, so use their actual spacing there. ICON-D2's
radiation is published every 15 minutes (+0/15/30/45 min past each hour, one
file each); every one is archived with its own valid_time.

Since DWD's 2026-12-04 switch to the "v1" open-data layout (see dwd.py) both
models are served on their native unstructured grid only - the
regular-lat-lon files are gone - so lat/lon come from each run's CLAT/CLON
files, as for the EPS. Cell means from 2026-12-07 on are therefore averages
over native grid points rather than over DWD's lat-lon interpolation; the
difference at 1-degree cells is small but not zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from pred_el_prices.pipeline.cache import atomic_to_parquet
from pred_el_prices.pipeline.dwd import (
    BASE_URL,
    LAT_MAX,
    LAT_MIN,
    LON_MAX,
    LON_MIN,
    _as_degrees,
    _decode,
    _download,
    _download_many,
    aggregate_cells,
    lead_token,
    run_token,
)

# Neighbour-country box for ICON-EU - a superset of the Germany box above, so
# one aggregation pass over it yields both: 1-degree cells share the same
# floor() edges regardless of which box they were computed from.
EU_LAT_MIN, EU_LAT_MAX = 45.0, 57.0
EU_LON_MIN, EU_LON_MAX = 2.0, 20.0

SINGLE_LEVEL_VARS = ["u_10m", "v_10m", "aswdir_s", "aswdifd_s", "t_2m", "clct"]

# +21h..+48h from 00Z covers the delivery day D fully (as in dwd.py); 03Z is
# the same window shifted 3h earlier, except ICON-EU's off-hour coarsening
# (see module docstring) which is why its 03Z list is hand-built.
STEPS = {
    ("icon-d2", 0): list(range(21, 49)),
    ("icon-d2", 3): list(range(18, 46)),
    ("icon-eu", 0): list(range(21, 49)),
    ("icon-eu", 3): list(range(18, 31)) + [36, 42, 48],
}


RADIATION_VARS = {"aswdir_s", "aswdifd_s"}

# Both models end at +48 h; there is no quarter-hour file past the last hour.
LAST_LEAD_H = 48


@dataclass(frozen=True)
class ModelSpec:
    bbox: tuple[float, float, float, float]  # lat_min, lat_max, lon_min, lon_max
    # Lowest model levels above the 10 m diagnostic level -> approx AGL
    # metres (mean over the domain, from HHL/HSURF; terrain-following, so it
    # varies a little by cell, but not enough to matter for this feature).
    wind_levels: dict[int, int]
    # ICON-D2 publishes radiation every 15 minutes, ICON-EU hourly.
    quarter_hourly_radiation: bool = False


MODELS = {
    "icon-d2": ModelSpec(
        bbox=(LAT_MIN, LAT_MAX, LON_MIN, LON_MAX),
        wind_levels={64: 37, 63: 76},
        quarter_hourly_radiation=True,
    ),
    "icon-eu": ModelSpec(
        bbox=(EU_LAT_MIN, EU_LAT_MAX, EU_LON_MIN, EU_LON_MAX),
        wind_levels={73: 41, 72: 93},
    ),
}


def single_level_url(
    model: str, run_date: date, run_hour: int, step: int, var: str, minute: int = 0
) -> str:
    return (
        f"{BASE_URL}/{model}/p/{var.upper()}/r/{run_token(run_date, run_hour)}"
        f"/s/{lead_token(step, minute)}.grib2"
    )


def model_level_url(
    model: str, run_date: date, run_hour: int, step: int, var: str, level: int
) -> str:
    # lvt1/150 = GRIB2 "generalized vertical height coordinate": model levels
    # (lvt1/100 next to it holds the pressure-level product).
    return (
        f"{BASE_URL}/{model}/p/{var.upper()}/lvt1/150/lv1/{level}"
        f"/r/{run_token(run_date, run_hour)}/s/{lead_token(step)}.grib2"
    )


def _lead_minutes(spec: ModelSpec, var: str, step: int) -> tuple[int, ...]:
    if spec.quarter_hourly_radiation and var in RADIATION_VARS and step < LAST_LEAD_H:
        return (0, 15, 30, 45)
    return (0,)


def _aggregate_field(lat: np.ndarray, lon: np.ndarray, values: np.ndarray, bbox) -> pd.DataFrame:
    df = aggregate_cells(lat, lon, values[np.newaxis, :], *bbox)
    return df.drop(columns="row")


def _read_grid(model: str, run_date: date, run_hour: int) -> tuple[np.ndarray, np.ndarray]:
    """Cell-centre lat/lon (degrees) of the model's native grid, from the run itself."""
    lat = _decode(_download(single_level_url(model, run_date, run_hour, 0, "clat")))
    lon = _decode(_download(single_level_url(model, run_date, run_hour, 0, "clon")))
    return _as_degrees(lat), _as_degrees(lon)


def archive_run(model: str, run_date: date, run_hour: int, archive_dir: Path) -> Path:
    """Download and aggregate one ICON-D2/ICON-EU deterministic run. Idempotent."""
    spec = MODELS[model]
    out = (
        archive_dir / model / f"{run_date:%Y}" / f"{model}_{run_date:%Y%m%d}{run_hour:02d}.parquet"
    )
    if out.exists():
        print(f"already archived: {out}")
        return out

    steps = STEPS[(model, run_hour)]
    run_time = datetime(run_date.year, run_date.month, run_date.day, run_hour, tzinfo=UTC)
    frames = []
    lat, lon = _read_grid(model, run_date, run_hour)
    lat_min, lat_max, lon_min, lon_max = spec.bbox
    # Drop everything outside the box once, instead of per field.
    box = (lat >= lat_min) & (lat < lat_max) & (lon >= lon_min) & (lon < lon_max)
    lat, lon = lat[box], lon[box]

    def collect(urls: list[str], leads: list[timedelta], var, level, height_m) -> None:
        for lead, raw in zip(leads, _download_many(urls), strict=True):
            df = _aggregate_field(lat, lon, _decode(raw)[box], spec.bbox)
            df["variable"] = var
            df["level"] = level
            df["height_m"] = height_m
            df["valid_time"] = run_time + lead
            frames.append(df)

    for var in SINGLE_LEVEL_VARS:
        urls, leads = [], []
        for step in steps:
            for minute in _lead_minutes(spec, var, step):
                urls.append(single_level_url(model, run_date, run_hour, step, var, minute))
                leads.append(timedelta(hours=step, minutes=minute))
        collect(urls, leads, var, np.nan, np.nan)
        print(f"{var}: {len(steps)} steps done", flush=True)

    for level, height_m in spec.wind_levels.items():
        for var in ("u", "v"):
            urls = [model_level_url(model, run_date, run_hour, s, var, level) for s in steps]
            collect(urls, [timedelta(hours=s) for s in steps], var, level, height_m)
            print(f"{var}@level {level} (~{height_m} m): {len(steps)} steps done", flush=True)

    result = pd.concat(frames, ignore_index=True)
    result["run_time"] = run_time
    for col in ("value", "level", "height_m"):
        result[col] = result[col].astype("float32")
    atomic_to_parquet(result, out, index=False)
    print(f"archived {len(result)} rows -> {out}")
    return out


def archive_today(archive_dir: Path, run_date: date, runs: tuple[int, ...] = (0, 3)) -> list[Path]:
    """Archive every (model, run) combination not yet archived; skip-and-log failures.

    A run that isn't fully published yet on DWD's server (e.g. this slot ran
    before the 03Z run finished) must not block the other combinations - the
    workflow retries at its next slot regardless.
    """
    written = []
    for run_hour in runs:
        for model in MODELS:
            try:
                written.append(archive_run(model, run_date, run_hour, archive_dir))
            except Exception as e:  # noqa: BLE001 - genuinely any failure must not block siblings
                print(f"SKIP {model} {run_hour:02d}Z {run_date}: {e}", flush=True)
    return written
