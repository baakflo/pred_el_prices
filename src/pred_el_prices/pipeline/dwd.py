"""Daily archiver for DWD ICON-EU-EPS ensemble forecasts over Germany.

DWD's open-data server keeps only ~24 h of files, so this must run every day;
a missed day is unrecoverable. The 00 UTC run is the freshest ensemble
reliably published before the 12:00 CET day-ahead auction on D-1. Each run's
~1.4 GB of GRIB is distilled to per-member means over 1-degree cells covering
Germany (~2 MB Parquet/day), keeping enough spatial structure to
capacity-weight wind/solar regions later.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from pred_el_prices.pipeline.cache import atomic_to_parquet

# DWD's "v1" open-data layout (the only one served since 2026-12-04, when the
# old /weather/nwp/<model>/grib/<HH>/<var>/*.grib2.bz2 tree was removed):
#   <BASE>/<model>/p/<VAR>/r/<run>/[e/<member>/]s/PT<hhh>H<mm>M.grib2
# Files are uncompressed GRIB2 on the model's native (unstructured) grid, one
# message per file - so one file per ensemble member and step.
BASE_URL = "https://opendata.dwd.de/weather/nwp/v1/m"

# Wind (10 m; no hub-height wind in the EPS products), direct+diffuse solar
# radiation, and 2 m temperature.
VARIABLES = ["u_10m", "v_10m", "aswdir_s", "aswdifd_s", "t_2m"]

# Perturbed members 1..40; member i lands in row i-1 (the pre-v1 multi-message
# files were read in the same order, so the archive's `member` is unchanged).
MEMBERS = range(1, 41)

# One file per member and step is ~5600 small requests per run instead of 140.
DOWNLOAD_WORKERS = 8

# Steps +21h..+48h from the 00Z run of D-1 cover the delivery day D fully in
# UTC and in CET/CEST.
STEPS = range(21, 49)

# 1-degree cells covering Germany; cells are labeled by their lower-left
# corner. The box overlaps neighbours slightly - downstream weighting decides
# what counts.
LAT_MIN, LAT_MAX = 47.0, 56.0
LON_MIN, LON_MAX = 5.0, 16.0


def run_token(run_date: date, run_hour: int = 0) -> str:
    """Run directory name, e.g. 2026-12-07T00%3A00 (the colon is URL-encoded)."""
    return f"{run_date:%Y-%m-%d}T{run_hour:02d}%3A00"


def lead_token(hours: int, minutes: int = 0) -> str:
    """File stem for a lead time, e.g. PT021H00M."""
    return f"PT{hours:03d}H{minutes:02d}M"


def single_level_url(run_date: date, step: int, var: str, member: int) -> str:
    return (
        f"{BASE_URL}/icon-eu-eps/p/{var.upper()}/r/{run_token(run_date)}"
        f"/e/{member:02d}/s/{lead_token(step)}.grib2"
    )


def invariant_url(run_date: date, var: str) -> str:
    # Grid coordinates are published once per member; they are all identical.
    return single_level_url(run_date, 0, var, 1)


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, max=60), reraise=True)
def _download(url: str) -> bytes:
    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    return resp.content


def _download_many(urls: list[str]) -> list[bytes]:
    """Download concurrently, results in input order; any failure raises."""
    with ThreadPoolExecutor(max_workers=DOWNLOAD_WORKERS) as pool:
        return list(pool.map(_download, urls))


_MISSING = -1.0e30


def _decode(raw_grib: bytes) -> np.ndarray:
    """Values of a single-message GRIB file, missing points as NaN."""
    # Imported here: eccodes needs the native ecCodes library, which only the
    # archive workflows install - this module is also imported (for its
    # constants and aggregation helpers) by CI and the forecast pipeline.
    import eccodes

    gid = eccodes.codes_new_from_message(raw_grib)
    try:
        eccodes.codes_set(gid, "missingValue", _MISSING)
        values = eccodes.codes_get_values(gid)
    finally:
        eccodes.codes_release(gid)
    values[values == _MISSING] = np.nan
    return values


def _as_degrees(coords: np.ndarray) -> np.ndarray:
    """DWD grid-coordinate files may encode radians; normalize to degrees."""
    return np.degrees(coords) if np.abs(coords).max() <= np.pi else coords


def aggregate_cells(
    lat: np.ndarray,
    lon: np.ndarray,
    fields: np.ndarray,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> pd.DataFrame:
    """Mean per field row over 1-degree cells within a lat/lon box.

    lat/lon: (points,) coordinates (degrees), any grid layout.
    fields: (rows, points) values on that grid - one row per ensemble member,
    model level, etc.
    Returns columns: cell_lat, cell_lon, row, value.
    """
    mask = (lat >= lat_min) & (lat < lat_max) & (lon >= lon_min) & (lon < lon_max)
    cell_lat = np.floor(lat[mask])
    cell_lon = np.floor(lon[mask])
    n_rows, n_points = fields.shape[0], int(mask.sum())
    df = pd.DataFrame(
        {
            "cell_lat": np.tile(cell_lat, n_rows),
            "cell_lon": np.tile(cell_lon, n_rows),
            "row": np.repeat(np.arange(n_rows), n_points),
            "value": fields[:, mask].ravel(),
        }
    )
    return df.groupby(["cell_lat", "cell_lon", "row"], as_index=False)["value"].mean()


def aggregate_members(lat: np.ndarray, lon: np.ndarray, fields: np.ndarray) -> pd.DataFrame:
    """Mean per ensemble member over 1-degree cells covering Germany.

    lat/lon: (points,) coordinates of the icosahedral grid cells (degrees).
    fields: (members, points) values on that grid.
    Returns columns: cell_lat, cell_lon, member, value.
    """
    df = aggregate_cells(lat, lon, fields, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
    return df.rename(columns={"row": "member"})


def archive_run(run_date: date, archive_dir: Path) -> Path:
    """Download and aggregate one 00Z ICON-EU-EPS run. Idempotent."""
    out = (
        archive_dir / "icon-eu-eps" / f"{run_date:%Y}" / f"icon-eu-eps_{run_date:%Y%m%d}00.parquet"
    )
    if out.exists():
        print(f"already archived: {out}")
        return out

    run_time = datetime(run_date.year, run_date.month, run_date.day, tzinfo=UTC)
    frames = []
    lat = _as_degrees(_decode(_download(invariant_url(run_date, "clat"))))
    lon = _as_degrees(_decode(_download(invariant_url(run_date, "clon"))))
    # Only the Germany box is aggregated; dropping the rest of Europe up front
    # keeps the per-step member stack small.
    box = (lat >= LAT_MIN) & (lat < LAT_MAX) & (lon >= LON_MIN) & (lon < LON_MAX)
    # float32 throughout, as the archive has always stored it (GRIB precision).
    lat, lon = lat[box].astype(np.float32), lon[box].astype(np.float32)
    for var in VARIABLES:
        for step in STEPS:
            urls = [single_level_url(run_date, step, var, m) for m in MEMBERS]
            fields = np.stack(
                [_decode(raw)[box].astype(np.float32) for raw in _download_many(urls)]
            )
            df = aggregate_members(lat, lon, fields)
            df["variable"] = var
            df["valid_time"] = run_time + timedelta(hours=step)
            frames.append(df)
        print(f"{var}: {len(STEPS)} steps done", flush=True)

    result = pd.concat(frames, ignore_index=True)
    result["run_time"] = run_time
    atomic_to_parquet(result, out, index=False)
    print(f"archived {len(result)} rows -> {out}")
    return out
