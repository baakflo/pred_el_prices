"""Daily snapshot of ENTSO-E day-ahead forecasts, as first published.

The Transparency Platform serves only the latest submitted version of a
forecast series; TSOs occasionally resubmit, so the first-published
vintage is unrecoverable later. The wind/solar day-ahead forecast is only
published at 18:00 CET/CEST D-1 (EEV Par. 3) - six hours AFTER the gate -
so this is an evening capture of the vintage the backtests use, not a
pre-gate snapshot (nothing pre-gate exists publicly; see the 2026-08-15
plan addendum). The snapshot is written only once every expected column
covers the whole delivery day, and the first complete snapshot per
delivery day wins; `fetched_at` records the capture time. "Complete" is
checked per column: at ~18:30 local the series sometimes arrive one by one
(2026-10-24 and 11-13 were frozen with Wind Offshore only, which then
blocked the later retry slots).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient

from pred_el_prices.pipeline.cache import atomic_to_parquet
from pred_el_prices.pipeline.entsoe import fetch

SNAPSHOT_DATASETS = ("load_forecast", "wind_solar_forecast")
EXPECTED_COLUMNS = {
    "load_forecast": ("Forecasted Load",),
    "wind_solar_forecast": ("Solar", "Wind Offshore", "Wind Onshore"),
}


def _missing(df: pd.DataFrame, dataset: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Why `df` is not yet a complete delivery day for `dataset` ('' if it is)."""
    if df.empty:
        return "not published"
    absent = [c for c in EXPECTED_COLUMNS[dataset] if c not in df.columns]
    if absent:
        return f"no {', '.join(absent)}"
    # Last stamp within the final hour: holds for hourly and 15-min series.
    if df.index.min() > start or df.index.max() < end - pd.Timedelta(hours=1):
        return f"covers only {df.index.min()}..{df.index.max()}"
    gaps = [c for c in EXPECTED_COLUMNS[dataset] if df[c].isna().any()]
    if gaps:
        return f"gaps in {', '.join(gaps)}"
    return ""


def archive_snapshot(
    archive_dir: Path, client: EntsoePandasClient, now: datetime | None = None
) -> Path | None:
    """Snapshot tomorrow's (Europe/Berlin) forecasts; None if done or not yet published."""
    now = now or datetime.now(UTC)
    # DateOffset, not Timedelta: calendar days, so DST days are 23/25 h long
    # (Timedelta cut the last hour off the 2026-10-25 snapshot).
    delivery = pd.Timestamp(now).tz_convert("Europe/Berlin").normalize() + pd.DateOffset(days=1)
    dest = (
        archive_dir / f"entsoe-forecasts/{delivery:%Y}/entsoe-forecasts_{delivery:%Y%m%d}.parquet"
    )
    if dest.exists():
        return None

    start = delivery.tz_convert("UTC")
    end = (delivery + pd.DateOffset(days=1)).tz_convert("UTC")
    parts = []
    for dataset in SNAPSHOT_DATASETS:
        df = fetch(client, dataset, start, end)
        why = _missing(df, dataset, start, end)
        if why:
            print(f"{dataset} for {delivery:%Y-%m-%d} incomplete ({why}); skipping snapshot")
            return None
        parts.append(df.add_prefix(f"{dataset} / "))
    snapshot = pd.concat(parts, axis=1)
    snapshot["fetched_at"] = pd.Timestamp(now)
    atomic_to_parquet(snapshot, dest)
    return dest
