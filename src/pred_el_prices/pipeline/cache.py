"""Local Parquet cache for time-series datasets.

Layout: <root>/<dataset>/<year>.parquet, one wide DataFrame per file with a
UTC DatetimeIndex. Writes are idempotent atomic upserts: new non-null values
win on overlapping timestamps without clobbering existing values with NaN, and
columns are unioned (missing values become NaN).
"""

import os
import tempfile
from pathlib import Path

import pandas as pd


def atomic_to_parquet(df: pd.DataFrame, path: Path, **kwargs) -> None:
    """Write a Parquet file via a sibling temp file + atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        df.to_parquet(tmp, **kwargs)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Write a text file via a sibling temp file + atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _dataset_dir(root: Path, dataset: str) -> Path:
    return root / dataset


def _to_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.tz is None:
        raise ValueError("cache requires a tz-aware DatetimeIndex")
    df = df.copy()
    df.index = df.index.tz_convert("UTC")
    df.index.name = "time_utc"
    return df.sort_index()


def upsert(root: Path, dataset: str, df: pd.DataFrame) -> None:
    """Merge rows into the per-year files; new non-NaN values win on overlap."""
    if df.empty:
        return
    df = _to_utc_index(df)
    out_dir = _dataset_dir(root, dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    for year, chunk in df.groupby(df.index.year):
        chunk = chunk[~chunk.index.duplicated(keep="last")].sort_index()
        path = out_dir / f"{year}.parquet"
        if path.exists():
            existing = pd.read_parquet(path)
            cols = list(dict.fromkeys([*existing.columns, *chunk.columns]))
            chunk = chunk.combine_first(existing).reindex(columns=cols).sort_index()
        atomic_to_parquet(chunk, path)


def _select_year_files(
    files: list[Path], start: pd.Timestamp | None, end: pd.Timestamp | None
) -> list[Path]:
    start_year = start.tz_convert("UTC").year if start is not None else None
    end_year = None
    if end is not None:
        end_utc = end.tz_convert("UTC")
        # end is exclusive: 2025-01-01T00:00 needs at most 2024
        end_year = (end_utc - pd.Timedelta(nanoseconds=1)).year
    selected = []
    for f in files:
        if f.stem.isdigit() and len(f.stem) == 4:
            y = int(f.stem)
            if start_year is not None and y < start_year:
                continue
            if end_year is not None and y > end_year:
                continue
        selected.append(f)
    return selected


def load(
    root: Path,
    dataset: str,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Concatenate all cached years of a dataset, optionally sliced to [start, end)."""
    files = sorted(_dataset_dir(root, dataset).glob("*.parquet"))
    files = _select_year_files(files, start, end)
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files]).sort_index()
    if start is not None:
        df = df[df.index >= start.tz_convert("UTC")]
    if end is not None:
        df = df[df.index < end.tz_convert("UTC")]
    return df


def last_timestamp(root: Path, dataset: str) -> pd.Timestamp | None:
    """Latest cached timestamp, or None if the dataset has no cache yet."""
    files = sorted(_dataset_dir(root, dataset).glob("*.parquet"))
    if not files:
        return None
    ts = pd.read_parquet(files[-1]).index.max()
    return None if pd.isna(ts) else ts
