"""Pure numpy/pandas feature builders for day-level neural models (no torch).

Extracted from experiments/qnn_de.py so production/nets.py never depends on
experiment scripts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pred_el_prices.features.dataset import NEIGHBOUR_ZONES
from pred_el_prices.models.lear import build_xy
from pred_el_prices.production.common import PRICE_BOUNDS, PRICE_COL, Q_COLS, QUANTILES, RES_COLS

NEIGHBOUR_COLS = [f"rl_{z.lower()}_mw" for z in NEIGHBOUR_ZONES]
# tightness=True appends these exog columns: the two percentiles are model inputs, z_de
# (last) feeds the TightPath and backtest takes it out of exog before the design.
TIGHT_COLS = ["tight_de", "tight_nb", "z_de"]

__all__ = [
    "NEIGHBOUR_COLS",
    "PRICE_BOUNDS",
    "PRICE_COL",
    "QUANTILES",
    "Q_COLS",
    "RES_COLS",
    "TIGHT_COLS",
    "day_scale",
    "days_from_frame",
    "design",
    "fuel_cost",
    "level_scale",
    "load_days",
    "stretches_from_frame",
    "trailing_tightness",
]


def load_days(
    dataset_path: str,
    train_start: str,
    exog_extra: list[str],
    neighbours: str = "rl",
    fuels: bool = True,
    tightness: bool = False,
):
    """Contiguous full UTC days: prices (n, 24), exog (n, 24, k), fuels (n, 2), day index."""
    return days_from_frame(
        pd.read_parquet(dataset_path), train_start, exog_extra, neighbours, fuels, tightness
    )


def days_from_frame(
    ds: pd.DataFrame,
    train_start: str,
    exog_extra: list[str],
    neighbours: str = "rl",
    fuels: bool = True,
    tightness: bool = False,
):
    """load_days on an in-memory dataset (the production path builds it from the caches)."""
    frame = _complete_days(ds, train_start, exog_extra, neighbours, fuels, tightness)
    days = pd.DatetimeIndex(sorted(set(frame.index.normalize())))
    gaps = (days[1:] - days[:-1]) != pd.Timedelta(days=1)
    if gaps.any():
        start = days[1:][gaps][-1]
        frame = frame[frame.index >= start]
    return _arrays(frame, [*exog_extra, *TIGHT_COLS] if tightness else exog_extra)


def stretches_from_frame(
    ds: pd.DataFrame, train_start: str, exog_extra: list[str], neighbours: str = "rl"
):
    """days_from_frame for every contiguous stretch of complete days, oldest first."""
    frame = _complete_days(ds, train_start, exog_extra, neighbours)
    days = pd.DatetimeIndex(sorted(set(frame.index.normalize())))
    if days.empty:
        return []
    starts = [days[0], *days[1:][(days[1:] - days[:-1]) != pd.Timedelta(days=1)]]
    bounds = [*starts[1:], days[-1] + pd.Timedelta(days=1)]
    return [
        _arrays(frame[(frame.index >= a) & (frame.index < b)], exog_extra)
        for a, b in zip(starts, bounds)
    ]


def _neighbour_sum(ds: pd.DataFrame, neighbours: str) -> pd.Series:
    cols = (
        NEIGHBOUR_COLS
        if neighbours == "rl"
        else [c.replace("rl_", "load_") for c in NEIGHBOUR_COLS]
    )
    # 0.6 % of neighbour hours are missing: carry the last published value forward
    return ds[cols].ffill().sum(axis=1, min_count=len(cols))


def _complete_days(ds, train_start, exog_extra, neighbours, fuels=True, tightness=False):
    """The hourly model frame, restricted to days with all 24 hours complete."""
    full = ds
    ds = ds[ds.index >= pd.Timestamp(train_start, tz="UTC")]
    frame = pd.DataFrame(index=ds.index)
    frame["price"] = ds[PRICE_COL]
    frame["load"] = ds["load_forecast_mw"]
    frame["res"] = ds[RES_COLS].sum(axis=1, min_count=len(RES_COLS))
    frame["rl_neighbours"] = _neighbour_sum(ds, neighbours)
    for c in exog_extra:
        frame[c] = ds[c].ffill()
    if tightness:
        rl_de = full["load_forecast_mw"] - full[RES_COLS].sum(axis=1, min_count=len(RES_COLS))
        de = trailing_tightness(rl_de)
        frame["tight_de"] = de["pct"].reindex(frame.index)
        frame["tight_nb"] = trailing_tightness(_neighbour_sum(full, neighbours))["pct"].reindex(
            frame.index
        )
        frame["z_de"] = de["z"].reindex(frame.index)
    if fuels:
        frame["ttf"] = ds["ttf_gas_eur_mwh"].ffill()
        frame["eua"] = ds["eua_proxy_usd"].ffill().fillna(0.0)

    frame = frame.dropna()
    sizes = frame.groupby(frame.index.normalize()).size()
    return frame[frame.index.normalize().isin(sizes[sizes == 24].index)]


def _arrays(frame: pd.DataFrame, exog_extra: list[str]):
    """(prices, exog, fuels, days, index) of a frame of whole contiguous days."""
    days = pd.DatetimeIndex(sorted(set(frame.index.normalize())))
    prices = frame["price"].to_numpy().reshape(-1, 24)
    exog_cols = ["load", "res", "rl_neighbours", *exog_extra]
    exog = np.stack([frame[c].to_numpy().reshape(-1, 24) for c in exog_cols], axis=2)
    if "ttf" in frame:
        fuels = frame[["ttf", "eua"]].to_numpy().reshape(-1, 24, 2).mean(axis=1)
    else:
        fuels = np.zeros((len(days), 0))
    return prices, exog, fuels, days, frame.index


def trailing_tightness(s: pd.Series, window_days: int = 365, min_days: int = 28) -> pd.DataFrame:
    """Each hour of `s` (hourly, UTC) against UTC days D-365..D-1 (excl. D-1 22-23 UTC)."""
    s = s.dropna().sort_index()
    idx = s.index
    values = s.to_numpy(dtype=float)
    out = np.full((len(s), 2), np.nan)
    day, two_hours = pd.Timedelta(days=1), pd.Timedelta(hours=2)
    for d in pd.DatetimeIndex(sorted(set(idx.normalize()))):
        lo, hi, start, end = idx.searchsorted([d - window_days * day, d - two_hours, d, d + day])
        if hi - lo < min_days * 24 - 2:
            continue
        window = np.sort(values[lo:hi])
        x = values[start:end]
        med, q99 = np.quantile(window, [0.5, 0.99])
        out[start:end, 0] = np.searchsorted(window, x, side="right") / len(window)
        out[start:end, 1] = (x - med) / (q99 - med)
    return pd.DataFrame(out, index=idx, columns=["pct", "z"])


def design(prices, exog, fuels, days):
    """X rows for days[7:] (fuels inserted before the 7 unscaled dummies), Y, row days."""
    x, y = build_xy(prices, exog, np.array([d.dayofweek for d in days]), gate_safe=True)
    x = np.hstack([x[:, :-7], fuels[7:], x[:, -7:]])
    return x, y, days[7:]


def fuel_cost(fuels: np.ndarray) -> np.ndarray:
    """Gas-plant marginal cost per day, EUR/MWh, floored at 20: 2 x TTF + 0.37 x EUA."""
    return np.maximum(20.0, 2.0 * fuels[:, 0] + 0.37 * fuels[:, 1])


def level_scale(prices: np.ndarray, n: int) -> np.ndarray:
    """Recent price level per day, EUR/MWh, floored at 20: median of daily means D-(n+1)..D-2."""
    daily = prices.mean(axis=1)
    out = np.empty(len(daily))
    for i in range(len(daily)):
        out[i] = np.median(daily[max(0, i - n - 1) : max(1, i - 1)])
    return np.maximum(20.0, out)


def day_scale(mode: str, prices: np.ndarray, fuels: np.ndarray) -> np.ndarray:
    """Per-day price unit for `mode`: 'none', 'fuel', 'level28', 'level7' (levelN)."""
    if mode == "none":
        return np.ones(len(prices))
    if mode == "fuel":
        return fuel_cost(fuels)
    if mode.startswith("level"):
        return level_scale(prices, int(mode[5:]))
    raise ValueError(f"unknown scale {mode!r}")
