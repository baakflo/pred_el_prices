"""Offset network on stored t0 zero-shot forecasts (`t0-offset`), rolling refits.

No fuel prices anywhere. Per delivery day the unit is u = max(1, mean over the 24 hours
of t0's q10-q90 width / 2.563) EUR/MWh. The network (models.offset) learns the residual
(price - t0 median) / u as a shift plus a bounded factor on t0's own band.

Inputs (models.lear.build_xy, gate-safe lags): the residual of days D-1, D-2, D-3, D-7
(D-1 without UTC hours 22-23), and with lags 0, 1, 7: load, wind + solar, neighbour
load, the two tightness percentiles, t0's median and t0's q10-q90 width in units of u;
weekday dummies. Refit protocol as qnn-de: a refit for the period from S trains on days
up to S-2.

Artifacts: quantiles.parquet (q01..q99 + actual), t0_quantiles.parquet (t0 alone on the
same hours and grid), forecast.parquet, metrics.json.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pred_el_prices.experiments.qnn_de import (
    PRICE_BOUNDS,
    PRICE_COL,
    Q_COLS,
    REFIT_FREQ,
    load_days,
    probabilistic_metrics,
)
from pred_el_prices.models.lear import build_xy
from pred_el_prices.models.offset import OffsetConfig, fit_predict

Z90 = 2.563  # q10-q90 width of a standard normal
I10, I50, I90 = 9, 49, 89


def t0_arrays(t0: pd.DataFrame, hours: pd.DatetimeIndex) -> np.ndarray:
    """t0's 21 levels on the 99-level grid for `hours` (whole days): (n_days, 24, 99),
    NaN where t0 has no forecast."""
    from pred_el_prices.production.mix import t0_on_grid

    t0 = t0[~t0.index.duplicated(keep="last")]
    grid = t0_on_grid(t0).reindex(hours)
    return grid.to_numpy(dtype=float).reshape(-1, 24, len(Q_COLS))


def unit(t0q: np.ndarray) -> np.ndarray:
    """Per-day unit u, EUR/MWh, floored at 1: the day's mean q10-q90 width / Z90."""
    return np.maximum(1.0, (t0q[:, :, I90] - t0q[:, :, I10]).mean(axis=1) / Z90)


def design(prices, exog, t0q, days):
    """Rows for days[7:]: X, residual Y (n, 24), band (n, 24, 99), TightPath z, the tight
    percentile, t0 median and unit per row, and the mask of rows without NaN.

    `exog` (n, 24, 6): load, res, neighbours, tight_de, tight_nb, z_de (load_days with
    tightness=True)."""
    anchor, u = t0q[:, :, I50], unit(t0q)
    resid = (prices - anchor) / u[:, None]
    width = (t0q[:, :, I90] - t0q[:, :, I10]) / u[:, None]
    body = np.concatenate([exog[:, :, :5], anchor[:, :, None], width[:, :, None]], axis=2)
    x, y = build_xy(resid, body, np.array([d.dayofweek for d in days]), gate_safe=True)
    band = ((t0q - anchor[:, :, None]) / u[:, None, None])[7:]
    ok = (
        np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1) & np.isfinite(band).all(axis=(1, 2))
    )
    return x, y, band, exog[7:, :, 5], exog[7:, :, 3], anchor[7:], u[7:], ok


def to_eur(out: np.ndarray, anchor: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Residual percentiles (n, 24, 99) -> EUR/MWh, clipped to the market limits."""
    return np.clip(anchor[:, :, None] + u[:, None, None] * out, *PRICE_BOUNDS)


def _refit(x, y, band, z, w, row_days, ok, start, end, config, seed, window_days):
    last_train = start - pd.Timedelta(days=2)
    train = ok & (row_days <= last_train)
    if window_days is not None:
        train &= row_days > last_train - pd.Timedelta(days=window_days)
    test = ok & (row_days >= start) & (row_days < end)
    if not test.any():
        return start, None
    import torch

    torch.set_num_threads(1)
    return start, fit_predict(
        x[train], y[train], band[train], x[test], band[test], 7, config, seed,
        z_train=z[train], z_pred=z[test], w_train=None if w is None else w[train],
    )  # fmt: skip


def backtest(
    dataset_path, t0_path, train_start, config, first_fit, test_end, refit, window_days,
    n_seeds, n_jobs, neighbours="load", tight_weight=1.0, first_seed=0, verbose=10,
):  # fmt: skip
    """(offset percentiles, t0 percentiles), hourly, q01..q99 plus `actual`."""
    prices, exog, _, days, hours = load_days(
        dataset_path, train_start, [], neighbours, fuels=False, tightness=True
    )
    t0q = t0_arrays(pd.read_parquet(t0_path), hours)
    x, y, band, z, tight, anchor, u, ok = design(prices, exog, t0q, days)
    row_days = days[7:]
    w = np.where(tight >= 0.95, tight_weight, 1.0) if tight_weight != 1.0 else None

    last = row_days.max() if test_end is None else pd.Timestamp(test_end, tz="UTC")
    starts = pd.date_range(pd.Timestamp(first_fit, tz="UTC"), last, freq=REFIT_FREQ[refit])
    ends = [*starts[1:], last + pd.Timedelta(days=1)]
    jobs = [
        (s, e, k)
        for s, e in zip(starts, ends, strict=True)
        for k in range(first_seed, first_seed + n_seeds)
    ]
    if verbose:
        print(
            f"{len(starts)} refits x {n_seeds} seeds = {len(jobs)} fits, X {x.shape}, "
            f"{int(ok.sum())} of {len(ok)} rows usable",
            flush=True,
        )
    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_refit)(x, y, band, z, w, row_days, ok, s, e, config, k, window_days)
        for s, e, k in jobs
    )

    by_start: dict = {}
    for start, pred in results:
        if pred is not None:
            by_start.setdefault(start, []).append(pred)
    parts, t0_parts = [], []
    actual = pd.Series(prices.reshape(-1), index=hours)
    for start, preds in sorted(by_start.items()):
        end = ends[list(starts).index(start)]
        m = ok & (row_days >= start) & (row_days < end)
        idx = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in row_days[m] for h in range(24)])
        q = to_eur(np.sort(np.mean(preds, axis=0), axis=-1), anchor[m], u[m])
        parts.append(pd.DataFrame(q.reshape(-1, len(Q_COLS)), index=idx, columns=Q_COLS))
        q0 = to_eur(band[m], anchor[m], u[m])
        t0_parts.append(pd.DataFrame(q0.reshape(-1, len(Q_COLS)), index=idx, columns=Q_COLS))
    out = []
    for qdf in (pd.concat(parts), pd.concat(t0_parts)):
        if test_end is not None:
            qdf = qdf[qdf.index < pd.Timestamp(test_end, tz="UTC") + pd.Timedelta(days=1)]
        qdf = qdf.copy()
        qdf["actual"] = actual.reindex(qdf.index)
        out.append(qdf)
    return out[0], out[1]


def run(
    out_dir: Path,
    t0_path: str,
    first_fit: str = "2020-01-01",
    train_start: str = "2018-12-01",
    test_end: str | None = None,
    dataset_path: str = "data/dataset/hourly.parquet",
    hidden: list[int] | None = None,
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    max_epochs: int = 400,
    patience: int = 30,
    n_seeds: int = 4,
    n_jobs: int = -1,
    window_days: int | None = None,
    refit: str = "week",
    neighbours: str = "load",
    tight_path: bool = False,
    tight_weight: float = 1.0,
    first_seed: int = 0,
) -> dict:
    """`t0_path`: parquet of t0 forecasts (UTC hourly index, t0's 21 levels q01..q99).
    `tight_path`: TightPath on the shift. `tight_weight`: pinball weight of hours whose
    German tightness percentile is >= 0.95. The rest as qnn-de."""
    config = OffsetConfig(
        hidden=hidden or [256, 256, 256],
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        tight_path=tight_path,
    )
    qdf, t0df = backtest(
        dataset_path, t0_path, train_start, config, first_fit, test_end, refit, window_days,
        n_seeds, n_jobs, neighbours, tight_weight, first_seed,
    )  # fmt: skip
    qdf.to_parquet(out_dir / "quantiles.parquet")
    t0df.to_parquet(out_dir / "t0_quantiles.parquet")
    qdf[["q50", "actual"]].rename(columns={"q50": "offset_median"}).to_parquet(
        out_dir / "forecast.parquet"
    )
    prices_all = pd.read_parquet(dataset_path)[PRICE_COL]
    metrics = {
        "params": {
            "t0_path": t0_path,
            "first_fit": first_fit,
            "train_start": train_start,
            "test_end": test_end,
            "config": vars(config),
            "n_seeds": n_seeds,
            "window_days": window_days,
            "refit": refit,
            "neighbours": neighbours,
            "tight_weight": tight_weight,
            "first_seed": first_seed,
        },
        "overall": probabilistic_metrics(qdf, prices_all),
        "t0_overall": probabilistic_metrics(t0df, prices_all),
        "by_year": {},
    }
    for year in sorted(set(qdf.index.year)):
        metrics["by_year"][int(year)] = probabilistic_metrics(
            qdf[qdf.index.year == year], prices_all
        )
    return metrics
