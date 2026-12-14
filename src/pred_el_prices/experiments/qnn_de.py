"""Quantile neural network on DE-LU (`qnn-de`): 99 percentiles per hour, monthly refits.

Expanding window from `train_start`, one refit per calendar month from
`first_fit`, `n_seeds` networks per refit averaged percentile by percentile
(then sorted). Leakage: inputs are LEAR's gate-safe blocks (models.lear.build_xy)
plus fuel settlements already lagged 2 days in the dataset. A refit for month M
trains on days up to M-2 only: UTC hours 22-23 of day M-1 are local day M,
cleared in the auction being forecast, so day M-1 cannot be a training target
at the gate of M's first day.

Artifacts: quantiles.parquet (q01..q99 + actual), forecast.parquet (median +
actual, the point view that eval.scorecard reads), metrics.json.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from pred_el_prices.eval.metrics import mae, naive_forecast
from pred_el_prices.models.lear import build_xy
from pred_el_prices.models.qnn import QUANTILES, QNNConfig, fit_predict

PRICE_COL = "price_eur_mwh"
RES_COLS = ["wind_onshore_forecast_mw", "wind_offshore_forecast_mw", "solar_forecast_mw"]
NEIGHBOUR_COLS = [
    "rl_fr_mw", "rl_nl_mw", "rl_be_mw", "rl_at_mw", "rl_pl_mw",
    "rl_cz_mw", "rl_ch_mw", "rl_dk_1_mw", "rl_dk_2_mw",
]  # fmt: skip
Q_COLS = [f"q{round(q * 100):02d}" for q in QUANTILES]
# SDAC harmonised min/max clearing prices, EUR/MWh: no percentile can lie outside
PRICE_BOUNDS = (-500.0, 4000.0)


# tightness=True appends these exog columns: the two percentiles are model inputs, z_de
# (last) feeds the TightPath and backtest takes it out of exog before the design
TIGHT_COLS = ["tight_de", "tight_nb", "z_de"]


def load_days(
    dataset_path: str,
    train_start: str,
    exog_extra: list[str],
    neighbours: str = "rl",
    fuels: bool = True,
    tightness: bool = False,
):
    """Contiguous full UTC days: prices (n, 24), exog (n, 24, k), fuels (n, 2), day index.

    `neighbours`: "rl" = summed neighbour residual load (load minus wind/solar
    forecasts; the wind/solar part publishes only at 18:00 D-1, so it is not
    available at the gate), "load" = summed neighbour load forecasts only (pre-gate).
    `fuels=False`: no fuel columns needed (fuels comes back as (n, 0)).
    `tightness`: append TIGHT_COLS to exog (see trailing_tightness).
    """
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
        # keep the last contiguous stretch
        start = days[1:][gaps][-1]
        frame = frame[frame.index >= start]
    return _arrays(frame, [*exog_extra, *TIGHT_COLS] if tightness else exog_extra)


def stretches_from_frame(
    ds: pd.DataFrame, train_start: str, exog_extra: list[str], neighbours: str = "rl"
):
    """days_from_frame for every contiguous stretch of complete days, oldest first.

    A day the sources never completed (2026-10-24: no TSO wind/solar forecast at
    ENTSO-E or SMARD) then costs only the rows whose lags touch it, not every day
    before it.
    """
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


def _neighbour_sum(ds, neighbours):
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
        # trailing windows reach back before train_start: the whole dataset is history
        rl_de = full["load_forecast_mw"] - full[RES_COLS].sum(axis=1, min_count=len(RES_COLS))
        de = trailing_tightness(rl_de)
        frame["tight_de"] = de["pct"].reindex(frame.index)
        frame["tight_nb"] = trailing_tightness(_neighbour_sum(full, neighbours))["pct"].reindex(
            frame.index
        )
        frame["z_de"] = de["z"].reindex(frame.index)
    if fuels:
        frame["ttf"] = ds["ttf_gas_eur_mwh"].ffill()
        # gaps carry forward like TTF; 0 only before the source begins (2021-10), no back-fill
        frame["eua"] = ds["eua_proxy_usd"].ffill().fillna(0.0)

    frame = frame.dropna()
    sizes = frame.groupby(frame.index.normalize()).size()
    return frame[frame.index.normalize().isin(sizes[sizes == 24].index)]


def _arrays(frame, exog_extra):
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
    """Each hour of `s` (hourly, UTC) against the hourly values of UTC days D-365 .. D-1,
    without D-1's UTC hours 22-23 (local day D: the wind/solar part publishes after the
    gate, as build_xy's gate-safe lag 1 drops them).

    `pct`: share of window values <= the hour's value, in [0, 1] (above the window's
    maximum: 1.0). `z`: (value - window median) / (window q99 - window median), not capped,
    so it keeps growing past the historical maximum (TightPath input).
    Day D itself is never in its own window, so other hours of D cannot move an hour's
    value, and nothing after D can. Windows with fewer than `min_days` x 24 valid
    hours (the start of the data) give NaN: those days drop out like incomplete days.
    """
    s = s.dropna().sort_index()
    idx = s.index
    values = s.to_numpy(dtype=float)
    out = np.full((len(s), 2), np.nan)
    day, two_hours = pd.Timedelta(days=1), pd.Timedelta(hours=2)
    for d in pd.DatetimeIndex(sorted(set(idx.normalize()))):
        lo, hi, start, end = idx.searchsorted([d - window_days * day, d - two_hours, d, d + day])
        if hi - lo < min_days * 24 - 2:  # min_days whole days less the two dropped hours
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
    """Recent price level per day, EUR/MWh, floored at 20: median of the daily mean price
    over days D-(n+1) .. D-2 of the contiguous `prices` (n_days, 24).

    D-1 is excluded: its UTC hours 22-23 are the local day being auctioned. Warm-up:
    with fewer than n earlier days the window holds those that exist; days 0 and 1 have
    none and take day 0's mean. Those two days are never targets (the design starts at
    day 7) and appear only as lags of later rows, so no row sees a price after its D-2.
    """
    daily = prices.mean(axis=1)
    out = np.empty(len(daily))
    for i in range(len(daily)):
        out[i] = np.median(daily[max(0, i - n - 1) : max(1, i - 1)])
    return np.maximum(20.0, out)


def day_scale(mode: str, prices: np.ndarray, fuels: np.ndarray) -> np.ndarray:
    """Per-day price unit for `mode`: "none", "fuel", "level28", "level7" (levelN)."""
    if mode == "none":
        return np.ones(len(prices))
    if mode == "fuel":
        return fuel_cost(fuels)
    if mode.startswith("level"):
        return level_scale(prices, int(mode[5:]))
    raise ValueError(f"unknown scale {mode!r}")


def _scale_mode(scale: str | None, fuel_scale: bool | None) -> str:
    """`scale` wins; the older boolean `fuel_scale` maps to "fuel"/"none". Conflicts raise."""
    if scale is None:
        return "fuel" if fuel_scale else "none"
    if fuel_scale is not None and fuel_scale != (scale == "fuel"):
        raise ValueError(f"fuel_scale={fuel_scale} contradicts scale={scale!r}")
    return scale


def _refit(x, y, row_days, start, end, config, seed, window_days=None, z=None, w=None):
    """Fit on days up to start-2 (optionally the last `window_days` of them), predict [start, end).

    `z`, `w`: per-row TightPath inputs and hour weights (n_rows, 24), or None."""
    last_train = start - pd.Timedelta(days=2)
    train = row_days <= last_train
    if window_days is not None:
        train &= row_days > last_train - pd.Timedelta(days=window_days)
    test = (row_days >= start) & (row_days < end)
    if not test.any():
        return start, None
    import torch

    torch.set_num_threads(1)
    extra = {}
    if z is not None:
        extra.update(z_train=z[train], z_pred=z[test])
    if w is not None:
        extra["w_train"] = w[train]
    return start, fit_predict(x[train], y[train], x[test], 7, config, seed, **extra)


def run(
    out_dir: Path,
    first_fit: str = "2020-01-01",
    train_start: str = "2018-12-01",
    test_end: str | None = None,
    dataset_path: str = "data/dataset/hourly.parquet",
    exog_extra: list[str] | None = None,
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
    refit: str = "month",
    fuel_scale: bool | None = None,
    save_seeds: bool = False,
    head: str = "quantile",
    first_seed: int = 0,
    neighbours: str = "rl",
    scale: str | None = None,
    fuel_inputs: bool = True,
    tightness: bool = False,
    tight_path: bool = False,
    tight_weight: float = 1.0,
) -> dict:
    """`window_days`: rolling training window (None = expanding). `refit`: "month" or
    "week". `fuel_scale`: prices (target and lags) in units of that day's gas-plant
    marginal cost (fuel_cost); a positive per-day factor, so percentiles scale back
    exactly. `save_seeds`: also write seeds.npz (see backtest). `head`: "quantile"
    (99 non-crossing outputs) or a distribution, "jsu" / "normal" (models.qnn).

    Model-rework options (docs/research/07-model-rework.md), defaults = the old behaviour:
    `neighbours`: "rl" (not gate-safe) or "load" (see load_days). `scale`: "none",
    "fuel", "level28", "level7" (day_scale); unset, `fuel_scale` decides. `fuel_inputs`:
    TTF and EUA as inputs. `tightness`: trailing-year percentiles of the German and the
    neighbour residual load as inputs. `tight_path`: TightPath on the output (needs
    tightness). `tight_weight`: pinball weight of hours whose German percentile is
    >= 0.95 (needs tightness; weights normalised to mean 1).
    """
    config = QNNConfig(
        hidden=hidden or [256, 256],
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        head=head,
        tight_path=tight_path,
    )
    mode = _scale_mode(scale, fuel_scale)
    qdf = backtest(
        dataset_path,
        train_start,
        exog_extra or [],
        config,
        first_fit,
        test_end,
        refit,
        window_days,
        None,
        n_seeds,
        n_jobs,
        seed_path=out_dir / "seeds.npz" if save_seeds else None,
        first_seed=first_seed,
        neighbours=neighbours,
        scale=mode,
        fuel_inputs=fuel_inputs,
        tightness=tightness,
        tight_weight=tight_weight,
    )
    qdf.to_parquet(out_dir / "quantiles.parquet")
    qdf[["q50", "actual"]].rename(columns={"q50": "qnn_median"}).to_parquet(
        out_dir / "forecast.parquet"
    )

    prices_all = pd.read_parquet(dataset_path)[PRICE_COL]
    metrics = {
        "params": {
            "first_fit": first_fit,
            "train_start": train_start,
            "exog_extra": exog_extra or [],
            "config": vars(config),
            "n_seeds": n_seeds,
            "window_days": window_days,
            "refit": refit,
            "fuel_scale": mode == "fuel",
            "save_seeds": save_seeds,
            "first_seed": first_seed,
            "test_end": test_end,
            "neighbours": neighbours,
            "scale": mode,
            "fuel_inputs": fuel_inputs,
            "tightness": tightness,
            "tight_path": tight_path,
            "tight_weight": tight_weight,
        },
        "overall": probabilistic_metrics(qdf, prices_all),
        "by_year": {},
    }
    for year in sorted(set(qdf.index.year)):
        part = qdf[qdf.index.year == year]
        metrics["by_year"][int(year)] = probabilistic_metrics(part, prices_all)
    return metrics


REFIT_FREQ = {"month": "MS", "week": "7D", "4weeks": "28D"}


def backtest(
    dataset_path: str,
    train_start: str,
    exog_extra: list[str],
    config: QNNConfig,
    first_fit: str,
    test_end: str | None,
    refit: str,
    window_days: int | None,
    fuel_scale: bool | None,
    n_seeds: int,
    n_jobs: int,
    verbose: int = 10,
    seed_path: Path | None = None,
    first_seed: int = 0,
    neighbours: str = "rl",
    scale: str | None = None,
    fuel_inputs: bool = True,
    tightness: bool = False,
    tight_weight: float = 1.0,
) -> pd.DataFrame:
    """Percentile forecasts q01..q99 plus `actual`, hourly, from first_fit to test_end.

    Seeds are first_seed .. first_seed + n_seeds - 1, so a second run with first_seed=4
    adds four new networks to a 4-seed run (average the two runs for 8 seeds).

    `seed_path`: also save each seed's percentiles (EUR/MWh, before averaging) as an
    npz with `q` (n_seeds, n_hours, 99) and `index` (UTC ns), untrimmed by test_end.
    The rework options are described in run; `config.tight_path` uses the z column.
    """
    mode = _scale_mode(scale, fuel_scale)
    if (config.tight_path or tight_weight != 1.0) and not tightness:
        raise ValueError("tight_path and tight_weight need tightness=True")
    need_fuels = fuel_inputs or mode == "fuel"
    prices, exog, fuels, days, hours = load_days(
        dataset_path, train_start, exog_extra, neighbours, need_fuels, tightness
    )
    z = w = None
    if tightness:
        z, exog = exog[7:, :, -1], exog[:, :, :-1]  # z feeds the path, not the body
        if tight_weight != 1.0:
            w = np.where(exog[7:, :, -2] >= 0.95, tight_weight, 1.0)  # -2: tight_de
        if not config.tight_path:
            z = None
    day_scales = day_scale(mode, prices, fuels)
    x, y, row_days = design(
        prices / day_scales[:, None], exog, fuels if fuel_inputs else fuels[:, :0], days
    )
    row_scale = day_scales[7:]

    last = row_days.max() if test_end is None else pd.Timestamp(test_end, tz="UTC")
    starts = pd.date_range(pd.Timestamp(first_fit, tz="UTC"), last, freq=REFIT_FREQ[refit])
    ends = [*starts[1:], last + pd.Timedelta(days=1)]
    seeds = range(first_seed, first_seed + n_seeds)
    jobs = [(s, e, k) for s, e in zip(starts, ends, strict=True) for k in seeds]
    if verbose:
        print(f"{len(starts)} refits x {n_seeds} seeds = {len(jobs)} fits, X {x.shape}", flush=True)
    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_refit)(x, y, row_days, s, e, config, k, window_days, z, w) for s, e, k in jobs
    )

    by_start: dict = {}
    for start, pred in results:
        if pred is not None:
            by_start.setdefault(start, []).append(pred)  # seed order kept by Parallel
    parts, seed_parts = [], []
    for start, preds in sorted(by_start.items()):
        end = ends[list(starts).index(start)]
        in_period = (row_days >= start) & (row_days < end)
        q = np.sort(np.mean(preds, axis=0), axis=-1)  # (n_days, 24, 99), Vincentized
        # clipping is monotone, so percentiles stay sorted; it bounds the sinh blow-up
        # of heavy distribution tails (a JSU q99 reached 113,000 EUR/MWh unclipped)
        q = np.clip(q * row_scale[in_period][:, None, None], *PRICE_BOUNDS)
        test_days = row_days[in_period]
        idx = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in test_days for h in range(24)])
        parts.append(pd.DataFrame(q.reshape(-1, len(QUANTILES)), index=idx, columns=Q_COLS))
        if seed_path is not None:
            per_seed = np.asarray(preds) * row_scale[in_period][None, :, None, None]
            seed_parts.append(per_seed.reshape(len(preds), -1, len(QUANTILES)))
    qdf = pd.concat(parts)
    if seed_path is not None:
        np.savez_compressed(
            seed_path, q=np.concatenate(seed_parts, axis=1), index=qdf.index.as_unit("ns").asi8
        )
    if test_end is not None:
        qdf = qdf[qdf.index < pd.Timestamp(test_end, tz="UTC") + pd.Timedelta(days=1)]
    qdf["actual"] = pd.Series(prices.reshape(-1), index=hours).reindex(qdf.index)
    return qdf


def pinball_by_quantile(qdf: pd.DataFrame) -> np.ndarray:
    """Mean pinball loss per percentile, EUR/MWh."""
    diff = qdf["actual"].to_numpy()[:, None] - qdf[Q_COLS].to_numpy()
    return np.maximum(QUANTILES * diff, (QUANTILES - 1) * diff).mean(axis=0)


def probabilistic_metrics(qdf: pd.DataFrame, prices_all: pd.Series) -> dict:
    """Mean pinball over the 99 percentiles (x2 ~ CRPS), coverage, median MAE."""
    a = qdf["actual"]
    naive_w = naive_forecast(prices_all, "weekly").reindex(qdf.index)
    pb = pinball_by_quantile(qdf)
    below = qdf[Q_COLS].to_numpy() > a.to_numpy()[:, None]
    high = a > 200
    out = {
        "n_hours": len(qdf),
        "pinball_mean": round(float(pb.mean()), 3),
        "crps_approx": round(float(2 * pb.mean()), 3),
        "MAE_median": round(mae(a.values, qdf["q50"].values), 3),
        "rMAE_median": round(mae(a.values, qdf["q50"].values) / mae(a.values, naive_w.values), 4),
        "coverage_80": round(float(((a >= qdf["q10"]) & (a <= qdf["q90"])).mean()), 4),
        "coverage_98": round(float(((a >= qdf["q01"]) & (a <= qdf["q99"])).mean()), 4),
        "exceed_share": {
            c: round(float(1 - below[:, i].mean()), 4)
            for i, c in enumerate(Q_COLS)
            if c in ("q01", "q05", "q10", "q25", "q50", "q75", "q90", "q95", "q99")
        },
    }
    if high.any():
        out["gt200"] = {
            "n": int(high.sum()),
            "pinball_mean": round(float(pinball_by_quantile(qdf[high]).mean()), 3),
            "MAE_median": round(mae(a[high].values, qdf["q50"][high].values), 3),
            "share_above_q90": round(float((a[high] > qdf["q90"][high]).mean()), 4),
            "share_above_q99": round(float((a[high] > qdf["q99"][high]).mean()), 4),
        }
    return out
