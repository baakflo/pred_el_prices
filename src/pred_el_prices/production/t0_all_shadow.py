"""Forecast of t0-beta fine-tuned on 11 covariate rows without fuel prices: the published model.

The fuel-free fine-tune of the t0 study (rows "ALL" of the earlier fine-tune without ttf
and eua), in its second fit: run refitB_20261103, training days through 2026-09-24, seed
20261103, step 1500 (the step a fit through 2025-09-30 validated best on 2025-10-01..
2026-09-24). The first fit (s4_NOFUEL_full_lr3e-6, "D1", through 2025-03-31, step 2200)
was published for delivery days 2026-12-13 to 2026-12-16. Same origin, context, horizon and quantile levels as the zero-shot shadow
(production/t0_shadow.py); rows to `t0_nofuel_log/YYYY-MM.parquet`, fail-soft. The site
publishes them recalibrated (production/mix.py, T0FT_SEED_NAME and `t0ft_block_days`).
Each hourly row also carries the 15-minute shape of its hour (`qh_dev_0`..`qh_dev_3`,
the nets' shape model on this model's own median, `quarter_devs`; NaN without a shape),
from which the site builds the quarter-hours, and the run's own wind and solar forecast
of the hour (`own_wind_on_mw`, `own_wind_off_mw`, `own_solar_mw`).

The weights are a full state dict on top of the pinned base revision (`load_model`, which
also checks the file's sha256); `predict()` runs unchanged. Rows, in the order the
checkpoint was trained on (it carries the list; a mismatch refuses to run):
- rl, hol: as the zero-shot shadow (t0_shadow.build_inputs);
- load: context TSO load; horizon as rl's load (the run's own DE load on the UTC hours of
  D, else the TSO forecast of local D, local D+1 from 24 h earlier);
- wind_on, wind_off, solar: context the TSO forecast of each part; horizon the own RES
  forecast of each part (t0_shadow.horizon_res, part by part);
- sat, sun, mon, bridge: Berlin-local calendar flags (bridge = working day between a
  federal holiday and a weekend);
- nb_sum: summed TSO load forecasts of the 9 neighbour zones, horizon by the training rule
  (local D from the forecast, other hours from 24 h earlier).

It runs in both editions. The evening edition (21:35 UTC on D-2) has no TSO load forecast
for local day D, DE or neighbours: the horizon's two load rows then come from substitutes
(the DE load surrogate LEAR uses, nets.neighbour_load_surrogate for the neighbour sum; no
network bundle needed), whatever a later cache holds, and the rows are flagged
load_surrogate / neighbour_surrogate (substitute_horizon).

Module and function names keep "t0_all" (the fine-tuned t0); the 13-row checkpoint with
fuel rows that ran here until the cut-over is no longer loadable.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pred_el_prices.daily_forecast import RES_TARGETS, own_res_parts, own_res_total
from pred_el_prices.features.dataset import NEIGHBOUR_ZONES
from pred_el_prices.features.holidays import holiday_share
from pred_el_prices.features.tso_areas import entsoe_de_series
from pred_el_prices.pipeline import cache
from pred_el_prices.pipeline.entsoe import resample_hourly
from pred_el_prices.production import t0_shadow as T0
from pred_el_prices.production.mix import QH_DEV, t0_history
from pred_el_prices.production.site import T0FT_LOG_DIR, T0FT_SEED_NAME, _write_partitions

ROWS = ["rl", "hol", "load", "wind_on", "wind_off", "solar",
        "sat", "sun", "mon", "bridge", "nb_sum"]  # fmt: skip
PARTS = dict(zip(["wind_on", "wind_off", "solar"], RES_TARGETS, strict=True))
LOG_DIR = T0FT_LOG_DIR
DEFAULT_CHECKPOINT = Path("models/t0_nofuel.pt")
# sha256 of the production file (`pep export-t0-checkpoint` on the run's step1500.pt); the
# release `t0-nofuel` asset `t0_nofuel_r2.pt` and the workflow's download check carry it
CHECKPOINT_SHA256 = "34167812b716b544ff9f5afc3cd3a1f0973f0d1ff3c867a4d7f2933980f64d11"
# Shadow weights, log directory -> (file, sha256): forecast on the live run's inputs after
# its rows are logged, hourly rows only. Nothing published reads these logs.
# t0_soup3_log: the mean of the weights of three fits of the live recipe (seeds 20261103,
# 20261104, 20261105, each at step 1500).
SHADOWS = {
    "t0_soup3_log": (
        Path("models/t0_nofuel_soup3.pt"),
        "bec5488b3072dfb27bd18d22d7f8b0d097d267c636ad5c00193b735f40821c29",
    ),
}
RUN_COLS = ["generated_utc", "weather_vintage", "load_surrogate", "checkpoint", "evening",
            "neighbour_surrogate"]  # fmt: skip
H, DAY = T0.H, T0.DAY


def calendar_flags(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """sat/sun/mon/bridge of each hour's Berlin-local day. Bridge day: a working day
    (Mon-Fri, no federal holiday) between a federal holiday and a weekend."""
    local = idx.tz_convert("Europe/Berlin")
    days = pd.DatetimeIndex(sorted(set(local.date)))
    span = pd.date_range(days[0] - DAY, days[-1] + DAY)
    noon = span.tz_localize("Europe/Berlin") + pd.Timedelta(hours=12)
    fed = pd.Series(holiday_share(noon, 0).to_numpy() >= 1.0, index=span.date)
    wkend = pd.Series(span.dayofweek >= 5, index=span.date)
    off = fed | wkend
    prev_off, next_off = off.shift(1, fill_value=False), off.shift(-1, fill_value=False)
    prev_fed, next_fed = fed.shift(1, fill_value=False), fed.shift(-1, fill_value=False)
    prev_we, next_we = wkend.shift(1, fill_value=False), wkend.shift(-1, fill_value=False)
    bridge = ~off & prev_off & next_off & ((prev_fed & next_we) | (prev_we & next_fed))
    dow = local.dayofweek
    return pd.DataFrame(
        {
            "sat": (dow == 5).astype(float),
            "sun": (dow == 6).astype(float),
            "mon": (dow == 0).astype(float),
            "bridge": bridge.reindex(pd.Index(local.date)).to_numpy().astype(float),
        },
        index=idx,
    )


def lagged_horizon(series: pd.Series, hz: pd.DatetimeIndex, day: pd.Timestamp) -> np.ndarray:
    """Training's horizon rule for a TSO load series: local day D from the series, other
    hours from 24 h earlier; remaining gaps from the same hour 1 or 2 days earlier."""
    src = hz.where(hz.tz_convert("Europe/Berlin").date == day.date(), hz - DAY)
    v = series.reindex(src).to_numpy(dtype=float, copy=True)
    for k in (1, 2):
        gap = np.isnan(v)
        if gap.any():
            v[gap] = series.reindex(src[gap] - k * DAY).to_numpy()
    return v


def substitute_horizon(sub: pd.Series, hz: pd.DatetimeIndex, day: pd.Timestamp) -> np.ndarray:
    """A load row's horizon from a substitute covering the UTC hours of D (the evening
    edition): those hours from it; the local-D hours before them (UTC 22-23 of D-1) its
    value 24 h later, the same local clock hour; the local D+1 hours after them by
    training's rule, 24 h earlier."""
    src = hz.where(hz >= day, hz + DAY)
    src = src.where(src < day + DAY, src - DAY)
    return sub.reindex(src).to_numpy(dtype=float)


def gate_loads(cache_dir: Path, start: pd.Timestamp) -> dict[str, pd.Series]:
    """The pre-gate TSO load forecasts straight from the cache: the DE aggregate (areas
    stepped in) and the 9-neighbour sum. `dataset` rows exist only where a price cleared,
    so at the morning run it lacks local day D; training read D's forecast (its days
    had cleared), so the horizon must too."""
    zones = []
    for z in NEIGHBOUR_ZONES:
        df = cache.load(cache_dir, f"entsoe/{z}/load_forecast", start=start)
        if len(df):
            zones.append(resample_hourly(df[["Forecasted Load"]])["Forecasted Load"].rename(z))
    nb = (
        pd.concat(zones, axis=1).sum(axis=1, min_count=len(NEIGHBOUR_ZONES))
        if len(zones) == len(NEIGHBOUR_ZONES)
        else pd.Series(dtype=float)
    )
    return {"load": entsoe_de_series(cache_dir, "load_forecast_mw", start=start), "nb": nb}


def build_inputs(delivery, prices, dataset, load_d, res_d, res_prev,
                 context=T0.CONTEXT, gate=None, nb_sub=None):  # fmt: skip
    """Model inputs for `delivery`: (context prices, covariates [11, context + HORIZON],
    kept horizon hours, keep mask). `res_d` / `res_prev`: own RES parts (columns
    RES_TARGETS) of D and of D-1 (or None). `gate`: `gate_loads`, filling the horizon
    hours `dataset` lacks (the context stays the dataset's, as in training). `nb_sub`: the
    evening edition's neighbour-sum substitute over the UTC hours of D; with it both load
    rows' horizons come from substitutes (substitute_horizon: `load_d`, the DE surrogate,
    and `nb_sub`), never from TSO forecasts of local D. Raises on a missing horizon value."""
    o = T0.origin_of(delivery)
    ctx = pd.date_range(o - context * H, periods=context, freq="1h")
    hz = pd.date_range(o, periods=T0.HORIZON, freq="1h")
    keep = hz.normalize() == delivery
    every = ctx.append(hz)
    ctx_prices = prices.reindex(ctx).to_numpy(np.float32)
    nb_cols = [f"load_{z.lower()}_mw" for z in NEIGHBOUR_ZONES]
    nb = dataset[nb_cols].sum(axis=1, min_count=len(nb_cols))
    load_src, nb_src = dataset["load_forecast_mw"], nb
    if gate is not None:
        load_src = load_src.combine_first(gate["load"])
        nb_src = nb_src.combine_first(gate["nb"])

    load_c = dataset["load_forecast_mw"].reindex(ctx).to_numpy(dtype=float)
    if nb_sub is None:
        load_h = T0.horizon_load(load_src, load_d, hz, delivery)
        nb_h = lagged_horizon(nb_src, hz, delivery)
    else:
        load_h = substitute_horizon(load_d, hz, delivery)
        nb_h = substitute_horizon(nb_sub, hz, delivery)
    parts = {}
    for row, col in PARTS.items():
        prev = None if res_prev is None else res_prev[col]
        parts[row] = (
            dataset[col].reindex(ctx).to_numpy(dtype=float),
            T0.horizon_res(res_d[col], prev, hz, delivery),
        )
    res_c = sum(c for c, _ in parts.values())
    # the zero-shot shadow's total: own RES total over the horizon, D-1 boundary hours too
    res_h = T0.horizon_res(
        own_res_total(res_d), None if res_prev is None else own_res_total(res_prev), hz, delivery
    )
    cal = calendar_flags(every)

    rows = {
        "rl": (load_c - res_c, load_h - res_h),
        "hol": (holiday_share(every, 0).to_numpy() >= 1.0).astype(float),
        "load": (load_c, load_h),
        **parts,
        **{c: cal[c].to_numpy() for c in ["sat", "sun", "mon", "bridge"]},
        "nb_sum": (nb.reindex(ctx).to_numpy(dtype=float), nb_h),
    }
    cov = []
    for r in ROWS:
        v = rows[r]
        v = np.concatenate(v) if isinstance(v, tuple) else v
        if np.isnan(v[context:]).any():
            raise RuntimeError(f"row {r}: horizon incomplete for {delivery:%Y-%m-%d}")
        cov.append(v)
    return ctx_prices, np.stack(cov).astype(np.float32), hz[keep], keep


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_model(checkpoint: Path, sha256: str | None = CHECKPOINT_SHA256):
    """The base revision with the fine-tuned state dict on top (strict: every tensor).
    Refuses a file whose sha256 differs from `sha256` (None: no check), other rows or
    another base revision."""
    import torch

    if sha256 is not None and (got := sha256_of(checkpoint)) != sha256:
        raise RuntimeError(f"checkpoint sha256 {got} != {sha256}")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck.get("rows") != ROWS:
        raise RuntimeError(f"checkpoint rows {ck.get('rows')} != {ROWS}")
    if ck.get("model_revision") != T0.MODEL_REVISION:
        raise RuntimeError(f"checkpoint base {ck.get('model_revision')} != {T0.MODEL_REVISION}")
    model = T0.load_model()
    model.load_state_dict(ck["state"], strict=True)
    return model.eval(), str(ck.get("name", checkpoint.name))


def export_checkpoint(src: Path, dst: Path, name: str) -> dict:
    """A fine-tuning run's best.pt (research/t0ft on branch model-rework: {"mode": "full",
    "meta", "state"}) as the production file load_model reads: the full state dict plus
    rows, base revision, name and provenance, loadable with weights_only=True. Refuses a
    head/LoRA checkpoint or other rows. Returns the provenance written."""
    import torch

    ck = torch.load(src, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    if ck.get("mode") != "full":
        raise RuntimeError(f"{src}: mode {ck.get('mode')!r}, need a full fine-tune")
    if list(meta.get("rows_resolved", [])) != ROWS:
        raise RuntimeError(f"{src}: rows {meta.get('rows_resolved')} != {ROWS}")
    val_start = pd.Timestamp(meta["cutoffs"]["val_start"])
    info = {
        "rows": list(ROWS),
        "model_revision": T0.MODEL_REVISION,
        "name": name,
        "trained_through": f"{val_start - DAY:%Y-%m-%d}",
        "validated_through": f"{pd.Timestamp(meta['cutoffs']['val_end']):%Y-%m-%d}",
        "step": int(meta["step"]),
        "seed": int(meta["seed"]),
        "context": int(meta["context"]),
    }
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": ck["state"], **info}, dst)
    return info


def logged(out_dir: Path, delivery: pd.Timestamp) -> bool:
    """Whether standing morning (non-evening) rows of this model exist for `delivery`
    (a retry slot's test)."""
    parts = sorted((Path(out_dir) / LOG_DIR).glob("*.parquet"))
    if not parts:
        return False
    log = pd.concat([pd.read_parquet(p) for p in parts])
    log = log[~log.index.duplicated(keep="last")]
    rows = log[log.index.normalize() == delivery]
    return len(rows) == 24 and not rows["evening"].eq(True).any()


def forecast_day(model, delivery, prices, dataset, load_d, res_d, res_prev,
                 gate=None, nb_sub=None):  # fmt: skip
    ctx, cov, hours, keep = build_inputs(
        delivery, prices, dataset, load_d, res_d, res_prev, gate=gate, nb_sub=nb_sub
    )
    fc = model.predict(
        ctx[None], horizon=T0.HORIZON, quantile_levels=T0.LEVELS, future_covariates=cov[None]
    )
    q = fc.quantiles.float().cpu().numpy()[0]
    out = pd.DataFrame(q[keep], index=hours, columns=T0.Q_NAMES)
    if len(out) != 24 or not np.isfinite(out.to_numpy()).all():
        raise RuntimeError(f"forecast for {delivery:%Y-%m-%d} incomplete or not finite")
    out["median"] = out["q50"]
    return out


def quarter_devs(out_dir, cache_dir, delivery, q50, res_parts, load_hourly) -> np.ndarray:
    """The 15-minute shape of `delivery` (nets.quarter_shape) as (24 hours, 4 quarters)
    float32 deviations from the hour, NaN without a shape. Its price feature is the
    model's own raw hourly median: the PIT seed plus the standing log rows (t0_history)
    before D, then `q50`. `load_hourly`: the DE load surrogate behind the evening edition
    or a surrogate morning run; else the TSO 15-min load forecast. Never raises."""
    try:
        from pred_el_prices.production import nets

        p_hist = t0_history(out_dir, T0FT_SEED_NAME, LOG_DIR)["q50"].astype(float)
        qh = nets.QHInputs.from_cache(cache_dir)
        shape = nets.quarter_shape(q50.astype(float), delivery, res_parts, p_hist, qh, load_hourly)
        if shape is None:
            print(f"t0-ft: no 15-min shape for {delivery:%Y-%m-%d}; quarters repeat the hour")
        else:
            return shape.to_numpy(dtype="float32").reshape(24, 4)
    except Exception as e:  # noqa: BLE001 - the hourly rows stand without the shape
        print(f"::warning::t0-ft: 15-min shape failed ({type(e).__name__}: {e})")
    return np.full((24, 4), np.nan, dtype="float32")


def shadow_steps(out_dir: Path, live: pd.DataFrame, forecast) -> None:
    """Every SHADOWS file that exists: its hourly forecast on the live run's inputs
    (`forecast(model)`), with the live rows' run columns, appended to its own log.
    Never raises."""
    for log_dir, (path, sha256) in SHADOWS.items():
        try:
            if not Path(path).exists():
                continue
            t = time.perf_counter()
            model, name = load_model(Path(path), sha256)
            rows = forecast(model).astype("float32")
            for k, col in enumerate(RUN_COLS):
                rows.insert(k, col, name if col == "checkpoint" else live[col])
            rows.index.name = "t"
            _write_partitions(Path(out_dir) / log_dir, rows)
            print(f"t0-ft shadow {name}: logged in {time.perf_counter() - t:.0f} s")
        except Exception as e:  # noqa: BLE001 - a shadow may not cost the run anything
            print(f"::warning::t0-ft shadow {log_dir} failed ({type(e).__name__}: {e})")


def t0_all_step(
    out_dir: Path,
    cache_dir: Path,
    dataset: pd.DataFrame,
    features: pd.DataFrame,
    delivery: pd.Timestamp,
    prices: pd.Series,
    load_d: pd.Series,
    res_parts: pd.DataFrame,
    generated_utc: str,
    weather_vintage: str,
    load_surrogate: bool,
    checkpoint: Path = DEFAULT_CHECKPOINT,
    model=None,
    evening: bool = False,
) -> pd.DataFrame | None:
    """Forecast of the fine-tuned t0 for `delivery`, appended to its log: the logged rows,
    or None (checkpoint absent, or any failure: never raises). `model`: (model, name),
    tests. `evening`: the 21:35 UTC edition; the load rows' horizons from the evening
    substitutes (module docstring), flagged."""
    try:
        if model is None and not Path(checkpoint).exists():
            print(f"::warning::t0-ft: no checkpoint at {checkpoint}, skipped")
            return None
        t = time.perf_counter()
        nb_sub = None
        if evening:  # the neighbour substitute the evening nets use (same fit, same seed)
            from pred_el_prices.production.nets import neighbour_load_surrogate

            nb_sub = neighbour_load_surrogate(features, cache_dir, delivery)
        prev = delivery - DAY
        try:  # own RES parts of D-1 as the D-2 morning run made them (as t0_shadow)
            seen = dataset[dataset.index < prev - 2 * H]
            res_prev = own_res_parts(features, seen, cache_dir, prev)
        except Exception as e:  # noqa: BLE001 - a fallback exists for these two hours
            print(f"t0-ft: own RES of {prev:%Y-%m-%d} unavailable ({e}); D's + 24 h used")
            res_prev = None
        model, name = load_model(Path(checkpoint)) if model is None else model
        gate = gate_loads(cache_dir, delivery - 7 * DAY)
        rows = forecast_day(
            model, delivery, prices, dataset, load_d, res_parts, res_prev, gate, nb_sub
        ).astype("float32")
        rows.insert(0, "generated_utc", generated_utc)
        rows.insert(1, "weather_vintage", weather_vintage)
        rows.insert(2, "load_surrogate", bool(load_surrogate or evening))
        rows.insert(3, "checkpoint", name)
        rows.insert(4, "evening", bool(evening))
        rows.insert(5, "neighbour_surrogate", bool(evening))
        dev = quarter_devs(
            out_dir, cache_dir, delivery, rows["q50"], res_parts,
            load_d if load_surrogate or evening else None,
        )  # fmt: skip
        for k, col in enumerate(QH_DEV):
            rows[col] = dev[:, k]
        for row, col in PARTS.items():  # the run's own RES forecast of D, as the model saw it
            rows[f"own_{row}_mw"] = res_parts[col].reindex(rows.index).to_numpy(dtype="float32")
        rows.index.name = "t"
        _write_partitions(Path(out_dir) / LOG_DIR, rows)
        print(f"t0-ft: {delivery:%Y-%m-%d} logged in {time.perf_counter() - t:.0f} s")
        shadow_steps(
            out_dir, rows,
            lambda m: forecast_day(
                m, delivery, prices, dataset, load_d, res_parts, res_prev, gate, nb_sub
            ),
        )  # fmt: skip
        return rows
    except Exception as e:  # noqa: BLE001 - nothing here may cost LEAR the day
        print(f"::warning::t0-ft step failed ({type(e).__name__}: {e})")
        return None
