"""Shadow forecast of the zero-shot foundation model t0-beta, logged every forecast run.

An out-of-sample forward test of t0 against the live nets (P65-P69 arm B, same
convention). Rows go to `t0_log/YYYY-MM.parquet` next to the nets log, in both editions
(evening rows flagged); they feed the nets+t0 mix (production/mix.py) and, with
`pep forecast --site-models` naming t0, the site's own `t0` block. The step is fail-soft:
nothing here may cost LEAR or the nets the day.

Per delivery UTC day D:
- origin = Berlin-local midnight starting local day D (UTC 23:00 of D-1 in winter,
  22:00 in summer), the first hour not yet cleared at the D-1 12:00 CET gate;
- context = the CONTEXT hourly prices before the origin; horizon = 26 h from the
  origin, of which the 24 UTC hours of D are kept.
Covariates, in the order [residual_load, holidays], span context + horizon:
- context hours: TSO load - TSO RES (all of local day <= D-1, public before the gate);
- horizon load: the run's own DE load input for the UTC hours of D (TSO forecast with the
  boundary hours from 24 h earlier, or the surrogate); UTC 22-23 of D-1 (local D) take
  the TSO forecast, else the value 24 h earlier; UTC 00 of D+1 (winter) 24 h earlier;
- horizon RES: own RES only, never the TSO RES (published 18:00 D-1, after the gate).
  UTC hours of D: own RES of D. UTC 22-23 of D-1: own RES of delivery D-1 as made at
  the D-2 gate (fallback: own RES of D 24 h later). UTC 00 of D+1: own RES of D 24 h
  earlier;
- holidays: federal public holiday flag of the Berlin-local day.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from pred_el_prices.features.holidays import holiday_share
from pred_el_prices.features.tso_areas import entsoe_de_series
from pred_el_prices.log import get_logger
from pred_el_prices.production.common import DAY, RES_COLS, H
from pred_el_prices.production.site import _write_partitions
from pred_el_prices.production.surrogates import own_res_parts, own_res_total

log = get_logger(__name__)

MODEL_ID = "theforecastingcompany/t0-beta"
# pinned: the weights the P65-P69 backtest ran on (HF main as of 2026-09-24); an upstream
# update must not silently swap the model mid forward test. Upstream squashed its history on
# 2026-10-15 and c8885416 no longer resolves; 941e522 carries byte-identical weights + config
MODEL_REVISION = "941e522547ec63f0f2aad57089fa0f5b8498bdf8"
LEVELS = [0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]
Q_NAMES = [f"q{round(q * 100):02d}" for q in LEVELS]
CONTEXT = 8192
HORIZON = 26
LOG_DIR = "t0_log"  # monthly partitions, like the nets log


def origin_of(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(day.date()).tz_localize("Europe/Berlin").tz_convert("UTC")


def horizon_load(load_tso: pd.Series, load_d: pd.Series, hz: pd.DatetimeIndex, day) -> np.ndarray:
    """Load over the horizon: `load_d` on the UTC hours of D, the TSO forecast of local
    day D elsewhere, local day D+1 (not published pre-gate) from 24 h earlier."""
    local = hz.tz_convert("Europe/Berlin").date
    src = hz.where(local == day.date(), hz - DAY)
    load = load_tso.reindex(src).to_numpy(dtype=float, copy=True)
    for k in (1, 2):  # remaining gaps: the same hour k days earlier
        gap = np.isnan(load)
        if gap.any():
            load[gap] = load_tso.reindex(src[gap] - k * DAY).to_numpy()
    in_d = hz.normalize() == day
    load[in_d] = load_d.reindex(hz[in_d]).to_numpy()
    return load


def horizon_res(res_d: pd.Series, res_prev: pd.Series | None, hz: pd.DatetimeIndex, day):
    """Own RES over the horizon (`res_d`: own RES of D; `res_prev`: of D-1, or None)."""
    res = np.full(len(hz), np.nan)
    for i, h in enumerate(hz):
        if h.normalize() == day:
            cands = [(res_d, h)]
        elif h < day:  # UTC 22-23 of D-1
            cands = [(res_prev, h), (res_d, h + DAY)]
        else:  # UTC 00 of D+1
            cands = [(res_d, h - DAY)]
        for s, t in cands:
            v = np.nan if s is None else s.get(t, np.nan)
            if np.isfinite(v):
                res[i] = v
                break
    return res


def build_inputs(
    delivery, prices, dataset, load_d, res_d, res_prev, context=CONTEXT, gate_load=None
):
    """Model inputs for `delivery`: (context prices, covariates [2, context + HORIZON],
    kept horizon hours, keep mask). Raises when a horizon covariate is missing (t0 would
    read a NaN over the horizon as 0). `gate_load`: optional pre-gate TSO load series
    from cache filling local day D hours absent from `dataset`."""
    o = origin_of(delivery)
    ctx = pd.date_range(o - context * H, periods=context, freq="1h")
    hz = pd.date_range(o, periods=HORIZON, freq="1h")
    keep = hz.normalize() == delivery
    ctx_prices = prices.reindex(ctx).to_numpy(np.float32)
    load_c = dataset["load_forecast_mw"].reindex(ctx).to_numpy(dtype=float)
    res_c = dataset[RES_COLS].sum(axis=1, min_count=len(RES_COLS)).reindex(ctx).to_numpy()
    load_src = (
        dataset["load_forecast_mw"].combine_first(gate_load)
        if gate_load is not None
        else dataset["load_forecast_mw"]
    )
    load_h = horizon_load(load_src, load_d, hz, delivery)
    res_h = horizon_res(res_d, res_prev, hz, delivery)
    if np.isnan(load_h).any() or np.isnan(res_h).any():
        raise RuntimeError(f"horizon covariates incomplete for {delivery:%Y-%m-%d}")
    rl = np.concatenate([load_c - res_c, load_h - res_h])
    hol = (holiday_share(ctx.append(hz), 0).to_numpy() >= 1.0).astype(float)
    cov = np.stack([rl, hol]).astype(np.float32)
    return ctx_prices, cov, hz[keep], keep


def logged(out_dir: Path, delivery: pd.Timestamp) -> bool:
    """Whether standing morning (non-evening) rows of zero-shot t0 exist for `delivery`."""
    parts = sorted((Path(out_dir) / LOG_DIR).glob("*.parquet"))
    if not parts:
        return False
    log = pd.concat([pd.read_parquet(p) for p in parts])
    log = log[~log.index.duplicated(keep="last")]
    rows = log[log.index.normalize() == delivery]
    if len(rows) != 24:
        return False
    return not ("evening" in rows.columns and rows["evening"].eq(True).any())


def load_model():
    import torch
    from t0 import T0Forecaster

    return T0Forecaster.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(torch.device("cpu")).eval()


def forecast_day(
    model, delivery, prices, dataset, load_d, res_d, res_prev, gate_load=None
) -> pd.DataFrame:
    """24 UTC hourly rows for `delivery`: t0's 21 quantile levels plus the median."""
    ctx, cov, hours, keep = build_inputs(
        delivery, prices, dataset, load_d, res_d, res_prev, gate_load=gate_load
    )
    fc = model.predict(
        ctx[None], horizon=HORIZON, quantile_levels=LEVELS, future_covariates=cov[None]
    )
    q = fc.quantiles.float().cpu().numpy()[0]  # [HORIZON, 21]
    out = pd.DataFrame(q[keep], index=hours, columns=Q_NAMES)
    out["median"] = out["q50"]
    return out


def t0_step(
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
    evening: bool = False,
    model=None,
) -> pd.DataFrame | None:
    """Shadow t0 forecast for `delivery`, appended to the t0 log; the logged rows, or None
    on failure. Never raises.

    `evening`: the 21:35 UTC edition, on its inputs as given (12Z own RES, DE load
    surrogate); the rows are flagged like the nets log's. The context prices end at local
    midnight of D, cleared by then in either edition.
    """
    try:
        t = time.perf_counter()
        prev = delivery - DAY
        try:  # own RES of D-1 as the D-2 morning run made it (TSO RES cut at its gate)
            seen = dataset[dataset.index < prev - 2 * H]
            res_prev = own_res_total(own_res_parts(features, seen, cache_dir, prev))
        except Exception as e:  # noqa: BLE001 - a fallback exists for these two hours
            log.info(
                "t0: own RES of %s unavailable (%s); D's own RES + 24 h used",
                f"{prev:%Y-%m-%d}",
                e,
            )
            res_prev = None
        if model is None:
            model = load_model()
        gate_load = (
            entsoe_de_series(cache_dir, "load_forecast_mw", start=delivery - 7 * DAY)
            if not evening
            else None
        )
        rows = forecast_day(
            model,
            delivery,
            prices,
            dataset,
            load_d,
            own_res_total(res_parts),
            res_prev,
            gate_load=gate_load,
        ).astype("float32")
        rows.insert(0, "generated_utc", generated_utc)
        rows.insert(1, "weather_vintage", weather_vintage)
        rows.insert(2, "load_surrogate", bool(load_surrogate))
        rows.insert(3, "evening", bool(evening))
        rows.index.name = "t"
        _write_partitions(Path(out_dir) / LOG_DIR, rows)
        log.info("t0 shadow: %s logged in %.0f s", f"{delivery:%Y-%m-%d}", time.perf_counter() - t)
        return rows
    except Exception as e:  # noqa: BLE001 - shadow path: nothing here may cost LEAR the day
        log.warning("::warning::t0 shadow step failed (%s: %s)", type(e).__name__, e)
        return None
