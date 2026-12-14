"""Covariate row registry and the evaluation-day builder for t0-beta (train and eval share it).

Needs only numpy, pandas, torch and tfc-t0 (no pred_el_prices import) and the evaluation
inputs (wide.parquet, own_res.parquet, diag.json). Conventions follow production
t0_shadow.py:

- origin = Berlin-local midnight starting local day D (UTC 23:00/22:00 of D-1), the first
  hour not cleared at the D-1 12:00 CET gate; context = CONTEXT prices before it; horizon
  26 h, of which the 24 UTC hours of D are kept.
- FUTURE rows (variate_type 2, bidirectional, span context + horizon) must be KNOWN over
  the horizon at the gate. HISTORICAL rows (variate_type 1, causal) carry context only:
  the horizon cells and every context hour not yet published at the gate are MISSING.
- NaN in a FUTURE row over the horizon: tfc-t0 0.5.0 masks it MISSING (value 0), i.e. the
  model silently loses the row for those hours -> RuntimeError guard per row (the day is
  then skipped and the reason recorded). Context NaN keep the package default (MISSING).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from t0 import MaskType, TimeSeries, VariateType

LEVELS = [0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]
Q_NAMES = [f"q{round(q * 100):02d}" for q in LEVELS]
CONTEXT = 8192
HORIZON = 26
H = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
# actuals (load, generation per type) are published ~1 h after the hour ends; known at the
# gate (cutoff D-1 10:00 UTC) = hours starting <= D-1 08:00 UTC
ACT_CUTOFF_H = 10
ACT_PUBLISH_LAG_H = 2
PERM_SEED = 20261030
NEIGHBOURS = ["fr", "nl", "be", "at", "pl", "cz", "ch", "dk_1", "dk_2"]


@dataclass(frozen=True)
class Row:
    kind: str  # "future" | "historical"
    ctx: str  # wide.parquet column for the context hours
    hz: str  # horizon rule: same | load | own:<part> | rl_own | const_d | masked
    gate_safe: bool = True
    note: str = ""


ROWS: dict[str, Row] = {
    "rl": Row("future", "rl_tso", "rl_own", note="ctx TSO load-RES; hz TSO load - own RES"),
    "hol": Row("future", "hol_fed", "same", note="federal holiday, Berlin-local day"),
    "load": Row("future", "load_tso", "load", note="TSO load; local D+1 hours from 24 h earlier"),
    "wind_on": Row("future", "wind_on_tso", "own:wind_onshore_forecast_mw", note="ctx TSO, hz own"),
    "wind_off": Row("future", "wind_off_tso", "own:wind_offshore_forecast_mw", note="ctx TSO, hz own"),
    "solar": Row("future", "solar_tso", "own:solar_forecast_mw", note="ctx TSO, hz own"),
    "ttf": Row("future", "ttf", "const_d", note="last settlement <= D-2, flat over horizon"),
    "eua": Row("future", "eua", "const_d", note="last settlement <= D-2, flat over horizon"),
    "api2": Row("future", "api2", "const_d", note="not trained on"),
    "sat": Row("future", "dow_sat", "same"),
    "sun": Row("future", "dow_sun", "same"),
    "mon": Row("future", "dow_mon", "same"),
    "bridge": Row("future", "bridge", "same", note="working day between federal holiday and weekend"),
    "nb_sum": Row("future", "nb_load_sum", "load", note="sum of 9 neighbour TSO load forecasts"),
    **{f"nb_{z}": Row("future", f"load_{z}", "load") for z in NEIGHBOURS},
    "out_de": Row("future", "unavail_de_dispatchable_mw", "same", gate_safe=False,
                  note="outage approximation from latest message versions: not gate-safe"),
    "out_fr": Row("future", "unavail_fr_nuclear_mw", "same", gate_safe=False,
                  note="outage approximation from latest message versions: not gate-safe"),
    **{
        f"h_{c}": Row("historical", f"act_{c}", "masked", note="actual, hours after gate cutoff MISSING")
        for c in ["load", "wind_on", "wind_off", "solar", "lignite", "hard_coal", "gas",
                  "biomass", "hydro", "pumped_net"]
    },
    "h_tso_wind_on": Row("historical", "wind_on_tso", "masked", note="TSO RES forecast, context only"),
    "h_tso_wind_off": Row("historical", "wind_off_tso", "masked", note="TSO RES forecast, context only"),
    "h_tso_solar": Row("historical", "solar_tso", "masked", note="TSO RES forecast, context only"),
}

B0 = ["rl", "hol"]
PARTS = ["load", "wind_on", "wind_off", "solar"]
H_ACT = ["h_load", "h_wind_on", "h_wind_off", "h_solar", "h_lignite", "h_hard_coal", "h_gas",
         "h_biomass", "h_hydro", "h_pumped_net"]
ARMS: dict[str, list[str]] = {
    "B0": B0,
    "S1": [*PARTS, "hol"],
    "S2": [*B0, *PARTS],
    "F_ttf": [*B0, "ttf"],
    "F_eua": [*B0, "eua"],
    "F_api2": [*B0, "api2"],
    "F_all": [*B0, "ttf", "eua"],
    "K_cal": [*B0, "sat", "sun", "mon", "bridge"],
    "N_sum": [*B0, "nb_sum"],
    "N_all": [*B0, *[f"nb_{z}" for z in NEIGHBOURS]],
    "N_core": [*B0, "nb_be", "nb_at", "nb_pl", "nb_cz", "nb_ch"],  # zones aligned with DE
    "O_out": [*B0, "out_de", "out_fr"],
    "H_act": [*B0, *H_ACT],
    "H_act4": [*B0, "h_load", "h_wind_on", "h_wind_off", "h_solar"],
    "H_tso": [*B0, "h_tso_wind_on", "h_tso_wind_off", "h_tso_solar"],
    "CTRL_perm": B0,  # rows permuted in time by whole 24-h blocks (fixed seed)
}
PERMUTED = {"CTRL_perm"}


def origin_of(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(day.date()).tz_localize("Europe/Berlin").tz_convert("UTC")


def local_date(idx: pd.DatetimeIndex) -> np.ndarray:
    return idx.tz_convert("Europe/Berlin").date


class Inputs:
    """Evaluation inputs: wide.parquet (hourly UTC), own_res.parquet, diag.json."""

    def __init__(self, d: Path):
        self.wide = pd.read_parquet(d / "wide.parquet")
        self.wide.index = self.wide.index.as_unit("ns")
        steps = np.diff(self.wide.index.asi8)
        if not (steps == 3_600_000_000_000).all():
            raise SystemExit("wide.parquet index is not a regular hourly grid")
        self.t0 = self.wide.index[0]
        self.cols = {c: self.wide[c].to_numpy(dtype=float) for c in self.wide.columns}
        own = pd.read_parquet(d / "own_res.parquet")
        self.own = {
            col: {(dd, t): v for dd, t, v in zip(own["delivery_day"], own.index, own[col], strict=True)}
            for col in ["own_res", "wind_onshore_forecast_mw", "wind_offshore_forecast_mw",
                        "solar_forecast_mw"]
        }
        diag = json.loads((d / "diag.json").read_text(encoding="utf-8"))
        self.failed_cols = {k for k, r in diag.get("fuels", {}).items() if r["status"] == "FAIL"}

    def get(self, col: str, idx: pd.DatetimeIndex) -> np.ndarray:
        """Values of `col` at the hours `idx` (NaN outside the grid): reindex, positionally."""
        pos = (idx.as_unit("ns").asi8 - self.t0.value) // 3_600_000_000_000
        arr = self.cols[col]
        ok = (pos >= 0) & (pos < len(arr))
        out = np.full(len(idx), np.nan)
        out[ok] = arr[pos[ok]]
        return out

    # --- horizon rules
    def h_load(self, col, hz, day):
        src = hz.where(local_date(hz) == day.date(), hz - DAY)
        v = self.get(col, src)
        for k in (1, 2):  # remaining gaps: the same hour k days earlier
            gap = np.isnan(v)
            if gap.any():
                v[gap] = self.get(col, src[gap] - k * DAY)
        return v

    def h_own(self, part, hz, day):
        own = self.own[part]
        res = np.full(len(hz), np.nan)
        for i, h in enumerate(hz):
            if h.normalize() == day:
                cands = [(day, h)]
            elif h < day:  # UTC 22-23 of D-1: own RES of D-1 (made at the D-2 gate)
                cands = [(day - DAY, h), (day, h + DAY)]
            else:  # UTC 00 of D+1 (winter, discarded)
                cands = [(day, h - DAY)]
            for d, t in cands:
                v = own.get((d, t))
                if v is not None and np.isfinite(v):
                    res[i] = v
                    break
        return res

    def row(self, rid, ctx, hz, day):
        r = ROWS[rid]
        c = self.get(r.ctx, ctx)
        if r.kind == "historical":
            if r.ctx.startswith("act_"):
                known_until = day - DAY + (ACT_CUTOFF_H - ACT_PUBLISH_LAG_H) * H
                c[ctx > known_until] = np.nan  # not published at the gate
            return np.concatenate([c, np.full(len(hz), np.nan)])
        if r.hz == "same":
            h = self.get(r.ctx, hz)
        elif r.hz == "load":
            h = self.h_load(r.ctx, hz, day)
        elif r.hz == "rl_own":
            h = self.h_load("load_tso", hz, day) - self.h_own("own_res", hz, day)
        elif r.hz.startswith("own:"):
            h = self.h_own(r.hz[4:], hz, day)
        elif r.hz == "const_d":  # value in force at D 00 UTC = last settlement <= D-2
            h = np.full(len(hz), self.get(r.ctx, pd.DatetimeIndex([day]))[0])
        else:
            raise ValueError(f"unknown horizon rule {r.hz}")
        if np.isnan(h).any():  # t0 would mask the row over these horizon hours
            raise RuntimeError(f"row {rid}: {int(np.isnan(h).sum())} NaN horizon hours")
        return np.concatenate([c, h])


def permute_days(cov: np.ndarray, day: pd.Timestamp) -> np.ndarray:
    """Negative control: permute whole 24-h blocks (aligned to the horizon end, so the
    diurnal phase is kept) along time, the same permutation for every row."""
    n = cov.shape[1] // 24
    rng = np.random.default_rng(PERM_SEED + day.toordinal())
    perm = rng.permutation(n)
    tail = cov[:, cov.shape[1] - 24 * n :].reshape(cov.shape[0], n, 24)[:, perm].reshape(cov.shape[0], -1)
    return np.concatenate([cov[:, : cov.shape[1] - 24 * n], tail], axis=1)


def build_day(inp: Inputs, rows: list[str], day, context, permuted):
    o = origin_of(day)
    ctx = pd.date_range(o - context * H, periods=context, freq="1h")
    hz = pd.date_range(o, periods=HORIZON, freq="1h")
    keep = hz.normalize() == day
    assert keep.sum() == 24, day
    prices = inp.get("price", ctx).astype(np.float32)
    fut = [r for r in rows if ROWS[r].kind == "future"]
    hist = [r for r in rows if ROWS[r].kind == "historical"]
    f = np.stack([inp.row(r, ctx, hz, day) for r in fut]) if fut else None
    h = np.stack([inp.row(r, ctx, hz, day) for r in hist]) if hist else None
    if permuted and f is not None:
        f = permute_days(f, day)
    if h is not None and not np.isnan(h[:, context:]).all():
        raise RuntimeError("historical row carries horizon values")  # leak guard
    ctx_nan = int(np.isnan(prices).sum())
    for a in (f, h):
        if a is not None:
            ctx_nan += int(np.isnan(a[:, :context]).sum())
    return prices, f, h, hz[keep], keep, ctx_nan


def to_timeseries(prices: np.ndarray, fut: np.ndarray | None, hist: np.ndarray | None) -> TimeSeries:
    """Batch input with HISTORICAL rows, row order as TimeSeries.from_array (all targets,
    then all futures) plus all historicals; one group per sample."""
    b, t = prices.shape
    width = t + HORIZON
    vals, masks, groups, types = [], [], [], []

    def add(x: np.ndarray, vtype: int, horizon_mask: int | None):
        x = torch.as_tensor(x, dtype=torch.float32)
        n = x.shape[1]
        rows = x.reshape(b * n, -1)
        if horizon_mask is not None:  # target rows: context only, horizon WITHHELD
            rows = torch.cat([rows, torch.zeros(b * n, HORIZON)], dim=1)
        m = torch.where(torch.isnan(rows), MaskType.MISSING, MaskType.VALID).to(torch.int8)
        if horizon_mask is not None:
            m[:, t:] = horizon_mask
        vals.append(torch.nan_to_num(rows, nan=0.0))
        masks.append(m)
        groups.append(torch.arange(b).repeat_interleave(n).unsqueeze(1).expand(b * n, width))
        types.append(torch.full((b * n, width), vtype, dtype=torch.long))

    add(prices[:, None, :], VariateType.TARGET, MaskType.WITHHELD)
    if fut is not None:
        add(fut, VariateType.FUTURE, None)
    if hist is not None:
        add(hist, VariateType.HISTORICAL, None)
    return TimeSeries(
        variates=torch.cat(vals), mask=torch.cat(masks),
        group_ids=torch.cat(groups).contiguous(), variate_type=torch.cat(types),
    )


def predict(model, chunk):
    prices = np.stack([c[1] for c in chunk])
    fut = None if chunk[0][2] is None else np.stack([c[2] for c in chunk]).astype(np.float32)
    if chunk[0][3] is None:  # future-only: the array API, as production
        kw = {} if fut is None else {"future_covariates": fut}
        fc = model.predict(prices, horizon=HORIZON, quantile_levels=LEVELS, **kw)
    else:
        hist = np.stack([c[3] for c in chunk]).astype(np.float32)
        device = next(model.parameters()).device
        fc = model.predict(to_timeseries(prices, fut, hist).to(device), horizon=HORIZON,
                           quantile_levels=LEVELS)
    return fc.quantiles.float().cpu().numpy()  # [B, HORIZON, 21]
