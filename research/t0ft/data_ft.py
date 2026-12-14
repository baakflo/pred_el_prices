"""Training-origin dataset for fine-tuning t0-beta.

One sample = one delivery day D of one zone, built like cov_rows.build_day for arm B0:
origin = Berlin-local midnight of D (UTC 22:00/23:00 of D-1); context = the CONTEXT hours
before it; horizon 26 h, of which the 24 UTC hours of D are the scored ("kept") hours.
Rows: target price (context only, horizon WITHHELD) + FUTURE rows [rl, hol] spanning
context + horizon:
  rl  context = TSO load - TSO RES (DE) / dataset rl_<zone>_mw (neighbours);
      horizon = TSO load by the load rule (local D hours as published, the local D+1 hours
      from 24 h earlier, remaining gaps 1-2 days back) - horizon RES (rule below)
  hol federal-holiday flag of the Berlin-local day (DE: features.holidays; neighbours: the
      built-in national calendar below), the same over context and horizon.
Horizon RES rule (cov_rows.Inputs.h_own on a continuous series): hours up to UTC D 23:00
take the value at that hour, the winter-only step at UTC D+1 00:00 the value 24 h earlier.
Sources (--horizon-res): tso = TSO day-ahead RES (what history has); own = own RES (00Z ENS
model, production) where available, else the day is dropped; mixed (default) = own where
the whole horizon has it, else TSO. --res-noise sigma multiplies TSO-sourced horizon RES by
max(0, 1 + sigma * e_t), e_t a unit-variance AR(1) with the measured hourly persistence rho,
to mimic own-RES error on days where history only has the TSO forecast.

Row sets (--rows): any cov_rows arm, "ALL", "FK", "NOFUEL", or a comma list of row ids.
The rows are cov_rows.ROWS (one registry for train and eval); the training builder applies
each row's horizon rule to the continuous train series:
  same      the value at the horizon hour (calendar flags)
  load      the load rule above (load, nb_sum, nb_<zone>)
  own:<p>   horizon RES part p by the RES rule and the origin's RES source (own part where
            the origin is "own", else the TSO part times the SAME noise/bias factor as the
            rl row's RES, so the parts always add up to the RES inside rl)
  const_d   the gate-safe fuel value at D 00 UTC (last settlement <= D-2), flat
  historical rows: context only (actuals: hours after the gate cutoff NaN), horizon NaN ->
            prepare_rollout_buffer turns it into PAD, as cov_rows.to_timeseries/predict.
A future row with a NaN horizon hour drops the origin (counted as row_nan). Per-zone row
availability (ZONE_ROW_SOURCES): fuels and weekday flags are shared, hol/bridge use the
zone's own calendar, the separate load/wind/solar parts and the neighbour-load rows are
DE-only; --zone-rows missing (default) feeds a DE-only row of a neighbour sample as fully
MISSING (NaN context + horizon), drop removes those samples.

Tight-hour weights (tight_weight != 1): each scored hour of D gets weight tight_weight if
its residual-load tightness percentile is >= TIGHT_Q, else 1 (see tight_weights). With
tight_weight = 1 (default) nothing is computed and samples carry no weights.

Two parts:
- `build` (project env): writes <out>/train_wide.parquet (hourly UTC, hard cut at
  TRAIN_END = 2025-09-30 23:00 UTC, so no evaluation hour is on disk), own RES history
  (walk-forward monthly refit of production's own_res_parts model before 2025-08-31,
  production table after) and res_stats.json (measured own-vs-TSO RES discrepancy), then
  `build-cov` (also on its own: train_wide.parquet is left untouched): <out>/train_cov.parquet
  with the series of the extra rows (TSO + own RES parts, gate-safe fuels, calendar flags,
  neighbour loads + sum, actuals), same grid, same cut.
- `FTDataset` (t0 venv: numpy/pandas + the cov_rows registry): origins, splits, samples.
  `python data_ft.py selftest [--rows ARM]` checks the no-leak assertion, the equivalence
  with cov_rows.build_day on September 2025 days, and prints sample counts.

Usage (from the repo root):
  python research/t0ft/data_ft.py build --out runs/t0-ft/inputs
  python research/t0ft/data_ft.py build-cov --out runs/t0-ft/inputs
  python research/t0ft/data_ft.py selftest --inputs runs/t0-ft/inputs --zones DE FR
  python research/t0ft/data_ft.py selftest --inputs runs/t0-ft/inputs --rows ALL
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
HORIZON = 26
H_NS = 3_600_000_000_000
DAY = pd.Timedelta(days=1)
H = pd.Timedelta(hours=1)
# last hour any train/val sample may touch (context or horizon): evaluation starts 2025-10-01
TRAIN_END = pd.Timestamp("2025-09-30 23:00", tz="UTC")
VAL_START = pd.Timestamp("2025-04-01", tz="UTC")  # internal validation 2025-04-01..2025-09-30
# refit (build --end, FTDataset/train_ft --train-end/--val-start/--val-end): a later cutoff,
# e.g. 2026-03-31 23:00 with validation 2025-10-01..2026-03-31, judged on 2026-04-01.. only.
# Defaults are the constants above.


def ts_utc(s) -> pd.Timestamp:
    t = pd.Timestamp(s)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def build_cutoff(a) -> pd.Timestamp:
    """build --end YYYY-MM-DD: last hour on disk = that day 23:00 UTC (default TRAIN_END)."""
    end = getattr(a, "end", None)
    return TRAIN_END if not end else ts_utc(end).normalize() + pd.Timedelta(hours=23)


DATA_START = pd.Timestamp("2015-01-04 23:00", tz="UTC")
ZONES = ["DE", "FR", "NL", "BE", "AT", "PL", "CZ", "CH", "DK_1", "DK_2"]
PROD_OWN_FROM = pd.Timestamp("2025-08-31", tz="UTC")  # production own-RES table starts here
OWN_MIN_HIST_D = 60  # walk-forward own RES: months with < 60 days of ENS training history -> NaN
B0_ROWS = ["rl", "hol"]
FUEL_ROWS = ("ttf", "eua")
# rows never trained on: not gate-safe (out_*) or failing the input checks (api2)
REFUSED_ROWS = {"api2"}
# tight-hour weights: percentile threshold and the trailing window of qnn_de.trailing_tightness
TIGHT_Q = 0.95
TIGHT_WINDOW_D = 365
TIGHT_MIN_D = 28


def origin_of(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(day.date()).tz_localize("Europe/Berlin").tz_convert("UTC")


# ============================================================== row sets (cov_rows registry)
def registry():
    """cov_rows.py (torch + tfc-t0 at import): the one row/arm registry for train and eval."""
    p = str(HERE)
    if p not in sys.path:
        sys.path.insert(0, p)
    import cov_rows as R

    return R


def ft_arms(R) -> dict[str, list[str]]:
    """cov_rows.ARMS plus ALL = S2 + F_all + K_cal + N_sum, FK = F_all + K_cal (the rows
    every pooled zone has) and NOFUEL = ALL without the fuel rows, in ALL's order."""
    def union(*arms):
        return list(dict.fromkeys(r for a in arms for r in R.ARMS[a]))

    all_rows = union("S2", "F_all", "K_cal", "N_sum")
    return {**R.ARMS, "ALL": all_rows, "FK": union("F_all", "K_cal"),
            "NOFUEL": [r for r in all_rows if r not in FUEL_ROWS]}


def resolve_rows(spec: str | None, train: bool = False) -> list[str]:
    """--rows: a cov_rows arm name (B0, F_all, K_cal, N_sum, S2, ...), ALL, FK, NOFUEL, or a
    comma list of row ids (optionally "name=ids"). train=True refuses rows that are not
    gate-safe or not trainable."""
    R = registry()
    assert R.B0 == B0_ROWS
    spec = spec or "B0"
    arms = ft_arms(R)
    if spec in arms:
        rows = list(arms[spec])
    else:
        ids = spec.partition("=")[2] if "=" in spec else spec
        rows = [r.strip() for r in ids.split(",") if r.strip()]
        bad = [r for r in rows if r not in R.ROWS]
        if not rows or bad:
            raise SystemExit(f"bad --rows {spec!r}: unknown {bad}; arms {list(arms)}; rows {sorted(R.ROWS)}")
    if len(set(rows)) != len(rows):
        raise SystemExit(f"--rows {spec!r} repeats a row")
    if spec in R.PERMUTED:
        raise SystemExit(f"--rows {spec}: permuted control arm, not a training row set")
    if train:
        bad = [r for r in rows if not R.ROWS[r].gate_safe or r in REFUSED_ROWS]
        if bad:
            raise SystemExit(f"--rows {spec!r}: {bad} not trainable")
    return rows


# Per-zone row sources: zone -> {row id: train column}. A row absent for a zone is not
# available there (DE-only; --zone-rows decides). rl and hol are built from ZoneArrays'
# own arrays (zone load/RES, zone holidays) for every zone. DE takes cov_rows' column
# names (ROWS[r].ctx; own:<part> horizons from "own_<part>"), so a DE sample and
# cov_rows.build_day read the same series.
SHARED_ROWS = {"ttf": "ttf", "eua": "eua", "sat": "dow_sat", "sun": "dow_sun", "mon": "dow_mon"}
ZONE_ROW_SOURCES: dict[str, dict[str, str]] = {
    z: {**SHARED_ROWS, "bridge": f"bridge_{z}"} for z in ZONES if z != "DE"
}


# ============================================================== national holidays (zones)
def _national_holidays(zone: str, year: int) -> set:
    """Approximate national public holidays (no regional ones) for the neighbour zones;
    only used as the `hol` row of pooled training samples, never in production."""
    from datetime import date, timedelta

    from dateutil.easter import easter

    e = easter(year)

    def d(m, dd):
        return date(year, m, dd)

    def ed(k):
        return e + timedelta(days=k)

    common = {d(1, 1), d(12, 25)}
    z = zone.upper()
    if z == "FR":
        s = {ed(1), d(5, 1), d(5, 8), ed(39), ed(50), d(7, 14), d(8, 15), d(11, 1), d(11, 11)}
    elif z == "NL":
        s = {ed(1), d(4, 27) if year >= 2014 else d(4, 30), ed(39), ed(50), d(12, 26)}
        if year % 5 == 0:
            s.add(d(5, 5))
    elif z == "BE":
        s = {ed(1), d(5, 1), ed(39), ed(50), d(7, 21), d(8, 15), d(11, 1), d(11, 11)}
    elif z == "AT":
        s = {d(1, 6), ed(1), d(5, 1), ed(39), ed(50), ed(60), d(8, 15), d(10, 26), d(11, 1),
             d(12, 8), d(12, 26)}
    elif z == "PL":
        s = {d(1, 6), ed(1), d(5, 1), d(5, 3), ed(60), d(8, 15), d(11, 1), d(11, 11), d(12, 26)}
        if year >= 2025:
            s.add(d(12, 24))
    elif z == "CZ":
        s = {ed(-2), ed(1), d(5, 1), d(5, 8), d(7, 5), d(7, 6), d(9, 28), d(10, 28), d(11, 17),
             d(12, 24), d(12, 26)}
    elif z == "CH":
        s = {ed(-2), ed(1), ed(39), ed(50), d(8, 1), d(12, 26)}
    elif z in ("DK_1", "DK_2"):
        s = {ed(-3), ed(-2), ed(1), ed(39), ed(50), d(12, 24), d(12, 26)}
        if year <= 2023:
            s.add(ed(26))  # Great Prayer Day, abolished from 2024
    else:
        raise ValueError(zone)
    return common | s


def zone_holiday_flag(zone: str, idx: pd.DatetimeIndex) -> np.ndarray:
    local = idx.tz_convert("Europe/Berlin")
    years = sorted(set(local.year))
    hol = set().union(*(_national_holidays(zone, y) for y in years))
    return np.array([x in hol for x in local.date], dtype=float)


def zone_bridge_flag(zone: str, idx: pd.DatetimeIndex) -> np.ndarray:
    """cov_series.calendar's bridge rule on the zone's national holidays: a working
    day squeezed between a holiday and a weekend (Berlin-local days)."""
    local = idx.tz_convert("Europe/Berlin")
    days = pd.DatetimeIndex(sorted(set(local.date)))
    span = pd.date_range(days[0] - DAY, days[-1] + DAY)
    hol = set().union(*(_national_holidays(zone, y) for y in sorted(set(span.year))))
    fed = pd.Series([d in hol for d in span.date], index=span.date)
    wkend = pd.Series(span.dayofweek >= 5, index=span.date)
    off = fed | wkend
    prev_off, next_off = off.shift(1, fill_value=False), off.shift(-1, fill_value=False)
    prev_fed, next_fed = fed.shift(1, fill_value=False), fed.shift(-1, fill_value=False)
    prev_we, next_we = wkend.shift(1, fill_value=False), wkend.shift(-1, fill_value=False)
    bridge = ~off & prev_off & next_off & ((prev_fed & next_we) | (prev_we & next_fed))
    return bridge.reindex(pd.Index(local.date)).to_numpy().astype(float)


# ============================================================== tightness (tight-hour weights)
def trailing_pct(arr: np.ndarray, t0_ns: int, day: pd.Timestamp, x: np.ndarray,
                 window_days: int = TIGHT_WINDOW_D, min_days: int = TIGHT_MIN_D) -> np.ndarray:
    """qnn_de.trailing_tightness "pct" of the values x (hours of UTC day `day`) against the
    hourly series arr (regular grid starting at t0_ns): share of the finite values in UTC
    days D-window .. D-1, without D-1 22:00-23:00 UTC, that are <= x. The window ends at
    D-1 21:00 UTC, so nothing published after the gate enters it. NaN when the window holds
    fewer than min_days x 24 - 2 values, or where x is NaN."""
    lo = ((day - window_days * DAY).value - t0_ns) // H_NS
    hi = ((day - 2 * H).value - t0_ns) // H_NS
    w = arr[max(lo, 0) : max(hi, 0)]
    w = np.sort(w[np.isfinite(w)])
    x = np.asarray(x, float)
    if len(w) < min_days * 24 - 2:
        return np.full(len(x), np.nan)
    pct = np.searchsorted(w, x, side="right") / len(w)
    return np.where(np.isfinite(x), pct, np.nan)


# ============================================================== build (project env)
def own_res_walk_forward(features, dataset, cache_dir, lo, hi, min_hist_days=OWN_MIN_HIST_D):
    """Own RES total (the sum of the parts below, NaN unless all three parts exist)."""
    from pred_el_prices.daily_forecast import RES_TARGETS

    parts = own_res_walk_forward_parts(features, dataset, cache_dir, lo, hi, min_hist_days)
    return parts.sum(axis=1, min_count=len(RES_TARGETS))


def own_res_walk_forward_parts(features, dataset, cache_dir, lo, hi, min_hist_days=OWN_MIN_HIST_D):
    """Production's own_res_parts model (HGB per RES target on capacity factors, 00Z ENS
    features + hour + doy), refit once per month on everything before the month (minus the
    2 h production cut) instead of once per day. Out-of-sample by construction."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    from pred_el_prices.daily_forecast import RES_TARGETS
    from pred_el_prices.pipeline.capacity import hourly_capacity

    targets = dataset[list(RES_TARGETS)].dropna()
    usable = features.index.intersection(targets.index)
    out = pd.DataFrame(index=features.index[(features.index >= lo) & (features.index <= hi)],
                       columns=list(RES_TARGETS), dtype=float)
    months = pd.date_range(lo.normalize().replace(day=1), hi, freq="MS")
    for m0 in months:
        m1 = m0 + pd.offsets.MonthBegin(1)
        pred_idx = out.index[(out.index >= m0) & (out.index < m1)]
        train_idx = usable[usable < m0 - pd.Timedelta(hours=2)]
        n_days = train_idx.normalize().nunique()
        if len(pred_idx) == 0 or n_days < min_hist_days:
            print(f"  own RES {m0:%Y-%m}: {n_days} history days -> skipped", flush=True)
            continue
        cap = hourly_capacity(cache_dir, train_idx.union(pred_idx))

        def design(idx):
            x = features.loc[idx].drop(columns=["run_date"])
            x["hour"] = idx.hour
            x["doy"] = idx.dayofyear
            return x

        for target, cap_col in RES_TARGETS.items():
            cf = targets[target].loc[train_idx] / cap[cap_col].loc[train_idx].values
            m = HistGradientBoostingRegressor(random_state=0).fit(design(train_idx), cf)
            out.loc[pred_idx, target] = np.clip(m.predict(design(pred_idx)), 0.0, None) * cap[cap_col].loc[pred_idx].values
        print(f"  own RES {m0:%Y-%m}: fit on {n_days} days, {len(pred_idx)} h", flush=True)
    return out


def res_stats(own: pd.Series, tso: pd.Series, label: str) -> dict:
    """Own-vs-TSO RES discrepancy on the hours both exist: rel = own/tso - 1."""
    j = pd.concat({"own": own, "tso": tso}, axis=1).dropna()
    j = j[j["tso"] > 500.0]  # ratio is meaningless near zero total RES (never happens in DE)
    rel = j["own"] / j["tso"] - 1.0
    diff = j["own"] - j["tso"]
    day = rel.groupby(rel.index.normalize()).transform("mean")
    lag1 = rel.groupby(rel.index.normalize()).apply(lambda s: s.autocorr(1)).mean()
    mad = float(np.median(np.abs(rel - rel.median())) * 1.4826)
    return {
        "label": label, "hours": len(j),
        "span": [str(j.index.min()), str(j.index.max())],
        "mae_mw": round(float(diff.abs().mean()), 1), "bias_mw": round(float(diff.mean()), 1),
        "mean_tso_mw": round(float(j["tso"].mean()), 1),
        "rel_mean": round(float(rel.mean()), 4), "rel_std": round(float(rel.std()), 4),
        "rel_robust_std": round(mad, 4),
        "rel_day_mean_std": round(float(day.groupby(day.index.normalize()).first().std()), 4),
        "rel_within_day_std": round(float((rel - day).std()), 4),
        "rel_lag1_autocorr_within_day": round(float(lag1), 4),
    }


def build(a):
    from pred_el_prices.daily_forecast import RES_TARGETS, site_prices
    from pred_el_prices.features.dataset import NEIGHBOUR_ZONES, build_dataset
    from pred_el_prices.features.holidays import holiday_share
    from pred_el_prices.pipeline import cache
    from pred_el_prices.pipeline.entsoe import resample_hourly

    a.out.mkdir(parents=True, exist_ok=True)
    cutoff = build_cutoff(a)
    idx = pd.date_range(DATA_START, cutoff, freq="1h")
    ds, _ = build_dataset(a.cache_dir)
    w = pd.DataFrame(index=idx)
    w.index.name = "time"
    # DE: the same base series as the evaluation inputs (wide.parquet)
    w["price"] = site_prices(a.cache_dir).reindex(idx)
    w["load_tso"] = ds["load_forecast_mw"].reindex(idx)
    res_cols = list(RES_TARGETS)
    w["res_tso"] = ds[res_cols].sum(axis=1, min_count=len(res_cols)).reindex(idx)
    w["hol_fed"] = (holiday_share(idx, 0).to_numpy() >= 1.0).astype(float)

    # own RES: production table (2025-08-31..) over walk-forward (2024-.. 2025-08-30)
    feats = pd.read_parquet(a.features)
    print("own RES walk-forward (monthly refit):", flush=True)
    wf_parts = own_res_walk_forward_parts(feats, ds, a.cache_dir, feats.index.min(), cutoff)
    wf = wf_parts.sum(axis=1, min_count=len(res_cols))
    own_tab = prod_own_table(a.prod_own_res)
    prod = own_tab["own_res"].astype(float)
    w["own_res"] = wf.reindex(idx)
    w["own_src"] = np.where(w["own_res"].notna(), 1.0, 0.0)
    p = prod.reindex(idx)
    sel = p.notna() & (idx >= PROD_OWN_FROM)
    w.loc[sel, "own_res"] = p[sel]
    w.loc[sel, "own_src"] = 2.0

    for z in NEIGHBOUR_ZONES:
        pz = cache.load(a.cache_dir, f"entsoe/{z}/day_ahead_prices")
        w[f"price_{z}"] = resample_hourly(pz)["price_eur_mwh"].reindex(idx) if not pz.empty else np.nan
        w[f"load_{z}"] = ds[f"load_{z.lower()}_mw"].reindex(idx) if f"load_{z.lower()}_mw" in ds else np.nan
        w[f"rl_{z}"] = ds[f"rl_{z.lower()}_mw"].reindex(idx) if f"rl_{z.lower()}_mw" in ds else np.nan
        w[f"hol_{z}"] = zone_holiday_flag(z, idx)
    assert w.index.max() <= cutoff
    w.to_parquet(a.out / "train_wide.parquet")

    # discrepancy: production own RES vs TSO over the evaluation inputs (the reference),
    # and the walk-forward history vs TSO (what mixed mode feeds in training)
    ev = pd.read_parquet(a.eval_inputs / "wide.parquet")
    ev_own = pd.read_parquet(a.eval_inputs / "own_res.parquet")
    ev_own = ev_own[ev_own.index.normalize() == ev_own["delivery_day"]]["own_res"]
    ev_own = ev_own[~ev_own.index.duplicated(keep="last")]
    if cutoff != TRAIN_END:  # refit: noise stats from production hours <= the cutoff only
        ev_own = ev_own[ev_own.index <= cutoff]
    stats = {
        "production_eval_year": res_stats(ev_own, ev["res_tso"], "production own RES 2025-08-31.."
                                          + ("2026-09" if cutoff == TRAIN_END else str(cutoff.date()))),
        "walk_forward_train": res_stats(w.loc[w["own_src"] == 1, "own_res"], w["res_tso"],
                                        "walk-forward own RES (monthly refit), train range"),
        "walk_forward_train_from_2024_09": res_stats(
            w.loc[(w["own_src"] == 1) & (w.index >= "2024-09-01"), "own_res"], w["res_tso"],
            "walk-forward own RES, 2024-09..2025-08"),
    }
    ref = stats["production_eval_year"]
    stats["noise_default"] = {
        "sigma": ref["rel_std"], "rho": ref["rel_lag1_autocorr_within_day"],
        "note": "sigma = std of own/TSO - 1 per hour (production own RES, eval-year inputs); "
        "rho = mean within-day lag-1 autocorrelation of that ratio",
    }
    nan = {c: int(v) for c, v in w.isna().sum().items() if v}
    meta = {"span": [str(idx[0]), str(idx[-1])], "train_end": str(cutoff), "rows": len(w), "nan_hours": nan,
            "own_res_hours": {"walk_forward": int((w["own_src"] == 1).sum()),
                              "production": int((w["own_src"] == 2).sum()),
                              "first_own": str(w["own_res"].first_valid_index())},
            "res_stats": stats}
    (a.out / "res_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    (a.out / "build_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    build_cov(a, ds=ds, wf_parts=wf_parts)


def prod_own_table(path: Path) -> pd.DataFrame:
    """Production own-RES table as a continuous series: each UTC hour from its own delivery
    day, duplicates -> last."""
    t = pd.read_parquet(path)
    t = t[t.index.normalize() == t["delivery_day"]]
    return t[~t.index.duplicated(keep="last")]


def build_cov(a, ds=None, wf_parts=None):
    """train_cov.parquet: the extra row series on the train_wide grid, cut at TRAIN_END,
    with cov_series' definitions (fuels: NaN/zero source rows dropped before the 2-day-lag
    ffill; calendar flags; actuals) and cov_rows' column names. Own RES parts:
    walk-forward where train_wide's own RES is walk-forward, production where it is
    production (own_src), so the parts and the total share their source hour by hour."""
    from pred_el_prices.daily_forecast import RES_TARGETS
    from pred_el_prices.features.dataset import NEIGHBOUR_ZONES, build_dataset

    sys.path.insert(0, str(HERE))
    import cov_series as CS

    w = pd.read_parquet(a.out / "train_wide.parquet")
    idx = w.index
    cutoff = build_cutoff(a)
    if idx.max() > cutoff:
        raise SystemExit(f"train_wide reaches {idx.max()} > --end cutoff {cutoff}")
    if ds is None:
        ds, _ = build_dataset(a.cache_dir)
    c = pd.DataFrame(index=idx)
    c.index.name = "time"
    for src, dst in (("wind_onshore_forecast_mw", "wind_on_tso"),
                     ("wind_offshore_forecast_mw", "wind_off_tso"),
                     ("solar_forecast_mw", "solar_tso")):
        c[dst] = ds[src].reindex(idx)
    if wf_parts is None:
        feats = pd.read_parquet(a.features)
        print("own RES parts walk-forward (monthly refit):", flush=True)
        wf_parts = own_res_walk_forward_parts(feats, ds, a.cache_dir, feats.index.min(), cutoff)
    own_tab = prod_own_table(a.prod_own_res)
    src = w["own_src"].to_numpy()
    for col in RES_TARGETS:
        v = wf_parts[col].reindex(idx).to_numpy(float).copy()
        v[src == 0] = np.nan
        prod = own_tab[col].astype(float).reindex(idx).to_numpy()
        v[src == 2] = prod[src == 2]
        c[f"own_{col}"] = v
    parts_sum = c[[f"own_{k}" for k in RES_TARGETS]].sum(axis=1, min_count=len(RES_TARGETS))
    d_own = (parts_sum - w["own_res"]).abs()
    fu = CS.gate_safe_fuels(a.cache_dir, idx)
    for f in ("ttf", "eua"):  # api2 is not trained on
        c[f] = fu[f]
        c[f"fuel_stale_{f}_d"] = fu[f"fuel_stale_{f}_d"]
    cal = CS.calendar(idx)
    for k in ("dow_sat", "dow_sun", "dow_mon", "bridge"):
        c[k] = cal[k]
    hol_mismatch = int((cal["hol_fed"].to_numpy() != w["hol_fed"].to_numpy()).sum())
    for z in ZONES:
        if z != "DE":
            c[f"bridge_{z}"] = zone_bridge_flag(z, idx)
    zl = []
    for z in NEIGHBOUR_ZONES:
        lz = f"load_{z.lower()}_mw"
        if lz in ds.columns:
            c[f"load_{z.lower()}"] = ds[lz].reindex(idx)
            zl.append(f"load_{z.lower()}")
    c["nb_load_sum"] = c[zl].sum(axis=1, min_count=len(zl))
    c = c.join(CS.actuals(a.cache_dir, idx))
    assert c.index.max() <= cutoff and c.index.equals(idx)
    c.to_parquet(a.out / "train_cov.parquet")
    meta = {
        "span": [str(idx[0]), str(idx[-1])], "columns": list(c.columns),
        "first_valid": {k: str(c[k].first_valid_index()) for k in c.columns},
        "nan_hours": {k: int(v) for k, v in c.isna().sum().items() if v},
        "own_parts_sum_vs_own_res_max_abs_mw": float(d_own.max()) if d_own.notna().any() else None,
        "own_parts_sum_nan_where_own_res": int((parts_sum.isna() & w["own_res"].notna()).sum()),
        "calendar_hol_fed_vs_train_wide_mismatch_h": hol_mismatch,
        "nb_load_sum_zones": zl,
    }
    (a.out / "build_cov_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


# ============================================================== dataset (t0 venv)
@dataclass
class Origin:
    zone: str
    day: pd.Timestamp
    split: str  # train | val
    res_src: str  # own | tso
    weight: float


class ZoneArrays:
    """Hourly arrays of one zone on the train_wide grid (positional access)."""

    def __init__(self, w: pd.DataFrame, zone: str, cov: pd.DataFrame | None = None):
        self.zone = zone
        self.t0 = w.index[0].value
        self.n = len(w)
        self._frames = (w, cov)
        self._cols: dict[str, np.ndarray] = {}
        if zone == "DE":
            self.price = w["price"].to_numpy(float)
            self.load = w["load_tso"].to_numpy(float)
            self.res = w["res_tso"].to_numpy(float)
            self.own = w["own_res"].to_numpy(float)
            self.hol = w["hol_fed"].to_numpy(float)
        else:
            self.price = w[f"price_{zone}"].to_numpy(float)
            self.load = w[f"load_{zone}"].to_numpy(float)
            self.res = self.load - w[f"rl_{zone}"].to_numpy(float)
            self.own = np.full(self.n, np.nan)
            self.hol = w[f"hol_{zone}"].to_numpy(float)
        self.rl_ctx = self.load - self.res
        self.local_ord = np.array([d.toordinal() for d in w.index.tz_convert("Europe/Berlin").date])

    def col(self, name: str) -> np.ndarray:
        """A train_wide / train_cov column as a float array (cached)."""
        if name not in self._cols:
            for f in self._frames:
                if f is not None and name in f.columns:
                    self._cols[name] = f[name].to_numpy(float)
                    break
            else:
                raise SystemExit(f"column {name!r} is in neither train_wide nor train_cov.parquet "
                                 "(run `data_ft.py build-cov`)")
        return self._cols[name]

    def pos(self, t: pd.Timestamp) -> int:
        return (t.value - self.t0) // H_NS

    def take(self, arr: np.ndarray, p: np.ndarray) -> np.ndarray:
        ok = (p >= 0) & (p < self.n)
        out = np.full(len(p), np.nan)
        out[ok] = arr[p[ok]]
        return out


def _ar1(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    e = np.empty(n)
    e[0] = rng.standard_normal()
    s = np.sqrt(max(1.0 - rho * rho, 0.0))
    for i in range(1, n):
        e[i] = rho * e[i - 1] + s * rng.standard_normal()
    return e


class FTDataset:
    def __init__(self, inputs: Path, zones=("DE",), context=8192, horizon_res="mixed",
                 res_noise: float | None = None, res_rho: float | None = None,
                 res_bias: float = 0.0, train_start: str | None = None, exclude: list[str] | None = None,
                 de_weight: float = 1.0, min_ctx_valid=0.9, min_cov_valid=0.5,
                 loss_hours=24, val_zones=("DE",), rows: str | list[str] | None = None,
                 zone_rows: str = "missing", train_end=None, val_start=None, val_end=None,
                 tight_weight: float = 1.0):
        # cutoffs: last hour any sample may touch; internal validation days [val_start, val_end]
        self.train_end = TRAIN_END if train_end is None else ts_utc(train_end)
        self.val_start = VAL_START if val_start is None else ts_utc(val_start).normalize()
        self.val_end = self.train_end if val_end is None else ts_utc(val_end)
        TE = self.train_end
        w = pd.read_parquet(inputs / "train_wide.parquet")
        w.index = pd.DatetimeIndex(w.index).as_unit("ns")
        if not (np.diff(w.index.asi8) == H_NS).all():
            raise SystemExit("train_wide.parquet is not a regular hourly grid")
        if w.index.max() > TE:
            raise SystemExit(f"train_wide reaches {w.index.max()} > {TE}: data after the cutoff on disk")
        # covariate rows: B0 = [rl, hol] = the original builder
        self.rows = list(rows) if isinstance(rows, list | tuple) else resolve_rows(rows, train=True)
        if zone_rows not in ("missing", "drop"):
            raise ValueError(zone_rows)
        self.zone_rows = zone_rows
        R = registry()
        self.row_specs = {r: R.ROWS[r] for r in self.rows}
        self.fut_rows = [r for r in self.rows if R.ROWS[r].kind == "future"]
        self.hist_rows = [r for r in self.rows if R.ROWS[r].kind == "historical"]
        self.extra_rows = [r for r in self.rows if r not in B0_ROWS]
        self.act_cutoff = (R.ACT_CUTOFF_H - R.ACT_PUBLISH_LAG_H) * H
        cov = None
        if self.extra_rows:
            p = inputs / "train_cov.parquet"
            if not p.exists():
                raise SystemExit(f"--rows {self.rows} needs {p} (run `data_ft.py build-cov`)")
            cov = pd.read_parquet(p)
            cov.index = pd.DatetimeIndex(cov.index).as_unit("ns")
            if not cov.index.equals(w.index):
                raise SystemExit("train_cov.parquet is not on the train_wide grid")
            if cov.index.max() > TE:
                raise SystemExit(f"train_cov reaches {cov.index.max()} > {TE}: data after the cutoff on disk")
        stats_p = inputs / "res_stats.json"
        stats = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.exists() else {}
        nd = stats.get("noise_default", {})
        self.res_noise = float(nd.get("sigma", 0.0)) if res_noise is None else float(res_noise)
        self.res_rho = float(nd.get("rho", 0.9)) if res_rho is None else float(res_rho)
        # own RES runs above TSO RES on average (eval year +3.7 %): shift TSO-sourced
        # horizon RES by the same factor so training horizons look like production's
        self.res_bias = float(res_bias)
        self.tight_weight = float(tight_weight)
        self._tight: dict[tuple[str, pd.Timestamp], np.ndarray] = {}
        self.context, self.horizon_res, self.loss_hours = context, horizon_res, loss_hours
        self.min_ctx_valid, self.min_cov_valid = min_ctx_valid, min_cov_valid
        self.zones = {z: ZoneArrays(w, z, cov) for z in zones}
        self.stats = stats
        excl = []
        for spec in exclude or []:
            lo, _, hi = spec.partition(":")
            excl.append((pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC")))
        start = pd.Timestamp(train_start, tz="UTC") if train_start else w.index[0].normalize()
        days = pd.date_range(start.normalize(), TE.normalize(), freq="D")
        self.origins: list[Origin] = []
        self.dropped: dict[str, dict[str, int]] = {}
        for z in zones:
            drop = {"excluded": 0, "incomplete_horizon": 0, "context": 0, "no_own_res": 0}
            if self.extra_rows:
                drop.update({"row_nan": 0, "zone_rows": 0})
            for day in days:
                if any(lo <= day <= hi for lo, hi in excl):
                    drop["excluded"] += 1
                    continue
                split = "val" if day >= self.val_start else "train"
                if split == "val" and (z not in val_zones or day > self.val_end):
                    continue
                why, src = self._check(z, day)
                if why:
                    drop[why] += 1
                    continue
                wt = de_weight if z == "DE" else 1.0
                self.origins.append(Origin(z, day, split, src, wt))
            self.dropped[z] = drop
        self.assert_no_leak()

    # ---------------------------------------------------------------- geometry
    def hours(self, day):
        o = origin_of(day)
        ctx = pd.date_range(o - self.context * H, periods=self.context, freq="1h")
        hz = pd.date_range(o, periods=HORIZON, freq="1h")
        keep = np.asarray(hz.normalize() == day)
        assert keep.sum() == 24, day
        return ctx, hz, keep

    def loss_mask(self, keep):
        return keep.copy() if self.loss_hours == 24 else np.ones(HORIZON, bool)

    def _hz_load(self, za: ZoneArrays, hz, day, arr=None):
        """cov_rows.Inputs.h_load: local-D hours as is, local D+1 hours from 24 h earlier,
        remaining gaps the same hour 1-2 days back (arr: default the zone's TSO load)."""
        arr = za.load if arr is None else arr
        p = np.array([za.pos(t) for t in hz])
        local_d = day.date().toordinal()
        p_src = np.where(za.local_ord[np.clip(p, 0, za.n - 1)] == local_d, p, p - 24)
        v = za.take(arr, p_src)
        for k in (1, 2):
            gap = np.isnan(v)
            if gap.any():
                v[gap] = za.take(arr, p_src[gap] - 24 * k)
        return v

    # ---------------------------------------------------------------- extra rows
    def row_source(self, zone: str, rid: str) -> str | None:
        """Train column of row rid's context for `zone`; None = not available there."""
        if zone == "DE":
            return self.row_specs[rid].ctx
        return ZONE_ROW_SOURCES.get(zone, {}).get(rid)

    def _own_source(self, zone: str, rid: str) -> str | None:
        part = self.row_specs[rid].hz[4:]
        if zone == "DE":
            return f"own_{part}"
        return ZONE_ROW_SOURCES.get(zone, {}).get(f"own:{part}")

    def extra_row(self, za: ZoneArrays, rid: str, pc, ph, hz, day, res_src, fac=None):
        """(context, horizon) of a non-B0 row as cov_rows.Inputs.row, on the continuous train
        series; None when the zone has no source for it. fac: the rl row's noise/bias factor
        for TSO-sourced horizon RES (None = none)."""
        r = self.row_specs[rid]
        col = self.row_source(za.zone, rid)
        if col is None:
            return None
        arr = za.col(col)
        c = za.take(arr, pc)
        if r.kind == "historical":
            if r.ctx.startswith("act_"):  # actuals not yet published at the gate
                known_until = za.pos(day - DAY + self.act_cutoff)
                c[pc > known_until] = np.nan
            return c, np.full(HORIZON, np.nan)
        if r.hz == "same":
            h = za.take(arr, ph)
        elif r.hz == "load":
            h = self._hz_load(za, hz, day, arr)
        elif r.hz.startswith("own:"):
            own = self._own_source(za.zone, rid)
            if res_src == "own" and own is not None:
                h = self._hz_res(za.col(own), za, hz, day)
            else:
                h = self._hz_res(arr, za, hz, day)
                if fac is not None:
                    h = h * fac
        elif r.hz == "const_d":  # value in force at D 00 UTC = last settlement <= D-2
            h = np.full(HORIZON, za.take(arr, np.array([za.pos(day)]))[0])
        else:
            raise ValueError(f"row {rid}: horizon rule {r.hz} not supported in training")
        return c, h

    def _check_extra(self, z, day, src):
        za = self.zones[z]
        ctx, hz, _ = self.hours(day)
        pc = np.arange(za.pos(ctx[0]), za.pos(ctx[-1]) + 1)
        ph = np.array([za.pos(t) for t in hz])
        for rid in self.extra_rows:
            ch = self.extra_row(za, rid, pc, ph, hz, day, src)
            if ch is None:
                if self.zone_rows == "drop":
                    return "zone_rows"
                continue
            if self.row_specs[rid].kind == "future" and np.isnan(ch[1]).any():
                return "row_nan"
        return None

    def _hz_res(self, arr, za: ZoneArrays, hz, day):
        """cov_rows.Inputs.h_own on a continuous series: UTC D+1 hours from 24 h earlier;
        UTC D-1 hours fall back to 24 h later when missing."""
        p = np.array([za.pos(t) for t in hz])
        after = np.asarray(hz.normalize() > day)
        v = za.take(arr, np.where(after, p - 24, p))
        before = np.asarray(hz.normalize() < day)
        gap = np.isnan(v) & before
        if gap.any():
            v[gap] = za.take(arr, p[gap] + 24)
        return v

    def _check(self, z, day):
        za = self.zones[z]
        ctx, hz, keep = self.hours(day)
        if hz[-1] > self.train_end:
            return "incomplete_horizon", None
        y = za.take(za.price, np.array([za.pos(t) for t in hz]))
        if np.isnan(y[self.loss_mask(keep)]).any():
            return "incomplete_horizon", None
        load_h = self._hz_load(za, hz, day)
        hol_h = za.take(za.hol, np.array([za.pos(t) for t in hz]))  # rule "same"
        if np.isnan(load_h).any() or np.isnan(hol_h).any():
            return "incomplete_horizon", None
        own_ok = not np.isnan(self._hz_res(za.own, za, hz, day)).any()
        tso_ok = not np.isnan(self._hz_res(za.res, za, hz, day)).any()
        if self.horizon_res == "own":
            if not own_ok:
                return "no_own_res", None
            src = "own"
        elif self.horizon_res == "mixed" and own_ok:
            src = "own"
        else:
            if not tso_ok:
                return "incomplete_horizon", None
            src = "tso"
        p0, p1 = za.pos(ctx[0]), za.pos(ctx[-1])
        pc = np.arange(p0, p1 + 1)
        if np.isfinite(za.take(za.price, pc)).mean() < self.min_ctx_valid:
            return "context", None
        if np.isfinite(za.take(za.rl_ctx, pc)).mean() < self.min_cov_valid:
            return "context", None
        if self.extra_rows:
            why = self._check_extra(z, day, src)
            if why:
                return why, None
        return None, src

    def assert_no_leak(self):
        """Every train/val sample (context and full 26-h horizon) ends <= the cutoff
        (TRAIN_END, or --train-end for a refit), and no train origin is a validation day."""
        bad = []
        first_after = self.train_end.normalize() + DAY
        for o in self.origins:
            end = origin_of(o.day) + (HORIZON - 1) * H
            if end > self.train_end or o.day >= first_after or (o.split == "train" and o.day >= self.val_start):
                bad.append((o.zone, str(o.day.date()), str(end)))
        if bad:
            raise AssertionError(f"{len(bad)} samples reach past the cutoff {self.train_end}, e.g. {bad[:3]}")

    # ---------------------------------------------------------------- tight-hour weights
    def tight_pct(self, o: Origin) -> np.ndarray:
        """Tightness percentile of the 26 horizon hours of origin o. The hour's value is the
        sample's own rl row over the horizon without the RES noise/bias factor (TSO load by
        the load rule minus the origin's horizon RES, own or TSO); the trailing window is
        the rl row's context series (TSO load - TSO RES), UTC days D-365 .. D-1 without
        D-1 22-23 UTC, as qnn_de.trailing_tightness."""
        za = self.zones[o.zone]
        _, hz, _ = self.hours(o.day)
        res_h = self._hz_res(za.own if o.res_src == "own" else za.res, za, hz, o.day)
        rl_h = self._hz_load(za, hz, o.day) - res_h
        return trailing_pct(za.rl_ctx, za.t0, o.day, rl_h)

    def tight_weights(self, o: Origin) -> np.ndarray:
        """(HORIZON,) raw weights: tight_weight where tight_pct >= TIGHT_Q, else 1 (also
        where the percentile is undefined). Normalised to mean 1 in the loss."""
        key = (o.zone, o.day)
        if key not in self._tight:
            pct = self.tight_pct(o)
            self._tight[key] = np.where(pct >= TIGHT_Q, self.tight_weight, 1.0).astype(np.float32)
        return self._tight[key]

    # ---------------------------------------------------------------- samples
    def sample(self, o: Origin, rng: np.random.Generator | None = None, noise=True) -> dict:
        za = self.zones[o.zone]
        ctx, hz, keep = self.hours(o.day)
        pc = np.arange(za.pos(ctx[0]), za.pos(ctx[-1]) + 1)
        ph = np.array([za.pos(t) for t in hz])
        prices = za.take(za.price, pc).astype(np.float32)
        y = za.take(za.price, ph)
        res_h = self._hz_res(za.own if o.res_src == "own" else za.res, za, hz, o.day)
        fac = None
        if o.res_src == "tso" and noise and (self.res_noise > 0 or self.res_bias):
            rng = rng or np.random.default_rng(o.day.toordinal())
            e = self.res_noise * _ar1(rng, HORIZON, self.res_rho) if self.res_noise > 0 else 0.0
            fac = np.maximum(0.0, 1.0 + self.res_bias + e)
            res_h = res_h * fac
        rl = np.concatenate([za.take(za.rl_ctx, pc), self._hz_load(za, hz, o.day) - res_h])
        hol = np.concatenate([za.take(za.hol, pc), za.take(za.hol, ph)])  # rule "same"
        out = {"prices": prices, "y": y.astype(np.float32), "keep": keep,
               "loss_mask": self.loss_mask(keep) & np.isfinite(y), "hours": hz, "origin": o}
        if self.tight_weight != 1.0:
            out["hour_w"] = self.tight_weights(o)
        if not self.extra_rows:  # B0: the original builder
            fut = np.stack([rl, hol]).astype(np.float32)
            assert not np.isnan(fut[:, self.context:]).any(), (o, "NaN horizon covariate")
            return {"prices": prices, "fut": fut, **{k: v for k, v in out.items() if k != "prices"}}
        rows, missing = {"rl": rl, "hol": hol}, set()
        for rid in self.extra_rows:
            ch = self.extra_row(za, rid, pc, ph, hz, o.day, o.res_src, fac)
            if ch is None:  # DE-only row of a neighbour sample: fully MISSING (--zone-rows missing)
                ch = (np.full(len(pc), np.nan), np.full(HORIZON, np.nan))
                missing.add(rid)
            rows[rid] = np.concatenate(ch)
        fut = np.stack([rows[r] for r in self.fut_rows]).astype(np.float32) if self.fut_rows else None
        hist = np.stack([rows[r] for r in self.hist_rows]).astype(np.float32) if self.hist_rows else None
        if fut is not None:
            known = [i for i, r in enumerate(self.fut_rows) if r not in missing]
            assert not np.isnan(fut[known, self.context:]).any(), (o, "NaN horizon covariate")
        if hist is not None:
            assert np.isnan(hist[:, self.context:]).all(), (o, "historical row carries horizon values")
        out.update({"fut": fut, "hist": hist, "missing_rows": sorted(missing)})
        return out

    def split(self, name, zone=None):
        return [o for o in self.origins if o.split == name and (zone is None or o.zone == zone)]

    def counts(self) -> dict:
        out = {}
        for z in self.zones:
            tr = self.split("train", z)
            va = self.split("val", z)
            out[z] = {"train": len(tr), "val": len(va),
                      "train_own_res": sum(o.res_src == "own" for o in tr),
                      "val_own_res": sum(o.res_src == "own" for o in va),
                      "first": str(min((o.day for o in tr), default=None)),
                      "dropped": self.dropped[z]}
        return out

    def tight_summary(self) -> dict:
        """Share of tight scored hours per split (only meaningful with tight_weight != 1)."""
        out = {}
        for name in ("train", "val"):
            cells = [self.tight_weights(o)[self.hours(o.day)[2]] for o in self.split(name)]
            w = np.concatenate(cells) if cells else np.zeros(0)
            out[name] = {"hours": len(w), "tight_share": round(float((w != 1.0).mean()), 4) if len(w) else None}
        return out


def collate(samples: list[dict]) -> dict:
    """Stack a batch. Every sample of a dataset carries the same rows in the same order
    (DE-only rows of neighbour samples are NaN rows, not absent), so shapes always agree."""
    b = {
        "prices": np.stack([s["prices"] for s in samples]),
        "fut": None if samples[0]["fut"] is None else np.stack([s["fut"] for s in samples]),
        "y": np.stack([s["y"] for s in samples]),
        "loss_mask": np.stack([s["loss_mask"] for s in samples]),
        "keep": np.stack([s["keep"] for s in samples]),
    }
    if samples[0].get("hist") is not None:
        b["hist"] = np.stack([s["hist"] for s in samples])
    if samples[0].get("hour_w") is not None:
        b["hour_w"] = np.stack([s["hour_w"] for s in samples])
    return b


# ============================================================== selftest (t0 venv)
def _maxdiff(x, ref) -> float:
    if x is None or ref is None:
        return 0.0 if x is None and ref is None else np.inf
    ref = ref.astype(np.float32)  # cov_rows.predict casts to float32 before the model
    if x.shape != ref.shape or not (np.isnan(x) == np.isnan(ref)).all():
        return np.inf
    m = np.isfinite(x)
    return float(np.abs(x[m] - ref[m]).max()) if m.any() else 0.0


def selftest(a):
    rows = resolve_rows(a.rows, train=True)
    cut = {"train_end": a.train_end, "val_start": a.val_start, "val_end": a.val_end}
    ds = FTDataset(a.inputs, zones=tuple(a.zones), context=a.context, horizon_res=a.horizon_res,
                   rows=rows, zone_rows=a.zone_rows, train_start=a.train_start, **cut)
    ds.assert_no_leak()
    n_end = max(origin_of(o.day) + (HORIZON - 1) * H for o in ds.origins)
    print(f"rows {rows}: future {ds.fut_rows}, historical {ds.hist_rows}")
    print(f"no-leak: {len(ds.origins)} samples, latest horizon end {n_end} <= {ds.train_end}: OK; "
          f"val {ds.val_start.date()}..{ds.val_end}")
    print(json.dumps(ds.counts(), indent=1))
    print("noise sigma", ds.res_noise, "rho", ds.res_rho)
    # equivalence: own-RES sample == cov_rows.build_day(rows) on September 2025 days
    R = registry()
    inp = R.Inputs(a.eval_inputs)
    dso = FTDataset(a.inputs, zones=("DE",), context=a.context, horizon_res="own",
                    train_start="2025-08-15", rows=rows, **cut)
    worst, per_row, n, skipped = 0.0, dict.fromkeys(rows, 0.0), 0, {}
    for o in dso.split("val", "DE")[: a.equiv_days]:
        if o.day < pd.Timestamp("2025-09-01", tz="UTC"):
            continue
        s = dso.sample(o, noise=False)
        try:
            p, f, h, hours, keep, _ = R.build_day(inp, rows, o.day, a.context, False)
        except RuntimeError as e:  # build_day skips the day: the train builder must have, too
            skipped[str(o.day.date())] = str(e)
            continue
        assert (keep == s["keep"]).all() and (hours == s["hours"][s["keep"]]).all()
        for x, ref in ((s["prices"], p), (s["fut"], f), (s.get("hist"), h)):
            worst = max(worst, _maxdiff(x, ref))
        for i, r in enumerate(dso.fut_rows):
            per_row[r] = max(per_row[r], _maxdiff(s["fut"][i], f[i]))
        for i, r in enumerate(dso.hist_rows):
            per_row[r] = max(per_row[r], _maxdiff(s["hist"][i], h[i]))
        n += 1
    print(f"equivalence vs cov_rows.build_day on {n} val days from 2025-09: max |diff| {worst}")
    print("per row:", json.dumps(per_row))
    if skipped:
        print("days the train builder kept but build_day skipped:", skipped)
    if worst > 1e-3 or skipped or n == 0:
        raise SystemExit("data_ft sample builder disagrees with cov_rows.build_day")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    b.add_argument("--features", type=Path, default=Path("data/dataset/ens_features.parquet"))
    b.add_argument("--prod-own-res", type=Path, default=Path("runs/t0-cov/inputs/own_res.parquet"))
    b.add_argument("--eval-inputs", type=Path, default=Path("runs/t0-cov/inputs"))
    b.add_argument("--out", type=Path, default=Path("runs/t0-ft/inputs"))
    bc = sub.add_parser("build-cov", help="only train_cov.parquet (train_wide.parquet must exist)")
    for k, v in (("--cache-dir", "data/cache"), ("--features", "data/dataset/ens_features.parquet"),
                 ("--prod-own-res", "runs/t0-cov/inputs/own_res.parquet"), ("--out", "runs/t0-ft/inputs")):
        bc.add_argument(k, type=Path, default=Path(v))
    s = sub.add_parser("selftest")
    s.add_argument("--inputs", type=Path, default=Path("runs/t0-ft/inputs"))
    s.add_argument("--eval-inputs", type=Path, default=Path("runs/t0-cov/inputs"))
    s.add_argument("--zones", nargs="+", default=["DE"])
    s.add_argument("--context", type=int, default=8192)
    s.add_argument("--horizon-res", default="mixed", choices=["tso", "own", "mixed"])
    s.add_argument("--rows", default="B0", help="cov_rows arm, ALL, FK, NOFUEL, or comma list of row ids")
    s.add_argument("--zone-rows", default="missing", choices=["missing", "drop"])
    s.add_argument("--train-start", default=None)
    s.add_argument("--train-end", default=None, help="refit cutoff, e.g. 2026-03-31T23:00")
    s.add_argument("--val-start", default=None)
    s.add_argument("--val-end", default=None)
    s.add_argument("--equiv-days", type=int, default=200, help="val days compared with build_day")
    for p in (b, bc):
        p.add_argument("--end", default=None, help="refit: last day on disk (23:00 UTC), default 2025-09-30")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a)
    elif a.cmd == "build-cov":
        build_cov(a)
    else:
        selftest(a)


if __name__ == "__main__":
    main()
