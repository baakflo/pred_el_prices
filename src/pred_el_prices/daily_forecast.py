"""Daily pre-gate production forecast for the public site.

Runs on D-1 before the 12:00 CET/CEST auction gate: refreshes the input
caches, archives today's 00Z ECMWF ENS run (falling back, when allowed, to
yesterday's 12Z run pre-archived by the evening cron — a stale-but-present
weather vintage beats a missed day), generates the own pre-gate RES
forecast for the next UTC day (no public wind/solar forecast exists
pre-gate — see the 2026-08-15 plan addendum), feeds it to LEAR(364,
academic exog) via the predict-day-only substitution, and emits the site
JSON contract (latest.json, history.json) plus an append-only forecast log.

Delivery days are UTC blocks, matching the backtest convention. The load
forecast for the delivery day comes from ENTSO-E (published >= 2 h before
gate closure by law); if it is not yet available the run aborts loudly so a
later cron slot can retry.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pred_el_prices.features.dataset import build_dataset
from pred_el_prices.features.ens_weather import run_features
from pred_el_prices.models.lear import forecast_day
from pred_el_prices.pipeline import cache
from pred_el_prices.pipeline.capacity import hourly_capacity
from pred_el_prices.pipeline.entsoe import resample_hourly
from pred_el_prices.production.site import quarter_prices

MODEL_LABEL = "LEAR(364, academic exog) + own-RES v2"
NOTE_GATE_OK = "Generated before the 12:00 CET/CEST auction gate."
NOTE_GATE_MISSED = (
    "Generated AFTER the 12:00 CET/CEST auction gate closed — flagged for "
    "honesty; not comparable to pre-gate days."
)
NOTE_RES = {
    "00Z": (
        "Renewables input is our own forecast from the ECMWF ENS 00Z run (the "
        "official TSO forecast is only published at 18:00, after the auction)."
    ),
    "12Z": (
        "Renewables input is our own forecast from the previous evening's ECMWF "
        "ENS 12Z run — the morning 00Z run was unavailable (measured fallback "
        "cost: ~+0.1 EUR/MWh MAE)."
    ),
}
NOTE_LOAD_SURROGATE = (
    "Load input is a surrogate model (weather + calendar + last week's load) — "
    "the ENTSO-E load forecast was unavailable (measured cost: ~+0.3 EUR/MWh MAE)."
)
NOTE_EVENING = (
    "Evening edition, built the night before from the ECMWF ENS 12Z run and a "
    "load surrogate (measured cost: ~+0.4 EUR/MWh MAE vs the regular morning "
    "forecast, which replaces this one when its inputs publish)."
)
RES_TARGETS = {
    "wind_onshore_forecast_mw": "wind_onshore_capacity_mw",
    "wind_offshore_forecast_mw": "wind_offshore_capacity_mw",
    "solar_forecast_mw": "solar_capacity_mw",
}
WINDOW = 364
LAG_BURN_IN_DAYS = 7


def update_features(
    features_path: Path,
    archive_dir: Path,
    through_run_date,
    allow_fallback: bool = False,
) -> pd.DataFrame:
    """Append hourly ENS features for delivery days missing from the table.

    Bookkeeping is per delivery day: the 00Z run of D-1 is the primary
    vintage; when its archive file is absent and `allow_fallback` is set,
    the 12Z run of D-2 (on S3 since the previous evening) fills the day in.
    Fallback rows are replaced by primary rows once the 00Z file gets
    backfilled, so the table converges to the vintage the backtests used.
    """
    features = pd.read_parquet(features_path)

    def archive_path(run_day, run_hour: int) -> Path:
        stem = f"ecmwf-ens_{run_day:%Y%m%d}{run_hour:02d}.parquet"
        return archive_dir / "ecmwf-ens" / f"{run_day:%Y}" / stem

    day_of = features.index.normalize().date
    run_of = pd.to_datetime(features["run_date"]).dt.date.to_numpy()
    primary_days = {d for d, r in zip(day_of, run_of, strict=True) if r == d - timedelta(days=1)}

    changed = False
    day = max(primary_days) + timedelta(days=1)
    while day <= through_run_date + timedelta(days=1):
        primary = archive_path(day - timedelta(days=1), 0)
        fallback = archive_path(day - timedelta(days=2), 12)
        if primary.exists():
            rows = run_features(primary)
            features = pd.concat([features[features.index.normalize().date != day], rows])
            changed = True
            print(f"features appended for delivery {day} (00Z run)")
        elif (day_of == day).any():
            print(f"keeping 12Z fallback features for delivery {day} (00Z still missing)")
        elif allow_fallback and fallback.exists():
            features = pd.concat([features, run_features(fallback)])
            changed = True
            print(f"features appended for delivery {day} (12Z FALLBACK run)")
        else:
            print(f"no ECMWF archive for delivery {day}")
        day += timedelta(days=1)

    if changed:
        features = features.sort_index()
        features.to_parquet(features_path)
    return features


def own_res_forecast(
    features: pd.DataFrame, dataset: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.Series:
    """Train on all history before `delivery`, predict its 24 hours (aggregate MW)."""
    return own_res_total(own_res_parts(features, dataset, cache_dir, delivery))


def own_res_total(parts: pd.DataFrame) -> pd.Series:
    """Aggregate MW of own_res_parts, summed in the same order as always."""
    total = pd.Series(0.0, index=parts.index)
    for target in RES_TARGETS:
        total += parts[target]
    return total


def own_res_parts(
    features: pd.DataFrame, dataset: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.DataFrame:
    """own_res_forecast per target (MW, columns = RES_TARGETS): the 15-minute shape
    model needs solar apart from wind."""
    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    if not delivery_hours.isin(features.index).all():
        raise RuntimeError(f"ENS features for delivery day {delivery:%Y-%m-%d} missing")

    targets = dataset[list(RES_TARGETS)].dropna()
    train_index = features.index.intersection(targets.index)
    train_index = train_index[train_index < delivery]
    capacity = hourly_capacity(cache_dir, train_index.union(delivery_hours))

    def design(idx: pd.DatetimeIndex) -> pd.DataFrame:
        x = features.loc[idx].drop(columns=["run_date"])
        x["hour"] = idx.hour
        x["doy"] = idx.dayofyear
        return x

    parts = pd.DataFrame(index=delivery_hours)
    for target, cap_col in RES_TARGETS.items():
        cf = targets[target].loc[train_index] / capacity[cap_col].loc[train_index].values
        model = HistGradientBoostingRegressor(random_state=0)
        model.fit(design(train_index), cf)
        cf_pred = np.clip(model.predict(design(delivery_hours)), 0.0, None)
        parts[target] = cf_pred * capacity[cap_col].loc[delivery_hours].values
    return parts


def load_surrogate_forecast(
    features: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.Series:
    """Surrogate for the TSO day-ahead load forecast (registered `load-de`).

    Imitates the missing *input* series, not physical load — LEAR's weights
    were calibrated against the TSO forecast including its biases. Trained on
    all cached history before `delivery`; inputs all survive an ENTSO-E
    outage: ENS weather stats, calendar + holiday shares, and the D−7 load
    forecast (which HGB tolerates going NaN in a long outage). Measured cost
    at the price level: +0.31 EUR/MWh MAE (plan addendum 2026-08-31).
    """
    from pred_el_prices.features.holidays import holiday_share
    from pred_el_prices.features.tso_areas import entsoe_de_series

    load_fc = entsoe_de_series(cache_dir, "load_forecast_mw")
    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    if not delivery_hours.isin(features.index).all():
        # same loud check own_res_forecast has — without it a missing
        # weather day surfaces as a bare KeyError from .loc (2026-09-01)
        raise RuntimeError(f"ENS features for delivery day {delivery:%Y-%m-%d} missing")
    lag_w = load_fc.copy()
    lag_w.index = lag_w.index + pd.Timedelta(days=7)
    weather = [c for c in features.columns if c.startswith(("t2m_", "ssrd_"))]

    def design(idx: pd.DatetimeIndex) -> pd.DataFrame:
        x = features.loc[idx, weather].copy()
        x["load_d7"] = lag_w.reindex(idx)
        x["hour"] = idx.hour
        x["weekday"] = idx.dayofweek
        x["doy"] = idx.dayofyear
        for off in (-1, 0, 1):
            x[f"holiday_{off:+d}"] = holiday_share(idx, off)
        return x

    train_index = features.index.intersection(load_fc.dropna().index)
    train_index = train_index[train_index < delivery]
    model = HistGradientBoostingRegressor(random_state=0)
    model.fit(design(train_index), load_fc.reindex(train_index))
    pred = model.predict(design(delivery_hours)).clip(min=0.0)
    return pd.Series(pred, index=delivery_hours)


def delivery_load(
    cache_dir: Path, features: pd.DataFrame, delivery: pd.Timestamp, allow_surrogate: bool
) -> tuple[pd.Series, bool]:
    """The DE load input for `delivery` (24 UTC hours) and whether it is the surrogate.

    The TSO day-ahead forecast; more than 4 hours missing is the surrogate when
    `allow_surrogate`, else a loud failure (a later slot retries). Hours the
    aggregate lacks but a control area reported are rebuilt from the areas first.
    """
    from pred_el_prices.features.tso_areas import entsoe_de_series

    load_fc = entsoe_de_series(cache_dir, "load_forecast_mw")
    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    load_d = load_fc.reindex(delivery_hours)
    missing = load_d.isna()
    if missing.sum() > 4:
        if not allow_surrogate:
            raise RuntimeError(
                f"ENTSO-E load forecast for {delivery:%Y-%m-%d} not yet published; retry later"
            )
        print(f"load input: surrogate model (TSO forecast for {delivery:%Y-%m-%d} unavailable)")
        return load_surrogate_forecast(features, cache_dir, delivery), True
    if missing.any():
        # ENTSO-E publishes local (CET/CEST) days: the last 1-2 hours of the
        # UTC delivery block belong to the next local day and do not exist
        # pre-gate. Fill from 24 h earlier (published, flat night load).
        lagged = load_fc.reindex(delivery_hours - pd.Timedelta(days=1))
        load_d = load_d.fillna(pd.Series(lagged.to_numpy(), index=delivery_hours))
        print(f"filled {int(missing.sum())} boundary hour(s) of load forecast from 24h-lag")
    return load_d, False


def lear_forecast(
    dataset: pd.DataFrame,
    delivery: pd.Timestamp,
    load_forecast: pd.Series,
    own_res: pd.Series,
) -> pd.Series:
    """One production LEAR day: calibrate on trailing complete days, predict `delivery`."""
    cols = {
        "price_eur_mwh": dataset["price_eur_mwh"],
        "load_forecast_mw": dataset["load_forecast_mw"],
        "res_forecast_mw": dataset[
            ["wind_onshore_forecast_mw", "wind_offshore_forecast_mw", "solar_forecast_mw"]
        ].sum(axis=1),
    }
    frame_all = pd.DataFrame(cols)

    # The last 1-2 UTC hours of the day before delivery belong to the next
    # LOCAL day: their auction runs today at 12:00 and their TSO forecasts
    # publish tonight — neither exists pre-gate. Heal that boundary with
    # 24h-lag values so the calibration window has a complete last day.
    # The healed values never reach the model as inputs: forecast_day runs
    # gate_safe, which drops lag-1 hours 22-23 (prices and TSO forecasts) on
    # every training row too — otherwise the fit leans on values that history
    # has and the forecast day does not. Replay of this function over
    # 2024-10-01..2026-09-21: MAE 16.24 -> 14.73, DM 10.7, 473/721 days won.
    last_hours = pd.date_range(delivery - pd.Timedelta(hours=24), periods=24, freq="1h", tz="UTC")
    frame_all = frame_all.reindex(frame_all.index.union(last_hours))
    boundary = frame_all.loc[last_hours]
    n_missing = int(boundary.isna().any(axis=1).sum())
    if 0 < n_missing <= 4:
        lagged = frame_all.reindex(last_hours - pd.Timedelta(days=1)).set_axis(last_hours)
        frame_all.loc[last_hours] = boundary.fillna(lagged)
        print(f"healed {n_missing} boundary hour(s) of the calibration frame from 24h-lag")

    hist = frame_all.dropna()
    day_sizes = hist.groupby(hist.index.normalize()).size()
    full_days = day_sizes[day_sizes == 24].index.sort_values()
    full_days = full_days[full_days < delivery]
    expected_last = delivery - pd.Timedelta(days=1)
    if full_days[-1] != expected_last:
        raise RuntimeError(
            f"dataset ends {full_days[-1]:%Y-%m-%d}, need complete {expected_last:%Y-%m-%d} "
            "(prices publish ~12:45 CET on the prior day; refresh the cache)"
        )
    window_days = full_days[-(WINDOW + LAG_BURN_IN_DAYS) :]
    hours = hist.index[pd.DatetimeIndex(hist.index.normalize()).isin(window_days)]
    frame = hist.loc[hours]

    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    target_row = pd.DataFrame(
        {
            "price_eur_mwh": np.nan,
            "load_forecast_mw": load_forecast.reindex(delivery_hours).values,
            "res_forecast_mw": own_res.reindex(delivery_hours).values,
        },
        index=delivery_hours,
    )
    if target_row[["load_forecast_mw", "res_forecast_mw"]].isna().any().any():
        raise RuntimeError(f"incomplete exog for delivery day {delivery:%Y-%m-%d}")
    frame = pd.concat([frame, target_row])

    n_days = len(window_days) + 1
    prices = frame["price_eur_mwh"].to_numpy().reshape(n_days, 24)
    exog = np.stack(
        [
            frame["load_forecast_mw"].to_numpy().reshape(n_days, 24),
            frame["res_forecast_mw"].to_numpy().reshape(n_days, 24),
        ],
        axis=2,
    )
    dow = np.array([d.dayofweek for d in [*window_days, delivery]])
    return pd.Series(
        forecast_day(prices, exog, dow, gate_safe=True), index=delivery_hours, name="forecast"
    )


def write_site_json(
    out_dir: Path,
    log_path: Path,
    prices: pd.Series,
    prices_qh: pd.Series | None = None,
    site_models: tuple[str, ...] = ("nets",),
    primary: str = "nets",
    mix_from: str | None = None,
    t0ft_from: str | None = None,
    t0_blend_from: str | None = None,
    cal_prices: pd.Series | None = None,
) -> None:
    """Derive latest.json, history.json and days/*.json from the logs + known prices.

    Site contract v2 (docs/production_v2.md): the v1 fields carry LEAR; when the
    network log (`nets_log/` in `out_dir`) covers a day, a `nets` block is added to
    it. `prices_qh`: 15-minute clearing prices for the quarter-hour actuals.

    `site_models` beyond ("nets",): sibling `t0` / `mix` blocks of the nets block's
    shape wherever the day has them (production/mix.site_days), and a per-day `primary`
    key, the model the site shows as its headline fan: `primary` from delivery day
    `mix_from` (YYYY-MM-DD, the cut-over, required unless "nets") on, "nets" before; a
    day lacking that model's block falls back to the nets, recorded as
    `primary_fallback`. The default ("nets",) reads neither the t0 nor the mix log and
    writes what the site always was, byte for byte.

    `primary` "mix" with the nets block alone (site models ("nets",)): the published
    forecast is the nets + t0-all mix, carried INSIDE the `nets` block from `mix_from` on
    (site.nets_block_days: same keys, its own `model` label; the nets wherever no mix with
    t0-all stands on the day's nets run). No `primary` key, no sibling blocks: the JSON
    keeps the shape the site reads. Earlier days keep their published nets blocks.

    `t0ft_from` (YYYY-MM-DD, site models ("nets",) only): from that delivery day on the
    `nets` block carries the fine-tuned t0 alone, recalibrated, flat quarters
    (production/mix.t0ft_block_days, its own `model` label); days before it keep what the
    settings above give them. `t0_blend_from` (YYYY-MM-DD, with `t0ft_from`): from that
    delivery day on, the fine-tuned and the zero-shot t0 averaged (mix.ft_share).

    `prices` / `prices_qh` are the actuals shown and scored; `cal_prices` (default: the
    same) are the hourly prices the t0 blocks are recalibrated on.
    """
    from pred_el_prices.production import site as nets_site

    cal_prices = prices if cal_prices is None else cal_prices

    extra = [m for m in site_models if m != "nets"]
    if "nets" not in site_models or not set(site_models) <= set(nets_site.SITE_MODELS):
        raise ValueError(f"site_models: 'nets' plus any of t0, mix, not {site_models!r}")
    if t0ft_from and extra:
        raise ValueError(f"t0ft_from needs site_models ('nets',), not {site_models!r}")
    in_nets_block = primary == "mix" and not extra
    if primary not in site_models and not in_nets_block:
        raise ValueError(f"primary {primary!r} is not among the site models {site_models!r}")
    if primary != "nets" and not mix_from:
        raise ValueError(f"primary {primary!r} needs mix_from, the cut-over delivery day")
    nets_path = out_dir / nets_site.LOG_DIR
    nets_log = nets_site.read_log(nets_path) if nets_site.log_exists(nets_path) else None
    if prices_qh is None:
        prices_qh = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    log = pd.read_parquet(log_path)
    # An evening edition is replaced by the next morning's run: both row sets
    # stay in the append-only log, the LAST appended row per hour stands.
    log = log[~log.index.duplicated(keep="last")].sort_index()
    latest_day = log.index.normalize().max()
    lear_days = dict(iter(log.groupby(log.index.normalize())))
    nets_days = nets_site.by_day(nets_log) if nets_log is not None else {}
    since = pd.Timestamp(mix_from, tz="UTC") if primary != "nets" else None
    model_days = {"nets": nets_days}  # model -> {day: rows in the nets log layout}
    if in_nets_block:
        mix_log = nets_site.read_partitions(out_dir / nets_site.MIX_LOG_DIR)
        mix_days = nets_site.by_day(mix_log) if mix_log is not None else {}
        model_days["nets"] = nets_site.nets_block_days(nets_days, mix_days, since)
    if t0ft_from:
        from pred_el_prices.production.mix import t0ft_block_days

        model_days["nets"] = t0ft_block_days(
            model_days["nets"], out_dir, pd.Timestamp(t0ft_from, tz="UTC"), cal_prices,
            pd.Timestamp(t0_blend_from, tz="UTC") if t0_blend_from else None,
        )  # fmt: skip
    if extra:
        from pred_el_prices.production.mix import site_days

        model_days |= site_days(out_dir, nets_days, extra, cal_prices)  # t0 recalibrated
    empty = pd.DataFrame(columns=["kind"])

    def primary_of(day: str, blocks: dict) -> dict:
        # the headline model of a day with model blocks (none without: LEAR-only days)
        if not extra or not blocks:
            return {}
        want = primary if since is not None and pd.Timestamp(day, tz="UTC") >= since else "nets"
        if want in blocks:
            return {"primary": want}
        return {"primary": "nets", "primary_fallback": want} if "nets" in blocks else {}

    def flag(rows: pd.DataFrame, col: str) -> bool:
        return bool(rows.get(col, pd.Series(False, index=rows.index)).fillna(False).any())

    latest = {
        **_lear_day(latest_day, lear_days[latest_day], prices),
        "schema": 2,
        "levels": nets_site.SITE_LEVELS,
    }
    latest_blocks = {}
    for model, days_of in model_days.items():
        block = nets_site.latest_nets(days_of.get(latest_day, empty), prices, prices_qh, model)
        if block is not None:
            latest_blocks[model] = block
    latest |= primary_of(f"{latest_day:%Y-%m-%d}", latest_blocks) | latest_blocks

    err = (log["forecast"] - prices.reindex(log.index)).abs()
    daily = err.groupby(err.index.normalize()).agg(["mean", "count"])
    scored = daily[(daily["count"] == 24) & daily["mean"].notna()]
    days = {f"{day:%Y-%m-%d}": round(float(row["mean"]), 2) for day, row in scored.iterrows()}
    # UTC delivery blocks end 22-23h local, so a day's last 1-2 hours clear
    # only in the NEXT day's auction — "today" is stuck at 22/24 scored
    # hours all morning. Publish it anyway, flagged provisional with its
    # scored-hour count; the post-auction refresh replaces it with the full
    # score. The latest delivery day stays out of history: it lives in
    # latest.json until the next forecast supersedes it.
    partial: dict[str, int] = {}
    logged = log.groupby(log.index.normalize()).size()
    for day, row in daily[(daily["count"] > 0) & (daily["count"] < 24)].iterrows():
        if day < latest_day and logged.get(day, 0) == 24:
            days[f"{day:%Y-%m-%d}"] = round(float(row["mean"]), 2)
            partial[f"{day:%Y-%m-%d}"] = int(row["count"])
    # Scored days keep their full hourly curve so the site can show any past
    # day's forecast against the real prices, not just the MAE number.
    log_actuals = prices.reindex(log.index)
    curves = {}
    for day in days:
        mask = log.index.normalize() == pd.Timestamp(day, tz="UTC")
        hrs = log.loc[mask]
        if len(hrs) != 24:
            continue
        curves[day] = [
            {
                "t": t.isoformat(),
                "forecast": round(float(f), 2),
                "actual": None if pd.isna(a) else round(float(a), 2),
            }
            for t, f, a in zip(hrs.index, hrs["forecast"], log_actuals[mask], strict=True)
        ]
    # Merge with the published history: the log is per-run state, but scored
    # days must survive a log reseed (as on 2026-08-15, which wiped the site
    # scorecard). Freshly scored days win over previously published ones;
    # days scored before curves were published stay MAE-only. Post-gate
    # reconstructions (backfill_history) exist only in the published file —
    # their flag must ride along or the site would show them as pre-gate.
    # Fallback provenance per day, from the standing (deduped) log rows: a
    # day whose standing forecast was the evening edition or surrogate-built
    # is flagged so the site can exclude it from the headline mean (middle
    # band of the load-de wiring rule, plan addendum 2026-08-31). A day
    # generated past its own gate self-flags post_gate — recovery runs after
    # an outage must not pass as pre-gate days in history.
    post_gate: set[str] = set()
    day_flags: dict[str, dict] = {}
    for day, rows in log.groupby(log.index.normalize()):
        flags = {
            **({"evening": True} if flag(rows, "evening") else {}),
            **({"load_surrogate": True} if flag(rows, "load_surrogate") else {}),
        }
        if flags:
            day_flags[f"{day:%Y-%m-%d}"] = flags
        day_gate = pd.Timestamp(f"{day - pd.Timedelta(days=1):%Y-%m-%d} 12:00", tz="Europe/Berlin")
        if pd.Timestamp(rows["generated_utc"].iloc[0]) > day_gate:
            post_gate.add(f"{day:%Y-%m-%d}")
    history_path = out_dir / "history.json"
    # model -> day -> published block (a site back on nets alone drops the t0/mix ones)
    published_blocks: dict[str, dict[str, dict]] = {m: {} for m in model_days}
    published: dict[str, dict] = {}
    if history_path.exists():
        for entry in json.loads(history_path.read_text(encoding="utf-8"))["days"]:
            published[entry["day"]] = entry
            for model, blocks in published_blocks.items():
                if model in entry:
                    blocks[entry["day"]] = entry[model]
            if entry["day"] not in days:
                days[entry["day"]] = entry["mae"]
                if "partial" in entry:
                    partial[entry["day"]] = entry["partial"]
                if "hours" in entry:
                    curves[entry["day"]] = entry["hours"]
                if entry.get("post_gate"):
                    post_gate.add(entry["day"])
                merged = {
                    **({"evening": True} if entry.get("evening") else {}),
                    **({"load_surrogate": True} if entry.get("load_surrogate") else {}),
                }
                if merged:
                    day_flags[entry["day"]] = merged

    def nets_for(d: str) -> dict:
        # the logs win; a published block survives a log loss like the curves do
        day = pd.Timestamp(d, tz="UTC")
        blocks = {}
        for model, days_of in model_days.items():
            block = nets_site.history_nets(days_of.get(day, empty), prices, prices_qh)
            block = block or published_blocks[model].get(d)
            if block:
                blocks[model] = block
        return primary_of(d, blocks) | blocks

    def naive_for(d: str) -> dict:
        return _naive_mae(prices, d)

    history = {
        "days": [
            {
                "day": d,
                "mae": m,
                **naive_for(d),
                **({"partial": partial[d]} if d in partial else {}),
                **({"post_gate": True} if d in post_gate else {}),
                **day_flags.get(d, {}),
                **({"hours": curves[d]} if d in curves else {}),
                **nets_for(d),
            }
            for d, m in sorted(days.items())[-60:]
        ]
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latest.json").write_text(json.dumps(latest, indent=1), encoding="utf-8")
    (out_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    _write_day_files(
        out_dir, lear_days, model_days, published, post_gate, day_flags, prices, prices_qh,
        primary_of,
    )  # fmt: skip


def _naive_mae(prices: pd.Series, d: str) -> dict:
    """The reference for the site's rMAE: {"naive_mae": ...} for delivery day `d`.

    The weekly naive is the price of the same hour a week before; its mean absolute
    error is taken over the day's 24 UTC hours that have both prices. Empty when none.
    """
    hours = pd.date_range(pd.Timestamp(d, tz="UTC"), periods=24, freq="1h")
    err = prices.reindex(hours - pd.Timedelta(hours=168)).set_axis(hours) - prices.reindex(hours)
    err = err.abs().dropna()
    return {"naive_mae": round(float(err.mean()), 2)} if len(err) else {}


def _lear_day(day: pd.Timestamp, hours: pd.DataFrame, prices: pd.Series) -> dict:
    """The v1 fields (LEAR) for one delivery day from its standing log rows."""
    actuals = prices.reindex(hours.index)

    def flag(col: str) -> bool:
        return bool(hours.get(col, pd.Series(False, index=hours.index)).fillna(False).any())

    # Honesty flags derived per run, not hardcoded: which weather vintage fed
    # the RES forecast, and whether generation actually beat the auction gate
    # (12:00 Europe/Berlin on D-1). Rows logged before 2026-08-27 lack the
    # vintage column — those were all primary-vintage mornings.
    vintage = hours["weather_vintage"].iloc[0] if "weather_vintage" in hours.columns else "00Z"
    if not isinstance(vintage, str):
        vintage = "00Z"
    gate = pd.Timestamp(f"{day - pd.Timedelta(days=1):%Y-%m-%d} 12:00", tz="Europe/Berlin")
    pre_gate = pd.Timestamp(hours["generated_utc"].iloc[0]) <= gate
    is_evening = flag("evening")
    is_surrogate = flag("load_surrogate")
    note = f"{NOTE_GATE_OK if pre_gate else NOTE_GATE_MISSED} "
    note += NOTE_EVENING if is_evening else NOTE_RES[vintage]
    if is_surrogate and not is_evening:
        note += f" {NOTE_LOAD_SURROGATE}"
    return {
        "generated_utc": hours["generated_utc"].iloc[0],
        "delivery_day": f"{day:%Y-%m-%d}",
        "model": MODEL_LABEL,
        "pre_gate": bool(pre_gate),
        "weather_vintage": vintage,
        **({"evening": True} if is_evening else {}),
        **({"load_surrogate": True} if is_surrogate else {}),
        "note": note,
        "hours": [
            {
                "t": t.isoformat(),
                "forecast": round(float(f), 2),
                "actual": None if pd.isna(a) else round(float(a), 2),
            }
            for t, f, a in zip(hours.index, hours["forecast"], actuals, strict=True)
        ],
    }


def _write_day_files(
    out_dir: Path,
    lear_days: dict,
    model_days: dict[str, dict],
    published: dict[str, dict],
    post_gate: set[str],
    day_flags: dict[str, dict],
    prices: pd.Series,
    prices_qh: pd.Series,
    primary_of=None,
) -> int:
    """days/YYYY-MM-DD.json: every delivery day in the detail latest.json has, plus scores.

    Sources per day: the LEAR log rows (else the published history curve, for days
    lost to a log reseed) and the model blocks' rows (`model_days`: model -> {day:
    rows}; `primary_of(day, blocks)`: the day's `primary` keys, see write_site_json).
    A file is rewritten only when its content changed (new actuals, scores); files are
    never deleted. Returns the number of files written.
    """
    from pred_el_prices.production import site as nets_site

    days_dir = out_dir / nets_site.DAYS_DIR
    days_dir.mkdir(parents=True, exist_ok=True)
    keys = {f"{d:%Y-%m-%d}" for d in [*lear_days, *(d for m in model_days.values() for d in m)]}
    keys |= {d for d, e in published.items() if "hours" in e}
    written = 0
    for key in sorted(keys):
        day = pd.Timestamp(key, tz="UTC")
        if day in lear_days:
            rows = lear_days[day]
            v1 = _lear_day(day, rows, prices)
            err = (rows["forecast"] - prices.reindex(rows.index)).abs().dropna()
            n = len(err)
            score = {"mae": round(float(err.mean()), 2) if n else None}
            if 0 < n < 24:
                score["partial"] = n
        elif key in published and "hours" in published[key]:
            entry = published[key]
            v1 = {
                "delivery_day": key,
                "model": MODEL_LABEL,
                "pre_gate": key not in post_gate,
                **day_flags.get(key, {}),
                "hours": entry["hours"],
            }
            score = {
                "mae": entry.get("mae"),
                **({"partial": entry["partial"]} if "partial" in entry else {}),
            }
        else:
            v1, score = {"delivery_day": key}, {"mae": None}
        payload = {**v1, "schema": 2, "levels": nets_site.SITE_LEVELS, **score}
        payload |= _naive_mae(prices, key)
        blocks = {}
        for model, days_of in model_days.items():
            if day in days_of:
                block = nets_site.day_nets(days_of[day], prices, prices_qh, model)
                if block is not None:
                    blocks[model] = block
        payload |= (primary_of(key, blocks) if primary_of else {}) | blocks
        text = json.dumps(payload, separators=(",", ":"))
        path = days_dir / f"{key}.json"
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        path.write_text(text, encoding="utf-8")
        written += 1
    return written


def backfill_history(out_dir: Path, run_dirs: list[Path], start: str, end: str) -> int:
    """Fill curve-less history days from backtest forecasts, flagged post-gate.

    One-off recovery for days the live workflow never forecast, or whose
    curves were lost to a log reseed (the seeded MAEs themselves came from a
    backtest run, so scoring the same reconstruction is consistent with the
    published numbers). Each missing day takes its 24 forecast/actual hours
    from the first run in `run_dirs` that covers it fully, gets its MAE
    recomputed from that curve, and is published flagged `post_gate` — these
    are computed after the auction, not pre-gate forecasts. Days already
    carrying a curve are left untouched.
    """
    history_path = out_dir / "history.json"
    entries = {e["day"]: e for e in json.loads(history_path.read_text(encoding="utf-8"))["days"]}
    frames = [pd.read_parquet(d / "forecast.parquet") for d in run_dirs]
    filled = 0
    for day in pd.date_range(start, end, tz="UTC"):
        key = f"{day:%Y-%m-%d}"
        if "hours" in entries.get(key, {}):
            continue
        for frame in frames:
            rows = frame[frame.index.normalize() == day]
            if len(rows) == 24 and rows["actual"].notna().all():
                break
        else:
            print(f"{key}: no run covers the day; left as is")
            continue
        mae = round(float((rows["lear_forecast"] - rows["actual"]).abs().mean()), 2)
        old = entries.get(key)
        if old is not None and old["mae"] != mae:
            print(f"{key}: published MAE {old['mae']} replaced by recomputed {mae}")
        entries[key] = {
            "day": key,
            "mae": mae,
            "post_gate": True,
            "hours": [
                {"t": t.isoformat(), "forecast": round(float(f), 2), "actual": round(float(a), 2)}
                for t, f, a in zip(rows.index, rows["lear_forecast"], rows["actual"], strict=True)
            ],
        }
        filled += 1
    history = {"days": [entries[d] for d in sorted(entries)][-60:]}
    history_path.write_text(json.dumps(history, indent=1), encoding="utf-8")
    print(f"backfilled {filled} day(s); history holds {len(history['days'])}")
    return filled


def site_prices(cache_dir: Path) -> pd.Series:
    """Auction clearing prices for scoring and calibration.

    ENTSO-E is the primary source; SMARD and energy-charts (keyless outlets
    for the same EPEX auction results) each fill whatever hours the sources
    before them have not delivered. Three outlets because two proved not to
    be independent: on 2026-09-07 the platform was dark AND SMARD skipped
    the day's ingestion — energy-charts alone carried the 09-08 auction.
    """
    merged = resample_hourly(cache.load(cache_dir, "entsoe/day_ahead_prices"))[
        "price_eur_mwh"
    ].dropna()
    for dataset, outlet in (
        ("smard_day_ahead_prices", "SMARD"),
        ("energy_charts_prices", "energy-charts"),
    ):
        fallback = cache.load(cache_dir, dataset)
        if fallback.empty or "price_eur_mwh" not in fallback.columns:
            continue
        before = len(merged)
        merged = merged.combine_first(fallback["price_eur_mwh"].dropna())
        if len(merged) > before:
            print(f"INFO: {len(merged) - before} price hours filled from {outlet}")
    return merged


def shown_prices(cache_dir: Path) -> pd.Series:
    """Hourly clearing prices for the site (actuals and scores): energy-charts, then
    SMARD (both the CC BY 4.0 series of Bundesnetzagentur | SMARD.de), then ENTSO-E for
    hours neither has. The same auction results as site_prices, which the models and
    their calibration read."""
    parts = []
    for dataset in ("energy_charts_prices", "smard_day_ahead_prices", "entsoe/day_ahead_prices"):
        df = cache.load(cache_dir, dataset)
        if not df.empty:
            parts.append(resample_hourly(df)["price_eur_mwh"].dropna())
    if not parts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    p = pd.concat(parts)
    return p[~p.index.duplicated(keep="first")].sort_index()


def _refresh_fallback_prices(cache_dir: Path, end: pd.Timestamp) -> None:
    """Best-effort price updates from the keyless outlets (resume from cache tail)."""
    import requests

    from pred_el_prices.pipeline.energy_charts import update_cache as update_ec_cache
    from pred_el_prices.pipeline.smard import update_cache as update_smard_cache
    from pred_el_prices.pipeline.smard import update_quarter_prices

    try:
        update_smard_cache(cache_dir, "smard_day_ahead_prices", pd.Timestamp("2015-01-01", tz="UTC"), end)
        update_quarter_prices(cache_dir, end)
    except requests.RequestException as e:
        print(f"WARN: SMARD price refresh failed ({e})")
    try:
        update_ec_cache(cache_dir, end - pd.Timedelta(days=14), end)
    except requests.RequestException as e:
        print(f"WARN: energy-charts price refresh failed ({e})")


def refresh_smard_features(cache_dir: Path, end: pd.Timestamp) -> None:
    """Best-effort top-up of the SMARD load/wind/solar caches (resume from cache tail).

    These patch the rare ENTSO-E forecast gaps in features/dataset.py (TSO
    load, wind, and solar day-ahead forecasts feeding both the daily LEAR
    dataset and the weekly network retrain). Unlike `_refresh_fallback_prices`
    nothing publishes from them directly, so a failure here is quiet
    correctness insurance, never fatal to the forecast run.
    """
    from pred_el_prices.pipeline.smard import update_cache as update_smard_cache

    for dataset in ("smard_load", "smard_wind_solar"):
        try:
            update_smard_cache(cache_dir, dataset, pd.Timestamp("2015-01-01", tz="UTC"), end)
        except Exception as e:  # noqa: BLE001 - insurance only: nothing may cost the run
            print(f"WARN: SMARD {dataset} refresh failed ({e})")


def fetch_neighbour_loads(client, cache_dir: Path, end: pd.Timestamp) -> list[str]:
    """Best-effort top-up of the neighbour load forecasts (network inputs, pre-gate).

    Each zone resumes from its cache tail. A zone without any cache is skipped:
    seeding ~4 years x 9 zones is a one-off job (`pep fetch-entsoe --zones ...`),
    not something to start inside a forecast slot. The first platform error ends
    the sweep, so an outage costs one retry ladder, not nine.
    """
    import requests

    from pred_el_prices.features.dataset import NEIGHBOUR_ZONES
    from pred_el_prices.pipeline import entsoe as entsoe_pipeline

    done = []
    for zone in NEIGHBOUR_ZONES:
        if cache.last_timestamp(cache_dir, f"entsoe/{zone}/load_forecast") is None:
            print(f"WARN: no {zone} load-forecast cache to top up; seed it first")
            continue
        try:
            entsoe_pipeline.backfill(
                client,
                ["load_forecast"],
                pd.Timestamp("2015-01-01", tz="UTC"),
                end,
                cache_dir,
                zone=zone,
            )
        except requests.RequestException as e:
            print(f"WARN: neighbour load refresh failed at {zone} ({e}); using cached data")
            break
        done.append(zone)
    return done


AREA_SEED_DAYS = 60  # a missing area cache seeds this much (the share window + margin)


def fetch_control_areas(client, cache_dir: Path, end: pd.Timestamp) -> list[str]:
    """Best-effort top-up of the four German control areas' TSO day-ahead forecasts.

    They back the DE_LU step-in (features/tso_areas.py) when one TSO never submits
    (2026-10-24, TransnetBW). Each area/dataset resumes from its cache tail (one or
    two monthly calls per run); a missing cache seeds the last AREA_SEED_DAYS only,
    longer history is a one-off `pep fetch-entsoe --zones DE_50HZ ...`. Never fatal:
    the first platform error ends the sweep, anything else skips just that area.
    """
    import requests

    from pred_el_prices.features.tso_areas import AREA_DATASETS, CONTROL_AREAS
    from pred_el_prices.pipeline import entsoe as entsoe_pipeline

    done = []
    for area in CONTROL_AREAS:
        try:
            for dataset in AREA_DATASETS:
                seeded = cache.last_timestamp(cache_dir, f"entsoe/{area}/{dataset}") is not None
                start = (
                    pd.Timestamp("2015-01-01", tz="UTC")
                    if seeded
                    else end.normalize() - pd.Timedelta(days=AREA_SEED_DAYS)
                )
                entsoe_pipeline.backfill(client, [dataset], start, end, cache_dir, zone=area)
        except requests.RequestException as e:
            print(f"WARN: control-area refresh failed at {area} ({e}); using cached data")
            break
        except Exception as e:  # noqa: BLE001 - insurance only: nothing may cost the run
            print(f"WARN: control-area refresh failed at {area} ({e})")
            continue
        done.append(area)
    return done


def nets_logged(out_dir: Path, delivery: pd.Timestamp) -> bool:
    """Whether a standing morning (non-evening) nets forecast exists for `delivery`."""
    from pred_el_prices.production import site as nets_site

    path = out_dir / nets_site.LOG_DIR
    if not nets_site.log_exists(path):
        return False
    log = nets_site.read_log(path)
    rows = (log.index.normalize() == delivery) & (log["kind"] == "h")
    if "evening" in log:
        rows &= ~log["evening"].eq(True)
    return bool(rows.any())


def nets_step(
    bundle_path: Path,
    cache_dir: Path,
    dataset: pd.DataFrame,
    features: pd.DataFrame,
    delivery: pd.Timestamp,
    out_dir: Path,
    prices: pd.Series,
    generated_utc: str,
    weather_vintage: str,
    load_de_fallback: pd.Series | None = None,
    res_parts: pd.DataFrame | None = None,
    evening: bool = False,
) -> bool:
    """Network forecast for `delivery`, appended to the nets log. Never raises.

    The PIT history is the seed (`nets_pit_seed.parquet` next to the log, see
    `pep seed-nets-pit`) plus the log itself. `evening`: the 21:35 UTC edition; the
    neighbour load comes from nets.neighbour_load_surrogate and the DE load from
    `load_de_fallback` (LEAR's surrogate), both flagged.
    """
    try:
        from pred_el_prices.models.qnn import load_bundle
        from pred_el_prices.production import nets
        from pred_el_prices.production import site as nets_site

        networks, meta = load_bundle(bundle_path)
        if res_parts is None:
            res_parts = own_res_parts(features, dataset, cache_dir, delivery)
        nb = nets.neighbour_load_surrogate(features, cache_dir, delivery) if evening else None
        log_path = out_dir / nets_site.LOG_DIR
        history = nets.load_history(out_dir / nets_site.SEED_NAME, log_path)
        hourly, quarters, flags = nets.forecast_day(
            networks, meta, delivery, dataset, cache_dir, res_parts, history, prices,
            nets.QHInputs.from_cache(cache_dir), load_de_fallback, nb, evening,
        )  # fmt: skip
        rows = nets_site.log_rows(
            hourly, quarters, {**flags, "weather_vintage": weather_vintage}, generated_utc
        )
        nets_site.append_log(log_path, rows)
        print(
            f"nets: {len(networks)} networks (trained through {meta['trained_through']}), "
            f"PIT days {flags['recal_days']}, 15-min shape {flags['shaped']}"
        )
        return True
    except Exception as e:  # noqa: BLE001 - additive path: nothing here may cost LEAR the day
        print(f"::warning::nets step failed ({type(e).__name__}: {e}); LEAR publishes alone")
        return False


def flag_of(rows: pd.DataFrame, col: str) -> bool:
    """Whether a (possibly absent, object-dtype) boolean log column is set on any row."""
    return bool(rows.get(col, pd.Series(False, index=rows.index)).eq(True).any())


def published_mix_step(
    out_dir: Path,
    cache_dir: Path,
    dataset: pd.DataFrame,
    features: pd.DataFrame,
    delivery: pd.Timestamp,
    prices: pd.Series,
    load_d: pd.Series | None,
    res_parts: pd.DataFrame | None,
    generated_utc: str,
    weather_vintage: str,
    load_surrogate: bool,
    evening: bool,
    t0_all_checkpoint: Path | None,
    run_nets: bool = True,
) -> bool:
    """The fine-tuned t0 (production/t0_all_shadow.py, its own log, both editions) on this
    run's inputs: the published forecast from the t0-only cut-over (write_site_json's
    `t0ft_from`). With `run_nets` also the equal-weight nets + t0 mix of this run's
    edition to mix_log/ (production/mix.py; t0 raw on the 99-level grid, quarters = the
    nets' quarters shifted by what the mix moved their hour, clipped to the SDAC limits),
    the nets' own rows flagged `t0_missing` without t0 rows. Never raises. Returns
    whether a mix with t0 was logged."""
    from pred_el_prices.production.mix import WITH_T0_ALL, mix_step

    rows = None
    if t0_all_checkpoint is not None and load_d is not None and res_parts is not None:
        from pred_el_prices.production.t0_all_shadow import t0_all_step

        rows = t0_all_step(
            out_dir, cache_dir, dataset, features, delivery, prices, load_d, res_parts,
            generated_utc, weather_vintage, load_surrogate, checkpoint=t0_all_checkpoint,
            evening=evening,
        )  # fmt: skip
    if rows is None and (run_nets or t0_all_checkpoint is not None):
        print(
            f"::warning::PUBLISHED FORECAST FALLBACK: no fine-tuned t0 forecast for "
            f"{delivery:%Y-%m-%d} (weights {t0_all_checkpoint})"
        )
    if not run_nets:
        return False
    ok = mix_step(out_dir, delivery, rows, generated_utc, evening, label=WITH_T0_ALL)
    return ok and rows is not None


def retry_morning_steps(
    bundle_path: Path | None,
    cache_dir: Path,
    dataset: pd.DataFrame,
    features: pd.DataFrame,
    delivery: pd.Timestamp,
    out_dir: Path,
    prices: pd.Series,
    generated_utc: str,
    weather_vintage: str,
    allow_load_surrogate: bool,
    t0_shadow: bool,
    t0_all_checkpoint: Path | None = None,
) -> None:
    """A pre-gate morning slot behind a standing LEAR forecast: rerun the nets when no
    morning nets forecast stands, and the fine-tuned t0 + the mix (plus the zero-shot t0
    and the learned mixes) when the nets were rerun or no morning mix with t0 stands.
    Without nets (`bundle_path` None): rerun the fine-tuned t0 (and the zero-shot t0)
    when no morning rows of the fine-tuned t0 stand. Fail-soft like the steps themselves;
    LEAR is not touched.

    The inputs are rebuilt as the first attempt built them, the DE load fallback included:
    without it a gap only the nets' copy has fails every retry (2026-10-25, both slots).
    `allow_load_surrogate`: the slot's own permission, or the standing LEAR rows used it.
    """
    from pred_el_prices.production.mix import WITH_T0_ALL, mix_logged

    with_nets = bundle_path is not None
    if with_nets:
        redo_nets = not nets_logged(out_dir, delivery)
        redo_t0 = redo_nets or not mix_logged(out_dir, delivery, WITH_T0_ALL)
    else:
        from pred_el_prices.production.t0_all_shadow import logged as t0ft_logged

        redo_nets = False
        redo_t0 = t0_all_checkpoint is not None and not t0ft_logged(out_dir, delivery)
    if not (redo_nets or (redo_t0 and (t0_shadow or t0_all_checkpoint is not None))):
        return
    load_d = res_parts = None
    load_surrogate = False
    try:
        load_d, load_surrogate = delivery_load(cache_dir, features, delivery, allow_load_surrogate)
        res_parts = own_res_parts(features, dataset, cache_dir, delivery)
    except Exception as e:  # noqa: BLE001 - the steps below fail soft on their own
        print(f"WARN: retry inputs incomplete ({type(e).__name__}: {e})")
    if redo_nets:
        nets_step(
            bundle_path, cache_dir, dataset, features, delivery, out_dir, prices, generated_utc,
            weather_vintage, load_de_fallback=load_d, res_parts=res_parts,
        )  # fmt: skip
    t0_rows = None
    if t0_shadow and load_d is not None and res_parts is not None:
        from pred_el_prices.production.t0_shadow import t0_step

        t0_rows = t0_step(
            out_dir, cache_dir, dataset, features, delivery, prices, load_d, res_parts,
            generated_utc, weather_vintage, load_surrogate, False,
        )  # fmt: skip
    published_mix_step(
        out_dir, cache_dir, dataset, features, delivery, prices, load_d, res_parts,
        generated_utc, weather_vintage, load_surrogate, False, t0_all_checkpoint, with_nets,
    )  # fmt: skip
    if with_nets and t0_rows is not None:
        from pred_el_prices.production.mix_learned import learned_step

        learned_step(
            out_dir, delivery, t0_rows, generated_utc, prices=prices, load_d=load_d,
            own_res=own_res_total(res_parts), dataset=dataset,
        )  # fmt: skip


def standing_day_action(day_rows: pd.DataFrame, evening: bool, now, delivery: pd.Timestamp) -> str:
    """Decide what a run does when `delivery` already has logged rows.

    'keep': a standing forecast exists, only refresh the site JSON.
    'keep-late': an evening edition stands but the run started past the
    auction gate — replacing an honestly pre-gate forecast with a
    post-gate-flagged one would downgrade the day's ledger entry for a
    marginal weather upgrade, so the evening edition stays.
    'replace': a pre-gate morning run supersedes the evening edition.

    The evening column rides an append-only log whose oldest rows predate
    the flag, so it arrives as object dtype with NaN holes — coerce before
    boolean algebra (`~` on an object Series is Python integer invert:
    ~True == -2, truthy, which silently turned every replacement into a
    keep).
    """
    ev = day_rows.get("evening", pd.Series(False, index=day_rows.index)).fillna(False).astype(bool)
    if evening or (~ev).any():
        return "keep"
    gate = pd.Timestamp(f"{delivery - pd.Timedelta(days=1):%Y-%m-%d} 12:00", tz="Europe/Berlin")
    if pd.Timestamp(now) > gate:
        return "keep-late"
    return "replace"


def fill_calibration_gaps(
    dataset: pd.DataFrame, features: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.DataFrame:
    """Fill ENTSO-E gaps in the 7 days before `delivery` with the pre-gate substitutes
    the delivery day uses: the surrogate load and the own-RES forecast, part by part.

    A day counts as a gap only if an hour with a cleared price lacks a value. Its last
    1-2 hours (local-day boundary) clear with the next day and are absent as rows on
    every run, so they alone never trigger a fill. Only missing values are written; the
    boundary rows of a gap day are added so they can take them.
    """
    res_cols = list(RES_TARGETS)
    for day in pd.date_range(delivery - pd.Timedelta(days=7), delivery - pd.Timedelta(days=1)):
        hrs = pd.date_range(day, periods=24, freq="1h", tz="UTC")
        sub = dataset.reindex(hrs)
        cleared = sub["price_eur_mwh"].notna()
        # the boundary price hours are healed by lear_forecast; demand the rest
        if cleared.sum() < 20 or not hrs.isin(features.index).all():
            continue
        load_gap = sub.loc[cleared, "load_forecast_mw"].isna().any()
        res_gap = sub.loc[cleared, res_cols].isna().any().any()
        if not (load_gap or res_gap):
            continue
        dataset = dataset.reindex(dataset.index.union(hrs))
        if load_gap:
            miss = hrs[sub["load_forecast_mw"].isna().to_numpy()]
            fill = load_surrogate_forecast(features, cache_dir, day)
            dataset.loc[miss, "load_forecast_mw"] = fill.reindex(miss).to_numpy()
            print(f"calibration gap {day:%Y-%m-%d}: load forecast filled by surrogate")
        if res_gap:
            parts = own_res_parts(features, dataset, cache_dir, day)
            for col in res_cols:
                miss = hrs[sub[col].isna().to_numpy()]
                dataset.loc[miss, col] = parts[col].reindex(miss).to_numpy()
            print(f"calibration gap {day:%Y-%m-%d}: RES forecast filled by own-RES")
    return dataset


def run_daily(
    cache_dir: Path,
    archive_dir: Path,
    features_path: Path,
    out_dir: Path,
    delivery_day=None,
    skip_fetch: bool = False,
    allow_ens_fallback: bool = False,
    refresh_only: bool = False,
    evening: bool = False,
    allow_load_surrogate: bool = False,
    nets_bundle: Path | None = None,
    t0_shadow: bool = False,
    t0_all_checkpoint: Path | None = None,
    site_models: tuple[str, ...] = ("nets",),
    primary: str = "nets",
    mix_from: str | None = None,
    t0ft_from: str | None = None,
    t0_blend_from: str | None = None,
    early_log: Path | None = None,
) -> Path | None:
    """Produce and publish the forecast for the next UTC day. Idempotent per day.

    `nets_bundle`: also forecast with the network ensemble (production/nets.py),
    logged to nets_log.parquet and published as the v2 `nets` block. Additive and
    fail-soft: LEAR publishes whatever happens to the networks.

    `t0_shadow`: also run the t0 foundation model (production/t0_shadow.py) on
    forecast runs of both editions, logged to t0_log/; fail-soft.
    `t0_all_checkpoint`: run the fine-tuned t0 (11 rows, no fuel prices) from these
    weights on forecast runs of both editions (production/t0_all_shadow.py,
    t0_nofuel_log/), with or without the nets; every run with the nets also logs the
    equal-weight nets + t0 mix to mix_log/ (published_mix_step). Fail-soft.
    `site_models`, `primary`, `mix_from`, `t0ft_from`, `t0_blend_from`: the site's model blocks and
    published model, see write_site_json. Every slot of a deployment must pass the same
    values, the refresh slots included.
    `early_log` (refresh runs): also log the forecast corrected with the day's earlier
    auction price into this folder (production/early_log.py), which must lie outside the
    public state repo; fail-soft.

    `evening` is the evening edition (plan addendum 2026-08-31): runs the
    night before the normal slot, targets the day AFTER tomorrow, builds on
    the just-archived 12Z ENS run plus the load surrogate (the TSO load
    forecast for that day does not exist yet), and is replaced by the next
    morning's regular run. `allow_load_surrogate` lets a morning retry slot
    publish with the surrogate when ENTSO-E has no load forecast (measured
    cost ~+0.3 EUR/MWh); the first slot stays strict so real data gets its
    chance to arrive.
    """
    now = datetime.now(UTC)
    if evening:
        allow_ens_fallback = True  # the 12Z vintage IS the evening's weather
        allow_load_surrogate = True
    delivery = (
        pd.Timestamp(delivery_day, tz="UTC")
        if delivery_day
        else pd.Timestamp(now.date() + timedelta(days=2 if evening else 1), tz="UTC")
    )
    run_date = (delivery - pd.Timedelta(days=1)).date()
    log_path = out_dir / "forecast_log.parquet"
    site_kw = {
        "site_models": tuple(site_models),
        "primary": primary,
        "mix_from": mix_from,
        "t0ft_from": t0ft_from,
        "t0_blend_from": t0_blend_from,
    }

    if refresh_only:
        # Post-auction slot: auction results publish ~12:45 CET/CEST, so a
        # price refresh now fills the actuals next to the morning forecast
        # and scores newly completed days. Never forecasts — a "forecast"
        # generated after the results are public would be worthless even
        # flagged, so a missed morning run stays an honest gap.
        end = delivery + pd.Timedelta(days=1)
        if not log_path.exists():
            print("refresh-only: no forecast log; nothing to refresh")
            return None
        if not skip_fetch:
            import requests
            from entsoe import EntsoePandasClient

            from pred_el_prices.config import entsoe_api_key
            from pred_el_prices.pipeline.entsoe import backfill

            client = EntsoePandasClient(api_key=entsoe_api_key())
            # Best-effort like the forecast path: during a platform outage
            # there are no new prices to fetch, so rewriting the site JSON
            # from cache is the correct (idempotent) outcome, not a failure.
            try:
                backfill(
                    client,
                    ["day_ahead_prices"],
                    pd.Timestamp("2015-01-01", tz="UTC"),
                    end,
                    cache_dir,
                )
            except requests.RequestException as e:
                print(f"WARN: ENTSO-E refresh failed ({e}); rewriting from cached prices")
            _refresh_fallback_prices(cache_dir, end)
        write_site_json(
            out_dir, log_path, shown_prices(cache_dir), quarter_prices(cache_dir, shown=True),
            cal_prices=site_prices(cache_dir), **site_kw,
        )  # fmt: skip
        if early_log is not None:  # after the site data is written; fail-soft
            from pred_el_prices.production.early_log import early_step

            early_step(
                out_dir, early_log, delivery, site_prices(cache_dir),
                now.isoformat(timespec="seconds"), None if skip_fetch else client,
            )  # fmt: skip
        print("refresh-only: site JSON rewritten with current prices")
        return out_dir / "latest.json"

    if not skip_fetch:
        import requests
        from entsoe import EntsoePandasClient

        from pred_el_prices.config import entsoe_api_key
        from pred_el_prices.pipeline.capacity import update_cache
        from pred_el_prices.pipeline.ecmwf import archive_run
        from pred_el_prices.pipeline.entsoe import backfill

        client = EntsoePandasClient(api_key=entsoe_api_key())
        # Best-effort: during a platform outage (2026-08-30/31: full 503 for
        # days) the fetch must not kill the run — the caches carry enough
        # history to forecast, and whatever is genuinely missing fails its
        # own specific check further down instead of dying here.
        entsoe_ok = True
        try:
            backfill(
                client,
                ["day_ahead_prices", "load_forecast", "wind_solar_forecast"],
                pd.Timestamp("2015-01-01", tz="UTC"),
                delivery + pd.Timedelta(days=1),
                cache_dir,
            )
        except requests.RequestException as e:
            entsoe_ok = False
            print(f"WARN: ENTSO-E refresh failed ({e}); proceeding on cached data")
        # network inputs; skipped when the platform just failed (no second ladder)
        if entsoe_ok:
            fetch_neighbour_loads(client, cache_dir, delivery + pd.Timedelta(days=1))
            fetch_control_areas(client, cache_dir, delivery + pd.Timedelta(days=1))
        _refresh_fallback_prices(cache_dir, delivery + pd.Timedelta(days=1))
        refresh_smard_features(cache_dir, delivery + pd.Timedelta(days=1))
        # Best-effort: monthly capacity barely moves day to day, and an empty
        # cache still fails loudly in hourly_capacity (2026-10-04: energy-charts
        # 503 on installed_power killed all three slots).
        try:
            update_cache(cache_dir)
        except requests.RequestException as e:
            print(f"WARN: capacity refresh failed ({e}); proceeding on cached data")
        # Best-effort: a failure must not kill the run — the 12Z fallback
        # may cover the day. Gap healing of older 00Z runs happens in the
        # evening archive-ens-12z workflow, outside the morning S3 herd.
        try:
            archive_run(run_date, archive_dir)
        except (FileNotFoundError, requests.RequestException) as e:
            print(f"WARN: 00Z ENS run {run_date} unavailable: {e}")
        if evening:
            # The 12Z run IS the evening's weather, but the dedicated
            # archiver can still be mid-download when this run starts (its
            # S3 crawl hit 45+ min on 2026-09-01 and the 21:50 slot raced
            # past it into a missing-features crash). Idempotent self-heal:
            # costs seconds when the file is there, saves the night when
            # it is not.
            try:
                archive_run(run_date - timedelta(days=1), archive_dir, run_hour=12)
            except (FileNotFoundError, requests.RequestException) as e:
                print(f"WARN: 12Z ENS run {run_date - timedelta(days=1)} unavailable: {e}")

    features = update_features(features_path, archive_dir, run_date, allow_ens_fallback)
    dataset, _ = build_dataset(cache_dir)
    prices = site_prices(cache_dir)
    shown = (shown_prices(cache_dir), quarter_prices(cache_dir, shown=True))  # the site's
    gate = pd.Timestamp(f"{delivery - pd.Timedelta(days=1):%Y-%m-%d} 12:00", tz="Europe/Berlin")
    # the networks are additive and fail-soft; the evening edition runs them on
    # substitute loads (DE surrogate, neighbour substitute), flagged, and the morning
    # run replaces them like the LEAR rows
    run_nets = nets_bundle is not None

    def vintage_of(day_hours) -> str:
        day_runs = pd.to_datetime(features.loc[day_hours, "run_date"]).dt.date
        return "00Z" if (day_runs == run_date).all() else "12Z"

    if log_path.exists():
        logged = pd.read_parquet(log_path)
        day_rows = logged[logged.index.normalize() == delivery]
        if len(day_rows):
            # Evening rows are a preview: a morning run replaces them (the
            # log stays append-only — scoring keeps the last row per hour).
            action = standing_day_action(day_rows, evening, now, delivery)
            if action == "keep":
                print(f"forecast for {delivery:%Y-%m-%d} already logged; refreshing site JSON only")
                # a slot whose nets (or t0/mix) step failed gets retried by the next
                # pre-gate slot
                retry = run_nets or t0_all_checkpoint is not None
                if retry and not evening and pd.Timestamp(now) <= gate:
                    retry_morning_steps(
                        nets_bundle, cache_dir, dataset, features, delivery, out_dir, prices,
                        now.isoformat(timespec="seconds"),
                        vintage_of(pd.date_range(delivery, periods=24, freq="1h", tz="UTC")),
                        allow_load_surrogate or flag_of(day_rows, "load_surrogate"), t0_shadow,
                        t0_all_checkpoint,
                    )  # fmt: skip
                write_site_json(out_dir, log_path, *shown, cal_prices=prices, **site_kw)
                return None
            if action == "keep-late":
                print(
                    f"evening edition for {delivery:%Y-%m-%d} stands; past the gate, "
                    "a post-gate replacement would downgrade the day"
                )
                write_site_json(out_dir, log_path, *shown, cal_prices=prices, **site_kw)
                return None
            print(f"evening edition for {delivery:%Y-%m-%d} logged; this run replaces it")

    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    load_d, load_surrogate = delivery_load(cache_dir, features, delivery, allow_load_surrogate)

    # Multi-day outage: ENTSO-E gaps in the trailing days would starve LEAR's
    # calibration lags (exog at d, d-1, d-7) even though prices kept flowing
    # through the refresh slots. Fill up to 7 such days with the same
    # pre-gate substitutes the delivery day uses — the surrogate load and the
    # own-RES forecast.
    if allow_load_surrogate:
        dataset = fill_calibration_gaps(dataset, features, cache_dir, delivery)

    res_parts = own_res_parts(features, dataset, cache_dir, delivery)
    own_res = own_res_total(res_parts)
    forecast = lear_forecast(dataset, delivery, load_d, own_res)

    entry = forecast.to_frame()
    entry["generated_utc"] = now.isoformat(timespec="seconds")
    entry["weather_vintage"] = vintage_of(delivery_hours)
    entry["evening"] = evening
    entry["load_surrogate"] = load_surrogate
    if log_path.exists():
        entry = pd.concat([pd.read_parquet(log_path), entry])
    out_dir.mkdir(parents=True, exist_ok=True)
    entry.to_parquet(log_path)

    if run_nets:
        nets_step(
            nets_bundle, cache_dir, dataset, features, delivery, out_dir, prices,
            entry["generated_utc"].iloc[-1], entry["weather_vintage"].iloc[-1],
            # LEAR's load input on every run, not only behind the surrogate: the nets
            # build their own gate-time copy (UTC 22-23 always from 24 h earlier, <= 2 gap
            # hours) and fall back to this one, flagged load_surrogate, where LEAR's copes.
            # 2026-10-25 (DST day): the cache lacked UTC 10-24 22:00, the first hour of
            # the 25-hour local day; LEAR never reads it, the nets' copy has no fill for it
            load_de_fallback=load_d,
            res_parts=res_parts, evening=evening,
        )  # fmt: skip
    # before the site JSON: the fine-tuned t0 (and with the nets their mix); both
    # editions, on the inputs this run already built (fail-soft)
    generated, vintage = entry["generated_utc"].iloc[-1], entry["weather_vintage"].iloc[-1]
    t0_rows = None
    if t0_shadow:  # zero-shot t0: shadow log (+ the learned mixes below)
        from pred_el_prices.production.t0_shadow import t0_step

        t0_rows = t0_step(
            out_dir, cache_dir, dataset, features, delivery, prices, load_d, res_parts,
            generated, vintage, load_surrogate, evening,
        )  # fmt: skip
    published_mix_step(
        out_dir, cache_dir, dataset, features, delivery, prices, load_d, res_parts,
        generated, vintage, load_surrogate, evening, t0_all_checkpoint, run_nets,
    )  # fmt: skip
    if run_nets and t0_rows is not None:  # learned mixes M1/M3: shadow log only, fail-soft
        from pred_el_prices.production.mix_learned import learned_step

        learned_step(
            out_dir, delivery, t0_rows, generated, evening,
            prices=prices, load_d=load_d, own_res=own_res, dataset=dataset,
        )  # fmt: skip
    write_site_json(out_dir, log_path, *shown, cal_prices=prices, **site_kw)
    print(f"forecast for {delivery:%Y-%m-%d} written to {out_dir}")
    return out_dir / "latest.json"
