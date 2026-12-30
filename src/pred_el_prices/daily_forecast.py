"""Daily pre-gate production forecast orchestrator for the public site.

Coordinates daily cache refreshes, weather feature updates, LEAR + fine-tuned t0
(and optional zero-shot / legacy network) forecasting, pre-gate retry slots, and
site JSON publication. Sub-responsibilities live in focused modules under
`pred_el_prices.production`:
- `production/common.py`: shared constants, gate timing, flags, pinball loss
- `production/surrogates.py`: weather features, own-RES & load surrogates, 15-min shape
- `production/prices.py`: clearing-price loaders and best-effort cache refreshes
- `production/site_builder.py`: `SiteConfig`, `write_site_json`, `backfill_history`
- `production/t0_ft.py` & `production/t0_shadow.py`: fine-tuned and zero-shot t0
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from pred_el_prices.features.dataset import build_dataset
from pred_el_prices.log import get_logger
from pred_el_prices.models.lear import forecast_day
from pred_el_prices.pipeline.cache import atomic_to_parquet
from pred_el_prices.pipeline.entsoe import describe_error
from pred_el_prices.production import surrogates
from pred_el_prices.production.common import RES_TARGETS, day_gate, flag_of
from pred_el_prices.production.prices import (
    AREA_SEED_DAYS,
    fetch_control_areas,
    fetch_neighbour_loads,
    refresh_fallback_prices,
    refresh_smard_features,
    shown_prices,
    site_prices,
)
from pred_el_prices.production.site import quarter_prices
from pred_el_prices.production.site_builder import (
    MODEL_LABEL,
    NOTE_EVENING,
    NOTE_GATE_MISSED,
    NOTE_GATE_OK,
    NOTE_LOAD_SURROGATE,
    NOTE_RES,
    SiteConfig,
    _lear_day,
    _naive_mae,
    _write_day_files,
    backfill_history,
    write_site_json,
)
from pred_el_prices.production.surrogates import (
    delivery_load,
    load_surrogate_forecast,
    own_res_forecast,
    own_res_parts,
    own_res_total,
    update_features,
)

log = get_logger(__name__)
_refresh_fallback_prices = refresh_fallback_prices

WINDOW = 364
LAG_BURN_IN_DAYS = 7

__all__ = [
    "AREA_SEED_DAYS",
    "LAG_BURN_IN_DAYS",
    "MODEL_LABEL",
    "NOTE_EVENING",
    "NOTE_GATE_MISSED",
    "NOTE_GATE_OK",
    "NOTE_LOAD_SURROGATE",
    "NOTE_RES",
    "RES_TARGETS",
    "WINDOW",
    "SiteConfig",
    "_lear_day",
    "_naive_mae",
    "_refresh_fallback_prices",
    "_write_day_files",
    "backfill_history",
    "delivery_load",
    "fetch_control_areas",
    "fetch_neighbour_loads",
    "fill_calibration_gaps",
    "flag_of",
    "lear_forecast",
    "load_surrogate_forecast",
    "nets_logged",
    "nets_step",
    "own_res_forecast",
    "own_res_parts",
    "own_res_total",
    "published_mix_step",
    "refresh_smard_features",
    "retry_morning_steps",
    "run_daily",
    "shown_prices",
    "site_prices",
    "standing_day_action",
    "update_features",
    "write_site_json",
]


def fill_calibration_gaps(
    dataset: pd.DataFrame, features: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.DataFrame:
    """Fill ENTSO-E gaps in the 7 days before `delivery` with pre-gate substitutes."""
    return surrogates.fill_calibration_gaps(
        dataset,
        features,
        cache_dir,
        delivery,
        load_fn=load_surrogate_forecast,
        res_fn=own_res_parts,
    )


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
        "res_forecast_mw": dataset[list(RES_TARGETS)].sum(axis=1),
    }
    frame_all = pd.DataFrame(cols)

    last_hours = pd.date_range(delivery - pd.Timedelta(hours=24), periods=24, freq="1h", tz="UTC")
    frame_all = frame_all.reindex(frame_all.index.union(last_hours))
    boundary = frame_all.loc[last_hours]
    n_missing = int(boundary.isna().any(axis=1).sum())
    if 0 < n_missing <= 4:
        lagged = frame_all.reindex(last_hours - pd.Timedelta(days=1)).set_axis(last_hours)
        frame_all.loc[last_hours] = boundary.fillna(lagged)
        log.info("healed %d boundary hour(s) of the calibration frame from 24h-lag", n_missing)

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


def nets_logged(out_dir: Path, delivery: pd.Timestamp) -> bool:
    """Whether a standing morning (non-evening) nets forecast exists for `delivery`."""
    from pred_el_prices.production import site as nets_site

    path = out_dir / nets_site.LOG_DIR
    if not nets_site.log_exists(path):
        return False
    log_df = nets_site.read_log(path)
    rows = (log_df.index.normalize() == delivery) & (log_df["kind"] == "h")
    if "evening" in log_df:
        rows &= ~log_df["evening"].eq(True)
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
    """Network forecast for `delivery`, appended to the nets log. Never raises."""
    try:
        from pred_el_prices.models.qnn import load_bundle
        from pred_el_prices.production import nets
        from pred_el_prices.production import site as nets_site

        networks, meta = load_bundle(bundle_path)
        if res_parts is None:
            res_parts = own_res_parts(features, dataset, cache_dir, delivery)
        nb = surrogates.neighbour_load_surrogate(features, cache_dir, delivery) if evening else None
        log_path = out_dir / nets_site.LOG_DIR
        history = nets.load_history(out_dir / nets_site.SEED_NAME, log_path)
        hourly, quarters, flags = nets.forecast_day(
            networks,
            meta,
            delivery,
            dataset,
            cache_dir,
            res_parts,
            history,
            prices,
            surrogates.QHInputs.from_cache(cache_dir),
            load_de_fallback,
            nb,
            evening,
        )
        rows = nets_site.log_rows(
            hourly, quarters, {**flags, "weather_vintage": weather_vintage}, generated_utc
        )
        nets_site.append_log(log_path, rows)
        log.info(
            "nets: %d networks (trained through %s), PIT days %s, 15-min shape %s",
            len(networks),
            meta["trained_through"],
            flags["recal_days"],
            flags["shaped"],
        )
        return True
    except Exception as e:  # noqa: BLE001 - additive path: nothing here may cost LEAR the day
        log.warning("::warning::nets step failed (%s: %s); LEAR publishes alone", type(e).__name__, e)
        return False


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
    """Fine-tuned t0 (and with `run_nets`, equal-weight nets+t0 mix). Never raises."""
    from pred_el_prices.production.mix import WITH_T0_ALL, mix_step

    rows = None
    if t0_all_checkpoint is not None and load_d is not None and res_parts is not None:
        from pred_el_prices.production.t0_ft import t0_all_step

        rows = t0_all_step(
            out_dir,
            cache_dir,
            dataset,
            features,
            delivery,
            prices,
            load_d,
            res_parts,
            generated_utc,
            weather_vintage,
            load_surrogate,
            checkpoint=t0_all_checkpoint,
            evening=evening,
        )
    if rows is None and (run_nets or t0_all_checkpoint is not None):
        log.warning(
            "::warning::PUBLISHED FORECAST FALLBACK: no fine-tuned t0 forecast for %s (weights %s)",
            f"{delivery:%Y-%m-%d}",
            t0_all_checkpoint,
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
    """Pre-gate retry slot behind a standing LEAR forecast: rerun missing model steps."""
    from pred_el_prices.production.mix import WITH_T0_ALL, mix_logged
    from pred_el_prices.production.t0_shadow import logged as t0_zs_logged

    with_nets = bundle_path is not None
    if with_nets:
        redo_nets = not nets_logged(out_dir, delivery)
        redo_t0_ft = redo_nets or not mix_logged(out_dir, delivery, WITH_T0_ALL)
        redo_t0_zs = t0_shadow and redo_t0_ft
    else:
        from pred_el_prices.production.t0_ft import logged as t0ft_logged

        redo_nets = False
        redo_t0_ft = t0_all_checkpoint is not None and not t0ft_logged(out_dir, delivery)
        redo_t0_zs = t0_shadow and not t0_zs_logged(out_dir, delivery)
    if not (redo_nets or redo_t0_zs or (redo_t0_ft and (with_nets or t0_all_checkpoint is not None))):
        return
    load_d = res_parts = None
    load_surrogate = False
    try:
        load_d, load_surrogate = delivery_load(cache_dir, features, delivery, allow_load_surrogate)
        res_parts = own_res_parts(features, dataset, cache_dir, delivery)
    except Exception as e:  # noqa: BLE001 - the steps below fail soft on their own
        log.warning("WARN: retry inputs incomplete (%s: %s)", type(e).__name__, e)
    if redo_nets:
        nets_step(
            bundle_path,
            cache_dir,
            dataset,
            features,
            delivery,
            out_dir,
            prices,
            generated_utc,
            weather_vintage,
            load_de_fallback=load_d,
            res_parts=res_parts,
        )
    t0_rows = None
    if redo_t0_zs and load_d is not None and res_parts is not None:
        from pred_el_prices.production.t0_shadow import t0_step

        t0_rows = t0_step(
            out_dir,
            cache_dir,
            dataset,
            features,
            delivery,
            prices,
            load_d,
            res_parts,
            generated_utc,
            weather_vintage,
            load_surrogate,
            False,
        )
    if with_nets or redo_t0_ft:
        published_mix_step(
            out_dir,
            cache_dir,
            dataset,
            features,
            delivery,
            prices,
            load_d,
            res_parts,
            generated_utc,
            weather_vintage,
            load_surrogate,
            False,
            t0_all_checkpoint,
            with_nets,
        )
    if with_nets and t0_rows is not None:
        from pred_el_prices.production.mix_learned import learned_step

        learned_step(
            out_dir,
            delivery,
            t0_rows,
            generated_utc,
            prices=prices,
            load_d=load_d,
            own_res=own_res_total(res_parts),
            dataset=dataset,
        )


def standing_day_action(day_rows: pd.DataFrame, evening: bool, now, delivery: pd.Timestamp) -> str:
    """Decide what a run does when `delivery` already has logged rows ('keep'/'keep-late'/'replace')."""
    ev = day_rows.get("evening", pd.Series(False, index=day_rows.index)).fillna(False).astype(bool)
    if evening or (~ev).any():
        return "keep"
    if pd.Timestamp(now) > day_gate(delivery):
        return "keep-late"
    return "replace"


def _refresh_caches_for_forecast(
    cache_dir: Path, archive_dir: Path, delivery: pd.Timestamp, run_date, evening: bool
) -> None:
    """Best-effort refresh of ENTSO-E, SMARD, energy-charts, capacity, and ECMWF caches."""
    import requests
    from entsoe import EntsoePandasClient

    from pred_el_prices.config import entsoe_api_key
    from pred_el_prices.pipeline.capacity import update_cache
    from pred_el_prices.pipeline.ecmwf import archive_run
    from pred_el_prices.pipeline.entsoe import backfill

    end = delivery + pd.Timedelta(days=1)
    client = EntsoePandasClient(api_key=entsoe_api_key())
    entsoe_ok = True
    try:
        backfill(
            client,
            ["day_ahead_prices", "load_forecast", "wind_solar_forecast"],
            pd.Timestamp("2015-01-01", tz="UTC"),
            end,
            cache_dir,
        )
    except requests.RequestException as e:
        entsoe_ok = False
        log.warning("WARN: ENTSO-E refresh failed (%s); proceeding on cached data", describe_error(e))
    if entsoe_ok:
        fetch_neighbour_loads(client, cache_dir, end)
        fetch_control_areas(client, cache_dir, end)
    refresh_fallback_prices(cache_dir, end)
    refresh_smard_features(cache_dir, end)
    try:
        update_cache(cache_dir)
    except requests.RequestException as e:
        log.warning("WARN: capacity refresh failed (%s); proceeding on cached data", describe_error(e))
    if not evening:
        try:
            archive_run(run_date, archive_dir)
        except (FileNotFoundError, requests.RequestException) as e:
            log.warning("WARN: 00Z ENS run %s unavailable: %s", run_date, e)
    else:
        try:
            archive_run(run_date - timedelta(days=1), archive_dir, run_hour=12)
        except (FileNotFoundError, requests.RequestException) as e:
            log.warning("WARN: 12Z ENS run %s unavailable: %s", run_date - timedelta(days=1), e)


def _run_refresh_only(
    cache_dir: Path,
    out_dir: Path,
    log_path: Path,
    delivery: pd.Timestamp,
    now: datetime,
    skip_fetch: bool,
    site_kw: dict,
    early_log: Path | None,
) -> Path | None:
    """Post-auction refresh slot: update clearing prices, rewrite site JSON, log early auction."""
    end = delivery + pd.Timedelta(days=1)
    if not log_path.exists():
        log.info("refresh-only: no forecast log; nothing to refresh")
        return None
    client = None
    if not skip_fetch:
        import requests
        from entsoe import EntsoePandasClient

        from pred_el_prices.config import entsoe_api_key
        from pred_el_prices.pipeline.entsoe import backfill

        client = EntsoePandasClient(api_key=entsoe_api_key())
        try:
            backfill(
                client,
                ["day_ahead_prices"],
                pd.Timestamp("2015-01-01", tz="UTC"),
                end,
                cache_dir,
            )
        except requests.RequestException as e:
            log.warning(
                "WARN: ENTSO-E refresh failed (%s); rewriting from cached prices",
                describe_error(e),
            )
        refresh_fallback_prices(cache_dir, end)
    write_site_json(
        out_dir,
        log_path,
        shown_prices(cache_dir),
        quarter_prices(cache_dir, shown=True),
        cal_prices=site_prices(cache_dir),
        **site_kw,
    )
    if early_log is not None:
        from pred_el_prices.production.early_log import early_step

        early_step(
            out_dir,
            early_log,
            delivery,
            site_prices(cache_dir),
            now.isoformat(timespec="seconds"),
            None if skip_fetch else client,
        )
    log.info("refresh-only: site JSON rewritten with current prices")
    return out_dir / "latest.json"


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
    """Produce and publish the forecast for the next UTC day. Idempotent per day."""
    now = datetime.now(UTC)
    if evening:
        allow_ens_fallback = True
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
        return _run_refresh_only(
            cache_dir, out_dir, log_path, delivery, now, skip_fetch, site_kw, early_log
        )

    if not skip_fetch:
        _refresh_caches_for_forecast(cache_dir, archive_dir, delivery, run_date, evening)

    features = update_features(features_path, archive_dir, run_date, allow_ens_fallback)
    dataset, _ = build_dataset(cache_dir)
    prices = site_prices(cache_dir)
    shown = (shown_prices(cache_dir), quarter_prices(cache_dir, shown=True))
    gate = day_gate(delivery)
    run_nets = nets_bundle is not None

    def vintage_of(day_hours) -> str:
        day_runs = pd.to_datetime(features.loc[day_hours, "run_date"]).dt.date
        return "00Z" if (day_runs == run_date).all() else "12Z"

    if log_path.exists():
        logged = pd.read_parquet(log_path)
        day_rows = logged[logged.index.normalize() == delivery]
        if len(day_rows):
            action = standing_day_action(day_rows, evening, now, delivery)
            if action == "keep":
                log.info(
                    "forecast for %s already logged; refreshing site JSON only",
                    f"{delivery:%Y-%m-%d}",
                )
                retry = run_nets or t0_all_checkpoint is not None or t0_shadow
                if retry and not evening and pd.Timestamp(now) <= gate:
                    retry_morning_steps(
                        nets_bundle,
                        cache_dir,
                        dataset,
                        features,
                        delivery,
                        out_dir,
                        prices,
                        now.isoformat(timespec="seconds"),
                        vintage_of(pd.date_range(delivery, periods=24, freq="1h", tz="UTC")),
                        allow_load_surrogate or flag_of(day_rows, "load_surrogate"),
                        t0_shadow,
                        t0_all_checkpoint,
                    )
                write_site_json(out_dir, log_path, *shown, cal_prices=prices, **site_kw)
                return None
            if action == "keep-late":
                log.info(
                    "evening edition for %s stands; past the gate, a post-gate replacement "
                    "would downgrade the day",
                    f"{delivery:%Y-%m-%d}",
                )
                write_site_json(out_dir, log_path, *shown, cal_prices=prices, **site_kw)
                return None
            log.info("evening edition for %s logged; this run replaces it", f"{delivery:%Y-%m-%d}")

    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    load_d, load_surrogate = delivery_load(cache_dir, features, delivery, allow_load_surrogate)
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
    atomic_to_parquet(entry, log_path)

    generated, vintage = entry["generated_utc"].iloc[-1], entry["weather_vintage"].iloc[-1]
    if run_nets:
        nets_step(
            nets_bundle,
            cache_dir,
            dataset,
            features,
            delivery,
            out_dir,
            prices,
            generated,
            vintage,
            load_de_fallback=load_d,
            res_parts=res_parts,
            evening=evening,
        )
    t0_rows = None
    if t0_shadow:
        from pred_el_prices.production.t0_shadow import t0_step

        t0_rows = t0_step(
            out_dir,
            cache_dir,
            dataset,
            features,
            delivery,
            prices,
            load_d,
            res_parts,
            generated,
            vintage,
            load_surrogate,
            evening,
        )
    published_mix_step(
        out_dir,
        cache_dir,
        dataset,
        features,
        delivery,
        prices,
        load_d,
        res_parts,
        generated,
        vintage,
        load_surrogate,
        evening,
        t0_all_checkpoint,
        run_nets,
    )
    if run_nets and t0_rows is not None:
        from pred_el_prices.production.mix_learned import learned_step

        learned_step(
            out_dir,
            delivery,
            t0_rows,
            generated,
            evening,
            prices=prices,
            load_d=load_d,
            own_res=own_res,
            dataset=dataset,
        )
    write_site_json(out_dir, log_path, *shown, cal_prices=prices, **site_kw)
    log.info("forecast for %s written to %s", f"{delivery:%Y-%m-%d}", out_dir)
    return out_dir / "latest.json"
