"""Pre-gate weather features, RES/load surrogates, and 15-minute shape inputs (no torch).

Extracted from daily_forecast.py and production/nets.py so both live t0 models
and legacy networks share one pure pandas/scikit-learn module without circular
imports or neural-network dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pred_el_prices.features.dataset import NEIGHBOUR_ZONES
from pred_el_prices.features.ens_weather import run_features
from pred_el_prices.features.holidays import holiday_share
from pred_el_prices.features.tso_areas import entsoe_de_series
from pred_el_prices.log import get_logger
from pred_el_prices.models import qh_shape
from pred_el_prices.models.recalibrate import MIN_PIT_DAYS
from pred_el_prices.pipeline import cache
from pred_el_prices.pipeline.cache import atomic_to_parquet
from pred_el_prices.pipeline.capacity import hourly_capacity
from pred_el_prices.pipeline.entsoe import resample_hourly
from pred_el_prices.production.common import RES_TARGETS
from pred_el_prices.production.site import QH_START, quarter_prices

log = get_logger(__name__)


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
    all_days = set(day_of)
    primary_days = {d for d, r in zip(day_of, run_of, strict=True) if r == d - timedelta(days=1)}
    fallback_days = all_days - primary_days

    last_day = through_run_date + timedelta(days=1)
    next_start = (max(all_days) + timedelta(days=1)) if all_days else last_day
    candidate_days = sorted(
        fallback_days
        | {
            next_start + timedelta(days=k)
            for k in range(max(0, (last_day - next_start).days + 1))
        }
    )

    changed = False
    for day in candidate_days:
        primary = archive_path(day - timedelta(days=1), 0)
        fallback = archive_path(day - timedelta(days=2), 12)
        if primary.exists():
            rows = run_features(primary)
            features = pd.concat([features[features.index.normalize().date != day], rows])
            changed = True
            log.info("features appended for delivery %s (00Z run)", day)
        elif day in fallback_days:
            log.info("keeping 12Z fallback features for delivery %s (00Z still missing)", day)
        elif allow_fallback and fallback.exists():
            features = pd.concat([features, run_features(fallback)])
            changed = True
            log.info("features appended for delivery %s (12Z FALLBACK run)", day)
        else:
            log.info("no ECMWF archive for delivery %s", day)

    if changed:
        features = features.sort_index()
        atomic_to_parquet(features, features_path)
    return features


def own_res_total(parts: pd.DataFrame) -> pd.Series:
    """Aggregate MW of own_res_parts, summed in the same order as always."""
    total = pd.Series(0.0, index=parts.index)
    for target in RES_TARGETS:
        total += parts[target]
    return total


def own_res_parts(
    features: pd.DataFrame, dataset: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.DataFrame:
    """own_res_forecast per target (MW, columns = RES_TARGETS)."""
    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    if not delivery_hours.isin(features.index).all():
        raise RuntimeError(f"ENS features for delivery day {delivery:%Y-%m-%d} missing")

    targets = dataset[list(RES_TARGETS)].dropna()
    train_index = features.index.intersection(targets.index)
    train_index = train_index[train_index < delivery]
    capacity = hourly_capacity(cache_dir, train_index.union(delivery_hours), as_of=delivery)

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


def own_res_forecast(
    features: pd.DataFrame, dataset: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.Series:
    """Train on all history before `delivery`, predict its 24 hours (aggregate MW)."""
    return own_res_total(own_res_parts(features, dataset, cache_dir, delivery))


def load_surrogate_forecast(
    features: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.Series:
    """Surrogate for the TSO day-ahead load forecast (registered `load-de`)."""
    load_fc = entsoe_de_series(cache_dir, "load_forecast_mw")
    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    if not delivery_hours.isin(features.index).all():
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
    """The DE load input for `delivery` (24 UTC hours) and whether it is the surrogate."""
    load_fc = entsoe_de_series(cache_dir, "load_forecast_mw")
    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    load_d = load_fc.reindex(delivery_hours)
    missing = load_d.isna()
    if missing.sum() > 4:
        if not allow_surrogate:
            raise RuntimeError(
                f"ENTSO-E load forecast for {delivery:%Y-%m-%d} not yet published; retry later"
            )
        log.info(
            "load input: surrogate model (TSO forecast for %s unavailable)",
            f"{delivery:%Y-%m-%d}",
        )
        return load_surrogate_forecast(features, cache_dir, delivery), True
    if missing.any():
        lagged = load_fc.reindex(delivery_hours - pd.Timedelta(days=1))
        load_d = load_d.fillna(pd.Series(lagged.to_numpy(), index=delivery_hours))
        log.info("filled %d boundary hour(s) of load forecast from 24h-lag", int(missing.sum()))
    return load_d, False


def neighbour_load_surrogate(
    features: pd.DataFrame, cache_dir: Path, delivery: pd.Timestamp
) -> pd.Series:
    """Substitute for the summed neighbour load forecast of `delivery` (MW, 24 hours)."""
    parts = []
    for zone in NEIGHBOUR_ZONES:
        z = cache.load(cache_dir, f"entsoe/{zone}/load_forecast")
        if z.empty:
            raise RuntimeError(f"no {zone} load-forecast cache")
        parts.append(resample_hourly(z[["Forecasted Load"]])["Forecasted Load"].rename(zone))
    total = pd.concat(parts, axis=1).ffill().sum(axis=1, min_count=len(parts)).dropna()
    hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    if not hours.isin(features.index).all():
        raise RuntimeError(f"ENS features for delivery day {delivery:%Y-%m-%d} missing")
    weather = [c for c in features.columns if c.startswith(("t2m_", "ssrd_"))]

    def design(idx: pd.DatetimeIndex) -> pd.DataFrame:
        x = features.loc[idx, weather].copy()
        late = idx.hour >= 22  # the next local day: not published 24 h ahead
        lag1 = np.where(late, idx - pd.Timedelta(hours=48), idx - pd.Timedelta(hours=24))
        x["lag1"] = total.reindex(pd.DatetimeIndex(lag1)).to_numpy()
        x["lag7"] = total.reindex(idx - pd.Timedelta(days=7)).to_numpy()
        x["hour"] = idx.hour
        x["weekday"] = idx.dayofweek
        x["weekday_prev"] = (idx - pd.Timedelta(days=1)).dayofweek
        x["doy"] = idx.dayofyear
        for off in (-1, 0, 1):
            x[f"holiday_{off:+d}"] = holiday_share(idx, off)
        return x

    train = features.index.intersection(total.index)
    train = train[train < delivery - pd.Timedelta(days=1)]
    model = HistGradientBoostingRegressor(random_state=0)
    model.fit(design(train), total.reindex(train))
    return pd.Series(model.predict(design(hours)).clip(min=0.0), index=hours)


def fill_calibration_gaps(
    dataset: pd.DataFrame,
    features: pd.DataFrame,
    cache_dir: Path,
    delivery: pd.Timestamp,
    load_fn=None,
    res_fn=None,
) -> pd.DataFrame:
    """Fill ENTSO-E gaps in the 7 days before `delivery` with pre-gate substitutes."""
    load_fn = load_surrogate_forecast if load_fn is None else load_fn
    res_fn = own_res_parts if res_fn is None else res_fn
    res_cols = list(RES_TARGETS)
    for day in pd.date_range(delivery - pd.Timedelta(days=7), delivery - pd.Timedelta(days=1)):
        hrs = pd.date_range(day, periods=24, freq="1h", tz="UTC")
        sub = dataset.reindex(hrs)
        cleared = sub["price_eur_mwh"].notna()
        if cleared.sum() < 20 or not hrs.isin(features.index).all():
            continue
        load_gap = sub.loc[cleared, "load_forecast_mw"].isna().any()
        res_gap = sub.loc[cleared, res_cols].isna().any().any()
        if not (load_gap or res_gap):
            continue
        dataset = dataset.reindex(dataset.index.union(hrs))
        if load_gap:
            miss = hrs[sub["load_forecast_mw"].isna().to_numpy()]
            fill = load_fn(features, cache_dir, day)
            dataset.loc[miss, "load_forecast_mw"] = fill.reindex(miss).to_numpy()
            log.info("calibration gap %s: load forecast filled by surrogate", f"{day:%Y-%m-%d}")
        if res_gap:
            parts = res_fn(features, dataset, cache_dir, day)
            for col in res_cols:
                miss = hrs[sub[col].isna().to_numpy()]
                dataset.loc[miss, col] = parts[col].reindex(miss).to_numpy()
            log.info("calibration gap %s: RES forecast filled by own-RES", f"{day:%Y-%m-%d}")
    return dataset


@dataclass
class QHInputs:
    """Quarter-hour shape inputs from the caches: TSO 15-min load forecast, TSO hourly
    wind/solar (training side only), 15-min prices (targets)."""

    load15: pd.Series
    solar_h: pd.Series
    wind_h: pd.Series
    price15: pd.Series

    @classmethod
    def from_cache(cls, cache_dir: Path) -> QHInputs:
        start = QH_START - pd.Timedelta(days=2)
        load15 = entsoe_de_series(cache_dir, "load_forecast_mw", "15min", start)
        ws = {
            c: entsoe_de_series(cache_dir, c, "1h", start)
            for c in ("solar_forecast_mw", "wind_onshore_forecast_mw", "wind_offshore_forecast_mw")
        }
        return cls(
            load15.dropna(),
            ws["solar_forecast_mw"],
            ws["wind_onshore_forecast_mw"] + ws["wind_offshore_forecast_mw"],
            quarter_prices(cache_dir),
        )


def quarter_shape(
    q50_hourly: pd.Series,
    delivery: pd.Timestamp,
    res_parts: pd.DataFrame,
    p_hist: pd.Series,
    qh: QHInputs,
    load_hourly: pd.Series | None = None,
) -> pd.Series | None:
    """The delivery day's 96 quarter-hour deviations from their hour (EUR/MWh, zero mean
    within each hour): the median shape model refit on history through D-2."""
    quarters = pd.date_range(delivery, periods=96, freq="15min")
    p_hour = pd.concat([p_hist[p_hist.index < delivery].dropna(), q50_hourly])

    hrs = pd.date_range(delivery - pd.Timedelta(hours=1), periods=26, freq="1h")
    if load_hourly is not None:
        ld = qh_shape.interp_quarters(load_hourly.reindex(hrs).ffill().bfill())
    else:
        ld = qh.load15.reindex(pd.date_range(hrs[0], periods=104, freq="15min"))
        b = ld.index >= delivery + pd.Timedelta(hours=22)
        ld[b] = qh.load15.reindex(ld.index[b] - pd.Timedelta(days=1)).to_numpy()
    solar = res_parts["solar_forecast_mw"].reindex(hrs).ffill().bfill()
    wind = (
        (res_parts["wind_onshore_forecast_mw"] + res_parts["wind_offshore_forecast_mw"])
        .reindex(hrs)
        .ffill()
        .bfill()
    )
    if ld.reindex(quarters).isna().any():
        log.info("nets: no 15-min load forecast for %s; hourly repeated x4", f"{delivery:%Y-%m-%d}")
        return None
    p_d = p_hour.reindex(hrs).ffill().bfill()
    f_d = qh_shape.features(ld, solar, wind, p_d).reindex(quarters)

    y = qh_shape.target(qh.price15)
    f_all = qh_shape.features(qh.load15, qh.solar_h, qh.wind_h, p_hour)
    tr = f_all.index[f_all.index.normalize() <= delivery - pd.Timedelta(days=2)]
    f_tr = f_all.loc[tr.intersection(y.index)].dropna()
    if len(f_tr) < 96 * MIN_PIT_DAYS:
        log.info(
            "nets: %d shape training quarters (no median history?); repeated x4",
            len(f_tr),
        )
        return None
    return qh_shape.fit_predict(f_tr, y, f_d)
