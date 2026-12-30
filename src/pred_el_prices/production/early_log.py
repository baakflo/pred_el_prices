"""Private log: the published forecast corrected with the day's earlier DE-LU auction price.

ENTSO-E carries a second day-ahead price series for DE-LU next to the coupled auction
(classification sequence 2, quarter-hourly), written at 11:10 Berlin time on the day before
delivery, ahead of the 12:00 gate. The auction runs on the exchange's trading days
(is_auction_day): the last one before a weekend or closing day carries all days up to the
next one.

This step runs on the refresh slots (`pep forecast --refresh-only --early-log DIR`), after the
morning run and before or after the coupled auction's results: it reads the morning's logged
forecasts and past prices only (forecast days <= D-2), never a coupled price of D. Nothing
published reads the log.

Per delivery day D, on the 21 levels of the blend (mix.blend_t0; the fine-tuned t0 alone
on past days without zero-shot rows):
- features per hour: early price minus the median, and that gap's mean over the day. The hours of
  local D+1 (UTC 22-23 of D) are not covered and take the day's mean;
- median shift = weighted least squares on past days of the same kind, fresh (auction on
  D-1) or stale (earlier), weights 1 / max(|residual|, 5);
- the levels' distances from the median are scaled by one factor per kind, the one with the
  lowest pinball loss on the same past days.
Rows: `DIR/early_log/YYYY-MM.parquet`, the fetched prices: `DIR/cache/`. DIR lies in the
private repo: the state repo is public and gets neither.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter

from pred_el_prices.log import get_logger
from pred_el_prices.pipeline import cache
from pred_el_prices.production.common import DAY, pinball_rows
from pred_el_prices.production.mix import T0_COLS, blend_t0, read_t0, t0_history
from pred_el_prices.production.site import T0FT_LOG_DIR, T0FT_SEED_NAME, _write_partitions
from pred_el_prices.production.t0_shadow import LEVELS

log = get_logger(__name__)
LOG_DIR = "early_log"
DATASET = "entsoe/day_ahead_prices_seq2"
SEQUENCE = 2
HISTORY_FROM = pd.Timestamp("2025-10-01", tz="UTC")  # the fine-tuned t0's first PIT seed day
MIN_FIT_DAYS = 20
WIDTHS = np.round(np.arange(0.4, 1.31, 0.1), 1)
MEDIAN = T0_COLS.index("q50")


def is_auction_day(day: pd.Timestamp) -> bool:
    """Monday to Friday except the exchange's own closing days (neither the German nor the
    Austrian holidays). The rule gives its published 2026 and 2027 calendars; Good Friday
    is closed in 2026 and open in 2027."""
    e = easter(day.year)
    closed = {
        *(
            date(day.year, m, d)
            for m, d in ((1, 1), (5, 1), (10, 26), (12, 24), (12, 25), (12, 26), (12, 31))
        ),
        *(e + timedelta(days=k) for k in (1, 39, 50)),  # Easter Monday, Ascension, Whit Monday
    }
    if day.year <= 2026:
        closed.add(e - timedelta(days=2))
    return day.dayofweek < 5 and day.date() not in closed


def is_fresh(day: pd.Timestamp) -> bool:
    """Whether the auction for delivery day D ran on D-1."""
    return is_auction_day(day - DAY)


def fetch_early(client, cache_dir: Path, delivery: pd.Timestamp) -> None:
    """Sequence-2 prices up to `delivery` into the cache; the first run fetches the history."""
    from entsoe.exceptions import NoMatchingDataError
    from tenacity import retry, retry_if_exception, stop_after_attempt, wait_fixed

    from pred_el_prices.pipeline.entsoe import _is_retryable, month_ranges

    query = retry(
        stop=stop_after_attempt(4), wait=wait_fixed(15),
        retry=retry_if_exception(_is_retryable), reraise=True,
    )(client.query_day_ahead_prices_local)  # fmt: skip
    last = cache.last_timestamp(cache_dir, DATASET)
    start = HISTORY_FROM if last is None else min(last, delivery).normalize() - 3 * DAY
    for s, e in month_ranges(start, delivery + DAY):
        try:
            got = query("DE_LU", SEQUENCE, start=s, end=e, resolution="15min")
        except NoMatchingDataError:
            continue
        cache.upsert(cache_dir, DATASET, got.to_frame("price_eur_mwh"))


def early_hourly(cache_dir: Path) -> pd.Series:
    """Hourly means of the cached sequence-2 prices, complete hours only."""
    df = cache.load(cache_dir, DATASET)
    if df.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    g = df["price_eur_mwh"].resample("1h")
    return g.mean()[g.count() == 4]


def _same_edition_zs(out_dir: Path) -> pd.DataFrame:
    """Zero-shot t0 history excluding live days whose edition differs from fine-tuned t0."""
    zs_hist = t0_history(out_dir)
    ft_log = read_t0(out_dir, T0FT_LOG_DIR)
    zs_log = read_t0(out_dir)
    if ft_log is None or zs_log is None or zs_hist.empty:
        return zs_hist
    drop_days = set()
    ft_days = dict(iter(ft_log.groupby(ft_log.index.normalize())))
    zs_days = dict(iter(zs_log.groupby(zs_log.index.normalize())))
    for day in set(ft_days) & set(zs_days):
        ft_ev = "evening" in ft_days[day] and bool(ft_days[day]["evening"].eq(True).any())
        zs_ev = "evening" in zs_days[day] and bool(zs_days[day]["evening"].eq(True).any())
        if ft_ev != zs_ev:
            drop_days.add(day)
    if not drop_days:
        return zs_hist
    return zs_hist[~zs_hist.index.normalize().isin(drop_days)]


def base_history(out_dir: Path) -> pd.DataFrame:
    """The forecasts to correct (T0_COLS): the blend where both t0 have matching-edition
    rows, else the fine-tuned t0 alone."""
    ft = t0_history(out_dir, T0FT_SEED_NAME, T0FT_LOG_DIR)
    both = blend_t0(ft, _same_edition_zs(out_dir))
    return pd.concat([ft.loc[ft.index.difference(both.index), T0_COLS], both]).sort_index()


def _pinball(q: np.ndarray, y: np.ndarray) -> float:
    return float(pinball_rows(q, y, np.asarray(LEVELS)).mean())


def correct_day(
    base: pd.DataFrame, prices: pd.Series, early: pd.Series, delivery: pd.Timestamp
) -> tuple[pd.DataFrame, dict]:
    """D's 24 corrected rows (T0_COLS) and how they were made. Raises without D's base rows
    or early prices, or with fewer than MIN_FIT_DAYS past days of D's kind."""
    base = base[base.index < delivery + DAY]
    idx = base.index
    days = idx.normalize()
    q = np.sort(base[T0_COLS].to_numpy(dtype=float), axis=1)
    med = q[:, MEDIAN]
    local = idx.tz_convert("Europe/Berlin").tz_localize(None).normalize()
    covered = np.asarray(local == days.tz_localize(None))
    gap = pd.Series(
        np.where(covered, early.reindex(idx).to_numpy(dtype=float) - med, np.nan), index=idx
    )
    per_day = gap.groupby(days)
    n_have, n_want = (
        per_day.transform("count"),
        pd.Series(covered, index=idx).groupby(days).transform("sum"),
    )
    day_mean = per_day.transform("mean").where(n_have == n_want)
    x = np.column_stack([np.ones(len(idx)), gap.fillna(day_mean), day_mean])
    usable = np.isfinite(x).all(axis=1) & np.isfinite(med)

    of_d = np.asarray(days == delivery)
    if of_d.sum() != 24 or not usable[of_d].all():
        raise RuntimeError(f"no complete base forecast or early price for {delivery:%Y-%m-%d}")
    fresh = is_fresh(delivery)
    kind = {d: is_fresh(d) for d in days.unique()}
    past = np.asarray(days <= delivery - 2 * DAY) & usable
    past &= np.array([kind[d] for d in days]) == fresh
    actual = prices.reindex(idx).to_numpy(dtype=float)
    past &= np.isfinite(actual)
    n_days = int(days[past].nunique())
    if n_days < MIN_FIT_DAYS:
        raise RuntimeError(f"{n_days} past days of this kind, need {MIN_FIT_DAYS}")

    res = actual[past] - med[past]
    w = (1 / np.maximum(np.abs(res), 5.0))[:, None]
    a = x[past]
    beta = np.linalg.solve((a * w).T @ a + 1e-3 * np.eye(3), (a * w).T @ res)
    centre = med + x @ beta
    dev = q - med[:, None]
    losses = [_pinball(centre[past, None] + k * dev[past], actual[past]) for k in WIDTHS]
    width = float(WIDTHS[int(np.argmin(losses))])
    rows = pd.DataFrame(centre[of_d, None] + width * dev[of_d], index=idx[of_d], columns=T0_COLS)
    info = {
        "fresh": fresh, "fit_days": n_days, "width": width,
        **{f"b{i}": float(b) for i, b in enumerate(beta)},
        "early_eur_mwh": early.reindex(idx[of_d]).to_numpy(dtype=float),
    }  # fmt: skip
    return rows, info


def early_step(
    out_dir: Path, private_dir: Path, delivery: pd.Timestamp, prices: pd.Series,
    generated_utc: str, client=None,
) -> bool:  # fmt: skip
    """Log the corrected forecast for `delivery` once per standing base run. Never raises.
    `out_dir` is only read; everything is written under `private_dir`. `client`: None =
    cached early prices only."""
    cache_dir = Path(private_dir) / "cache"
    try:
        ft = read_t0(out_dir, T0FT_LOG_DIR)
        rows = ft[ft.index.normalize() == delivery] if ft is not None else None
        if rows is None or len(rows) != 24:
            log.info("early log: no forecast of %s to correct", f"{delivery:%Y-%m-%d}")
            return False
        stamp = str(rows["generated_utc"].iloc[0])
        log_df = read_t0(private_dir, LOG_DIR)
        if log_df is not None:
            done = log_df[log_df.index.normalize() == delivery]
            if len(done) == 24 and (done["base_generated_utc"] == stamp).all():
                log.info("early log: %s stands", f"{delivery:%Y-%m-%d}")
                return True
        if client is not None:
            fetch_early(client, cache_dir, delivery)
        zs = read_t0(out_dir)
        zs_day = zs[zs.index.normalize() == delivery] if zs is not None else None
        ft_ev = bool(rows["evening"].eq(True).any())
        zs_ev = (
            zs_day is not None
            and "evening" in zs_day
            and bool(zs_day["evening"].eq(True).any())
        )
        blended = (
            zs_day is not None
            and len(zs_day) == 24
            and bool(rows.index.isin(zs_day.index).all())
            and ft_ev == zs_ev
        )
        out, info = correct_day(base_history(out_dir), prices, early_hourly(cache_dir), delivery)
        out = out.astype("float32").assign(
            generated_utc=generated_utc,
            base_generated_utc=stamp,
            blend=blended,
            evening=ft_ev,
            **info,
        )
        out.index.name = "t"
        _write_partitions(Path(private_dir) / LOG_DIR, out)
        log.info(
            "early log: %s logged (%d fit days, width %s)",
            f"{delivery:%Y-%m-%d}",
            info["fit_days"],
            info["width"],
        )
        return True
    except Exception as e:  # noqa: BLE001 - a private log may not cost the refresh anything
        log.warning("::warning::early log failed (%s: %s)", type(e).__name__, e)
        return False
