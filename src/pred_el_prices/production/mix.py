"""Equal-weight quantile mix of the nets and t0 (pandas/scipy only, no torch).

Mix = the plain average of the nets' recalibrated percentiles and t0's, level by level
(the evaluated variant: fair replay 2026-10-16, best in both editions). Averaging two
monotone quantile functions keeps the result monotone. t0 forecasts 21 levels, so it is
first put on the nets' 99-level grid. Quarter-hours keep the nets' within-hour shape.

t0 is recalibrated where its rows are consumed (the site's t0 block and the mix; the t0
log stays raw), by the nets' rule (models.recalibrate.recalibrate_day): on the 99-level
grid, PIT of t0's own past forecasts against the clearing prices, forecast days <= D-2
in a trailing 365-day window, raw below 28 PIT days. The history is the PIT seed
(`t0_pit_seed.parquet`, `pep seed-t0-pit`: the gate-safe t0-B year backtest) plus the
standing t0 log rows, which win; any edition, as for the nets (T0Calibration).

Logged every forecast run (both editions) to `mix_log/YYYY-MM.parquet` next to the nets
log, in the nets log's layout (kind "h": 24 hourly rows, kind "qh": 96 quarter-hour rows,
final percentiles only - nothing recalibrates on the mix itself), with the nets run's
flags plus `components` ("nets+t0", or "nets" when t0 failed that run: then the rows are
the nets' own), `nets_generated_utc` (the nets run the mix was built on) and
`t0_recal_days` (t0's PIT days; 0: raw t0). The nets are required: without them nothing
is logged.

Since the t0-all go-live (cut-over delivery 2026-11-12) the mix this log holds is the
PUBLISHED forecast: the nets and the fine-tuned t0 (production/t0_all_shadow.py), t0-all
raw (no PIT seed exists for it) on the 99-level grid, `components` "nets+t0-all";
`pep forecast --primary mix` (site models nets alone) publishes it inside the site's
`nets` block (site.nets_block_days). A run whose t0-all failed logs the nets' own rows,
`components` "nets" and `t0_missing` True, and the nets block shows the nets.

With `pep forecast --site-models nets,t0,mix` the site's `t0` and `mix` sibling blocks
(site_days) stay the zero-shot t0 and its mix, mixed at site-build time from the standing
nets and t0 rows (a logged mix stands only with zero-shot components), so the blocks reach
back to the start of the t0 log.

From the t0-only cut-over (`pep forecast --t0ft-from`) the published forecast is the
fine-tuned t0 without fuel rows alone (t0ft_block_days): its standing log rows
(`t0_nofuel_log/`), recalibrated by the same rule on its own history (the PIT seed
`t0ft_pit_seed.parquet`, its fine-tuning run's out-of-sample forecasts, plus its log),
quarters = the hours shifted by the 15-minute shape logged with them (t0_quarters; rows
without it repeat the hour, `flat_quarters`), inside the site's `nets` block. No nets,
no mix. With `--t0-blend-from`, days from that one on carry the fine-tuned and the
zero-shot t0 averaged level by level (ft_share), recalibrated on the same average of
their past forecasts.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from pred_el_prices.features.holidays import FEDERAL, year_shares
from pred_el_prices.log import get_logger
from pred_el_prices.models.recalibrate import PIT_WINDOW_DAYS, recalibrate_day
from pred_el_prices.production.common import PRICE_BOUNDS, Q_COLS, QUANTILES, flag_of
from pred_el_prices.production.site import (
    LOG_DIR,
    MIX_LOG_DIR,
    MIX_WITH_T0,
    MIX_WITH_T0_ALL,
    T0_BLEND_LABEL,
    T0_SEED_NAME,
    T0FT_LABEL,
    T0FT_LOG_DIR,
    T0FT_PUB_LOG_DIR,
    T0FT_SEED_NAME,
    _write_partitions,
    by_day,
    log_exists,
    read_log,
    read_partitions,
)
from pred_el_prices.production.t0_shadow import LEVELS as T0_LEVELS
from pred_el_prices.production.t0_shadow import LOG_DIR as T0_LOG_DIR
from pred_el_prices.production.t0_shadow import Q_NAMES as T0_COLS

logger = get_logger(__name__)
# the fine-tuned t0's logged 15-minute shape: quarter k of the hour minus the hour (median)
QH_DEV = [f"qh_dev_{k}" for k in range(4)]
WITH_T0, WITH_T0_ALL, NETS_ONLY = MIX_WITH_T0, MIX_WITH_T0_ALL, "nets"
# carried from the nets rows: provenance and substitute-input flags, as in the nets log
CARRY = [
    "trained_through",
    "weather_vintage",
    "evening",
    "load_surrogate",
    "neighbour_surrogate",
    "backfill",
]


def t0_on_grid(t0: pd.DataFrame) -> pd.DataFrame:
    """t0's 21 levels (q01, q05, q10..q90, q95, q99) on the 99-level grid (Q_COLS).

    PCHIP through the quantile function, levels -> prices. It is monotone wherever the
    knots are (no overshoot between levels, unlike a cubic spline), passes through t0's own
    levels exactly, and keeps a continuous slope, so the implied density has no steps at
    the knots as linear interpolation would give (most visible in the wide 0.01-0.05 and
    0.95-0.99 tails). The grid lies inside [0.01, 0.99], t0's own outer levels: no
    extrapolation. Knots are sorted first, as the nets' Vincentized percentiles are.
    """
    from scipy.interpolate import PchipInterpolator

    knots = np.sort(t0[T0_COLS].to_numpy(dtype=float), axis=1)
    q = PchipInterpolator(T0_LEVELS, knots, axis=1, extrapolate=False)(QUANTILES)
    return pd.DataFrame(q, index=t0.index, columns=Q_COLS)


class T0Calibration:
    """t0's PIT recalibration: its past hourly forecasts on the 99-level grid and the
    hourly clearing prices they are scored on.

    `history`: t0 rows (T0_COLS) of past runs, one per hour (seed + standing log rows).
    The day's own rows may be among them: recalibrate_day reads days <= D-2 only.
    """

    def __init__(self, history: pd.DataFrame, prices: pd.Series):
        self.history = (
            t0_on_grid(history.sort_index())
            if len(history)
            else pd.DataFrame(columns=Q_COLS, index=pd.DatetimeIndex([], tz="UTC"))
        )
        self.prices = prices

    @classmethod
    def from_dir(
        cls,
        out_dir: Path,
        prices: pd.Series,
        seed_name: str = T0_SEED_NAME,
        log_dir: str = T0_LOG_DIR,
    ) -> "T0Calibration":
        return cls(t0_history(out_dir, seed_name, log_dir), prices)

    def hourly(self, t0: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """One day's t0 rows (24 hours, T0_COLS) on the grid, recalibrated: (frame, PIT
        days; 0 = too little history, t0's own percentiles unchanged)."""
        g = t0_on_grid(t0.sort_index())
        q, n_days = recalibrate_day(
            g.to_numpy(), self.history, self.prices, g.index[0].normalize(),
            bounds=PRICE_BOUNDS,
        )  # fmt: skip
        return pd.DataFrame(q, index=g.index, columns=Q_COLS), n_days


def t0_history(
    out_dir: Path, seed_name: str = T0_SEED_NAME, log_dir: str = T0_LOG_DIR
) -> pd.DataFrame:
    """t0's past hourly forecasts (T0_COLS): the PIT seed (`pep seed-t0-pit`) and the
    standing t0 log rows, which win where both exist. `seed_name` / `log_dir`: the
    zero-shot t0's by default; T0FT_SEED_NAME / T0FT_LOG_DIR for the fine-tuned t0."""
    parts = []
    seed = Path(out_dir) / seed_name
    if seed.exists():
        parts.append(pd.read_parquet(seed)[T0_COLS])
    log = read_t0(out_dir, log_dir)
    if log is not None:
        parts.append(log[T0_COLS])
    if not parts:
        return pd.DataFrame(columns=T0_COLS, index=pd.DatetimeIndex([], tz="UTC"))
    hist = pd.concat(parts)
    return hist[~hist.index.duplicated(keep="last")].sort_index()


def seed_t0_pit(quantiles_path: Path, before: pd.Timestamp) -> pd.DataFrame:
    """t0's PIT seed: the hourly rows (T0_COLS) of a t0 backtest over the 400 days
    before `before` (the first t0 log day), in the t0 log's layout.

    Meant for the P65-P69 arm B year (`runs/t0-compare/t0_B.parquet` of the neural repo,
    2025-09-01..2026-09-24): gate-safe inputs built as t0_shadow builds them (context to
    local midnight of D, residual load with own RES for D, 00Z ENS = the morning edition),
    the weights MODEL_REVISION pins."""
    raw = pd.read_parquet(quantiles_path)
    # the PIT window is 365 days; the margin as the nets' seed (production/nets.seed_pit)
    keep = (raw.index < before) & (raw.index >= before - pd.Timedelta(days=PIT_WINDOW_DAYS + 35))
    seed = raw.loc[keep, T0_COLS].astype("float32")
    seed = seed[~seed.index.duplicated(keep="last")].sort_index()
    seed.index.name = "t"
    return seed


def t0_hourly(t0: pd.DataFrame, cal: T0Calibration | None) -> tuple[pd.DataFrame, int | None]:
    """t0 on the grid, recalibrated with `cal` (PIT days), or as is without it (None)."""
    if cal is None:
        return t0_on_grid(t0), None
    return cal.hourly(t0)


def mix_hourly(nets_h: pd.DataFrame, t0_99: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight average of the nets' percentiles and t0's on the same grid (24 hours).

    Clipped to the SDAC limits as the nets are (t0 is not; nothing outside clears)."""
    t0_99 = t0_99.reindex(nets_h.index)
    if t0_99[Q_COLS].isna().any().any():
        raise RuntimeError("t0 rows do not cover the nets' hours")
    q = 0.5 * (nets_h[Q_COLS].to_numpy(dtype=float) + t0_99[Q_COLS].to_numpy(dtype=float))
    return pd.DataFrame(np.clip(q, *PRICE_BOUNDS), index=nets_h.index, columns=Q_COLS)


def mix_quarters(nets_qh: pd.DataFrame, nets_h: pd.DataFrame, mix_h: pd.DataFrame):
    """Quarter-hour percentiles of the mix: the nets' quarter-hours shifted, level by level,
    by what the mix moved their hour (mix_qh = nets_qh + mix_h - nets_h).

    The nets build quarter-hours as hourly percentiles + one median shape
    (qh_shape.quarter_percentiles, then clipped), so this is the mix's hourly percentiles
    + the same shape: the shape model is not refit on the mix median, which it never
    trained on. Taken per level, a level the nets' clipping touched stays consistent.
    Sorted again across levels (a no-op unless clipping bit) and clipped.
    """
    hours = nets_qh.index.floor("h")
    shift = mix_h[Q_COLS].reindex(hours).to_numpy() - nets_h[Q_COLS].reindex(hours).to_numpy()
    q = np.sort(nets_qh[Q_COLS].to_numpy(dtype=float) + shift, axis=1)
    return pd.DataFrame(np.clip(q, *PRICE_BOUNDS), index=nets_qh.index, columns=Q_COLS)


def mix_rows(
    nets_rows: pd.DataFrame,
    t0: pd.DataFrame | None,
    generated_utc: str,
    cal: T0Calibration | None = None,
    label: str = WITH_T0,
):
    """One run's mix log rows from one day's standing nets rows and t0's rows (or None).

    `cal`: t0 recalibrated first (production); its PIT days go to `t0_recal_days`.
    `label`: the `components` of a mix with t0 (WITH_T0_ALL: the fine-tuned t0)."""
    h = nets_rows[nets_rows["kind"] == "h"].sort_index()
    qh = nets_rows[nets_rows["kind"] == "qh"].sort_index()
    if len(h) != 24 or len(qh) != 96:
        raise RuntimeError(f"nets rows incomplete ({len(h)} hours, {len(qh)} quarters)")
    recal = None
    if t0 is None:
        values_h, values_qh, components = h[Q_COLS], qh[Q_COLS], NETS_ONLY
    else:
        t0_99, recal = t0_hourly(t0, cal)
        values_h = mix_hourly(h, t0_99)
        values_qh, components = mix_quarters(qh, h, values_h), label
    values = pd.concat([values_h.astype("float32"), values_qh.astype("float32")])
    meta = pd.DataFrame(
        {
            "kind": ["h"] * 24 + ["qh"] * 96,
            "generated_utc": generated_utc,
            "nets_generated_utc": str(h["generated_utc"].iloc[0]),
            "components": components,
        },
        index=values.index,
    )
    for col in CARRY:
        if col in h:
            meta[col] = h[col].iloc[0]
    if recal is not None:
        meta["t0_recal_days"] = recal
    rows = pd.concat([meta, values], axis=1)
    rows.index.name = "t"
    return rows


def _evening(rows: pd.DataFrame) -> bool:
    return flag_of(rows, "evening")


def mix_step(
    out_dir: Path,
    delivery: pd.Timestamp,
    t0: pd.DataFrame | None,
    generated_utc: str,
    evening: bool = False,
    prices: pd.Series | None = None,
    label: str = WITH_T0,
) -> bool:
    """Mix for `delivery` from its standing nets rows and this run's t0 rows (None: t0
    failed or did not run), appended to the mix log. Never raises.

    `prices`: hourly clearing prices; t0 is then recalibrated (T0Calibration on the
    seed + t0 log in `out_dir`), as the site's t0 block is. Without them t0 mixes raw
    (the published t0-all mix: `label` WITH_T0_ALL). Without t0 the rows are the nets'
    own, flagged `t0_missing`.
    Nothing is logged when no nets forecast of this run's edition stands: a morning run
    whose nets failed must not mix the evening nets with the morning t0.
    """
    try:
        path = Path(out_dir) / LOG_DIR
        log = read_log(path) if log_exists(path) else None
        rows = log[log.index.normalize() == delivery] if log is not None else None
        if rows is None or rows.empty or _evening(rows[rows["kind"] == "h"]) != evening:
            logger.info("mix: no %s nets for %s", "evening" if evening else "morning", f"{delivery:%Y-%m-%d}")
            return False
        cal = (
            T0Calibration.from_dir(out_dir, prices)
            if t0 is not None and prices is not None
            else None
        )
        out = mix_rows(rows, t0, generated_utc, cal, label)
        out["t0_missing"] = t0 is None
        _write_partitions(Path(out_dir) / MIX_LOG_DIR, out)
        recal = f", t0 PIT days {out['t0_recal_days'].iloc[0]}" if "t0_recal_days" in out else ""
        logger.info("mix: %s logged (%s%s)", f"{delivery:%Y-%m-%d}", out["components"].iloc[0], recal)
        return True
    except Exception as e:  # noqa: BLE001 - shadow path: nothing here may cost the day
        logger.warning("::warning::mix step failed (%s: %s)", type(e).__name__, e)
        return False


def mix_logged(out_dir: Path, delivery: pd.Timestamp, label: str = WITH_T0) -> bool:
    """Whether a standing morning mix with t0 (`components` == `label`) exists for
    `delivery` (a retry slot's test)."""
    log = read_partitions(Path(out_dir) / MIX_LOG_DIR)
    if log is None:
        return False
    h = log[(log.index.normalize() == delivery) & (log["kind"] == "h")]
    return bool(len(h)) and not _evening(h) and bool((h["components"] == label).all())


# ------------------------------------------------------------------ site blocks


def read_t0(out_dir: Path, log_dir: str = T0_LOG_DIR) -> pd.DataFrame | None:
    """Standing t0 rows (the last logged run per hour); None without a t0 log."""
    parts = sorted((Path(out_dir) / log_dir).glob("*.parquet"))
    if not parts:
        return None
    log = pd.concat([pd.read_parquet(p) for p in parts])
    return log[~log.index.duplicated(keep="last")].sort_index()


_flag = flag_of


def _complete(rows: pd.DataFrame | None):
    """(hours, quarters) of one day's nets-layout rows, None unless 24 and 96 of them."""
    if rows is None:
        return None
    h = rows[rows["kind"] == "h"].sort_index()
    qh = rows[rows["kind"] == "qh"].sort_index()
    return (h, qh) if len(h) == 24 and len(qh) == 96 else None


def _layout(h: pd.DataFrame, qh: pd.DataFrame, generated_utc: str, **flags) -> pd.DataFrame:
    """Hourly + quarter-hour percentiles as nets log rows (kind, generated_utc, flags)."""
    values = pd.concat([h[Q_COLS].astype("float32"), qh[Q_COLS].astype("float32")])
    meta = pd.DataFrame(
        {"kind": ["h"] * len(h) + ["qh"] * len(qh), "generated_utc": generated_utc},
        index=values.index,
    ).assign(**flags)
    rows = pd.concat([meta, values], axis=1)
    rows.index.name = "t"
    return rows


def _mix_stands(mix: pd.DataFrame, nets: pd.DataFrame | None, recal: bool = False) -> bool:
    """Whether a logged mix includes t0 and was built on the standing nets run (a nets
    rerun the mix step missed must not leave an older mix in front of it). `recal`: and
    on a recalibrated t0 (`t0_recal_days` logged; older mix rows mixed t0 raw)."""
    h = mix[mix["kind"] == "h"]
    if h.empty or not (h["components"] == WITH_T0).all():
        return False
    if recal and ("t0_recal_days" not in h or h["t0_recal_days"].isna().any()):
        return False
    nets_h = nets[nets["kind"] == "h"] if nets is not None else None
    if nets_h is None or nets_h.empty:
        return True
    return str(nets_h["generated_utc"].iloc[0]) == str(h["nets_generated_utc"].iloc[0])


def t0_quarters(t0: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame | None:
    """Quarter-hour percentiles from the fine-tuned t0's logged 15-minute shape: each
    hour's percentiles `h` shifted by its quarters' deviations (QH_DEV), sorted and
    clipped as the nets' quarters are. None unless every hour has all four deviations
    (the zero-shot t0 and older rows have none)."""
    if not set(QH_DEV) <= set(t0.columns):
        return None
    dev = t0[QH_DEV].reindex(h.index).to_numpy(dtype=float)
    if not np.isfinite(dev).all():
        return None
    q = np.repeat(h[Q_COLS].to_numpy(dtype=float), 4, axis=0) + dev.reshape(-1, 1)
    idx = pd.date_range(h.index[0], periods=4 * len(h), freq="15min")
    return pd.DataFrame(np.clip(np.sort(q, axis=1), *PRICE_BOUNDS), index=idx, columns=Q_COLS)


def t0_site_rows(
    t0: pd.DataFrame, nets: pd.DataFrame | None, cal: T0Calibration | None = None
) -> pd.DataFrame:
    """One day's t0 block rows in the nets log layout (24 t0 log rows in).

    Hours: t0 on the 99-level grid (t0_on_grid), recalibrated with `cal` (its PIT days
    in `t0_recal_days`). Quarters: those hours + the nets'
    within-hour shape of the day, as for the mix (mix_quarters with t0 in the mix's place:
    nets_qh + t0_h - nets_h), from whichever nets edition stands: the shape is the nets'
    quarter-hour model around their own hour, not their forecast of the hour's level.
    Without complete nets rows the fine-tuned t0's logged shape is used (t0_quarters);
    without either the quarters repeat t0's hour (flagged flat_quarters); t0 itself
    forecasts hours only.
    """
    h, recal = t0_hourly(t0.sort_index(), cal)
    nets_hq = _complete(nets)
    flat = False
    if nets_hq is not None:
        qh = mix_quarters(nets_hq[1], nets_hq[0], h)
    elif (qh := t0_quarters(t0, h)) is None:
        qh = h.reindex(pd.date_range(h.index[0], periods=4 * len(h), freq="15min"), method="ffill")
        flat = True
    return _layout(
        h,
        qh,
        str(t0["generated_utc"].iloc[0]),
        evening=_flag(t0, "evening"),
        load_surrogate=_flag(t0, "load_surrogate"),
        neighbour_surrogate=_flag(t0, "neighbour_surrogate"),
        flat_quarters=flat,
        **({"t0_recal_days": recal} if recal is not None else {}),
    )


def site_mix_rows(
    nets: pd.DataFrame, t0: pd.DataFrame, cal: T0Calibration | None = None
) -> pd.DataFrame:
    """One day's mix at site-build time from the standing nets and t0 rows: mix_rows, as
    mix_step logs it, plus t0's run (`t0_generated_utc`). Stamped with the later of the two
    runs. The flags are either component's (an evening t0 makes an evening mix too), and
    `mixed_editions` marks nets and t0 from different editions (2026-10-25: the morning
    nets failed, the evening nets stood next to the morning t0)."""
    nets_gen = str(nets.loc[nets["kind"] == "h", "generated_utc"].iloc[0])
    t0_gen = str(t0["generated_utc"].iloc[0])
    stamp = max((nets_gen, t0_gen), key=pd.Timestamp)
    rows = mix_rows(nets, t0.sort_index(), stamp, cal)
    return rows.assign(
        t0_generated_utc=t0_gen,
        evening=_flag(nets, "evening") or _flag(t0, "evening"),
        load_surrogate=_flag(nets, "load_surrogate") or _flag(t0, "load_surrogate"),
        mixed_editions=_flag(nets, "evening") != _flag(t0, "evening"),
    )


def site_days(
    out_dir: Path,
    nets_days: dict,
    models=("t0", "mix"),
    prices: pd.Series | None = None,
) -> dict[str, dict]:
    """Per site model in `models` ("t0", "mix"): {UTC delivery day: rows in the nets log
    layout} for the site's t0/mix blocks (site.latest_nets and siblings).

    Per day: t0 from its standing log rows (complete days only), recalibrated when
    `prices` (hourly clearing prices) are given: each day on its own PIT history, days
    <= D-2 of the seed + t0 log, so every block is reproducible from the logs. The mix
    from the mix log where a mix with recalibrated t0 stands on the day's standing nets
    run (`t0_generated_utc` = the run's: mix_step mixes its own t0, never across
    editions), else mixed here from the standing nets and t0 rows (site_mix_rows), so it
    reaches back to the start of the t0 log. A day failing here loses its t0/mix blocks
    only.
    """
    t0_log = read_t0(out_dir)
    t0_days = by_day(t0_log) if t0_log is not None else {}
    mix_log = read_partitions(Path(out_dir) / MIX_LOG_DIR) if "mix" in models else None
    logged = by_day(mix_log) if mix_log is not None else {}
    cal = T0Calibration.from_dir(out_dir, prices) if prices is not None and t0_days else None
    out: dict[str, dict] = {m: {} for m in models}
    for day in sorted({*t0_days, *logged}):
        nets, t0, mix = nets_days.get(day), t0_days.get(day), logged.get(day)
        if t0 is not None and len(t0) != 24:
            logger.info("site: t0 rows for %s incomplete (%d hours), not used", f"{day:%Y-%m-%d}", len(t0))
            t0 = None
        try:
            if "t0" in models and t0 is not None:
                out["t0"][day] = t0_site_rows(t0, nets, cal)
            if "mix" not in models:
                continue
            if mix is not None and _mix_stands(mix, nets, prices is not None):
                out["mix"][day] = mix.assign(
                    t0_generated_utc=mix["generated_utc"], mixed_editions=False
                )
            elif t0 is not None and _complete(nets) is not None:
                out["mix"][day] = site_mix_rows(nets, t0, cal)
        except Exception as e:  # noqa: BLE001 - one day's blocks, never the site
            logger.warning("::warning::site: t0/mix blocks of %s skipped (%s)", f"{day:%Y-%m-%d}", e)
    return out


def is_offday(day: pd.Timestamp) -> bool:
    """Whether the UTC delivery day is a Sunday or a German federal holiday."""
    return day.dayofweek == 6 or year_shares(day.year).get(day.date()) == FEDERAL


def ft_share(day: pd.Timestamp) -> float:
    """The fine-tuned t0's weight in the blend for a delivery day (the zero-shot t0 has the
    rest): 0.8, and 0.5 on Sundays and federal holidays from October to March."""
    return 0.5 if is_offday(day) and day.month in (10, 11, 12, 1, 2, 3) else 0.8


def blend_t0(ft: pd.DataFrame, zs: pd.DataFrame) -> pd.DataFrame:
    """Fine-tuned and zero-shot t0 averaged level by level (T0_COLS) with each day's
    ft_share, on the hours both have."""
    idx = ft.index.intersection(zs.index)
    days = idx.normalize()
    share = {d: ft_share(d) for d in days.unique()}
    w = np.array([share[d] for d in days])[:, None]
    a, b = (x.loc[idx, T0_COLS].to_numpy(dtype=float) for x in (ft, zs))
    return pd.DataFrame(w * a + (1 - w) * b, index=idx, columns=T0_COLS)


def _pub_key(rows: pd.DataFrame) -> tuple[str, str, str] | None:
    """Identity key (model_label, ft_generated_utc, zs_generated_utc) of a frozen day."""
    h = rows[rows["kind"] == "h"]
    if len(h) != 24 or "model_label" not in h or "ft_generated_utc" not in h:
        return None
    zs_gen = str(h["zs_generated_utc"].iloc[0]) if "zs_generated_utc" in h else ""
    if zs_gen == "nan":
        zs_gen = ""
    return (str(h["model_label"].iloc[0]), str(h["ft_generated_utc"].iloc[0]), zs_gen)


def freeze_t0ft_days(out_dir: Path, block_days: dict, since: pd.Timestamp) -> int:
    """Persist calibrated t0ft/blend days (`>= since`) into `t0ft_pub_log/` once per
    (model_label, ft_generated_utc, zs_generated_utc), so later post-auction refreshes
    never retroactively mutate published quantiles or re-run calibration."""
    pub_dir = Path(out_dir) / T0FT_PUB_LOG_DIR
    existing = read_partitions(pub_dir)
    frozen = by_day(existing) if existing is not None else {}
    to_write = []
    for day, rows in sorted(block_days.items()):
        if day < since:
            continue
        key = _pub_key(rows)
        if key is None:
            continue
        if day in frozen and _pub_key(frozen[day]) == key:
            continue
        to_write.append(rows)
    if not to_write:
        return 0
    _write_partitions(pub_dir, pd.concat(to_write))
    return len(to_write)


def t0ft_block_days(
    nets_block: dict,
    out_dir: Path,
    since: pd.Timestamp,
    prices: pd.Series | None,
    blend_from: pd.Timestamp | None = None,
) -> dict:
    """{day: rows} the site's `nets` block publishes from the t0-only cut-over `since`.

    From `since` (UTC delivery day) on: the fine-tuned t0's standing log rows (complete
    days only) on the 99-level grid, recalibrated on its own history (seed + log, days
    <= D-2, as the zero-shot t0's block) when `prices` are given, quarters from the
    logged 15-minute shape (t0_quarters; the hour repeated, `flat_quarters`, without
    it), labelled T0FT_LABEL. A day from `since` on without such rows keeps
    whatever `nets_block` holds for it (nothing once the nets no longer run: the day then
    shows LEAR alone). Earlier days keep `nets_block`'s rows. A day failing here keeps
    them too.

    `blend_from`: from that delivery day on, the day's rows are the blend with the
    zero-shot t0 (blend_t0), recalibrated on the same blend of both histories, quarters
    from the fine-tuned t0's logged shape, labelled T0_BLEND_LABEL. A day without 24
    zero-shot rows of the same edition keeps the fine-tuned t0 alone.

    When `prices` are given and frozen published rows in `t0ft_pub_log/` already match
    the day's standing raw forecast(s), those frozen rows are returned verbatim without
    re-calibrating."""
    out = dict(nets_block)
    log = read_t0(out_dir, T0FT_LOG_DIR)
    if log is None:
        return out
    zs_log = read_t0(out_dir) if blend_from is not None else None
    zs_days = by_day(zs_log) if zs_log is not None else {}
    frozen_log = read_partitions(Path(out_dir) / T0FT_PUB_LOG_DIR) if prices is not None else None
    frozen = by_day(frozen_log) if frozen_log is not None else {}

    cal = None
    blend_cal = None
    cal_built = False
    blend_cal_built = False

    def get_cal():
        nonlocal cal, cal_built
        if not cal_built:
            cal = (
                T0Calibration.from_dir(out_dir, prices, T0FT_SEED_NAME, T0FT_LOG_DIR)
                if prices is not None
                else None
            )
            cal_built = True
        return cal

    def get_blend_cal():
        nonlocal blend_cal, blend_cal_built
        if not blend_cal_built:
            if zs_days and prices is not None:
                ft_hist = t0_history(out_dir, T0FT_SEED_NAME, T0FT_LOG_DIR)
                blend_cal = T0Calibration(blend_t0(ft_hist, t0_history(out_dir)), prices)
            blend_cal_built = True
        return blend_cal

    for day, t0 in by_day(log).items():
        if day < since:
            continue
        if len(t0) != 24:
            logger.info("site: t0-ft rows for %s incomplete (%d hours), not used", f"{day:%Y-%m-%d}", len(t0))
            continue
        try:
            ft_gen = str(t0["generated_utc"].iloc[0])
            zs = zs_days.get(day) if blend_from is not None and day >= blend_from else None
            use_blend = (
                zs is not None and len(zs) == 24 and _flag(zs, "evening") == _flag(t0, "evening")
            )
            label = T0_BLEND_LABEL if use_blend else T0FT_LABEL
            zs_gen = str(zs["generated_utc"].iloc[0]) if use_blend else ""
            if day in frozen and _pub_key(frozen[day]) == (label, ft_gen, zs_gen):
                out[day] = frozen[day]
                continue
            if use_blend:
                if ft_gen == zs_gen:
                    stamp = ft_gen
                else:
                    try:
                        stamp = max((ft_gen, zs_gen), key=pd.Timestamp)
                    except ValueError:
                        stamp = max(ft_gen, zs_gen)
                rows = t0.drop(columns=T0_COLS).join(blend_t0(t0, zs))
                rows = rows.assign(
                    generated_utc=stamp,
                    load_surrogate=_flag(t0, "load_surrogate") or _flag(zs, "load_surrogate"),
                )
                out[day] = t0_site_rows(rows, None, get_blend_cal()).assign(
                    model_label=T0_BLEND_LABEL,
                    ft_generated_utc=ft_gen,
                    zs_generated_utc=zs_gen,
                )
                continue
            out[day] = t0_site_rows(t0, None, get_cal()).assign(
                model_label=T0FT_LABEL,
                ft_generated_utc=ft_gen,
                zs_generated_utc="",
            )
        except Exception as e:  # noqa: BLE001 - one day's block, never the site
            logger.warning("::warning::site: t0-ft block of %s skipped (%s)", f"{day:%Y-%m-%d}", e)
    return out
