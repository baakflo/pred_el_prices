"""Site JSON builder (latest.json, history.json, days/*.json) and history backfill.

Extracted from daily_forecast.py with a validated `SiteConfig` shared by both
the CLI and `write_site_json` so cut-over rules live in one place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from pred_el_prices.log import get_logger
from pred_el_prices.pipeline.cache import atomic_write_text
from pred_el_prices.production import site as nets_site
from pred_el_prices.production.common import day_gate, flag_of

log = get_logger(__name__)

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


@dataclass(frozen=True)
class SiteConfig:
    """Validated site-publishing configuration shared between CLI and write_site_json."""

    site_models: tuple[str, ...] = ("nets",)
    primary: str = "nets"
    mix_from: str | None = None
    t0ft_from: str | None = None
    t0_blend_from: str | None = None

    def __post_init__(self) -> None:
        extra = [m for m in self.site_models if m != "nets"]
        if "nets" not in self.site_models or not set(self.site_models) <= set(
            nets_site.SITE_MODELS
        ):
            raise ValueError(f"site_models: 'nets' plus any of t0, mix, not {self.site_models!r}")
        if self.t0ft_from and extra:
            raise ValueError(f"t0ft_from needs site_models ('nets',), not {self.site_models!r}")
        in_nets_block = self.primary == "mix" and not extra
        if self.primary not in self.site_models and not in_nets_block:
            raise ValueError(
                f"primary {self.primary!r} is not among the site models {self.site_models!r}"
            )
        if self.primary != "nets":
            if not self.mix_from:
                raise ValueError(
                    f"primary {self.primary!r} needs mix_from, the cut-over delivery day"
                )
            _require_iso_date("mix_from", self.mix_from)
        if self.t0ft_from is not None:
            _require_iso_date("t0ft_from", self.t0ft_from)
        if self.t0_blend_from is not None:
            if self.t0ft_from is None:
                raise ValueError("t0_blend_from needs t0ft_from")
            _require_iso_date("t0_blend_from", self.t0_blend_from)

    @property
    def extra_models(self) -> list[str]:
        return [m for m in self.site_models if m != "nets"]

    @property
    def in_nets_block(self) -> bool:
        return self.primary == "mix" and not self.extra_models

    @classmethod
    def from_cli(
        cls,
        site_models_csv: str,
        primary: str,
        mix_from: str | None,
        t0ft_from: str | None,
        t0_blend_from: str | None,
    ) -> SiteConfig:
        wanted = {m.strip() for m in site_models_csv.split(",") if m.strip()}
        if "nets" not in wanted or not wanted <= set(nets_site.SITE_MODELS):
            raise ValueError(f"--site-models: nets plus any of t0, mix, not {site_models_csv!r}")
        ordered = tuple(m for m in nets_site.SITE_MODELS if m in wanted)
        return cls(
            site_models=ordered,
            primary=primary,
            mix_from=mix_from,
            t0ft_from=t0ft_from,
            t0_blend_from=t0_blend_from,
        )

    def as_kwargs(self) -> dict:
        return {
            "site_models": self.site_models,
            "primary": self.primary,
            "mix_from": self.mix_from,
            "t0ft_from": self.t0ft_from,
            "t0_blend_from": self.t0_blend_from,
        }


def _require_iso_date(name: str, value: str) -> None:
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name}: YYYY-MM-DD, not {value!r}") from exc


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
    """Derive latest.json, history.json and days/*.json from the logs + known prices."""
    cal_prices = prices if cal_prices is None else cal_prices
    cfg = SiteConfig(
        site_models=tuple(site_models),
        primary=primary,
        mix_from=mix_from,
        t0ft_from=t0ft_from,
        t0_blend_from=t0_blend_from,
    )
    extra = cfg.extra_models
    nets_path = out_dir / nets_site.LOG_DIR
    nets_log = nets_site.read_log(nets_path) if nets_site.log_exists(nets_path) else None
    if prices_qh is None:
        prices_qh = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    log_df = pd.read_parquet(log_path)
    log_df = log_df[~log_df.index.duplicated(keep="last")].sort_index()
    latest_day = log_df.index.normalize().max()
    lear_days = dict(iter(log_df.groupby(log_df.index.normalize())))
    nets_days = nets_site.by_day(nets_log) if nets_log is not None else {}
    since = pd.Timestamp(cfg.mix_from, tz="UTC") if cfg.primary != "nets" else None
    model_days = {"nets": nets_days}
    if cfg.in_nets_block:
        mix_log = nets_site.read_partitions(out_dir / nets_site.MIX_LOG_DIR)
        mix_days = nets_site.by_day(mix_log) if mix_log is not None else {}
        model_days["nets"] = nets_site.nets_block_days(nets_days, mix_days, since)
    if cfg.t0ft_from:
        from pred_el_prices.production import mix as prod_mix

        t0ft_since = pd.Timestamp(cfg.t0ft_from, tz="UTC")
        model_days["nets"] = prod_mix.t0ft_block_days(
            model_days["nets"],
            out_dir,
            t0ft_since,
            cal_prices,
            pd.Timestamp(cfg.t0_blend_from, tz="UTC") if cfg.t0_blend_from else None,
        )
        if cal_prices is not None:
            prod_mix.freeze_t0ft_days(out_dir, model_days["nets"], t0ft_since)
    if extra:
        from pred_el_prices.production.mix import site_days

        model_days |= site_days(out_dir, nets_days, extra, cal_prices)
    empty = pd.DataFrame(columns=["kind"])

    def primary_of(day: str, blocks: dict) -> dict:
        if not extra or not blocks:
            return {}
        want = (
            cfg.primary
            if since is not None and pd.Timestamp(day, tz="UTC") >= since
            else "nets"
        )
        if want in blocks:
            return {"primary": want}
        return {"primary": "nets", "primary_fallback": want} if "nets" in blocks else {}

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

    err = (log_df["forecast"] - prices.reindex(log_df.index)).abs()
    daily = err.groupby(err.index.normalize()).agg(["mean", "count"])
    scored = daily[(daily["count"] == 24) & daily["mean"].notna()]
    days = {f"{day:%Y-%m-%d}": round(float(row["mean"]), 2) for day, row in scored.iterrows()}
    partial: dict[str, int] = {}
    logged = log_df.groupby(log_df.index.normalize()).size()
    for day, row in daily[(daily["count"] > 0) & (daily["count"] < 24)].iterrows():
        if day < latest_day and logged.get(day, 0) == 24:
            days[f"{day:%Y-%m-%d}"] = round(float(row["mean"]), 2)
            partial[f"{day:%Y-%m-%d}"] = int(row["count"])

    log_actuals = prices.reindex(log_df.index)
    curves = {}
    for day in days:
        mask = log_df.index.normalize() == pd.Timestamp(day, tz="UTC")
        hrs = log_df.loc[mask]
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

    post_gate: set[str] = set()
    day_flags: dict[str, dict] = {}
    for day, rows in log_df.groupby(log_df.index.normalize()):
        flags = {
            **({"evening": True} if flag_of(rows, "evening") else {}),
            **({"load_surrogate": True} if flag_of(rows, "load_surrogate") else {}),
        }
        if flags:
            day_flags[f"{day:%Y-%m-%d}"] = flags
        if pd.Timestamp(rows["generated_utc"].iloc[0]) > day_gate(day):
            post_gate.add(f"{day:%Y-%m-%d}")

    history_path = out_dir / "history.json"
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
        day = pd.Timestamp(d, tz="UTC")
        blocks = {}
        for model, days_of in model_days.items():
            block = nets_site.history_nets(days_of.get(day, empty), prices, prices_qh)
            block = block or published_blocks[model].get(d)
            if block:
                blocks[model] = block
        return primary_of(d, blocks) | blocks

    history = {
        "days": [
            {
                "day": d,
                "mae": m,
                **_naive_mae(prices, d),
                **({"partial": partial[d]} if d in partial else {}),
                **({"post_gate": True} if d in post_gate else {}),
                **day_flags.get(d, {}),
                **({"hours": curves[d]} if d in curves else {}),
                **nets_for(d),
            }
            for d, m in sorted(days.items())[-60:]
        ]
    }

    atomic_write_text(out_dir / "latest.json", json.dumps(latest, indent=1), encoding="utf-8")
    atomic_write_text(out_dir / "history.json", json.dumps(history, indent=1), encoding="utf-8")
    _write_day_files(
        out_dir,
        lear_days,
        model_days,
        published,
        post_gate,
        day_flags,
        prices,
        prices_qh,
        primary_of,
    )


def _naive_mae(prices: pd.Series, d: str) -> dict:
    """The reference for the site's rMAE: {'naive_mae': ...} for delivery day `d`."""
    hours = pd.date_range(pd.Timestamp(d, tz="UTC"), periods=24, freq="1h")
    err = prices.reindex(hours - pd.Timedelta(hours=168)).set_axis(hours) - prices.reindex(hours)
    err = err.abs().dropna()
    return {"naive_mae": round(float(err.mean()), 2)} if len(err) else {}


def _lear_day(day: pd.Timestamp, hours: pd.DataFrame, prices: pd.Series) -> dict:
    """The v1 fields (LEAR) for one delivery day from its standing log rows."""
    actuals = prices.reindex(hours.index)
    vintage = hours["weather_vintage"].iloc[0] if "weather_vintage" in hours.columns else "00Z"
    if not isinstance(vintage, str):
        vintage = "00Z"
    pre_gate = pd.Timestamp(hours["generated_utc"].iloc[0]) <= day_gate(day)
    is_evening = flag_of(hours, "evening")
    is_surrogate = flag_of(hours, "load_surrogate")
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
    """Write days/YYYY-MM-DD.json whenever content changes; never deletes existing files."""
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
        atomic_write_text(path, text, encoding="utf-8")
        written += 1
    return written


def backfill_history(out_dir: Path, run_dirs: list[Path], start: str, end: str) -> int:
    """Fill curve-less history days from backtest forecasts, flagged post-gate."""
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
            log.info("%s: no run covers the day; left as is", key)
            continue
        mae = round(float((rows["lear_forecast"] - rows["actual"]).abs().mean()), 2)
        old = entries.get(key)
        if old is not None and old["mae"] != mae:
            log.info("%s: published MAE %s replaced by recomputed %s", key, old["mae"], mae)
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
    atomic_write_text(history_path, json.dumps(history, indent=1), encoding="utf-8")
    log.info("backfilled %d day(s); history holds %d", filled, len(history["days"]))
    return filled
