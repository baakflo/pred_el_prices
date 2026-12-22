"""The private early-auction log (production/early_log.py). Synthetic logs and prices only."""

import numpy as np
import pandas as pd
import pytest

from pred_el_prices.pipeline import cache
from pred_el_prices.production import early_log as E
from pred_el_prices.production import site
from pred_el_prices.production.t0_shadow import LOG_DIR as ZS_LOG_DIR
from pred_el_prices.production.t0_shadow import Q_NAMES

DELIVERY = pd.Timestamp("2026-12-16", tz="UTC")  # a Wednesday
N_DAYS = 90


def _world():
    """(base forecasts, prices, early prices) hourly: the base misses by a random gap per
    hour, the early price shows 90 % of it."""
    hours = pd.date_range(DELIVERY - pd.Timedelta(days=N_DAYS - 1), periods=24 * N_DAYS, freq="1h")
    rng = np.random.default_rng(1)
    med = 100 + 20 * np.sin(np.arange(len(hours)) * 2 * np.pi / 24)
    miss = rng.normal(0, 15, len(hours)) + np.repeat(rng.normal(0, 10, N_DAYS), 24)
    off = np.linspace(-30, 30, len(Q_NAMES))
    base = pd.DataFrame(med[:, None] + off, index=hours, columns=Q_NAMES)
    prices = pd.Series(med + miss, index=hours)
    return base, prices, pd.Series(med + 0.9 * miss, index=hours)


def test_the_auction_calendar():
    def closed(year):
        days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D", tz="UTC")
        return [f"{d:%m-%d}" for d in days if d.dayofweek < 5 and not E.is_auction_day(d)]

    # the exchange's published closing days
    assert closed(2026) == [
        "01-01",
        "04-03",
        "04-06",
        "05-01",
        "05-14",
        "05-25",
        "10-26",
        "12-24",
        "12-25",
        "12-31",
    ]
    assert closed(2027) == ["01-01", "03-29", "05-06", "05-17", "10-26", "12-24", "12-31"]


def test_fresh_days_follow_an_auction_day():
    fresh = {d: E.is_fresh(pd.Timestamp(d, tz="UTC")) for d in (
        "2026-12-15", "2026-12-19", "2026-12-20", "2026-12-21", "2026-12-24", "2026-12-25", "2026-12-29",
    )}  # fmt: skip
    # Tue, Sat | Sun, Mon | 24 Dec (auction on the 23rd) | 25 Dec (none on the 24th) | 29 Dec
    assert list(fresh.values()) == [True, True, False, False, True, False, True]


def test_the_correction_follows_the_early_price_and_narrows_the_band():
    base, prices, early = _world()
    out, info = E.correct_day(base, prices, early, DELIVERY)
    own = base.loc[out.index, "q50"]
    actual = prices.loc[out.index]
    assert (out["q50"] - actual).abs().mean() < 0.35 * (own - actual).abs().mean()
    assert info["fresh"] and info["width"] < 1
    assert (np.diff(out.to_numpy(), axis=1) >= 0).all()


def test_no_price_of_the_last_two_days_is_used():
    base, prices, early = _world()
    out, _ = E.correct_day(base, prices, early, DELIVERY)
    later = prices.copy()
    later[later.index >= DELIVERY - pd.Timedelta(days=1)] = 9999.0
    # nor an early price of local D+1, which D's auction does not cover
    beyond = early.copy()
    beyond[beyond.index >= DELIVERY + pd.Timedelta(hours=23)] = -9999.0
    again, _ = E.correct_day(base, later, beyond, DELIVERY)
    pd.testing.assert_frame_equal(out, again)


def test_a_day_without_its_early_price_or_enough_history_is_refused():
    base, prices, early = _world()
    with pytest.raises(RuntimeError, match="early price"):
        E.correct_day(base, prices, early[early.index < DELIVERY + pd.Timedelta(hours=5)], DELIVERY)
    with pytest.raises(RuntimeError, match="past days"):
        E.correct_day(base.iloc[-24 * 10 :], prices, early, DELIVERY)


def _setup(tmp_path):
    base, prices, early = _world()
    meta = {"generated_utc": "run1", "evening": False, "load_surrogate": False}
    base.iloc[:-24].to_parquet(tmp_path / site.T0FT_SEED_NAME)
    site._write_partitions(tmp_path / site.T0FT_LOG_DIR, base.iloc[-24:].assign(**meta))
    site._write_partitions(tmp_path / ZS_LOG_DIR, base.iloc[-24 * 30 :].assign(**meta))
    qh = early.repeat(4)
    qh.index = pd.date_range(early.index[0], periods=len(qh), freq="15min")
    cache.upsert(tmp_path / "private/cache", E.DATASET, qh.to_frame("price_eur_mwh"))
    return prices


def test_the_step_logs_a_day_once_per_base_run(tmp_path):
    prices = _setup(tmp_path)
    before = {p for p in tmp_path.rglob("*") if "private" not in p.parts}
    args = (tmp_path, tmp_path / "private", DELIVERY, prices)
    assert E.early_step(*args, "g1") and E.early_step(*args, "g2")
    # nothing lands next to the site data, which goes to a public repo
    assert before == {p for p in tmp_path.rglob("*") if "private" not in p.parts}
    files = list((tmp_path / "private" / E.LOG_DIR).glob("*.parquet"))
    log = pd.concat([pd.read_parquet(f) for f in files])
    assert len(log) == 24 and set(log["generated_utc"]) == {"g1"}
    assert set(log["base_generated_utc"]) == {"run1"} and log["blend"].all()
    assert log["early_eur_mwh"].notna().all()


def test_the_step_never_raises(tmp_path):
    prices = _setup(tmp_path)

    class Down:
        def query_day_ahead_prices_local(self, *a, **k):
            raise ValueError("platform down")

    assert not E.early_step(tmp_path, tmp_path / "private", DELIVERY, prices, "g", Down())
    assert not E.early_step(tmp_path, tmp_path / "private", DELIVERY + E.DAY, prices, "g")
    assert not (tmp_path / "private" / E.LOG_DIR).exists()
