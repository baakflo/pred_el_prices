"""Offline tests for the daily production forecast (synthetic log/prices)."""

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from pred_el_prices.daily_forecast import (
    backfill_history,
    lear_forecast,
    run_daily,
    shown_prices,
    site_prices,
    standing_day_action,
    write_site_json,
)
from pred_el_prices.pipeline import cache


def _day_rows(evening_values):
    idx = pd.date_range("2026-09-02", periods=len(evening_values), freq="1h", tz="UTC")
    # object dtype on purpose: the real log's evening column arrives as
    # object (append-only concat with pre-flag rows), where `~True` is -2
    return pd.DataFrame({"forecast": 100.0, "evening": evening_values}, index=idx, dtype=object)


def test_pre_gate_morning_run_replaces_the_evening_edition():
    rows = _day_rows([True] * 24)
    delivery = pd.Timestamp("2026-09-02", tz="UTC")
    now = pd.Timestamp("2026-09-01 07:50", tz="UTC")  # gate is 10:00 UTC (CEST)
    assert standing_day_action(rows, False, now, delivery) == "replace"


def test_morning_run_keeps_a_standing_morning_forecast():
    rows = _day_rows([True] * 12 + [False] * 12)
    delivery = pd.Timestamp("2026-09-02", tz="UTC")
    now = pd.Timestamp("2026-09-01 07:50", tz="UTC")
    assert standing_day_action(rows, False, now, delivery) == "keep"


def test_evening_run_never_replaces_anything():
    rows = _day_rows([True] * 24)
    delivery = pd.Timestamp("2026-09-02", tz="UTC")
    now = pd.Timestamp("2026-08-31 21:50", tz="UTC")
    assert standing_day_action(rows, True, now, delivery) == "keep"


def test_late_morning_run_keeps_the_evening_edition():
    """A run starting past the auction gate must not swap an honestly
    pre-gate evening forecast for a post-gate-flagged replacement — the
    2026-09-01 09:50 slot started 10:01 UTC, one minute past the gate."""
    rows = _day_rows([True] * 24)
    delivery = pd.Timestamp("2026-09-02", tz="UTC")
    now = pd.Timestamp("2026-09-01 10:01", tz="UTC")
    assert standing_day_action(rows, False, now, delivery) == "keep-late"


def test_site_prices_patch_from_smard_where_entsoe_is_dark(tmp_path):
    """Platform outage: SMARD carries the same clearing prices. ENTSO-E wins
    on overlap; SMARD only fills the hours ENTSO-E never delivered."""
    e_idx = pd.date_range("2026-08-29", periods=48, freq="1h", tz="UTC")
    cache.upsert(
        tmp_path, "entsoe/day_ahead_prices", pd.DataFrame({"price_eur_mwh": 50.0}, index=e_idx)
    )
    # SMARD overlaps the last ENTSO-E day (with a divergent value that must
    # lose) and extends one day past it
    s_idx = pd.date_range("2026-08-30", periods=48, freq="1h", tz="UTC")
    cache.upsert(
        tmp_path, "smard_day_ahead_prices", pd.DataFrame({"price_eur_mwh": 60.0}, index=s_idx)
    )

    prices = site_prices(tmp_path)
    assert len(prices) == 72
    assert (prices.loc["2026-08-30"] == 50.0).all()
    assert (prices.loc["2026-08-31"] == 60.0).all()


def test_site_prices_third_outlet_fills_what_smard_missed(tmp_path):
    """2026-09-07: ENTSO-E dark AND SMARD skipped the day's ingestion —
    energy-charts must extend the series past both."""
    e_idx = pd.date_range("2026-09-06", periods=24, freq="1h", tz="UTC")
    cache.upsert(
        tmp_path, "entsoe/day_ahead_prices", pd.DataFrame({"price_eur_mwh": 50.0}, index=e_idx)
    )
    s_idx = pd.date_range("2026-09-07", periods=24, freq="1h", tz="UTC")
    cache.upsert(
        tmp_path, "smard_day_ahead_prices", pd.DataFrame({"price_eur_mwh": 60.0}, index=s_idx)
    )
    # energy-charts overlaps SMARD (must lose) and extends a day past it
    ec_idx = pd.date_range("2026-09-07", periods=48, freq="1h", tz="UTC")
    cache.upsert(
        tmp_path, "energy_charts_prices", pd.DataFrame({"price_eur_mwh": 70.0}, index=ec_idx)
    )

    prices = site_prices(tmp_path)
    assert len(prices) == 72
    assert (prices.loc["2026-09-07"] == 60.0).all()
    assert (prices.loc["2026-09-08"] == 70.0).all()


def test_shown_prices_take_the_open_outlets_first(tmp_path):
    idx = pd.date_range("2026-10-16", periods=6, freq="1h", tz="UTC")
    for name, value, hours in (
        ("entsoe/day_ahead_prices", 50.0, idx),
        ("smard_day_ahead_prices", 60.0, idx[:4]),
        ("energy_charts_prices", 70.0, idx[:2]),
    ):
        cache.upsert(tmp_path, name, pd.DataFrame({"price_eur_mwh": value}, index=hours))
    assert shown_prices(tmp_path).tolist() == [70.0, 70.0, 60.0, 60.0, 50.0, 50.0]
    assert (site_prices(tmp_path) == 50.0).all()  # the models' prices: unchanged
    assert shown_prices(tmp_path / "none").empty


def test_the_t0_blocks_recalibrate_on_cal_prices_not_on_the_shown_ones(tmp_path, monkeypatch):
    from pred_el_prices.production import mix

    seen = []
    monkeypatch.setattr(mix, "t0ft_block_days", lambda b, o, s, p, f: seen.append(p) or b)
    log = _log(days=1)
    log.to_parquet(tmp_path / "forecast_log.parquet")
    shown, cal = log["forecast"] - 2.0, log["forecast"] - 3.0
    write_site_json(
        tmp_path, tmp_path / "forecast_log.parquet", shown, t0ft_from="2026-08-01", cal_prices=cal
    )
    assert seen[0] is cal
    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["hours"][0]["actual"] == round(float(shown.iloc[0]), 2)


def test_site_prices_without_a_smard_cache(tmp_path):
    e_idx = pd.date_range("2026-08-29", periods=24, freq="1h", tz="UTC")
    cache.upsert(
        tmp_path, "entsoe/day_ahead_prices", pd.DataFrame({"price_eur_mwh": 50.0}, index=e_idx)
    )
    assert len(site_prices(tmp_path)) == 24


def test_lear_forecast_heals_the_local_day_boundary():
    """The last 2 UTC hours of D-1 (next local day: unauctioned, no TSO
    forecast pre-gate) must not block the production run."""
    idx = pd.date_range("2025-07-01", periods=380 * 24, freq="1h", tz="UTC")
    hours = idx.hour.to_numpy()
    dataset = pd.DataFrame(
        {
            "price_eur_mwh": 80 + 30 * np.sin(2 * np.pi * hours / 24),
            "load_forecast_mw": 55_000 + 8_000 * np.sin(2 * np.pi * hours / 24),
            "wind_onshore_forecast_mw": 12_000.0,
            "wind_offshore_forecast_mw": 2_000.0,
            "solar_forecast_mw": np.where((hours > 5) & (hours < 20), 20_000.0, 0.0),
        },
        index=idx,
    )
    # production reality: the last 2 hours of the pre-delivery day are unknown
    dataset = dataset.iloc[:-2]
    delivery = pd.Timestamp("2026-07-16", tz="UTC")
    assert idx[-1].normalize() == delivery - pd.Timedelta(days=1)

    delivery_hours = pd.date_range(delivery, periods=24, freq="1h", tz="UTC")
    load = pd.Series(55_000.0, index=delivery_hours)
    res = pd.Series(30_000.0, index=delivery_hours)

    forecast = lear_forecast(dataset, delivery, load, res)
    assert list(forecast.index) == list(delivery_hours)
    assert forecast.notna().all()


def _log(days, start="2026-08-01", generated="2026-07-31T09:00:00+00:00"):
    idx = pd.date_range(start, periods=days * 24, freq="1h", tz="UTC")
    df = pd.DataFrame({"forecast": np.linspace(50, 150, len(idx))}, index=idx)
    df["generated_utc"] = generated
    return df


def test_write_site_json_contract(tmp_path):
    # generated 2026-08-02T09:00Z for delivery 2026-08-03: before the gate
    # (12:00 CEST on D-1 = 10:00 UTC), no vintage column (legacy log = 00Z)
    log = _log(days=3, generated="2026-08-02T09:00:00+00:00")
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)
    # actual prices known for the first two days only (third is tomorrow)
    prices = (log["forecast"] + 5.0).iloc[:48]

    write_site_json(tmp_path, log_path, prices)

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["delivery_day"] == "2026-08-03"
    assert len(latest["hours"]) == 24
    assert all(h["actual"] is None for h in latest["hours"])
    assert latest["generated_utc"] == "2026-08-02T09:00:00+00:00"
    assert latest["pre_gate"] is True
    assert latest["weather_vintage"] == "00Z"
    assert latest["note"].startswith("Generated before")

    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert [d["day"] for d in history["days"]] == ["2026-08-01", "2026-08-02"]
    assert all(d["mae"] == 5.0 for d in history["days"])
    # scored days carry their full hourly curve, forecast and actual
    for d in history["days"]:
        assert len(d["hours"]) == 24
        assert all(round(h["actual"] - h["forecast"], 2) == 5.0 for h in d["hours"])


def test_history_days_carry_the_weekly_naive_error(tmp_path):
    log = _log(days=9, generated="2026-08-08T09:00:00+00:00")
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)
    prices = (log["forecast"] + 5.0).iloc[: 8 * 24]  # rises by 100/215 an hour

    write_site_json(tmp_path, log_path, prices)

    days = {d["day"]: d for d in json.loads((tmp_path / "history.json").read_text())["days"]}
    assert days["2026-08-08"]["naive_mae"] == round(168 * 100 / 215, 2)
    # no price a week earlier: no reference, and the site shows the plain MAE
    assert "naive_mae" not in days["2026-08-07"]
    # the day files carry the same reference
    day_file = json.loads((tmp_path / "days" / "2026-08-08.json").read_text())
    assert day_file["naive_mae"] == days["2026-08-08"]["naive_mae"]
    day_file = json.loads((tmp_path / "days" / "2026-08-07.json").read_text())
    assert "naive_mae" not in day_file


def test_write_site_json_preserves_history_across_log_reseed(tmp_path):
    """Scored days already published must survive a forecast-log reseed;
    freshly scored days win over previously published values."""
    (tmp_path / "history.json").write_text(
        json.dumps(
            {"days": [{"day": "2026-07-28", "mae": 11.7}, {"day": "2026-08-16", "mae": 99.0}]}
        ),
        encoding="utf-8",
    )
    log = _log(days=1, start="2026-08-16")  # reseeded log: no pre-Aug-16 rows
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)
    prices = log["forecast"] - 2.0

    write_site_json(tmp_path, log_path, prices)

    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    # the pre-reseed day survives MAE-only (no curve recoverable); the
    # freshly scored day wins over the stale published value and gains hours
    assert [(d["day"], d["mae"]) for d in history["days"]] == [
        ("2026-07-28", 11.7),
        ("2026-08-16", 2.0),
    ]
    assert "hours" not in history["days"][0]
    assert len(history["days"][1]["hours"]) == 24


def test_write_site_json_preserves_the_post_gate_flag(tmp_path):
    """Backfilled reconstructions exist only in the published file; a
    rewrite must keep their post_gate flag or the site would present them
    as pre-gate forecasts."""
    (tmp_path / "history.json").write_text(
        json.dumps(
            {
                "days": [
                    {
                        "day": "2026-07-28",
                        "mae": 11.7,
                        "post_gate": True,
                        "hours": [{"t": "2026-07-28T00:00:00+00:00", "forecast": 1.0, "actual": 2.0}],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    log = _log(days=1, start="2026-08-16")
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)

    write_site_json(tmp_path, log_path, log["forecast"] - 2.0)

    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    recovered, fresh = history["days"]
    assert recovered["post_gate"] is True
    assert len(recovered["hours"]) == 1
    assert "post_gate" not in fresh  # the live day stays unflagged


def _run_dir(tmp_path, name, start, days, err=3.0):
    idx = pd.date_range(start, periods=days * 24, freq="1h", tz="UTC")
    run = tmp_path / name
    run.mkdir()
    forecast = pd.Series(np.linspace(40, 160, len(idx)), index=idx, name="lear_forecast")
    forecast.to_frame().assign(actual=forecast + err).to_parquet(run / "forecast.parquet")
    return run


def test_backfill_history_fills_curveless_days_from_backtest_runs(tmp_path):
    """MAE-only and absent days gain a post_gate curve with a consistent
    recomputed MAE; days that already carry a live curve stay untouched."""
    live_hours = [
        {"t": f"2026-08-03T{h:02d}:00:00+00:00", "forecast": 50.0, "actual": 51.0}
        for h in range(24)
    ]
    (tmp_path / "history.json").write_text(
        json.dumps(
            {
                "days": [
                    {"day": "2026-08-01", "mae": 9.99},  # seeded MAE, curve lost
                    {"day": "2026-08-03", "mae": 1.0, "hours": live_hours},
                ]
            }
        ),
        encoding="utf-8",
    )
    run = _run_dir(tmp_path, "run-a", "2026-08-01", days=2)  # covers 08-01 + 08-02

    filled = backfill_history(tmp_path, [run], "2026-08-01", "2026-08-04")

    assert filled == 2  # 08-01 recovered, 08-02 added; 08-03 live, 08-04 uncovered
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert [(d["day"], d.get("post_gate")) for d in history["days"]] == [
        ("2026-08-01", True),
        ("2026-08-02", True),
        ("2026-08-03", None),
    ]
    recovered = history["days"][0]
    assert recovered["mae"] == 3.0  # recomputed from the curve, seed replaced
    assert len(recovered["hours"]) == 24
    assert all(round(h["actual"] - h["forecast"], 2) == 3.0 for h in recovered["hours"])
    assert history["days"][2]["hours"] == live_hours


def test_write_site_json_publishes_the_current_day_as_provisional(tmp_path):
    """Under UTC delivery blocks the current day's last 1-2 hours clear only
    in today's auction, so the morning run must publish it flagged as
    provisional (partial actuals) instead of leaving a hole between
    yesterday's score and tomorrow's forecast."""
    log = _log(days=2)  # delivery 2026-08-01 (today) + 2026-08-02 (tomorrow)
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)
    # today's last 2 UTC hours belong to tomorrow's local day: unauctioned
    prices = (log["forecast"] + 4.0).iloc[:22]

    write_site_json(tmp_path, log_path, prices)

    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert [(d["day"], d.get("partial")) for d in history["days"]] == [("2026-08-01", 22)]
    day = history["days"][0]
    assert day["mae"] == 4.0
    assert len(day["hours"]) == 24
    assert sum(h["actual"] is None for h in day["hours"]) == 2

    # the post-auction refresh sees all 24 prices and finalizes the day
    write_site_json(tmp_path, log_path, log["forecast"].iloc[:24] + 4.0)
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    day = history["days"][0]
    assert (day["day"], day["mae"]) == ("2026-08-01", 4.0)
    assert "partial" not in day
    assert all(h["actual"] is not None for h in day["hours"])


def test_write_site_json_flags_post_gate_and_fallback_vintage(tmp_path):
    """A run that missed the gate or used the 12Z weather fallback must say
    so in latest.json instead of repeating the pre-gate/00Z claim."""
    # gate for delivery 2026-08-01 is 2026-07-31 12:00 CEST = 10:00 UTC
    log = _log(days=1, generated="2026-07-31T10:01:12+00:00")
    log["weather_vintage"] = "12Z"
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)

    write_site_json(tmp_path, log_path, log["forecast"] - 2.0)

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["pre_gate"] is False
    assert latest["weather_vintage"] == "12Z"
    assert "AFTER" in latest["note"]
    assert "12Z" in latest["note"]


def test_write_site_json_fills_actuals_once_known(tmp_path):
    log = _log(days=1)
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)
    prices = log["forecast"] - 2.0  # all 24 actuals known

    write_site_json(tmp_path, log_path, prices)

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert all(h["actual"] is not None for h in latest["hours"])
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert [(d["day"], d["mae"]) for d in history["days"]] == [("2026-08-01", 2.0)]
    assert len(history["days"][0]["hours"]) == 24


def test_write_site_json_evening_edition_carries_its_own_flags(tmp_path):
    """The evening edition (12Z + load surrogate, generated the night before)
    is pre-gate but must be flagged as its own vintage, not pass as the
    regular morning forecast."""
    # delivery 2026-08-02; generated 2026-07-31 21:40 UTC — evening of D-2
    log = _log(days=1, start="2026-08-02", generated="2026-07-31T21:40:00+00:00")
    log["weather_vintage"] = "12Z"
    log["evening"] = True
    log["load_surrogate"] = True
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)

    write_site_json(tmp_path, log_path, log["forecast"].iloc[:0])

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert latest["pre_gate"] is True
    assert latest["evening"] is True
    assert latest["load_surrogate"] is True
    assert "Evening edition" in latest["note"]


def test_morning_run_replaces_the_evening_edition(tmp_path):
    """Evening and morning rows for the same delivery day coexist in the
    append-only log; the morning rows (appended last) are the standing
    forecast — site JSON and day flags follow them."""
    evening = _log(days=1, start="2026-08-02", generated="2026-07-31T21:40:00+00:00")
    evening["forecast"] = 99.0
    evening["weather_vintage"] = "12Z"
    evening["evening"] = True
    evening["load_surrogate"] = True
    morning = _log(days=1, start="2026-08-02", generated="2026-08-01T09:20:00+00:00")
    morning["weather_vintage"] = "00Z"
    morning["evening"] = False
    morning["load_surrogate"] = False
    log_path = tmp_path / "forecast_log.parquet"
    pd.concat([evening, morning]).to_parquet(log_path)
    prices = morning["forecast"] + 3.0

    write_site_json(tmp_path, log_path, prices)

    latest = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert "evening" not in latest and "load_surrogate" not in latest
    assert latest["generated_utc"] == "2026-08-01T09:20:00+00:00"
    assert latest["weather_vintage"] == "00Z"
    # the standing forecast is the morning one, scored against its values
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert [(d["day"], d["mae"]) for d in history["days"]] == [("2026-08-02", 3.0)]
    assert "evening" not in history["days"][0]


def test_write_site_json_flags_the_standing_evening_day_in_history(tmp_path):
    """A scored day whose standing forecast stayed the evening edition (the
    morning never replaced it) carries the flags into history so the site
    can hold it out of the headline mean."""
    log = _log(days=1, start="2026-08-02", generated="2026-07-31T21:40:00+00:00")
    log["evening"] = True
    log["load_surrogate"] = True
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)

    write_site_json(tmp_path, log_path, log["forecast"] - 1.0)

    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    day = history["days"][0]
    assert (day["day"], day["mae"]) == ("2026-08-02", 1.0)
    assert day["evening"] is True
    assert day["load_surrogate"] is True

    # and a log reseed must not strip the published flags
    reseed = _log(days=1, start="2026-08-20")
    reseed.to_parquet(log_path)
    write_site_json(tmp_path, log_path, reseed["forecast"] - 2.0)
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    kept = next(d for d in history["days"] if d["day"] == "2026-08-02")
    assert kept["evening"] is True and kept["load_surrogate"] is True


def test_write_site_json_flags_post_gate_days_in_history(tmp_path):
    """A recovery run generated past its own gate must carry post_gate into
    history (not just latest.json) so the site holds it out of the mean."""
    # gate for delivery 2026-08-01 is 2026-07-31 10:00 UTC; generated 12:30
    log = _log(days=1, generated="2026-07-31T12:30:00+00:00")
    log_path = tmp_path / "forecast_log.parquet"
    log.to_parquet(log_path)

    write_site_json(tmp_path, log_path, log["forecast"] - 2.0)

    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert history["days"][0]["post_gate"] is True
    # a pre-gate day stays unflagged
    log2 = _log(days=1, generated="2026-07-31T09:00:00+00:00")
    log2.to_parquet(log_path)
    write_site_json(tmp_path, log_path, log2["forecast"] - 2.0)
    history = json.loads((tmp_path / "history.json").read_text(encoding="utf-8"))
    assert "post_gate" not in history["days"][0]


def test_run_daily_refresh_only_fills_actuals_without_forecasting(tmp_path):
    """The post-auction slot rewrites the site JSON from fresh prices but
    must never generate a forecast, even when today's run is missing."""
    out_dir = tmp_path / "site"
    out_dir.mkdir()
    log = _log(days=1)  # delivery 2026-08-01 only; "tomorrow" never logged
    log.to_parquet(out_dir / "forecast_log.parquet")
    prices = (log["forecast"] - 2.0).to_frame("price_eur_mwh")
    cache.upsert(tmp_path / "cache", "entsoe/day_ahead_prices", prices)

    result = run_daily(
        cache_dir=tmp_path / "cache",
        archive_dir=tmp_path,
        features_path=tmp_path / "features.parquet",
        out_dir=out_dir,
        skip_fetch=True,
        refresh_only=True,
    )

    assert result == out_dir / "latest.json"
    latest = json.loads((out_dir / "latest.json").read_text(encoding="utf-8"))
    assert latest["delivery_day"] == "2026-08-01"  # no new forecast appeared
    assert all(h["actual"] is not None for h in latest["hours"])


def test_neighbour_load_fetch_tops_up_seeded_zones_only(tmp_path, monkeypatch):
    import requests

    from pred_el_prices.daily_forecast import fetch_neighbour_loads
    from pred_el_prices.pipeline import entsoe as entsoe_pipeline

    idx = pd.date_range("2026-09-01", periods=24, freq="1h", tz="UTC")
    for zone in ("FR", "NL", "PL"):
        cache.upsert(
            tmp_path, f"entsoe/{zone}/load_forecast", pd.DataFrame({"Forecasted Load": 1.0}, idx)
        )
    calls = []

    def fake_backfill(client, datasets, start, end, cache_root, sleep_s=0.5, zone=None):
        calls.append((zone, datasets))
        if zone == "PL":
            raise requests.ConnectionError("platform down")

    monkeypatch.setattr(entsoe_pipeline, "backfill", fake_backfill)
    done = fetch_neighbour_loads(object(), tmp_path, pd.Timestamp("2026-09-03", tz="UTC"))
    # unseeded zones are skipped; the first failure (PL) ends the sweep
    assert done == ["FR", "NL"]
    assert calls == [("FR", ["load_forecast"]), ("NL", ["load_forecast"]), ("PL", ["load_forecast"])]


def test_smard_feature_refresh_tops_up_load_and_wind_solar(tmp_path, monkeypatch):
    from pred_el_prices.daily_forecast import refresh_smard_features
    from pred_el_prices.pipeline import smard

    calls = []

    def fake_update_cache(cache_root, dataset, start, end):
        calls.append(dataset)
        return 0

    monkeypatch.setattr(smard, "update_cache", fake_update_cache)
    refresh_smard_features(tmp_path, pd.Timestamp("2026-10-15", tz="UTC"))
    assert calls == ["smard_load", "smard_wind_solar"]


def test_smard_feature_refresh_failure_is_not_fatal(tmp_path, monkeypatch):
    import requests

    from pred_el_prices.daily_forecast import refresh_smard_features
    from pred_el_prices.pipeline import smard

    def broken(*a, **k):
        raise requests.ConnectionError("smard.de unreachable")

    monkeypatch.setattr(smard, "update_cache", broken)
    refresh_smard_features(tmp_path, pd.Timestamp("2026-10-15", tz="UTC"))  # must not raise


class _Clock(datetime):  # the 2026-10-24 09:50 UTC slot, 10 min before the gate
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 10, 24, 9, 50, tzinfo=UTC)


def _nets_wiring(tmp_path, monkeypatch, delivery):
    """run_daily on stubs around a recording nets_step; TSO load as the 2026-10-24 slots
    had it (UTC 23 of the DST day 10-25 is local 10-26, unpublished)."""
    from pred_el_prices import daily_forecast

    hours = pd.date_range(delivery, periods=24, freq="1h")
    features = pd.DataFrame({"run_date": pd.Timestamp("2026-10-24")}, index=hours)
    tso = pd.date_range(delivery - pd.Timedelta(days=1), periods=47, freq="1h")
    cache.upsert(
        tmp_path / "cache", "entsoe/load_forecast", pd.DataFrame({"Forecasted Load": 1.0}, tso)
    )
    monkeypatch.setattr(daily_forecast, "datetime", _Clock)
    monkeypatch.setattr(daily_forecast, "update_features", lambda *a: features)
    empty = pd.DataFrame({"price_eur_mwh": pd.Series(dtype=float)})  # no calibration gaps
    monkeypatch.setattr(daily_forecast, "build_dataset", lambda c: (empty, None))
    monkeypatch.setattr(daily_forecast, "site_prices", lambda c: pd.Series(dtype=float))
    monkeypatch.setattr(daily_forecast, "quarter_prices", lambda c, shown=False: pd.Series(dtype=float))
    monkeypatch.setattr(
        daily_forecast,
        "own_res_parts",
        lambda *a: pd.DataFrame({c: 1.0 for c in daily_forecast.RES_TARGETS}, hours),
    )
    monkeypatch.setattr(
        daily_forecast, "lear_forecast", lambda *a: pd.Series(1.0, hours, name="forecast")
    )
    monkeypatch.setattr(daily_forecast, "write_site_json", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(daily_forecast, "nets_step", lambda *a, **k: calls.append(k) or True)
    return calls


def _run_nets(tmp_path, **kw):
    run_daily(
        tmp_path / "cache", tmp_path, tmp_path / "features.parquet", tmp_path / "site",
        delivery_day="2026-10-25", skip_fetch=True, nets_bundle=tmp_path / "nets.pt", **kw,
    )  # fmt: skip


def _standing_lear(tmp_path, delivery):
    (tmp_path / "site").mkdir()
    lear = pd.DataFrame({"forecast": 1.0}, pd.date_range(delivery, periods=24, freq="1h"))
    lear["generated_utc"] = "2026-10-24T09:30:00+00:00"
    lear["evening"] = False
    lear["load_surrogate"] = False
    lear.to_parquet(tmp_path / "site" / "forecast_log.parquet")


def _record_t0_and_mix(monkeypatch, order, learned=True):
    from pred_el_prices import daily_forecast
    from pred_el_prices.production import mix, mix_learned, t0_all_shadow, t0_shadow

    monkeypatch.setattr(t0_shadow, "t0_step", lambda *a: order.append(("t0", a)) or "T0 ROWS")
    monkeypatch.setattr(
        t0_all_shadow, "t0_all_step", lambda *a, **k: order.append(("t0_all", a, k)) or "T0ALL"
    )
    monkeypatch.setattr(mix, "mix_step", lambda *a, **k: order.append(("mix", a, k)))
    if learned:
        monkeypatch.setattr(
            mix_learned, "learned_step", lambda *a, **k: order.append(("learned", a, k))
        )
    monkeypatch.setattr(
        daily_forecast, "write_site_json", lambda *a, **k: order.append(("site", k))
    )


@pytest.mark.parametrize("evening", [False, True])
def test_t0_and_the_mix_run_before_the_site_json(tmp_path, monkeypatch, evening):
    _nets_wiring(tmp_path, monkeypatch, pd.Timestamp("2026-10-25", tz="UTC"))
    order = []
    _record_t0_and_mix(monkeypatch, order)
    from pred_el_prices.production import mix

    site_kw = {"site_models": ("nets", "t0", "mix"), "primary": "mix", "mix_from": "2026-10-25"}
    _run_nets(tmp_path, t0_shadow=True, evening=evening, t0_all_checkpoint=tmp_path / "w.pt",
              **site_kw)  # fmt: skip
    assert [o[0] for o in order] == ["t0", "t0_all", "mix", "learned", "site"]
    assert order[4][1].pop("cal_prices") is not None  # the t0 blocks keep the models' prices
    assert order[4][1] == {**site_kw, "t0ft_from": None, "t0_blend_from": None}
    t0_args, (_, t0_all_args, t0_all_kw), mix_args = order[0][1], order[1], order[2][1]
    assert t0_args[-1] is evening and t0_all_kw["evening"] is evening
    assert t0_all_args[6] is not None and t0_all_args[7] is not None  # load_d, res_parts
    # the published mix: this run's t0-all rows, raw (no prices: no recalibration)
    assert mix_args[2] == "T0ALL" and mix_args[-1] is evening
    assert order[2][2] == {"label": mix.WITH_T0_ALL}
    learned_args, learned_kw = order[3][1], order[3][2]
    assert learned_args[2] == "T0 ROWS" and learned_args[-1] is evening  # zero-shot t0
    assert learned_kw["load_d"] is not None and learned_kw["own_res"] is not None


def test_a_failing_learned_mix_costs_neither_the_mix_nor_the_site(tmp_path, monkeypatch, capsys):
    from pred_el_prices.production import mix_learned

    _nets_wiring(tmp_path, monkeypatch, pd.Timestamp("2026-10-25", tz="UTC"))
    order = []
    _record_t0_and_mix(monkeypatch, order, learned=False)  # the real learned step runs

    def boom(*a, **k):
        raise RuntimeError("t0 calibration exploded")

    monkeypatch.setattr(mix_learned.T0Calibration, "from_dir", boom)
    monkeypatch.setattr(mix_learned, "read_log", lambda p: _nets_rows_for_learned())
    monkeypatch.setattr(mix_learned, "log_exists", lambda p: True)
    _run_nets(tmp_path, t0_shadow=True)
    assert [o[0] for o in order] == ["t0", "mix", "site"]
    out = capsys.readouterr().out
    assert "::warning::learned mix step failed (RuntimeError: t0 calibration exploded)" in out
    assert not any((tmp_path / "site").glob("mix_m*_log"))


def _nets_rows_for_learned():
    from pred_el_prices.production import site

    day = "2026-10-25"
    hours = pd.date_range(day, periods=24, freq="1h", tz="UTC")
    hourly = pd.DataFrame(1.0, hours, columns=site.Q_COLS + site.R_COLS)
    quarters = pd.DataFrame(1.0, pd.date_range(day, periods=96, freq="15min", tz="UTC"),
                            columns=site.Q_COLS)  # fmt: skip
    return site.log_rows(hourly, quarters, {"evening": False}, "g")


def test_retry_reruns_t0_and_the_mix_when_the_mix_lacks_t0(tmp_path, monkeypatch):
    from pred_el_prices import daily_forecast
    from pred_el_prices.production import mix

    delivery = pd.Timestamp("2026-10-25", tz="UTC")
    nets_calls = _nets_wiring(tmp_path, monkeypatch, delivery)
    _standing_lear(tmp_path, delivery)
    monkeypatch.setattr(daily_forecast, "nets_logged", lambda *a: True)  # 09:15 nets stand
    asked = []
    # its t0-all had failed: no published mix with t0-all stands
    monkeypatch.setattr(mix, "mix_logged", lambda *a: asked.append(a) and False)
    order = []
    _record_t0_and_mix(monkeypatch, order)
    _run_nets(tmp_path, t0_shadow=True, site_models=("nets", "mix"), primary="mix",
              mix_from="2026-10-25", t0_all_checkpoint=tmp_path / "w.pt")  # fmt: skip
    assert nets_calls == []  # the standing nets are not redone
    assert asked[0][2] == mix.WITH_T0_ALL
    assert [o[0] for o in order] == ["t0", "t0_all", "mix", "learned", "site"]
    assert order[1][2]["evening"] is False
    assert order[2][1][2] == "T0ALL" and order[2][2] == {"label": mix.WITH_T0_ALL}
    assert order[4][1]["site_models"] == ("nets", "mix")
    assert order[3][1][2] == "T0 ROWS" and order[3][2]["own_res"] is not None


def test_retry_leaves_a_standing_t0_all_mix_alone(tmp_path, monkeypatch):
    from pred_el_prices import daily_forecast
    from pred_el_prices.production import mix

    delivery = pd.Timestamp("2026-10-25", tz="UTC")
    nets_calls = _nets_wiring(tmp_path, monkeypatch, delivery)
    _standing_lear(tmp_path, delivery)
    monkeypatch.setattr(daily_forecast, "nets_logged", lambda *a: True)
    monkeypatch.setattr(mix, "mix_logged", lambda *a: True)
    order = []
    _record_t0_and_mix(monkeypatch, order)
    _run_nets(tmp_path, t0_shadow=True, t0_all_checkpoint=tmp_path / "w.pt")
    assert nets_calls == [] and [o[0] for o in order] == ["site"]


def _run_t0_only(tmp_path, **kw):
    run_daily(
        tmp_path / "cache", tmp_path, tmp_path / "features.parquet", tmp_path / "site",
        delivery_day="2026-10-25", skip_fetch=True, t0_all_checkpoint=tmp_path / "w.pt",
        site_models=("nets",), primary="mix", mix_from="2026-10-01", t0ft_from="2026-10-25",
        **kw,
    )  # fmt: skip


@pytest.mark.parametrize("evening", [False, True])
def test_without_nets_the_fine_tuned_t0_runs_alone(tmp_path, monkeypatch, evening):
    nets_calls = _nets_wiring(tmp_path, monkeypatch, pd.Timestamp("2026-10-25", tz="UTC"))
    order = []
    _record_t0_and_mix(monkeypatch, order)
    _run_t0_only(tmp_path, t0_shadow=True, evening=evening)
    assert nets_calls == []
    assert [o[0] for o in order] == ["t0", "t0_all", "site"]  # no mix, no learned mixes
    assert order[1][2]["evening"] is evening
    assert order[2][1]["t0ft_from"] == "2026-10-25"


@pytest.mark.parametrize("standing", [False, True])
def test_retry_without_nets_reruns_the_fine_tuned_t0_only_when_missing(
    tmp_path, monkeypatch, standing
):
    from pred_el_prices.production import t0_all_shadow

    delivery = pd.Timestamp("2026-10-25", tz="UTC")
    nets_calls = _nets_wiring(tmp_path, monkeypatch, delivery)
    _standing_lear(tmp_path, delivery)
    monkeypatch.setattr(t0_all_shadow, "logged", lambda out, day: standing)
    order = []
    _record_t0_and_mix(monkeypatch, order)
    _run_t0_only(tmp_path)
    assert nets_calls == []
    assert [o[0] for o in order] == (["site"] if standing else ["t0_all", "site"])


def test_nets_get_lears_load_input_as_fallback_on_every_run(tmp_path, monkeypatch):
    """2026-10-25: LEAR ran on the TSO load (one boundary hour lag-filled), the nets' own
    gate-time copy was an hour short, and no fallback was handed over."""
    calls = _nets_wiring(tmp_path, monkeypatch, pd.Timestamp("2026-10-25", tz="UTC"))
    _run_nets(tmp_path)
    fallback = calls[0]["load_de_fallback"]
    assert fallback is not None and len(fallback) == 24 and fallback.notna().all()


def test_nets_retry_gets_the_same_load_fallback(tmp_path, monkeypatch):
    delivery = pd.Timestamp("2026-10-25", tz="UTC")
    calls = _nets_wiring(tmp_path, monkeypatch, delivery)
    _standing_lear(tmp_path, delivery)
    _run_nets(tmp_path)  # LEAR stands, no nets rows: the 09:50 slot retries the nets
    assert len(calls) == 1
    fallback = calls[0]["load_de_fallback"]
    assert fallback is not None and len(fallback) == 24 and fallback.notna().all()


def test_run_daily_refresh_only_without_log_is_a_noop(tmp_path):
    result = run_daily(
        cache_dir=tmp_path / "cache",
        archive_dir=tmp_path,
        features_path=tmp_path / "features.parquet",
        out_dir=tmp_path / "site",
        skip_fetch=True,
        refresh_only=True,
    )
    assert result is None
    assert not (tmp_path / "site" / "latest.json").exists()
