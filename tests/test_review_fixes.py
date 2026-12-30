"""Regression tests for bugs identified in the code review."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
import requests

from pred_el_prices import daily_forecast
from pred_el_prices.daily_forecast import update_features, write_site_json
from pred_el_prices.eval.metrics import smape
from pred_el_prices.eval.scorecard import score
from pred_el_prices.features.dataset import build_dataset
from pred_el_prices.features.ens_weather import _deaccumulate_ssrd, run_features
from pred_el_prices.features.holidays import holiday_share
from pred_el_prices.features.outages import _hourly_sum
from pred_el_prices.models.lear import forecast_day as lear_forecast_day
from pred_el_prices.models.lear import hinge_features
from pred_el_prices.models.recalibrate import recalibrate_day
from pred_el_prices.pipeline import cache, ecmwf
from pred_el_prices.pipeline.capacity import DATASET as CAP_DATASET
from pred_el_prices.pipeline.capacity import hourly_capacity
from pred_el_prices.production import early_log, site, t0_shadow
from pred_el_prices.production import t0_all_shadow as T
from pred_el_prices.production.t0_shadow import Q_NAMES


def _resp(status: int) -> requests.Response:
    r = requests.Response()
    r.status_code = status
    return r


def test_holiday_share_handles_dst_transitions_with_calendar_offsets():
    # 2024-03-31 was Spring Forward (23h day) AND Easter Sunday; 2024-04-01 was Easter Monday (1.0).
    # 2024-03-30 23:00 CET (= 22:00 UTC): Berlin local day is Mar 30; +1 calendar day is Mar 31 (0.0),
    # NOT Apr 1 (1.0), which +Timedelta(days=1) erroneously jumped to!
    idx_spring = pd.DatetimeIndex(["2024-03-30 22:00"], tz="UTC")
    assert holiday_share(idx_spring, day_offset=1).iloc[0] == 0.0
    # 2024-04-01 00:00 CEST (= 2024-03-31 22:00 UTC): -1 calendar day is Mar 31 (0.0)
    idx_after = pd.DatetimeIndex(["2024-03-31 22:00"], tz="UTC")
    assert holiday_share(idx_after, day_offset=-1).iloc[0] == 0.0
    # Fall Back 2026-10-25 (25h day): 2026-10-25 00:00 CEST (= 2026-10-24 22:00 UTC), +1 day = Oct 26
    # Use 2021-10-31 (Fall Back AND Reformation Day 0.31):
    # 2021-10-31 00:00 CEST (= 2021-10-30 22:00 UTC), +1 calendar day MUST be Nov 1 (All Saints 0.57),
    # NOT Oct 31 23:00 CET (0.31)!
    idx_fall = pd.DatetimeIndex(["2021-10-30 22:00"], tz="UTC")
    assert holiday_share(idx_fall, day_offset=1).iloc[0] == pytest.approx(0.57)


def test_ecmwf_get_fast_fails_when_non_s3_mirrors_404_and_s3_503s(monkeypatch):
    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(url)
        return _resp(503 if "s3.amazonaws.com" in url else 404)

    monkeypatch.setattr(ecmwf._session, "get", fake_get)
    monkeypatch.setattr(ecmwf, "REQUEST_PACING_S", 0.0)
    with pytest.raises(requests.HTTPError):
        ecmwf._get("missing/path")
    assert len(calls) == len(ecmwf.MIRRORS)


def test_ecmwf_get_retries_when_one_mirror_404s_and_others_error(monkeypatch):
    attempts = {"n": 0}

    def fake_get(url, headers=None, timeout=None):
        attempts["n"] += 1
        if "data.ecmwf.int" in url:
            return _resp(404)
        if attempts["n"] <= len(ecmwf.MIRRORS):
            raise requests.ConnectionError("transient")
        return _resp(200)

    monkeypatch.setattr(ecmwf._session, "get", fake_get)
    monkeypatch.setattr(ecmwf, "REQUEST_PACING_S", 0.0)
    monkeypatch.setattr(ecmwf, "RETRY_BUDGET_S", 60)
    monkeypatch.setattr(ecmwf.time, "sleep", lambda _: None)
    assert ecmwf._get("historical/path").status_code == 200
    assert attempts["n"] > len(ecmwf.MIRRORS)


def test_cache_upsert_preserves_existing_values_on_nan_and_load_prunes_years(tmp_path, monkeypatch):
    idx_24 = pd.date_range("2024-06-01", periods=2, freq="1h", tz="UTC")
    idx_25 = pd.date_range("2025-06-01", periods=2, freq="1h", tz="UTC")
    cache.upsert(tmp_path, "ds", pd.DataFrame({"a": [1.0, 2.0], "b": [10.0, 20.0]}, index=idx_24))
    cache.upsert(tmp_path, "ds", pd.DataFrame({"a": [3.0, 4.0], "b": [30.0, 40.0]}, index=idx_25))
    # Ragged refetch on 2024: column b is NaN -> must NOT clobber existing 10.0 / 20.0
    cache.upsert(
        tmp_path, "ds", pd.DataFrame({"a": [1.5, np.nan], "b": [np.nan, 25.0]}, index=idx_24)
    )
    got_24 = cache.load(
        tmp_path, "ds", start=pd.Timestamp("2024-01-01", tz="UTC"), end=pd.Timestamp("2025-01-01", tz="UTC")
    )
    assert got_24["a"].tolist() == [1.5, 2.0]
    assert got_24["b"].tolist() == [10.0, 25.0]
    # Verify year pruning: reading 2025 only touches 2025.parquet
    read_files = []
    real_read = pd.read_parquet

    def spy_read(p, *a, **k):
        read_files.append(p.name)
        return real_read(p, *a, **k)

    monkeypatch.setattr(pd, "read_parquet", spy_read)
    got_25 = cache.load(tmp_path, "ds", start=pd.Timestamp("2025-01-01", tz="UTC"))
    assert len(got_25) == 2
    assert read_files == ["2025.parquet"]


def test_update_features_upgrades_stranded_12z_day_after_newer_00z_exists(tmp_path):
    from test_ens_fallback import _run_path, _write_run

    # Day 1 (08-11) primary 00Z, Day 2 (08-12) 12Z fallback, Day 3 (08-13) primary 00Z
    _write_run(tmp_path, date(2026, 8, 10), 0)
    _write_run(tmp_path, date(2026, 8, 10), 12)
    _write_run(tmp_path, date(2026, 8, 12), 0)
    feats = pd.concat(
        [
            run_features(_run_path(tmp_path, date(2026, 8, 10), 0)),
            run_features(_run_path(tmp_path, date(2026, 8, 10), 12)),
            run_features(_run_path(tmp_path, date(2026, 8, 12), 0)),
        ]
    )
    fpath = tmp_path / "ens_features.parquet"
    feats.to_parquet(fpath)

    # Later, 00Z of 08-11 (for delivery 08-12) is backfilled
    _write_run(tmp_path, date(2026, 8, 11), 0)
    updated = update_features(fpath, tmp_path, date(2026, 8, 12))
    d12 = updated[updated.index.normalize().date == date(2026, 8, 12)]
    assert len(d12) == 24
    assert (d12["run_date"] == date(2026, 8, 11)).all()


def test_outages_hourly_sum_stays_aligned_across_index_gaps():
    # Index has a 24-hour gap between Jan 1 and Jan 3
    idx = pd.date_range("2026-01-01", periods=24, freq="1h", tz="UTC").append(
        pd.date_range("2026-01-03", periods=24, freq="1h", tz="UTC")
    )
    rows = pd.DataFrame(
        {
            "start": [pd.Timestamp("2026-01-03 05:00", tz="UTC")],
            "end": [pd.Timestamp("2026-01-03 07:00", tz="UTC")],
            "nominal_power": [500.0],
            "avail_qty": [100.0],
        }
    )
    res = pd.Series(_hourly_sum(rows, idx), index=idx)
    assert res.loc["2026-01-01"].sum() == 0.0
    assert res.loc[pd.Timestamp("2026-01-03 05:00", tz="UTC")] == 400.0
    assert res.loc[pd.Timestamp("2026-01-03 06:00", tz="UTC")] == 400.0
    assert res.loc[pd.Timestamp("2026-01-03 07:00", tz="UTC")] == 0.0


def test_ssrd_deaccumulation_handles_missing_intermediate_step():
    # Missing 12:00 step -> 6-hour gap between 09:00 and 15:00 at constant 100 W/m^2
    t0 = pd.Timestamp("2026-06-15 09:00", tz="UTC")
    t2 = pd.Timestamp("2026-06-15 15:00", tz="UTC")
    df = pd.DataFrame(
        [
            {"cell_lat": 50.0, "cell_lon": 9.0, "member": 0, "variable": "ssrd", "valid_time": t0, "value": 0.0},
            {"cell_lat": 50.0, "cell_lon": 9.0, "member": 0, "variable": "ssrd", "valid_time": t2, "value": 6 * 3600 * 100.0},
        ]
    )
    rates = _deaccumulate_ssrd(df)
    assert rates["value"].tolist() == [100.0]
    assert rates["valid_time"].tolist() == [pd.Timestamp("2026-06-15 12:00", tz="UTC")]


def test_hourly_capacity_as_of_prevents_future_month_leakage(tmp_path):
    monthly = pd.DataFrame(
        {
            "wind_onshore_capacity_mw": [60_000.0, 62_000.0],
            "wind_offshore_capacity_mw": [9_000.0, 9_000.0],
            "solar_capacity_mw": [100_000.0, 110_000.0],
        },
        index=pd.DatetimeIndex(["2026-05-01", "2026-06-01"], tz="UTC"),
    )
    cache.upsert(tmp_path, CAP_DATASET, monthly)
    idx = pd.DatetimeIndex(["2026-05-16 00:00"], tz="UTC")
    causal = hourly_capacity(tmp_path, idx, as_of=pd.Timestamp("2026-05-16", tz="UTC"))
    assert causal.loc[idx[0], "solar_capacity_mw"] == 100_000.0


def test_t0ft_published_forecast_is_frozen_across_price_backfills_and_flags_neighbour_surrogate(
    tmp_path,
):
    days = pd.date_range("2026-06-01", periods=40, freq="1D", tz="UTC")
    hours = pd.date_range(days[0], periods=24 * len(days), freq="1h")
    q = np.tile(np.linspace(-20, 20, len(Q_NAMES)), (len(hours), 1)) + 50.0
    seed = pd.DataFrame(q, index=hours, columns=Q_NAMES)
    prices = pd.Series(50.0 + 15.0 * np.sin(np.arange(len(hours))), index=hours)
    seed.iloc[: -24 * 3].to_parquet(tmp_path / site.T0FT_SEED_NAME)
    target_day = days[-1]
    t0_rows = seed.iloc[-24:].assign(
        generated_utc="2026-07-09T21:35:00+00:00",
        evening=True,
        load_surrogate=True,
        neighbour_surrogate=True,
    )
    site._write_partitions(tmp_path / T.LOG_DIR, t0_rows)
    lear = pd.DataFrame(
        {
            "forecast": 50.0,
            "generated_utc": "2026-07-09T21:35:00+00:00",
            "weather_vintage": "12Z",
            "evening": True,
            "load_surrogate": True,
        },
        index=t0_rows.index,
    )
    lear.to_parquet(tmp_path / "forecast_log.parquet")

    since = f"{target_day:%Y-%m-%d}"
    write_site_json(
        tmp_path, tmp_path / "forecast_log.parquet", prices, t0ft_from=since, cal_prices=prices
    )
    first = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert first["nets"]["neighbour_surrogate"] is True

    # Mutate historical cal_prices dramatically and refresh: published quantiles must NOT change
    altered_prices = prices + 80.0
    write_site_json(
        tmp_path,
        tmp_path / "forecast_log.parquet",
        prices,
        t0ft_from=since,
        cal_prices=altered_prices,
    )
    after_refresh = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert after_refresh["nets"]["hours"] == first["nets"]["hours"]


def test_retry_without_nets_retries_missing_zero_shot_t0_independently(tmp_path, monkeypatch):
    from test_daily_forecast import _nets_wiring, _record_t0_and_mix, _standing_lear

    delivery = pd.Timestamp("2026-10-25", tz="UTC")
    _nets_wiring(tmp_path, monkeypatch, delivery)
    _standing_lear(tmp_path, delivery)
    monkeypatch.setattr(T, "logged", lambda out, day: True)  # fine-tuned already logged
    monkeypatch.setattr(t0_shadow, "logged", lambda out, day: False)  # zero-shot failed at 09:15
    order = []
    _record_t0_and_mix(monkeypatch, order)

    daily_forecast.run_daily(
        tmp_path / "cache",
        tmp_path,
        tmp_path / "features.parquet",
        tmp_path / "site",
        delivery_day="2026-10-25",
        skip_fetch=True,
        t0_shadow=True,
        t0_all_checkpoint=tmp_path / "w.pt",
        site_models=("nets",),
        primary="mix",
        mix_from="2026-10-01",
        t0ft_from="2026-10-25",
    )
    assert [o[0] for o in order] == ["t0", "site"]


def test_early_log_does_not_blend_mismatched_editions(tmp_path):
    day = pd.Timestamp("2026-12-24", tz="UTC")
    idx = pd.date_range(day, periods=24, freq="1h", tz="UTC")
    ft = pd.DataFrame(100.0, index=idx, columns=Q_NAMES).assign(
        generated_utc="2026-12-23T09:15:00+00:00", evening=False
    )
    zs = pd.DataFrame(50.0, index=idx, columns=Q_NAMES).assign(
        generated_utc="2026-12-22T21:35:00+00:00", evening=True
    )
    site._write_partitions(tmp_path / T.LOG_DIR, ft)
    site._write_partitions(tmp_path / t0_shadow.LOG_DIR, zs)
    hist = early_log.base_history(tmp_path)
    np.testing.assert_allclose(hist.loc[idx, "q50"], 100.0)


def test_t0_shadow_uses_gate_load_for_local_day_d():
    delivery = pd.Timestamp("2026-07-15", tz="UTC")
    origin = t0_shadow.origin_of(delivery)
    ctx_idx = pd.date_range(origin - pd.Timedelta(hours=72), origin - pd.Timedelta(hours=1), freq="1h")
    ds = pd.DataFrame(
        {
            "load_forecast_mw": 1000.0,
            "wind_onshore_forecast_mw": 100.0,
            "wind_offshore_forecast_mw": 100.0,
            "solar_forecast_mw": 100.0,
        },
        index=ctx_idx,
    )
    local_d = pd.date_range(origin, periods=24, freq="1h")
    gate_load = pd.Series(3500.0, index=local_d)
    load_d = pd.Series(2000.0, index=pd.date_range(delivery, periods=24, freq="1h"))
    res_d = pd.Series(100.0, index=pd.date_range(delivery, periods=24, freq="1h"))
    res_prev = pd.Series(50.0, index=pd.date_range(delivery - pd.Timedelta(days=1), periods=24, freq="1h"))
    _, cov, _, keep = t0_shadow.build_inputs(
        delivery, pd.Series(50.0, index=ctx_idx), ds, load_d, res_d, res_prev,
        context=48, gate_load=gate_load,
    )
    lead = int((~keep[: np.argmax(keep)]).sum())
    # Lead hours (D-1 22-23 UTC = local D 00-01) must use gate_load (3500 - 50 = 3450), not D-1 lag (950)
    np.testing.assert_allclose(cov[0, 48 : 48 + lead], 3450.0)


def test_numerical_and_dataset_guards(tmp_path):
    # smape 0/0 guard
    assert smape(np.array([0.0, 10.0]), np.array([0.0, 10.0])) == 0.0
    # hinge_features zero-MAD guard
    rl = np.full((10, 24), 40_000.0)
    assert np.isfinite(hinge_features(rl, (0.1, 0.9))).all()
    # lear constant target hour produces zero warnings and exact constant
    prices = np.full((40, 24), 50.0)
    exog = np.ones((40, 24, 2))
    dow = np.arange(40) % 7
    assert np.allclose(lear_forecast_day(prices, exog, dow), 50.0)
    # recalibrate_day ignores incomplete 1-hour days
    partial_days = pd.date_range("2026-01-01", periods=35, freq="1D", tz="UTC")
    q_hist = pd.DataFrame(np.tile(np.linspace(10, 90, 99), (35, 1)), index=partial_days)
    y = pd.Series(50.0, index=partial_days)
    raw = np.tile(np.linspace(10, 90, 99), (24, 1))
    _, n_days = recalibrate_day(raw, q_hist, y, pd.Timestamp("2026-03-01", tz="UTC"))
    assert n_days == 0
    # scorecard produces strict JSON with allow_nan=False even with 0 negative hours
    idx = pd.date_range("2026-01-01", periods=24, freq="1h", tz="UTC")
    fc = pd.DataFrame({"pred": 50.0, "actual": 55.0}, index=idx)
    res = score(fc, pd.Series(55.0, index=idx))
    assert json.dumps(res, allow_nan=False)
    # dataset build succeeds without SMARD caches
    cache.upsert(tmp_path, "entsoe/day_ahead_prices", pd.DataFrame({"price_eur_mwh": 80.0}, index=idx))
    df, _ = build_dataset(tmp_path)
    assert len(df) == 24


def test_structural_boundaries_and_site_config():
    from pred_el_prices.production import t0_all_shadow, t0_ft
    from pred_el_prices.production.site_builder import SiteConfig

    # Compatibility alias resolves to the exact renamed module
    assert t0_all_shadow is t0_ft
    # SiteConfig single-source validation
    cfg = SiteConfig.from_cli("nets", "mix", "2026-11-12", "2026-12-13", "2026-12-23")
    assert cfg.site_models == ("nets",) and cfg.in_nets_block
    with pytest.raises(ValueError, match="t0_blend_from"):
        SiteConfig(t0_blend_from="2026-12-23")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        SiteConfig(t0ft_from="not-a-date")

