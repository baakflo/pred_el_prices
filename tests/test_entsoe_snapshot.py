from datetime import UTC, datetime

import pandas as pd

from pred_el_prices.pipeline import entsoe_snapshot


def _frame(cols):
    idx = pd.date_range("2026-08-13 22:00", periods=24, freq="h", tz="UTC")
    return pd.DataFrame({c: range(24) for c in cols}, index=idx)


def test_snapshot_writes_once_and_skips_when_unpublished(tmp_path, monkeypatch) -> None:
    now = datetime(2026, 8, 13, 7, 0, tzinfo=UTC)  # Berlin Aug 13 -> delivery Aug 14

    calls = []

    def fake_fetch(client, dataset, start, end):
        calls.append((dataset, start, end))
        return _frame(entsoe_snapshot.EXPECTED_COLUMNS[dataset])

    monkeypatch.setattr(entsoe_snapshot, "fetch", fake_fetch)
    dest = entsoe_snapshot.archive_snapshot(tmp_path, client=None, now=now)

    assert dest == tmp_path / "entsoe-forecasts/2026/entsoe-forecasts_20260814.parquet"
    # delivery day in UTC: Aug 13 22:00 .. Aug 14 22:00 (CEST day)
    assert calls[0][1] == pd.Timestamp("2026-08-13 22:00", tz="UTC")
    assert calls[0][2] == pd.Timestamp("2026-08-14 22:00", tz="UTC")
    df = pd.read_parquet(dest)
    assert "fetched_at" in df.columns
    assert "load_forecast / Forecasted Load" in df.columns
    assert "wind_solar_forecast / Wind Onshore" in df.columns

    assert entsoe_snapshot.archive_snapshot(tmp_path, client=None, now=now) is None  # idempotent

    # unpublished (empty) series -> no file for the next day
    monkeypatch.setattr(
        entsoe_snapshot, "fetch", lambda client, dataset, start, end: pd.DataFrame()
    )
    later = datetime(2026, 8, 14, 7, 0, tzinfo=UTC)
    assert entsoe_snapshot.archive_snapshot(tmp_path, client=None, now=later) is None
    assert not (tmp_path / "entsoe-forecasts/2026/entsoe-forecasts_20260815.parquet").exists()


def test_snapshot_skips_partial_publication(tmp_path, monkeypatch) -> None:
    """2026-11-13: at 18:31 CET only Wind Offshore was out; that file blocked the retries."""
    now = datetime(2026, 8, 13, 17, 0, tzinfo=UTC)
    dest = tmp_path / "entsoe-forecasts/2026/entsoe-forecasts_20260814.parquet"
    full = {d: _frame(c) for d, c in entsoe_snapshot.EXPECTED_COLUMNS.items()}

    def serve(frames):
        monkeypatch.setattr(entsoe_snapshot, "fetch", lambda client, d, s, e: frames[d])

    serve({**full, "wind_solar_forecast": _frame(["Wind Offshore"])})  # missing columns
    assert entsoe_snapshot.archive_snapshot(tmp_path, client=None, now=now) is None
    gappy = _frame(entsoe_snapshot.EXPECTED_COLUMNS["wind_solar_forecast"]).astype(float)
    gappy.iloc[-3:, 0] = float("nan")
    serve({**full, "wind_solar_forecast": gappy})  # trailing NaNs
    assert entsoe_snapshot.archive_snapshot(tmp_path, client=None, now=now) is None
    serve({**full, "load_forecast": full["load_forecast"].iloc[:12]})  # half the day
    assert entsoe_snapshot.archive_snapshot(tmp_path, client=None, now=now) is None
    assert not dest.exists()

    serve(full)  # a later slot sees everything
    assert entsoe_snapshot.archive_snapshot(tmp_path, client=None, now=now) == dest


def test_snapshot_dst_day_spans_25_hours(tmp_path, monkeypatch) -> None:
    """2026-10-25 (CEST -> CET) ends 23:00 UTC; a flat 24 h dropped its last hour."""
    now = datetime(2026, 10, 24, 17, 30, tzinfo=UTC)
    calls = []

    def fake_fetch(client, dataset, start, end):
        calls.append((start, end))
        idx = pd.date_range(start, periods=96, freq="15min")  # 24 h only: an hour short
        cols = entsoe_snapshot.EXPECTED_COLUMNS[dataset]
        return pd.DataFrame({c: 1.0 for c in cols}, index=idx)

    monkeypatch.setattr(entsoe_snapshot, "fetch", fake_fetch)
    assert entsoe_snapshot.archive_snapshot(tmp_path, client=None, now=now) is None
    assert calls[0] == (
        pd.Timestamp("2026-10-24 22:00", tz="UTC"),
        pd.Timestamp("2026-10-25 23:00", tz="UTC"),
    )
