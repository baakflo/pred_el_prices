"""fill_calibration_gaps: only real gaps trigger a fill, and only missing values change."""

import numpy as np
import pandas as pd
import pytest

from pred_el_prices import daily_forecast as DF
from pred_el_prices.daily_forecast import RES_TARGETS, fill_calibration_gaps

DELIVERY = pd.Timestamp("2026-11-12", tz="UTC")
RES = list(RES_TARGETS)


def _dataset():
    """Eight days of hourly rows up to the hours that have cleared at the morning run of
    D-1: the last two UTC hours of D-1 (local day D) are absent as rows."""
    idx = pd.date_range(DELIVERY - pd.Timedelta(days=8), DELIVERY - pd.Timedelta(hours=3), freq="1h")
    n = len(idx)
    data = {"price_eur_mwh": np.linspace(80.0, 120.0, n), "load_forecast_mw": np.linspace(5e4, 6e4, n)}
    for k, col in enumerate(RES):
        data[col] = np.linspace(1e3, 2e3, n) * (k + 1)
    return pd.DataFrame(data, index=idx)


def _features(dataset):
    idx = pd.date_range(dataset.index[0].normalize(), DELIVERY + pd.Timedelta(hours=23), freq="1h")
    return pd.DataFrame({"x": 0.0}, index=idx)


@pytest.fixture
def substitutes(monkeypatch):
    def load(features, cache_dir, day):
        return pd.Series(-1.0, index=pd.date_range(day, periods=24, freq="1h", tz="UTC"))

    def parts(features, dataset, cache_dir, day):
        idx = pd.date_range(day, periods=24, freq="1h", tz="UTC")
        return pd.DataFrame({c: -(k + 2.0) for k, c in enumerate(RES)}, index=idx)

    monkeypatch.setattr(DF, "load_surrogate_forecast", load)
    monkeypatch.setattr(DF, "own_res_parts", parts)


def test_a_complete_week_is_left_untouched(substitutes, tmp_path):
    ds = _dataset()
    out = fill_calibration_gaps(ds.copy(), _features(ds), tmp_path, DELIVERY)
    pd.testing.assert_frame_equal(out, ds)


def test_a_load_gap_fills_only_the_missing_hours(substitutes, tmp_path):
    ds = _dataset()
    day = DELIVERY - pd.Timedelta(days=1)
    gap = pd.date_range(day + pd.Timedelta(hours=5), periods=3, freq="1h")
    ds.loc[gap, "load_forecast_mw"] = np.nan
    out = fill_calibration_gaps(ds.copy(), _features(ds), tmp_path, DELIVERY)

    boundary = pd.date_range(day + pd.Timedelta(hours=22), periods=2, freq="1h")
    assert (out.loc[gap, "load_forecast_mw"] == -1.0).all()
    assert (out.loc[boundary, "load_forecast_mw"] == -1.0).all()  # rows added for the gap day
    kept = ds.index.difference(gap)
    pd.testing.assert_series_equal(out.loc[kept, "load_forecast_mw"], ds.loc[kept, "load_forecast_mw"])
    pd.testing.assert_frame_equal(out.loc[ds.index, RES], ds[RES])  # no RES gap: RES untouched


def test_a_res_gap_is_filled_part_by_part(substitutes, tmp_path):
    ds = _dataset()
    day = DELIVERY - pd.Timedelta(days=3)
    gap = pd.date_range(day + pd.Timedelta(hours=10), periods=4, freq="1h")
    ds.loc[gap, RES[2]] = np.nan
    out = fill_calibration_gaps(ds.copy(), _features(ds), tmp_path, DELIVERY)

    assert (out.loc[gap, RES[2]] == -4.0).all()
    pd.testing.assert_frame_equal(out.loc[ds.index, RES[:2]], ds[RES[:2]])
    kept = ds.index.difference(gap)
    pd.testing.assert_series_equal(out.loc[kept, RES[2]], ds.loc[kept, RES[2]])
    pd.testing.assert_series_equal(out["load_forecast_mw"], ds["load_forecast_mw"])


def test_a_day_without_features_is_skipped(substitutes, tmp_path):
    ds = _dataset()
    day = DELIVERY - pd.Timedelta(days=2)
    ds.loc[day + pd.Timedelta(hours=4), "load_forecast_mw"] = np.nan
    feats = _features(ds)
    feats = feats[feats.index.normalize() != day]
    out = fill_calibration_gaps(ds.copy(), feats, tmp_path, DELIVERY)
    pd.testing.assert_frame_equal(out, ds)
