from datetime import date

import numpy as np
import pandas as pd

from pred_el_prices.pipeline import dwd_det


def test_single_level_url_icon_d2() -> None:
    url = dwd_det.single_level_url("icon-d2", date(2026, 9, 24), 0, 21, "u_10m")
    assert url == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/U_10M/r/"
        "2026-09-24T00%3A00/s/PT021H00M.grib2"
    )


def test_single_level_url_icon_eu() -> None:
    url = dwd_det.single_level_url("icon-eu", date(2026, 9, 24), 3, 18, "aswdir_s")
    assert url == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/ASWDIR_S/r/"
        "2026-09-24T03%3A00/s/PT018H00M.grib2"
    )


def test_single_level_url_quarter_hour() -> None:
    url = dwd_det.single_level_url("icon-d2", date(2026, 9, 24), 0, 21, "aswdir_s", 45)
    assert url.endswith("/icon-d2/p/ASWDIR_S/r/2026-09-24T00%3A00/s/PT021H45M.grib2")


def test_model_level_url_icon_d2() -> None:
    url = dwd_det.model_level_url("icon-d2", date(2026, 9, 24), 0, 21, "u", 64)
    assert url == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon-d2/p/U/lvt1/150/lv1/64/r/"
        "2026-09-24T00%3A00/s/PT021H00M.grib2"
    )


def test_model_level_url_icon_eu() -> None:
    url = dwd_det.model_level_url("icon-eu", date(2026, 9, 24), 0, 21, "v", 72)
    assert url == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/V/lvt1/150/lv1/72/r/"
        "2026-09-24T00%3A00/s/PT021H00M.grib2"
    )


def test_quarter_hourly_radiation_only_for_d2_and_not_past_last_hour() -> None:
    d2, eu = dwd_det.MODELS["icon-d2"], dwd_det.MODELS["icon-eu"]
    assert dwd_det._lead_minutes(d2, "aswdir_s", 21) == (0, 15, 30, 45)
    assert dwd_det._lead_minutes(d2, "aswdir_s", 48) == (0,)
    assert dwd_det._lead_minutes(d2, "t_2m", 21) == (0,)
    assert dwd_det._lead_minutes(eu, "aswdir_s", 21) == (0,)


def test_aggregate_field_cell_means_and_drops_row() -> None:
    # two points in cell (50, 10), one in (48, 8), one outside the box
    lat = np.array([50.2, 50.8, 48.5, 40.0])
    lon = np.array([10.1, 10.9, 8.2, 10.0])
    values = np.array([1.0, 3.0, 5.0, 99.0])

    df = dwd_det._aggregate_field(lat, lon, values, dwd_det.MODELS["icon-d2"].bbox)

    assert list(df.columns) == ["cell_lat", "cell_lon", "value"]
    assert len(df) == 2  # 2 cells; outside point dropped
    cell_50_10 = df.query("cell_lat == 50 and cell_lon == 10")["value"]
    assert cell_50_10.item() == 2.0  # mean of 1.0 and 3.0


def test_eu_bbox_is_superset_of_germany_bbox() -> None:
    from pred_el_prices.pipeline.dwd import LAT_MAX, LAT_MIN, LON_MAX, LON_MIN

    # A single aggregation pass over the ICON-EU box must reproduce the same
    # Germany cells as the EPS/ICON-D2 box, so the two are not double-defined.
    lat_min, lat_max, lon_min, lon_max = dwd_det.MODELS["icon-eu"].bbox
    assert lat_min <= LAT_MIN and lat_max >= LAT_MAX
    assert lon_min <= LON_MIN and lon_max >= LON_MAX


def test_archive_run_is_idempotent(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(dwd_det, "SINGLE_LEVEL_VARS", ["t_2m"])
    monkeypatch.setattr(dwd_det, "STEPS", {("icon-d2", 0): [21, 22]})
    monkeypatch.setattr(
        dwd_det,
        "MODELS",
        {
            "icon-d2": dwd_det.ModelSpec(
                bbox=(47.0, 56.0, 5.0, 16.0),
                wind_levels={64: 37},
            )
        },
    )
    calls: list[str] = []

    def fake_download_many(urls: list[str]) -> list[bytes]:
        calls.extend(urls)
        return [b""] * len(urls)

    grid = (np.array([50.2, 50.8]), np.array([10.1, 10.9]))
    monkeypatch.setattr(dwd_det, "_read_grid", lambda model, run_date, run_hour: grid)
    monkeypatch.setattr(dwd_det, "_download_many", fake_download_many)
    monkeypatch.setattr(dwd_det, "_decode", lambda raw: np.array([1.0, 3.0]))

    out = dwd_det.archive_run("icon-d2", date(2026, 9, 24), 0, tmp_path)
    assert out == tmp_path / "icon-d2" / "2026" / "icon-d2_2026092400.parquet"

    df = pd.read_parquet(out)
    # t_2m: 2 steps x 1 cell; u/v @ level 64: 2 steps x 2 vars x 1 cell
    assert len(df) == 6
    assert set(df.variable) == {"t_2m", "u", "v"}
    assert df.value.dtype == np.float32

    wind_rows = df[df.variable == "u"]
    assert (wind_rows.level == 64).all()
    assert (wind_rows.height_m == 37).all()
    surface_rows = df[df.variable == "t_2m"]
    assert surface_rows.level.isna().all()
    assert surface_rows.height_m.isna().all()

    n_calls = len(calls)
    out2 = dwd_det.archive_run("icon-d2", date(2026, 9, 24), 0, tmp_path)
    assert out2 == out
    assert len(calls) == n_calls  # second run: already archived, no downloads


def test_quarter_hourly_radiation_keeps_each_quarter_hour(tmp_path, monkeypatch) -> None:
    # ICON-D2 radiation: one file per 15 minutes
    monkeypatch.setattr(dwd_det, "SINGLE_LEVEL_VARS", ["aswdir_s"])
    monkeypatch.setattr(dwd_det, "STEPS", {("icon-d2", 0): [21]})
    monkeypatch.setattr(
        dwd_det,
        "MODELS",
        {
            "icon-d2": dwd_det.ModelSpec(
                bbox=(47.0, 56.0, 5.0, 16.0),
                wind_levels={},
                quarter_hourly_radiation=True,
            )
        },
    )
    grid = (np.array([50.2]), np.array([10.1]))
    monkeypatch.setattr(dwd_det, "_read_grid", lambda model, run_date, run_hour: grid)
    # the URL is the payload; the fake decoder returns the file's minute / 15
    monkeypatch.setattr(dwd_det, "_download_many", lambda urls: [u.encode() for u in urls])
    monkeypatch.setattr(dwd_det, "_decode", lambda raw: np.array([int(raw.decode()[-9:-7]) / 15.0]))

    df = pd.read_parquet(dwd_det.archive_run("icon-d2", date(2026, 9, 25), 0, tmp_path))

    assert len(df) == 4
    expected = pd.date_range("2026-09-25 21:00", periods=4, freq="15min", tz="UTC")
    assert list(df.valid_time) == list(expected)
    assert df.value.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_archive_today_skips_failed_combo_and_continues(tmp_path, monkeypatch) -> None:
    def fake_archive_run(model, run_date, run_hour, archive_dir):
        if model == "icon-eu":
            raise RuntimeError("run not published yet")
        return archive_dir / f"{model}.parquet"

    monkeypatch.setattr(dwd_det, "archive_run", fake_archive_run)

    written = dwd_det.archive_today(tmp_path, date(2026, 9, 24), runs=(0,))

    assert len(written) == 1
    assert written[0].name == "icon-d2.parquet"
