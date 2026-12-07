from datetime import date

import numpy as np

from pred_el_prices.pipeline import dwd


def test_single_level_url() -> None:
    url = dwd.single_level_url(date(2026, 12, 7), 24, "u_10m", 3)
    assert url == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu-eps/p/U_10M/r/"
        "2026-12-07T00%3A00/e/03/s/PT024H00M.grib2"
    )


def test_invariant_url_uses_first_member() -> None:
    url = dwd.invariant_url(date(2026, 12, 7), "clat")
    assert url == (
        "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu-eps/p/CLAT/r/"
        "2026-12-07T00%3A00/e/01/s/PT000H00M.grib2"
    )


def test_archive_run_stacks_members_in_order(tmp_path, monkeypatch) -> None:
    import pandas as pd

    monkeypatch.setattr(dwd, "VARIABLES", ["t_2m"])
    monkeypatch.setattr(dwd, "STEPS", [21])
    monkeypatch.setattr(dwd, "MEMBERS", range(1, 4))
    # the URL itself is the payload, so the fake decoder can tell files apart
    monkeypatch.setattr(dwd, "_download", lambda url: url.encode())

    def fake_decode(raw: bytes) -> np.ndarray:
        url = raw.decode()
        if "/CLAT/" in url:
            return np.array([50.2, 50.8, 40.0])  # last point outside Germany
        if "/CLON/" in url:
            return np.array([10.1, 10.9, 10.0])
        member = int(url.split("/e/")[1][:2])
        return np.array([member, member + 2.0, 99.0])

    monkeypatch.setattr(dwd, "_decode", fake_decode)

    out = dwd.archive_run(date(2026, 12, 7), tmp_path)
    assert out == tmp_path / "icon-eu-eps" / "2026" / "icon-eu-eps_2026120700.parquet"

    df = pd.read_parquet(out)
    # same dtypes as the files archived before the v1 layout
    assert df.value.dtype == df.cell_lat.dtype == df.cell_lon.dtype == np.float32
    assert df.member.tolist() == [0, 1, 2]  # member N -> row N-1
    assert df.value.tolist() == [2.0, 3.0, 4.0]  # cell mean of (N, N+2)
    assert (df.valid_time == pd.Timestamp("2026-12-07 21:00", tz="UTC")).all()


def test_as_degrees_converts_radians() -> None:
    rad = np.array([0.9, -0.5])
    np.testing.assert_allclose(dwd._as_degrees(rad), np.degrees(rad))
    deg = np.array([51.0, 48.5])
    np.testing.assert_allclose(dwd._as_degrees(deg), deg)


def test_aggregate_members_cell_means() -> None:
    # two points in cell (50, 10), one in (48, 8), one outside Germany
    lat = np.array([50.2, 50.8, 48.5, 40.0])
    lon = np.array([10.1, 10.9, 8.2, 10.0])
    fields = np.array(
        [
            [1.0, 3.0, 5.0, 99.0],  # member 0
            [2.0, 4.0, 6.0, 99.0],  # member 1
        ]
    )
    out = dwd.aggregate_members(lat, lon, fields)

    assert len(out) == 4  # 2 cells x 2 members; outside point dropped
    m0_cell_50_10 = out.query("cell_lat == 50 and cell_lon == 10 and member == 0")["value"]
    assert m0_cell_50_10.item() == 2.0  # mean of 1.0 and 3.0
    m1_cell_48_8 = out.query("cell_lat == 48 and cell_lon == 8 and member == 1")["value"]
    assert m1_cell_48_8.item() == 6.0
