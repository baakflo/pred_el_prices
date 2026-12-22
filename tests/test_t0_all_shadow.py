"""Fine-tuned t0: the 11 rows as trained (no fuel prices), fail-soft step, opt-in wiring
(fake model)."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pred_el_prices import daily_forecast
from pred_el_prices.features.dataset import NEIGHBOUR_ZONES
from pred_el_prices.pipeline import cache
from pred_el_prices.production import site, t0_shadow
from pred_el_prices.production import t0_all_shadow as T
from pred_el_prices.production.mix import QH_DEV
from pred_el_prices.production.t0_shadow import Q_NAMES, RES_COLS
from test_t0_shadow import TSO_POST_GATE, FakeT0, _dataset, _day, _Tensor

NB_COLS = [f"load_{z.lower()}_mw" for z in NEIGHBOUR_ZONES]
T0_ORIGIN = t0_shadow.origin_of


def _dataset_all(delivery):
    """_dataset plus the RES parts 100 / 110 / 120 and 9 neighbour loads of 10 MW; the
    neighbours' local D+1 hours are not published at the gate (sentinel)."""
    ds = _dataset(delivery)
    gate_hidden = ds[RES_COLS[0]] == TSO_POST_GATE
    for k, c in enumerate(RES_COLS):
        ds[c] = np.where(gate_hidden, TSO_POST_GATE, 100.0 + 10 * k)
    next_day = (delivery + pd.Timedelta(days=1)).date()
    local_next = ds.index.tz_convert("Europe/Berlin").date == next_day
    for c in NB_COLS:
        ds[c] = np.where(local_next, TSO_POST_GATE, 10.0)
    return ds


def _parts(day, values=(20.0, 30.0, 40.0)):
    return pd.DataFrame({c: _day(day, v) for c, v in zip(RES_COLS, values, strict=True)})


@pytest.mark.parametrize("day", ["2026-07-15", "2026-01-15"])  # CEST (origin 22Z), CET (23Z)
def test_rows_follow_the_training_rules(day):
    delivery = pd.Timestamp(day, tz="UTC")
    ds = _dataset_all(delivery)
    prev = _parts(delivery - pd.Timedelta(days=1), (7.0, 8.0, 9.0))
    _, cov, _, keep = T.build_inputs(
        delivery, pd.Series(50.0, index=ds.index), ds, _day(delivery, 2000.0),
        _parts(delivery), prev, context=48,
    )  # fmt: skip
    assert T.ROWS == ["rl", "hol", "load", "wind_on", "wind_off", "solar",
                      "sat", "sun", "mon", "bridge", "nb_sum"]  # fmt: skip
    assert cov.shape == (11, 48 + t0_shadow.HORIZON) and keep.sum() == 24
    assert (np.abs(cov) < 1e6).all()  # no post-gate value in any row
    r = dict(zip(T.ROWS, cov, strict=True))
    lead = int((~keep[: np.argmax(keep)]).sum())
    # rl: context TSO load - TSO RES; horizon the run's load - own RES (D-1's own RES lead)
    np.testing.assert_allclose(r["rl"][:48], 1000.0 - 330.0)
    np.testing.assert_allclose(r["rl"][48:][keep], 2000.0 - 90.0)
    np.testing.assert_allclose(r["rl"][48:][:lead], 1000.0 - 24.0)
    np.testing.assert_allclose(r["load"][48:][keep], 2000.0)
    # RES parts: context TSO per part, horizon own per part
    for name, tso, own, own_prev in [("wind_on", 100, 20, 7), ("wind_off", 110, 30, 8),
                                     ("solar", 120, 40, 9)]:  # fmt: skip
        np.testing.assert_allclose(r[name][:48], tso)
        np.testing.assert_allclose(r[name][48:][keep], own)
        np.testing.assert_allclose(r[name][48:][:lead], own_prev)
    # neighbour sum: context 90, local D+1 hours from 24 h earlier (never the sentinel)
    np.testing.assert_allclose(r["nb_sum"], 90.0)
    # calendar of the delivery day's Berlin-local hours
    dow = delivery.dayofweek
    assert r["sat"][48:][keep].max() == float(dow == 5)
    assert r["mon"][48:][keep].max() == float(dow == 0)


@pytest.mark.parametrize("day", ["2026-07-15", "2026-01-15"])
def test_horizon_reads_day_d_from_the_cache_when_the_dataset_ends_at_the_origin(day):
    # the morning run: D has not cleared, so `dataset` (price hours only) stops at the
    # origin; D's neighbour and DE load forecasts are in the cache (training saw them)
    delivery = pd.Timestamp(day, tz="UTC")
    ds = _dataset_all(delivery)
    ds = ds[ds.index < T0_ORIGIN(delivery)]
    local_d = pd.date_range(delivery - pd.Timedelta(hours=2), periods=28, freq="1h")
    local_d = local_d[local_d.tz_convert("Europe/Berlin").date == delivery.date()]
    gate = {"load": pd.Series(3000.0, local_d), "nb": pd.Series(50.0, local_d)}
    prev = _parts(delivery - pd.Timedelta(days=1), (7.0, 8.0, 9.0))
    args = (delivery, pd.Series(50.0, index=ds.index), ds, _day(delivery, 2000.0),
            _parts(delivery), prev)  # fmt: skip
    _, cov, _, keep = T.build_inputs(*args, context=48, gate=gate)
    r = dict(zip(T.ROWS, cov, strict=True))
    lead = int((~keep[: np.argmax(keep)]).sum())
    np.testing.assert_allclose(r["nb_sum"][:48], 90.0)  # context: the dataset's
    np.testing.assert_allclose(r["nb_sum"][48:], 50.0)  # local D (+1 from 24 h earlier)
    np.testing.assert_allclose(r["load"][48:][:lead], 3000.0)
    np.testing.assert_allclose(r["rl"][48:][:lead], 3000.0 - 24.0)
    np.testing.assert_allclose(r["load"][48:][keep], 2000.0)
    # without the cache the horizon would quietly fall back to D-1's forecast
    _, cov, _, _ = T.build_inputs(*args, context=48)
    np.testing.assert_allclose(cov[T.ROWS.index("nb_sum")][48:], 90.0)


def test_bridge_day_and_weekday_flags():
    # Ascension 2026-05-14 (Thu): Fri 05-15 is a bridge day; Mon 05-18 is not
    idx = pd.date_range("2026-05-14", "2026-05-19", freq="1h", tz="Europe/Berlin").tz_convert("UTC")
    cal = T.calendar_flags(idx)
    local = idx.tz_convert("Europe/Berlin")
    by_day = cal.groupby(local.date).max()
    assert by_day.loc[pd.Timestamp("2026-05-15").date(), "bridge"] == 1.0
    assert by_day["bridge"].sum() == 1.0
    assert by_day.loc[pd.Timestamp("2026-05-16").date(), "sat"] == 1.0
    assert by_day.loc[pd.Timestamp("2026-05-18").date(), "mon"] == 1.0


def test_missing_neighbour_horizon_raises():
    delivery = pd.Timestamp("2026-07-15", tz="UTC")
    ds = _dataset_all(delivery)
    ds.loc[ds.index.normalize() >= delivery - pd.Timedelta(days=3), NB_COLS[0]] = np.nan
    with pytest.raises(RuntimeError, match="nb_sum"):
        T.build_inputs(
            delivery, pd.Series(50.0, index=ds.index), ds, _day(delivery, 2000.0),
            _parts(delivery), None, context=48,
        )  # fmt: skip


def _step(tmp_path, monkeypatch, model, evening=False):
    delivery = pd.Timestamp("2026-07-15", tz="UTC")
    monkeypatch.setattr(T, "own_res_parts", lambda f, d, c, day: _parts(day))
    monkeypatch.setattr(t0_shadow, "CONTEXT", 48)
    monkeypatch.setattr(T.build_inputs, "__defaults__", (48, None, None))
    ds = _dataset_all(delivery)
    return T.t0_all_step(
        tmp_path, tmp_path / "cache", ds, pd.DataFrame(), delivery, pd.Series(50.0, index=ds.index),
        _day(delivery, 2000.0), _parts(delivery), "2026-07-14T09:20:00+00:00", "00Z", False,
        model=model, evening=evening,
    )  # fmt: skip


def test_step_logs_24_hours_with_checkpoint_name(tmp_path, monkeypatch, capsys):
    fake = FakeT0()
    rows = _step(tmp_path, monkeypatch, (fake, "t0_all_seed2"))
    assert rows is not None and len(rows) == 24
    assert fake.calls[0][1].shape == (1, 11, 48 + 26)
    assert T.LOG_DIR == "t0_nofuel_log"
    log = pd.read_parquet(tmp_path / T.LOG_DIR / "2026-07.parquet")
    assert len(log) == 24 and (log["checkpoint"] == "t0_all_seed2").all()
    assert list(log.columns) == ["generated_utc", "weather_vintage", "load_surrogate",
                                 "checkpoint", "evening", "neighbour_surrogate", *Q_NAMES,
                                 "median", *QH_DEV,
                                 "own_wind_on_mw", "own_wind_off_mw", "own_solar_mw"]  # fmt: skip
    own = _parts(pd.Timestamp("2026-07-15", tz="UTC"))
    for row, col in T.PARTS.items():
        np.testing.assert_allclose(
            log[f"own_{row}_mw"].to_numpy(), own[col].reindex(log.index).to_numpy()
        )
    assert not log["evening"].any() and not log["neighbour_surrogate"].any()
    assert log[QH_DEV].isna().all().all()  # an empty cache: no 15-min shape
    assert "t0-ft: 2026-07-15 logged" in capsys.readouterr().out
    assert T.logged(tmp_path, pd.Timestamp("2026-07-15", tz="UTC"))
    assert not T.logged(tmp_path, pd.Timestamp("2026-07-16", tz="UTC"))


def test_shadow_weights_log_next_to_the_live_rows(tmp_path, monkeypatch, capsys):
    ckpt = tmp_path / "soup.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.setattr(
        T, "SHADOWS", {"soup_log": (ckpt, "abc"), "gone_log": (tmp_path / "no.pt", "x")}
    )
    seen = []
    monkeypatch.setattr(T, "load_model", lambda p, sha: seen.append((p, sha)) or (FakeT0(), "soup"))
    rows = _step(tmp_path, monkeypatch, (FakeT0(), "live"))
    assert seen == [(ckpt, "abc")] and not (tmp_path / "gone_log").exists()
    log = pd.read_parquet(tmp_path / "soup_log" / "2026-07.parquet")
    assert list(log.columns) == [*T.RUN_COLS, *Q_NAMES, "median"]
    assert len(log) == 24 and (log["checkpoint"] == "soup").all()
    assert list(log["generated_utc"]) == list(rows["generated_utc"]) and not log["evening"].any()
    assert (pd.read_parquet(tmp_path / T.LOG_DIR / "2026-07.parquet")["checkpoint"] == "live").all()
    assert "t0-ft shadow soup: logged" in capsys.readouterr().out


def test_a_failing_shadow_costs_the_live_rows_nothing(tmp_path, monkeypatch, capsys):
    ckpt = tmp_path / "soup.pt"
    ckpt.write_bytes(b"x")
    monkeypatch.setattr(T, "SHADOWS", {"soup_log": (ckpt, "abc")})

    def boom(p, sha):
        raise RuntimeError("checkpoint sha256 mismatch")

    monkeypatch.setattr(T, "load_model", boom)
    rows = _step(tmp_path, monkeypatch, (FakeT0(), "live"))
    assert rows is not None and T.logged(tmp_path, pd.Timestamp("2026-07-15", tz="UTC"))
    assert not (tmp_path / "soup_log").exists()
    assert "::warning::t0-ft shadow soup_log failed" in capsys.readouterr().out


def test_an_evening_run_is_not_a_standing_morning_forecast(tmp_path, monkeypatch):
    pytest.importorskip("torch")  # production.nets loads the network code
    from pred_el_prices.production import nets

    monkeypatch.setattr(nets, "neighbour_load_surrogate", lambda f, c, d: _day(d, 77.0))
    _step(tmp_path, monkeypatch, (FakeT0(), "x"), evening=True)
    assert not T.logged(tmp_path, pd.Timestamp("2026-07-15", tz="UTC"))
    assert not T.logged(tmp_path / "nothing", pd.Timestamp("2026-07-15", tz="UTC"))


class _Const:
    """A fake model returning one value at every level (NaN: a broken forecast)."""

    def __init__(self, v):
        self.v = v

    def predict(self, ctx, horizon, quantile_levels, future_covariates):
        q = np.full((1, horizon, len(quantile_levels)), self.v, dtype=np.float32)
        return SimpleNamespace(quantiles=_Tensor(q))


def test_step_never_raises_and_skips_without_weights(tmp_path, monkeypatch, capsys):
    class Broken:
        def predict(self, *a, **k):
            raise RuntimeError("out of memory")

    assert _step(tmp_path, monkeypatch, (Broken(), "x")) is None
    assert "::warning::t0-ft step failed" in capsys.readouterr().out
    assert not (tmp_path / T.LOG_DIR).exists()
    assert T.t0_all_step(tmp_path, tmp_path, None, None, None, None, None, None, "x", "00Z",
                         False, checkpoint=tmp_path / "absent.pt") is None  # fmt: skip
    assert "no checkpoint" in capsys.readouterr().out


def test_step_refuses_a_non_finite_forecast(tmp_path, monkeypatch, capsys):
    assert _step(tmp_path, monkeypatch, (_Const(float("nan")), "x")) is None
    assert "not finite" in capsys.readouterr().out
    assert not (tmp_path / T.LOG_DIR).exists()


def _shape_stub(monkeypatch, shape):
    """nets.quarter_shape replaced by `shape(*args)`; QHInputs not read from the cache.
    Returns the list of the calls' arguments."""
    pytest.importorskip("torch")  # production.nets loads the network code
    from pred_el_prices.production import nets

    seen = []
    monkeypatch.setattr(nets.QHInputs, "from_cache", classmethod(lambda cls, c: "QH"))
    monkeypatch.setattr(nets, "quarter_shape", lambda *a: seen.append(a) or shape(*a))
    return seen


@pytest.mark.parametrize("evening", [False, True])
def test_step_logs_the_15_min_shape_of_its_own_median(tmp_path, monkeypatch, evening):
    delivery = pd.Timestamp("2026-07-15", tz="UTC")
    quarters = pd.date_range(delivery, periods=96, freq="15min")
    dev = np.tile([-3.0, -1.0, 1.0, 3.0], 24) * np.repeat(np.arange(1.0, 25.0), 4)
    seen = _shape_stub(monkeypatch, lambda *a: pd.Series(dev, index=quarters))
    if evening:
        from pred_el_prices.production import nets

        monkeypatch.setattr(nets, "neighbour_load_surrogate", lambda f, c, d: _day(d, 77.0))
    # the model's past raw medians: seed and log (the log wins), the day's own after them
    past = pd.date_range(delivery - pd.Timedelta(days=3), periods=72, freq="1h")
    seed = pd.DataFrame(1.0, index=past, columns=Q_NAMES)
    seed.to_parquet(tmp_path / site.T0FT_SEED_NAME)
    site._write_partitions(tmp_path / T.LOG_DIR, (seed.iloc[-24:] + 1).assign(generated_utc="g"))
    rows = _step(tmp_path, monkeypatch, (FakeT0(), "x"), evening=evening)
    q50, d, parts, p_hist, qh, load_hourly = seen[0]
    assert d == delivery and qh == "QH" and (q50 == 50.0).all() and len(parts) == 24
    assert (p_hist[past[:48]] == 1.0).all() and (p_hist[past[48:]] == 2.0).all()
    # the evening edition (as a surrogate morning run) shapes on the DE load surrogate
    assert (load_hourly == 2000.0).all() if evening else load_hourly is None
    log = pd.read_parquet(tmp_path / T.LOG_DIR / "2026-07.parquet").loc[rows.index]
    assert (log[QH_DEV].dtypes == "float32").all()
    np.testing.assert_allclose(log[QH_DEV].to_numpy(), dev.reshape(24, 4))


def test_the_shape_step_fails_soft_on_its_own(tmp_path, monkeypatch, capsys):
    def broken(*a):
        raise ValueError("no prices")

    _shape_stub(monkeypatch, broken)
    rows = _step(tmp_path, monkeypatch, (FakeT0(), "x"))
    assert rows is not None and len(rows) == 24 and rows[QH_DEV].isna().all().all()
    out = capsys.readouterr().out
    assert "15-min shape failed (ValueError: no prices)" in out and "logged" in out
    _shape_stub(monkeypatch, lambda *a: None)
    rows = _step(tmp_path, monkeypatch, (FakeT0(), "x"))
    assert rows is not None and rows[QH_DEV].isna().all().all()
    assert "quarters repeat the hour" in capsys.readouterr().out
    assert T.logged(tmp_path, pd.Timestamp("2026-07-15", tz="UTC"))


def test_load_model_refuses_other_files_rows_and_bases(tmp_path):
    torch = pytest.importorskip("torch")
    p = tmp_path / "t0_nofuel.pt"
    torch.save({"state": {}, "rows": T.ROWS, "model_revision": t0_shadow.MODEL_REVISION}, p)
    with pytest.raises(RuntimeError, match="checkpoint sha256"):
        T.load_model(p)  # the pinned production file only
    old = ["rl", "hol", "load", "wind_on", "wind_off", "solar", "ttf", "eua",
           "sat", "sun", "mon", "bridge", "nb_sum"]  # fmt: skip
    torch.save({"state": {}, "rows": old, "model_revision": t0_shadow.MODEL_REVISION}, p)
    with pytest.raises(RuntimeError, match="checkpoint rows"):
        T.load_model(p, sha256=T.sha256_of(p))
    torch.save({"state": {}, "rows": T.ROWS, "model_revision": "abc"}, p)
    with pytest.raises(RuntimeError, match="checkpoint base"):
        T.load_model(p, sha256=None)


def test_export_writes_the_production_format(tmp_path):
    torch = pytest.importorskip("torch")
    src, dst = tmp_path / "best.pt", tmp_path / "out" / "t0_nofuel.pt"
    meta = {"rows_resolved": T.ROWS, "step": 2200, "seed": 7, "context": 8192,
            "cutoffs": {"val_start": "2025-04-01 00:00:00+00:00",
                        "val_end": "2025-09-30 23:00:00+00:00"}}  # fmt: skip
    torch.save({"mode": "full", "meta": meta, "state": {"w": torch.ones(2)}}, src)
    info = T.export_checkpoint(src, dst, "run")
    ck = torch.load(dst, weights_only=True)
    assert ck["rows"] == T.ROWS and ck["model_revision"] == t0_shadow.MODEL_REVISION
    assert ck["name"] == "run" and ck["trained_through"] == "2025-03-31"
    assert info["validated_through"] == "2025-09-30"
    assert torch.equal(ck["state"]["w"], torch.ones(2))
    torch.save({"mode": "lora", "meta": meta, "state": {}}, src)
    with pytest.raises(RuntimeError, match="full fine-tune"):
        T.export_checkpoint(src, dst, "run")
    torch.save({"mode": "full", "meta": {**meta, "rows_resolved": ["rl"]}, "state": {}}, src)
    with pytest.raises(RuntimeError, match="rows"):
        T.export_checkpoint(src, dst, "run")


def test_evening_load_rows_come_from_the_substitutes():
    # the evening edition: no TSO forecast of local D (DE or neighbours) may enter, even
    # where a later cache holds one; DE = the surrogate (load_d), neighbours = nb_sub
    delivery = pd.Timestamp("2026-01-15", tz="UTC")
    ds = _dataset_all(delivery)
    gate = {"load": pd.Series(3000.0, ds.index), "nb": pd.Series(50.0, ds.index)}
    prev = _parts(delivery - pd.Timedelta(days=1), (7.0, 8.0, 9.0))
    _, cov, _, keep = T.build_inputs(
        delivery, pd.Series(50.0, index=ds.index), ds, _day(delivery, 2000.0),
        _parts(delivery), prev, context=48, gate=gate, nb_sub=_day(delivery, 77.0),
    )  # fmt: skip
    r = dict(zip(T.ROWS, cov, strict=True))
    np.testing.assert_allclose(r["load"][48:], 2000.0)  # all horizon hours, D-1's too
    np.testing.assert_allclose(r["nb_sum"][48:], 77.0)
    np.testing.assert_allclose(r["nb_sum"][:48], 90.0)  # the context stays the dataset's
    np.testing.assert_allclose(r["rl"][48:][keep], 2000.0 - 90.0)


def test_evening_step_flags_its_substitutes(tmp_path, monkeypatch):
    pytest.importorskip("torch")  # production.nets loads the network code
    from pred_el_prices.production import nets

    seen = []
    monkeypatch.setattr(
        nets, "neighbour_load_surrogate",
        lambda f, c, d: seen.append(d) or _day(d, 77.0),
    )  # fmt: skip
    rows = _step(tmp_path, monkeypatch, (FakeT0(), "t0_all_seed2"), evening=True)
    assert rows is not None and len(seen) == 1
    assert rows["evening"].all() and rows["neighbour_surrogate"].all()
    assert rows["load_surrogate"].all()


def _run_daily_stubs(tmp_path, monkeypatch):
    """run_daily on stubbed inputs for 2026-07-15; t0_all_step and write_site_json record
    their calls (t0_all_step returns the sentinel "T0ALL") into the returned list."""
    delivery = pd.Timestamp("2026-07-15", tz="UTC")
    hours = pd.date_range(delivery, periods=24, freq="1h")
    features = pd.DataFrame({"run_date": pd.Timestamp("2026-07-14")}, index=hours)
    cache.upsert(
        tmp_path / "cache", "entsoe/load_forecast", pd.DataFrame({"Forecasted Load": 1.0}, hours)
    )
    empty = pd.DataFrame({"price_eur_mwh": []}, index=pd.DatetimeIndex([], tz="UTC"))
    monkeypatch.setattr(daily_forecast, "update_features", lambda *a: features)
    monkeypatch.setattr(daily_forecast, "build_dataset", lambda c: (empty, None))
    monkeypatch.setattr(daily_forecast, "site_prices", lambda c: pd.Series(dtype=float))
    monkeypatch.setattr(daily_forecast, "quarter_prices", lambda c, shown=False: pd.Series(dtype=float))
    monkeypatch.setattr(
        daily_forecast, "own_res_parts", lambda *a: pd.DataFrame({c: 1.0 for c in RES_COLS}, hours)
    )
    monkeypatch.setattr(
        daily_forecast, "lear_forecast", lambda *a: pd.Series(1.0, hours, name="forecast")
    )
    calls = []
    monkeypatch.setattr(
        daily_forecast, "write_site_json", lambda *a, **k: calls.append(("site", a, k))
    )
    monkeypatch.setattr(T, "t0_all_step", lambda *a, **k: calls.append(("t0_all", a, k)) or "T0ALL")
    return calls


@pytest.mark.parametrize("ckpt", [None, "models/t0_all.pt"])
def test_run_daily_runs_t0_all_only_with_weights(tmp_path, monkeypatch, ckpt):
    delivery = pd.Timestamp("2026-07-15", tz="UTC")
    calls = _run_daily_stubs(tmp_path, monkeypatch)
    monkeypatch.setattr(t0_shadow, "t0_step", lambda *a: None)
    monkeypatch.delitem(sys.modules, "t0", raising=False)

    daily_forecast.run_daily(
        tmp_path / "cache", tmp_path, tmp_path / "features.parquet", tmp_path / "site",
        delivery_day="2026-07-15", skip_fetch=True, t0_shadow=True,
        t0_all_checkpoint=None if ckpt is None else tmp_path / ckpt,
    )  # fmt: skip

    assert "t0" not in sys.modules
    t0_all = [c for c in calls if c[0] == "t0_all"]
    assert len(t0_all) == int(ckpt is not None)
    if ckpt:
        assert t0_all[0][2]["checkpoint"] == tmp_path / ckpt and t0_all[0][1][4] == delivery
        assert t0_all[0][2]["evening"] is False
