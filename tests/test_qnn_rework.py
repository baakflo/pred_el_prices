"""Model-rework options of qnn-de (docs/research/07-model-rework.md): offline, synthetic data."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from pred_el_prices.experiments import qnn_de
from pred_el_prices.models.qnn import (
    QUANTILES,
    DistMLP,
    QNNConfig,
    QuantileMLP,
    TightPath,
    fit,
    pinball_loss,
)


def _days(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC")
    prices = 50 + rng.normal(0, 10, (n, 24))
    exog = rng.normal(40000, 3000, (n, 24, 3))
    fuels = np.column_stack([30 + rng.normal(0, 1, n), 70 + rng.normal(0, 1, n)])
    return prices, exog, fuels, days


def _dataset(n_days: int, fuels: bool = True, seed: int = 0) -> pd.DataFrame:
    """Hourly frame with the columns the harness reads (UTC)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=24 * n_days, freq="1h", tz="UTC")
    n = len(idx)
    ds = pd.DataFrame(index=idx)
    ds[qnn_de.PRICE_COL] = 50 + rng.normal(0, 10, n)
    ds["load_forecast_mw"] = 50000 + rng.normal(0, 4000, n)
    for c in qnn_de.RES_COLS:
        ds[c] = 5000 + rng.normal(0, 1000, n)
    for c in qnn_de.NEIGHBOUR_COLS:
        ds[c] = 8000 + rng.normal(0, 800, n)
        ds[c.replace("rl_", "load_")] = 10000 + rng.normal(0, 800, n)
    if fuels:
        ds["ttf_gas_eur_mwh"] = 30 + rng.normal(0, 1, n)
        ds["eua_proxy_usd"] = 70 + rng.normal(0, 1, n)
    return ds


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


class TestBackwardCompatible:
    def test_design_is_unchanged(self):
        # hashes captured on the code before the rework options were added
        x, y, _ = qnn_de.design(*_days(120, seed=2))
        assert (_sha(x), _sha(y)) == ("5f060d31dc15d1c1", "57a2fe98c8e640be")

    @pytest.mark.parametrize("head", ["quantile", "jsu"])
    def test_no_path_parameters_unless_switched_on(self, head):
        cfg = QNNConfig(hidden=[8], head=head)
        model = QuantileMLP(5, [8], 0.0) if head == "quantile" else DistMLP(5, [8], 0.0, "jsu")
        want = {"body.0.weight", "body.0.bias", "head.weight", "head.bias"}
        assert set(model.state_dict()) == want
        x, y, _ = qnn_de.design(*_days(40))
        net = fit(x, y, 7, QNNConfig(**{**vars(cfg), "max_epochs": 1}), 0)
        assert set(net.state) == want

    def test_fuel_scale_flag_maps_to_scale(self):
        assert qnn_de._scale_mode(None, None) == "none"
        assert qnn_de._scale_mode(None, True) == "fuel"
        assert qnn_de._scale_mode(None, False) == "none"
        assert qnn_de._scale_mode("level28", False) == "level28"
        assert qnn_de._scale_mode("fuel", True) == "fuel"
        with pytest.raises(ValueError):
            qnn_de._scale_mode("level28", True)
        with pytest.raises(ValueError):
            qnn_de._scale_mode("fuel", False)


class TestLevelScale:
    def test_median_of_daily_means_over_d_minus_n_minus_1_to_d_minus_2(self):
        prices, *_ = _days(60)
        got = qnn_de.level_scale(prices, 28)
        daily = prices.mean(axis=1)
        d = 45
        assert got[d] == max(20.0, np.median(daily[d - 29 : d - 1]))

    def test_warm_up_uses_the_days_that_exist(self):
        prices = np.repeat(np.arange(1.0, 11.0)[:, None] * 30, 24, axis=1)  # daily means 30..300
        got = qnn_de.level_scale(prices, 7)
        assert got[0] == got[1] == got[2] == 30.0
        assert got[3] == 45.0  # days 0, 1
        assert got[9] == np.median([60.0, 90, 120, 150, 180, 210, 240])  # days 1..7

    def test_floor_at_20(self):
        prices = np.full((40, 24), -5.0)
        assert (qnn_de.level_scale(prices, 28) == 20.0).all()

    @pytest.mark.parametrize("n", [7, 28])
    def test_prices_from_d_minus_1_on_never_move_the_scale_of_d(self, n):
        prices, *_ = _days(80)
        base = qnn_de.level_scale(prices, n)
        for d in (2, 10, 40, 79):
            bumped = prices.copy()
            bumped[d - 1 :] *= 7.0
            assert qnn_de.level_scale(bumped, n)[d] == base[d]

    def test_level_scaled_row_ignores_the_auctioned_hours_and_later(self):
        prices, exog, fuels, days = _days(60)

        def row(p):
            s = qnn_de.level_scale(p, 28)
            return qnn_de.design(p / s[:, None], exog, fuels[:, :0], days)[0][40 - 7]

        bumped = prices.copy()
        bumped[40:] *= 5.0
        bumped[39, 22:] += 1000.0
        np.testing.assert_array_equal(row(prices), row(bumped))

    def test_backtest_scales_back_with_the_target_days_level(self, monkeypatch):
        prices, exog, fuels, days = _days(80)
        hours = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(24)])
        monkeypatch.setattr(qnn_de, "load_days", lambda *a: (prices, exog, fuels, days, hours))
        seen = {}

        def fake_fit(x_train, y_train, x_pred, n_unscaled, config, seed):
            seen["y"] = y_train
            return np.broadcast_to(np.linspace(1, 2, 99), (len(x_pred), 24, 99)).copy()

        monkeypatch.setattr(qnn_de, "fit_predict", fake_fit)
        qdf = qnn_de.backtest(
            "unused", "2024-01-01", [], QNNConfig(), "2024-03-01", None, "4weeks",
            None, None, 1, 1, verbose=0, scale="level28", fuel_inputs=False,
        )  # fmt: skip
        lvl = pd.Series(qnn_de.level_scale(prices, 28), index=days)
        day = qdf.index[0].normalize()
        np.testing.assert_allclose(qdf.loc[qdf.index[0], "q01"], lvl[day])
        np.testing.assert_allclose(qdf.loc[qdf.index[0], "q99"], 2 * lvl[day])
        # training targets are prices in units of their own day's level
        np.testing.assert_allclose(seen["y"][0], prices[7] / lvl.iloc[7])


class TestFuelFree:
    def test_no_fuel_columns_needed(self):
        ds = _dataset(40, fuels=False)
        prices, exog, fuels, days, _ = qnn_de.days_from_frame(
            ds, "2023-01-01", [], neighbours="load", fuels=False
        )
        assert fuels.shape == (len(days), 0) and len(days) == 40
        x, _, _ = qnn_de.design(prices, exog, fuels, days)
        x_fuel, _, _ = qnn_de.design(*qnn_de.days_from_frame(_dataset(40), "2023-01-01", [])[:4])
        assert x.shape[1] == x_fuel.shape[1] - 2
        # the dummies stay last
        np.testing.assert_array_equal(x[:, -7:], x_fuel[:, -7:])

    def test_fuel_nans_do_not_drop_days_when_fuels_are_off(self):
        ds = _dataset(40)
        ds.loc[ds.index[: 24 * 20], "ttf_gas_eur_mwh"] = np.nan  # TTF starts late
        assert len(qnn_de.days_from_frame(ds, "2023-01-01", [])[3]) == 20
        assert len(qnn_de.days_from_frame(ds, "2023-01-01", [], fuels=False)[3]) == 40

    def test_backtest_runs_on_a_dataset_without_fuels(self, monkeypatch, tmp_path):
        path = tmp_path / "hourly.parquet"
        _dataset(120, fuels=False).to_parquet(path)
        seen = {}

        def spy(x_train, y_train, x_pred, n_unscaled, config, seed):
            seen["cols"] = x_train.shape[1]
            return np.zeros((len(x_pred), 24, 99))

        monkeypatch.setattr(qnn_de, "fit_predict", spy)
        qdf = qnn_de.backtest(
            str(path), "2023-01-01", [], QNNConfig(), "2023-04-01", None, "4weeks",
            None, None, 1, 1, verbose=0, neighbours="load", scale="level7", fuel_inputs=False,
        )  # fmt: skip
        assert len(qdf) > 0
        # 4 price lags (24+22+24+24) + 3 exog x (24+22+24) + 7 dummies
        assert seen["cols"] == 94 + 3 * 70 + 7

    def test_fuel_scale_still_needs_fuels(self, tmp_path):
        path = tmp_path / "hourly.parquet"
        _dataset(60, fuels=False).to_parquet(path)
        with pytest.raises(KeyError):
            qnn_de.backtest(
                str(path), "2023-01-01", [], QNNConfig(), "2023-02-15", None, "4weeks",
                None, None, 1, 1, verbose=0, scale="fuel", fuel_inputs=False,
            )  # fmt: skip

    def test_neighbours_reach_load_days(self, monkeypatch):
        prices, exog, fuels, days = _days(80)
        hours = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in days for h in range(24)])
        seen = []

        def fake_load(*a):
            seen.append(a)
            return prices, exog, fuels, days, hours

        monkeypatch.setattr(qnn_de, "load_days", fake_load)
        monkeypatch.setattr(
            qnn_de, "fit_predict", lambda xt, yt, xp, *a: np.zeros((len(xp), 24, 99))
        )
        kw = {"verbose": 0}
        args = ("unused", "2024-01-01", [], QNNConfig(), "2024-03-01", None, "4weeks", None, None)
        qnn_de.backtest(*args, 1, 1, **kw)
        qnn_de.backtest(*args, 1, 1, neighbours="load", **kw)
        assert seen[0][3] == "rl" and seen[1][3] == "load"


def _brute(values: np.ndarray, n_days: int, d: int):
    """pct and z of day d's hours by direct computation (24 values per day, no gaps)."""
    window = values[max(0, (d - n_days) * 24) : d * 24 - 2]  # without D-1's UTC 22-23
    x = values[d * 24 : (d + 1) * 24]
    med, q99 = np.quantile(window, [0.5, 0.99])
    return (window[None, :] <= x[:, None]).mean(axis=1), (x - med) / (q99 - med)


class TestTightness:
    def _series(self, n_days=420, seed=0):
        rng = np.random.default_rng(seed)
        idx = pd.date_range("2023-01-01", periods=24 * n_days, freq="1h", tz="UTC")
        return pd.Series(rng.normal(40000, 5000, len(idx)), index=idx)

    def test_matches_a_direct_computation(self):
        s = self._series()
        got = qnn_de.trailing_tightness(s)
        for d in (30, 200, 365, 419):
            pct, z = _brute(s.to_numpy(), 365, d)
            np.testing.assert_allclose(got["pct"].iloc[d * 24 : (d + 1) * 24], pct)
            np.testing.assert_allclose(got["z"].iloc[d * 24 : (d + 1) * 24], z)

    def test_short_history_is_nan_and_above_max_is_one(self):
        s = self._series(60)
        s.iloc[40 * 24 + 5] = 1e6
        got = qnn_de.trailing_tightness(s)
        assert got["pct"].iloc[: 28 * 24].isna().all()
        assert got["pct"].iloc[28 * 24 :].notna().all()
        assert got["pct"].iloc[40 * 24 + 5] == 1.0
        assert got["z"].iloc[40 * 24 + 5] > 50  # z is not capped
        assert ((got["pct"].dropna() >= 0) & (got["pct"].dropna() <= 1)).all()

    def test_later_days_and_other_hours_of_the_day_do_not_leak(self):
        s = self._series()
        base = qnn_de.trailing_tightness(s)
        d, h = 380, 17
        start = s.index[d * 24]
        later = s.copy()
        later[later.index >= start + pd.Timedelta(days=1)] *= 3.0
        same_day = s.copy()
        others = (same_day.index.normalize() == start) & (same_day.index.hour != h)
        same_day[others] *= 3.0
        hour = start + pd.Timedelta(hours=h)
        day_d = slice(start, start + pd.Timedelta(hours=23))
        pd.testing.assert_frame_equal(qnn_de.trailing_tightness(later).loc[day_d], base.loc[day_d])
        pd.testing.assert_series_equal(
            qnn_de.trailing_tightness(same_day).loc[hour], base.loc[hour]
        )
        # D-1's UTC 22-23 are local day D (wind/solar published after the gate)
        late = s.copy()
        late[(late.index >= start - pd.Timedelta(hours=2)) & (late.index < start)] *= 3.0
        pd.testing.assert_frame_equal(qnn_de.trailing_tightness(late).loc[day_d], base.loc[day_d])

    def test_columns_reach_the_design_as_exog_and_z_stays_out(self, monkeypatch, tmp_path):
        path = tmp_path / "hourly.parquet"
        _dataset(120, fuels=False).to_parquet(path)
        _, e, _, d, _ = qnn_de.load_days(str(path), "2023-03-01", [], "load", False, True)
        # windows reach back before train_start: no day lost to the 28-day warm-up
        assert d[0] == pd.Timestamp("2023-03-01", tz="UTC")
        assert e.shape[2] == 3 + len(qnn_de.TIGHT_COLS)
        seen = {}

        def spy(x_train, y_train, x_pred, n_unscaled, config, seed, **kw):
            seen.update(cols=x_train.shape[1], **kw)
            return np.zeros((len(x_pred), 24, 99))

        monkeypatch.setattr(qnn_de, "fit_predict", spy)
        cfg = QNNConfig(tight_path=True)
        qnn_de.backtest(
            str(path), "2023-01-01", [], cfg, "2023-04-01", None, "4weeks", None, None, 1, 1,
            verbose=0, neighbours="load", scale="level28", fuel_inputs=False, tightness=True,
            tight_weight=3.0,
        )  # fmt: skip
        assert seen["cols"] == 94 + 5 * 70 + 7  # load, res, neighbours, tight_de, tight_nb
        assert seen["z_train"].shape[1] == 24 and seen["z_pred"].shape[1] == 24
        assert set(np.unique(seen["w_train"])) <= {1.0, 3.0}
        assert (seen["w_train"] == 3.0).any()

    def test_path_and_weight_need_tightness(self):
        args = ("unused", "2024-01-01", [], QNNConfig(tight_path=True), "2024-03-01", None)
        with pytest.raises(ValueError):
            qnn_de.backtest(*args, "4weeks", None, None, 1, 1, verbose=0)
        with pytest.raises(ValueError):
            qnn_de.backtest(
                "unused", "2024-01-01", [], QNNConfig(), "2024-03-01", None, "4weeks",
                None, None, 1, 1, verbose=0, tight_weight=3.0,
            )  # fmt: skip


class TestTightPath:
    def test_g_is_non_decreasing_and_convex_far_beyond_the_knots(self):
        path = TightPath().double()  # float64: finite differences, not rounding noise
        with torch.no_grad():
            path.a.copy_(torch.tensor([0.5, -1.0, 2.0, 0.0]))
            z = torch.linspace(-5, 50, 5501, dtype=torch.float64).repeat(24, 1).T  # (n, 24)
            g = path.g(z)[:, 0].numpy()
        d1 = np.diff(g)
        assert (d1 >= 0).all()
        assert (np.diff(d1) >= -1e-9).all()  # g reaches ~2000: 1e-9 is float64 rounding
        assert g[-1] > g[len(g) // 2] > 0  # keeps growing

    def test_percentiles_stay_sorted_and_monotone_in_z(self):
        torch.manual_seed(0)
        model = QuantileMLP(10, [16], 0.0, tight_path=True)
        with torch.no_grad():
            model.path.a.fill_(1.0)
            model.path.c.normal_(0, 2)
            x = torch.randn(50, 10)
            z = torch.randn(50, 24) * 3
            out = model(x, z)
            out_hi = model(x, z + 1.0)
        assert (out.diff(dim=-1) > 0).all()
        assert (out_hi >= out).all()

    def test_path_off_limit_equals_no_path(self):
        torch.manual_seed(0)
        on = QuantileMLP(10, [16], 0.0, tight_path=True)
        off = QuantileMLP(10, [16], 0.0)
        off.load_state_dict({k: v for k, v in on.state_dict().items() if not k.startswith("path")})
        with torch.no_grad():
            on.path.a.fill_(-1e4)
            x, z = torch.randn(20, 10), torch.randn(20, 24) * 5
            torch.testing.assert_close(on(x, z), off(x), rtol=0, atol=0)

    def test_jsu_path_shifts_the_location_only(self):
        torch.manual_seed(0)
        on = DistMLP(10, [16], 0.0, "jsu", tight_path=True)
        off = DistMLP(10, [16], 0.0, "jsu")
        off.load_state_dict({k: v for k, v in on.state_dict().items() if not k.startswith("path")})
        x, z = torch.randn(20, 10), torch.rand(20, 24) * 3
        with torch.no_grad():
            diff = on(x, z) - off(x)
        assert (diff[..., 0] > 0).all()
        assert (diff[..., 1:] == 0).all()
        with pytest.raises(NotImplementedError):
            DistMLP(10, [16], 0.0, "normal", tight_path=True)

    def test_gradient_reaches_the_path(self):
        model = QuantileMLP(10, [16], 0.0, tight_path=True)
        out = model(torch.randn(8, 10), torch.rand(8, 24) * 2)
        pinball_loss(
            out, torch.randn(8, 24) + 3, torch.tensor(QUANTILES, dtype=torch.float32)
        ).backward()
        for p in (model.path.a, model.path.b, model.path.c):
            assert p.grad is not None and p.grad.abs().sum() > 0

    def test_fit_predict_with_the_path(self, tmp_path):
        from pred_el_prices.models.qnn import fit_predict, load_bundle, predict, save_bundle

        prices, exog, fuels, days = _days(100, seed=1)
        x, y, _ = qnn_de.design(prices, exog, fuels, days)
        z = np.random.default_rng(0).normal(0, 1, y.shape)
        cfg = QNNConfig(hidden=[16], max_epochs=3, patience=3, tight_path=True)
        out = fit_predict(x[:-5], y[:-5], x[-5:], 7, cfg, 0, z[:-5], z[-5:])
        assert out.shape == (5, 24, 99) and np.isfinite(out).all()
        assert (np.diff(out, axis=-1) >= 0).all()
        net = fit(x[:-5], y[:-5], 7, cfg, 0, z[:-5])
        save_bundle(tmp_path / "b.pt", [net], {})
        nets, _ = load_bundle(tmp_path / "b.pt")
        np.testing.assert_array_equal(predict(nets[0], x[-5:], z[-5:]), out)


class TestHourWeights:
    def _batch(self):
        torch.manual_seed(0)
        pred = torch.sort(torch.randn(6, 24, 99), dim=-1).values
        y = torch.randn(6, 24)
        return pred, y, torch.tensor(QUANTILES, dtype=torch.float32)

    def test_unit_weights_reproduce_the_unweighted_loss(self):
        pred, y, q = self._batch()
        torch.testing.assert_close(
            pinball_loss(pred, y, q, torch.ones(6, 24)), pinball_loss(pred, y, q)
        )

    def test_weight_3_on_a_badly_missed_hour_raises_the_loss(self):
        pred, y, q = self._batch()
        y[0, 5] = 50.0  # far above every percentile
        w = torch.ones(6, 24)
        w[0, 5] = 3.0
        w = w / w.mean()
        assert pinball_loss(pred, y, q, w) > pinball_loss(pred, y, q)
        w_easy = torch.ones(6, 24)
        w_easy[1, 5] = 3.0  # an ordinary hour: weight moves the loss towards it, less change
        w_easy = w_easy / w_easy.mean()
        assert abs(pinball_loss(pred, y, q, w_easy) - pinball_loss(pred, y, q)) < (
            pinball_loss(pred, y, q, w) - pinball_loss(pred, y, q)
        )

    def test_harness_passes_no_weights_at_1(self, monkeypatch, tmp_path):
        path = tmp_path / "hourly.parquet"
        _dataset(120, fuels=False).to_parquet(path)
        seen = []

        def spy(x_train, y_train, x_pred, n_unscaled, config, seed, **kw):
            seen.append(kw)
            return np.zeros((len(x_pred), 24, 99))

        monkeypatch.setattr(qnn_de, "fit_predict", spy)
        qnn_de.backtest(
            str(path), "2023-01-01", [], QNNConfig(), "2023-04-01", None, "4weeks", None, None,
            1, 1, verbose=0, neighbours="load", fuel_inputs=False, tightness=True,
        )  # fmt: skip
        assert seen and all(kw == {} for kw in seen)

    def test_weights_need_the_quantile_head(self):
        prices, exog, fuels, days = _days(40)
        x, y, _ = qnn_de.design(prices, exog, fuels, days)
        with pytest.raises(NotImplementedError):
            fit(
                x,
                y,
                7,
                QNNConfig(hidden=[8], max_epochs=1, head="jsu"),
                0,
                w_train=np.ones(y.shape),
            )


def test_run_records_the_rework_options(tmp_path):
    path = tmp_path / "hourly.parquet"
    _dataset(90, fuels=False).to_parquet(path)
    metrics = qnn_de.run(
        tmp_path, first_fit="2023-03-20", test_end="2023-03-30", dataset_path=str(path),
        hidden=[8], max_epochs=2, patience=2, n_seeds=1, n_jobs=1, refit="week",
        neighbours="load", scale="level28", fuel_inputs=False, tightness=True,
        tight_path=True, tight_weight=3.0,
    )  # fmt: skip
    p = metrics["params"]
    assert (p["neighbours"], p["scale"], p["fuel_scale"], p["fuel_inputs"]) == (
        "load", "level28", False, False,
    )  # fmt: skip
    assert p["tightness"] and p["tight_path"] and p["tight_weight"] == 3.0
    assert p["config"]["tight_path"] and p["test_end"] == "2023-03-30"
    json.dumps(metrics)
    q = pd.read_parquet(tmp_path / "quantiles.parquet")
    assert q.index.max() < pd.Timestamp("2023-03-31", tz="UTC")
    assert np.isfinite(q[qnn_de.Q_COLS].to_numpy()).all()
