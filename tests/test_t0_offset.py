"""Offset network on t0 forecasts (models.offset, experiments.t0_offset)."""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from tests.test_qnn_rework import _dataset

from pred_el_prices.experiments import qnn_de, t0_offset
from pred_el_prices.models.offset import (
    W_MAX,
    W_MIN,
    OffsetConfig,
    OffsetMLP,
    fit_predict,
)
from pred_el_prices.production.t0_shadow import LEVELS, Q_NAMES


def _t0(ds: pd.DataFrame, seed: int = 1, skip_day: str | None = None) -> pd.DataFrame:
    """A t0-like forecast file for every hour of `ds`: 21 sorted levels around a noisy median."""
    from scipy.stats import norm

    rng = np.random.default_rng(seed)
    med = ds[qnn_de.PRICE_COL].to_numpy() + rng.normal(0, 5, len(ds))
    q = med[:, None] + 8.0 * norm.ppf(LEVELS)[None, :]
    t0 = pd.DataFrame(q, index=ds.index, columns=Q_NAMES)
    if skip_day:
        t0 = t0[t0.index.normalize() != pd.Timestamp(skip_day, tz="UTC")]
    return t0


def _band(n: int) -> torch.Tensor:
    return torch.sort(torch.randn(n, 24, 99), dim=-1).values


class TestOffsetMLP:
    def test_starts_at_the_base_forecast(self):
        torch.manual_seed(0)
        m = OffsetMLP(10, [16], 0.0).eval()
        band = _band(5)
        shift, width = m.shift_width(torch.randn(5, 10))
        assert shift.abs().max() < 0.1
        assert (width - 1.0).abs().max() < 0.05
        assert torch.allclose(m(torch.randn(5, 10), band), band, atol=0.3)

    def test_width_is_bounded_and_percentiles_do_not_cross(self):
        torch.manual_seed(0)
        m = OffsetMLP(10, [16], 0.0).eval()
        with torch.no_grad():
            m.head.weight.mul_(1e4)  # drive the sigmoid to both ends
        x = torch.randn(200, 10)
        _, width = m.shift_width(x)
        assert width.min() >= W_MIN and width.max() <= W_MAX
        assert width.min() < 0.6 and width.max() > 1.9
        out = m(x, _band(200))
        assert (out[..., 1:] >= out[..., :-1]).all()

    def test_path_lifts_the_shift_monotonically(self):
        torch.manual_seed(0)
        m = OffsetMLP(10, [16], 0.0, tight_path=True).eval()
        with torch.no_grad():
            m.path.a.fill_(0.0)
        x = torch.randn(1, 10).repeat(50, 1)
        z = torch.linspace(-1, 2, 50)[:, None].repeat(1, 24)
        shift, width = m.shift_width(x, z)
        d = shift[1:] - shift[:-1]
        assert (d > 0).all()
        assert (d[1:] >= d[:-1] - 1e-6).all()  # convex
        assert torch.allclose(width, width[:1].expand_as(width))

    def test_fit_predict_learns_a_constant_shift(self):
        rng = np.random.default_rng(0)
        n = 300
        x = np.hstack([rng.normal(0, 1, (n, 6)), np.eye(7)[rng.integers(0, 7, n)]])
        band = np.sort(rng.normal(0, 1, (n, 24, 99)), axis=-1)
        y = 2.0 + rng.normal(0, 0.3, (n, 24))
        cfg = OffsetConfig(hidden=[16], dropout=0.0, max_epochs=60, patience=60, lr=5e-3)
        out = fit_predict(x[:250], y[:250], band[:250], x[250:], band[250:], 7, cfg, seed=0)
        assert out.shape == (50, 24, 99)
        assert abs(np.median(out[..., 49] - band[250:, :, 49]) - 2.0) < 0.5


class TestDesign:
    def test_identity_output_gives_back_t0(self):
        ds = _dataset(120, fuels=False)
        prices, exog, _, days, hours = qnn_de.days_from_frame(
            ds, "2023-01-01", [], "load", fuels=False, tightness=True
        )
        t0q = t0_offset.t0_arrays(_t0(ds), hours)
        x, y, band, _z, _tight, anchor, u, ok = t0_offset.design(prices, exog, t0q, days)
        assert ok.all() and len(x) == len(days) - 7
        np.testing.assert_allclose(t0_offset.to_eur(band, anchor, u), t0q[7:], atol=1e-9)
        # residual target: price = t0 median + u * y
        np.testing.assert_allclose(anchor + u[:, None] * y, prices[7:], atol=1e-9)
        # unit: q10-q90 of the synthetic band is 8 * 2.563
        np.testing.assert_allclose(u, 8.0, rtol=1e-3)

    def test_t0_levels_survive_the_grid(self):
        ds = _dataset(40, fuels=False)
        t0 = _t0(ds)
        _, _, _, _, hours = qnn_de.days_from_frame(
            ds, "2023-01-01", [], "load", fuels=False, tightness=True
        )
        t0q = t0_offset.t0_arrays(t0, hours).reshape(-1, 99)
        np.testing.assert_allclose(t0q[:, 49], t0["q50"].reindex(hours).to_numpy(), atol=1e-9)
        np.testing.assert_allclose(t0q[:, 0], t0["q01"].reindex(hours).to_numpy(), atol=1e-9)

    def test_a_day_without_t0_drops_only_the_rows_that_touch_it(self):
        ds = _dataset(120, fuels=False)
        prices, exog, _, days, hours = qnn_de.days_from_frame(
            ds, "2023-01-01", [], "load", fuels=False, tightness=True
        )
        gap = days[60]
        t0q = t0_offset.t0_arrays(_t0(ds, skip_day=str(gap.date())), hours)
        ok = t0_offset.design(prices, exog, t0q, days)[-1]
        row_days = days[7:]
        bad = set(row_days[~ok])
        assert bad == {gap + pd.Timedelta(days=k) for k in (0, 1, 2, 3, 7)}

    def test_future_prices_do_not_reach_a_row(self):
        ds = _dataset(120, fuels=False)
        t0 = _t0(ds)
        args = ("2023-01-01", [], "load")

        def rows(frame):
            prices, exog, _, days, hours = qnn_de.days_from_frame(
                frame, *args, fuels=False, tightness=True
            )
            return t0_offset.design(prices, exog, t0_offset.t0_arrays(t0, hours), days), days

        (x0, *_), days = rows(ds)
        changed = ds.copy()
        k = 80  # change day k's price from UTC 22:00 of day k-1 on
        cut = days[k] - pd.Timedelta(hours=2)
        changed.loc[changed.index >= cut, qnn_de.PRICE_COL] += 100.0
        (x1, *_), _ = rows(changed)
        # day k's own row sees nothing of it; day k+1 does (the frame copy sums in another
        # order, hence the tolerance)
        np.testing.assert_allclose(x0[: k - 7 + 1], x1[: k - 7 + 1], rtol=1e-12)
        assert not np.allclose(x0[k - 7 + 1], x1[k - 7 + 1], rtol=1e-6)


def test_run_writes_both_forecasts(tmp_path):
    ds = _dataset(100, fuels=False)
    path, t0_path = tmp_path / "hourly.parquet", tmp_path / "t0.parquet"
    ds.to_parquet(path)
    _t0(ds).to_parquet(t0_path)
    metrics = t0_offset.run(
        tmp_path, str(t0_path), first_fit="2023-03-20", train_start="2023-01-01",
        test_end="2023-03-30", dataset_path=str(path), hidden=[8], max_epochs=2,
        n_seeds=2, n_jobs=1, refit="week", tight_path=True, tight_weight=3.0,
    )  # fmt: skip
    q = pd.read_parquet(tmp_path / "quantiles.parquet")
    t0 = pd.read_parquet(tmp_path / "t0_quantiles.parquet")
    assert len(q) == 11 * 24 and q.index.equals(t0.index)
    cols = qnn_de.Q_COLS
    assert (np.diff(q[cols].to_numpy(), axis=1) >= 0).all()
    assert q["actual"].notna().all()
    assert metrics["params"]["tight_weight"] == 3.0
    assert metrics["params"]["config"]["tight_path"] is True
    json.dumps(metrics)
