"""research/t0ft: fuel-free row set and tight-hour weights."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("t0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "t0ft"))
import data_ft as D
import ft_model as F

from pred_el_prices.experiments.qnn_de import trailing_tightness

INPUTS = ROOT / "runs" / "t0-ft" / "inputs"


def test_nofuel_is_all_minus_fuels_in_order():
    all_rows = D.resolve_rows("ALL", train=True)
    nofuel = D.resolve_rows("NOFUEL", train=True)
    assert nofuel == [r for r in all_rows if r not in ("ttf", "eua")]
    assert len(all_rows) == 13 and len(nofuel) == 11
    assert nofuel == ["rl", "hol", "load", "wind_on", "wind_off", "solar", "sat", "sun", "mon",
                      "bridge", "nb_sum"]


def _batch(seed=0, b=4, h=26):
    g = torch.Generator().manual_seed(seed)
    q = torch.sort(torch.randn(b, h, 21, generator=g), dim=-1).values
    y = torch.randn(b, h, generator=g)
    mask = torch.zeros(b, h, dtype=torch.bool)
    mask[:, 1:25] = True
    tight = torch.rand(b, h, generator=g) < 0.2
    return q, y, mask, tight


def test_cell_weights_mean_one_and_ratio():
    _, _, mask, tight = _batch()
    w = 3.0
    cw = F.cell_weights(mask, torch.where(tight, w, 1.0))
    m = mask
    assert torch.isclose(cw[m].mean(), torch.tensor(1.0), atol=1e-6)
    assert (cw[~m] == 0).all()
    t, o = cw[m & tight], cw[m & ~tight]
    assert len(t) and len(o)
    assert torch.allclose(t / o[0], torch.full_like(t, w))
    assert torch.allclose(o, o[0].expand_as(o))


def test_tight_weight_one_is_exactly_unweighted():
    q, y, mask, _ = _batch(1)
    lw = F.level_weights()
    base = F.weighted_pinball(q, y, mask, lw)
    ones = torch.ones_like(y)
    assert torch.equal(F.weighted_pinball(q, y, mask, lw, hour_w=ones), base)
    assert torch.equal(F.weighted_pinball(q, y, mask, lw, hour_w=ones, renorm=False), base)
    assert torch.equal(F.plain_pinball(q, y, mask, hour_w=ones), F.plain_pinball(q, y, mask))


def test_weighted_loss_is_weighted_mean():
    q, y, mask, tight = _batch(2)
    lw = F.level_weights()
    hw = torch.where(tight, 3.0, 1.0)
    got = F.weighted_pinball(q, y, mask, lw, hour_w=hw)
    tau = torch.tensor(F.LEVELS)
    e = y[..., None] - q
    per = 2.0 * (torch.maximum(tau * e, (tau - 1) * e) * lw).sum(-1)
    cw = hw * mask
    assert torch.isclose(got, (per * cw).sum() / cw.sum(), rtol=1e-6)


def _synthetic(days=420, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="1h", tz="UTC")
    v = 40000 + 8000 * np.sin(np.arange(len(idx)) * 2 * np.pi / 24) + rng.normal(0, 3000, len(idx))
    v[rng.random(len(idx)) < 0.02] = np.nan
    return pd.Series(v, index=idx)


@pytest.mark.parametrize("day", ["2024-01-20", "2024-03-31", "2024-10-27", "2025-01-15", "2025-02-23"])
def test_trailing_pct_matches_qnn_de(day):
    s = _synthetic()
    ref = trailing_tightness(s)["pct"]
    d = pd.Timestamp(day, tz="UTC")
    hrs = pd.date_range(d, periods=24, freq="1h")
    got = D.trailing_pct(s.to_numpy(), s.index[0].value, d, s.reindex(hrs).to_numpy())
    want = ref.reindex(hrs).to_numpy()
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.allclose(got[~np.isnan(got)], want[~np.isnan(want)], rtol=0, atol=1e-12)


def test_window_ends_before_the_gate():
    s = _synthetic()
    arr, t0 = s.to_numpy(), s.index[0].value
    d = pd.Timestamp("2025-01-15", tz="UTC")
    x = np.linspace(30000, 52000, 24)
    base = D.trailing_pct(arr, t0, d, x)
    pos = lambda t: (t.value - t0) // D.H_NS
    later = arr.copy()
    later[pos(d - pd.Timedelta(hours=2)) :] = 1e9  # D-1 22:00 UTC onwards: after the gate
    assert np.array_equal(D.trailing_pct(later, t0, d, x), base)
    earlier = arr.copy()
    earlier[: pos(d - pd.Timedelta(days=365))] = 1e9  # before the trailing window
    assert np.array_equal(D.trailing_pct(earlier, t0, d, x), base)
    inside = arr.copy()
    inside[pos(d - pd.Timedelta(hours=3))] = 1e9  # D-1 21:00 UTC: last hour in the window
    assert not np.array_equal(D.trailing_pct(inside, t0, d, x), base)


@pytest.mark.skipif(not (INPUTS / "train_wide.parquet").exists(), reason="runs/t0-ft/inputs absent")
def test_dataset_weights_use_only_pre_gate_data():
    kw = {"rows": "B0", "context": 512, "train_start": "2025-01-01"}
    ds1 = D.FTDataset(INPUTS, **kw)
    assert "hour_w" not in ds1.sample(ds1.origins[0], noise=False)
    ds = D.FTDataset(INPUTS, tight_weight=3.0, **kw)
    za = ds.zones["DE"]
    picks = [ds.origins[i] for i in (0, len(ds.origins) // 2, len(ds.origins) - 1)]
    for o in picks:
        w = ds.sample(o, noise=False)["hour_w"]
        assert w.shape == (D.HORIZON,) and set(np.unique(w)) <= {1.0, 3.0}
        pct = ds.tight_pct(o)
        assert np.array_equal(w, np.where(pct >= D.TIGHT_Q, 3.0, 1.0).astype(np.float32))
        # blank the rl context series from D-1 22:00 UTC on: the weights must not change
        saved = za.rl_ctx
        za.rl_ctx = saved.copy()
        za.rl_ctx[za.pos(o.day - 2 * D.H) :] = np.nan
        try:
            assert np.array_equal(ds.tight_pct(o), pct, equal_nan=True)
        finally:
            za.rl_ctx = saved
