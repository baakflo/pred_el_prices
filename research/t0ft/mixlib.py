"""Scoring helpers for score_ft.py: the day axis, PIT recalibration, PCHIP to 99 levels,
the M1 mix fit and the score/DM functions of the nets + t0 mix study (project env).

Arrays are on a calendar day axis DAYS (2025-09-01..2026-09-24, UTC) x 24 hours x 99
levels (0.01..0.99). Inputs come from runs/mix-learned/ (prep.npz with nets QN, t0 QT,
actuals Y, avail; m12.npz; m12_grid.json), written by the mix study scripts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from pred_el_prices.models.recalibrate import LEVELS, pit, quantile_at
from pred_el_prices.production.site import R_COLS

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "mix-learned"
PREP = OUT / "prep.npz"

L99 = np.arange(1, 100) / 100.0
T21 = [0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]
Q21 = [f"q{round(q * 100):02d}" for q in T21]
IDX21 = [round(x * 100) - 1 for x in T21]
I50, I10, I90, I05, I95, I01, I99 = (round(x * 100) - 1 for x in (.5, .1, .9, .05, .95, .01, .99))
BANDS = [np.arange(0, 19), np.arange(19, 80), np.arange(80, 99)]  # <0.2, 0.2-0.8, >0.8
PRICE_BOUNDS = (-500.0, 4000.0)

FIRST = pd.Timestamp("2025-09-01", tz="UTC")
YEAR = (pd.Timestamp("2025-10-01", tz="UTC"), pd.Timestamp("2026-09-24", tz="UTC"))
SELECT = (pd.Timestamp("2025-10-01", tz="UTC"), pd.Timestamp("2026-03-31", tz="UTC"))
REPORT = (pd.Timestamp("2026-04-01", tz="UTC"), pd.Timestamp("2026-09-24", tz="UTC"))
DAYS = pd.date_range(FIRST, YEAR[1], freq="D")
ND = len(DAYS)
MIN_HIST = 60
GRID = np.linspace(0.0, 1.0, 51)
G = GRID
K = len(G)
D2 = (G[:, None] - G[None, :]) ** 2
SHR = (G - 0.5) ** 2


def load_prep():
    z = np.load(PREP, allow_pickle=False)
    return {k: z[k] for k in z.files}


def mask(lo, hi, avail):
    return avail & np.asarray(DAYS >= lo) & np.asarray(DAYS <= hi)


def pinball(q, y, levels=L99):
    """q (..., L), y (...) -> mean pinball over the levels (...)."""
    e = y[..., None] - q
    return np.maximum(levels * e, (levels - 1) * e).mean(axis=-1)


def history_bounds(i, window):
    """Day-index range [a, b] of the fit window for day index i (days <= D-2)."""
    b = i - 2
    a = max(0, b - window + 1)
    return a, b


def mix(qn, qt, w):
    """w broadcastable to qn: level-by-level mix, clipped to the SDAC limits."""
    return np.clip(qt + w * (qn - qt), *PRICE_BOUNDS)


# ---------------------------------------------------------------- recalibration, grid
def recal_day(raw, hist: pd.DataFrame, actual: pd.Series, delivery, window=365, min_days=28):
    """Mirror of production nets.recalibrate_day (no torch import)."""
    last = delivery - pd.Timedelta(days=2)
    h = hist.dropna()
    days = h.index.normalize()
    a = actual.reindex(h.index)
    sel = (days <= last) & (days > last - pd.Timedelta(days=window)) & a.notna().to_numpy()
    n = int(days[sel].nunique())
    if n < min_days:
        return raw, 0
    u = pit(h[sel].to_numpy(float), a[sel].to_numpy())
    taus = np.clip(np.quantile(u, LEVELS), 1e-4, 1 - 1e-4)
    q = np.sort(quantile_at(raw, taus), axis=1)
    return np.clip(q, *PRICE_BOUNDS), n


def to_grid_pchip(f21: pd.DataFrame) -> pd.DataFrame:
    knots = np.sort(f21[Q21].to_numpy(float), axis=1)
    q = PchipInterpolator(T21, knots, axis=1, extrapolate=False)(L99)
    return pd.DataFrame(q, index=f21.index, columns=R_COLS)


def full_days(frame) -> set:
    ok = frame.notna().all(axis=1)
    n = ok.groupby(frame.index.normalize()).agg(["sum", "size"])
    return set(n.index[(n["sum"] == 24) & (n["size"] == 24)])


def on_axis(frame: pd.DataFrame, ncol) -> np.ndarray:
    idx = pd.date_range(FIRST, YEAR[1] + pd.Timedelta(hours=23), freq="1h")
    return frame.reindex(idx).to_numpy(np.float64).reshape(ND, 24, ncol)


# ---------------------------------------------------------------- M1 mix (weight per hour)
def grid_losses(d):
    """P[day, hour, band, k]: pinball summed over the band's levels / 99 at w = G[k]."""
    QN, QT, Y, av = d["QN"], d["QT"], d["Y"], d["avail"]
    P = np.zeros((ND, 24, 3, K))
    qn, qt, y = QN[av].astype(np.float64), QT[av].astype(np.float64), Y[av]
    for k, w in enumerate(G):
        e = y[..., None] - mix(qn, qt, w)
        pb = np.maximum(L99 * e, (L99 - 1) * e)
        for b, lv in enumerate(BANDS):
            P[av, :, b, k] = pb[..., lv].sum(-1) / 99.0
    return P


def chain_dp(U, pair):
    """argmin_k sum_h U[h,k_h] + sum_h pair[k_h, k_h+1]; returns indices (24,)."""
    n = len(U)
    cost = U[0].copy()
    back = np.zeros((n, K), dtype=np.int16)
    for h in range(1, n):
        tot = cost[:, None] + pair  # [j, k]
        back[h] = tot.argmin(0)
        cost = tot.min(0) + U[h]
    ks = np.empty(n, dtype=np.int64)
    ks[-1] = cost.argmin()
    for h in range(n - 1, 0, -1):
        ks[h - 1] = back[h, ks[h]]
    return ks


def fit_m1(L, lam, mu):
    """L (24, 3, K) window means -> k per hour."""
    U = L.sum(1) + lam * SHR
    return chain_dp(U, mu * D2)


# ---------------------------------------------------------------- scores
def rnd(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def scores(Q, Y, m):
    q, y = Q[m].reshape(-1, 99), Y[m].reshape(-1)
    return {
        "days": int(m.sum()),
        "mae": rnd(np.abs(q[:, I50] - y).mean()),
        "pinball99": rnd(pinball(q, y).mean()),
        "pinball21": rnd(pinball(q[:, IDX21], y, np.asarray(T21)).mean()),
        "cov80": rnd(((y >= q[:, I10]) & (y <= q[:, I90])).mean(), 4),
        "cov90": rnd(((y >= q[:, I05]) & (y <= q[:, I95])).mean(), 4),
        "below_q01": rnd((y < q[:, I01]).mean(), 4),
        "above_q99": rnd((y > q[:, I99]).mean(), 4),
    }


def _r(x, nd=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def dm_stat(diff: pd.Series) -> dict:
    """Diebold-Mariano statistic on daily loss differences (first - second), lag-0 variance."""
    diff = diff.dropna()
    n = len(diff)
    if n < 2:
        return {"n": n, "dm": None, "mean_diff": _r(diff.mean()) if n else None}
    mean_d, sd_d = diff.mean(), diff.std(ddof=1)
    dm = mean_d / (sd_d / np.sqrt(n)) if sd_d > 0 else None
    return {
        "n": n,
        "dm": _r(dm),
        "mean_diff": _r(mean_d),
        "note": "lag-0 variance (no HAC/Newey-West correction)",
    }
