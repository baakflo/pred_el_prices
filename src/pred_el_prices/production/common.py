"""Shared constants and pure helpers for production forecasting and site building.

Single source of truth for grid levels, SDAC price bounds, RES column names,
auction gate timing, boolean log flags, and pinball loss — avoiding duplication
across daily_forecast, site, mix, mix_learned, nets, t0_ft, t0_shadow, and early_log.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# SDAC harmonised min/max clearing prices, EUR/MWh: no percentile can lie outside.
PRICE_BOUNDS = (-500.0, 4000.0)
PRICE_COL = "price_eur_mwh"

QUANTILES = np.arange(1, 100) / 100.0
Q_COLS = [f"q{round(q * 100):02d}" for q in QUANTILES]
R_COLS = [c.replace("q", "r") for c in Q_COLS]

RES_TARGETS = {
    "wind_onshore_forecast_mw": "wind_onshore_capacity_mw",
    "wind_offshore_forecast_mw": "wind_offshore_capacity_mw",
    "solar_forecast_mw": "solar_capacity_mw",
}
RES_COLS = list(RES_TARGETS)

H = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def day_gate(delivery: pd.Timestamp) -> pd.Timestamp:
    """Day-ahead auction gate closure for UTC `delivery`: 12:00 Europe/Berlin on D-1."""
    prev = delivery.normalize() - DAY
    return pd.Timestamp(f"{prev:%Y-%m-%d} 12:00", tz="Europe/Berlin")


def flag_of(rows: pd.DataFrame | None, col: str) -> bool:
    """Whether a (possibly absent, object-dtype) boolean log column is set on any row."""
    if rows is None or col not in rows.columns:
        return False
    return bool(rows[col].eq(True).any())


def pinball_rows(
    q: np.ndarray, actual: np.ndarray, quantiles: np.ndarray = QUANTILES
) -> np.ndarray:
    """Mean pinball loss per row across `quantiles`; q (..., n_q), actual (...)."""
    diff = actual[..., None] - q
    return np.maximum(quantiles * diff, (quantiles - 1) * diff).mean(axis=-1)
