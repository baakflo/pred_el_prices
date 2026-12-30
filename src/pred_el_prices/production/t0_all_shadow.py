"""Compatibility shim: `t0_all_shadow` was renamed to `production.t0_ft`."""

import sys

from pred_el_prices.production import t0_ft

sys.modules[__name__] = t0_ft
