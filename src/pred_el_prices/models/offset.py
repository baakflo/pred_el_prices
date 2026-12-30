"""Offset network on a base forecast: per hour a shift and a bounded width factor.

The base forecast (t0 zero-shot) gives a median and a band per hour. Both are put in
a per-day unit u (see experiments.t0_offset), so the target is the residual
r = (price - base median) / u and the band is b_p = (base percentile p - base median) / u.
The network gives, per hour, a shift d and a width factor w in (W_MIN, W_MAX):

    r_p = d + w * b_p

w > 0 and b_p is sorted in p, so percentiles cannot cross. With d = 0 and w = 1 the
output is the base forecast. Loss: pinball over the 99 percentiles in residual units.

`tight_path=True` adds models.qnn.TightPath's g(z) to the shift. The output space is
linear in EUR (price = base median + u * r), so the added term is non-decreasing and
convex in z in EUR/MWh too.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from pred_el_prices.models.lear import InvariantScaler
from pred_el_prices.models.qnn import QUANTILES, TightPath, pinball_loss

W_MIN, W_MAX = 0.5, 2.0


@dataclass
class OffsetConfig:
    hidden: list[int] = field(default_factory=lambda: [256, 256, 256])
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 400
    patience: int = 30
    val_share: float = 0.15
    tight_path: bool = False


class OffsetMLP(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], dropout: float, tight_path: bool = False):
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ELU(), nn.Dropout(dropout)]
            width = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 48)
        # start at the base forecast: shift 0, width factor 1
        with torch.no_grad():
            self.head.weight.mul_(0.01)
            bias = self.head.bias.view(24, 2)
            bias[:, 0] = 0.0
            bias[:, 1] = math.log((1.0 - W_MIN) / (W_MAX - 1.0))
        if tight_path:
            self.path = TightPath()

    def shift_width(self, x: torch.Tensor, z: torch.Tensor | None = None):
        """(n, 24) shift and (n, 24) width factor."""
        raw = self.head(self.body(x)).view(-1, 24, 2)
        shift = raw[..., 0]
        if hasattr(self, "path"):
            shift = shift + self.path.g(z)
        return shift, W_MIN + (W_MAX - W_MIN) * torch.sigmoid(raw[..., 1])

    def forward(self, x, band, z=None) -> torch.Tensor:
        """band (n, 24, n_q) -> residual percentiles (n, 24, n_q)."""
        shift, width = self.shift_width(x, z)
        return shift.unsqueeze(-1) + width.unsqueeze(-1) * band


def fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    band_train: np.ndarray,
    x_pred: np.ndarray,
    band_pred: np.ndarray,
    n_unscaled: int,
    config: OffsetConfig,
    seed: int,
    z_train: np.ndarray | None = None,
    z_pred: np.ndarray | None = None,
    w_train: np.ndarray | None = None,
) -> np.ndarray:
    """Fit on residuals `y_train` (n, 24) with bands (n, 24, 99); residual percentiles
    (n_pred, 24, 99) for x_pred. The last `n_unscaled` columns of x bypass scaling.
    `z_*` (n, 24): TightPath input (config.tight_path only). `w_train` (n, 24): per-hour
    pinball weights, normalised to mean 1, also in the early-stopping loss.
    Early stopping on a random `val_share` of the training days restores the best epoch.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x_to_scale = x_train[:, :-n_unscaled] if n_unscaled > 0 else x_train
    scaler = InvariantScaler().fit(x_to_scale)

    def scaled(x):
        arr = (
            np.hstack([scaler.transform(x[:, :-n_unscaled]), x[:, -n_unscaled:]])
            if n_unscaled > 0
            else scaler.transform(x)
        )
        return torch.tensor(arr, dtype=torch.float32)

    def t(a):
        return None if a is None else torch.tensor(a, dtype=torch.float32)

    use_z = config.tight_path
    xs, ys, bs = scaled(x_train), t(y_train), t(band_train)
    zs = t(z_train) if use_z else None
    ws = None if w_train is None else t(w_train / w_train.mean())
    q = torch.tensor(QUANTILES, dtype=torch.float32)

    n = len(xs)
    perm = rng.permutation(n)
    n_val = max(1, round(config.val_share * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    model = OffsetMLP(xs.shape[1], config.hidden, config.dropout, config.tight_path)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    def loss_fn(i):
        out = model(xs[i], bs[i], None if zs is None else zs[i])
        return pinball_loss(out, ys[i], q, None if ws is None else ws[i])

    best, best_state, stale = float("inf"), None, 0
    for _ in range(config.max_epochs):
        model.train()
        order = rng.permutation(tr_idx)
        for i in range(0, len(order), config.batch_size):
            opt.zero_grad()
            loss = loss_fn(order[i : i + config.batch_size])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(val_idx).item()
        if val < best - 1e-6:
            best, stale = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break

    if best_state is None:
        raise RuntimeError("training diverged: validation loss was never finite")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(scaled(x_pred), t(band_pred), t(z_pred) if use_z else None).numpy()
