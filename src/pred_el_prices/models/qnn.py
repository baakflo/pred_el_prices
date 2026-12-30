"""Quantile neural network: one small MLP forecasting 99 percentiles for all 24 hours.

Day-level design, as LEAR: one sample per UTC day, inputs from models.lear.build_xy
(price lags d-1, d-2, d-3, d-7 and exogenous lags d, d-1, d-7, gate-safe) plus
day-level extras (fuel settlements, lagged in the dataset), all InvariantScaler
(median/MAD + asinh) scaled on the training window; day-of-week dummies unscaled.

Output head: for every hour, the median plus softplus steps cumulated outwards
(49 down, 49 up), so the 99 percentiles never cross. Loss: pinball averaged
over percentiles and hours, in the scaled target space. The target scaler is a
monotone map per hour, and quantiles commute with monotone maps, so the inverse
transform of a scaled percentile is the same percentile in EUR/MWh.

Distributional heads (`head="jsu"` or `"normal"`, Marcjasz et al. 2023): per hour
the parameters of a Johnson's SU (location, scale, skew, tail weight) or a Normal,
trained by negative log-likelihood in the scaled space; the 99 percentiles are the
distribution's exact quantiles, mapped back the same way.

Tightness path (`tight_path=True`, off by default; see TightPath): a per-hour input z
(German residual load against its trailing year) adds a non-decreasing convex term
g(z) to the output, bypassing the body.
"""

import math
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
import torch
from torch import nn

from pred_el_prices.models.lear import InvariantScaler

QUANTILES = np.arange(1, 100) / 100.0


@dataclass
class QNNConfig:
    hidden: list[int] = field(default_factory=lambda: [256, 256])
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 400
    patience: int = 30
    val_share: float = 0.15
    head: str = "quantile"  # "quantile", "jsu" or "normal"
    tight_path: bool = False  # TightPath on the output; needs z (n, 24) at fit and predict


class TightPath(nn.Module):
    """Monotone convex path from tightness z to price: g(z) = sum_k softplus(a_k) *
    softplus((z - b_k) / s), K = 4 knots, s = 0.1. Each term is convex and
    non-decreasing in z, and so is their sum with non-negative weights; beyond the last
    knot g keeps growing linearly, so it extrapolates past the historical maximum.
    Weights start at softplus(-5) ~ 0.007: the model starts close to "no path".

    g is added in the network's output space, i.e. the scaled target space where the
    loss is computed: asinh((price/scale - median) / MAD), per hour. Monotonicity
    survives the inverse transform (sinh and the positive day scale are increasing), so
    every percentile is non-decreasing in z in EUR/MWh too. Convexity does not carry
    over in general: it holds in EUR only where the scaled output is positive (sinh is
    convex there), not below the training median.

    Quantile head (`n_q` given): percentile p gets M_p * g(z) with
    M_p = sum_{j<=p} softplus(c_j), so M_p >= 0 and M_p is non-decreasing in p. Each
    percentile stays non-decreasing and convex in z, and neighbouring percentiles move
    apart by softplus(c_{p+1}) * g >= 0, so the path cannot create a crossing.
    c_0 starts at softplus^-1(1), the rest at -7: M_p ~ 1.0 .. 1.09 at the start.
    """

    S = 0.1

    def __init__(self, n_q: int | None = None):
        super().__init__()
        self.a = nn.Parameter(torch.full((4,), -5.0))
        self.b = nn.Parameter(torch.tensor([0.25, 0.5, 0.75, 1.0]))
        if n_q is not None:
            c = torch.full((n_q,), -7.0)
            c[0] = math.log(math.e - 1)
            self.c = nn.Parameter(c)

    def g(self, z: torch.Tensor) -> torch.Tensor:
        """(n, 24) -> (n, 24)."""
        u = (z.unsqueeze(-1) - self.b) / self.S
        # softplus as log(1 + e^u); torch's softplus turns linear at u > 20 with a tiny
        # kink there (a 1e-9 dent in convexity), logaddexp has none
        terms = torch.logaddexp(u, torch.zeros_like(u))
        return (nn.functional.softplus(self.a) * terms).sum(-1)

    def multipliers(self) -> torch.Tensor:
        """M_p, (n_q,)."""
        return torch.cumsum(nn.functional.softplus(self.c), 0)


class QuantileMLP(nn.Module):
    def __init__(
        self,
        n_in: int,
        hidden: list[int],
        dropout: float,
        n_q: int = len(QUANTILES),
        tight_path: bool = False,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        width = n_in
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ELU(), nn.Dropout(dropout)]
            width = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, 24 * n_q)
        self.n_q = n_q
        self.mid = n_q // 2
        # start with a sane spread: softplus(-3) ~ 0.05 per step, i.e. roughly
        # +-2.4 around the median at the 1st/99th percentile in scaled units
        # (softplus(0) per step would span ~+-34, which sinh maps to 1e14 EUR)
        with torch.no_grad():
            bias = self.head.bias.view(24, n_q)
            bias.fill_(-3.0)
            bias[:, self.mid] = 0.0
        if tight_path:
            self.path = TightPath(n_q)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """Median plus cumulated positive steps outwards on both sides: never crosses."""
        raw = self.head(self.body(x)).view(-1, 24, self.n_q)
        median = raw[..., self.mid : self.mid + 1]
        steps = nn.functional.softplus(raw)
        below = median - torch.flip(
            torch.cumsum(torch.flip(steps[..., : self.mid], [-1]), -1), [-1]
        )
        above = median + torch.cumsum(steps[..., self.mid + 1 :], -1)
        out = torch.cat([below, median, above], dim=-1)
        if hasattr(self, "path"):
            out = out + self.path.multipliers() * self.path.g(z).unsqueeze(-1)
        return out


def pinball_loss(
    pred: torch.Tensor, y: torch.Tensor, q: torch.Tensor, w: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean pinball loss; pred (n, 24, n_q), y (n, 24), q (n_q,); `w` (n, 24) per-hour weights."""
    diff = y.unsqueeze(-1) - pred
    loss = torch.maximum(q * diff, (q - 1) * diff)
    if w is None:
        return loss.mean()
    return (loss.mean(-1) * w).mean()


class DistMLP(nn.Module):
    """Same body as QuantileMLP; head gives per-hour distribution parameters.

    jsu: (xi, lambda, gamma, delta), normal: (mu, sigma); scale-like parameters
    through softplus. Biases start at the standard shape (scale 1, delta 1).
    """

    N_PARAMS: ClassVar[dict[str, int]] = {"jsu": 4, "normal": 2}

    def __init__(
        self, n_in: int, hidden: list[int], dropout: float, dist: str, tight_path: bool = False
    ):
        super().__init__()
        if tight_path and dist != "jsu":
            raise NotImplementedError(f"tight_path is implemented for jsu, not {dist}")
        layers: list[nn.Module] = []
        width = n_in
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ELU(), nn.Dropout(dropout)]
            width = h
        self.body = nn.Sequential(*layers)
        self.dist = dist
        self.n_p = self.N_PARAMS[dist]
        self.head = nn.Linear(width, 24 * self.n_p)
        with torch.no_grad():
            bias = self.head.bias.view(24, self.n_p)
            bias.zero_()
            bias[:, 1] = math.log(math.e - 1)  # softplus -> 1
            if dist == "jsu":
                bias[:, 3] = math.log(math.e - 1)
        if tight_path:
            self.path = TightPath()  # shifts the location only

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        raw = self.head(self.body(x)).view(-1, 24, self.n_p)
        loc = raw[..., 0]
        if hasattr(self, "path"):
            loc = loc + self.path.g(z)
        scale = nn.functional.softplus(raw[..., 1]) + 1e-3
        if self.dist == "normal":
            return torch.stack([loc, scale], dim=-1)
        tail = nn.functional.softplus(raw[..., 3]) + 1e-3
        return torch.stack([loc, scale, raw[..., 2], tail], dim=-1)


def dist_nll(params: torch.Tensor, y: torch.Tensor, dist: str) -> torch.Tensor:
    """Mean negative log-likelihood; params (n, 24, p), y (n, 24)."""
    z = (y - params[..., 0]) / params[..., 1]
    if dist == "normal":
        return (torch.log(params[..., 1]) + 0.5 * z**2).mean() + 0.5 * math.log(2 * math.pi)
    gamma, delta = params[..., 2], params[..., 3]
    log_pdf = (
        torch.log(delta)
        - torch.log(params[..., 1])
        - 0.5 * math.log(2 * math.pi)
        - 0.5 * torch.log1p(z**2)
        - 0.5 * (gamma + delta * torch.asinh(z)) ** 2
    )
    return -log_pdf.mean()


def dist_quantiles(params: np.ndarray, dist: str, taus: np.ndarray = QUANTILES) -> np.ndarray:
    """Exact quantiles (n, 24, len(taus)) of the fitted distributions."""
    from scipy.stats import norm

    u = norm.ppf(taus)
    loc, scale = params[..., :1], params[..., 1:2]
    if dist == "normal":
        return loc + scale * u
    gamma, delta = params[..., 2:3], params[..., 3:4]
    return loc + scale * np.sinh((u - gamma) / delta)


@dataclass
class FittedNet:
    """One trained network plus everything needed to predict with it."""

    config: QNNConfig
    n_in: int
    n_unscaled: int
    state: dict  # model state_dict (tensors)
    scaler_x: InvariantScaler
    scaler_y: InvariantScaler

    def _model(self) -> nn.Module:
        return _new_model(self.n_in, self.config)

    def to_dict(self) -> dict:
        """Plain tensors and primitives only, so torch.load(weights_only=True) reads it."""

        def t(a):
            return torch.as_tensor(np.asarray(a, dtype=np.float64))

        return {
            "config": vars(self.config),
            "n_in": self.n_in,
            "n_unscaled": self.n_unscaled,
            "state": self.state,
            "scaler_x": {"median": t(self.scaler_x.median), "mad": t(self.scaler_x.mad)},
            "scaler_y": {"median": t(self.scaler_y.median), "mad": t(self.scaler_y.mad)},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FittedNet":
        def scaler(s):
            sc = InvariantScaler()
            sc.median, sc.mad = s["median"].numpy(), s["mad"].numpy()
            return sc

        return cls(
            QNNConfig(**d["config"]),
            d["n_in"],
            d["n_unscaled"],
            d["state"],
            scaler(d["scaler_x"]),
            scaler(d["scaler_y"]),
        )


def save_bundle(path, nets: list[FittedNet], meta: dict) -> None:
    """One file per ensemble; `meta` must hold primitives only (str, numbers, lists, dicts)."""
    torch.save({"meta": meta, "nets": [n.to_dict() for n in nets]}, path)


def load_bundle(path) -> tuple[list[FittedNet], dict]:
    """Inverse of save_bundle. weights_only: a downloaded file cannot run code on load."""
    d = torch.load(path, map_location="cpu", weights_only=True)
    return [FittedNet.from_dict(n) for n in d["nets"]], d["meta"]


def _new_model(n_in: int, config: QNNConfig) -> nn.Module:
    if config.head == "quantile":
        return QuantileMLP(n_in, config.hidden, config.dropout, tight_path=config.tight_path)
    return DistMLP(n_in, config.hidden, config.dropout, config.head, config.tight_path)


def _scaled_x(x: np.ndarray, scaler_x: InvariantScaler, n_unscaled: int) -> np.ndarray:
    if n_unscaled <= 0:
        return scaler_x.transform(x)
    return np.hstack([scaler_x.transform(x[:, :-n_unscaled]), x[:, -n_unscaled:]])


def fit_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_pred: np.ndarray,
    n_unscaled: int,
    config: QNNConfig,
    seed: int,
    z_train: np.ndarray | None = None,
    z_pred: np.ndarray | None = None,
    w_train: np.ndarray | None = None,
) -> np.ndarray:
    """Fit on (x_train, y_train) and return percentiles for x_pred, (n_pred, 24, 99) EUR/MWh.

    The last `n_unscaled` columns of x (dummies) bypass scaling. Early stopping
    on a random `val_share` of the training days restores the best epoch.
    `z_*` (n, 24): the TightPath input (config.tight_path only); `w_train`: see fit.
    """
    net = fit(x_train, y_train, n_unscaled, config, seed, z_train, w_train)
    return predict(net, x_pred, z_pred)


def predict(net: FittedNet, x_pred: np.ndarray, z_pred: np.ndarray | None = None) -> np.ndarray:
    """Percentiles (n_pred, 24, 99) EUR/MWh from a fitted network."""
    if x_pred.shape[1] != net.n_in:
        raise ValueError(f"x has {x_pred.shape[1]} columns, the network expects {net.n_in}")
    model = net._model()
    model.load_state_dict(net.state)
    model.eval()
    xp = torch.tensor(_scaled_x(x_pred, net.scaler_x, net.n_unscaled), dtype=torch.float32)
    args = (xp, torch.tensor(z_pred, dtype=torch.float32)) if net.config.tight_path else (xp,)
    with torch.no_grad():
        out = model(*args).numpy()  # (n_pred, 24, n_q) or parameters, scaled space
    if net.config.head != "quantile":
        out = dist_quantiles(out.astype(np.float64), net.config.head)
    # inverse-transform hour by hour: the scaler is per hour column
    n_pred, _, n_q = out.shape
    flat = out.transpose(0, 2, 1).reshape(n_pred * n_q, 24)
    return net.scaler_y.inverse_transform(flat).reshape(n_pred, n_q, 24).transpose(0, 2, 1)


def fit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    n_unscaled: int,
    config: QNNConfig,
    seed: int,
    z_train: np.ndarray | None = None,
    w_train: np.ndarray | None = None,
) -> FittedNet:
    """Train one network (see fit_predict); returns the best epoch's weights and scalers.

    `w_train` (n, 24): per-hour pinball weights (quantile head only), normalised to mean 1
    over the training set; the validation loss for early stopping is weighted the same way.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    x_to_scale = x_train[:, :-n_unscaled] if n_unscaled > 0 else x_train
    scaler_x = InvariantScaler().fit(x_to_scale)
    scaler_y = InvariantScaler().fit(y_train)

    xs = torch.tensor(_scaled_x(x_train, scaler_x, n_unscaled), dtype=torch.float32)
    ys = torch.tensor(scaler_y.transform(y_train), dtype=torch.float32)
    q = torch.tensor(QUANTILES, dtype=torch.float32)
    zs = torch.tensor(z_train, dtype=torch.float32) if config.tight_path else None
    ws = None
    if w_train is not None:
        if config.head != "quantile":
            raise NotImplementedError("hour weights are implemented for the quantile head only")
        ws = torch.tensor(w_train / w_train.mean(), dtype=torch.float32)

    n = len(xs)
    perm = rng.permutation(n)
    n_val = max(1, round(config.val_share * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    model = _new_model(xs.shape[1], config)
    if config.head == "quantile":

        def loss_fn(out, i):
            return pinball_loss(out, ys[i], q, None if ws is None else ws[i])
    else:

        def loss_fn(out, i):
            return dist_nll(out, ys[i], config.head)

    def forward(i):
        return model(xs[i]) if zs is None else model(xs[i], zs[i])

    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    best, best_state, stale = float("inf"), None, 0
    for _ in range(config.max_epochs):
        model.train()
        order = rng.permutation(tr_idx)
        for i in range(0, len(order), config.batch_size):
            b = order[i : i + config.batch_size]
            opt.zero_grad()
            loss = loss_fn(forward(b), b)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(forward(val_idx), val_idx).item()
        if val < best - 1e-6:
            best, stale = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                break

    if best_state is None:
        raise RuntimeError("training diverged: validation loss was never finite")
    return FittedNet(config, xs.shape[1], n_unscaled, best_state, scaler_x, scaler_y)
