"""Model side of the t0-beta fine-tuning harness: differentiable horizon forward, loss,
trainable-parameter modes, LoRA, checkpoints. t0 venv only (torch + tfc-t0 0.5.0).

How tfc-t0 0.5.0 produces a forecast (predict -> RolloutManager.predict -> predict_step):
  1. time_series_from_array builds the TimeSeries (target rows: context + horizon WITHHELD;
     future rows VALID over context + horizon; NaN -> MISSING).
  2. prepare_rollout_buffer left-pads the context to a multiple of patch_size (32) with
     PAD/-1 and makes the forecast region 32 wide: target WITHHELD, the 26 known future
     columns copied, the 6 extra future columns PAD.
  3. scaler.scale_input: per-row, per-time-step stats. TARGET/HISTORICAL rows: causal
     Welford mean/std over VALID cells only (WITHHELD/MISSING/PAD excluded, so the stats
     freeze at the context end), std_clamp eps 0.01; FUTURE rows: one global mean/std per
     row over its VALID cells (context + horizon). Then arcsinh((x - loc) / scale).
  4. model.forward(scaled) -> (V, patches, 32, 21) quantiles in that normalised arcsinh
     space; the head is parameter-free (cumsum-softplus => monotone).
  5. predict_step keeps the output of the LAST CONTEXT PATCH (it predicts the next 32
     steps) and rescale_predictions maps it back: sinh(z) * scale + loc with the target
     row's stats at the last context step.
  6. interpolate to the requested levels (identity for the 21 native levels) and
     extrapolate tails (none needed: 0.01..0.99 are native).
forward_horizon() below runs 2-5 with autograd on and returns z (normalised), loc, scale.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from t0 import T0Forecaster
from t0.data import VariateType, round_up, time_series_from_array
from t0.model.rollout import RolloutManager
from t0.quantile import get_prob_mass_per_quantile_level
from torch import nn

MODEL_ID = "theforecastingcompany/t0-beta"
MODEL_REVISION = "941e522547ec63f0f2aad57089fa0f5b8498bdf8"
HORIZON = 26
LEVELS = [0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99]
LORA_TARGETS = ("wQKV", "wO")  # time + group attention projections, all 24 layers
HEAD_PREFIXES = ("decoder.", "transformer.out_norm.")


def load_base(device="cpu") -> T0Forecaster:
    return T0Forecaster.from_pretrained(MODEL_ID, revision=MODEL_REVISION).to(device)


# ------------------------------------------------------------------ forward + loss
@dataclass
class HorizonOut:
    z: torch.Tensor  # (B, 32, Q) normalised (arcsinh) quantiles
    loc: torch.Tensor  # (B,)
    scale: torch.Tensor  # (B,)

    def data(self) -> torch.Tensor:
        """Back to EUR/MWh exactly as CausalScaler._apply_inverse_scaling (use_arcsinh)."""
        return torch.sinh(self.z.float()) * self.scale[:, None, None] + self.loc[:, None, None]

    def normalise(self, y: torch.Tensor) -> torch.Tensor:
        return torch.arcsinh((y - self.loc[:, None]) / self.scale[:, None])


def _registry():
    p = str(Path(__file__).resolve().parent)
    if p not in sys.path:
        sys.path.insert(0, p)
    import cov_rows as R

    return R


def model_input(prices, fut, hist, device):
    """The TimeSeries predict() sees: future-only = the array API (time_series_from_array,
    as production / cov_rows.predict); with HISTORICAL rows = cov_rows.to_timeseries
    (target, futures, historicals; horizon of historical rows NaN -> MISSING, and
    prepare_rollout_buffer turns every non-future forecast cell into PAD)."""
    if hist is None:
        ts, _ = time_series_from_array(np.asarray(prices, np.float32), HORIZON, device,
                                       None if fut is None else np.asarray(fut, np.float32))
        return ts
    R = _registry()
    return R.to_timeseries(np.asarray(prices, np.float32), None if fut is None else np.asarray(fut, np.float32),
                           np.asarray(hist, np.float32)).to(device)


def predict_batch(model: T0Forecaster, b: dict) -> torch.Tensor:
    """predict() on a collated batch, exactly as cov_rows.predict: (B, HORIZON, 21)."""
    if b.get("hist") is None:
        kw = {} if b["fut"] is None else {"future_covariates": b["fut"]}
        return model.predict(b["prices"], horizon=HORIZON, quantile_levels=LEVELS, **kw).quantiles.float()
    device = next(model.parameters()).device
    ts = model_input(b["prices"], b["fut"], b["hist"], device)
    return model.predict(ts, horizon=HORIZON, quantile_levels=LEVELS).quantiles.float()


def forward_horizon(model: T0Forecaster, prices, fut, device, hist=None) -> HorizonOut:
    """Differentiable twin of predict(prices, HORIZON, future_covariates=fut): the same
    TimeSeries, buffer, scaler and patch selection, without inference_mode."""
    return forward_horizon_ts(model, model_input(prices, fut, hist, device))


def forward_horizon_ts(model: T0Forecaster, ts) -> HorizonOut:
    ctx_len = model.patcher.context_end(ts)
    rm = RolloutManager(model)
    buf = rm.prepare_rollout_buffer(ts, HORIZON, ctx_len)
    p = model.patch_size
    cw = round_up(ctx_len, p)
    hz = min(round_up(HORIZON, p), model.max_horizon)
    window = buf.time_slice(0, cw + hz)
    scaled, ls = model.scaler.scale_input(window)
    out = model(scaled)  # (V, patches, p, Q)
    cp = (window.seq_len - hz) // p
    tgt = window.variate_type[:, -1] == VariateType.TARGET
    z = out[tgt, cp - 1 : cp - 1 + hz // p].flatten(1, 2)
    # rescale uses the stats at each patch's last step (_subsample_to_fcds): cw - 1
    loc = ls.loc[tgt, cw - 1].float()
    scale = ls.scale[tgt, cw - 1].float()
    return HorizonOut(z=z, loc=loc, scale=scale)


def level_weights(levels=LEVELS, device="cpu") -> torch.Tensor:
    """Trapezoidal probability mass per level (Chronos-2 / t0), normalised to sum 1."""
    return get_prob_mass_per_quantile_level(torch.tensor(levels, dtype=torch.float32)).to(device)


def cell_weights(mask, hour_w, renorm=True):
    """Per-cell weights (B, H): hour_w on the masked cells, 0 elsewhere. renorm: divided
    by their mean over the masked cells (mean 1 over the batch); else used as given."""
    m = mask.to(hour_w.dtype)
    hw = hour_w * m
    return hw / (hw.sum() / m.sum().clamp(min=1.0)) if renorm else hw


def weighted_pinball(q, y, mask, w, levels=LEVELS, hour_w=None, renorm=True):
    """sum_q 2 w_q rho_q(y - q_q), averaged over the masked (sample, hour) cells.
    q (B, H, Q), y (B, H), mask (B, H) bool. With w = 1/Q this is 2x the plain mean pinball.
    hour_w (B, H): optional per-hour weights (cell_weights); None = unweighted."""
    tau = torch.tensor(levels, dtype=q.dtype, device=q.device)
    e = y[..., None] - q
    rho = torch.maximum(tau * e, (tau - 1) * e)
    per = 2.0 * (rho * w).sum(-1)
    m = mask.to(q.dtype)
    if hour_w is None:
        return (per * m).sum() / m.sum().clamp(min=1.0)
    cw = cell_weights(mask, hour_w.to(q.dtype), renorm)
    return (per * cw).sum() / m.sum().clamp(min=1.0)


def plain_pinball(q, y, mask, levels=LEVELS, hour_w=None):
    """Mean pinball over the levels (score_cov.pinball), averaged over masked cells.
    hour_w (B, H): optional per-hour weights, used as given (no renormalisation)."""
    tau = torch.tensor(levels, dtype=q.dtype, device=q.device)
    e = y[..., None] - q
    rho = torch.maximum(tau * e, (tau - 1) * e).mean(-1)
    m = mask.to(q.dtype)
    if hour_w is not None:
        return (rho * m * hour_w.to(q.dtype)).sum() / m.sum().clamp(min=1.0)
    return (rho * m).sum() / m.sum().clamp(min=1.0)


def batch_loss(model, batch, device, space="scaled", w=None, hour_w=None, renorm=True):
    """Loss on the first HORIZON steps (the 6 padding steps of the 32-wide patch are never
    scored); mask = the batch's loss_mask (24 kept hours by default). hour_w (B, HORIZON):
    optional per-hour weights, by default normalised to mean 1 over the masked cells."""
    out = forward_horizon(model, batch["prices"], batch["fut"], device, batch.get("hist"))
    y = torch.as_tensor(batch["y"], device=device)
    mask = torch.as_tensor(batch["loss_mask"], device=device)
    y = torch.nan_to_num(y)
    w = level_weights(device=device) if w is None else w
    hw = None if hour_w is None else torch.as_tensor(hour_w, device=device)
    if space == "scaled":
        q = out.z[:, :HORIZON].float()
        loss = weighted_pinball(q, out.normalise(y), mask, w, hour_w=hw, renorm=renorm)
    else:
        loss = weighted_pinball(out.data()[:, :HORIZON], y, mask, w, hour_w=hw, renorm=renorm)
    return loss, out


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    """W x + (alpha / r) B A dropout(x); A kaiming-uniform, B = 0 (peft's default init),
    so the wrapped model starts exactly at the base model."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float):
        super().__init__()
        self.base = base
        self.r, self.alpha = r, alpha
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.t() @ self.lora_B.t()) * self.scaling

    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        lin = lin.to(self.base.weight.device, self.base.weight.dtype)
        with torch.no_grad():
            lin.weight.copy_(self.base.weight + self.scaling * (self.lora_B @ self.lora_A))
            if self.base.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin


def _named_linears(model, targets):
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in targets:
            yield name, mod


def _set_module(model, name, new):
    parent, _, leaf = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, leaf, new)


def add_lora(model, r, alpha, dropout, targets=LORA_TARGETS, impl="minimal"):
    if impl == "peft":
        from peft import LoraConfig, inject_adapter_in_model

        cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(targets), bias="none")
        inject_adapter_in_model(cfg, model)
        return model
    for name, mod in list(_named_linears(model, targets)):
        _set_module(model, name, LoRALinear(mod, r, alpha, dropout))
    return model


def lora_state(model) -> dict[str, torch.Tensor]:
    """Impl-independent {module.lora_A/B: tensor}: peft's lora_A.default.weight (r, in) and
    lora_B.default.weight (out, r) map onto the minimal wrapper's A (r, in), B (out, r)."""
    sd = {}
    for k, v in model.state_dict().items():
        if ".lora_A" in k or ".lora_B" in k:
            mod = k.split(".lora_")[0].removesuffix(".base_layer")
            ab = "lora_A" if ".lora_A" in k else "lora_B"
            sd[f"{mod}.{ab}"] = v.detach().cpu().clone()
    return sd


def merge_lora(model, sd: dict, r: int, alpha: float):
    """Fold saved A/B into the base Linear weights: the model is a plain T0Forecaster again
    and inference goes through the unchanged predict() path."""
    scaling = alpha / r
    mods = {k.rsplit(".", 1)[0] for k in sd}
    with torch.no_grad():
        for m in mods:
            lin = model.get_submodule(m)
            A = sd[f"{m}.lora_A"].to(lin.weight)
            B = sd[f"{m}.lora_B"].to(lin.weight)
            lin.weight.add_(scaling * (B @ A))
    return len(mods)


# ------------------------------------------------------------------ modes
def setup_mode(model, mode, lora_r=8, lora_alpha=16, lora_dropout=0.05, targets=LORA_TARGETS,
               impl="minimal"):
    """Freeze everything, then unfreeze per mode. Returns the trainable parameters.
    head: the decoder ResidualBlock (embed -> 32 x 21 quantile outputs) + the final RMSNorm;
          the QuantileHead itself has no parameters (cumsum-softplus transform).
    lora: LoRA on the attention projections (wQKV, wO) of all 24 layers.
    full: every parameter."""
    for p in model.parameters():
        p.requires_grad_(mode == "full")
    if mode == "head":
        for n, p in model.named_parameters():
            if n.startswith(HEAD_PREFIXES):
                p.requires_grad_(True)
    elif mode == "lora":
        add_lora(model, lora_r, lora_alpha, lora_dropout, targets, impl)
        for n, p in model.named_parameters():
            p.requires_grad_("lora_" in n)
    elif mode != "full":
        raise ValueError(mode)
    return [p for p in model.parameters() if p.requires_grad]


def trainable_state(model, mode) -> dict[str, torch.Tensor]:
    if mode == "lora":
        return lora_state(model)
    sd = model.state_dict()
    if mode == "head":
        return {k: v.detach().cpu().clone() for k, v in sd.items() if k.startswith(HEAD_PREFIXES)}
    return {k: v.detach().cpu().clone() for k, v in sd.items()}


def save_checkpoint(path, model, mode, meta: dict):
    torch.save({"mode": mode, "meta": meta, "state": trainable_state(model, mode)}, path)


def load_checkpoint(model, path, _depth=0):
    """Apply a head/lora/full checkpoint to a freshly loaded base model (LoRA merged).
    A head/lora checkpoint trained on top of a warm start (--init-checkpoint) names the
    weights under its trainable state in meta["base_checkpoint"]; that chain is applied
    first. Older checkpoints have none (= the pretrained base)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mode, st, meta = ck["mode"], ck["state"], ck["meta"]
    pre = ""
    base = meta.get("base_checkpoint")
    if base:
        if _depth > 8:
            raise RuntimeError(f"base_checkpoint chain too deep at {path}")
        _, binfo = load_checkpoint(model, base, _depth + 1)
        pre = f"[base {base}: {binfo}] + "
    if mode == "lora":
        n = merge_lora(model, st, meta["lora_r"], meta["lora_alpha"])
        info = f"lora merged into {n} Linear layers"
    else:
        _missing, unexpected = model.load_state_dict(st, strict=(mode == "full"))
        if unexpected:
            raise RuntimeError(f"unexpected keys {unexpected[:5]}")
        info = f"{mode}: {len(st)} tensors loaded"
    return ck, pre + info


def warm_start(model, path, train_mode, lora_r, lora_alpha):
    """--init-checkpoint, applied to the base model BEFORE setup_mode.
      full init       -> its weights are the starting point of any mode;
      head init       -> its base chain + its decoder/norm tensors;
      lora init       -> merged into the weights (head/full training), or, when training
                         LoRA again with the same r/alpha, the adapter itself continues:
                         its base chain is loaded and its A/B are copied into the fresh
                         adapter by load_lora_state after setup_mode.
    Returns (base_checkpoint for the new run's meta, lora state to continue or None, info).
    base_checkpoint: what eval must load under the new run's best.pt (a full best.pt is
    self-contained: None)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck["meta"]
    if ck["mode"] == "lora" and train_mode == "lora":
        if (int(meta["lora_r"]), float(meta["lora_alpha"])) != (int(lora_r), float(lora_alpha)):
            raise SystemExit(f"--init-checkpoint LoRA r/alpha {meta['lora_r']}/{meta['lora_alpha']} "
                             f"!= --lora-r/--lora-alpha {lora_r}/{lora_alpha}")
        base = meta.get("base_checkpoint")
        info = "lora adapter continued"
        if base:
            _, binfo = load_checkpoint(model, base)
            info += f" on [base {base}: {binfo}]"
        return base, ck["state"], info
    _, info = load_checkpoint(model, path)
    return (None if train_mode == "full" else str(path)), None, info


def load_lora_state(model, sd: dict):
    """Copy saved {module.lora_A/B} into the adapter added by setup_mode (minimal or peft)."""
    with torch.no_grad():
        for k, v in sd.items():
            mod, ab = k.rsplit(".", 1)
            sub = model.get_submodule(mod)
            tgt = getattr(sub, ab)
            p = tgt if isinstance(tgt, nn.Parameter) else tgt["default"].weight
            if p.shape != v.shape:
                raise SystemExit(f"LoRA shape mismatch at {k}: {tuple(p.shape)} vs {tuple(v.shape)}")
            p.copy_(v.to(p))
    return len(sd)


def n_params(params) -> int:
    return sum(p.numel() for p in params)
