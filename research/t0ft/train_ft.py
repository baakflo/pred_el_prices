"""Fine-tune t0-beta on day-ahead prices.

Modes: head (decoder + final norm, ~2.8 M params), lora (LoRA on wQKV/wO of all 24
layers; r, alpha flags), full (all 256 M). AdamW, linear warmup + cosine decay, grad
clipping, bf16 (or fp16 + GradScaler) autocast on CUDA, fp32 on CPU, gradient accumulation,
seeded sampling, early stopping on the internal-validation pinball (DE 2025-04-01..09-30,
never in a gradient step) evaluated every --val-every steps on a fixed val subset.
Checkpoint best.pt = trainable state only for head/lora (MBs; LoRA merged at load), full
state for full (~1 GB, best only). log.jsonl: step, train loss, val pinball, lr, time.
Resumable: last.pt (head/lora; full only with --save-last) is picked up by a rerun with
the same --out; done.json marks a finished run (rerun = skip).

Loss (t0 / Chronos-2): sum_q 2 w_q rho_q(y - q_q) over the 21 native levels, w_q the
trapezoidal masses, on the 24 kept UTC hours of D (--loss-hours 26: all horizon steps),
by default in the model's normalised space (--loss-space scaled: y -> arcsinh((y - loc) /
scale) with the same context stats predict() de-normalises with), or in EUR (data).
Validation always reports the EUR mean pinball over the 21 levels (score_cov's metric).

Covariate rows and warm starts:
  --rows R          covariate rows (cov_rows arm, ALL, FK, NOFUEL, or row ids; default
                    B0 = [rl, hol]); see data_ft's docstring.
  --zone-rows M     pooled runs: DE-only rows of neighbour samples fully MISSING (default)
                    or the sample dropped.
  --init-checkpoint warm start before training (ft_model.warm_start): a full checkpoint's
                    weights / a head checkpoint (on its base) / a LoRA checkpoint merged into
                    the weights, or, training LoRA again with the same r/alpha, its adapter
                    continued. Step 0 then evaluates the init point (best.pt only if a later
                    step beats it). A head/lora best.pt records meta["base_checkpoint"], which
                    load_checkpoint applies first (keep that file next to the run for eval).

Tight-hour weights:
  --tight-weight W  scored hours whose residual-load tightness percentile is >= 0.95
                    (data_ft.FTDataset.tight_pct) get weight W, the others 1. In training
                    the weights are normalised to mean 1 over the masked cells of each
                    micro-batch; in validation (val_pinball, the early-stopping criterion,
                    and val_loss) to mean 1 over all validation cells. val_pinball_plain
                    logs the unweighted value. Default 1.0: no weights, unchanged behaviour.

Extra modes:
  --check N   consistency: training forward + loss vs predict() on N val samples; exit
  --bench K   K timed train steps + activation / optimizer memory accounting; exit

Usage (t0 venv, from the repo root):
  python research/t0ft/train_ft.py --inputs runs/t0-ft/inputs --out runs/t0-ft/train/lora_r8_lr3e-5 \
      --mode lora --lr 3e-5 --steps 3000 --batch 8 --context 8192
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_ft as D
import ft_model as F


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("runs/t0-ft/inputs"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["head", "lora", "full"], default="lora")
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-targets", default=",".join(F.LORA_TARGETS))
    ap.add_argument("--lora-impl", choices=["minimal", "peft"], default="minimal")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dropout", choices=["auto", "on", "off"], default="auto",
                    help="model.train() dropout (0.1, pretraining value); auto = off for head")
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "none"], default="auto")
    ap.add_argument("--seed", type=int, default=20261103)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--loss-space", choices=["scaled", "data"], default="scaled")
    ap.add_argument("--loss-hours", type=int, choices=[24, 26], default=24)
    ap.add_argument("--zones", nargs="+", default=["DE"])
    ap.add_argument("--de-weight", type=float, default=1.0, help="sampling weight of DE vs 1 per neighbour sample")
    ap.add_argument("--horizon-res", choices=["tso", "own", "mixed"], default="mixed")
    ap.add_argument("--res-noise", type=float, default=None, help="sigma; default = measured (res_stats.json)")
    ap.add_argument("--res-bias", type=float, default=0.0,
                    help="relative shift of TSO-sourced horizon RES (own RES vs TSO: +0.037)")
    ap.add_argument("--rows", default="B0",
                    help="covariate rows: cov_rows arm (B0, F_all, K_cal, N_sum, S2, ...), ALL, FK, "
                    "NOFUEL, or a comma list of row ids; B0 = [rl, hol]")
    ap.add_argument("--tight-weight", type=float, default=1.0,
                    help="weight of scored hours with residual-load tightness >= 0.95 in the training "
                    "and validation loss (normalised to mean 1); 1.0 = unweighted")
    ap.add_argument("--zone-rows", choices=["missing", "drop"], default="missing",
                    help="neighbour samples and DE-only rows: fully MISSING row, or drop the sample")
    ap.add_argument("--init-checkpoint", default=None,
                    help="warm start from a head/lora/full best.pt (see ft_model.warm_start)")
    ap.add_argument("--train-start", default=None)
    ap.add_argument("--train-end", default=None,
                    help="refit cutoff (last hour any sample may touch), e.g. 2026-03-31T23:00; "
                    "default 2025-09-30 23:00; the --inputs dir must not reach past it")
    ap.add_argument("--val-start", default=None, help="internal validation start (default 2025-04-01)")
    ap.add_argument("--val-end", default=None, help="internal validation end (default --train-end)")
    ap.add_argument("--exclude", action="append", default=[], help="YYYY-MM-DD:YYYY-MM-DD, repeatable")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-n", type=int, default=64, help="fixed DE val subset (evenly spaced); 0 = all")
    ap.add_argument("--val-batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=6, help="evals without improvement")
    ap.add_argument("--min-delta", type=float, default=0.0)
    ap.add_argument("--save-last", action="store_true", help="also save last.pt in full mode (~3 GB)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--overfit", type=int, default=0,
                    help="debug: train on the first N train origins only, without RES noise")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="debug: leave after this many steps of THIS process without done.json (resume test)")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--bench", type=int, default=0)
    return ap.parse_args(argv)


def amp_ctx(a, device):
    if device.type != "cuda" or a.amp == "none":
        return contextlib.nullcontext, None
    dt = torch.bfloat16 if a.amp in ("auto", "bf16") and torch.cuda.is_bf16_supported() else torch.float16
    if a.amp == "fp16":
        dt = torch.float16
    return (lambda: torch.autocast("cuda", dtype=dt)), dt


def lr_at(step, a):
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = (step - a.warmup) / max(1, a.steps - a.warmup)
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def val_subset(ds, n):
    va = ds.split("val", "DE")
    if n and n < len(va):
        va = [va[int(i)] for i in np.linspace(0, len(va) - 1, n).round()]
    return [ds.sample(o, noise=True) for o in va]  # noise (if any) seeded per day: fixed


def val_weight_scale(val) -> float | None:
    """Mean raw hour weight over all validation cells (keep, finite y); None = unweighted."""
    if not val or val[0].get("hour_w") is None:
        return None
    return float(np.concatenate([s["hour_w"][s["keep"] & np.isfinite(s["y"])] for s in val]).mean())


@torch.no_grad()
def evaluate(model, val, device, a, autocast):
    """(val_pinball, val_loss, val_pinball_plain). With hour weights, val_pinball and
    val_loss are weighted (mean 1 over all validation cells) and val_pinball_plain is the
    unweighted pinball; without, val_pinball_plain is None."""
    was = model.training
    model.eval()
    scale = val_weight_scale(val)
    pb, pb_plain, ls, n = 0.0, 0.0, 0.0, 0
    for i in range(0, len(val), a.val_batch):
        b = D.collate(val[i : i + a.val_batch])
        hw = None if scale is None else torch.as_tensor(b["hour_w"] / scale, device=device)
        with autocast():
            loss, out = F.batch_loss(model, b, device, a.loss_space, hour_w=hw, renorm=False)
        q = out.data()[:, : F.HORIZON]
        y = torch.nan_to_num(torch.as_tensor(b["y"], device=device))
        keep = torch.as_tensor(b["keep"], device=device) & torch.isfinite(torch.as_tensor(b["y"], device=device))
        k = int(keep.sum())
        pb += float(F.plain_pinball(q, y, keep, hour_w=hw)) * k
        if hw is not None:
            pb_plain += float(F.plain_pinball(q, y, keep)) * k
        ls += float(loss) * len(b["y"])
        n += k
    model.train(was)
    return pb / max(n, 1), ls / len(val), (None if scale is None else pb_plain / max(n, 1))


def consistency(model, ds, a, device):
    """predict() (inference_mode) vs the differentiable forward on the same samples."""
    va = ds.split("val", "DE")[: a.check]
    ss = [ds.sample(o, noise=False) for o in va]
    b = D.collate(ss)
    model.eval()
    fc = F.predict_batch(model, b)
    loss_s, out = F.batch_loss(model, b, device, "scaled")
    q = out.data()[:, : F.HORIZON]
    y = torch.as_tensor(b["y"], device=device)
    keep = torch.as_tensor(b["keep"], device=device)
    w = F.level_weights(device=device)
    res = {
        "samples": [str(o.day.date()) for o in va], "context": a.context, "rows": ds.rows,
        "max_abs_quantile_diff_eur": float((q.detach() - fc).abs().max()),
        "pinball21_predict_eur": float(F.plain_pinball(fc, y, keep)),
        "pinball21_train_forward_eur": float(F.plain_pinball(q.detach(), y, keep)),
        "weighted_loss_predict_eur": float(F.weighted_pinball(fc, y, keep, w)),
        "weighted_loss_train_forward_eur": float(F.weighted_pinball(q.detach(), y, keep, w)),
        "weighted_loss_scaled_space": loss_s.item(),
        "weighted_loss_scaled_space_from_predict": float(
            F.weighted_pinball(torch.arcsinh((fc - out.loc[:, None, None]) / out.scale[:, None, None]),
                               out.normalise(y), keep, w)),
    }
    loss_s.backward()
    g = [p.grad.abs().sum().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
    res["trainable_tensors_with_grad"] = len(g)
    res["grad_abs_sum"] = float(sum(g))
    print(json.dumps(res, indent=1))
    return res


def bench(model, ds, a, device, params, autocast):
    """Timed fwd/bwd + memory accounting (activations = autograd saved tensors)."""
    tr = ds.split("train")
    rng = np.random.default_rng(a.seed)
    saved = {"bytes": 0}
    param_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen = set()

    def pack(t):
        # activations only: skip weights (frozen or not), count each storage once
        st = t.untyped_storage()
        ptr = st.data_ptr()
        if ptr not in param_ptrs and ptr not in seen:
            seen.add(ptr)
            saved["bytes"] += st.nbytes()
        return t

    b = D.collate([ds.sample(tr[i], rng) for i in rng.choice(len(tr), a.batch)])
    model.train(a.dropout != "off")
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t), autocast():
        loss, _ = F.batch_loss(model, b, device, a.loss_space)
    loss.backward()
    model.zero_grad(set_to_none=True)
    opt = torch.optim.AdamW(params, lr=a.lr)
    times = []
    for _ in range(a.bench + 1):
        b = D.collate([ds.sample(tr[i], rng) for i in rng.choice(len(tr), a.batch)])
        t = time.perf_counter()
        with autocast():
            loss, _ = F.batch_loss(model, b, device, a.loss_space)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    total = F.n_params(model.parameters())
    ntr = F.n_params(params)
    res = {
        "mode": a.mode, "context": a.context, "batch": a.batch, "rows_per_sample": len(ds.rows) + 1,
        "device": str(device), "threads": torch.get_num_threads(),
        "s_per_step": round(float(np.median(times[1:])), 3), "steps": a.bench,
        "activation_saved_bytes_per_step": saved["bytes"],
        "params_total": total, "params_trainable": ntr,
        "weights_bytes_fp32": total * 4, "grad_plus_adam_bytes_fp32": ntr * 4 * 3,
    }
    if device.type == "cuda":
        res["cuda_max_allocated_bytes"] = torch.cuda.max_memory_allocated()
    print(json.dumps(res, indent=1))
    return res


def main(argv=None):
    a = parse(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "done.json").exists() and not (a.check or a.bench):
        print(f"{a.out}: done.json exists, skipped", flush=True)
        return
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    ds = D.FTDataset(a.inputs, zones=tuple(a.zones), context=a.context, horizon_res=a.horizon_res,
                     res_noise=a.res_noise, res_bias=a.res_bias,
                     train_start=a.train_start, exclude=a.exclude,
                     de_weight=a.de_weight, loss_hours=a.loss_hours,
                     rows=a.rows, zone_rows=a.zone_rows,
                     train_end=a.train_end, val_start=a.val_start, val_end=a.val_end,
                     tight_weight=a.tight_weight)
    counts = ds.counts()
    print(json.dumps({"counts": counts, "res_noise": ds.res_noise, "res_rho": ds.res_rho,
                      **({"rows": ds.rows, "zone_rows": ds.zone_rows} if ds.extra_rows else {})}), flush=True)
    t_load = time.perf_counter()
    model = F.load_base(device)
    print(f"model loaded in {time.perf_counter() - t_load:.1f} s on {device}", flush=True)
    base_ck, lora_init = None, None
    if a.init_checkpoint:
        base_ck, lora_init, info = F.warm_start(model, a.init_checkpoint, a.mode, a.lora_r, a.lora_alpha)
        model.to(device)
        print(f"--init-checkpoint {a.init_checkpoint}: {info}", flush=True)
    autocast, amp_dtype = amp_ctx(a, device)
    if a.check:
        if lora_init is not None:  # check the warm-start point itself
            F.merge_lora(model, lora_init, a.lora_r, a.lora_alpha)
        for p in model.parameters():  # grads for the check only; no LoRA (starts at base)
            p.requires_grad_(False)
        for n, p in model.named_parameters():
            p.requires_grad_(n.startswith(F.HEAD_PREFIXES))
        consistency(model, ds, a, device)
        return
    params = F.setup_mode(model, a.mode, a.lora_r, a.lora_alpha, a.lora_dropout,
                          tuple(a.lora_targets.split(",")), a.lora_impl)
    if lora_init is not None:
        print(f"LoRA adapter initialised from {a.init_checkpoint}: {F.load_lora_state(model, lora_init)} tensors",
              flush=True)
    model.to(device)
    if a.bench:
        bench(model, ds, a, device, params, autocast)
        return

    meta = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    meta.update({"model_id": F.MODEL_ID, "model_revision": F.MODEL_REVISION, "tfc_t0": version("tfc-t0"),
                 "torch": torch.__version__, "device": str(device), "amp": str(amp_dtype),
                 "params_trainable": F.n_params(params), "params_total": F.n_params(model.parameters()),
                 "counts": counts, "res_noise_sigma": ds.res_noise, "res_noise_rho": ds.res_rho,
                 "rows_resolved": ds.rows, "base_checkpoint": base_ck,
                 "cutoffs": {"train_end": str(ds.train_end), "val_start": str(ds.val_start),
                             "val_end": str(ds.val_end)}})
    if a.tight_weight != 1.0:
        meta["tight"] = {"weight": a.tight_weight, "q": D.TIGHT_Q, "window_days": D.TIGHT_WINDOW_D,
                         "min_days": D.TIGHT_MIN_D,
                         "hour_value": "rl row horizon without RES noise/bias (load rule - origin's RES)",
                         "window_series": "rl row context series (TSO load - TSO RES), D-365 .. D-1 21:00 UTC",
                         "normalisation": "mean 1 over masked cells: per micro-batch (train), "
                         "over all validation cells (val_pinball, val_loss)",
                         "shares": ds.tight_summary()}
    (a.out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    train = ds.split("train")
    if a.overfit:
        train = train[-a.overfit :]
        ds.res_noise = 0.0
    wts = np.array([o.weight for o in train], float)
    wts /= wts.sum()
    val = val_subset(ds, a.val_n)
    dropout_on = a.dropout == "on" or (a.dropout == "auto" and a.mode != "head")
    step, best, bad = 0, float("inf"), 0
    log_path = a.out / "log.jsonl"
    last = a.out / "last.pt"
    keep_last = a.mode != "full" or a.save_last
    if last.exists():
        st = torch.load(last, map_location="cpu", weights_only=False)
        if a.mode == "lora":
            cur = dict(model.named_parameters())
            for k, v in st["state"].items():
                cur[k].data.copy_(v.to(device))
        else:
            model.load_state_dict(st["state"], strict=False)
        opt.load_state_dict(st["opt"])
        step, best, bad = st["step"], st["best"], st["bad"]
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        print(f"resumed from {last} at step {step}, best {best}", flush=True)
    t0 = time.perf_counter()
    if step == 0:
        pb, vl, pbp = evaluate(model, val, device, a, autocast)
        best = pb
        rec = {"step": 0, "val_pinball": round(pb, 4), "val_loss": round(vl, 5), "lr": 0.0,
               "time_s": 0.0, "note": "init checkpoint" if a.init_checkpoint else "zero-shot"}
        if pbp is not None:
            rec["val_pinball_plain"] = round(pbp, 4)
        log_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        print(rec, flush=True)
    model.train(dropout_on)
    acc_loss, acc_n = 0.0, 0
    start_step = step
    while step < a.steps:
        lr = lr_at(step, a)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(a.accum):
            idx = rng.choice(len(train), size=a.batch, p=wts)
            b = D.collate([ds.sample(train[i], rng) for i in idx])
            with autocast():
                loss, _ = F.batch_loss(model, b, device, a.loss_space, hour_w=b.get("hour_w"))
            loss = loss / a.accum
            (scaler.scale(loss) if scaler else loss).backward()
            acc_loss += loss.item() * a.accum
            acc_n += 1
        if scaler:
            scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, a.clip)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % a.val_every == 0 or step == a.steps:
            pb, vl, pbp = evaluate(model, val, device, a, autocast)
            rec = {"step": step, "train_loss": round(acc_loss / max(acc_n, 1), 5), "val_pinball": round(pb, 4),
                   "val_loss": round(vl, 5), "lr": lr, "grad_norm": round(float(gn), 4),
                   "time_s": round(time.perf_counter() - t0, 1)}
            if pbp is not None:
                rec["val_pinball_plain"] = round(pbp, 4)
            acc_loss, acc_n = 0.0, 0
            improved = pb < best - a.min_delta
            if improved:
                best, bad = pb, 0
                F.save_checkpoint(a.out / "best.pt", model, a.mode,
                                  {**meta, "step": step, "val_pinball": pb})
            else:
                bad += 1
            rec["best"] = round(best, 4)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(rec, flush=True)
            if keep_last:
                torch.save({"state": F.trainable_state(model, a.mode) if a.mode != "lora" else
                            {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                            "opt": opt.state_dict(), "step": step, "best": best, "bad": bad,
                            "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}, last)
            if bad >= a.patience:
                print(f"early stop at step {step}: no val improvement in {bad} evals", flush=True)
                break
            if a.stop_after and step - start_step >= a.stop_after:
                print(f"--stop-after: leaving at step {step} (resume with the same command)", flush=True)
                return
    done = {"best_val_pinball": best, "steps": step, "time_s": round(time.perf_counter() - t0, 1),
            "has_best_pt": (a.out / "best.pt").exists()}
    if device.type == "cuda":
        done["cuda_max_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (a.out / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    print("done", done, flush=True)


if __name__ == "__main__":
    main()
