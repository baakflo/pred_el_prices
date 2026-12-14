"""Inference of a fine-tuned t0-beta over the evaluation window, as cov_rows arm B0.

Loads base + checkpoint (head/full state, or LoRA merged into the base weights, so the
model is a plain T0Forecaster), then reuses cov_rows.Inputs / build_day / predict on the
evaluation inputs (runs/t0-cov/inputs) with context 8192, batching by --batch-rows: output
t0ft_<name>.parquet (UTC hour index "time", delivery_day, q01..q99, median), skipped when
present (resumable), run_meta.json merged.

--checkpoint none = the zero-shot base; --compare <parquet> prints max |diff| on the
shared hours (correctness anchor: none vs a stored zero-shot parquet).
--rows: the covariate rows, resolved by data_ft.resolve_rows (cov_rows arm, ALL, FK,
NOFUEL, or row ids; default B0); batch = batch_rows // (rows + 1). A checkpoint trained on
other rows is refused (checkpoints without rows_resolved = B0); fuel rows that FAIL the
input diag checks are refused.

Usage (t0 venv, from the repo root):
  python research/t0ft/eval_ft.py --checkpoint runs/t0-ft/train/lora_r8_lr3e-5/best.pt --out runs/t0-ft/eval
  python research/t0ft/eval_ft.py --checkpoint none --name B0check --start 2025-09-01 --end 2025-09-02 \
      --compare runs/t0-ft/eval/t0ft_zeroshot.parquet --out runs/t0-ft/smoke
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cov_rows as R
import data_ft as D
import ft_model as F


def compare(out: pd.DataFrame, ref_path: Path) -> dict:
    ref = pd.read_parquet(ref_path)
    idx = out.index.intersection(ref.index)
    d = (out.loc[idx, R.Q_NAMES].astype(float) - ref.loc[idx, R.Q_NAMES].astype(float)).abs()
    return {"reference": str(ref_path), "hours": len(idx), "max_abs_diff": float(d.to_numpy().max()),
            "mean_abs_diff": float(d.to_numpy().mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("runs/t0-cov/inputs"))
    ap.add_argument("--checkpoint", required=True, help="path to best.pt, or 'none'")
    ap.add_argument("--name", default=None, help="default: checkpoint's run directory name")
    ap.add_argument("--out", type=Path, default=Path("runs/t0-ft/eval"))
    ap.add_argument("--start", default="2025-09-01")
    ap.add_argument("--end", default="2026-09-24")
    ap.add_argument("--context", type=int, default=R.CONTEXT)
    ap.add_argument("--batch-rows", type=int, default=96)
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--compare", type=Path, default=None)
    ap.add_argument("--rows", default="B0", help="cov_rows arm, ALL, FK, NOFUEL, or comma list of row ids")
    ap.add_argument("--allow-rows-mismatch", action="store_true")
    ap.add_argument("--allow-in-sample", action="store_true")
    a = ap.parse_args()
    rows = D.resolve_rows(a.rows)

    name = a.name or ("zeroshot" if a.checkpoint == "none" else Path(a.checkpoint).parent.name)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"t0ft_{name}.parquet"
    meta_path = a.out / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"variants": {}}
    if path.exists() and not a.force:
        print(f"{path.name} exists, skipped (--force to redo)", flush=True)
        if a.compare:
            print(json.dumps(compare(pd.read_parquet(path), a.compare)))
        return
    if a.threads:
        torch.set_num_threads(a.threads)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    t = time.perf_counter()
    model = F.load_base("cpu")
    info, ck_meta = "zero-shot base", {}
    if a.checkpoint != "none":
        ck, info = F.load_checkpoint(model, a.checkpoint)
        ck_meta = {k: ck["meta"].get(k) for k in ("mode", "lr", "lora_r", "lora_alpha", "step", "val_pinball",
                                                   "context", "horizon_res", "zones", "loss_space",
                                                   "rows_resolved", "zone_rows", "init_checkpoint",
                                                   "base_checkpoint", "tight_weight", "seed")}
        trained = ck["meta"].get("rows_resolved") or D.B0_ROWS
        if trained != rows and not a.allow_rows_mismatch:
            raise SystemExit(f"checkpoint trained on rows {trained}, eval --rows {rows}")
        # no forecast for a day the checkpoint took gradient steps on (refit: train < 2025-10-01)
        ck_meta["cutoffs"] = ck["meta"].get("cutoffs")
        vs = (ck_meta["cutoffs"] or {}).get("val_start") or str(D.VAL_START)
        if D.ts_utc(a.start) < D.ts_utc(vs) and not a.allow_in_sample:
            raise SystemExit(f"--start {a.start} is before the checkpoint's validation start {vs}: "
                             "in-sample days (--allow-in-sample to override)")
    model = model.to(device).eval()
    print(f"model + {info} on {device} in {time.perf_counter() - t:.1f} s", flush=True)

    inp = R.Inputs(a.inputs)
    blocked = sorted(set(rows) & inp.failed_cols)
    if blocked:
        raise SystemExit(f"rows {blocked} FAIL the fuel diag checks")
    days = pd.date_range(pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end, tz="UTC"), freq="D")
    built, skipped = [], {}
    for day in days:
        try:
            p, f, h, hours, keep, _ = R.build_day(inp, rows, day, a.context, False)
        except RuntimeError as e:
            skipped[f"{day:%Y-%m-%d}"] = str(e)
            continue
        built.append((day, p, f, h, hours, keep))
    bs = max(1, a.batch_rows // (len(rows) + 1))
    t = time.perf_counter()
    frames = []
    for i in range(0, len(built), bs):
        chunk = built[i : i + bs]
        q = R.predict(model, chunk)
        for (day, *_, hours, keep), qd in zip(chunk, q, strict=True):
            fr = pd.DataFrame(qd[keep], index=hours, columns=R.Q_NAMES)
            fr.insert(0, "delivery_day", day)
            frames.append(fr)
        print(f"{name}: {min(i + bs, len(built))}/{len(built)} days", flush=True)
    secs = time.perf_counter() - t
    out = pd.concat(frames)
    out["median"] = out["q50"]
    out.index.name = "time"
    out.to_parquet(path)
    rec = {"checkpoint": str(a.checkpoint), "load_info": info, "checkpoint_meta": ck_meta,
           "model_revision": F.MODEL_REVISION, "tfc_t0": version("tfc-t0"), "torch": torch.__version__,
           "device": device, "context": a.context, "rows": rows, "window": [a.start, a.end], "days": len(built),
           "skipped": skipped, "batch_size": bs, "predict_s": round(secs, 1)}
    if a.compare:
        rec["compare"] = compare(out, a.compare)
        print(json.dumps(rec["compare"]), flush=True)
    meta["variants"][name] = rec
    meta_path.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(f"{name}: {len(built)} days in {secs:.1f} s -> {path}", flush=True)


if __name__ == "__main__":
    main()
