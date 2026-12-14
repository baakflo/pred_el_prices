#!/usr/bin/env bash
# Fuel-free arms of the s4_ALL_full_lr3e-6 fine-tune, on a GPU machine:
#   D1  = s4_NOFUEL_full_lr3e-6       rows NOFUEL (ALL without ttf, eua), same origins as ALL
#   D1w = s4_NOFUEL_full_lr3e-6_tw3   D1 + tight-hour weight in the training and validation loss
# Everything else as s4_ALL_full_lr3e-6 (seed 20261103, full, lr 3e-6, batch 4 x accum 2,
# context 8192, 3000 steps max, val every 100 steps on all 183 val days, patience 6).
#
# Expects in $ROOT (default /workspace/pred_el_prices):
#   research/t0ft/*.py, research/t0ft/requirements.txt
#   runs/t0-ft/inputs_nofuel/{train_wide.parquet,train_cov.parquet,res_stats.json}
#   runs/t0-cov/inputs_nofuel/{wide.parquet,own_res.parquet,diag.json}
# (both folders written by research/t0ft/strip_fuels.py)
#
# After each run: evaluation on 2025-09-01..2026-09-24 (the stored evaluation window), then
# runs_done/<run>/ gets the forecasts, run_meta.json, log.jsonl, done.json, eval_meta.json
# and a DONE marker. The best checkpoint stays at ckpt/<run>_best.pt.
# A run with runs_done/<run>/DONE is skipped, so the script can be restarted.
#
# Run:  nohup bash research/t0ft/pod_d.sh > /dev/null 2>&1 &
#       tail -f logs/pod_d.log            ("pod_d-done" at the end)
# Env:  T0FT_ROOT, T0FT_PY (python with torch + tfc-t0; default a venv at /workspace/t0env),
#       T0FT_TORCH (torch pin for that venv, default torch==2.11.0, the s4_ALL version),
#       T0FT_TIGHT_W (D1w weight, default 3), T0FT_RUNS (default "D1 D1w")
set -uo pipefail
ROOT="${T0FT_ROOT:-/workspace/pred_el_prices}"
cd "$ROOT" || exit 1
mkdir -p logs runs_done ckpt runs/t0-ft/train runs/t0-ft/eval_d
exec >> logs/pod_d.log 2>&1
echo "=== $(date -u) pod_d start"
if ! command -v nvidia-smi > /dev/null; then echo "no GPU: refusing to train on CPU"; exit 1; fi
nvidia-smi --query-gpu=name,memory.total --format=csv

PY="${T0FT_PY:-/workspace/t0env/bin/python}"
if [ ! -x "$PY" ]; then
  python3 -m venv --system-site-packages /workspace/t0env || exit 1
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install "${T0FT_TORCH:-torch==2.11.0}" --index-url https://download.pytorch.org/whl/cu128 || exit 1
  "$PY" -m pip install -r research/t0ft/requirements.txt || exit 1
fi
"$PY" -c "import torch, t0; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || exit 1
"$PY" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" \
  || { echo "torch sees no GPU: refusing to run on CPU"; exit 1; }

IN=runs/t0-ft/inputs_nofuel
EV=runs/t0-cov/inputs_nofuel
ROWS=NOFUEL
TW="${T0FT_TIGHT_W:-3}"
# s4_ALL_full_lr3e-6 as run (its run_meta.json), with the fuel-free rows on ALL's origins
COMMON="--inputs $IN --mode full --lr 3e-6 --rows $ROWS --train-start 2021-10-20 --seed 20261103 \
  --steps 3000 --batch 4 --accum 2 --context 8192 --warmup 100 --val-every 100 --val-n 0 \
  --val-batch 16 --patience 6 --horizon-res mixed --res-bias 0.037"

# anchors: no-leak + equivalence with the evaluation-day builder; origins equal to ALL's
"$PY" research/t0ft/data_ft.py selftest --inputs $IN --eval-inputs $EV --zones DE --rows $ROWS \
  --train-start 2021-10-20 || { echo "selftest FAILED"; exit 1; }
"$PY" - "$IN" <<'EOF' || { echo "origin check FAILED"; exit 1; }
import sys
from pathlib import Path
sys.path.insert(0, "research/t0ft")
import data_ft as D
c = D.FTDataset(Path(sys.argv[1]), rows="NOFUEL", train_start="2021-10-20", res_bias=0.037).counts()["DE"]
print("origins", c)
assert (c["train"], c["val"], c["train_own_res"], c["first"]) == (1259, 183, 304, "2021-10-20 00:00:00+00:00"), c
EOF

run_arm() {
  local name=$1; shift
  local out=runs/t0-ft/train/$name done_dir=runs_done/$name ck=ckpt/${name}_best.pt
  local ev=runs/t0-ft/eval_d/$name
  if [ -f "$done_dir/DONE" ]; then echo "$name: DONE exists, skipped"; return 0; fi
  echo "=== $(date -u) train $name: $*"
  "$PY" research/t0ft/train_ft.py $COMMON "$@" --out "$out" || { echo "train $name FAILED"; return 1; }
  [ -f "$out/best.pt" ] && mv "$out/best.pt" "$ck"
  mkdir -p "$done_dir"
  if [ -f "$ck" ]; then
    echo "=== $(date -u) eval $name"
    "$PY" research/t0ft/eval_ft.py --inputs $EV --checkpoint "$ck" --name "$name" --rows $ROWS \
      --out "$ev" --batch-rows 384 || { echo "eval $name FAILED"; return 1; }
    [ -f "$ev/t0ft_$name.parquet" ] || { echo "eval $name wrote no parquet"; return 1; }
    mv "$ev/t0ft_$name.parquet" "$done_dir/"
    mv "$ev/run_meta.json" "$done_dir/eval_meta.json"
  else
    echo "$name: no val improvement over zero-shot, no checkpoint, no forecasts" | tee "$done_dir/NO_BEST"
  fi
  mv "$out/run_meta.json" "$out/log.jsonl" "$done_dir/"
  cp "$out/done.json" "$done_dir/"
  touch "$done_dir/DONE"
  echo "$name: results in $done_dir, checkpoint $ck"
  df -h . | tail -1
}

for arm in ${T0FT_RUNS:-D1 D1w}; do
  case $arm in
    D1) run_arm s4_NOFUEL_full_lr3e-6 ;;
    D1w) run_arm "s4_NOFUEL_full_lr3e-6_tw$TW" --tight-weight "$TW" ;;
    *) echo "unknown arm $arm, skipped" ;;
  esac
done
echo "=== $(date -u) pod_d-done"
