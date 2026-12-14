# t0-beta fine-tuning (tfc-t0 0.5.0, t0-beta @ 941e5225)

Fine-tunes the t0-beta foundation model on German day-ahead prices with covariate rows,
evaluates it on 2025-09-01..2026-09-24 and scores it against the zero-shot model and the
nets + t0 mixes. Commands run from the repo root. Inputs and results live under `runs/`
(not tracked).

| file | env | what |
|---|---|---|
| `cov_rows.py` | GPU venv | row registry (`ROWS`, `ARMS`) and the evaluation-day builder (`Inputs`, `build_day`, `predict`) |
| `cov_series.py` | project | calendar flags, gate-safe fuel settlements, actuals for `build-cov` |
| `data_ft.py` | both | `build` / `build-cov` (project env): training inputs; `FTDataset`: origins, splits, samples, tight-hour weights; `selftest`: no-leak check and equivalence with `build_day` |
| `ft_model.py` | GPU venv | differentiable horizon forward, weighted pinball (optional hour weights), head/lora/full modes, checkpoints |
| `train_ft.py` | GPU venv | training loop with early stopping on the validation pinball |
| `eval_ft.py` | GPU venv | forecasts for the evaluation window, `t0ft_<name>.parquet` |
| `score_ft.py`, `mixlib.py` | project | PIT recalibration, PCHIP to 99 levels, scores, DM tests, M0/M1 mixes (needs `runs/mix-learned/`) |
| `strip_fuels.py` | project | fuel-free copies of the training and evaluation inputs |
| `pod_d.sh` | GPU machine | runs D1, then D1w, evaluates each, collects results in `runs_done/` |

## Row sets

`--rows` takes a `cov_rows.ARMS` name, `ALL` (S2 + F_all + K_cal + N_sum: rl, hol, load,
wind_on, wind_off, solar, ttf, eua, sat, sun, mon, bridge, nb_sum), `FK`, `NOFUEL` (ALL
without ttf and eua, same order, 11 rows) or a comma list of row ids.

## Tight-hour weights (`--tight-weight W`)

A scored hour of day D is tight when its residual-load percentile is >= 0.95. The hour's
value is the sample's own `rl` row over the horizon (TSO load by the load rule minus the
origin's horizon RES, own or TSO, without the RES noise). The reference window is the `rl`
row's context series (TSO load minus TSO RES), UTC days D-365 .. D-1 without D-1 22-23 UTC,
as `qnn_de.trailing_tightness`. Tight hours get weight W, the others 1. Training: weights
normalised to mean 1 over the masked cells of each micro-batch. Validation: `val_pinball`
(the early-stopping criterion) and `val_loss` weighted, normalised to mean 1 over all
validation cells; `val_pinball_plain` logs the unweighted value. W = 1 (default) computes
nothing and gives the unweighted loss.

## D1 and D1w

Both repeat `s4_ALL_full_lr3e-6` with the fuel-free rows on the fuel-free input copies.
`--train-start 2021-10-20` keeps ALL's 1,259 training origins (without it NOFUEL would
start in 2018-12 with 2,312).

```
python research/t0ft/strip_fuels.py
python research/t0ft/train_ft.py --inputs runs/t0-ft/inputs_nofuel --out runs/t0-ft/train/s4_NOFUEL_full_lr3e-6 \
  --mode full --lr 3e-6 --rows NOFUEL --train-start 2021-10-20 --seed 20261103 --steps 3000 --batch 4 --accum 2 \
  --context 8192 --warmup 100 --val-every 100 --val-n 0 --val-batch 16 --patience 6 --horizon-res mixed --res-bias 0.037
python research/t0ft/eval_ft.py --inputs runs/t0-cov/inputs_nofuel --rows NOFUEL \
  --checkpoint runs/t0-ft/train/s4_NOFUEL_full_lr3e-6/best.pt --out runs/t0-ft/eval --batch-rows 384
```

D1w: the same with `--tight-weight 3` and the run name `s4_NOFUEL_full_lr3e-6_tw3`.
On a GPU machine, `nohup bash research/t0ft/pod_d.sh > /dev/null 2>&1 &` does both.

Score next to the stored runs (project env):

```
python research/t0ft/score_ft.py --dir runs_done/s4_NOFUEL_full_lr3e-6 --out runs/t0-ft/eval_d \
  --extra s4_NOFUEL_full_lr3e-6_tw3=runs_done/s4_NOFUEL_full_lr3e-6_tw3/t0ft_s4_NOFUEL_full_lr3e-6_tw3.parquet \
  --extra ALL_s1=runs/t0-ft/ckpt/s4_ALL_full_lr3e-6/t0ft_s4_ALL_full_lr3e-6.parquet
```

## Checks

- `data_ft.py selftest --rows R`: no sample touches an hour after the cutoff; training
  samples equal `build_day` on the September 2025 days.
- `train_ft.py --check N`: training forward and loss against `predict()`.
- `tests/test_t0ft.py`: row set, weight normalisation, W = 1 equals the unweighted loss,
  tightness equals `trailing_tightness`, the window ends before the gate.
