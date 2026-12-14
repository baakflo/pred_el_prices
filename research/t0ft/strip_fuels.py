"""Fuel-free copies of the training and evaluation inputs (for the NOFUEL row set).

Writes, from the repo root:
  <train-out>/train_wide.parquet   copied
  <train-out>/train_cov.parquet    without ttf, eua, api2 and their fuel_stale_* columns
  <train-out>/res_stats.json       copied
  <eval-out>/wide.parquet          without the same columns
  <eval-out>/own_res.parquet       copied
  <eval-out>/diag.json             without the "fuels" sections and fuel-named entries
These are the only files FTDataset and cov_rows.Inputs read. The script fails if any
fuel column is left in an output.

  python research/t0ft/strip_fuels.py
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

FUEL_NAMES = ("ttf", "eua", "api2")


def is_fuel(col: str) -> bool:
    return col in FUEL_NAMES or col.startswith("fuel_stale_")


def strip_parquet(src: Path, dst: Path) -> list[str]:
    df = pd.read_parquet(src)
    drop = [c for c in df.columns if is_fuel(c)]
    out = df.drop(columns=drop)
    assert not [c for c in out.columns if is_fuel(c)]
    out.to_parquet(dst)
    return drop


def drop_fuel_keys(x):
    """Recursively drop dict entries named after a fuel column (and any "fuels" entry)."""
    if isinstance(x, dict):
        return {k: drop_fuel_keys(v) for k, v in x.items() if not (is_fuel(k) or k == "fuels")}
    if isinstance(x, list):
        return [drop_fuel_keys(v) for v in x]
    return x


def strip_diag(src: Path, dst: Path) -> None:
    d = drop_fuel_keys(json.loads(src.read_text(encoding="utf-8")))
    dst.write_text(json.dumps(d, indent=1, default=str), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-in", type=Path, default=Path("runs/t0-ft/inputs"))
    ap.add_argument("--train-out", type=Path, default=Path("runs/t0-ft/inputs_nofuel"))
    ap.add_argument("--eval-in", type=Path, default=Path("runs/t0-cov/inputs"))
    ap.add_argument("--eval-out", type=Path, default=Path("runs/t0-cov/inputs_nofuel"))
    a = ap.parse_args()
    for d in (a.train_out, a.eval_out):
        d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.train_in / "train_wide.parquet", a.train_out / "train_wide.parquet")
    shutil.copy2(a.train_in / "res_stats.json", a.train_out / "res_stats.json")
    dropped = {"train_cov": strip_parquet(a.train_in / "train_cov.parquet", a.train_out / "train_cov.parquet"),
               "wide": strip_parquet(a.eval_in / "wide.parquet", a.eval_out / "wide.parquet")}
    shutil.copy2(a.eval_in / "own_res.parquet", a.eval_out / "own_res.parquet")
    strip_diag(a.eval_in / "diag.json", a.eval_out / "diag.json")
    for f in ("train_wide.parquet",):
        assert not [c for c in pd.read_parquet(a.train_out / f).columns if is_fuel(c)], f
    for f in ("own_res.parquet",):
        assert not [c for c in pd.read_parquet(a.eval_out / f).columns if is_fuel(c)], f
    print(json.dumps({"dropped_columns": dropped, "train_out": str(a.train_out), "eval_out": str(a.eval_out)}))


if __name__ == "__main__":
    main()
