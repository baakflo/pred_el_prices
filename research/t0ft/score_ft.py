"""Score fine-tuned t0 variants against zero-shot B0, the nets and the Step-1 mixes.

Project env, after eval_ft.py. Uses mixlib: runs/mix-learned/prep.npz (nets final QN,
t0-B recal QT, actuals Y, avail on the 2025-09-01..2026-09-24 day axis), recal_day /
to_grid_pchip (production t0_on_grid + nets PIT recalibration: 365-day window, days
<= D-2, >= 28 PIT days; history = the variant's own PCHIP'd raw rows from 2025-09-01),
the M1 refit, scores, dm_stat (lag-0 DM on daily losses, diff = first - second,
negative = first better).

Per variant V (every t0ft_*.parquet in --dir, plus B0 = runs/t0-cov-pod/t0cov_B0.parquet
through the same pipeline, plus --extra name=path):
  V alone (recal, 99 levels): MAE, pinball99, pinball21, cov80/90, tails; raw 21-level
  MAE / pinball21 too;
  M0[V] = equal mix nets + recal V (production candidate with V in place of t0-B);
  M1[V] = M1 refit on (nets, V) with the hyperparameters chosen in Step 1 (m12_grid.json);
  DM vs zero-shot B0 (recal), vs M0 and M1 (Step 1 mixes with t0-B), M0[V] vs M0, M1[V] vs M1.
Windows: select 2025-10-01..2026-03-31 (choose here), report 2026-04-01..2026-09-24, year.
Selection: the variant with the lowest SELECT pinball99 of M0[V] (and of V alone) is named.
Reproduction check: B0's recal / M0[B0] must equal Step 1's t0-B recal / M0 (5.417 / 5.090
on the report half), since B0 = t0-B (byte-identical weights, P65 arm B).

Step 4 (variants named s4_<rows>_<run>, run = zeroshot | full_lr.. | lora_r.._lr..): the
same scores and mixes, plus a compact table per fine-tuned Step-4 variant V with DM (report
half) of V, M0[V], M1[V] against its own zero-shot arm s4_<rows>_zeroshot (same rows, same
code path), zero-shot B0, and the best B0 fine-tune (--b0-ft, default full_lr3e-6, the
Step-2 winner); selection among the Step-4 fine-tunes on the select half (by M0[V] and alone).

Usage (from the repo root):
  python research/t0ft/score_ft.py --dir runs/t0-ft/eval
  python research/t0ft/score_ft.py --dir runs/t0-ft/eval --glob "t0ft_s4_*.parquet" --extra full_lr3e-6=runs/t0-ft/eval/t0ft_full_lr3e-6.parquet
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pred_el_prices.daily_forecast import site_prices
from pred_el_prices.production.site import Q_COLS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mixlib as C
from mixlib import dm_stat, scores

P = C  # recal_day, to_grid_pchip, full_days, on_axis
M12 = C  # grid_losses, fit_m1, G, K
Q21 = C.Q21
L21 = np.asarray(C.T21)


def rnd(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def recal_variant(f21: pd.DataFrame, y: pd.Series):
    """21-level raw -> PCHIP 99 grid -> PIT recal with its own history; on the day axis.
    Returns (Q99 recal (ND,24,99), Q21 raw (ND,24,21), full-day mask)."""
    f21 = f21[Q21].astype(float).dropna()
    f21.index = pd.to_datetime(f21.index, utc=True)
    hist = P.to_grid_pchip(f21)
    rows = []
    for day in C.DAYS:
        hrs = pd.date_range(day, periods=24, freq="1h")
        if not hrs.isin(hist.index).all():
            continue
        q, _ = P.recal_day(hist.loc[hrs].to_numpy(), hist, y, day)
        rows.append(pd.DataFrame(q, index=hrs, columns=Q_COLS))
    rec = pd.concat(rows)
    full = np.array([d in P.full_days(f21) for d in C.DAYS])
    return P.on_axis(rec[Q_COLS], 99), P.on_axis(f21[Q21], 21), full


def fit_m1(QN, QV, Y, avail, key):
    """Step 1's M1 (daily refit, exact DP on the 0.02 grid) for the pair (nets, V)."""
    win = int(key.split("_")[0][1:])
    lam = float(key.split("_lam")[1].split("_")[0])
    mu = float(key.split("_mu")[1])
    P_ = M12.grid_losses({"QN": QN, "QT": QV, "Y": Y, "avail": avail})
    Cs = np.concatenate([np.zeros((1, 24, 3, M12.K)), np.cumsum(P_, 0)])
    Cn = np.concatenate([[0], np.cumsum(avail)])
    W = np.full((C.ND, 24), 0.5)
    for i in range(C.ND):
        a, b = C.history_bounds(i, win)
        n = Cn[b + 1] - Cn[a] if b >= 0 else 0
        if n < C.MIN_HIST:
            continue
        W[i] = M12.G[M12.fit_m1((Cs[b + 1] - Cs[a]) / n, lam, mu)]
    return W


def daily(Q, Y):
    return pd.DataFrame({"pinball": C.pinball(Q, Y).mean(-1), "ae": np.abs(Q[..., C.I50] - Y).mean(-1)},
                        index=C.DAYS)


def raw_scores(Q21r, Y, m):
    q, y = Q21r[m].reshape(-1, 21), Y[m].reshape(-1)
    return {"mae_raw": rnd(np.abs(q[:, Q21.index("q50")] - y).mean()),
            "pinball21_raw": rnd(C.pinball(np.sort(q, 1), y, L21).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=Path("runs/t0-ft/eval"))
    ap.add_argument("--b0", type=Path, default=Path("runs/t0-cov-pod/t0cov_B0.parquet"))
    ap.add_argument("--extra", action="append", default=[], help="name=path.parquet")
    ap.add_argument("--cache-dir", type=Path, default=Path("data/cache"))
    ap.add_argument("--out", type=Path, default=None, help="default: --dir")
    ap.add_argument("--glob", default="t0ft_*.parquet", help="variant parquets in --dir")
    ap.add_argument("--b0-ft", default="full_lr3e-6", help="best B0 fine-tune (Step-4 reference)")
    ap.add_argument("--b0-pool-ft", default="pool_full_lr3e-6_dew4", help="pooled B0 reference for s4p_")
    a = ap.parse_args()
    out_dir = a.out or a.dir
    out_dir.mkdir(parents=True, exist_ok=True)

    d = C.load_prep()
    QN, QT, Y, av = d["QN"].astype(np.float64), d["QT"].astype(np.float64), d["Y"], d["avail"]
    m12 = dict(np.load(C.OUT / "m12.npz"))
    g12 = json.loads((C.OUT / "m12_grid.json").read_text())
    m1_key = g12["chosen"]["M1"]
    y = site_prices(a.cache_dir)
    y.index = pd.to_datetime(y.index, utc=True)

    paths = {"B0": a.b0}
    paths.update({p.stem.removeprefix("t0ft_"): p for p in sorted(a.dir.glob(a.glob))})
    for spec in a.extra:
        k, _, v = spec.partition("=")
        paths[k] = Path(v)
    # refit_* variants (trained through 2026-03-31) have no select-half forecasts of their own
    # worth scoring: they get their own report-only section and stay out of the common mask
    refit_paths = {k: p for k, p in paths.items() if k.startswith("refit_")}
    paths = {k: p for k, p in paths.items() if k not in refit_paths}
    variants = {}
    for k, p in paths.items():
        q99, q21, full = recal_variant(pd.read_parquet(p), y)
        variants[k] = (q99, q21, full)
        print(f"{k}: {int(full.sum())} full days", flush=True)
    common = av.copy()
    for _, _, full in variants.values():
        common &= full
    periods = {"select": C.SELECT, "report": C.REPORT, "year": C.YEAR}
    masks = {p: C.mask(*v, common) for p, v in periods.items()}

    base = {"nets": QN, "t0B_recal_step1": QT, "M0": C.mix(QN, QT, 0.5),
            "M1": C.mix(QN, QT, m12["W1"][..., None])}
    Qs = dict(base)
    for k, (q99, _, _) in variants.items():
        Qs[k] = q99
        Qs[f"M0[{k}]"] = C.mix(QN, q99, 0.5)
        Qs[f"M1[{k}]"] = C.mix(QN, q99, fit_m1(QN, q99, Y, common, m1_key)[..., None])
        print(f"{k}: M1 refit done", flush=True)
    dly = {k: daily(Q, Y) for k, Q in Qs.items()}

    def dm(x, z, m):
        return {"daily_pinball99": dm_stat((dly[x]["pinball"] - dly[z]["pinball"])[m]),
                "daily_mae": dm_stat((dly[x]["ae"] - dly[z]["ae"])[m])}

    res = {"m1_hyperparameters": m1_key, "common_days": {p: int(m.sum()) for p, m in masks.items()},
           "scores": {}, "dm": {}}
    for p, m in masks.items():
        res["scores"][p] = {k: scores(Q, Y, m) for k, Q in Qs.items()}
        for k, (_, q21, _) in variants.items():
            res["scores"][p][k].update(raw_scores(q21, Y, m))
        pairs = []
        for k in variants:
            if k != "B0":
                pairs += [(k, "B0"), (k, "M0"), (k, "M1"), (f"M0[{k}]", "M0"), (f"M1[{k}]", "M1"),
                          (f"M0[{k}]", "M1"), (f"M0[{k}]", "M0[B0]")]
        pairs += [("M0[B0]", "M0"), ("B0", "t0B_recal_step1")]
        res["dm"][p] = {f"{x}_minus_{z}": dm(x, z, m) for x, z in pairs}
    sel = res["scores"]["select"]
    ft = [k for k in variants if k != "B0"]
    if ft:
        best_mix = min(ft, key=lambda k: sel[f"M0[{k}]"]["pinball99"])
        best_alone = min(ft, key=lambda k: sel[k]["pinball99"])
        res["chosen_on_select"] = {
            "by_M0_mix": best_mix, "by_alone": best_alone,
            "report_M0_mix": res["scores"]["report"][f"M0[{best_mix}]"],
            "report_alone": res["scores"]["report"][best_alone],
            "report_dm_M0mix_vs_M0": res["dm"]["report"][f"M0[{best_mix}]_minus_M0"],
            "report_dm_alone_vs_B0": res["dm"]["report"][f"{best_alone}_minus_B0"],
        }
    s4 = step4(res, variants, masks, dm, a.b0_ft, a.b0_pool_ft)
    if s4:
        res["step4"] = s4
    if refit_paths:
        res["refit"] = refit_section(refit_paths, y, QN, Y, common, m1_key, Qs, dly, dm)
    rep = res["scores"]["report"]
    res["reproduction"] = {
        "B0_recal_report_pinball99": rep["B0"]["pinball99"], "step1_t0B_recal": rep["t0B_recal_step1"]["pinball99"],
        "M0[B0]_report_pinball99": rep["M0[B0]"]["pinball99"], "step1_M0": rep["M0"]["pinball99"],
        "registered": {"t0B_recal": 5.417, "M0": 5.090, "M1": 5.063},
    }
    (out_dir / "scores_ft.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    md = to_md(res)
    (out_dir / "scores_ft.md").write_text(md, encoding="utf-8")
    print(md)


def refit_section(refit_paths, y, QN, Y, common, m1_key, Qs, dly, dm):
    """Refit test: refit_<X> (trained through 2026-03-31, early-stopped on 2025-10..2026-03)
    on the REPORT half only, alone and in M0 / M1 (Step-1 hyperparameters, daily refit on the
    variant's own history from 2025-10), vs zero-shot B0 and vs the original Step-3 model X.
    Recal history = the refit's own forecasts from 2025-10-01 (validation days, never in a
    gradient step)."""
    out = {"variants": {}}
    for k, p in refit_paths.items():
        q99, q21, full = recal_variant(pd.read_parquet(p), y)
        av = common & full
        rmask = C.mask(*C.REPORT, av)
        Qs[k], Qs[f"M0[{k}]"] = q99, C.mix(QN, q99, 0.5)
        Qs[f"M1[{k}]"] = C.mix(QN, q99, fit_m1(QN, q99, Y, av, m1_key)[..., None])
        for kk in (k, f"M0[{k}]", f"M1[{k}]"):
            dly[kk] = daily(Qs[kk], Y)
        orig = k.removeprefix("refit_")
        orig = orig if orig in Qs else None
        names = [k, f"M0[{k}]", f"M1[{k}]", "B0", "M0[B0]", "M1[B0]", "M0", "M1"]
        if orig:
            names += [orig, f"M0[{orig}]", f"M1[{orig}]"]
        sc = {n: scores(Qs[n], Y, rmask) for n in names}
        sc[k].update(raw_scores(q21, Y, rmask))
        pairs = [(k, "B0"), (f"M0[{k}]", "M0[B0]"), (f"M1[{k}]", "M1[B0]"), (f"M0[{k}]", "M0"), (f"M1[{k}]", "M1")]
        if orig:
            pairs += [(k, orig), (f"M0[{k}]", f"M0[{orig}]"), (f"M1[{k}]", f"M1[{orig}]")]
        out["variants"][k] = {"original": orig, "report_days": int(rmask.sum()), "scores": sc,
                              "dm": {f"{x}_minus_{z}": dm(x, z, rmask) for x, z in pairs}}
        print(f"{k}: refit scored on {int(rmask.sum())} report days", flush=True)
    return out


def refit_md(rf):
    title = ("## Refit test (trained through 2026-03-31; report half only; DM daily pinball99, "
             "negative = refit better)")
    head = ("| variant | days | alone | M0 | M1 | orig alone / M0 / M1 | B0 / M0[B0] / M1[B0] | DM alone vs B0 / orig "
            "| DM M0 vs M0[B0] / M0[orig] / M0 | DM M1 vs M1[B0] / M1[orig] |")
    L = [title, "", head, "|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in rf["variants"].items():
        s, o, d = v["scores"], v["original"], v["dm"]

        def p(n, s=s):
            return s[n]["pinball99"] if n in s else "-"

        def g(x, z, d=d):
            r = d.get(f"{x}_minus_{z}")
            return "-" if r is None else f"{r['daily_pinball99']['dm']:+.2f}"

        L.append(f"| {k} | {v['report_days']} | {p(k)} | {p(f'M0[{k}]')} | {p(f'M1[{k}]')} | "
                 f"{p(o)} / {p(f'M0[{o}]')} / {p(f'M1[{o}]')} | {p('B0')} / {p('M0[B0]')} / {p('M1[B0]')} | "
                 f"{g(k, 'B0')} / {g(k, o)} | {g(f'M0[{k}]', 'M0[B0]')} / {g(f'M0[{k}]', f'M0[{o}]')} / "
                 f"{g(f'M0[{k}]', 'M0')} | {g(f'M1[{k}]', 'M1[B0]')} / {g(f'M1[{k}]', f'M1[{o}]')} |")
    return L + [""]


S4_NAME = re.compile(r"^(?P<pre>s4p?)_(?P<rows>.+?)_(?P<run>zeroshot|(?:full|lora|head)_.+)$")


def step4(res, variants, masks, dm, b0_ft, pool_ft="pool_full_lr3e-6_dew4"):
    """Step-4 comparison: each fine-tuned s4 variant V (alone, M0[V], M1[V]) against its own
    zero-shot arm, zero-shot B0 and the best B0 fine-tune; select half chooses."""
    s4 = {k: m.groupdict() for k in variants if (m := S4_NAME.match(k))}
    ft = [k for k, g in s4.items() if g["run"] != "zeroshot"]
    if not s4:
        return None
    ref_ft = b0_ft if b0_ft in variants else None
    sc = res["scores"]
    table = []
    for k, g in s4.items():
        zs = f"{g['pre']}_{g['rows']}_zeroshot"
        zs = zs if zs in variants and zs != k else None
        # pooled Step 4 (s4p_) is judged against the pooled B0 winner where present
        ref = pool_ft if g["pre"] == "s4p" and pool_ft in variants else ref_ft
        row = {"variant": k, "rows": g["rows"], "run": g["run"], "own_zeroshot": zs, "b0_ft": ref}
        for p in ("select", "report", "year"):
            row[p] = {"alone": sc[p][k]["pinball99"], "M0": sc[p][f"M0[{k}]"]["pinball99"],
                      "M1": sc[p][f"M1[{k}]"]["pinball99"], "mae_alone": sc[p][k]["mae"]}
        dmr = {}
        for p, m in masks.items():
            d = {}
            for pre in ("", "M0", "M1"):
                x = f"{pre}[{k}]" if pre else k
                refs = {"own_zeroshot": zs, "B0": "B0", "B0_ft": ref}
                for lab, z in refs.items():
                    if z is None:
                        continue
                    zz = f"{pre}[{z}]" if pre else z
                    d[f"{pre or 'alone'}_vs_{lab}"] = dm(x, zz, m)["daily_pinball99"]["dm"]
            d["M0_vs_M0_step1"] = dm(f"M0[{k}]", "M0", m)["daily_pinball99"]["dm"]
            dmr[p] = d
        row["dm"] = dmr
        table.append(row)
    out = {"b0_ft": ref_ft, "table": table}
    if ft:
        sel = sc["select"]
        by_mix = min(ft, key=lambda k: sel[f"M0[{k}]"]["pinball99"])
        by_alone = min(ft, key=lambda k: sel[k]["pinball99"])
        pick = {r["variant"]: r for r in table}
        out["chosen_on_select"] = {
            "by_M0_mix": by_mix, "by_alone": by_alone,
            "report_by_M0_mix": {"M0": pick[by_mix]["report"]["M0"], "dm": pick[by_mix]["dm"]["report"]},
            "report_by_alone": {"alone": pick[by_alone]["report"]["alone"], "dm": pick[by_alone]["dm"]["report"]},
        }
    return out


def step4_md(s4, res):
    rep, sel = res["scores"]["report"], res["scores"]["select"]
    refs = f"References, report half: B0 zero-shot {rep['B0']['pinball99']}, M0[B0] {rep['M0[B0]']['pinball99']}"
    if s4["b0_ft"]:
        ft = s4["b0_ft"]
        refs += f", best B0 fine-tune {ft} {rep[ft]['pinball99']}, M0[{ft}] {rep[f'M0[{ft}]']['pinball99']}"
    refs += f"; select half: B0 {sel['B0']['pinball99']}, M0[B0] {sel['M0[B0]']['pinball99']}"
    head = ("| variant | sel alone | sel M0 | rep alone | rep M0 | rep M1 | DM alone vs own zs / B0 / B0-FT "
            "| DM M0 vs M0[own zs] / M0[B0] / M0[B0-FT] | DM M1 vs M1[own zs] / M1[B0] |")
    L = ["## Step 4 (pinball99 after recal; DM on the report half, negative = first better)", "",
         refs, "", head, "|---|---|---|---|---|---|---|---|---|"]

    def g(d, k):
        v = d.get(k)
        return "-" if v is None else f"{v:+.2f}"

    for r in sorted(s4["table"], key=lambda r: (r["rows"], r["run"])):
        d = r["dm"]["report"]
        L.append(f"| {r['variant']} | {r['select']['alone']} | {r['select']['M0']} | {r['report']['alone']} | "
                 f"{r['report']['M0']} | {r['report']['M1']} | "
                 f"{g(d, 'alone_vs_own_zeroshot')} / {g(d, 'alone_vs_B0')} / {g(d, 'alone_vs_B0_ft')} | "
                 f"{g(d, 'M0_vs_own_zeroshot')} / {g(d, 'M0_vs_B0')} / {g(d, 'M0_vs_B0_ft')} | "
                 f"{g(d, 'M1_vs_own_zeroshot')} / {g(d, 'M1_vs_B0')} |")
    if "chosen_on_select" in s4:
        L += ["", "Chosen on select: " + json.dumps(s4["chosen_on_select"], default=str)]
    return L + [""]


def to_md(res):
    head = f"M1 hyperparameters (Step 1): {res['m1_hyperparameters']}; common days {res['common_days']}"
    L = ["# t0 fine-tuning scores", "", head, "", "Reproduction: " + json.dumps(res["reproduction"]), ""]
    for p in ("select", "report", "year"):
        L += [f"## {p}", "", "| | MAE | pinball99 | pinball21 | cov80 | cov90 | <q01 | >q99 | MAE raw | pb21 raw |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, s in sorted(res["scores"][p].items(), key=lambda kv: kv[1]["pinball99"]):
            L.append(f"| {k} | {s['mae']} | {s['pinball99']} | {s['pinball21']} | {s['cov80']} | {s['cov90']} | "
                     f"{s['below_q01']} | {s['above_q99']} | {s.get('mae_raw', '')} | {s.get('pinball21_raw', '')} |")
        L += ["", "DM (daily pinball99 / daily MAE), negative = first better:", ""]
        for k, v in res["dm"][p].items():
            L.append(f"- {k}: {v['daily_pinball99']['dm']} / {v['daily_mae']['dm']}")
        L.append("")
    if "step4" in res:
        L += step4_md(res["step4"], res)
    if "refit" in res:
        L += refit_md(res["refit"])
    if "chosen_on_select" in res:
        L += ["## chosen on select", "", json.dumps(res["chosen_on_select"], indent=1, default=str)]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
