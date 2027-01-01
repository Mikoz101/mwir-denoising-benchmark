#!/usr/bin/env python3
"""
summarize_loso.py
=================
Aggregates  loso_runs/fold_*/eval_<scene>.json  into the revision tables.

For every method (same method id in several folds):
  * per-fold mean PSNR / SSIM (raw protocol and aligned+affine)  ->  mean +- sd ACROSS SCENES
  * paired difference to a reference method (default: identity) across folds, with a
    95% t-interval (n = number of folds, df = n-1) and the number of folds in which the method wins
  * a separate table for the headline fold (default scd01 = Fig. 18 scene)
With only a handful of folds do NOT use rank tests (the smallest possible p of a 5-6 fold Wilcoxon is
0.03-0.06); report the effect size, the interval and 'wins k/n' instead.

  python summarize_loso.py --runs-dir loso_runs --headline scd01 --ref identity
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131}


def tcrit(df):
    return T95.get(df, 1.96 if df > 15 else float("nan"))


def method_key(r):
    if r.get("family") == "classical":
        fam = r["arch"].replace("legacy_", "").split("_")[0]
        return f"classical|{fam}|{r.get('variant','')}"
    return r["method"]


def load(runs):
    data = {}   # key -> fold -> {metric: mean}
    meta = {}
    for jf in sorted(Path(runs).glob("fold_*/eval_*.json")):
        d = json.load(open(jf, encoding="utf-8"))
        fold = d["test"]
        for r in d["results"]:
            pf = r.get("per_frame") or {}
            if not pf:
                continue
            k = method_key(r)
            data.setdefault(k, {})[fold] = {m: float(np.mean(v)) for m, v in pf.items()}
            meta[k] = dict(family=r.get("family", ""), noise=r.get("noise", ""), variant=r.get("variant", ""))
    return data, meta


def paired(a, b, folds, metric):
    f = [x for x in folds if x in a and x in b]
    if len(f) < 2:
        return None
    d = np.array([a[x][metric] - b[x][metric] for x in f])
    n = len(d); sd = d.std(ddof=1); h = tcrit(n - 1) * sd / np.sqrt(n)
    return dict(n=n, mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h),
                wins=int((d > 0).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="loso_runs")
    ap.add_argument("--headline", default="scd01")
    ap.add_argument("--ref", default="identity", help="method id used for paired differences")
    ap.add_argument("--min-folds", type=int, default=1, help="drop methods present in fewer folds")
    ap.add_argument("--out", default=None, help="CSV prefix (default <runs-dir>/loso_summary)")
    a = ap.parse_args()

    data, meta = load(a.runs_dir)
    if not data:
        raise SystemExit("no eval_*.json found")
    folds = sorted({f for v in data.values() for f in v})
    print(f"folds found: {folds}")
    if a.ref not in data:
        raise SystemExit(f"reference method '{a.ref}' not found. Examples: {list(data)[:6]}")
    ref = data[a.ref]
    rows = []
    for k, v in data.items():
        if len(v) < a.min_folds:
            continue
        r = dict(method=k, n_folds=len(v), **meta[k])
        for m in ("psnr_raw", "ssim_raw", "psnr_al", "ssim_al"):
            vals = np.array([v[f][m] for f in v])
            r[m + "_mean"] = float(vals.mean()); r[m + "_sd_scenes"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        for m in ("psnr_raw", "psnr_al"):
            p = paired(v, ref, folds, m)
            if p:
                r[f"d_{m}_mean"], r[f"d_{m}_lo"], r[f"d_{m}_hi"], r[f"d_{m}_wins"], r[f"d_{m}_n"] = (
                    p["mean"], p["lo"], p["hi"], p["wins"], p["n"])
        h = v.get(a.headline)
        if h:
            r["headline_psnr_raw"] = h["psnr_raw"]; r["headline_psnr_al"] = h["psnr_al"]
        rows.append(r)

    all_metrics = sorted({m for v in data.values() for f in v.values() for m in f})
    for r in rows:                                   # every other metric: mean over folds
        v = data[r["method"]]
        for m in all_metrics:
            vals = [v[f][m] for f in v if m in v[f]]
            if vals and m not in ("psnr_raw", "ssim_raw", "psnr_al", "ssim_al"):
                r[f"mean_{m}"] = float(np.mean(vals))
    rows.sort(key=lambda r: -r["psnr_al_mean"])
    print(f"\n=== across scenes (mean over folds; sd = between scenes)   reference = {a.ref} ===")
    print(f"{'method':<34}{'n':>2} {'PSNR_raw':>9} {'PSNR_al':>8} {'SSIM_al':>8} | "
          f"{'dPSNR_al vs ref [95% CI]':>28} {'wins':>5}")
    for r in rows:
        ci = ""
        if "d_psnr_al_mean" in r:
            ci = f"{r['d_psnr_al_mean']:+.2f} [{r['d_psnr_al_lo']:+.2f},{r['d_psnr_al_hi']:+.2f}]"
        w = f"{r.get('d_psnr_al_wins','')}/{r.get('d_psnr_al_n','')}" if "d_psnr_al_mean" in r else ""
        print(f"{r['method']:<34}{r['n_folds']:>2} {r['psnr_raw_mean']:9.2f} {r['psnr_al_mean']:8.2f} "
              f"{r['ssim_al_mean']:8.3f} | {ci:>28} {w:>5}")

    extra = [m for m in ("edge_ret", "hot_err", "hot_bias", "psnr_flat", "psnr_edge", "niqe_ratio") if any(f"mean_{m}" in r for r in rows)]
    if extra:
        print("\n=== radiometric / perceptual (mean over folds)   edge_ret->1, hot_bias->0, niqe_ratio->1 ===")
        print(f"{'method':<34}" + "".join(f"{m:>11}" for m in extra))
        for r in rows:
            print(f"{r['method']:<34}" + "".join(f"{r.get('mean_'+m, float('nan')):11.3f}" for m in extra))

    if any("headline_psnr_raw" in r for r in rows):
        print(f"\n=== headline fold: {a.headline} (single scene) ===")
        for r in sorted([r for r in rows if "headline_psnr_raw" in r], key=lambda r: -r["headline_psnr_al"]):
            print(f"{r['method']:<34} raw {r['headline_psnr_raw']:6.2f}   aligned {r['headline_psnr_al']:6.2f}")

    out = Path(a.out or Path(a.runs_dir) / "loso_summary")
    keys = sorted({k for r in rows for k in r})
    with open(f"{out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"\nsaved {out}.csv")


if __name__ == "__main__":
    main()
