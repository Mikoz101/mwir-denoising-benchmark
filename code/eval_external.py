#!/usr/bin/env python3
"""
eval_external.py
================
EXTERNAL test set: all valid 150K/180K pairs in a data folder that are NOT paper-2 scenes.
No training here.  Evaluates (a) zero-shot pre-trained small models (A, C, R, ... modes) and (b) optionally the
fine-tuned LOSO models of every fold (each fold's 5-scene model is tested on pairs it never saw; the per-pair
result is averaged over the folds = 6 differently-initialised fine-tunings), and compares them with identity.

Pairs (rules fixed BEFORE looking at any result):
  * file pairs whose names differ only by 150 <-> 180 (same rule as the paper-3 pair builder)
  * EXCLUDED: paper-2 scenes (sequence1-4, the 2021-08-22 pair), pairs whose 150K and 180K files are
    byte-identical, pairs with different frame counts, unpaired files.
  * integration times: 15 ms (150K) / 5.5 ms (180K) as in paper 2 (the paper-3 default)  [assumption: confirm]
  * cluster ('family') = name prefix (house, outside, view, kitchen, ...) ; every other object is its own cluster.
    Statistics use a CLUSTER bootstrap over families, because pairs of one family are not independent.
Primary metric (unchanged since the beginning): aligned PSNR, difference to identity, mean over frames.
Sensitivity (pre-specified): pairs with registration response above the median only.

  python eval_external.py --data-dir "C:\\...\\scd\\new" --list-only          # build + print the pair list
  python eval_external.py --data-dir "C:\\...\\scd\\new" --popup              # zero-shot + fine-tuned, 4 frames/pair
  python eval_external.py --data-dir ... --no-ft --eval-frames 8
  python eval_external.py --data-dir ... --paper-models --heavy-zeroshot --classical --popup
        --paper-models   : the ORIGINAL paper-2 fine-tuned models (finetune_output/, ESRGAN, Real-ESRGAN, DEAL).
                           They were fine-tuned on seq1-4 + scd01 only, so these 84 pairs are clean for them.
        --heavy-zeroshot : zero-shot of ALL pre-trained architectures (A, C) + DEAL + Real-ESRGAN
        --classical      : BM3D/NLM/Bilateral/Wiener calibrated on the 6 paper-2 scenes (never on these pairs)
                           + the legacy (paper) parameters
Outputs  loso_runs/external/  pairs.json, models/<method>.json (resumable), summary printed.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

PHYS = Path(__file__).resolve().parent
sys.path.insert(0, str(PHYS))
FR_BYTES = 640 * 512 * 2
ARCHS = ["dncnn_small", "nafnet_small", "rrdbnet_small", "n2v_unet", "hetsrwgan_small"]
MODE_ORDER = ["A", "C", "G5", "F5", "G3", "G2", "R"]
PAT = re.compile(r"^(?P<pre>.*?)(?P<t>150|180)(?P<suf>(_[A-Za-z0-9]+)?)\.[Bb]in$")


def md5(path, nbytes=None):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(nbytes) if nbytes else f.read())
    return h.hexdigest()


def family_of(name):
    m = re.match(r"^(house|outside|view|kitchen|salon|court)(_|$)", name)
    return m.group(1) if m else name


def build_pairs(data_dir):
    d = Path(data_dir)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(".bin"))
    excl = {"paper2": [], "unparsed": [], "unpaired": [], "identical": [], "frame_mismatch": []}
    groups = collections.defaultdict(dict)
    for f in files:
        if f.startswith("sequence") or f.startswith("2021-08-22"):
            excl["paper2"].append(f); continue
        m = PAT.match(f)
        if not m:
            excl["unparsed"].append(f); continue
        groups[(m["pre"].rstrip("_"), m["suf"])].setdefault(m["t"], []).append(f)
    pairs = []
    for (pre, suf), g in sorted(groups.items()):
        if len(g.get("150", [])) != 1 or len(g.get("180", [])) != 1:
            excl["unpaired"].extend(g.get("150", []) + g.get("180", [])); continue
        f150, f180 = g["150"][0], g["180"][0]
        name = f"{pre}{suf}"
        n150, n180 = (d / f150).stat().st_size // FR_BYTES, (d / f180).stat().st_size // FR_BYTES
        if n150 != n180:
            excl["frame_mismatch"].append(f"{name} ({n150} vs {n180})"); continue
        if md5(d / f150, 8 << 20) == md5(d / f180, 8 << 20) and md5(d / f150) == md5(d / f180):
            excl["identical"].append(name); continue
        pairs.append(dict(name=name, family=family_of(name), path_150k=str(d / f150), path_180k=str(d / f180),
                          it_150k=15.0, it_180k=5.5, n_frames=int(n150)))
    return pairs, excl


# ------------------------------------------------------------------ statistics
def cluster_boot(values_by_family, n=4000, seed=0):
    """values_by_family: {family: [per-pair values]}.  Returns mean (pair-weighted), 95% cluster-bootstrap CI."""
    fams = sorted(values_by_family)
    allv = [v for f in fams for v in values_by_family[f]]
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n):
        pick = rng.randint(0, len(fams), len(fams))
        vals = [v for i in pick for v in values_by_family[fams[i]]]
        means.append(float(np.mean(vals)))
    return float(np.mean(allv)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(models_dir, pairs, out_txt=None, metric="psnr_al"):
    fam = {p["name"]: p["family"] for p in pairs}
    resp = {}
    R = collections.defaultdict(dict)                      # method -> pair -> {metric: mean}
    for jf in sorted(Path(models_dir).glob("*.json")):
        d = json.load(open(jf, encoding="utf-8"))
        for pn, m in d["per_pair"].items():
            R[d["method"]][pn] = m
            if "resp" in m:
                resp[pn] = m["resp"]
    ident = R.get("identity")
    if not ident:
        print("no identity results"); return
    names = sorted(ident)
    # fold-average the fine-tuned models: arch|noise|variant|fold -> arch|noise|variant
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for meth, per in R.items():
        parts = meth.split("|")
        if meth == "identity":
            continue
        key = "|".join(parts[:3])
        for pn, m in per.items():
            agg[key][pn].append(m)
    def gap(label, sel_noise, sel_variant, met):
        """per pair: mean over architectures of (metric - identity) for this (noise, variant)"""
        out = {}
        for pn in names:
            v = []
            for a in ARCHS:
                ms = agg.get(f"{a}|{sel_noise}|{sel_variant}", {}).get(pn)
                if ms:
                    v.append(np.mean([x[met] for x in ms]) - ident[pn][met])
            if len(v) == len(ARCHS):
                out[pn] = float(np.mean(v))
        return out
    labels = {}
    for n in MODE_ORDER:
        for var, lab in (("zeroshot", f"zero-shot {n}"), ("L1", f"FT-L1 {n}"), ("VGG", f"FT-VGG {n}")):
            g = gap(lab, n, var, metric)
            if len(g) == len(names):
                labels[lab] = g
    lines = []
    P = lambda s="": (print(s), lines.append(s))
    P("=" * 80)
    P(f"  EXTERNAL TEST: {len(names)} pairs, {len(set(fam[n] for n in names))} clusters.  gap to identity, aligned PSNR (dB),"
      f" mean over {len(ARCHS)} architectures")
    P("=" * 80)
    P(f"  identity aligned PSNR (mean over pairs) {np.mean([ident[n][metric] for n in names]):.2f}   "
      f"identity aligned SSIM {np.mean([ident[n]['ssim_al'] for n in names]):.3f}")
    byf = lambda g: {f: [g[n] for n in names if fam[n] == f] for f in sorted({fam[n] for n in names})}
    P(f"\n  {'method':<16}{'mean':>8}   95% CI (cluster bootstrap)      pairs>identity")
    for lab, g in labels.items():
        m, lo, hi = cluster_boot(byf(g))
        P(f"  {lab:<16}{m:>+8.2f}   [{lo:+.2f}, {hi:+.2f}]{'':<14}{sum(v > 0 for v in g.values())}/{len(g)}")
    def contrast(a, b):
        if a not in labels or b not in labels:
            return
        d = {n: labels[a][n] - labels[b][n] for n in names}
        m, lo, hi = cluster_boot(byf(d))
        fam_means = [np.mean(v) for v in byf(d).values()]
        P(f"  {a} - {b:<14}{m:>+7.2f}   [{lo:+.2f}, {hi:+.2f}]   pairs {sum(v > 0 for v in d.values())}/{len(d)}"
          f"   clusters {sum(x > 0 for x in fam_means)}/{len(fam_means)}")
    P("\n  CONTRASTS (same architectures, cluster-bootstrap 95% CI)")
    for a, b in [("zero-shot C", "zero-shot A"), ("zero-shot G5", "zero-shot A"), ("zero-shot G2", "zero-shot G5"),
                 ("zero-shot R", "zero-shot A"), ("zero-shot R", "zero-shot C"), ("zero-shot R", "zero-shot G2"),
                 ("FT-L1 R", "zero-shot R"), ("FT-VGG R", "zero-shot R"), ("FT-VGG A", "zero-shot A"),
                 ("FT-L1 A", "zero-shot A"), ("FT-VGG C", "zero-shot C"),
                 ("FT-L1 C", "FT-L1 A"), ("FT-L1 R", "FT-L1 A"), ("FT-VGG C", "FT-VGG A"), ("FT-VGG R", "FT-VGG A"),
                 ("FT-VGG R", "FT-VGG C")]:
        contrast(a, b)
    # sensitivity: pairs with registration response above the median
    if resp:
        med = float(np.median([resp[n] for n in names if n in resp]))
        keep = [n for n in names if resp.get(n, 0) >= med]
        P(f"\n  SENSITIVITY: pairs with registration response >= median ({med:.3f}); {len(keep)} pairs")
        for lab in ("zero-shot A", "zero-shot C", "zero-shot R", "FT-VGG A", "FT-VGG R"):
            if lab in labels:
                vals = {f: [labels[lab][n] for n in keep if fam[n] == f] for f in sorted({fam[n] for n in keep})}
                m, lo, hi = cluster_boot(vals)
                P(f"  {lab:<16}{m:>+8.2f}   [{lo:+.2f}, {hi:+.2f}]")
    P("\n  By cluster size: mean gap of zero-shot R / FT-VGG A for the 16-frame vs the longer references")
    n16 = [p["name"] for p in pairs if p["n_frames"] <= 16 and p["name"] in ident]
    nlong = [p["name"] for p in pairs if p["n_frames"] > 16 and p["name"] in ident]
    for lab in ("zero-shot A", "zero-shot R", "FT-VGG A"):
        if lab in labels:
            P(f"  {lab:<16}16-frame refs ({len(n16)}): {np.mean([labels[lab][n] for n in n16]):+.2f}   "
              f"100/300-frame refs ({len(nlong)}): {np.mean([labels[lab][n] for n in nlong]):+.2f}")
    if out_txt:
        Path(out_txt).write_text("\n".join(lines), encoding="utf-8")


def summarize_all(models_dir, pairs, out_txt=None):
    """Every method (fine-tuned fold models averaged over folds): gap to identity, cluster/pair CI, SSIM gap."""
    fam = {p["name"]: p["family"] for p in pairs}
    R = collections.defaultdict(dict)
    for jf in sorted(Path(models_dir).glob("*.json")):
        d = json.load(open(jf, encoding="utf-8"))
        for pn, m in d["per_pair"].items():
            R[d["method"]][pn] = m
    ident = R.get("identity")
    if not ident:
        return
    names = sorted(ident)
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for meth, per in R.items():
        if meth == "identity":
            continue
        key = "|".join(meth.split("|")[:3])
        for pn, m in per.items():
            agg[key][pn].append(m)
    rows = []
    for key, per in agg.items():
        if len(per) != len(names):
            continue
        g = {n: float(np.mean([x["psnr_al"] for x in per[n]]) - ident[n]["psnr_al"]) for n in names}
        gs = {n: float(np.mean([x["ssim_al"] for x in per[n]]) - ident[n]["ssim_al"]) for n in names}
        m, lo, hi = cluster_boot({f: [g[n] for n in names if fam[n] == f] for f in sorted({fam[n] for n in names})})
        _, plo, phi = cluster_boot({n: [g[n]] for n in names})
        rows.append((m, key, lo, hi, plo, phi, sum(v > 0 for v in g.values()), float(np.mean(list(gs.values()))),
                     sum(v > 0 for v in gs.values()), len(per[names[0]])))
    rows.sort(reverse=True)
    lines = ["", "=" * 100,
             f"  ALL METHODS on {len(names)} external pairs: aligned PSNR gap to identity (identity = {np.mean([ident[n]['psnr_al'] for n in names]):.2f} dB, SSIM {np.mean([ident[n]['ssim_al'] for n in names]):.3f})",
             "  CI: cluster bootstrap [pair bootstrap];  n_models = fine-tuned fold models averaged", "=" * 100,
             f"  {'method':<36}{'dPSNR':>7}  {'cluster CI':<16}{'pair CI':<16}{'>id':>6}  {'dSSIM':>7} {'>id':>6} {'n':>3}"]
    for m, key, lo, hi, plo, phi, w, ds, ws, nm in rows:
        lines.append(f"  {key:<36}{m:>+7.2f}  [{lo:+.2f},{hi:+.2f}]  [{plo:+.2f},{phi:+.2f}]  {w:>3}/{len(names)}  {ds:>+7.3f} {ws:>3}/{len(names)} {nm:>3}")
    print("\n".join(lines))
    if out_txt:
        Path(out_txt).write_text("\n".join(lines), encoding="utf-8")


# true DEAL pre-training checkpoints (as recorded in the fine-tuned checkpoints' 'pretrain_checkpoint' field)
DEAL_PRETRAIN = {"A": lambda d: d / "train_logs" / "DEAL_10percent" / "checkpoints" / "checkpoint_epoch_30.pt",
                 "C": lambda d: d / "train_logs" / "DEAL_5percent_FPN" / "checkpoints" / "checkpoint_latest.pt"}


def paper_and_heavy_entries(a):
    """Original paper-2 fine-tuned models and heavy / all-architecture zero-shot models (no torch needed)."""
    out = []
    resr = Path(a.resr_dir); deal = Path(a.deal_dir)
    if a.paper_models:
        for pth in sorted((PHYS / "finetune_output").glob("ft_*.pth")):
            s = pth.stem
            if s.endswith("_refit") or "_faithful" in s or not (s.endswith("df2k+flir") or s.endswith("_noiseA") or s.endswith("_noiseC")):     # 16/11: refits and re-implemented models are added only
                continue                                       # explicitly (--extra-ckpt), never as paper models
            var = "paperL1" if s.startswith("ft_L1_") else "paperVGG" if s.startswith("ft_VGG_") else "paperFT"
            noise = "C" if s.endswith("noiseC") else "A"          # A files are '..._df2k+flir' (swinir: '_noiseA')
            arch = s.split("_", 2)[2].split("_df2k")[0]
            out.append(dict(method=f"{arch}|{noise}|{var}", arch=arch, path=pth))
        for nm in ("rrdbnet", "rrdbnet_small"):
            pth = PHYS / f"finetune_esrgan_{nm}" / f"esrgan_{nm}.pth"
            if pth.exists():
                out.append(dict(method=f"esrgan_{nm}|P|paperGAN", arch=nm, path=pth))
        for n in ("A", "C"):
            # the checkpoints actually used for Table IV (test_unseen_output/test_results.json):
            pth = PHYS / f"pretrained_realesrgan_ft_mode{n}" / "best_ft_G.pth"
            if pth.exists():
                out.append(dict(method=f"realesrgan|{n}|paperFT", arch="realesrgan", arch_override="realesrgan", path=pth))
            pth = deal / "finetune_logs" / f"checkpoints mode {n}" / "checkpoint_best.pt"
            if pth.exists():
                out.append(dict(method=f"deal|{n}|paperFT", arch="deal", arch_override="deal", path=pth))
    for sd in sorted(PHYS.glob("pretrained_df2k+flir_s*_noise*")):        # seed repeats (R1 / R3.5)
        m = re.match(r"pretrained_df2k\+flir_s(\d+)_noise(\w+)$", sd.name)
        if not m:
            continue
        for pth in sorted(sd.glob("best_*.pth")):
            arch = pth.stem[len("best_"):]
            if arch in getattr(a, "archs", ARCHS):
                out.append(dict(method=f"{arch}|{m.group(2)}|zeroshot_s{m.group(1)}", arch=arch, path=pth))
    if a.heavy_zeroshot:
        for n in ("A", "C"):
            for pth in sorted((PHYS / f"pretrained_df2k+flir_noise{n}").glob("best_*.pth")):
                arch = pth.stem[len("best_"):]
                out.append(dict(method=f"{arch}|{n}|zeroshot", arch=arch, path=pth))
            pth = DEAL_PRETRAIN[n](deal)      # NOTE: physgan/pretrained_deal_mode* holds the FINE-TUNED DEAL (paper model)
            if pth.exists():
                out.append(dict(method=f"deal|{n}|zeroshot", arch="deal", arch_override="deal", path=pth))
            pth = resr / f"checkpoints_realesrgan_flir+df2k_noiseMode{n}" / "best_G.pth"
            if pth.exists():
                out.append(dict(method=f"realesrgan|{n}|zeroshot", arch="realesrgan", arch_override="realesrgan", path=pth))
    return out


def summarize_seeds(models_dir, pairs, out_txt=None):
    """Seed repeats of the zero-shot noise ablation: per seed and pooled, same-architecture contrasts."""
    fam = {p["name"]: p["family"] for p in pairs}
    R = collections.defaultdict(dict)
    for jf in sorted(Path(models_dir).glob("*.json")):
        d = json.load(open(jf, encoding="utf-8"))
        for pn, m in d["per_pair"].items():
            R[d["method"]][pn] = m
    ident = R.get("identity")
    seeds = sorted({int(k.split("_s")[-1]) for k in R if "|zeroshot_s" in k})
    if not ident or not seeds:
        return
    names = sorted(ident)
    var = {0: "zeroshot", **{s: f"zeroshot_s{s}" for s in seeds}}
    archs = sorted({k.split("|")[0] for k in R if "|zeroshot_s" in k})
    modes = [m for m in ["A", "C", "G5", "F5"] if all(f"{a}|{m}|{var[s]}" in R for a in archs for s in var)]
    gap = lambda a, m, s, n: R[f"{a}|{m}|{var[s]}"][n]["psnr_al"] - ident[n]["psnr_al"]
    lines = ["", "=" * 96, f"  SEED REPEATS: {len(var)} independent pre-trainings (seed 0 = original), archs {', '.join(archs)}",
             "  gap to identity, aligned PSNR (dB), mean over pairs and architectures", "=" * 96,
             "  mode " + "".join(f"{'seed ' + str(s):>10}" for s in var) + f"{'mean':>9}{'SD(seeds)':>11}"]
    for m in modes:
        v = [np.mean([gap(a, m, s, n) for a in archs for n in names]) for s in var]
        lines.append(f"  {m:<5}" + "".join(f"{x:>+10.2f}" for x in v) + f"{np.mean(v):>+9.2f}{np.std(v, ddof=1):>11.2f}")
    lines.append("\n  CONTRASTS per seed, and pooled (pair values averaged over seeds and archs, cluster-bootstrap CI)")
    for x, y in [("G5", "A"), ("C", "A"), ("C", "G5"), ("F5", "G5"), ("C", "F5")]:
        if x not in modes or y not in modes:
            continue
        per = [np.mean([gap(a, x, s, n) - gap(a, y, s, n) for a in archs for n in names]) for s in var]
        pooled = {n: float(np.mean([gap(a, x, s, n) - gap(a, y, s, n) for a in archs for s in var])) for n in names}
        mm, lo, hi = cluster_boot({f: [pooled[n] for n in names if fam[n] == f] for f in sorted(set(fam.values()))})
        arch_seed = [np.mean([gap(a, x, s, n) - gap(a, y, s, n) for n in names]) for a in archs for s in var]
        lines.append(f"  {x}-{y:<4}" + "".join(f"{v:>+10.2f}" for v in per) + f"   pooled {mm:+.2f} [{lo:+.2f},{hi:+.2f}]"
                     f"   {x}>{y} in {sum(v > 0 for v in arch_seed)}/{len(arch_seed)} arch x seed runs")
    print("\n".join(lines))
    if out_txt:
        Path(out_txt).write_text("\n".join(lines), encoding="utf-8")


# ------------------------------------------------------------------ main
MISSING = []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=str(PHYS / "loso_runs" / "external"))
    ap.add_argument("--eval-frames", type=int, default=4)
    ap.add_argument("--noises", nargs="+", default=MODE_ORDER)
    ap.add_argument("--archs", nargs="+", default=ARCHS)
    ap.add_argument("--no-ft", action="store_true", help="skip the fine-tuned LOSO fold models")
    ap.add_argument("--extra-ft-runs", nargs="*", default=[], help="seed repeats of LOSO fine-tuning, e.g. loso_runs_s1:s1 loso_runs_s2:s2")
    ap.add_argument("--extra-ckpt", nargs="*", default=[], help="METHOD=arch=path, e.g. realesrgan|C|clean5=realesrgan=loso_runs/fold_ikea/realesrgan_C/best_ft_G.pth")
    ap.add_argument("--paper-models", action="store_true", help="add the ORIGINAL paper-2 fine-tuned models")
    ap.add_argument("--heavy-zeroshot", action="store_true", help="zero-shot of all architectures (A, C) + DEAL + Real-ESRGAN")
    ap.add_argument("--classical", action="store_true", help="classical baselines calibrated on the 6 paper-2 scenes")
    ap.add_argument("--classical-noikea", action="store_true", help="re-calibrate classical baselines on the 5 clean scenes (IKEA removed); methods 'classical|<name>|calib5'")
    ap.add_argument("--calib-frames", type=int, default=4)
    ap.add_argument("--list-models", action="store_true", help="print the model list and stop (no torch needed)")
    ap.add_argument("--resr-dir", default=str(PHYS.parent / "realesrgan"))
    ap.add_argument("--deal-dir", default=str(PHYS.parent / "DEAL"))
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=None, help="debug: first N pairs")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--popup", action="store_true")
    ap.add_argument("--ntfy", default=None)
    a = ap.parse_args()
    out = Path(a.out); (out / "models").mkdir(parents=True, exist_ok=True)

    pairs, excl = build_pairs(a.data_dir)
    if a.max_pairs:
        pairs = pairs[:a.max_pairs]
    json.dump(dict(pairs=pairs, excluded=excl), open(out / "pairs.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{len(pairs)} valid pairs; {len({p['family'] for p in pairs})} clusters")
    for k, v in excl.items():
        print(f"  excluded [{k}] ({len(v)}): {v if len(v) < 14 else v[:14] + ['...']}")
    fc = collections.Counter(p["family"] for p in pairs)
    print("  clusters with >1 pair:", {k: v for k, v in fc.items() if v > 1})
    print("  frames per file:", dict(collections.Counter(p["n_frames"] for p in pairs)))
    if a.list_only:
        return
    if a.list_models:
        for e in paper_and_heavy_entries(a):
            print(f"  {e['method']:<40} {e['path']}")
        return
    if a.summary_only:
        summarize(out / "models", pairs, out / "summary.txt")
        summarize_all(out / "models", pairs, out / "summary_all.txt")
        summarize_seeds(out / "models", pairs, out / "summary_seeds.txt"); return

    try:  # optional desktop/phone notifications used during the original runs; not needed to reproduce results
        from loso_notify import notify, configure as configure_notify
        configure_notify(sound=not a.no_sound, popup=a.popup, ntfy=a.ntfy)
    except ImportError:
        def notify(*args, **kwargs): pass
    import reference_diagnostics as RD
    import eval_fold as EF
    import torch
    import benchmark_modes_AC as bm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FM = EF.build_metric_fn(RD)

    # ---- load every pair once (frames subsampled), registration estimated per pair
    scenes = {}
    for i, p in enumerate(pairs, 1):
        sc = EF.load_scene_full(RD, p, a.eval_frames, keep_rate=False)
        scenes[p["name"]] = sc
        print(f"  [{i}/{len(pairs)}] {p['name']:<14} frames {sc['T']:>3}  shift ({sc['dx']:+.2f},{sc['dy']:+.2f}) px  resp {sc['resp']:.3f}")

    def save(method, per_pair):
        safe = re.sub(r"[^A-Za-z0-9_.+|-]", "_", method).replace("|", "__")
        json.dump(dict(method=method, per_pair=per_pair), open(out / "models" / f"{safe}.json", "w", encoding="utf-8"))
    def done(method):
        return (out / "models" / (re.sub(r"[^A-Za-z0-9_.+|-]", "_", method).replace("|", "__") + ".json")).exists()

    ident = {}
    for n, sc in scenes.items():
        pf = {}
        for x in sc["inputs"]:
            EF.accumulate(pf, FM(x, sc["gt"], sc["dx"], sc["dy"]))
        ident[n] = {k: float(np.mean(v)) for k, v in pf.items()}
        ident[n]["resp"] = float(sc["resp"])
    save("identity", ident)

    entries = []
    for n in a.noises:
        d = PHYS / f"pretrained_df2k+flir_noise{n}"
        for pth in sorted(d.glob("best_*.pth")):
            arch = pth.stem[len("best_"):]
            if arch in getattr(a, "archs", ARCHS):
                entries.append(dict(method=f"{arch}|{n}|zeroshot", arch=arch, path=pth))
    if not a.no_ft:
        runs = [("loso_runs", "")] + [(r.split(":")[0], "_" + r.split(":")[1]) for r in a.extra_ft_runs]
        for rd, suf in runs:
            for fd in sorted((PHYS / rd).glob("fold_*")):
                fold = fd.name[len("fold_"):]
                for e in EF.discover_models(fd):
                    if e["family"] == "ir" and e["arch"] in a.archs and e["noise"] in a.noises:
                        entries.append(dict(method=f"{e['arch']}|{e['noise']}|{e['variant']}{suf}|{fold}", arch=e["arch"], path=e["path"]))
    have = {e["method"] for e in entries}
    entries += [e for e in paper_and_heavy_entries(a) if e["method"] not in have]
    for spec in a.extra_ckpt:
        meth, arch, pth = spec.split("=", 2); pth = Path(pth) if Path(pth).is_absolute() else PHYS / pth
        if pth.exists():
            entries.append(dict(method=meth, arch=arch, arch_override=arch, path=pth))
        else:
            print(f"  extra ckpt missing: {pth}")
            MISSING.append(str(pth))
    print(f"\n{len(entries)} models to evaluate on {len(pairs)} pairs")
    failed = []
    if a.classical or a.classical_noikea:
        import classical_baselines_sweep as CB
        cal_file = out / ("classical_calibration_noikea.json" if a.classical_noikea else "classical_calibration.json")
        chosen = json.load(open(cal_file, encoding="utf-8")) if cal_file.exists() else None
        if chosen is not None:   # calibrate only families added to CB.GRID after the cache was written (e.g. GaussBlur)
            have = {CB.FAMILY(c["spec"]["name"]) for c in chosen}
            new_specs = [s for s in CB.GRID if CB.FAMILY(s["name"]) not in have]
            if new_specs:
                master = json.load(open(PHYS / "loso_runs" / "loso_master_pairs.json", encoding="utf-8"))["pairs"]
                if a.classical_noikea:
                    master = [p for p in master if p["name"] != "ikea"]
                cal = [EF.load_scene_full(RD, p, a.calib_frames, keep_rate=False) for p in master]
                best = {}
                for spec in new_specs:
                    sc_ = float(np.mean([np.mean([FM(CB.run_method(x, spec), c["gt"], c["dx"], c["dy"])["psnr_al"]
                                                  for x in c["inputs"]]) for c in cal]))
                    f = CB.FAMILY(spec["name"]); print(f"  calib {spec['name']:<26} {sc_:.3f}")
                    if f not in best or sc_ > best[f][0]:
                        best[f] = (sc_, spec)
                chosen += [dict(spec=s, role="calib5" if a.classical_noikea else "calib", calib_psnr=v) for v, s in best.values()]
                json.dump(chosen, open(cal_file, "w", encoding="utf-8"), indent=1)
        else:
            master = json.load(open(PHYS / "loso_runs" / "loso_master_pairs.json", encoding="utf-8"))["pairs"]
            if a.classical_noikea:
                master = [p for p in master if p["name"] != "ikea"]
            cal = [EF.load_scene_full(RD, p, a.calib_frames, keep_rate=False) for p in master]
            best = {}
            for spec in CB.GRID:
                sc_ = float(np.mean([np.mean([FM(CB.run_method(x, spec), c["gt"], c["dx"], c["dy"])["psnr_al"]
                                              for x in c["inputs"]]) for c in cal]))
                f = CB.FAMILY(spec["name"])
                print(f"  calib {spec['name']:<26} {sc_:.3f}")
                if f not in best or sc_ > best[f][0]:
                    best[f] = (sc_, spec)
            chosen = [dict(spec=s, role="calib5" if a.classical_noikea else "calib", calib_psnr=v) for v, s in best.values()] + \
                     ([] if a.classical_noikea else [dict(spec=s, role="legacy", calib_psnr=None) for s in CB.LEGACY])
            json.dump(chosen, open(cal_file, "w", encoding="utf-8"), indent=1)
            print("  calibrated on the 6 paper-2 scenes:", [c["spec"]["name"] for c in chosen if c["role"] == "calib"])
        for c in chosen:
            method = f"classical|{c['spec']['name']}|{c['role']}"
            if done(method):
                continue
            per_pair = {}
            for n, sc in scenes.items():
                pf = {}
                for x in sc["inputs"]:
                    EF.accumulate(pf, FM(CB.run_method(x, c["spec"]), sc["gt"], sc["dx"], sc["dy"]))
                per_pair[n] = {kk: float(np.mean(v)) for kk, v in pf.items()}
            save(method, per_pair)
            print(f"  classical done: {method}")
    for k, e in enumerate(entries, 1):
        if done(e["method"]):
            continue
        try:
            sd, meta = bm.load_checkpoint_flexible(e["path"], device)
            arch = (e.get("arch_override") or meta.get("arch") or meta.get("model_name") or e["arch"]
                    or bm.infer_arch_from_filename(Path(e["path"]).stem))
            model, _ = bm.build_model_extended(arch, device)
            r = model.load_state_dict(sd, strict=False)          # 16/11: fail loudly on missing weights
            if r.missing_keys:
                raise RuntimeError(f"missing keys for {e['method']}: {r.missing_keys[:5]} (+{len(r.missing_keys)})")
            if r.unexpected_keys:
                print(f"  NOTE {e['method']}: {len(r.unexpected_keys)} unexpected keys ignored, e.g. {r.unexpected_keys[:3]}", flush=True)
            model.eval()
            per_pair = {}
            with torch.no_grad():
                for n, sc in scenes.items():
                    pf = {}
                    for x in sc["inputs"]:
                        o = bm.run_dl_inference(model, x, device)
                        if not np.isfinite(o).all():
                            continue
                        EF.accumulate(pf, FM(o, sc["gt"], sc["dx"], sc["dy"]))
                    if not pf:
                        raise RuntimeError(f"all outputs non-finite on {n}")
                    per_pair[n] = {kk: float(np.mean(v)) for kk, v in pf.items()}
            save(e["method"], per_pair)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if k % 10 == 0 or k == len(entries):
                print(f"  [{k}/{len(entries)}] {e['method']}")
        except Exception as ex:
            failed.append(e["method"]); print(f"  [{k}/{len(entries)}] {e['method']} FAILED: {str(ex)[:90]}")
    summarize(out / "models", pairs, out / "summary.txt")
    summarize_all(out / "models", pairs, out / "summary_all.txt")
    summarize_seeds(out / "models", pairs, out / "summary_seeds.txt")
    notify("error" if failed else "done", f"external evaluation finished ({len(failed)} failed)")


if __name__ == "__main__":
    try:
        main()
        if MISSING:
            print("  MISSING EXTRA CHECKPOINTS:", MISSING)
            sys.exit(2)
    except KeyboardInterrupt:
        raise
    except BaseException as e:
        if not isinstance(e, SystemExit) or e.code not in (None, 0):
            try:
                from loso_notify import notify
                notify("error", f"eval_external stopped: {type(e).__name__}: {str(e)[:120]}")
            except Exception:
                pass
        raise
