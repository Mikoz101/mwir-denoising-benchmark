"""Calibrated paired tests on the 84 external pairs (replaces the percentile cluster bootstrap, which had a
false-positive rate of 0.077 at alpha 0.05 with 23 clusters; claim_controls C5).
Test: cluster-level sign-flip randomisation of per-pair differences (exact under the null of a symmetric difference
distribution within clusters; 20,000 random flips of the 23 scene clusters). Effect = mean over pairs.
Families of comparisons, Holm-corrected within each family.  -> loso_runs/external/paired_tests.{txt,json}"""
import json, glob, collections
from pathlib import Path
import numpy as np
PHYS = Path(__file__).resolve().parent; M = PHYS / "loso_runs" / "external" / "models"
P = json.load(open(PHYS / "loso_runs" / "external" / "pairs.json", encoding="utf-8"))["pairs"]; fam = {p["name"]: p["family"] for p in P}
IDN = json.load(open(next(iter(glob.glob(str(M / "*identity*.json"))))))["per_pair"]
NAMES = sorted(n for n in IDN if n in fam); FAMS = sorted({fam[n] for n in NAMES}); FI = np.array([FAMS.index(fam[n]) for n in NAMES])
rng = np.random.default_rng(0); FLIPS = rng.choice([-1.0, 1.0], (20000, len(FAMS)))

def gap(key):
    f = M / f"{key}.json"
    if not f.exists(): return None
    pp = json.load(open(f))["per_pair"]; return np.array([pp[n]["psnr_al"] - IDN[n]["psnr_al"] for n in NAMES])

FL_CI = FLIPS[:4000]
def _p(d):
    obs = d.mean(); null = (FL_CI[:, FI] * d[None, :]).mean(1)
    return (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (len(null) + 1)

def flip_ci(d, alpha=0.05):
    """95% CI by inverting the cluster sign-flip test: all shifts delta with p(d - delta) >= alpha (claim control C5:
    the percentile cluster bootstrap was anti-conservative, FPR 0.077)."""
    m = d.mean(); span = max(1.0, 6 * d.std())
    def edge(sign):
        lo, hi = 0.0, span                      # distance from the mean: p(at lo) >= alpha, p(at hi) < alpha
        for _ in range(22):
            mid = (lo + hi) / 2
            if _p(d - (m + sign * mid)) >= alpha: lo = mid
            else: hi = mid
        return m + sign * lo
    return edge(-1), edge(+1)

def test(d):
    obs = d.mean(); null = (FLIPS[:, FI] * d[None, :]).mean(1)
    p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (len(null) + 1)
    lo, hi = flip_ci(d)
    return float(obs), float(lo), float(hi), float(p), int((d > 0).sum())

def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, k in enumerate(o): run = max(run, (m - i) * ps[k]); adj[k] = min(1.0, run)
    return adj

def family(title, rows, L, R):
    rows = [(lab, d) for lab, d in rows if d is not None]
    if not rows: return
    res = [(lab,) + test(d) for lab, d in rows]; adj = holm(np.array([r[4] for r in res]))
    L.append(""); L.append(f"== {title}  (n pairs {len(NAMES)}, {len(FAMS)} clusters; p = cluster sign-flip, Holm within family; 95% CI = inverted sign-flip test, unadjusted)")
    for (lab, m, lo, hi, p, npos), pa in zip(res, adj):
        L.append(f"  {lab:<48} {m:+.3f} [{lo:+.3f},{hi:+.3f}]  p {p:.4f}  p_holm {pa:.4f}  {'*' if pa < 0.05 else ' '}  {npos}/{len(NAMES)} pairs >0")
        R.setdefault(title, []).append(dict(label=lab, mean=m, ci=[lo, hi], p=p, p_holm=float(pa), n_pos=npos))

def mean_over(keys_a, keys_b):
    pairs = [(gap(a), gap(b)) for a, b in zip(keys_a, keys_b)]; pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    return (np.mean([a - b for a, b in pairs], 0), len(pairs)) if pairs else (None, 0)

def main():
    L = [" ".join(__doc__.splitlines()[:2])]; R = {}
    small = ["dncnn_small", "hetsrwgan_small", "n2v_unet", "nafnet_small", "rrdbnet_small"]
    paper = sorted({Path(f).stem.split("__")[0] for f in glob.glob(str(M / "*__paperL1.json"))} - {"cyclegan"})
    # 1. VGG vs L1
    rows = []
    for mode in "AC":
        d, n = mean_over([f"{a}__{mode}__paperVGG" for a in paper], [f"{a}__{mode}__paperL1" for a in paper]); rows.append((f"paper models, mode {mode}: VGG - L1 (mean of {n} archs)", d))
    for mode in ["A", "C", "G5", "R"]:
        d, n = mean_over([f"{a}__{mode}__VGG__ikea" for a in small], [f"{a}__{mode}__L1__ikea" for a in small]); rows.append((f"LOSO fold_ikea, mode {mode}: VGG - L1 ({n} archs)", d))
    family("Fine-tuning loss: VGG - L1 (IKEA-free models)", rows, L, R)
    # 2. noise mode after fine-tuning
    rows = []
    for loss in ["L1", "VGG"]:
        for m in ["C", "G5", "R"]:
            d, n = mean_over([f"{a}__{m}__{loss}__ikea" for a in small], [f"{a}__A__{loss}__ikea" for a in small]); rows.append((f"after FT ({loss}): {m} - A ({n} archs)", d))
    for m in ["C"]:
        for loss in ["paperL1", "paperVGG"]:
            d, n = mean_over([f"{a}__{m}__{loss}" for a in paper], [f"{a}__A__{loss}" for a in paper]); rows.append((f"paper models ({loss}): C - A ({n} archs)", d))
    family("Pre-training noise mode after fine-tuning", rows, L, R)
    # 3. zero-shot noise mode
    zs = sorted({Path(f).stem.split("__")[0] for f in glob.glob(str(M / "*__zeroshot.json"))})
    rows = []
    for a_, b_ in [("G5", "A"), ("C", "A"), ("C", "G5"), ("F5", "G5"), ("R", "A")]:
        archs = small if (a_, b_) == ("C", "A") else zs   # C - A over the five ablation architectures, as reported in VI-B (fix 2026-11-20; was all 19 zero-shot archs)
        d, n = mean_over([f"{a}__{a_}__zeroshot" for a in archs], [f"{a}__{b_}__zeroshot" for a in archs]); rows.append((f"zero-shot: {a_} - {b_} ({n} archs)", d))
    family("Pre-training noise mode without fine-tuning", rows, L, R)
    # 3b. PRE-SPECIFIED main configuration (review M3): one entry per architecture = the paper protocol fixed in v1
    #     (pre-training mode A, L1 fine-tuning on the 5 pairs seq1-4+scd01, trained 2026-04, before the external set existed)
    pre = [k for k in sorted(Path(f).stem for f in glob.glob(str(M / "*__A__paperL1.json"))) if not k.startswith("cyclegan")]
    blur = sorted(Path(f).stem for f in glob.glob(str(M / "classical__GaussBlur_*__calib5.json")))
    if blur:
        gb = gap(blur[0])
        family(f"PRE-SPECIFIED main table (mode A, L1, paper models; {len(pre)} archs) vs tuned Gaussian blur ({blur[0]}, {gb.mean():+.3f})",
               [(f"{k} - blur", gap(k) - gb) for k in sorted(pre, key=lambda k: -gap(k).mean())], L, R)
        bm3d = gap("classical__BM3D_s0.02__calib5")
        if bm3d is not None:
            family("PRE-SPECIFIED main table vs BM3D (calib5)", [(f"{k} - BM3D", gap(k) - bm3d) for k in sorted(pre, key=lambda k: -gap(k).mean())], L, R)
    # 3b2. methods outside the paper-model grid (adversarial / re-implemented; review 1437 M1b, M2) vs blur and vs best pre-specified
    if blur:
        extra = [k for k in ["deal__A__faithful_paperL1", "deal__A__faithful_zeroshot", "deal__C__zs_sigin", "realesrgan__A__zeroshot",
                             "realesrgan__C__zeroshot", "realesrgan__A__clean5", "realesrgan__C__clean5", "realesrgan__C__paperFT"]
                 if (M / f"{k}.json").exists()]
        family(f"Other methods (Real-ESRGAN, DEAL re-implementation) vs tuned Gaussian blur ({blur[0]})",
               [(f"{k} - blur", gap(k) - gb) for k in extra], L, R)
        bestpre = max(pre, key=lambda k: gap(k).mean())
        family(f"Other methods vs best pre-specified model ({bestpre}, {gap(bestpre).mean():+.3f})",
               [(f"{k} - {bestpre}", gap(k) - gap(bestpre)) for k in extra], L, R)
    # 3c. pre-training DATA SOURCE ablation (jobs 154; review M11): mean over dncnn_small/hetsrwgan_small/nafnet_small, mode A
    A3 = ["dncnn_small", "hetsrwgan_small", "nafnet_small"]; rows = []
    for lab, x, y in [("zero-shot: FLIR-only - mixed", "zeroshot_flironly", "zeroshot"), ("zero-shot: natural-only - mixed", "zeroshot_natonly", "zeroshot"),
                      ("FT L1: FLIR-only - mixed", "L1_flironly", "L1__ikea"), ("FT L1: natural-only - mixed", "L1_natonly", "L1__ikea"),
                      ("FT L1: FLIR-only - natural-only", "L1_flironly", "L1_natonly"), ("FT VGG: FLIR-only - mixed", "VGG_flironly", "VGG__ikea"),
                      ("FT VGG: natural-only - mixed", "VGG_natonly", "VGG__ikea")]:
        d, n = mean_over([f"{a}__A__{x}" for a in A3], [f"{a}__A__{y}" for a in A3]); rows.append((f"{lab} ({n} archs)", d))
    family("Pre-training data source (FLIR thermal vs natural vs mixed), mode A", rows, L, R)
    # 3d. fine-tuning target: temporal mean vs single frame (job 158m)
    A5 = ["dncnn_small", "hetsrwgan_small", "nafnet_small", "n2v_unet", "rrdbnet_small"]; rows = []
    for loss in ["L1", "VGG"]:
        d, n = mean_over([f"{a}__A__{loss}_mT__ikea" for a in A5], [f"{a}__A__{loss}__ikea" for a in A5]); rows.append((f"{loss}: mean target - single frame ({n} archs)", d))
    family("Fine-tuning target: 150K temporal mean vs single 150K frame", rows, L, R)
    # 4. every model vs the best (all IKEA-free entries)
    keys = [Path(f).stem for f in glob.glob(str(M / "*.json")) if Path(f).stem.endswith(("paperL1", "paperVGG", "__ikea", "calib5"))
            and not Path(f).stem.startswith("cyclegan")]
    G = {k: gap(k) for k in keys}; best = max(G, key=lambda k: G[k].mean())
    rows = [(f"{k} - {best}", G[k] - G[best]) for k in sorted(G, key=lambda k: -G[k].mean()) if k != best]
    family(f"Every IKEA-free model vs the best ({best}, {G[best].mean():+.3f})", rows, L, R)
    nd = sum(1 for r in R[next(k for k in R if k.startswith("Every"))] if r["p_holm"] >= 0.05)
    L.append(f"  -> {nd} of {len(rows)} models not significantly different from the best (Holm 0.05)")
    # 5. every IKEA-free model vs the tuned Gaussian blur (claim control C8; trivial-smoothing baseline)
    blur = [Path(f).stem for f in glob.glob(str(M / "classical__GaussBlur_*__calib5.json"))]
    if blur:
        b = blur[0]; gb = gap(b)
        rows = [(f"{k} - {b}", G[k] - gb) for k in sorted(G, key=lambda k: -G[k].mean()) if not k.startswith("classical__GaussBlur")]
        fam5 = f"Every IKEA-free model vs tuned Gaussian blur ({b}, {gb.mean():+.3f})"
        family(fam5, rows, L, R)
        rr = R[fam5]
        L.append(f"  -> significantly better than blur: {sum(r['p_holm'] < 0.05 and r['mean'] > 0 for r in rr)}; "
                 f"not different: {sum(r['p_holm'] >= 0.05 for r in rr)}; significantly worse: {sum(r['p_holm'] < 0.05 and r['mean'] < 0 for r in rr)}  (of {len(rr)})")
    else:
        L.append("  (no classical__GaussBlur_*__calib5.json yet: run eval_external.py --classical-noikea)")
    (PHYS / "loso_runs" / "external" / "paired_tests.txt").write_text("\n".join(L), encoding="utf-8")
    json.dump(R, open(PHYS / "loso_runs" / "external" / "paired_tests.json", "w"), indent=1)
    print("\n".join(L))

if __name__ == "__main__":
    main()
