"""main_table_stats.py -- statistics of the final main table under the rule fixed in ledger Part 30 (19/11, before 398e/f results).
Metric: aligned-PSNR gap to identity (median3 pipeline), 84 pairs, 23 clusters.  Test: cluster sign-flip (20,000 flips, seed 0) of
per-pair differences, effect = mean over pairs (as paired_tests.py), two-sided; Holm within each family.  F1: net - tuned blur (32).  F2: C - A per net (16) + pooled.
F3: net(A) - Wiener FFT calib5 (16).  -> loso_runs/external/main_table_stats.txt"""
import json
from pathlib import Path
import numpy as np
D = Path(__file__).resolve().parent / "loso_runs" / "external"; M = D / "models"
pairs = json.load(open(D / "pairs.json", encoding="utf-8"))["pairs"]; fam = {p["name"]: p["family"] for p in pairs}
names = [p["name"] for p in pairs]; clusters = sorted(set(fam.values()))
def pp(f): return json.load(open(M / f, encoding="utf-8"))["per_pair"]
I = pp("identity.json")
def gap(f): d = pp(f); return np.array([d[n]["psnr_al"] - I[n]["psnr_al"] for n in names])
NETS = [("DnCNN", "dncnn__{m}__mainL1"), ("DnCNN-S", "dncnn_small__{m}__mainL1"), ("U-Net (N2V arch.)", "n2v_unet__{m}__mainL1"),
        ("RRDBNet", "rrdbnet__{m}__mainL1"), ("RRDBNet-S", "rrdbnet_small__{m}__mainL1"), ("SRGAN gen.", "srgan__{m}__mainL1"),
        ("SRGAN gen.-S", "srgan_small__{m}__mainL1"), ("SwinIR-S", "swinir_small__{m}__mainL1"), ("SwinIR-L", "swinir_large__{m}__mainL1"),
        ("FFDNet-F", "ffdnetF__{m}__faithL1"), ("Restormer-F", "restormerF__{m}__faithL1"), ("Restormer-F-S", "restormerF_small__{m}__faithL1"),
        ("HetSRWGAN-F", "hetsrwganF__{m}__faithL1"), ("HetSRWGAN-F-S", "hetsrwganF_small__{m}__faithL1"),
        ("NAFNet-F", "nafnetF__{m}__faithL1"), ("NAFNet-F-S", "nafnetF_small__{m}__faithL1")]
G = {(lab, m): gap(f.format(m=m) + ".json") for lab, f in NETS for m in "AC"}
blur = gap("classical__GaussBlur_s0.5__calib5.json"); wien = gap("classical__WienerFFT_s0.01__calib5.json")
rng = np.random.default_rng(0); S = rng.choice([-1.0, 1.0], size=(20000, len(clusters)))
FI = np.array([clusters.index(fam[n]) for n in names])
def p_of(d, n=20000):
    null = (S[:n][:, FI] * d[None, :]).mean(1); return (1 + np.sum(np.abs(null) >= abs(d.mean()) - 1e-12)) / (1 + n)
def ci(d):
    m = d.mean(); span = max(1.0, 6 * d.std())
    def edge(sg):
        lo, hi = 0.0, span
        for _ in range(22):
            mid = (lo + hi) / 2
            if p_of(d - (m + sg * mid), 4000) >= 0.05: lo = mid
            else: hi = mid
        return m + sg * lo
    return edge(-1), edge(1)
def test(d):
    # same statistic as paired_tests.py: mean over pairs, cluster-level sign flips
    return d.mean(), p_of(d), int((d > 0).sum())
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj
L = []
def family(title, rows):
    res = [(lab,) + test(d) for lab, d in rows]; adj = holm(np.array([r[2] for r in res]))
    L.append(f"\n{title}  (n = {len(rows)}, Holm)"); L.append(f"  {'contrast':34s} {'mean':>7s} {'p':>8s} {'p_holm':>8s}  pairs>0")
    for (lab, mu, p, k), a in sorted(zip(res, adj), key=lambda t: -t[0][1]):
        L.append(f"  {lab:34s} {mu:+7.3f} {p:8.4f} {a:8.4f}  {k}/84{'  *' if a < 0.05 else ''}")
    L.append(f"  significant after Holm: {int((adj < 0.05).sum())}/{len(rows)}")
L.append("Gaps to identity (mean over 84 pairs):")
for lab, _ in NETS: L.append(f"  {lab:18s} A {G[(lab,'A')].mean():+.3f}   C {G[(lab,'C')].mean():+.3f}")
L.append(f"  tuned blur {blur.mean():+.3f}   Wiener FFT {wien.mean():+.3f}")
family("F1: network - tuned Gaussian blur (sigma 0.5, calib5)", [(f"{lab} {m}", G[(lab, m)] - blur) for lab, _ in NETS for m in "AC"])
family("F2: mode C - mode A per network", [(lab, G[(lab, 'C')] - G[(lab, 'A')]) for lab, _ in NETS])
pool = np.mean([G[(lab, 'C')] - G[(lab, 'A')] for lab, _ in NETS], axis=0); mu, p, k = test(pool)
L.append(f"  pooled C - A over 16 networks: {mu:+.3f} dB, p {p:.4f}, pairs>0 {k}/84 (not in the Holm family)")
pool2 = np.mean([G[(lab, 'C')] - G[(lab, 'A')] for lab, _ in NETS if lab != "RRDBNet-S"], axis=0); mu2, p2, _ = test(pool2)
L.append(f"  sensitivity, pooled without RRDBNet-S: {mu2:+.3f} dB, p {p2:.4f}")
family("F3: network (mode A) - Wiener FFT (calib5)", [(lab, G[(lab, 'A')] - wien) for lab, _ in NETS])
CL = [("Gaussian blur (sigma 0.5)", "classical__GaussBlur_s0.5__calib5"), ("BM3D", "classical__BM3D_s0.02__calib5"),
      ("Wiener (FFT)", "classical__WienerFFT_s0.01__calib5"), ("Wiener (spatial)", "classical__WienerSpatial_k3_nv0.00025__calib5"),
      ("Additional 3x3 median", "classical__Median_k3__calib5"), ("NLM", "classical__NLM_h3__calib5"), ("Bilateral", "classical__Bilateral_sc0.01_ss9__calib5")]
TAB = {}
L.append("\nTABLE III values: gap to identity, 95% CI (inverted cluster sign-flip), pairs improved")
for lab, _ in NETS:
    for m in "AC":
        d = G[(lab, m)]; lo, hi = ci(d); TAB[f"{lab}|{m}"] = [float(d.mean()), lo, hi, int((d > 0).sum())]
        L.append(f"  {lab:18s} {m}  {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  {int((d>0).sum())}/84")
for lab, f in CL:
    d = gap(f + ".json"); lo, hi = ci(d); TAB[lab] = [float(d.mean()), lo, hi, int((d > 0).sum())]
    L.append(f"  {lab:24s} {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  {int((d>0).sum())}/84")
json.dump(TAB, open(D / "main_table_values.json", "w"), indent=1)
(D / "main_table_stats.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
