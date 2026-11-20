"""main_table_extra.py -- numbers printed in the revised manuscript that had no output file (internal review M4, 19/11).
Reuses the data and the test of main_table_stats.py (cluster sign-flip, 20,000 flips, seed 0; Holm within family).
Blocks: (1) Spearman parameters vs gain (VI-C); (2) raw (unaligned) PSNR gains (IV-A); (3) BPR5 front end:
median alone, networks, network - median alone (post hoc family, Holm), Spearman with the main pipeline (V-A, VIII);
(4) post hoc family: network - BM3D (R3.10).  Output: loso_runs/external/main_table_extra.txt"""
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
D = ROOT / "loso_runs" / "external"; M = D / "models"; MB = ROOT / "loso_runs" / "external_bpr5_fixshift" / "models"
pairs = json.load(open(D / "pairs.json", encoding="utf-8"))["pairs"]; fam = {p["name"]: p["family"] for p in pairs}
names = [p["name"] for p in pairs]; clusters = sorted(set(fam.values()))
def pp(folder, f): return json.load(open(folder / f, encoding="utf-8"))["per_pair"]
def gap(folder, f, key="psnr_al"):
    I = pp(folder, "identity.json"); d = pp(folder, f); return np.array([d[n][key] - I[n][key] for n in names])
NETS = [("DnCNN", "dncnn__{m}__mainL1", "dncnn"), ("DnCNN-S", "dncnn_small__{m}__mainL1", "dncnn_small"),
        ("U-Net (N2V arch.)", "n2v_unet__{m}__mainL1", "n2v_unet"), ("RRDBNet", "rrdbnet__{m}__mainL1", "rrdbnet"),
        ("RRDBNet-S", "rrdbnet_small__{m}__mainL1", "rrdbnet_small"), ("SRGAN gen.", "srgan__{m}__mainL1", "srgan"),
        ("SRGAN gen.-S", "srgan_small__{m}__mainL1", "srgan_small"), ("SwinIR-S", "swinir_small__{m}__mainL1", "swinir_small"),
        ("SwinIR-L", "swinir_large__{m}__mainL1", "swinir_large"), ("FFDNet-F", "ffdnetF__{m}__faithL1", "ffdnet_faithful"),
        ("Restormer-F", "restormerF__{m}__faithL1", "restormer_faithful"), ("Restormer-F-S", "restormerF_small__{m}__faithL1", "restormer_faithful_small"),
        ("HetSRWGAN-F", "hetsrwganF__{m}__faithL1", "hetsrwgan_faithful"), ("HetSRWGAN-F-S", "hetsrwganF_small__{m}__faithL1", "hetsrwgan_faithful_small"),
        ("NAFNet-F", "nafnetF__{m}__faithL1", "nafnet_faithful"), ("NAFNet-F-S", "nafnetF_small__{m}__faithL1", "nafnet_faithful_small")]
rng = np.random.default_rng(0); S = rng.choice([-1.0, 1.0], size=(20000, len(clusters)))
FI = np.array([clusters.index(fam[n]) for n in names])
def p_of(d):
    null = (S[:, FI] * d[None, :]).mean(1); return (1 + np.sum(np.abs(null) >= abs(d.mean()) - 1e-12)) / (1 + len(S))
def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj
def rank(x): return np.argsort(np.argsort(x)).astype(float)
def spearman(x, y, nperm=20000):
    rx, ry = rank(np.asarray(x)), rank(np.asarray(y)); r = np.corrcoef(rx, ry)[0, 1]
    g = np.random.default_rng(1); null = np.array([np.corrcoef(rx, g.permutation(ry))[0, 1] for _ in range(nperm)])
    return r, (1 + np.sum(np.abs(null) >= abs(r) - 1e-12)) / (1 + nperm)
L = []
def family(title, rows):
    res = [(lab, d.mean(), p_of(d), int((d > 0).sum())) for lab, d in rows]; adj = holm(np.array([r[2] for r in res]))
    L.append(f"\n{title}  (n = {len(rows)}, Holm within this post hoc family)")
    for (lab, mu, p, k), a in sorted(zip(res, adj), key=lambda t: -t[0][1]):
        L.append(f"  {lab:34s} {mu:+7.3f} p {p:.4f} p_holm {a:.4f}  {k}/84{'  *' if a < 0.05 else ''}")
    L.append(f"  significant after Holm: {int((adj < 0.05).sum())}/{len(rows)}; positive among them: {sum(1 for r, a in zip(res, adj) if a < 0.05 and r[1] > 0)}")
cx = {r["model"]: r for r in json.load(open(ROOT / "complexity.json", encoding="utf-8"))["rows"]}
G = {(lab, m): gap(M, f.format(m=m) + ".json") for lab, f, _ in NETS for m in "AC"}
# (1) Spearman parameters vs mean gain
L.append("(1) Spearman rank correlation, parameters vs mean aligned gain (16 networks; permutation p, 20,000)")
for m in "AC":
    r, p = spearman([cx[k]["params"] for _, _, k in NETS], [G[(lab, m)].mean() for lab, _, _ in NETS])
    L.append(f"  mode {m}: rho {r:+.3f}, p {p:.4f}")
# (2) raw PSNR
raw = {(lab, m): gap(M, f.format(m=m) + ".json", "psnr_raw").mean() for lab, f, _ in NETS for m in "AC"}
v = np.array(list(raw.values())); kmin = min(raw, key=raw.get); kmax = max(raw, key=raw.get)
L.append(f"\n(2) Raw (unaligned) PSNR gain over identity, 32 configurations: min {v.min():+.3f} ({kmin}), max {v.max():+.3f} ({kmax}), median {np.median(v):+.3f}")
# (3) BPR5 front end
med = gap(MB, "classical__Median_k3__calib5.json")
L.append(f"\n(3) BPR5 front end (loso_runs/external_bpr5_fixshift): additional 3x3 median alone {med.mean():+.3f} dB over the BPR5 identity")
GB = {(lab, m): gap(MB, f.format(m=m) + ".json") for lab, f, _ in NETS for m in "AC"}
vb = np.array([GB[k].mean() for k in GB]); L.append(f"  networks: {vb.min():+.3f} .. {vb.max():+.3f} dB")
family("  F-BPR5: network - median alone (BPR5 pipeline)", [(f"{lab} {m}", GB[(lab, m)] - med) for lab, _, _ in NETS for m in "AC"])
r, p = spearman([G[k].mean() for k in GB], [GB[k].mean() for k in GB])
L.append(f"  Spearman, main-pipeline gain vs BPR5 gain over 32 configurations: rho {r:+.3f}, p {p:.4f}")
# (4) BM3D
bm3d = gap(M, "classical__BM3D_s0.02__calib5.json")
L.append(f"\n(4) BM3D (calib5) mean gain {bm3d.mean():+.3f} dB")
family("  F-BM3D: network - BM3D", [(f"{lab} {m}", G[(lab, m)] - bm3d) for lab, _, _ in NETS for m in "AC"])
(D / "main_table_extra.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
