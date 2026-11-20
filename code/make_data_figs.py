"""make_data_figs.py -- data figures for Section VI (final models): (a) mode C - mode A per network with 95% CI (inverted
cluster sign-flip, same as main_table_stats.py); (b) gain vs network-only latency (complexity.json), mode A.
-> loso_runs/figures/fig_modeCA.png, fig_gain_time.png"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
PHYS = Path(__file__).resolve().parent; D = PHYS / "loso_runs" / "external"; M = D / "models"; OUT = PHYS / "loso_runs" / "figures"
pairs = json.load(open(D / "pairs.json", encoding="utf-8"))["pairs"]; fam = {p["name"]: p["family"] for p in pairs}; names = [p["name"] for p in pairs]
cl = sorted(set(fam.values())); FI = np.array([cl.index(fam[n]) for n in names]); S = np.random.default_rng(0).choice([-1.0, 1.0], size=(20000, len(cl)))
I = json.load(open(M / "identity.json"))["per_pair"]
def gap(f): d = json.load(open(M / f"{f}.json"))["per_pair"]; return np.array([d[n]["psnr_al"] - I[n]["psnr_al"] for n in names])
def p_of(d, n=4000): null = (S[:n][:, FI] * d[None, :]).mean(1); return (1 + np.sum(np.abs(null) >= abs(d.mean()) - 1e-12)) / (1 + n)
def ci(d):
    m = d.mean(); span = max(1.0, 6 * d.std())
    def edge(sg):
        lo, hi = 0.0, span
        for _ in range(22):
            mid = (lo + hi) / 2
            if p_of(d - (m + sg * mid)) >= 0.05: lo = mid
            else: hi = mid
        return m + sg * lo
    return edge(-1), edge(1)
NETS = [("DnCNN", "dncnn", "mainL1", "dncnn"), ("DnCNN-S", "dncnn_small", "mainL1", "dncnn_small"), ("U-Net", "n2v_unet", "mainL1", "n2v_unet"),
        ("FFDNet-F", "ffdnetF", "faithL1", "ffdnet_faithful"), ("RRDBNet", "rrdbnet", "mainL1", "rrdbnet"), ("RRDBNet-S", "rrdbnet_small", "mainL1", "rrdbnet_small"),
        ("SRGAN gen.", "srgan", "mainL1", "srgan"), ("SRGAN gen.-S", "srgan_small", "mainL1", "srgan_small"), ("HetSRWGAN-F", "hetsrwganF", "faithL1", "hetsrwgan_faithful"),
        ("HetSRWGAN-F-S", "hetsrwganF_small", "faithL1", "hetsrwgan_faithful_small"), ("SwinIR-S", "swinir_small", "mainL1", "swinir_small"),
        ("SwinIR-L", "swinir_large", "mainL1", "swinir_large"), ("Restormer-F", "restormerF", "faithL1", "restormer_faithful"),
        ("Restormer-F-S", "restormerF_small", "faithL1", "restormer_faithful_small"), ("NAFNet-F", "nafnetF", "faithL1", "nafnet_faithful"),
        ("NAFNet-F-S", "nafnetF_small", "faithL1", "nafnet_faithful_small")]
# (a) C - A
rows = []
for lab, a, l, _ in NETS:
    d = gap(f"{a}__C__{l}") - gap(f"{a}__A__{l}"); lo, hi = ci(d); rows.append((lab, d.mean(), lo, hi))
fig, ax = plt.subplots(figsize=(3.5, 3.6)); y = np.arange(len(rows))[::-1]
for yy, (lab, m, lo, hi) in zip(y, rows):
    ax.plot([lo, hi], [yy, yy], color="0.3", lw=1); ax.plot(m, yy, "o", color="black", ms=3.5)
ax.axvline(0, color="0.5", lw=0.8, ls="--"); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7)
ax.set_xlabel("Mode C − mode A, aligned PSNR (dB), 95% CI", fontsize=7.5); ax.tick_params(axis="x", labelsize=7)
plt.tight_layout(); fig.savefig(OUT / "fig_modeCA_final.png", dpi=300); plt.close(fig)
# (b) gain vs latency
C = {r["model"]: r for r in json.load(open(PHYS / "complexity.json"))["rows"]}
LAB = {"U-Net": (9.0, 0.49), "DnCNN-S": (10.0, 0.395), "NAFNet-F-S": (8.5, 0.285), "FFDNet-F": (21, 0.365), "Restormer-F-S": (11.5, 0.548), "SRGAN gen.-S": (30, 0.585), "DnCNN": (62, 0.545), "Restormer-F": (190, 0.585), "HetSRWGAN-F-S": (95, 0.42), "SRGAN gen.": (140, 0.35), "HetSRWGAN-F": (430, 0.335), "SwinIR-S": (1300, 0.505), "SwinIR-L": (2200, 0.41), "RRDBNet": (170, 0.29), "NAFNet-F": (36, 0.215), "RRDBNet-S": (19, 0.045)}
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for lab, a, l, ck in NETS:
    g = gap(f"{a}__A__{l}").mean(); t = C[ck]["latency_ms"]
    ax.plot(t, g, "o", color="black", ms=3.5); ax.annotate(lab, (t, g), xytext=LAB[lab], textcoords="data", fontsize=5.5, arrowprops=dict(arrowstyle="-", lw=0.4, color="0.5", shrinkA=0, shrinkB=2))
for lab, f in [("Gaussian blur", "classical__GaussBlur_s0.5__calib5"), ("Wiener", "classical__WienerFFT_s0.01__calib5")]:
    v = gap(f).mean(); ax.axhline(v, color="0.5", lw=0.8, ls="--"); ax.text(8500, v + 0.008, lab, fontsize=6, ha="right", color="0.3")
ax.axvline(33.3, color="0.5", lw=0.8, ls=":"); ax.text(35, 0.12, "33 ms (30 fps)", fontsize=6, color="0.3")
ax.set_ylim(0, 0.6); ax.set_xlim(8, 9000); ax.set_xscale("log")
ax.set_xlabel("Network-only latency (ms), RTX 4050 Laptop, 640×512, FP32", fontsize=7)
ax.set_ylabel("Gain over identity, mode A (dB)", fontsize=7); ax.tick_params(labelsize=7)
plt.tight_layout(); fig.savefig(OUT / "fig_gain_time_final2.png", dpi=300); plt.close(fig)
print("\n".join(f"{r[0]} {r[1]:+.3f} [{r[2]:+.3f},{r[3]:+.3f}]" for r in rows))
