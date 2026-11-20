"""size_analysis.py -- Michael 15/11: is network capacity the bottleneck?  Gain over the 3x3-median input
(pre-specified 16: mode A, L1, paper models) vs number of parameters; Spearman with a permutation p.
Context lines: temporal mean of the 180K stack (noise-removal ceiling, +0.44 dB) and large models outside the 16.
-> loso_runs/external/size_analysis.{txt,png,pdf}"""
import csv, json, re
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
PHYS = Path(__file__).resolve().parent; E = PHYS / "loso_runs" / "external"
P = {}
for x in csv.DictReader(open(PHYS / "loso_runs" / "model_audit" / "audit.csv", encoding="utf-8")):
    if "finetune_output" in x["file"] and x["params"]: P[x["arch"]] = int(float(x["params"]))
G = {}
for line in open(E / "tables_ci.txt", encoding="utf-8"):
    m = re.match(r"\s+([a-z0-9_]+)\|A\|paperL1\s+([+-][0-9.]+)\s+\[([+-][0-9.]+),([+-][0-9.]+)\]", line)
    if m and m.group(1) not in G and m.group(1) != "cyclegan": G[m.group(1)] = tuple(float(v) for v in m.group(2, 3, 4))
k = sorted(set(P) & set(G), key=P.get)
x = np.array([P[a] for a in k], float); y = np.array([G[a][0] for a in k])
rk = lambda v: np.argsort(np.argsort(v)).astype(float); rho = float(np.corrcoef(rk(x), rk(y))[0, 1])
rng = np.random.default_rng(0); pv = float(np.mean([abs(np.corrcoef(rk(x), rk(rng.permutation(y)))[0, 1]) >= abs(rho) - 1e-12 for _ in range(20000)]))
L = [f"pre-specified models (mode A, L1): n = {len(k)}; parameters {x.min()/1e6:.2f}M - {x.max()/1e6:.2f}M (x{x.max()/x.min():.0f})",
     f"Spearman(params, gain over 3x3-median input) = {rho:+.3f}, permutation p = {pv:.3f}", ""]
L += [f"  {a:<18} {P[a]/1e6:7.2f}M  {G[a][0]:+.3f} [{G[a][1]:+.3f},{G[a][2]:+.3f}]" for a in k]
L += ["", "context: temporal mean of the 180K stack (no network) +0.44 dB (ledger 3.5); best network +0.49"]
(E / "size_analysis.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
fig, ax = plt.subplots(figsize=(5.4, 2.8))
NM = {"nafnet_small": "NAFNet-S", "restormer_small": "Restormer-S", "nafnet": "NAFNet", "dncnn_small": "DnCNN-S",
      "hetsrwgan_small": "HetSRWGAN-S", "restormer": "Restormer", "srgan_small": "SRGAN-S", "n2v_unet": "N2V",
      "ffdnet": "FFDNet", "dncnn": "DnCNN", "swinir_small": "SwinIR-S", "hetsrwgan": "HetSRWGAN",
      "rrdbnet_small": "RRDBNet-S", "srgan": "SRGAN", "swinir_large": "SwinIR-L", "rrdbnet": "RRDBNet"}
cols = plt.get_cmap("tab20").colors; marks = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "p", "h", "*", "d", "8", "H", "o"]
for i, a in enumerate(k):
    xi, yi, lo_, hi_ = P[a] / 1e6, G[a][0], G[a][1], G[a][2]
    ax.errorbar([xi], [yi], yerr=[[yi - lo_], [hi_ - yi]], fmt=marks[i], ms=4.5, lw=0.6, capsize=1.5,
                color=cols[(2 * i) % 20 if i < 10 else (2 * i + 1) % 20], mec="k", mew=0.3,
                label=f"{NM.get(a, a)} ({P[a] / 1e6:.2f}M)")
ax.axhline(0.44, ls="--", lw=0.7, color="gray", label="temporal mean of 180K stack\n(no network)"); ax.legend(fontsize=5.2, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, handletextpad=0.3, labelspacing=0.35)
NM = {"nafnet_small": "NAFNet-S", "restormer_small": "Restormer-S", "nafnet": "NAFNet", "dncnn_small": "DnCNN-S",
      "hetsrwgan_small": "HetSRWGAN-S", "restormer": "Restormer", "srgan_small": "SRGAN-S", "n2v_unet": "N2V",
      "ffdnet": "FFDNet", "dncnn": "DnCNN", "swinir_small": "SwinIR-S", "hetsrwgan": "HetSRWGAN",
      "rrdbnet_small": "RRDBNet-S", "srgan": "SRGAN", "swinir_large": "SwinIR-L", "rrdbnet": "RRDBNet"}
ax.set_xscale("log"); ax.set_xlabel("parameters (M)", fontsize=7); ax.set_ylabel("aligned-PSNR gain over\n3x3-median input (dB)", fontsize=7)
ax.tick_params(labelsize=6); ax.set_title(f"Spearman $\\rho$ = {rho:+.2f} (p = {pv:.2f}), n = {len(k)}", fontsize=7)
fig.subplots_adjust(left=0.12, right=0.68, bottom=0.15, top=0.9); fig.savefig(E / "size_analysis.png", dpi=300); fig.savefig(E / "size_analysis.pdf")
