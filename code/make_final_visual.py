"""make_final_visual.py -- Fig. 18 replacement (R2.4), final models (Michael 19/11: median pair).
Selection rule (fixed before looking at images): the external pair whose gain, averaged over the 16 primary networks in
mode A, is the median over the 84 pairs.  Crop: the 112x112 window where the method outputs disagree most (neutral).
Every panel affinely mapped to the reference (as in the metric) and shown with the reference's 0.5-99.5 % stretch;
label = full-frame aligned PSNR.  At most 4 panels per row.
-> loso_runs/figures/fig_final_visual.{png,pdf}, fig_final_visual_selection.txt"""
import json, sys
from pathlib import Path
import numpy as np, cv2, torch
PHYS = Path(__file__).resolve().parent; sys.path.insert(0, str(PHYS))
import reference_diagnostics as RD, eval_fold as EF, benchmark_modes_AC as bm, classical_baselines_sweep as CB
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); FM = EF.build_metric_fn(RD)
OUT = PHYS / "loso_runs" / "figures"; OUT.mkdir(parents=True, exist_ok=True); M = PHYS / "loso_runs" / "external" / "models"
PRIM = ["dncnn__A__mainL1", "dncnn_small__A__mainL1", "n2v_unet__A__mainL1", "rrdbnet__A__mainL1", "rrdbnet_small__A__mainL1",
        "srgan__A__mainL1", "srgan_small__A__mainL1", "swinir_small__A__mainL1", "swinir_large__A__mainL1", "ffdnetF__A__faithL1",
        "restormerF__A__faithL1", "restormerF_small__A__faithL1", "hetsrwganF__A__faithL1", "hetsrwganF_small__A__faithL1",
        "nafnetF__A__faithL1", "nafnetF_small__A__faithL1"]
I = json.load(open(M / "identity.json"))["per_pair"]
G = {n: np.mean([json.load(open(M / f"{k}.json"))["per_pair"][n]["psnr_al"] - I[n]["psnr_al"] for k in PRIM]) for n in I}
names = sorted(G, key=G.get); med = names[len(names) // 2]
sel = f"median pair (mean gain over the 16 mode-A networks): {med} ({G[med]:+.3f} dB); range over pairs {min(G.values()):+.2f}..{max(G.values()):+.2f}"
(OUT / "fig_final_visual_selection.txt").write_text(sel, encoding="utf-8"); print(sel, flush=True)
z = np.load(PHYS.parent / "gen_models" / "ref" / f"{med}.npz", allow_pickle=True)
x = z["x"].astype(np.float32); gt = z["gt"].astype(np.float32); dx, dy = float(z["dx"]), float(z["dy"])
def net(arch, ck):
    sd, meta = bm.load_checkpoint_flexible(str(PHYS / ck), dev); m, _ = bm.build_model_extended(arch, dev)
    m.load_state_dict(sd, strict=True); m.eval()
    with torch.no_grad(): return np.clip(bm.run_dl_inference(m, x, dev), 0, 1)
cal = {c["spec"]["name"]: c["spec"] for c in json.load(open(PHYS / "loso_runs" / "external" / "classical_calibration_noikea.json", encoding="utf-8"))}
P = {"180 K input (3×3 median)": x, "150 K reference": gt,
     "BM3D (tuned)": np.clip(CB.run_method(x, cal["BM3D_s0.02"]), 0, 1),
     "Wiener (tuned)": np.clip(CB.run_method(x, cal["WienerFFT_s0.01"]), 0, 1),
     "DnCNN (A)": net("dncnn", "finetune_output/ft_L1_dncnn_df2k+flir_noiseA_s0.pth"),
     "SwinIR-S (A)": net("swinir_small", "finetune_output/ft_L1_swinir_small_df2k+flir_noiseA_s0.pth"),
     "HetSRWGAN-F-S (A)": net("hetsrwgan_faithful_small", "finetune_output/ft_L1_hetsrwgan_faithful_small_df2k+flir_noiseA.pth"),
     "Restormer-F (A)": net("restormer_faithful", "finetune_output/ft_L1_restormer_faithful_df2k+flir_noiseA.pth")}
g = RD.shift_image(gt, dx, dy)
def fit(im):
    a, b = RD.affine_fit(RD.crop(im), RD.crop(g)); return a * im + b
outs = [fit(v) for k, v in P.items() if not k.startswith(("150", "180"))]
sd = np.std(np.stack(outs), 0).astype(np.float32); w = 112; m_ = w // 2
s = cv2.boxFilter(sd, -1, (w, w), normalize=False); H, W = gt.shape
s[:m_] = s[-m_:] = 0; s[:, :m_] = s[:, -m_:] = 0; s[int(H * (1 - 0.42 * W / H)) - m_:, :int(W * 0.42) + m_] = 0
y0, x0 = [int(v) - m_ for v in np.unravel_index(np.argmax(s), s.shape)]
lo, hi = np.percentile(gt, [0.5, 99.5])
fig, ax = plt.subplots(2, 4, figsize=(7.16, 3.7))
for a, (lab, im) in zip(ax.ravel(), P.items()):
    v = im if lab.startswith("150") else fit(im)
    v = np.clip((v - lo) / (hi - lo), 0, 1)
    a.imshow(v, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); a.add_patch(Rectangle((x0, y0), w, w, fill=False, ec="yellow", lw=1.0))
    ins = a.inset_axes([0.0, 0.0, 0.42, 0.42 * W / H]); ins.imshow(v[y0:y0 + w, x0:x0 + w], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values(): sp.set_edgecolor("yellow"); sp.set_linewidth(1.2)
    a.set_title(lab, fontsize=7, fontweight="bold"); a.set_xticks([]); a.set_yticks([])
    if not lab.startswith("150"):
        r = FM(im, gt, dx, dy)["psnr_al"] - FM(x, gt, dx, dy)["psnr_al"]
        a.set_xlabel("identity" if lab.startswith("180") else f"gain {r:+.2f} dB", fontsize=6.5)
plt.tight_layout(h_pad=1.2); fig.savefig(OUT / "fig_final_visual.png", dpi=300); fig.savefig(OUT / "fig_final_visual.pdf"); plt.close(fig)
print("done", med, flush=True)
