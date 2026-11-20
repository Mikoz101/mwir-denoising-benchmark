"""Audit of the 'spurious structure' and 'hot-spot' proxies of radiometric_fidelity.py before any claim is written.
Known confounds found on 2026-11-11: (i) the spurious proxy fires on sub-pixel edge displacement (identity shifted
by 0.5 px -> 569 ppm, 1 px -> 7,338 ppm); (ii) hot_bias falls with any smoothing (Gaussian sigma 1 -> -3.4 %) and the
input pipeline clips the hottest ~0.5-1 % of pixels at 1.0. This script separates these effects.
Per method and pair (84 external pairs, same frame):
  sp_raw        spurious ppm as in radiometric_fidelity (sigma 1.5, 8 % from BOTH smoothed input and reference)
  sp_flow       same after warping the output onto the input with dense optical flow (DIS) -> removes displacement
  sp_flat       sp_flow restricted to pixels farther than 3 px from any input/reference edge -> new blobs/texture
  sp_edge       sp_flow on edge-adjacent pixels
  hot_unclip    hot_bias on the hottest 0.5 % reference pixels that are NOT saturated in the input
  hot_matched   the same for the input blurred to the method's own high-frequency energy (matched-smoothing control)
  top_range     99.9th percentile of output minus that of input (range compression of hot spots)
Controls: identity, identity shifted 0.5/1 px, identity blurred (sigma 1), identity + 20 synthetic 10 %-amplitude blobs
(positive control: must be detected), identity warped by a smooth random field (max 1 px; must vanish after flow).
Methods: identity controls, HetSRWGAN-G A L1, SwinIR-S A L1, Real-ESRGAN C clean5 (if present), DiffIR-S (A/C, c5 if
present else old), DifIISR A/C FT (c5 if present), DiffBIR. Also writes example montages with masks.
  python hallucination_audit.py -> loso_runs/radiometric/audit.{json,txt}, audit_montage_*.png"""
import sys, json, collections
from pathlib import Path
import numpy as np, cv2
sys.argv = sys.argv[:1]
import radiometric_fidelity as RF, reference_diagnostics as RD
PHYS = RF.PHYS; GEN = RF.GENOUT; OUTD = RF.OUTD
rng = np.random.default_rng(0)

def png(d):
    def f(n, r):
        q = GEN / d / f"{n}.png"
        if not q.exists(): return None
        im = cv2.imdecode(np.fromfile(str(q), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
        im = im.mean(2) if im.ndim == 3 else im
        return im / (65535.0 if im.max() > 255 else 255.0)
    return f

def to8(v): return (np.clip(v, 0, 1) * 255).astype(np.uint8)
DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def warp_to(o, x):
    flow = DIS.calc(to8(x), to8(o), None)          # x(p) ~ o(p + flow)
    H, W = x.shape; gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(o.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def hf_energy(v): return float(np.var(v - cv2.GaussianBlur(v, (0, 0), 1.5)))

def blur_to_match(x, target_hf):
    best = x; bd = abs(hf_energy(x) - target_hf)
    for s in np.linspace(0.3, 3.0, 28):
        b = cv2.GaussianBlur(x, (0, 0), float(s)); d = abs(hf_energy(b) - target_hf)
        if d < bd: best, bd = b, d
    return best

def audit(o, r, ab):
    a, b = ab; A = lambda v: a * v + b
    g = RD.crop(RD.shift_image(r["gt"], r["dx"], r["dy"])); x = RD.crop(r["x"]).astype(np.float32)
    o = RD.crop(np.clip(o.astype(np.float32), 0, 1))
    sm = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), 1.5)
    def spmask(oo):
        return (np.abs(A(sm(oo)) - sm(g)) > 0.08) & (np.abs(sm(oo) - sm(x)) > 0.08)
    m_raw = spmask(o); ow = warp_to(o, x); m_flow = spmask(ow)
    edges = cv2.dilate(cv2.Canny(to8(cv2.GaussianBlur(x, (0, 0), 1)), 20, 60) | cv2.Canny(to8(cv2.GaussianBlur(g, (0, 0), 1)), 20, 60),
                       np.ones((7, 7), np.uint8)) > 0
    d = dict(sp_raw=1e6 * m_raw.mean(), sp_flow=1e6 * m_flow.mean(),
             sp_flat=1e6 * (m_flow & ~edges).sum() / max((~edges).sum(), 1), sp_edge=1e6 * (m_flow & edges).sum() / max(edges.sum(), 1))
    hot = (g >= np.percentile(g, 99.5)) & (x < 0.995)
    d["hot_unclip"] = 100 * float(np.mean(A(o)[hot] - g[hot])) if hot.any() else float("nan")
    xm = blur_to_match(x, hf_energy(o))
    d["hot_matched"] = 100 * float(np.mean(A(xm)[hot] - g[hot])) if hot.any() else float("nan")
    d["hot_input"] = 100 * float(np.mean(A(x)[hot] - g[hot])) if hot.any() else float("nan")
    d["top_range"] = 100 * float(np.percentile(o, 99.9) - np.percentile(x, 99.9))
    return d, (x, g, o, m_flow & ~edges)

def blobs(x, k=20, amp=0.10):
    y = x.copy(); H, W = x.shape
    for _ in range(k):
        cy, cx = rng.integers(20, H - 20), rng.integers(20, W - 20); s = rng.uniform(2, 4)
        yy, xx = np.ogrid[:H, :W]; y += amp * np.sign(rng.normal()) * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
    return np.clip(y, 0, 1)

def smooth_warp(x, mx=1.0):
    H, W = x.shape; f = [cv2.resize(rng.normal(0, 1, (8, 10)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for _ in range(2)]
    f = [mx * v / max(np.abs(v).max(), 1e-6) for v in f]; gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(x.astype(np.float32), gx + f[0], gy + f[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def main():
    R = RF.load_refs(); fam = {n: r["family"] for n, r in R.items()}
    AB = {n: RD.affine_fit(RD.crop(r["x"]), RD.crop(RD.shift_image(r["gt"], r["dx"], r["dy"]))) for n, r in R.items()}
    M = collections.OrderedDict()
    M["identity"] = lambda n, r: r["x"]
    M["ctrl: shift 0.5 px"] = lambda n, r: RD.shift_image(r["x"], 0.5, 0.0)
    M["ctrl: shift 1 px"] = lambda n, r: np.roll(r["x"], 1, axis=1)
    M["ctrl: smooth warp <=1 px"] = lambda n, r: smooth_warp(r["x"])
    M["ctrl: blur sigma 1"] = lambda n, r: cv2.GaussianBlur(r["x"], (0, 0), 1.0)
    M["ctrl: +20 blobs (positive)"] = lambda n, r: blobs(r["x"])
    import torch, benchmark_modes_AC as bm
    dev = torch.device("cpu")
    for label, rel, arch in [("HetSRWGAN-G A L1", "finetune_output/ft_L1_hetsrwgan_df2k+flir.pth", "hetsrwgan"),
                             ("SwinIR-S A L1", "finetune_output/ft_L1_swinir_small_df2k+flir_noiseA.pth", "swinir_small"),
                             ("Real-ESRGAN C clean5", "loso_runs/fold_ikea/realesrgan_C/best_ft_G.pth", "realesrgan")]:
        p = PHYS / rel
        if not p.exists(): print("missing", p); continue
        try:
            sd, meta = bm.load_checkpoint_flexible(p, dev); model, _ = bm.build_model_extended(arch, dev)
            try: model.load_state_dict(sd, strict=True)
            except RuntimeError: model.load_state_dict(sd, strict=False)
            model.eval(); M[label] = (lambda m: (lambda n, r: bm.run_dl_inference(m, r["x"], dev)))(model)
        except Exception as ex: print("skip", label, str(ex)[:120])
    for lab, cands in [("DiffIR-S A FT", ["diffirS_A_c5_finetune", "diffirS_A_finetune"]), ("DiffIR-S C FT", ["diffirS_C_c5_finetune", "diffirS_C_finetune"]), ("DiffIR-S A FT 1-step", ["diffirS_A_c5_finetune_onestep"]), ("DiffIR-S C FT 1-step", ["diffirS_C_c5_finetune_onestep"]), ("DiffIR-S A regression twin FT", ["diffirS_A_reg_c5_finetune_reg"]), ("DiffIR-S C regression twin FT", ["diffirS_C_reg_c5_finetune_reg"]),
                       ("DifIISR A FT", ["difiisr_x1_ft_A_c5", "difiisr_x1_ft_A"]), ("DifIISR C FT", ["difiisr_x1_ft_C_c5", "difiisr_x1_ft_C"]),
                       ("DiffBIR zero-shot", ["diffbir_all"])]:
        d = next((c for c in cands if (GEN / c).exists()), None)
        if d: M[f"{lab} [{d}]"] = png(d)
    res = {}; ex_pairs = sorted(R)[::14][:6]; examples = collections.defaultdict(dict)
    import torch
    for lab, fn in M.items():
        per = {}
        with torch.no_grad():
            for n, r in R.items():
                o = fn(n, r)
                if o is None: continue
                per[n], viz = audit(o, r, AB[n])
                if n in ex_pairs: examples[n][lab] = viz
        res[lab] = per; print(f"  {lab}: {len(per)} pairs", flush=True)
        json.dump(res, open(OUTD / "audit.json", "w"), default=float)
    keys = ["sp_raw", "sp_flow", "sp_flat", "sp_edge", "hot_input", "hot_unclip", "hot_matched", "top_range"]
    L = ["HALLUCINATION / HOT-SPOT AUDIT, 84 external pairs. spurious in ppm: median [mean]; hot/top in % range: mean [95% cluster CI]", "",
         f"{'method':<44}" + "".join(f"{k:>22}" for k in keys)]
    for lab, per in res.items():
        row = ""
        for k in keys:
            vals = {n: v[k] for n, v in per.items() if np.isfinite(v[k])}
            if k.startswith("sp_"):
                row += f"{np.median(list(vals.values())):>12.0f} [{np.mean(list(vals.values())):>7.0f}]"
            else:
                m, lo, hi = RF.cluster_ci(vals, fam); row += f"{m:>8.2f} [{lo:>5.2f},{hi:>5.2f}]"
        L.append(f"{lab:<44}" + row)
    (OUTD / "audit.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))
    for n, dd in examples.items():   # raw arrays for readable zoom figures (spurious_zoom_fig.py)
        np.savez_compressed(OUTD / f"audit_examples_{n}.npz", **{f"{lab}||{k}": v for lab, t in dd.items() if not lab.startswith("ctrl")
                                                                 for k, v in zip("xgom", t)})
    for n, dd in examples.items():
        rows = []
        for lab, (x, g, o, m) in dd.items():
            if lab.startswith("ctrl"): continue
            ov = cv2.cvtColor(to8(o), cv2.COLOR_GRAY2BGR); ov[m] = (0, 0, 255)
            tile = np.concatenate([cv2.cvtColor(to8(x), cv2.COLOR_GRAY2BGR), cv2.cvtColor(to8(g), cv2.COLOR_GRAY2BGR), ov], 1)
            cv2.putText(tile, lab[:40], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); rows.append(tile)
        ok, b = cv2.imencode(".png", np.concatenate(rows, 0)); b.tofile(str(OUTD / f"audit_montage_{n}.png"))

if __name__ == "__main__":
    main()
