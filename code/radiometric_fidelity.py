"""Radiometric-fidelity proxies on the 84 external pairs (reviewer R3.9).
No calibrated temperatures are available, so fidelity is measured RELATIVE to the 150K temporal-mean reference,
with ONE affine map (gain/offset) fitted from the INPUT to the reference and applied unchanged to every method's
output - a method that rescales intensities is therefore penalised (unlike aligned PSNR, which refits per method).
Metrics (per frame, then mean over pairs; cluster bootstrap CI over the 23 scene clusters):
  dc_shift   mean(output) - mean(input), % of the [0,1] range           (level preservation, ideal 0)
  lf_rmse    RMSE of the Gaussian(sigma=6) low-pass of output vs reference, % range  (large-area radiometry)
  contrast   median over structured 32x32 tiles of (p95-p5)_output / (p95-p5)_reference   (ideal 1)
  contrast_p5 5th percentile of the same ratio (worst suppression of thermal contrast)
  hot_bias   mean signed error on the hottest 0.5% reference pixels, % range (<0 = hot spots suppressed)
  spurious   ppm of pixels where the lightly smoothed (sigma 1.5) output departs >8% range from BOTH the smoothed
             reference and the smoothed input (structure present in neither - hallucination proxy)
Usage: python radiometric_fidelity.py <ref_dir> <phys_dir> [gen_out_dir] -> radiometric_summary.txt / .json"""
import sys, json, glob, os, collections
from pathlib import Path
import numpy as np, cv2
_HERE = Path(__file__).resolve().parent
REF = Path(sys.argv[1]) if len(sys.argv) > 1 else _HERE.parent / "gen_models" / "ref"
PHYS = Path(sys.argv[2]) if len(sys.argv) > 2 else _HERE
GENOUT = Path(sys.argv[3]) if len(sys.argv) > 3 else _HERE.parent / "gen_models" / "out"
OUTD = PHYS / "loso_runs" / "radiometric"; OUTD.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PHYS))
import reference_diagnostics as RD

def load_refs():
    R = {}
    for f in sorted(REF.glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        R[f.stem] = dict(x=z["x"].astype(np.float32), gt=z["gt"].astype(np.float32), dx=float(z["dx"]), dy=float(z["dy"]),
                         family=str(z["family"]))
    return R

def metrics(out, r, ab):
    a, b = ab
    g = RD.crop(RD.shift_image(r["gt"], r["dx"], r["dy"]))
    x = RD.crop(r["x"]); o = RD.crop(np.clip(out.astype(np.float32), 0, 1))
    A = lambda v: a * v + b
    d = {"dc_shift": 100 * float(o.mean() - x.mean())}
    lp = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), 6)
    d["lf_rmse"] = 100 * float(np.sqrt(np.mean((lp(A(o)) - lp(g)) ** 2)))
    H, W = g.shape; ratios = []; gc = []
    for i in range(0, H - 31, 32):
        for j in range(0, W - 31, 32):
            tg = g[i:i + 32, j:j + 32]; to = A(o[i:i + 32, j:j + 32])
            cg = np.percentile(tg, 95) - np.percentile(tg, 5); co = np.percentile(to, 95) - np.percentile(to, 5)
            gc.append(cg); ratios.append(co / max(cg, 1e-6))
    gc, ratios = np.array(gc), np.array(ratios); sel = gc >= np.median(gc)
    d["contrast"] = float(np.median(ratios[sel])); d["contrast_p5"] = float(np.percentile(ratios[sel], 5))
    hot = g >= np.percentile(g, 99.5)
    d["hot_bias"] = 100 * float(np.mean(A(o)[hot] - g[hot]))
    sm = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), 1.5)
    xs, os_, gs = sm(x), sm(o), sm(g)
    sp = (np.abs(A(os_) - gs) > 0.08) & (np.abs(os_ - xs) > 0.08)
    d["spurious_ppm"] = 1e6 * float(sp.mean())
    return d

def cluster_ci(vals, fam, n=4000, seed=0):
    fams = sorted(set(fam.values())); by = {f: [v for k, v in vals.items() if fam[k] == f] for f in fams}
    rng = np.random.RandomState(seed); ms = []
    for _ in range(n):
        pick = rng.randint(0, len(fams), len(fams)); vv = [v for i in pick for v in by[fams[i]]]; ms.append(np.mean(vv))
    return float(np.mean(list(vals.values()))), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))

def main():
    R = load_refs(); fam = {n: r["family"] for n, r in R.items()}
    AB = {}
    for n, r in R.items():
        g = RD.crop(RD.shift_image(r["gt"], r["dx"], r["dy"])); AB[n] = RD.affine_fit(RD.crop(r["x"]), g)
    methods = collections.OrderedDict()
    methods["identity (input)"] = lambda n, r: r["x"]
    try:
        import bm3d, classical_baselines_sweep as CB
        cal = json.load(open(PHYS / "loso_runs" / "external" / "classical_calibration.json"))
        spec = next(c["spec"] for c in cal if c["role"] == "calib" and c["spec"]["kind"] == "bm3d")
        methods["BM3D (calibrated)"] = lambda n, r: CB.run_method(r["x"], spec)
    except Exception as e:
        print("BM3D skipped:", e)
    import torch, benchmark_modes_AC as bm
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for label, rel, arch in [("HetSRWGAN-G A L1", "finetune_output/ft_L1_hetsrwgan_df2k+flir.pth", "hetsrwgan"),
                             ("Restormer A L1", "finetune_output/ft_L1_restormer_df2k+flir.pth", "restormer"),
                             ("SwinIR-S A L1", "finetune_output/ft_L1_swinir_small_df2k+flir_noiseA.pth", "swinir_small"),
                             ("DnCNN C VGG", "finetune_output/ft_VGG_dncnn_df2k+flir_noiseC.pth", "dncnn"),
                             ("Real-ESRGAN C FT clean5 (adversarial)", "loso_runs/fold_ikea/realesrgan_C/best_ft_G.pth", "realesrgan")]:
        p = PHYS / rel
        if not p.exists():
            print("missing", p); continue
        try:
            sd, meta = bm.load_checkpoint_flexible(p, dev); model, _ = bm.build_model_extended(arch, dev)
        except Exception as ex:
            print("skip", label, str(ex)[:120]); continue
        try:
            model.load_state_dict(sd, strict=True)
        except RuntimeError:
            model.load_state_dict(sd, strict=False)
        model.eval()
        methods[label] = (lambda m: (lambda n, r: bm.run_dl_inference(m, r["x"], dev)))(model)
    if GENOUT:
        def png(d):
            def f(n, r):
                q = GENOUT / d / f"{n}.png"
                if not q.exists():
                    return None
                im = cv2.imdecode(np.fromfile(str(q), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
                im = im.mean(2) if im.ndim == 3 else im
                im = im / (65535.0 if im.max() > 255 else 255.0)
                return cv2.resize(im, r["x"].shape[::-1], interpolation=cv2.INTER_AREA) if im.shape != r["x"].shape else im
            return f
        for lab, d in [("DiffIR-S C FT (diffusion)", "diffirS_C_finetune"), ("DifIISR A FT (diffusion)", "difiisr_x1_ft_A"),
                       ("DiffBIR (zero-shot diffusion)", "diffbir_all")]:
            if (GENOUT / d).exists():
                methods[lab] = png(d)
    res = {}
    for lab, fn in methods.items():
        per = {}
        with torch.no_grad():
            for n, r in R.items():
                o = fn(n, r)
                if o is not None:
                    per[n] = metrics(o, r, AB[n])
        res[lab] = per; print(f"  {lab}: {len(per)} pairs", flush=True)
    json.dump(res, open(OUTD / "radiometric_fidelity.json", "w"))
    keys = ["dc_shift", "lf_rmse", "contrast", "contrast_p5", "hot_bias", "spurious_ppm"]
    L = ["RADIOMETRIC-FIDELITY PROXIES, 84 external pairs (same frame per pair). One input->reference affine map per pair,",
         "applied unchanged to every output. Mean [95% cluster-bootstrap CI].", ""]
    L.append(f"{'method':<30}" + "".join(f"{k:>24}" for k in keys))
    for lab, per in res.items():
        row = ""
        for k in keys:
            vals = {n: v[k] for n, v in per.items()}
            m, lo, hi = cluster_ci(vals, {n: fam[n] for n in vals})
            row += f"{m:>9.3f} [{lo:6.3f},{hi:6.3f}]"
        L.append(f"{lab:<30}" + row)
    (OUTD / "radiometric_summary.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__":
    main()
