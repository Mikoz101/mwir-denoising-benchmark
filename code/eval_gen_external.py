#!/usr/bin/env python3
r"""
eval_gen_external.py -- score external generative outputs (DiffBIR, later DifIISR/MambaIR) on the 84 external pairs,
on the SAME single frame per pair (export_gen_inputs.py), against same-frame references re-computed here:
identity, identity after 8-bit quantisation, BM3D (calibrated), and three paper models.
Uncertainty analysis for multi-sample outputs: does the per-pixel spread across samples predict the true error?
  python eval_gen_external.py --method diffbir_v2.1 --dir ..\gen_models\out\diffbir_all
  python eval_gen_external.py --unc diffbir_v2.1 --dir ..\gen_models\out\diffbir_unc
  python eval_gen_external.py --summary
Outputs loso_runs/external_gen/{models/*.json, summary_gen.txt, uncertainty_*.json}
"""
import argparse, json, sys, re
from pathlib import Path
from types import SimpleNamespace
import numpy as np, cv2
PHYS = Path(__file__).resolve().parent; sys.path.insert(0, str(PHYS))
GEN = PHYS.parent / "gen_models"; OUT = PHYS / "loso_runs" / "external_gen"
import reference_diagnostics as RD, eval_fold as EF
FM = EF.build_metric_fn(RD)

def refs():
    d = {}
    for f in sorted((GEN / "ref").glob("*.npz")):
        z = np.load(f, allow_pickle=True); d[f.stem] = dict(x=z["x"], gt=z["gt"], dx=float(z["dx"]), dy=float(z["dy"]), family=str(z["family"]))
    return d

def imread_gray(p):
    img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
    if img.ndim == 3: img = img.mean(2)
    return img / (65535.0 if img.max() > 255 else 255.0)

def save(method, per_pair):
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    json.dump(dict(method=method, per_pair=per_pair), open(OUT / "models" / (re.sub(r"[^A-Za-z0-9_.+-]", "_", method) + ".json"), "w"))

def score(method, fn, R):
    pp = {}
    for n, r in R.items():
        o = fn(n, r)
        if o is None: continue
        if o.shape != r["gt"].shape: o = cv2.resize(o, r["gt"].shape[::-1], interpolation=cv2.INTER_AREA)
        pp[n] = {k: float(v) for k, v in FM(o, r["gt"], r["dx"], r["dy"]).items()}
    save(method, pp); print(f"  {method}: {len(pp)} pairs", flush=True)

def baselines(R):
    import torch, benchmark_modes_AC as bm, eval_external as EX, classical_baselines_sweep as CB
    score("identity", lambda n, r: r["x"], R)
    score("identity_8bit", lambda n, r: np.round(np.clip(r["x"], 0, 1) * 255) / 255, R)
    cal = json.load(open(PHYS / "loso_runs" / "external" / "classical_calibration.json", encoding="utf-8"))
    bm3d = next(c["spec"] for c in cal if c["role"] == "calib" and c["spec"]["kind"] == "bm3d")
    score("BM3D_calib", lambda n, r: CB.run_method(r["x"], bm3d), R)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ns = SimpleNamespace(paper_models=True, heavy_zeroshot=False, resr_dir=str(PHYS.parent / "realesrgan"),
                         deal_dir=str(PHYS.parent / "DEAL"), archs=EX.ARCHS)
    want = ("hetsrwgan|A|paperL1", "realesrgan|C|paperFT", "swinir_large|C|paperL1", "restormer|A|paperL1")
    for e in EX.paper_and_heavy_entries(ns):
        if e["method"] not in want: continue
        sd, meta = bm.load_checkpoint_flexible(e["path"], dev)
        arch = e.get("arch_override") or meta.get("arch") or meta.get("model_name") or e["arch"]
        model, _ = bm.build_model_extended(arch, dev)
        try: model.load_state_dict(sd, strict=True)
        except RuntimeError: model.load_state_dict(sd, strict=False)
        model.eval()
        with torch.no_grad():
            score(e["method"], lambda n, r: bm.run_dl_inference(model, r["x"], dev), R)
        del model; torch.cuda.empty_cache() if dev.type == "cuda" else None

def outputs(method, d, R):
    d = Path(d)
    def fn(n, r):
        p = d / f"{n}.png"
        if not p.exists():
            c = sorted(d.glob(f"{n}_*.png"))
            if not c: return None
            return imread_gray(c[0])
        return imread_gray(p)
    score(method, fn, R)

def uncertainty(method, d, R):
    d = Path(d); res = {}
    for n, r in R.items():
        S = [imread_gray(p) for p in sorted(d.glob(f"{n}_*.png"))]
        if len(S) < 2: continue
        S = np.stack(S); m, s = S.mean(0), S.std(0)
        g = RD.crop(RD.shift_image(r["gt"], r["dx"], r["dy"])); o = RD.crop(m); sc = RD.crop(s)
        a, b = RD.affine_fit(o, g); err = np.abs(a * o + b - g); sc = sc * abs(a)
        rk = lambda v: np.argsort(np.argsort(v.ravel()))
        idx = np.random.RandomState(0).choice(err.size, min(200000, err.size), replace=False)
        rho = float(np.corrcoef(rk(sc.ravel()[idx]), rk(err.ravel()[idx]))[0, 1])
        B = 16; hb, wb = err.shape[0] // B, err.shape[1] // B
        be = err[:hb * B, :wb * B].reshape(hb, B, wb, B).mean((1, 3)); bs = sc[:hb * B, :wb * B].reshape(hb, B, wb, B).mean((1, 3))
        rho_b = float(np.corrcoef(rk(bs), rk(be))[0, 1])
        single = [FM(x, r["gt"], r["dx"], r["dy"])["psnr_al"] for x in S]
        res[n] = dict(K=len(S), spearman_pixel=rho, spearman_block16=rho_b, mean_sample_std=float(sc.mean()),
                      psnr_single_mean=float(np.mean(single)), psnr_single_sd=float(np.std(single)),
                      psnr_of_mean=float(FM(m, r["gt"], r["dx"], r["dy"])["psnr_al"]))
        print(f"  {n}: rho_px {rho:+.2f} rho_blk {rho_b:+.2f}  PSNR single {np.mean(single):.2f}±{np.std(single):.2f}  mean-of-K {res[n]['psnr_of_mean']:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"uncertainty_{method}.json", "w"), indent=1)

def summary(R):
    M = {}
    for f in sorted((OUT / "models").glob("*.json")):
        d = json.load(open(f)); M[d["method"]] = d["per_pair"]
    idn = M["identity"]; fam = {n: r["family"] for n, r in R.items()}
    rng = np.random.RandomState(0); lines = ["SAME SINGLE FRAME per pair (84 external pairs); gap to identity, aligned PSNR / SSIM",
             f"{'method':<28}{'dPSNR_al':>9}{'95% CI (cluster)':>22}{'wins':>8}{'dSSIM_al':>10}{'PSNR_al':>9}"]
    for m, pp in M.items():
        ns = [n for n in pp if n in idn]
        dv = {n: pp[n]["psnr_al"] - idn[n]["psnr_al"] for n in ns}
        fams = sorted({fam[n] for n in ns}); byf = {f: [dv[n] for n in ns if fam[n] == f] for f in fams}
        boot = [np.mean(sum((byf[f] for f in rng.choice(fams, len(fams))), [])) for _ in range(2000)]
        ds = np.mean([pp[n]["ssim_al"] - idn[n]["ssim_al"] for n in ns])
        lines.append(f"{m:<28}{np.mean(list(dv.values())):>+9.3f}   [{np.percentile(boot,2.5):+.3f},{np.percentile(boot,97.5):+.3f}]"
                     f"{sum(v > 0 for v in dv.values()):>5}/{len(ns)}{ds:>+10.4f}{np.mean([pp[n]['psnr_al'] for n in ns]):>9.2f}")
    for f in sorted(OUT.glob("uncertainty_*.json")):
        u = json.load(open(f)); v = list(u.values())
        lines.append(f"\nUNCERTAINTY {f.stem[12:]} ({len(v)} pairs, K={v[0]['K'] if v else 0}): Spearman(sample std, |error|) "
                     f"pixel {np.mean([x['spearman_pixel'] for x in v]):+.3f}, 16x16 block {np.mean([x['spearman_block16'] for x in v]):+.3f}; "
                     f"PSNR single {np.mean([x['psnr_single_mean'] for x in v]):.2f} (sd across samples {np.mean([x['psnr_single_sd'] for x in v]):.3f}) "
                     f"vs mean-of-K {np.mean([x['psnr_of_mean'] for x in v]):.2f}")
    txt = "\n".join(lines); print(txt); (OUT / "summary_gen.txt").write_text(txt, encoding="utf-8")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--baselines", action="store_true"); ap.add_argument("--method")
    ap.add_argument("--unc"); ap.add_argument("--dir"); ap.add_argument("--summary", action="store_true"); a = ap.parse_args()
    R = refs(); print(len(R), "pairs")
    if a.baselines: baselines(R)
    if a.method: outputs(a.method, a.dir, R)
    if a.unc: uncertainty(a.unc, a.dir, R)
    if a.summary or a.method or a.unc: summary(R)
