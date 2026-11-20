#!/usr/bin/env python3
"""
eval_fold.py
============
Uniform, NON-interactive evaluation of every fine-tuned model of ONE fold on the HELD-OUT scene
(test_pair.json) - and nothing else.  Replaces the interactive test_on_unseen_fixed.py for the
revision experiment.

Per method and per evaluated frame it records
  fidelity      psnr_raw / ssim_raw   paper protocol: display_to_01 input vs display_to_01(mean 150K)
                psnr_al  / ssim_al    after aligning the reference onto the input (method-independent
                                      translation from the temporal means) and a least-squares
                                      gain/offset fit of the OUTPUT to the reference
  radiometric   (on the aligned, affine-fitted output; reference units = reference display range)
  (R3.9)        hot_err   mean |out-ref| over the hottest 1% reference pixels
                hot_bias  mean (out-ref) there (>0 = artificial hot-spot brightening)
                edge_ret  gradient strength of the output on the strongest 5% reference edges / reference's
                          (1 = edges preserved, <1 = smoothed)
                psnr_flat / psnr_edge   PSNR on low-texture (<=50th pct local std) / high-texture (>=75th) pixels
  perceptual    (--nr-metrics, needs pyiqa)  niqe, brisque of the output; the reference image's NIQE/BRISQUE
                are stored as an anchor and niqe_ratio = niqe / niqe_ref (target 1, not 0)
Reference rows: identity (no processing), temporal averages N=2..100, classical baselines (calibrated ONLY
on the fold's training scenes by aligned PSNR, plus the legacy fixed-parameter versions).
--timing adds params / MACs (needs `thop`) / median synchronised latency / peak GPU memory.
--save-images writes the first evaluated frame of every method (8-bit PNG) to <fold>/images/.

Models are discovered inside the fold directory (written by run_loso.py):
    finetune_output/ft_{L1|VGG}_<arch>_<domain>.pth    finetune_ir.py
    deal_{A|C}/finetune_logs/checkpoints/checkpoint_best.pt
    realesrgan_{A|C}/best_ft_G.pth
    esrgan_*/finetune_esrgan_*/esrgan_*.pth            (best effort)
and loaded with the SAME loader functions as benchmark_modes_AC.py.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import cv2


# ------------------------------------------------------------------ metrics
def ssim01(a, b):
    """SSIM (Wang et al. 2004), 11x11 Gaussian window sigma 1.5, data range 1."""
    a = a.astype(np.float64); b = b.astype(np.float64)
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    mu_a, mu_b = g(a), g(b)
    saa = g(a * a) - mu_a ** 2
    sbb = g(b * b) - mu_b ** 2
    sab = g(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2))
    return float(np.mean(m[5:-5, 5:-5]))


def _grad(x):
    gx = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def radiometric(of, g):
    """of: aligned, affine-fitted output; g: aligned reference (both [0,1], cropped)."""
    d = {}
    hot = g >= np.percentile(g, 99.0)
    d["hot_err"] = float(np.mean(np.abs(of[hot] - g[hot])))
    d["hot_bias"] = float(np.mean(of[hot] - g[hot]))
    gg, go = _grad(g), _grad(of)
    edge = gg >= np.percentile(gg, 95.0)
    d["edge_ret"] = float(go[edge].mean() / max(gg[edge].mean(), 1e-9))
    mu = cv2.blur(g.astype(np.float32), (5, 5)); var = cv2.blur((g * g).astype(np.float32), (5, 5)) - mu ** 2
    sd = np.sqrt(np.maximum(var, 0))
    flat, tex = sd <= np.percentile(sd, 50), sd >= np.percentile(sd, 75)
    for name, mask in (("psnr_flat", flat), ("psnr_edge", tex)):
        mse = float(np.mean((of[mask].astype(np.float64) - g[mask].astype(np.float64)) ** 2))
        d[name] = 100.0 if mse < 1e-12 else 10 * np.log10(1.0 / mse)
    return d


def build_metric_fn(RD, nr=None, niqe_ref=None):
    def frame_metrics(out, gt, dx, dy):
        out = np.clip(out.astype(np.float32), 0, 1)
        d = dict(psnr_raw=RD.psnr(out, gt), ssim_raw=ssim01(out, gt))
        g = RD.crop(RD.shift_image(gt, dx, dy)); o = RD.crop(out)
        a, b = RD.affine_fit(o, g)
        of = np.clip(a * o + b, 0, 1)
        d["psnr_al"] = RD.psnr(of, g); d["ssim_al"] = ssim01(of, g)
        d.update(radiometric(of, g))
        if nr is not None:
            n = nr(out); d.update(n)
            if niqe_ref:
                d["niqe_ratio"] = n["niqe"] / niqe_ref
        return d
    return frame_metrics


def make_nr_metrics(device_name="cpu"):
    """NIQE / BRISQUE via pyiqa (optional)."""
    import pyiqa
    import torch
    dev = torch.device(device_name)
    niqe, brisque = pyiqa.create_metric("niqe", device=dev), pyiqa.create_metric("brisque", device=dev)

    def nr(img01):
        t = torch.from_numpy(np.ascontiguousarray(img01, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        t = t.repeat(1, 3, 1, 1).to(dev)
        return dict(niqe=float(niqe(t).item()), brisque=float(brisque(t).item()))
    return nr


def accumulate(pf, m):
    for k, v in m.items():
        pf.setdefault(k, []).append(float(v))


# --------------------------------------------------------------------- data
def load_scene_full(RD, pair, n_frames, keep_rate=True):
    f180 = RD.load_bin_file(pair["path_180k"], RD.HEIGHT, RD.WIDTH, num_frames=999) / float(pair["it_180k"])
    f150 = RD.load_bin_file(pair["path_150k"], RD.HEIGHT, RD.WIDTH, num_frames=999) / float(pair["it_150k"])
    gt = RD.display_to_01(f150.mean(0)).astype(np.float32)
    prep = lambda fr: RD.display_to_01(RD.fast_bpr(fr) - RD.DC_OFFSET).astype(np.float32)
    mean180 = prep(f180.mean(0))
    dx, dy, resp = RD.estimate_shift(gt, mean180)
    T = f180.shape[0]
    idx = np.unique(np.linspace(0, T - 1, min(n_frames, T)).astype(int))
    d = dict(name=pair["name"], gt=gt, idx=idx, T=T, dx=dx, dy=dy, resp=resp,
             inputs=[prep(f180[i]) for i in idx])
    if keep_rate:                      # only the test scene needs the full stack (temporal averages)
        d.update(rate180=f180, prep=prep)
    return d


def save_img(img_dir, name, img):
    if img_dir is None:
        return
    img_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_.+" else "_" for c in name)
    # cv2.imwrite silently fails on non-ASCII (e.g. Hebrew) Windows paths -> encode, then write with numpy
    ok, buf = cv2.imencode(".png", (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    if ok:
        buf.tofile(str(img_dir / f"{safe}.png"))


# ---------------------------------------------------------------- discovery
def discover_models(fold_dir):
    out = []
    fo = fold_dir / "finetune_output"
    for p in sorted(fo.glob("ft_*.pth")) if fo.exists() else []:
        s = p.stem
        variant = "L1" if s.startswith("ft_L1_") else "VGG" if s.startswith("ft_VGG_") else "FT"
        _m = re.search(r"noise([A-Za-z0-9]+)$", s)
        noise = _m.group(1) if _m else "?"
        body = s.split("_", 2)[2] if s.count("_") >= 2 else s
        arch = body.split("_df2k")[0]
        out.append(dict(family="ir", arch=arch, noise=noise, variant=variant, path=p))
    for n in "AC":
        p = fold_dir / f"deal_{n}" / "finetune_logs" / "checkpoints" / "checkpoint_best.pt"
        if p.exists():
            out.append(dict(family="deal", arch="deal", noise=n, variant="FT", path=p, arch_override="deal"))
        p = fold_dir / f"realesrgan_{n}" / "best_ft_G.pth"
        if p.exists():
            out.append(dict(family="realesrgan", arch="realesrgan", noise=n, variant="FT", path=p,
                            arch_override="realesrgan"))
    for p in sorted(fold_dir.glob("esrgan_*/finetune_esrgan_*/esrgan_*.pth")):
        noise = "A" if "esrgan_A_" in str(p) else "C" if "esrgan_C_" in str(p) else "?"
        out.append(dict(family="esrgan", arch=p.stem.replace("esrgan_", ""), noise=noise, variant="FT", path=p))
    return out


# ------------------------------------------------------------ model scoring
def measure_model(model, frame, device, bm, torch):
    d = dict(params=int(sum(p.numel() for p in model.parameters())))
    try:
        from thop import profile
        x = torch.randn(1, 1, *frame.shape).to(device)
        macs, _ = profile(model, inputs=(x,), verbose=False)
        d["macs_g"] = float(macs) / 1e9
    except Exception:
        d["macs_g"] = float("nan")
    try:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            bm.run_dl_inference(model, frame, device)
        ts = []
        for _ in range(10):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            bm.run_dl_inference(model, frame, device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        d["latency_ms_median"] = float(np.median(ts))
        d["latency_ms_iqr"] = float(np.subtract(*np.percentile(ts, [75, 25])))
        if device.type == "cuda":
            d["peak_mem_mb"] = float(torch.cuda.max_memory_allocated() / 2 ** 20)
    except Exception as e:
        d["timing_error"] = str(e)[:100]
    return d


def eval_dl_model(entry, scene, FM, device, bm, torch, timing, img_dir, mid):
    sd, meta = bm.load_checkpoint_flexible(entry["path"], device)
    arch = (entry.get("arch_override") or meta.get("arch") or meta.get("model_name")
            or entry.get("arch") or bm.infer_arch_from_filename(entry["path"].stem))
    model, _ = bm.build_model_extended(arch, device)
    try:
        model.load_state_dict(sd, strict=True); warn = ""
    except RuntimeError:
        r = model.load_state_dict(sd, strict=False)
        warn = f"strict load failed: missing={len(r.missing_keys)} unexpected={len(r.unexpected_keys)}"
    model.eval()
    pf = {}
    nonfinite = 0
    with torch.no_grad():
        for i, x in enumerate(scene["inputs"]):
            out = bm.run_dl_inference(model, x, device)
            if not np.isfinite(out).all():              # NaN/Inf output (e.g. fp16 overflow) -> never score it
                nonfinite += 1
                continue
            if not pf:
                save_img(img_dir, mid, out)
            accumulate(pf, FM(out, scene["gt"], scene["dx"], scene["dy"]))
    if not pf:
        del model
        raise RuntimeError(f"all {nonfinite} outputs are NaN/Inf (the benchmark's compute_metrics would report 100 dB)")
    extra = measure_model(model, scene["inputs"][0], device, bm, torch) if timing else {}
    if warn:
        extra["load_warning"] = warn
    if nonfinite:
        extra["nonfinite_frames"] = nonfinite
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return dict(arch=arch, per_frame=pf, **extra)


# ---------------------------------------------------------------- classical
def eval_classical(CB, FM, RD, train_pairs, scene, families, calib_frames, load_scene, img_dir):
    calib = [load_scene(RD, p, calib_frames, False) for p in train_pairs]

    def score(spec, scenes):
        per_scene = []
        for sc in scenes:
            v = [FM(CB.run_method(x, spec), sc["gt"], sc["dx"], sc["dy"])["psnr_al"] for x in sc["inputs"]]
            per_scene.append(float(np.mean(v)))
        return float(np.mean(per_scene))

    fam = lambda s: CB.FAMILY(s["name"])
    allowed = lambda s: fam(s).replace("WienerSpatial", "Wiener").replace("WienerFFT", "Wiener") in families
    grid = [s for s in CB.GRID if allowed(s)]
    best = {}
    for s in grid:
        sc_ = score(s, calib)
        f = fam(s)
        if f not in best or sc_ > best[f][0]:
            best[f] = (sc_, s)
    results = []
    todo = [(s, "calibrated", sc_) for _, (sc_, s) in best.items()]
    todo += [(s, "legacy", None) for s in CB.LEGACY if allowed(s)]
    for spec, role, calib_score in todo:
        pf = {}
        for i, x in enumerate(scene["inputs"]):
            out = CB.run_method(x, spec)
            if i == 0:
                save_img(img_dir, f"classical_{spec['name']}", out)
            accumulate(pf, FM(out, scene["gt"], scene["dx"], scene["dy"]))
        results.append(dict(method=f"classical|{spec['name']}", family="classical", arch=spec["name"],
                            noise="-", variant=role, per_frame=pf, calib_psnr_al=calib_score,
                            params_json=json.dumps({k: v for k, v in spec.items() if k != "name"})))
    return results


def summarize(r):
    s = {}
    for k, v in r["per_frame"].items():
        s[k + "_mean"] = float(np.mean(v)); s[k + "_std"] = float(np.std(v))
    return s


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold-dir", required=True)
    ap.add_argument("--phys-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--test-pair", default=None, help="default: <fold-dir>/test_pair.json")
    ap.add_argument("--eval-frames", type=int, default=50)
    ap.add_argument("--classical", action="store_true", help="calibrate + evaluate classical baselines")
    ap.add_argument("--families", nargs="+", default=["Wiener", "NLM", "Bilateral"],
                    help="classical families (add BM3D only if the bm3d package is installed)")
    ap.add_argument("--calib-frames", type=int, default=5)
    ap.add_argument("--timing", action="store_true", help="params / MACs / latency / peak memory")
    ap.add_argument("--nr-metrics", action="store_true", help="NIQE/BRISQUE incl. reference anchor (needs pyiqa)")
    ap.add_argument("--save-images", action="store_true", help="save first evaluated frame per method")
    ap.add_argument("--no-dl", action="store_true", help="skip deep models (identity/temporal/classical only)")
    a = ap.parse_args()

    sys.path.insert(0, a.phys_dir)
    import reference_diagnostics as RD
    import classical_baselines_sweep as CB
    fd = Path(a.fold_dir)
    img_dir = fd / "images" if a.save_images else None
    test = json.load(open(a.test_pair or fd / "test_pair.json", encoding="utf-8"))
    train = json.load(open(fd / "train_pairs.json", encoding="utf-8"))["pairs"]
    if test["name"] in [p["name"] for p in train]:
        sys.exit(f"LEAK: test scene '{test['name']}' is also in train_pairs.json")
    print(f"fold {fd.name}: test={test['name']}  train={[p['name'] for p in train]}")

    scene = load_scene_full(RD, test, a.eval_frames)
    print(f"  test frames={scene['T']}, evaluated={len(scene['idx'])}, "
          f"reference shift=({scene['dx']:.2f},{scene['dy']:.2f}) px")
    save_img(img_dir, "_input_frame0", scene["inputs"][0]); save_img(img_dir, "_reference", scene["gt"])

    nr, ref_nr = None, {}
    if a.nr_metrics:
        try:
            nr = make_nr_metrics("cuda" if _cuda() else "cpu")
            r0 = nr(scene["gt"]); ref_nr = dict(niqe_ref=r0["niqe"], brisque_ref=r0["brisque"])
            print(f"  reference image NIQE={r0['niqe']:.2f}  BRISQUE={r0['brisque']:.1f}  "
                  f"(anchor - not a value to minimise)")
        except Exception as e:
            print(f"  (NIQE/BRISQUE unavailable: {e})")
            nr = None
    FM = build_metric_fn(RD, nr, ref_nr.get("niqe_ref"))

    results = []

    def add_simple(name, family, outs):
        pf = {}
        for i, o in enumerate(outs):
            if i == 0:
                save_img(img_dir, name, o)
            accumulate(pf, FM(o, scene["gt"], scene["dx"], scene["dy"]))
        results.append(dict(method=name, family=family, arch=name, noise="-", variant="-", per_frame=pf))

    add_simple("identity", "reference", scene["inputs"])
    rate = scene["rate180"]
    for N in (2, 5, 10, 30, 100):
        if N <= scene["T"]:
            outs = []
            for i in scene["idx"]:
                lo = min(int(i), scene["T"] - N)
                outs.append(scene["prep"](rate[lo:lo + N].mean(0)))
            add_simple(f"temporal_N{N}", "reference", outs)

    if a.classical:
        print("  classical baselines (calibrated on the fold's training scenes only) ...")
        results += eval_classical(CB, FM, RD, train, scene, a.families, a.calib_frames, load_scene_full, img_dir)

    if not a.no_dl:
        try:
            import torch
            import benchmark_modes_AC as bm
        except Exception as e:
            sys.exit(f"cannot import torch / benchmark_modes_AC ({e}). Run inside mir_env, or use --no-dl.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        entries = discover_models(fd)
        print(f"  {len(entries)} fine-tuned models found")
        for i, e in enumerate(entries, 1):
            mid = f"{e['arch']}|{e['noise']}|{e['variant']}"
            print(f"  [{i}/{len(entries)}] {mid}", end="  ", flush=True)
            try:
                r = eval_dl_model(e, scene, FM, device, bm, torch, a.timing, img_dir, mid)
                r.update(method=mid, family=e["family"], noise=e["noise"], variant=e["variant"],
                         path=str(e["path"]))
                results.append(r)
                s = summarize(r)
                print(f"PSNR raw {s['psnr_raw_mean']:.2f} | aligned {s['psnr_al_mean']:.2f}"
                      + (f"  [{r['load_warning']}]" if r.get("load_warning") else ""))
            except Exception as ex:
                print(f"FAILED: {str(ex)[:120]}")
                results.append(dict(method=mid, family=e["family"], arch=e["arch"], noise=e["noise"],
                                    variant=e["variant"], error=str(ex)[:300], per_frame={}))

    out_json = fd / f"eval_{test['name']}.json"
    json.dump(dict(test=test["name"], train=[p["name"] for p in train], n_frames=len(scene["idx"]),
                   shift=[scene["dx"], scene["dy"]], reference_nr=ref_nr, results=results),
              open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=float)
    metric_cols = sorted({k for r in results for k in r.get("per_frame", {})})
    cols = (["method", "family", "arch", "noise", "variant"]
            + [f"{k}_mean" for k in metric_cols] + [f"{k}_std" for k in ("psnr_raw", "psnr_al")]
            + ["params", "macs_g", "latency_ms_median", "peak_mem_mb", "load_warning", "nonfinite_frames", "error"])
    with open(fd / f"eval_{test['name']}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in results:
            row = {k: r.get(k, "") for k in cols}
            if r.get("per_frame"):
                row.update(summarize(r))
            w.writerow(row)
    print(f"\nsaved {out_json}")


if __name__ == "__main__":
    main()
