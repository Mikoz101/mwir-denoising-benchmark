#!/usr/bin/env python3
"""
classical_baselines_sweep.py
============================
Classical denoising baselines (BM3D, NLM, Bilateral, Wiener) with EXPLICIT,
documented parameters and a fair calibration protocol.

Why this exists
---------------
In benchmark_modes_AC.py the classical methods ran with hidden / mismatched
parameters (see "legacy" configs below) and BM3D silently returned the input
when the `bm3d` package was missing. This script:

  * raises an error if a requested method is unavailable (no silent identity),
  * prints the *actual* parameters of every configuration,
  * reproduces the legacy configs (so old numbers can be checked),
  * sweeps a small grid on CALIBRATION scenes only (the fine-tuning scenes),
  * evaluates the selected config + legacy config on the held-out TEST scene(s).

Protocol (same data path as benchmark_modes_AC.py)
--------------------------------------------------
  input_01 = display_to_01( medianBlur3(frame_180K / IT_180K) - DC_OFFSET )
  gt_01    = display_to_01( mean over all 150K frames / IT_150K )
  PSNR     = 10 log10(1 / MSE), per frame, then mean +- std over frames.
NOTE: display_to_01 stretches input and GT *independently* by the 0.5/99.5
percentiles (kept for comparability with the paper's numbers).

Pairs file (JSON)
-----------------
  {"pairs": [ {"name": "...", "path_150k": "...", "path_180k": "...",
               "it_150k": 15.0, "it_180k": 5.5}, ... ]}
(the wavelet_config.json format used by benchmark_modes_AC.py).

Example
-------
  python classical_baselines_sweep.py --pairs-json wavelet_config.json ^
      --calib-names scene1 scene2 scene3 scene4 scene5 --test-names scene6 ^
      --calib-frames 10 --test-frames 50 --out benchmark_output/classical_sweep
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import cv2

# ---------------------------------------------------------------- data access
try:
    from main_pipeline import load_bin_file, HEIGHT, WIDTH
except ImportError:  # standalone fallback
    HEIGHT, WIDTH = 512, 640

    def load_bin_file(path, height=HEIGHT, width=WIDTH, num_frames=999, dtype="uint16"):
        raw = np.fromfile(path, dtype=np.dtype(dtype))
        n = raw.size // (height * width)
        return raw[: n * height * width].reshape(n, height, width).astype(np.float32)

try:
    from train_wavelet import DC_OFFSET
except ImportError:
    DC_OFFSET = 758.0


def fast_bpr(frame):
    return cv2.medianBlur(frame.astype(np.float32), 3)


def display_to_01(img):
    vmin, vmax = np.percentile(img, [0.5, 99.5])
    vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
    return np.clip((img - vmin) / vr, 0, 1)


def psnr01(out, gt):
    mse = float(np.mean((out.astype(np.float64) - gt.astype(np.float64)) ** 2))
    return 100.0 if mse < 1e-10 else 10.0 * np.log10(1.0 / mse)


# ------------------------------------------------------------------ methods
def _need(pkg, mod):
    if mod is None:
        raise RuntimeError(
            f"Method requires package '{pkg}' which is not installed. "
            f"Install it (pip install {pkg}) - no silent fallback is used.")


try:
    import bm3d as _bm3d
except ImportError:
    _bm3d = None

try:
    from scipy.signal import wiener as _sp_wiener
except ImportError:
    _sp_wiener = None


def run_method(img01, spec):
    """img01: float32 HxW in [0,1]. spec: dict with 'kind' + explicit params."""
    k = spec["kind"]
    if k == "identity":
        return img01
    if k == "gauss":  # trivial smoothing baseline (claim control C8)
        return np.clip(cv2.GaussianBlur(np.ascontiguousarray(img01, dtype=np.float32), (0, 0), float(spec["sigma"])), 0, 1)
    if k == "median":  # Michael 14/11, item 6: median kernel as a calibrated baseline (k x k, float, no quantisation)
        from scipy.ndimage import median_filter
        return np.clip(median_filter(np.asarray(img01, dtype=np.float32), size=int(spec["k"])), 0, 1)
    if k == "median_gauss":  # median followed by a Gaussian blur
        from scipy.ndimage import median_filter
        m = median_filter(np.asarray(img01, dtype=np.float32), size=int(spec["k"]))
        return np.clip(cv2.GaussianBlur(np.ascontiguousarray(m), (0, 0), float(spec["sigma"])), 0, 1)
    if k == "bm3d":
        _need("bm3d", _bm3d)
        out = _bm3d.bm3d(img01.astype(np.float32), sigma_psd=spec["sigma"],
                         stage_arg=_bm3d.BM3DStages.ALL_STAGES)
        return np.clip(out, 0, 1)
    if k == "nlm_u8":  # legacy path: 8-bit quantised input
        u8 = np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out = cv2.fastNlMeansDenoising(u8, None, h=float(spec["h"]),
                                       templateWindowSize=spec.get("tw", 7),
                                       searchWindowSize=spec.get("sw", 21))
        return out.astype(np.float32) / 255.0
    if k == "bilateral_u8":  # legacy path: 8-bit quantised input
        u8 = np.clip(img01 * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out = cv2.bilateralFilter(u8, spec.get("d", 9), spec["sigma_color"],
                                  spec["sigma_space"])
        return out.astype(np.float32) / 255.0
    if k == "bilateral_f32":  # no quantisation; sigma_color in [0,1] units
        out = cv2.bilateralFilter(np.ascontiguousarray(img01, dtype=np.float32),
                                  spec.get("d", 9), spec["sigma_color"],
                                  spec["sigma_space"])
        return np.clip(out, 0, 1)
    if k == "wiener_spatial":  # scipy adaptive (local-statistics) Wiener
        _need("scipy", _sp_wiener)
        ks = int(spec["ksize"])
        noise = spec.get("noise_var", None)  # None -> scipy estimates it
        out = _sp_wiener(img01, (ks, ks), noise=noise)
        return np.clip(out, 0, 1)
    if k == "wiener_fft":
        # Frequency-domain Wiener, W(f)=Sx/(Sx+Sn) with white noise Sn=sigma^2.
        # Sx(f) = max(smoothed |Y|^2/(HW) - sigma^2, 0).  (Matches paper's formula.)
        y = img01.astype(np.float64)
        Y = np.fft.fft2(y)
        P = (np.abs(Y) ** 2) / y.size
        sm = float(spec.get("psd_smooth", 3.0))
        pad = int(np.ceil(4 * sm))  # circular padding (spectrum is periodic)
        Pp = np.pad(P.astype(np.float32), pad, mode="wrap")
        Pm = cv2.GaussianBlur(Pp, (0, 0), sm)[pad:-pad, pad:-pad].astype(np.float64)
        Sn = float(spec["sigma"]) ** 2
        Sx = np.maximum(Pm - Sn, 0.0)
        W = Sx / (Sx + Sn + 1e-12)
        return np.clip(np.real(np.fft.ifft2(W * Y)), 0, 1).astype(np.float32)
    raise ValueError(f"unknown kind {k}")


# --- legacy configs: EXACTLY what benchmark_modes_AC.py executed -------------
# (sigma passed in: BM3D 0.10 | NLM 10/255 | Bilateral 30/255 | Wiener 0.10)
LEGACY = [
    dict(name="legacy_BM3D_0.10", kind="bm3d", sigma=0.10),
    dict(name="legacy_NLM_10", kind="nlm_u8", h=int(10 / 255 * 255 * 1.5), tw=7, sw=21),
    dict(name="legacy_Bilateral_30", kind="bilateral_u8", d=9,
         sigma_color=30 / 255 * 255 * 2.0, sigma_space=75),
    # kernel = max(3, int(0.10*10)) = 3 ; scipy estimates the noise itself
    dict(name="legacy_Wiener_0.10", kind="wiener_spatial", ksize=3),
]

# --- sweep grids (all parameters explicit; intensity params in [0,1] units) --
# The first sweep put every optimum at the LIGHTEST grid value (identity is the limit), so the grid
# is extended downward: BM3D sigma 0.01-0.02, NLM h 1-3, bilateral sigma_color 0.005-0.01,
# spatial Wiener with an EXPLICIT (smaller) noise variance (scipy's automatic estimate also counts
# signal variance and over-smooths), Fourier Wiener sigma 0.005-0.02.
GRID = (
    [dict(name=f"BM3D_s{s:g}", kind="bm3d", sigma=s) for s in (0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15)]
    + [dict(name=f"NLM_h{h}", kind="nlm_u8", h=h, tw=7, sw=21) for h in (1, 2, 3, 5, 10, 15, 20, 30)]
    + [dict(name=f"Bilateral_sc{sc:g}_ss{ss}", kind="bilateral_f32", d=9,
            sigma_color=sc, sigma_space=ss)
       for sc in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20) for ss in (3, 5, 9)]
    + [dict(name=f"WienerSpatial_k{k}", kind="wiener_spatial", ksize=k) for k in (3, 5, 7, 9)]
    + [dict(name=f"WienerSpatial_k3_nv{nv:g}", kind="wiener_spatial", ksize=3, noise_var=nv)
       for nv in (1e-5, 5e-5, 1e-4, 2.5e-4, 5e-4)]
    + [dict(name=f"WienerFFT_s{s:g}", kind="wiener_fft", sigma=s, psd_smooth=3.0)
       for s in (0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15)]
    + [dict(name=f"GaussBlur_s{s:g}", kind="gauss", sigma=s) for s in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)]
    + [dict(name=f"Median_k{k}", kind="median", k=k) for k in (3, 5, 7)]
    + [dict(name=f"MedianGauss_k{k}_s{s:g}", kind="median_gauss", k=k, sigma=s) for k in (3, 5) for s in (0.3, 0.5, 0.7)]
)

FAMILY = lambda n: n.replace("legacy_", "").split("_")[0]


# --------------------------------------------------------------- evaluation
def load_scene(pc, n_frames):
    f180 = load_bin_file(pc["path_180k"], HEIGHT, WIDTH, num_frames=999)
    r180 = f180 / pc.get("it_180k", 5.5)
    f150 = load_bin_file(pc["path_150k"], HEIGHT, WIDTH, num_frames=999)
    r150 = f150 / pc.get("it_150k", 15.0)
    gt = display_to_01(np.mean(r150, axis=0)).astype(np.float32)
    idx = np.unique(np.linspace(0, r180.shape[0] - 1, min(n_frames, r180.shape[0])).astype(int))
    inputs = [display_to_01(fast_bpr(r180[i]) - DC_OFFSET).astype(np.float32) for i in idx]
    return dict(name=pc["name"], gt=gt, inputs=inputs, n_total=r180.shape[0], idx=idx)


def eval_config(scenes, spec):
    """returns per-scene mean PSNR list and all per-frame PSNRs"""
    per_scene, per_frame = [], []
    for sc in scenes:
        vals = [psnr01(run_method(x, spec), sc["gt"]) for x in sc["inputs"]]
        per_scene.append(float(np.mean(vals)))
        per_frame.extend(vals)
    return per_scene, per_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs-json", required=True)
    ap.add_argument("--calib-names", nargs="+", default=None,
                    help="scene names used for parameter selection (the FINE-TUNING scenes). "
                         "Default: every pair in --pairs-json")
    ap.add_argument("--test-names", nargs="*", default=[],
                    help="held-out scene names (from --pairs-json), used ONLY for the final report")
    ap.add_argument("--test-dir", default=None,
                    help="folder holding ONE *150*.bin and ONE *180*.bin of the held-out test scene")
    ap.add_argument("--it150", type=float, default=15.0, help="integration time (ms) of --test-dir 150K file")
    ap.add_argument("--it180", type=float, default=5.5, help="integration time (ms) of --test-dir 180K file")
    ap.add_argument("--calib-frames", type=int, default=10, help="frames/scene for the sweep")
    ap.add_argument("--test-frames", type=int, default=50, help="frames/scene for final eval")
    ap.add_argument("--families", nargs="+", default=["BM3D", "NLM", "Bilateral", "Wiener"],
                    help="BM3D NLM Bilateral Wiener (Wiener covers spatial + FFT)")
    ap.add_argument("--out", default="benchmark_output/classical_sweep")
    a = ap.parse_args()

    # fail fast if a requested method is unavailable (no silent identity)
    if "BM3D" in a.families:
        _need("bm3d", _bm3d)
    if "Wiener" in a.families:
        _need("scipy", _sp_wiener)

    cfg = json.load(open(a.pairs_json, encoding="utf-8"))
    pairs = {p["name"]: p for p in cfg["pairs"]}
    a.test_names = list(a.test_names or [])
    if a.test_dir:
        import re
        d = Path(a.test_dir)
        bins = [p for p in d.iterdir() if p.suffix.lower() == ".bin"]
        pick = lambda tag: [p for p in bins if re.search(rf"(?<!\d){tag}(?!\d)", p.name)]
        f150, f180 = pick("150"), pick("180")
        if len(f150) != 1 or len(f180) != 1:
            sys.exit(f"{d}: expected exactly one 150 and one 180 .bin, found "
                     f"{[p.name for p in f150]} / {[p.name for p in f180]}")
        tname = f"test_{d.name}"
        pairs[tname] = dict(name=tname, path_150k=str(f150[0]), path_180k=str(f180[0]),
                            it_150k=a.it150, it_180k=a.it180)
        a.test_names.append(tname)
        print(f"Test scene: {f150[0].name} (150K)  /  {f180[0].name} (180K)")
    if a.calib_names is None:
        a.calib_names = [n for n in pairs if n not in a.test_names]
    for n in a.calib_names + a.test_names:
        if n not in pairs:
            sys.exit(f"pair '{n}' not in {a.pairs_json}. Available: {sorted(pairs)[:20]}...")
    overlap = set(a.calib_names) & set(a.test_names)
    if overlap:
        sys.exit(f"scenes in BOTH calibration and test: {sorted(overlap)}")

    print(f"Loading {len(a.calib_names)} calibration scene(s) ...")
    calib = [load_scene(pairs[n], a.calib_frames) for n in a.calib_names]
    print(f"Loading {len(a.test_names)} test scene(s) ...")
    test = [load_scene(pairs[n], a.test_frames) for n in a.test_names]

    fam_ok = lambda spec: FAMILY(spec["name"]) in a.families or \
        (FAMILY(spec["name"]).startswith("Wiener") and "Wiener" in a.families)
    grid = [s for s in GRID if fam_ok(s)]
    legacy = [s for s in LEGACY if fam_ok(s)]
    ident = dict(name="identity", kind="identity")

    # -------- 1) sweep on calibration scenes
    rows = []
    print("\n== Sweep on CALIBRATION scenes (mean over scenes of per-scene mean PSNR) ==")
    for spec in [ident] + legacy + grid:
        t0 = time.time()
        ps, pf = eval_config(calib, spec)
        row = dict(config=spec["name"], family=FAMILY(spec["name"]), kind=spec["kind"],
                   params=json.dumps({k: v for k, v in spec.items() if k not in ("name",)}),
                   calib_mean=float(np.mean(ps)), calib_scene_std=float(np.std(ps)),
                   calib_per_scene=json.dumps({sc["name"]: round(v, 3) for sc, v in zip(calib, ps)}),
                   calib_s_per_frame=(time.time() - t0) / max(1, len(pf)))
        rows.append(row)
        print(f"  {spec['name']:<28s} {row['calib_mean']:6.2f} dB   ({row['calib_s_per_frame']:.2f}s/frame)")

    # -------- 2) select best per family (calibration only)
    best = {}
    for fam in sorted({r["family"] for r in rows if r["config"] != "identity"
                       and not r["config"].startswith("legacy")}):
        cands = [r for r in rows if r["family"] == fam and not r["config"].startswith("legacy")]
        best[fam] = max(cands, key=lambda r: r["calib_mean"])
    print("\n== Selected per family (by calibration PSNR) ==")
    for fam, r in best.items():
        print(f"  {fam:<10s} -> {r['config']}  ({r['calib_mean']:.2f} dB)")

    # -------- 3) final evaluation on held-out test scene(s)
    final = []
    if test:
        print("\n== TEST scene(s): per-frame PSNR mean +- std ==")
        by_name = {s["name"]: s for s in GRID + LEGACY + [ident]}
        todo = [ident] + legacy + [by_name[r["config"]] for r in best.values()]
        for spec in todo:
            ps, pf = eval_config(test, spec)
            rec = dict(config=spec["name"], role=("selected" if spec in grid else
                       "legacy" if spec in legacy else "reference"),
                       test_mean=float(np.mean(pf)), test_std=float(np.std(pf)),
                       n_frames=len(pf), per_scene=json.dumps([round(x, 3) for x in ps]))
            final.append(rec)
            print(f"  {spec['name']:<28s} {rec['test_mean']:6.2f} +- {rec['test_std']:.2f} dB  [{rec['role']}]")

    # -------- save
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}_calibration.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    if final:
        with open(f"{out}_test.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(final[0].keys()))
            w.writeheader(); w.writerows(final)
    json.dump(dict(args=vars(a), dc_offset=DC_OFFSET, calibration=rows, selected=best, test=final),
              open(f"{out}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved: {out}_calibration.csv, {out}_test.csv, {out}.json")


if __name__ == "__main__":
    main()
