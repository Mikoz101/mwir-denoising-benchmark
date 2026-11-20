#!/usr/bin/env python3
"""
reference_diagnostics.py
========================
Per-scene diagnostics of the 150K "clean" reference vs the 180K input.
Answers: how much of the PSNR gap is NOISE (fixable by a denoiser) and how much
is REFERENCE MISMATCH (misalignment, gain/offset, drift) that no denoiser can fix?
Also measures the real noise structure (temporal sigma, row / column / pixel
variance fractions) to document the Mode A / Mode C synthetic noise.

Uses the SAME preprocessing as benchmark_modes_AC.py / test_on_unseen_fixed.py:
  input = display_to_01( medianBlur3(frame_180K/IT_180) - DC_OFFSET )
  gt    = display_to_01( mean(150K/IT_150) )          (0.5/99.5 percentile stretch)

Quantities per scene
--------------------
  shift_dx/dy, shift_resp   translation 180K-mean vs 150K-mean (phase correlation)
  ncc_raw / ncc_aligned     normalised cross-correlation before / after alignment
  psnr_split150             PSNR between odd/even halves of the 150K frames
  ref_noise_ceiling_est     split-half + 6.02 dB = PSNR of the 150K *mean* vs the
                            noise-free truth (random-noise part only)
  psnr_id_raw               single 180K frame vs reference, as in the paper
  psnr_id_aligned_affine    same, after alignment + least-squares gain/offset
  psnr_mean180_raw/_aligned_affine  noise-free-ish input (mean of ALL 180K frames):
                            the PSNR a PERFECT denoiser could reach
  tempavg_curve             PSNR vs N for N-frame averages (paper Fig. 22), raw
                            and aligned
  drift_ncc_first/last      NCC of 180K frames (first 10 / last 10) with the reference
  sigma_rel, row_frac, col_frac, pix_frac   temporal-noise structure (180K and 150K)

Usage
-----
  python reference_diagnostics.py --pairs-json wavelet_config.json ^
     --scene Scenery2 "C:\\...\\Scenery2\\<150K file>.bin" "C:\\...\\<180K file>.bin" ^
     --scene ikea "C:\\...\\test2\\ikea_150_1.Bin" "C:\\...\\test2\\ikea_180_1.Bin" ^
     --out benchmark_output\\ref_diagnostics
  (--scene NAME P150 P180 [IT150 IT180]; defaults IT150=15, IT180=5.5)
"""
import argparse
import json
import csv
import sys
from pathlib import Path

import numpy as np
import cv2

try:
    from main_pipeline import load_bin_file, HEIGHT, WIDTH
except ImportError:
    HEIGHT, WIDTH = 512, 640

    def load_bin_file(path, height=HEIGHT, width=WIDTH, num_frames=999, dtype="uint16"):
        raw = np.fromfile(path, dtype=np.dtype(dtype))
        n = raw.size // (height * width)
        return raw[: n * height * width].reshape(n, height, width).astype(np.float32)

try:
    from train_wavelet import DC_OFFSET
except ImportError:
    DC_OFFSET = 758.0

CROP = 16  # border (px) discarded after warping


# ------------------------------------------------------------------ helpers
def fast_bpr(frame):
    return cv2.medianBlur(frame.astype(np.float32), 3)


def stretch_params(img):
    vmin, vmax = np.percentile(img, [0.5, 99.5])
    return float(vmin), float(max(vmax - vmin, 1e-6))


def apply_stretch(img, p):
    return np.clip((img - p[0]) / p[1], 0, 1).astype(np.float32)


def display_to_01(img):
    return apply_stretch(img, stretch_params(img))


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 100.0 if mse < 1e-12 else 10 * np.log10(1.0 / mse)


def ncc(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    a -= a.mean(); b -= b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def crop(x):
    return x[CROP:-CROP, CROP:-CROP]


def shift_image(img, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def estimate_shift(moving, fixed):
    """Translation (dx,dy) such that shift_image(moving, dx, dy) ~ fixed.
    Sign convention of phaseCorrelate is resolved empirically by NCC."""
    win = cv2.createHanningWindow((fixed.shape[1], fixed.shape[0]), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(moving.astype(np.float32), fixed.astype(np.float32), win)
    best = (0.0, 0.0, ncc(crop(moving), crop(fixed)))
    for dx, dy in ((sx, sy), (-sx, -sy)):
        c = ncc(crop(shift_image(moving, dx, dy)), crop(fixed))
        if c > best[2]:
            best = (float(dx), float(dy), c)
    return best[0], best[1], float(resp)


def affine_fit(x, y):
    """least-squares a,b minimising |a x + b - y|^2"""
    xv = x.astype(np.float64).ravel(); yv = y.astype(np.float64).ravel()
    A = np.stack([xv, np.ones_like(xv)], 1)
    (a, b), *_ = np.linalg.lstsq(A, yv, rcond=None)
    return float(a), float(b)


def psnr_aligned_affine(out, gt, dx, dy):
    """gt (reference) is shifted onto `out`; gain/offset of out fitted to gt; PSNR on crop."""
    g = crop(shift_image(gt, dx, dy)); o = crop(out)
    a, b = affine_fit(o, g)
    return psnr(np.clip(a * o + b, 0, 1), g)


def noise_structure(frames):
    """frames: (T,H,W) in rate units. Temporal residual r = frame - temporal mean
    (removes static scene + static FPN). Returns sigma (rate units) and the fractions
    of residual variance explained by per-frame ROW offsets, COLUMN offsets, and the rest."""
    T = frames.shape[0]
    if T < 4:
        return dict(sigma=np.nan, row_frac=np.nan, col_frac=np.nan, pix_frac=np.nan)
    r = frames - frames.mean(0, keepdims=True)
    r = r * np.sqrt(T / (T - 1.0))  # unbiased
    total = float(np.mean(r ** 2))
    row = r.mean(axis=2, keepdims=True)           # (T,H,1) per-frame row offsets
    r2 = r - row
    col = r2.mean(axis=1, keepdims=True)          # (T,1,W) per-frame column offsets
    var_row = float(np.mean(row ** 2))
    var_col = float(np.mean(col ** 2))
    var_pix = max(total - var_row - var_col, 0.0)
    return dict(sigma=float(np.sqrt(total)), row_frac=var_row / total,
                col_frac=var_col / total, pix_frac=var_pix / total)


# --------------------------------------------------------------- per scene
def analyse(name, p150, p180, it150, it180, n_eval=20):
    f150 = load_bin_file(p150, HEIGHT, WIDTH, num_frames=999) / it150
    f180 = load_bin_file(p180, HEIGHT, WIDTH, num_frames=999) / it180
    T150, T180 = f150.shape[0], f180.shape[0]

    ref_mean = f150.mean(0)
    sp = stretch_params(ref_mean)
    gt = apply_stretch(ref_mean, sp)                      # = display_to_01(mean150)

    # --- reference noise ceiling (split-half; same stretch for both halves)
    h1 = apply_stretch(f150[0::2].mean(0), sp); h2 = apply_stretch(f150[1::2].mean(0), sp)
    split = psnr(h1, h2) if T150 >= 4 else np.nan

    # --- inputs
    idx = np.unique(np.linspace(0, T180 - 1, min(n_eval, T180)).astype(int))
    prep = lambda fr: display_to_01(fast_bpr(fr) - DC_OFFSET)
    frames_in = [prep(f180[i]) for i in idx]
    mean180 = prep(f180.mean(0))

    dx, dy, resp = estimate_shift(gt, mean180)            # move REFERENCE onto the input
    ncc_raw = ncc(crop(mean180), crop(gt))
    ncc_al = ncc(crop(mean180), crop(shift_image(gt, dx, dy)))

    # --- identity PSNR (single frame): paper protocol vs aligned+affine
    id_raw = float(np.mean([psnr(x, gt) for x in frames_in]))
    id_al = float(np.mean([psnr_aligned_affine(x, gt, dx, dy) for x in frames_in]))
    # --- perfect-denoiser reference (mean of all 180K frames)
    m_raw = psnr(mean180, gt)
    m_al = psnr_aligned_affine(mean180, gt, dx, dy)
    a, b = affine_fit(crop(mean180), crop(shift_image(gt, dx, dy)))

    # --- temporal-average curve (paper Fig. 22)
    curve = {}
    for N in (1, 2, 5, 10, 30, 100):
        if N <= T180:
            avg = prep(f180[:N].mean(0))
            curve[N] = (round(psnr(avg, gt), 3), round(psnr_aligned_affine(avg, gt, dx, dy), 3))

    # --- drift: NCC of first/last 10 frames with reference
    k = min(10, T180)
    nf = np.mean([ncc(crop(prep(f180[i])), crop(shift_image(gt, dx, dy))) for i in range(k)])
    nl = np.mean([ncc(crop(prep(f180[T180 - 1 - i])), crop(shift_image(gt, dx, dy))) for i in range(k)])

    # --- noise structure; sigma_rel = sigma / display range of a single frame
    ns180 = noise_structure(f180); ns150 = noise_structure(f150)
    rng180 = stretch_params(fast_bpr(f180[0]) - DC_OFFSET)[1]
    rng150 = stretch_params(fast_bpr(f150[0]))[1]

    return dict(
        scene=name, T150=T150, T180=T180,
        shift_dx=round(dx, 3), shift_dy=round(dy, 3), shift_resp=round(resp, 3),
        ncc_raw=round(ncc_raw, 4), ncc_aligned=round(ncc_al, 4),
        psnr_split150=round(split, 2), ref_noise_ceiling_est=round(split + 6.02, 2),
        psnr_id_raw=round(id_raw, 2), psnr_id_aligned_affine=round(id_al, 2),
        psnr_mean180_raw=round(m_raw, 2), psnr_mean180_aligned_affine=round(m_al, 2),
        gain=round(a, 4), offset=round(b, 4),
        drift_ncc_first=round(float(nf), 4), drift_ncc_last=round(float(nl), 4),
        tempavg_curve=json.dumps(curve),
        sigma_rel_180=round(ns180["sigma"] / rng180, 4),
        row_frac_180=round(ns180["row_frac"], 3), col_frac_180=round(ns180["col_frac"], 3),
        pix_frac_180=round(ns180["pix_frac"], 3),
        sigma_rel_150=round(ns150["sigma"] / rng150, 4),
        row_frac_150=round(ns150["row_frac"], 3), col_frac_150=round(ns150["col_frac"], 3),
        pix_frac_150=round(ns150["pix_frac"], 3),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs-json", default=None, help="wavelet_config.json (adds all its pairs)")
    ap.add_argument("--scene", nargs="+", action="append", default=[],
                    metavar="NAME P150 P180 [IT150 IT180]")
    ap.add_argument("--n-eval", type=int, default=20, help="single frames per scene for identity PSNR")
    ap.add_argument("--out", default="benchmark_output/ref_diagnostics")
    a = ap.parse_args()

    scenes = []
    if a.pairs_json:
        for p in json.load(open(a.pairs_json, encoding="utf-8"))["pairs"]:
            scenes.append((p["name"], p["path_150k"], p["path_180k"],
                           p.get("it_150k", 15.0), p.get("it_180k", 5.5)))
    for s in a.scene:
        if len(s) not in (3, 5):
            sys.exit("--scene needs NAME P150 P180 [IT150 IT180]")
        scenes.append((s[0], s[1], s[2],
                       float(s[3]) if len(s) == 5 else 15.0, float(s[4]) if len(s) == 5 else 5.5))
    if not scenes:
        sys.exit("no scenes given")

    rows = []
    for (n, p150, p180, i150, i180) in scenes:
        print(f"\n=== {n} ===  ({Path(p150).name} / {Path(p180).name}, IT {i150}/{i180} ms)")
        r = analyse(n, p150, p180, i150, i180, a.n_eval)
        rows.append(r)
        print(f"  frames 150K/180K        : {r['T150']} / {r['T180']}")
        print(f"  shift (dx,dy) resp      : ({r['shift_dx']}, {r['shift_dy']})  resp={r['shift_resp']}")
        print(f"  NCC raw -> aligned      : {r['ncc_raw']} -> {r['ncc_aligned']}")
        print(f"  ref noise ceiling       : split-half {r['psnr_split150']} dB  => mean-vs-truth ~{r['ref_noise_ceiling_est']} dB")
        print(f"  identity PSNR (1 frame) : raw {r['psnr_id_raw']}  | aligned+affine {r['psnr_id_aligned_affine']}")
        print(f"  mean-of-180K  PSNR      : raw {r['psnr_mean180_raw']}  | aligned+affine {r['psnr_mean180_aligned_affine']}   (= perfect-denoiser bound)")
        print(f"  gain/offset (180->150)  : {r['gain']} / {r['offset']}")
        print(f"  drift NCC first/last    : {r['drift_ncc_first']} / {r['drift_ncc_last']}")
        print(f"  temporal-avg curve N:(raw, aligned): {r['tempavg_curve']}")
        print(f"  noise 180K: sigma_rel={r['sigma_rel_180']}  row/col/pixel = {r['row_frac_180']}/{r['col_frac_180']}/{r['pix_frac_180']}")
        print(f"  noise 150K: sigma_rel={r['sigma_rel_150']}  row/col/pixel = {r['row_frac_150']}/{r['col_frac_150']}/{r['pix_frac_150']}")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    json.dump(rows, open(f"{out}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nSaved: {out}.csv, {out}.json")
    print("\nHow to read: if 'mean-of-180K aligned+affine' is far above 'identity raw', the gap is "
          "MISMATCH (fixable by alignment/gain), not noise. If 'mean-of-180K raw' ~ 'identity raw', "
          "no denoiser can pass that ceiling under the paper protocol.")


if __name__ == "__main__":
    main()
