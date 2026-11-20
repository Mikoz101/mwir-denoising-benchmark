"""Data-only analyses for the revision (no training). Run on the user's machine (CPU).
(1) NOISE DECOMPOSITION of the real 180K degradation (R3.5, R2.8: how is FPN estimated?). For every pair:
    residual r_t = A(x_t) - g, where x_t = pipeline-normalised 180K frame t, g = aligned 150K temporal-mean reference,
    A = affine (gain/offset) fitted once per pair on the 180K temporal mean. Split r into
      temporal   r_t - mean_t(r)                    (frame-to-frame noise)
      row FPN    high-passed (15-px) row means of F = mean_t(r)   (detector-locked stripes)
      col FPN    high-passed column means of F - row FPN
      scene-structured remainder  F - row - col      (response non-linearity, residual misregistration, drift)
    reported as std in % of the [0,1] range and as variance fractions; compare with Mode C (5%: 42/42/16).
(2) REFERENCE NOISE (R3.7, R2.7): split the 150K stack into even/odd halves; var(even - odd)/4 estimates the noise
    variance left in the full-stack reference -> reference-limited PSNR ceiling, per pair and vs. number of frames.
(3) RESPONSE NON-LINEARITY (R2.7 'sensor response biases'): 180K temporal mean (temporal noise averaged out) vs the
    reference: PSNR after an affine map vs after a monotone 256-bin look-up table. The LUT gain = non-linearity.
Pairs: the 5 clean fine-tuning pairs (seq1-4, scd01) and the 84 external pairs.
  python reviewer_data_analyses.py  ->  loso_runs/reviewer_analyses/{analyses.json, summary.txt}"""
import json, sys
from pathlib import Path
import numpy as np
PHYS = Path(__file__).resolve().parent; sys.path.insert(0, str(PHYS))
import reference_diagnostics as RD
OUT = PHYS / "loso_runs" / "reviewer_analyses"; OUT.mkdir(parents=True, exist_ok=True)
NMAX = 64     # 180K frames used per pair (temporal statistics)

def load(path, it):
    return RD.load_bin_file(path, RD.HEIGHT, RD.WIDTH, num_frames=999).astype(np.float32) / float(it)

def lut_fit(x, y, bins=256):
    q = np.quantile(x, np.linspace(0, 1, bins + 1)); idx = np.clip(np.searchsorted(q, x, side="right") - 1, 0, bins - 1)
    s = np.bincount(idx, weights=y, minlength=bins); c = np.maximum(np.bincount(idx, minlength=bins), 1)
    m = s / c
    m = np.maximum.accumulate(m)                      # monotone (non-decreasing) mapping
    return m[idx]

def analyse(p):
    f180 = load(p["path_180k"], p["it_180k"]); f150 = load(p["path_150k"], p["it_150k"])
    prep = lambda fr: RD.display_to_01(RD.fast_bpr(fr) - RD.DC_OFFSET).astype(np.float32)
    g = RD.display_to_01(f150.mean(0)).astype(np.float32)
    m180 = prep(f180.mean(0))
    dx, dy, resp = RD.estimate_shift(g, m180)
    gs = RD.crop(RD.shift_image(g, dx, dy)); mc = RD.crop(m180)
    a, b = RD.affine_fit(mc, gs)
    T = f180.shape[0]; idx = np.unique(np.linspace(0, T - 1, min(NMAX, T)).astype(int))
    R = np.stack([a * RD.crop(prep(f180[i])) + b - gs for i in idx])          # (n, h, w)
    F = R.mean(0); temporal = R - F
    hp = lambda v, k=15: v - np.convolve(np.pad(v, k // 2, mode="reflect"), np.ones(k) / k, mode="valid")   # keep stripes, drop smooth scene trends
    row = hp(F.mean(1))[:, None]; col = hp((F - row).mean(0))[None, :]; rem = F - row - col
    v = dict(temporal=float(temporal.var()), row=float(row.var()), col=float(col.var()), scene_struct=float(rem.var()))
    d = dict(name=p["name"], n180=int(T), n150=int(f150.shape[0]), resp=float(resp),
             std_pct={k: 100 * np.sqrt(x) for k, x in v.items()}, var=v)
    sensor = v["temporal"] + v["row"] + v["col"]
    d["modeC_like_fractions"] = dict(row=v["row"] / sensor, col=v["col"] / sensor, temporal=v["temporal"] / sensor)
    d["sensor_noise_std_pct"] = 100 * np.sqrt(sensor)
    # (2) split-half reference noise
    if f150.shape[0] >= 4:
        ev = RD.display_to_01(f150[0::2].mean(0)); od = RD.display_to_01(f150[1::2].mean(0))
        var_ref = float(np.var(RD.crop(ev - od))) / 4.0
        d["ref_noise_std_pct"] = 100 * np.sqrt(var_ref)
        d["ref_ceiling_psnr"] = float(10 * np.log10(1.0 / max(var_ref, 1e-12)))
    # (3) non-linearity: affine vs monotone LUT on the 180K temporal mean
    yaff = np.clip(a * mc + b, 0, 1); ylut = lut_fit(mc.ravel(), gs.ravel()).reshape(gs.shape)
    d["mean180_psnr_affine"] = RD.psnr(yaff, gs); d["mean180_psnr_lut"] = RD.psnr(np.clip(ylut, 0, 1), gs)
    return d

def main():
    master = [p for p in json.load(open(PHYS / "loso_runs" / "loso_master_pairs.json", encoding="utf-8"))["pairs"] if p["name"] != "ikea"]
    ext = json.load(open(PHYS / "loso_runs" / "external" / "pairs.json", encoding="utf-8"))["pairs"]
    res = {"clean5": [], "external": []}
    for grp, pairs in (("clean5", master), ("external", ext)):
        for i, p in enumerate(pairs, 1):
            try:
                d = analyse(p); d["family"] = p.get("family", p["name"]); res[grp].append(d)
                print(f"  [{grp} {i}/{len(pairs)}] {p['name']:<12} sensor {d['sensor_noise_std_pct']:.2f}%  "
                      f"rows/cols/temp {d['modeC_like_fractions']['row']:.2f}/{d['modeC_like_fractions']['col']:.2f}/{d['modeC_like_fractions']['temporal']:.2f}  "
                      f"scene-struct {d['std_pct']['scene_struct']:.2f}%  ref ceiling {d.get('ref_ceiling_psnr', float('nan')):.1f} dB  "
                      f"aff/LUT {d['mean180_psnr_affine']:.2f}/{d['mean180_psnr_lut']:.2f}", flush=True)
            except Exception as ex:
                print(f"  {p['name']} FAILED: {ex}", flush=True)
            json.dump(res, open(OUT / "analyses.json", "w"), indent=1, default=float)
    L = ["REVIEWER DATA ANALYSES (pipeline-normalised [0,1] units; std in % of range)", ""]
    for grp, rows in res.items():
        if not rows:
            continue
        med = lambda f: float(np.median([f(r) for r in rows]))
        q = lambda f: np.percentile([f(r) for r in rows], [10, 90])
        L.append(f"== {grp}: {len(rows)} pairs (median [10th, 90th pct])")
        for lab, f in [("sensor noise std (row+col+temporal), %", lambda r: r["sensor_noise_std_pct"]),
                       ("  row FPN fraction", lambda r: r["modeC_like_fractions"]["row"]),
                       ("  column FPN fraction", lambda r: r["modeC_like_fractions"]["col"]),
                       ("  temporal fraction", lambda r: r["modeC_like_fractions"]["temporal"]),
                       ("scene-structured residual std, %", lambda r: r["std_pct"]["scene_struct"]),
                       ("reference noise std (split-half), %", lambda r: r.get("ref_noise_std_pct", np.nan)),
                       ("reference-limited PSNR ceiling, dB", lambda r: r.get("ref_ceiling_psnr", np.nan)),
                       ("180K temporal mean: PSNR affine, dB", lambda r: r["mean180_psnr_affine"]),
                       ("180K temporal mean: PSNR monotone LUT, dB", lambda r: r["mean180_psnr_lut"]),
                       ("  LUT gain over affine (non-linearity), dB", lambda r: r["mean180_psnr_lut"] - r["mean180_psnr_affine"])]:
            lo, hi = q(f); L.append(f"  {lab:<44} {med(f):8.3f}   [{lo:.3f}, {hi:.3f}]")
        if grp == "external":
            for nf in (16, 100, 300):
                sel = [r for r in rows if r["n150"] == nf]
                if sel:
                    L.append(f"  ref ceiling for {nf}-frame references ({len(sel)} pairs): median {np.median([r.get('ref_ceiling_psnr', np.nan) for r in sel]):.1f} dB")
        L.append("")
    L.append("Mode C (pre-training) for comparison: 5% total std, variance fractions row 0.42 / column 0.42 / temporal 0.16.")
    (OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__":
    main()
