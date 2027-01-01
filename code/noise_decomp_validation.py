"""Validation of the 180K noise decomposition used in reviewer_data_analyses.py (R3.5/R2.8).
(A) INJECTION (ground truth): clean base = 150K temporal mean of a pair (DN/IT units). Synthetic 180K stack = base +
    known row FPN + column FPN + pixel-wise FPN + temporal noise (levels in % of the base's 0.5-99.5 pct range).
    Two configurations: 'measured-like' (temporal 2, row 0.5, col 0.5, pixel 1 %) and 'modeC-like' (5 %: 42/42/16).
    Decompose exactly as on real data, with and without the 3x3 median of the pipeline -> recovered vs injected.
(B) REAL DATA WITHOUT THE MEDIAN: same decomposition on raw frames (only percentile normalisation).
(C) SPLIT-HALF STABILITY: the fixed map F from even vs odd frames; corr of 2-D high-passed F (detector-locked if ~1).
(D) CROSS-SCENE: corr of high-passed F between different pairs (180K-detector coordinates). Pixel FPN repeats across
    scenes, misregistration / scene residue does not.
(E) 1/N TEST: var(mean of N frames residual) vs N, fit a/N + c: a must equal the temporal variance, c = fixed part.
  python noise_decomp_validation.py -> loso_runs/reviewer_analyses/validation.{json,txt}"""
import json, sys
from pathlib import Path
import numpy as np, cv2
PHYS = Path(__file__).resolve().parent; sys.path.insert(0, str(PHYS))
import reference_diagnostics as RD
OUT = PHYS / "loso_runs" / "reviewer_analyses"; OUT.mkdir(parents=True, exist_ok=True)
NMAX = 64; rng = np.random.default_rng(0)

def load(path, it):
    return RD.load_bin_file(path, RD.HEIGHT, RD.WIDTH, num_frames=999).astype(np.float32) / float(it)

def hp1(v, k=15): return v - np.convolve(np.pad(v, k // 2, mode="reflect"), np.ones(k) / k, mode="valid")
def hp2(img, s=2.0):
    img = np.ascontiguousarray(img, dtype=np.float32)
    return img - cv2.GaussianBlur(img, (0, 0), s)

def decompose(f180, g, median=True, shift=None):
    """f180: (T,H,W) raw, g: reference in [0,1]. Returns variance parts, F (fixed map), R stack."""
    _c = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    prep = (lambda fr: RD.display_to_01(RD.fast_bpr(_c(fr)))) if median else (lambda fr: RD.display_to_01(_c(fr)))
    m180 = prep(f180.mean(0)).astype(np.float32)
    if shift is None:
        dx, dy, resp = RD.estimate_shift(g, m180)
    else:
        dx, dy, resp = shift
    gs = RD.crop(RD.shift_image(g, dx, dy)); mc = RD.crop(m180)
    a, b = RD.affine_fit(mc, gs)
    T = f180.shape[0]; idx = np.unique(np.linspace(0, T - 1, min(NMAX, T)).astype(int))
    R = np.stack([a * RD.crop(prep(f180[i]).astype(np.float32)) + b - gs for i in idx])
    F = R.mean(0); tem = R - F
    row = hp1(F.mean(1))[:, None]; col = hp1((F - row).mean(0))[None, :]; rem = F - row - col
    pix = hp2(rem); scn = rem - pix
    v = dict(temporal=float(tem.var()), row=float(row.var()), col=float(col.var()),
             pixel_hf=float(pix.var()), smooth=float(scn.var()))
    return v, F, R, (dx, dy, resp)

def std_pct(v): return {k: round(100 * np.sqrt(x), 3) for k, x in v.items()}

def inject(base, cfg, T=64):
    lo, hi = np.percentile(base, [0.5, 99.5]); rngv = hi - lo; H, W = base.shape
    row = rng.normal(0, cfg["row"] / 100 * rngv, (H, 1)); col = rng.normal(0, cfg["col"] / 100 * rngv, (1, W))
    pix = rng.normal(0, cfg["pixel"] / 100 * rngv, (H, W))
    st = np.stack([base + row + col + pix + rng.normal(0, cfg["temporal"] / 100 * rngv, (H, W)) for _ in range(T)])
    return st.astype(np.float32)

CFGS = {"temporal-only (negative control)": dict(temporal=2.0, row=0.0, col=0.0, pixel=0.0),
        "measured-like": dict(temporal=2.0, row=0.5, col=0.5, pixel=1.0),
        "modeC-like": dict(temporal=5.0 * np.sqrt(0.16), row=5.0 * np.sqrt(0.42), col=5.0 * np.sqrt(0.42), pixel=0.0)}

def main():
    master = [p for p in json.load(open(PHYS / "loso_runs" / "loso_master_pairs.json", encoding="utf-8"))["pairs"] if p["name"] != "ikea"]
    ext = json.load(open(PHYS / "loso_runs" / "external" / "pairs.json", encoding="utf-8"))["pairs"]
    res = {"A_injection": [], "B_nomedian": [], "C_splithalf": [], "E_1overN": [], "D_cross_scene": {}}
    Fmaps = {}
    pairs = [("clean5", p) for p in master] + [("external", p) for p in ext]
    for k, (grp, p) in enumerate(pairs, 1):
        try:
            f180 = load(p["path_180k"], p["it_180k"]); f150 = load(p["path_150k"], p["it_150k"])
            base = f150.mean(0); g = RD.display_to_01(base).astype(np.float32)
            # (A) injection on clean5 + every 6th external pair
            if grp == "clean5" or k % 6 == 0:
                for cn, cfg in CFGS.items():
                    st = inject(base, cfg)
                    for med in (True, False):
                        v, *_ = decompose(st, g, median=med, shift=(0.0, 0.0, 1.0))
                        res["A_injection"].append(dict(pair=p["name"], cfg=cn, median=med, injected_pct=cfg, recovered_pct=std_pct(v)))
            # (B) real, both pipelines
            vm, Fm, Rm, sh = decompose(f180, g, median=True)
            vn, Fn, Rn, _ = decompose(f180, g, median=False, shift=sh)
            res["B_nomedian"].append(dict(grp=grp, pair=p["name"], resp=float(sh[2]), with_median=std_pct(vm), no_median=std_pct(vn)))
            # (C) split-half stability of the fixed map (no median, detector-locked HF content)
            Fe, Fo = Rn[0::2].mean(0), Rn[1::2].mean(0)
            c = float(np.corrcoef(hp2(Fe).ravel(), hp2(Fo).ravel())[0, 1])
            # expected corr if F_hf were pure temporal residue: ~0
            res["C_splithalf"].append(dict(grp=grp, pair=p["name"], corr_hf=c))
            # (E) 1/N test on the residual (no median)
            Ns = [1, 2, 4, 8, 16, 32]; vs = []
            for N in Ns:
                if N > Rn.shape[0]: break
                m = np.stack([Rn[j:j + N].mean(0) for j in range(0, Rn.shape[0] - N + 1, N)])
                vs.append(float(np.mean([np.var(hp2(x)) for x in m])))
            A = np.stack([1 / np.array(Ns[:len(vs)]), np.ones(len(vs))], 1); coef, *_ = np.linalg.lstsq(A, np.array(vs), rcond=None)
            res["E_1overN"].append(dict(grp=grp, pair=p["name"], N=Ns[:len(vs)], var_hf=vs, a_temporal=float(coef[0]),
                                        c_fixed=float(coef[1]), temporal_hf_direct=float(np.mean([np.var(hp2(r)) for r in (Rn - Rn.mean(0))]))))
            Fmaps[p["name"]] = hp2(Fn).astype(np.float32)
            print(f"[{k}/{len(pairs)}] {p['name']:<12} med {std_pct(vm)}  nomed {std_pct(vn)}  splitcorr {c:.2f}", flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(f"  {p['name']} FAILED: {ex}", flush=True)
        json.dump(res, open(OUT / "validation.json", "w"), indent=1, default=float)
    # (D) cross-scene correlation of detector-locked HF maps
    names = list(Fmaps)
    if len(names) < 2:
        raise SystemExit("no real pair decomposed -- see tracebacks above")
    M = np.stack([Fmaps[n].ravel() for n in names]); M = (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
    C = (M @ M.T) / M.shape[1]; off = C[~np.eye(len(names), dtype=bool)]
    res["D_cross_scene"] = dict(n=len(names), median_corr=float(np.median(off)), p10=float(np.percentile(off, 10)), p90=float(np.percentile(off, 90)))
    json.dump(res, open(OUT / "validation.json", "w"), indent=1, default=float)
    # summary
    L = ["NOISE-DECOMPOSITION VALIDATION (std in % of range)", "", "(A) injection: injected -> recovered (median over pairs)"]
    for cn in CFGS:
        for med in (True, False):
            rr = [r for r in res["A_injection"] if r["cfg"] == cn and r["median"] == med]
            if not rr: continue
            rec = {k: float(np.median([r["recovered_pct"][k] for r in rr])) for k in rr[0]["recovered_pct"]}
            L.append(f"  {cn:14s} median3={str(med):5s} injected {CFGS[cn]}  recovered " + ", ".join(f"{k} {v:.2f}" for k, v in rec.items()))
    for grp in ("clean5", "external"):
        bb = [r for r in res["B_nomedian"] if r["grp"] == grp]
        if not bb: continue
        L.append(""); L.append(f"(B) real data, {grp} (n={len(bb)}), median over pairs")
        for key in ("with_median", "no_median"):
            L.append(f"  {key:12s} " + ", ".join(f"{k} {np.median([r[key][k] for r in bb]):.2f}" for k in bb[0][key]))
        cc = [r["corr_hf"] for r in res["C_splithalf"] if r["grp"] == grp]
        L.append(f"(C) split-half corr of HF fixed map: median {np.median(cc):.2f} [p10 {np.percentile(cc,10):.2f}, p90 {np.percentile(cc,90):.2f}]")
        ee = [r for r in res["E_1overN"] if r["grp"] == grp]
        L.append(f"(E) 1/N fit: a/temporal_direct median {np.median([r['a_temporal']/max(r['temporal_hf_direct'],1e-12) for r in ee]):.2f}; "
                 f"fixed HF std {100*np.sqrt(max(np.median([r['c_fixed'] for r in ee]),0)):.2f}%")
    D = res["D_cross_scene"]; L += ["", f"(D) cross-scene corr of HF fixed maps ({D['n']} pairs): median {D['median_corr']:.2f} [p10 {D['p10']:.2f}, p90 {D['p90']:.2f}]"]
    (OUT / "validation.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__":
    main()
