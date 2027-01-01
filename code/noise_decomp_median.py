"""noise_decomp_median.py -- internal review 2340 M3(b): noise decomposition of what the networks actually receive.
The pipeline applies a 3x3 median (RD.fast_bpr) to every 180K frame. The earlier 'with_median' numbers referenced the
UN-filtered 150K mean, so scene smoothing by the median leaked into the fixed HF term (negative control 2.18 %).
Here the reference gets the SAME 3x3 median (g_m = display_to_01(median3(150K mean))), so scene smoothing cancels.
Known-answer controls (injection on the 150K mean, as in noise_decomp_validation.py):
  - temporal-only (negative control): pixel_hf must fall to the no-median floor (~0.25 %).
  - TARGET per configuration: the same decomposition of the fixed-only stack (no temporal noise), i.e. the fixed
    pattern that survives the median. The full stack must recover it.
Output: loso_runs/reviewer_analyses/median_decomp.{json,txt}"""
import json, sys
from pathlib import Path
import numpy as np
PHYS = Path(__file__).resolve().parent; sys.path.insert(0, str(PHYS))
import reference_diagnostics as RD
import noise_decomp_validation as V
OUT = V.OUT

def inject_pair(base, cfg, T=64, rng=np.random.default_rng(1)):
    """Same fixed pattern in both stacks: full (fixed + temporal) and fixed-only (target)."""
    lo, hi = np.percentile(base, [0.5, 99.5]); r = hi - lo; H, W = base.shape
    fixed = (base + rng.normal(0, cfg["row"] / 100 * r, (H, 1)) + rng.normal(0, cfg["col"] / 100 * r, (1, W))
             + rng.normal(0, cfg["pixel"] / 100 * r, (H, W))).astype(np.float32)
    full = np.stack([fixed + rng.normal(0, cfg["temporal"] / 100 * r, (H, W)) for _ in range(T)]).astype(np.float32)
    return full, np.repeat(fixed[None], 2, 0)

def ref_median(base):
    return RD.display_to_01(RD.fast_bpr(np.ascontiguousarray(base, dtype=np.float32))).astype(np.float32)

def main():
    master = [p for p in json.load(open(PHYS / "loso_runs" / "loso_master_pairs.json", encoding="utf-8"))["pairs"] if p["name"] != "ikea"]
    ext = json.load(open(PHYS / "loso_runs" / "external" / "pairs.json", encoding="utf-8"))["pairs"]
    pairs = [("clean5", p) for p in master] + [("external", p) for p in ext]
    res = {"A": [], "B": []}
    for k, (grp, p) in enumerate(pairs, 1):
        try:
            f180 = V.load(p["path_180k"], p["it_180k"]); f150 = V.load(p["path_150k"], p["it_150k"])
            base = f150.mean(0); g_m = ref_median(base); g = RD.display_to_01(base).astype(np.float32)
            if grp == "clean5" or k % 6 == 0:
                for cn, cfg in V.CFGS.items():
                    st, fixed_only = inject_pair(base, cfg)
                    rec, *_ = V.decompose(st, g_m, median=True, shift=(0.0, 0.0, 1.0))
                    tgt, *_ = V.decompose(fixed_only, g_m, median=True, shift=(0.0, 0.0, 1.0))
                    res["A"].append(dict(pair=p["name"], cfg=cn, recovered=V.std_pct(rec), target=V.std_pct(tgt)))
            vm, _, _, sh = V.decompose(f180, g_m, median=True)
            vn, *_ = V.decompose(f180, g, median=False, shift=sh)
            res["B"].append(dict(grp=grp, pair=p["name"], resp=float(sh[2]), median_both=V.std_pct(vm), no_median=V.std_pct(vn)))
            print(f"[{k}/{len(pairs)}] {p['name']:<12} median_both {V.std_pct(vm)}", flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print(f"  {p['name']} FAILED: {ex}", flush=True)
        json.dump(res, open(OUT / "median_decomp.json", "w"), indent=1, default=float)
    L = ["NOISE DECOMPOSITION OF THE NETWORK INPUT (3x3 median on 180K frames AND on the reference), std in % of range", "",
         "(A) injection: recovered vs TARGET (= fixed-only stack through the same median), median over pairs"]
    for cn in V.CFGS:
        rr = [r for r in res["A"] if r["cfg"] == cn]
        if not rr: continue
        for key in ("recovered", "target"):
            L.append(f"  {cn:34s} {key:9s} " + ", ".join(f"{c} {np.median([r[key][c] for r in rr]):.2f}" for c in rr[0][key]))
    for grp in ("clean5", "external"):
        bb = [r for r in res["B"] if r["grp"] == grp]
        if not bb: continue
        L += ["", f"(B) real data, {grp} (n={len(bb)}), median over pairs"]
        for key in ("median_both", "no_median"):
            L.append(f"  {key:12s} " + ", ".join(f"{c} {np.median([r[key][c] for r in bb]):.2f}" for c in bb[0][key]))
    txt = "\n".join(L); print(txt); (OUT / "median_decomp.txt").write_text(txt, encoding="utf-8")

if __name__ == "__main__":
    main()
