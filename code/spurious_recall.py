"""spurious_recall.py -- calibration of the spurious-structure proxy (internal review 1437 M4).
Known answer: inject k Gaussian blobs (sigma 2-4 px) of a given amplitude into the INPUT frame of each external pair,
run the same detector as hallucination_audit.audit(), and compare the detected area with the injected area.
Injected area (two definitions, per pair, after the same 1.5-px smoothing the detector uses):
  inj_det  = pixels where the smoothed injected signal exceeds the detector threshold (0.08) -> the detector's own ceiling
  inj_1s   = pixels inside 1 sigma of any blob centre                                       -> the visible blob footprint
recall_det = sp / inj_det, recall_1s = sp / inj_1s, for sp_raw and sp_flow.  Amplitudes 0.05, 0.10, 0.20, 0.30.
-> loso_runs/radiometric/spurious_recall.{json,txt}"""
import sys, json
import numpy as np, cv2
sys.argv = sys.argv[:1]
import hallucination_audit as HA, radiometric_fidelity as RF, reference_diagnostics as RD
rng = np.random.default_rng(7)

def inject(x, k, amp):
    H, W = x.shape; sig = np.zeros_like(x, dtype=np.float32); foot = np.zeros(x.shape, bool)
    yy, xx = np.ogrid[:H, :W]
    for _ in range(k):
        cy, cx = rng.integers(20, H - 20), rng.integers(20, W - 20); s = rng.uniform(2, 4)
        b = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s)).astype(np.float32)
        sig += amp * np.sign(rng.normal()) * b; foot |= ((yy - cy) ** 2 + (xx - cx) ** 2) <= s * s
    return np.clip(x + sig, 0, 1), sig, foot

def main():
    R = RF.load_refs()
    AB = {n: RD.affine_fit(RD.crop(r["x"]), RD.crop(RD.shift_image(r["gt"], r["dx"], r["dy"]))) for n, r in R.items()}
    out = {}
    for amp in (0.05, 0.10, 0.20, 0.30):
        rows = []
        for n, r in R.items():
            y, sig, foot = inject(r["x"], 20, amp)
            d, _ = HA.audit(y, r, AB[n])
            sm = cv2.GaussianBlur(RD.crop(sig), (0, 0), 1.5)
            inj_det = 1e6 * float((np.abs(sm) > 0.08).mean()); inj_1s = 1e6 * float(RD.crop(foot).mean())
            rows.append(dict(pair=n, sp_raw=d["sp_raw"], sp_flow=d["sp_flow"], inj_det=inj_det, inj_1s=inj_1s))
        med = lambda k: float(np.median([x[k] for x in rows]))
        rec = lambda a, b: float(np.median([x[a] / x[b] for x in rows if x[b] > 0])) if any(x[b] > 0 for x in rows) else float("nan")
        out[amp] = dict(n=len(rows), sp_raw=med("sp_raw"), sp_flow=med("sp_flow"), inj_det=med("inj_det"), inj_1s=med("inj_1s"),
                        recall_flow_det=rec("sp_flow", "inj_det"), recall_flow_1s=rec("sp_flow", "inj_1s"),
                        recall_raw_det=rec("sp_raw", "inj_det"), recall_raw_1s=rec("sp_raw", "inj_1s"))
        print(amp, out[amp], flush=True)
    json.dump(out, open(RF.OUTD / "spurious_recall.json", "w"), indent=1)
    L = ["SPURIOUS-STRUCTURE PROXY CALIBRATION (20 injected blobs, sigma 2-4 px, 84 pairs; medians over pairs; ppm)",
         f"{'amp':>5}{'injected>thr':>14}{'injected 1sig':>15}{'sp_raw':>9}{'sp_flow':>9}{'recall flow/thr':>17}{'recall flow/1sig':>18}"]
    for a, v in out.items():
        L.append(f"{a:>5.2f}{v['inj_det']:>14.0f}{v['inj_1s']:>15.0f}{v['sp_raw']:>9.0f}{v['sp_flow']:>9.0f}{v['recall_flow_det']:>17.2f}{v['recall_flow_1s']:>18.2f}")
    (RF.OUTD / "spurious_recall.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__":
    main()
