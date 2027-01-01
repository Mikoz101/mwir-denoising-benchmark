"""Known-answer controls for the paper-2 claims (skill: claim-validation-controls). One section per claim; each
section is independent and skipped (with a note) if its dependency (torch / pyiqa / data) is missing.
  C1 NIQE 'inverted' (ledger 3.8): is the 150K reference penalised because it is a temporal AVERAGE (blur)?
     NIQE of: 180K input, 150K temporal mean, single 150K frame (same pipeline), 150K mean + noise at the input
     level, 150K mean blurred (sigma 1). [pyiqa]
  C2 DiffBIR uncertainty (4.3): Spearman(sample std, |error|) vs a content-only map (input gradient magnitude),
     and the partial correlation of std with |error| given the gradient magnitude.
  C3 Reference length (3.9): within the SAME scenes (pairs with >=100 150K frames), rebuild the reference from 16
     frames and recompute gaps of the 180K temporal mean (+ HetSRWGAN-G A L1 if torch) -> length effect without
     scene confound.
  C4 IKEA defect (15): sharpness of 150K and 180K temporal means (HF energy fraction, normalised gradient at edges),
     their ratio within each pair, and registration response, IKEA vs the 5 clean pairs and the 84 external pairs.
  C5 Bootstrap calibration (16): null data = real paired differences (HetSRWGAN vs SwinIR-S) centred, with random
     cluster-level sign flips; the same 23-cluster bootstrap CI test -> false-positive rate at alpha 0.05.
  C6 Aligned PSNR (2): identity under gain, offset, gain+offset, 8-bit, 0.5 px shift, blur -> invariances.
  C7 Task proxies (3.7): edge F1/precision/recall and SIFT under blur, sharpen, 0.5 px shift, added noise.
  python claim_controls.py [C1 C2 ...] -> loso_runs/claim_controls/{results.json, summary.txt}"""
import sys, json, collections
from pathlib import Path
import numpy as np, cv2
PHYS = Path(__file__).resolve().parent; sys.path.insert(0, str(PHYS))
import reference_diagnostics as RD
OUT = PHYS / "loso_runs" / "claim_controls"; OUT.mkdir(parents=True, exist_ok=True)
GEN = PHYS.parent / "gen_models"; rng = np.random.default_rng(0)
RES = json.load(open(OUT / "results.json")) if (OUT / "results.json").exists() else {}
LOG = []
def say(s): print(s, flush=True); LOG.append(s)
def save(): json.dump(RES, open(OUT / "results.json", "w"), indent=1, default=float)

def refs():
    R = {}
    for f in sorted((GEN / "ref").glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        R[f.stem] = dict(x=z["x"].astype(np.float32), gt=z["gt"].astype(np.float32), dx=float(z["dx"]), dy=float(z["dy"]), family=str(z["family"]))
    return R

def pal(o, r):
    return RD.psnr_aligned_affine(np.clip(o.astype(np.float32), 0, 1), r["gt"], r["dx"], r["dy"])

def cluster_ci(vals, fam, n=2000, seed=0):
    keys = list(vals); fams = sorted({fam[k] for k in keys}); by = {f: [vals[k] for k in keys if fam[k] == f] for f in fams}
    rs = np.random.default_rng(seed); ms = []
    for _ in range(n):
        pick = rs.choice(fams, len(fams)); v = [x for f in pick for x in by[f]]; ms.append(np.mean(v))
    return float(np.mean(list(vals.values()))), float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))

# ---------------------------------------------------------------- C6
def C6():
    R = refs(); T = collections.OrderedDict(
        identity=lambda x: x, gain_0p8=lambda x: 0.8 * x, offset_m0p05=lambda x: x - 0.05,
        gain_offset=lambda x: 0.9 * x + 0.03, eight_bit=lambda x: np.round(x * 255) / 255,
        shift_0p5px=lambda x: RD.shift_image(x, 0.5, 0.0), blur_s0p7=lambda x: cv2.GaussianBlur(x, (0, 0), 0.7),
        blur_s1p5=lambda x: cv2.GaussianBlur(x, (0, 0), 1.5))
    base = {n: pal(r["x"], r) for n, r in R.items()}; out = {}
    for k, f in T.items():
        d = [pal(f(r["x"]), r) - base[n] for n, r in R.items()]; out[k] = dict(mean=float(np.mean(d)), min=float(np.min(d)), max=float(np.max(d)))
        say(f"C6 aligned PSNR, {k:14s}: delta vs identity mean {np.mean(d):+.3f} dB [min {np.min(d):+.3f}, max {np.max(d):+.3f}]")
    RES["C6"] = out; save()

# ---------------------------------------------------------------- C7
def C7():
    import task_proxy as TP
    R = refs()
    sharpen = lambda x: np.clip(x + 1.0 * (x - cv2.GaussianBlur(x, (0, 0), 1.0)), 0, 1)
    T = collections.OrderedDict(identity=lambda x: x, blur_s1=lambda x: cv2.GaussianBlur(x, (0, 0), 1.0),
        blur_s2=lambda x: cv2.GaussianBlur(x, (0, 0), 2.0), sharpen=sharpen, shift_0p5px=lambda x: RD.shift_image(x, 0.5, 0.0),
        noise_2pct=lambda x: np.clip(x + rng.normal(0, 0.02, x.shape).astype(np.float32), 0, 1))
    out = {}
    for k, f in T.items():
        acc = collections.defaultdict(list)
        for n, r in R.items():
            g = RD.crop(RD.shift_image(r["gt"], r["dx"], r["dy"])); o = RD.crop(np.clip(f(r["x"]), 0, 1))
            a, b = RD.affine_fit(o, g); m = TP.all_metrics(np.clip(a * o + b, 0, 1), g)
            for q, v in m.items(): acc[q].append(v)
        out[k] = {q: float(np.mean(v)) for q, v in acc.items()}
        say(f"C7 task proxies, {k:12s}: " + "  ".join(f"{q} {v:.3f}" for q, v in out[k].items()))
    RES["C7"] = out; save()

# ---------------------------------------------------------------- C2
def C2():
    R = refs(); d = GEN / "out" / "diffbir_unc"
    def rd(p):
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
        im = im.mean(2) if im.ndim == 3 else im; return im / (65535.0 if im.max() > 255 else 255.0)
    rk = lambda v: np.argsort(np.argsort(v.ravel())).astype(np.float64)
    def sp(a, b): return float(np.corrcoef(rk(a), rk(b))[0, 1])
    def partial(a, b, c):
        ra, rb, rc = rk(a), rk(b), rk(c)
        res = lambda y: y - np.polyval(np.polyfit(rc, y, 1), rc)
        return float(np.corrcoef(res(ra), res(rb))[0, 1])
    rows = []
    for n, r in R.items():
        S = [rd(p) for p in sorted(d.glob(f"{n}_*.png"))]
        if len(S) < 2: continue
        S = np.stack(S); m, s = S.mean(0), S.std(0)
        g = RD.crop(RD.shift_image(r["gt"], r["dx"], r["dy"])); o = RD.crop(m); sc = RD.crop(s); x = RD.crop(r["x"])
        a, b = RD.affine_fit(o, g); err = np.abs(a * o + b - g)
        gm = np.hypot(cv2.Sobel(cv2.GaussianBlur(x, (0, 0), 1), cv2.CV_32F, 1, 0), cv2.Sobel(cv2.GaussianBlur(x, (0, 0), 1), cv2.CV_32F, 0, 1))
        idx = rng.choice(err.size, min(150000, err.size), replace=False)
        e, u, gg = err.ravel()[idx], sc.ravel()[idx], gm.ravel()[idx]
        B = 16; H, W = err.shape; hb, wb = H // B, W // B
        blk = lambda v: v[:hb * B, :wb * B].reshape(hb, B, wb, B).mean((1, 3)).ravel()
        rows.append(dict(pair=n, rho_std_err=sp(u, e), rho_grad_err=sp(gg, e), rho_std_grad=sp(u, gg), partial_std_err_given_grad=partial(u, e, gg),
                         blk_rho_std_err=sp(blk(sc), blk(err)), blk_rho_grad_err=sp(blk(gm), blk(err)), blk_partial=partial(blk(sc), blk(err), blk(gm))))
    if not rows: say("C2 skipped: no diffbir_unc samples"); return
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "pair"}
    RES["C2"] = dict(n=len(rows), mean=mean, per_pair=rows); save()
    say(f"C2 DiffBIR uncertainty ({len(rows)} pairs): " + "  ".join(f"{k} {v:+.3f}" for k, v in mean.items()))

# ---------------------------------------------------------------- C5
def C5():
    P = json.load(open(PHYS / "loso_runs" / "external" / "pairs.json", encoding="utf-8"))["pairs"]; fam = {p["name"]: p["family"] for p in P}
    M = PHYS / "loso_runs" / "external" / "models"
    A = json.load(open(M / "hetsrwgan__A__paperL1.json"))["per_pair"]; B = json.load(open(M / "swinir_small__A__paperL1.json"))["per_pair"] \
        if (M / "swinir_small__A__paperL1.json").exists() else json.load(open(M / "hetsrwgan__C__paperL1.json"))["per_pair"]
    names = [n for n in A if n in B and n in fam]; d = np.array([A[n]["psnr_al"] - B[n]["psnr_al"] for n in names]); d0 = d - d.mean()
    fams = sorted({fam[n] for n in names}); fi = np.array([fams.index(fam[n]) for n in names])
    rej = 0; NS = 400
    for s in range(NS):
        flip = rng.choice([-1.0, 1.0], len(fams)); v = d0 * flip[fi]
        m, lo, hi = cluster_ci(dict(zip(names, v)), {n: fam[n] for n in names}, n=1000, seed=s + 1)
        rej += (lo > 0) or (hi < 0)
    RES["C5"] = dict(n_pairs=len(names), n_clusters=len(fams), n_sims=NS, false_positive_rate=rej / NS, observed_mean_diff=float(d.mean())); save()
    say(f"C5 cluster-bootstrap calibration: {len(fams)} clusters, {NS} null simulations -> false-positive rate {rej/NS:.3f} (nominal 0.05)")

# ---------------------------------------------------------------- C4
def C4():
    master = json.load(open(PHYS / "loso_runs" / "loso_master_pairs.json", encoding="utf-8"))["pairs"]
    ext = json.load(open(PHYS / "loso_runs" / "external" / "pairs.json", encoding="utf-8"))["pairs"]
    def sharp(img):
        img = RD.crop(RD.display_to_01(img).astype(np.float32))
        F = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2; H, W = F.shape
        yy, xx = np.ogrid[:H, :W]; rr = np.hypot((yy - H / 2) / H, (xx - W / 2) / W)
        hf = float(F[rr > 0.25].sum() / max(F[rr > 0.02].sum(), 1e-12))
        g = np.hypot(cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1)); top = g >= np.percentile(g, 99)
        return hf, float(g[top].mean() / max(np.percentile(img, 99) - np.percentile(img, 1), 1e-6))
    rows = []
    for grp, pairs in (("clean6_incl_ikea", master), ("external", ext)):
        for p in pairs:
            try:
                f150 = RD.load_bin_file(p["path_150k"], RD.HEIGHT, RD.WIDTH, num_frames=999).astype(np.float32)
                f180 = RD.load_bin_file(p["path_180k"], RD.HEIGHT, RD.WIDTH, num_frames=999).astype(np.float32)
                m150, m180 = f150.mean(0), RD.fast_bpr(f180.mean(0))
                h150, e150 = sharp(m150); h180, e180 = sharp(m180)
                dx, dy, resp = RD.estimate_shift(RD.display_to_01(m150), RD.display_to_01(m180))
                rows.append(dict(grp=grp, pair=p["name"], hf150=h150, hf180=h180, edge150=e150, edge180=e180,
                                 edge_ratio_150_over_180=e150 / max(e180, 1e-9), resp=resp, n150=int(f150.shape[0])))
                say(f"C4 {grp:16s} {p['name']:<14} edge150 {e150:.3f} edge180 {e180:.3f} ratio {e150/max(e180,1e-9):.2f}  hf150 {h150:.4f} hf180 {h180:.4f}  resp {resp:.2f}")
            except Exception as ex:
                say(f"C4 {p['name']} failed: {ex}")
            RES["C4"] = rows; save()
    ext_r = [r["edge_ratio_150_over_180"] for r in rows if r["grp"] == "external"]
    if ext_r:
        say(f"C4 external edge ratio 150/180: median {np.median(ext_r):.2f} [p5 {np.percentile(ext_r,5):.2f}, p95 {np.percentile(ext_r,95):.2f}]")

# ---------------------------------------------------------------- C3
def C3():
    ext = json.load(open(PHYS / "loso_runs" / "external" / "pairs.json", encoding="utf-8"))["pairs"]
    model = None
    try:
        import torch, benchmark_modes_AC as bm
        dev = torch.device("cpu"); sd, meta = bm.load_checkpoint_flexible(PHYS / "finetune_output" / "ft_L1_hetsrwgan_df2k+flir.pth", dev)
        model, _ = bm.build_model_extended("hetsrwgan", dev); model.load_state_dict(sd, strict=False); model.eval()
    except Exception as ex:
        say(f"C3: model skipped ({str(ex)[:80]}) - 180K temporal mean only")
    rows = []
    for p in ext:
        f150 = RD.load_bin_file(p["path_150k"], RD.HEIGHT, RD.WIDTH, num_frames=999).astype(np.float32) / float(p["it_150k"])
        if f150.shape[0] < 100: continue
        f180 = RD.load_bin_file(p["path_180k"], RD.HEIGHT, RD.WIDTH, num_frames=999).astype(np.float32) / float(p["it_180k"])
        prep = lambda fr: RD.display_to_01(RD.fast_bpr(fr) - RD.DC_OFFSET).astype(np.float32)
        x = prep(f180[0]); m180 = prep(f180.mean(0))
        outs = {"mean180": m180}
        if model is not None:
            import torch
            with torch.no_grad(): outs["hetsrwgan"] = bm.run_dl_inference(model, x, torch.device("cpu"))
        row = dict(pair=p["name"], n150=int(f150.shape[0]))
        for lab, idx in (("full", np.arange(f150.shape[0])), ("first16", np.arange(16)),
                         ("spread16", np.unique(np.linspace(0, f150.shape[0] - 1, 16).astype(int)))):
            gt = RD.display_to_01(f150[idx].mean(0)).astype(np.float32); dx, dy, _ = RD.estimate_shift(gt, m180)
            r = dict(gt=gt, dx=dx, dy=dy); base = pal(x, r)
            for k, o in outs.items(): row[f"{k}_{lab}"] = pal(o, r) - base
        rows.append(row); say(f"C3 {p['name']:<14} n150 {row['n150']}  " + "  ".join(f"{k} {v:+.2f}" for k, v in row.items() if k not in ('pair', 'n150')))
        RES["C3"] = rows; save()
    if rows:
        for k in [k for k in rows[0] if k not in ("pair", "n150")]:
            say(f"C3 mean {k:22s} {np.mean([r[k] for r in rows]):+.3f}")

# ---------------------------------------------------------------- C1
def C1():
    try:
        import eval_fold as EF; nr = EF.make_nr_metrics("cpu")
    except Exception as ex:
        say(f"C1 skipped: {str(ex)[:100]}"); return
    ext = json.load(open(PHYS / "loso_runs" / "external" / "pairs.json", encoding="utf-8"))["pairs"][::3]
    rows = []
    for p in ext:
        f150 = RD.load_bin_file(p["path_150k"], RD.HEIGHT, RD.WIDTH, num_frames=999).astype(np.float32)
        f180 = RD.load_bin_file(p["path_180k"], RD.HEIGHT, RD.WIDTH, num_frames=4).astype(np.float32)
        x = RD.display_to_01(RD.fast_bpr(f180[0]) - RD.DC_OFFSET).astype(np.float32)
        gm = RD.display_to_01(f150.mean(0)).astype(np.float32); g1 = RD.display_to_01(f150[0]).astype(np.float32)
        g1m = RD.display_to_01(RD.fast_bpr(f150[0])).astype(np.float32)
        sig = float(np.std(x - cv2.GaussianBlur(x, (0, 0), 1.5)))
        V = dict(input180=x, ref_mean150=gm, single150=g1, single150_median3=g1m, ref_mean_plus_noise=np.clip(gm + rng.normal(0, sig, gm.shape).astype(np.float32), 0, 1),
                 ref_mean_blur1=cv2.GaussianBlur(gm, (0, 0), 1.0))
        row = dict(pair=p["name"], n150=int(f150.shape[0]), **{k: nr(v)["niqe"] for k, v in V.items()})
        rows.append(row); say(f"C1 {p['name']:<14} " + "  ".join(f"{k} {v:.2f}" for k, v in row.items() if k not in ('pair', 'n150')))
        RES["C1"] = rows; save()
    if rows:
        for k in [k for k in rows[0] if k not in ("pair", "n150")]:
            say(f"C1 mean NIQE {k:22s} {np.mean([r[k] for r in rows]):.2f}")

# ---------------------------------------------------------------- C8
def C8():
    """Trivial baseline: Gaussian blur with sigma tuned on the 5 clean fine-tuning pairs, evaluated on the 84 pairs."""
    import eval_fold as EF
    master = [p for p in json.load(open(PHYS / "loso_runs" / "loso_master_pairs.json", encoding="utf-8"))["pairs"] if p["name"] != "ikea"]
    sig = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]; tune = {s: [] for s in sig}
    for p in master:
        sc = EF.load_scene_full(RD, p, 4, keep_rate=False)
        for x in sc["inputs"]:
            r = dict(gt=sc["gt"], dx=sc["dx"], dy=sc["dy"]); b = pal(x, r)
            for s in sig: tune[s].append(pal(cv2.GaussianBlur(x, (0, 0), s), r) - b)
    best = max(sig, key=lambda s: np.mean(tune[s]))
    R = refs(); fam = {n: r["family"] for n, r in R.items()}
    ev = {s: {n: pal(cv2.GaussianBlur(r["x"], (0, 0), s), r) - pal(r["x"], r) for n, r in R.items()} for s in sig}
    out = dict(tune_clean5={s: float(np.mean(v)) for s, v in tune.items()}, best_sigma=best,
               external={s: cluster_ci(v, fam) for s, v in ev.items()}, external_improved_pairs={s: int(sum(x > 0 for x in v.values())) for s, v in ev.items()})
    RES["C8"] = out; save()
    say(f"C8 Gaussian-blur baseline: sigma tuned on clean5 = {best}; on 84 pairs: gap {out['external'][best][0]:+.3f} [{out['external'][best][1]:+.3f}, {out['external'][best][2]:+.3f}], improved {out['external_improved_pairs'][best]}/84")
    say("C8 per sigma on 84 pairs: " + "  ".join(f"s{s} {out['external'][s][0]:+.3f}" for s in sig))

if __name__ == "__main__":
    want = sys.argv[1:] or ["C6", "C7", "C5", "C2", "C8", "C4", "C3", "C1"]
    for c in want:
        try: globals()[c]()
        except Exception as ex: say(f"{c} FAILED: {ex}")
    (OUT / f"summary_{'_'.join(want)}.txt").write_text("\n".join(LOG), encoding="utf-8")
