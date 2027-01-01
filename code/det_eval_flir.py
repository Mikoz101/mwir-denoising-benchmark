"""Task-based evaluation (reviewer R2.12): does restoration help a downstream thermal object detector?
Data: FLIR ADAS v2. The restoration models were pre-trained on EXACTLY the official thermal TRAIN split
(10,742 images, 133 videos; verified identical). Test = official video_thermal_test split (3,749 frames,
8 videos), which shares NO video with train (verified). Every STRIDE-th test frame is used.
Detector: YOLOv8n trained on the clean thermal TRAIN split (person, bike, car) -> a realistic thermal detector.
Degradations (seeded per image, on the 8-bit [0,1] image): C5 = row/col FPN + temporal, 5% (the Mode-C
pre-training noise), G10 = Gaussian 10% (Mode-A centre), C10 = FPN + temporal at 10% (stronger than any
pre-training noise). Caveat for the paper: this is LWIR with SYNTHETIC noise, not the MWIR sensor.
Stages (run in this order):
  python det_eval_flir.py prep       (any env: numpy, cv2)        -> det_flir/{train,val,test_clean,test_<noise>}
  python det_eval_flir.py restore    (mir_env: torch + physgan)   -> det_flir/test_<noise>__<method>
  <gen_env> det_eval_flir.py train   (ultralytics)                -> det_flir/yolo/
  <gen_env> det_eval_flir.py val     (ultralytics)                -> det_flir/results.json, summary_det.txt
"""
import json, os, re, shutil, sys, time
from pathlib import Path
import numpy as np
PHYS = Path(__file__).resolve().parent
FLIR = next((c for c in (PHYS.parent / "michat" / "data" / "archive" / "FLIR_ADAS_v2", PHYS.parent / "FLIR_ADAS_v2")
             if (c / "video_thermal_test").exists()), PHYS.parent / "michat" / "data" / "archive" / "FLIR_ADAS_v2")
W = PHYS / "det_flir"
CLASSES = {"person": 0, "bike": 1, "car": 2}
STRIDE = 12
NOISES = {"C5": ("fpn", 0.05), "G10": ("gauss", 0.10), "C10": ("fpn", 0.10)}

def imread_gray(p):
    import cv2
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)

def imwrite(p, img01):
    import cv2
    ok, buf = cv2.imencode(".png", (np.clip(img01, 0, 1) * 255 + 0.5).astype(np.uint8)); buf.tofile(str(p))

def coco_to_yolo(split, out_img, out_lbl, stride=1, link=True):
    c = json.load(open(FLIR / split / "coco.json", encoding="utf-8"))
    cats = {k["id"]: k["name"] for k in c["categories"]}
    ann = {}
    for a in c["annotations"]:
        nm = cats[a["category_id"]]
        if nm in CLASSES:
            ann.setdefault(a["image_id"], []).append((CLASSES[nm], a["bbox"]))
    ims = sorted(c["images"], key=lambda i: i["file_name"])[::stride]
    out_img.mkdir(parents=True, exist_ok=True); out_lbl.mkdir(parents=True, exist_ok=True)
    names = []
    for im in ims:
        src = FLIR / split / im["file_name"]; stem = Path(im["file_name"]).stem; names.append(stem)
        w, h = im["width"], im["height"]
        lines = [f"{k} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}" for k, (x, y, bw, bh) in ann.get(im["id"], [])]
        (out_lbl / f"{stem}.txt").write_text("\n".join(lines))
        dst = out_img / f"{stem}{src.suffix}"
        if link and not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
    return names

def noisy(img, kind, s, seed):
    r = np.random.RandomState(seed); H, Wd = img.shape
    if kind == "gauss":
        n = r.randn(H, Wd) * s
    else:   # Mode-C split of the variance: 42% row, 42% column, 16% temporal
        n = r.randn(H, 1) * s * 0.42 ** .5 + r.randn(1, Wd) * s * 0.42 ** .5 + r.randn(H, Wd) * s * 0.16 ** .5
    return np.clip(img + n, 0, 1).astype(np.float32)

def prep():
    coco_to_yolo("images_thermal_train", W / "train" / "images", W / "train" / "labels")
    coco_to_yolo("images_thermal_val", W / "val" / "images", W / "val" / "labels")
    names = coco_to_yolo("video_thermal_test", W / "test_clean" / "images", W / "test_clean" / "labels", stride=STRIDE)
    json.dump(names, open(W / "test_names.json", "w"))
    for nk, (kind, s) in NOISES.items():
        d = W / f"test_{nk}"; (d / "images").mkdir(parents=True, exist_ok=True)
        shutil.copytree(W / "test_clean" / "labels", d / "labels", dirs_exist_ok=True)
        for i, n in enumerate(names):
            if not (d / "images" / f"{n}.png").exists():
                x = imread_gray(next((W / "test_clean" / "images").glob(f"{n}.*"))).astype(np.float32) / 255
                imwrite(d / "images" / f"{n}.png", noisy(x, kind, s, 1000 + i))
    print(f"prep done: {len(names)} test frames (stride {STRIDE}), noises {list(NOISES)}")

METHODS = [  # (name, path relative to PHYS or 'bm3d', arch)
    ("hetsrwgan_A_L1",   "finetune_output/ft_L1_hetsrwgan_df2k+flir.pth", "hetsrwgan"),
    ("restormer_A_L1",   "finetune_output/ft_L1_restormer_df2k+flir.pth", "restormer"),
    ("swinir_small_A_L1", "finetune_output/ft_L1_swinir_small_df2k+flir_noiseA.pth", "swinir_small"),
    ("dncnn_C_VGG",      "finetune_output/ft_VGG_dncnn_df2k+flir_noiseC.pth", "dncnn"),
    ("realesrgan_C_FT_clean5", "loso_runs/fold_ikea/realesrgan_C/best_ft_G.pth", "realesrgan"),
    ("hetsrwgan_C_zeroshot", "pretrained_df2k+flir_noiseC/best_hetsrwgan.pth", "hetsrwgan"),
    ("dncnn_A_zeroshot", "pretrained_df2k+flir_noiseA/best_dncnn.pth", "dncnn"),
    # 12/11: Real-ESRGAN looked weakest -> evaluate all its variants (is it fine-tuning, the GAN loss, or a bug?)
    ("realesrgan_C_zeroshot", "../realesrgan/checkpoints_realesrgan_flir+df2k_noiseModeC/best_G.pth", "realesrgan"),
    ("realesrgan_A_zeroshot", "../realesrgan/checkpoints_realesrgan_flir+df2k_noiseModeA/best_G.pth", "realesrgan"),
    ("realesrgan_A_FT_clean5", "loso_runs/fold_ikea/realesrgan_A/best_ft_G.pth", "realesrgan"),
    ("hetsrwgan_A_zeroshot", "pretrained_df2k+flir_noiseA/best_hetsrwgan.pth", "hetsrwgan"),
]

def restore():
    import torch, benchmark_modes_AC as bm
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = json.load(open(W / "test_names.json"))
    for mname, rel, arch in METHODS:
        p = PHYS / rel
        if not p.exists():
            print("missing", p); continue
        sd, meta = bm.load_checkpoint_flexible(p, dev)
        model, _ = bm.build_model_extended(arch, dev)
        try:
            model.load_state_dict(sd, strict=True); print(f"  {mname}: strict load OK", flush=True)
        except RuntimeError:
            r = model.load_state_dict(sd, strict=False)
            print(f"  !! {mname}: STRICT LOAD FAILED missing={len(r.missing_keys)} unexpected={len(r.unexpected_keys)}", flush=True)
        model.eval(); t0 = time.time()
        for nk in NOISES:
            d = W / f"test_{nk}__{mname}"; (d / "images").mkdir(parents=True, exist_ok=True)
            shutil.copytree(W / "test_clean" / "labels", d / "labels", dirs_exist_ok=True)
            for n in names:
                o = d / "images" / f"{n}.png"
                if o.exists():
                    continue
                x = imread_gray(W / f"test_{nk}" / "images" / f"{n}.png").astype(np.float32) / 255
                with torch.no_grad():
                    y = bm.run_dl_inference(model, x, dev)
                imwrite(o, y)
        del model; torch.cuda.empty_cache()
        print(f"  {mname}: {time.time() - t0:.0f}s", flush=True)
    # classical: BM3D with ORACLE sigma (the known synthetic noise level) - a strong classical reference
    try:
        import bm3d
        for nk, (kind, s) in NOISES.items():
            d = W / f"test_{nk}__bm3d_oracle"; (d / "images").mkdir(parents=True, exist_ok=True)
            shutil.copytree(W / "test_clean" / "labels", d / "labels", dirs_exist_ok=True)
            for n in names:
                o = d / "images" / f"{n}.png"
                if not o.exists():
                    x = imread_gray(W / f"test_{nk}" / "images" / f"{n}.png").astype(np.float32) / 255
                    imwrite(o, bm3d.bm3d(x, sigma_psd=s))
            print("  bm3d", nk, flush=True)
    except ImportError:
        print("bm3d not installed - skipped")

def yaml_for(d):
    y = W / f"{d.name}.yaml"
    y.write_text(f"path: {W.as_posix()}\ntrain: train/images\nval: {d.name}/images\nnames:\n" +
                 "".join(f"  {v}: {k}\n" for k, v in CLASSES.items()), encoding="utf-8")
    return y

def train():
    from ultralytics import YOLO
    y = yaml_for(W / "val")
    m = YOLO("yolov8n.pt")
    m.train(data=str(y), epochs=30, imgsz=640, batch=16, workers=2, project=str(W / "yolo"), name="thermal",
            exist_ok=True, seed=0, deterministic=True, plots=False)

def val():
    from ultralytics import YOLO
    best = W / "yolo" / "thermal" / "weights" / "best.pt"
    m = YOLO(str(best)); res = {}
    dirs = [W / "val", W / "test_clean"] + sorted(d for d in W.glob("test_*") if d.is_dir() and d.name != "test_clean")
    for d in dirs:
        r = m.val(data=str(yaml_for(d)), imgsz=640, batch=16, workers=0, plots=False, verbose=False)
        res[d.name] = dict(map50=float(r.box.map50), map=float(r.box.map),
                           per_class={n: float(r.box.maps[i]) for n, i in CLASSES.items()})
        print(f"  {d.name:<36} mAP50 {r.box.map50:.3f}  mAP50-95 {r.box.map:.3f}", flush=True)
    json.dump(res, open(W / "results.json", "w"), indent=1)
    L = ["DETECTION (YOLOv8n trained on clean FLIR thermal train) on FLIR video_thermal_test, every "
         f"{STRIDE}th frame; mAP50-95 (mAP50); delta vs the noisy input"]
    for nk in NOISES:
        base = res.get(f"test_{nk}")
        if not base:
            continue
        L.append(f"\n  noise {nk}: clean {res['test_clean']['map']:.3f} ({res['test_clean']['map50']:.3f})   "
                 f"noisy {base['map']:.3f} ({base['map50']:.3f})")
        for k, v in sorted(res.items()):
            if k.startswith(f"test_{nk}__"):
                L.append(f"    {k.split('__')[1]:<24} {v['map']:.3f} ({v['map50']:.3f})   d {v['map'] - base['map']:+.3f}"
                         f"   person {v['per_class']['person'] - base['per_class']['person']:+.3f}"
                         f"   car {v['per_class']['car'] - base['per_class']['car']:+.3f}")
    (W / "summary_det.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

def valvideo():
    """Per-video mAP50-95 (8 test videos) for every test set -> video-level paired statistics (internal review: CI).
    Each video is evaluated as its own val list (txt of image paths); deltas vs the noisy input per video; exact
    sign-flip over the 8 videos (2^8 = 256 patterns) for p and an inverted-test 95 % CI."""
    import itertools
    from ultralytics import YOLO
    m = YOLO(str(W / "yolo" / "thermal" / "weights" / "best.pt"))
    names = json.load(open(W / "test_names.json"))
    vids = sorted({n.split("-frame-")[0] for n in names})
    dirs = sorted(d for d in W.glob("test_*") if d.is_dir())
    res = {}
    for d in dirs:
        res[d.name] = {}
        for v in vids:
            lst = W / f"_list_{d.name}_{v}.txt"
            imgs = [str((d / "images" / f"{n}.png").resolve()) for n in names if n.startswith(v)]
            if not imgs or not Path(imgs[0]).exists():
                imgs = [str(p.resolve()) for p in sorted((d / "images").glob(f"{v}*"))]
            # ultralytics reads the list with the locale codec -> Hebrew absolute paths break; use ASCII paths relative to the list ("./")
            lst.write_text("\n".join("./" + Path(i).relative_to(W.resolve()).as_posix() for i in imgs), encoding="ascii")
            y = W / f"_yv_{d.name}_{v}.yaml"
            y.write_text(f"path: {W.as_posix()}\ntrain: train/images\nval: {lst.as_posix()}\nnames:\n" +
                         "".join(f"  {k2}: {k1}\n" for k1, k2 in CLASSES.items()), encoding="utf-8")
            r = m.val(data=str(y), imgsz=640, batch=16, workers=0, plots=False, verbose=False)
            res[d.name][v] = dict(map=float(r.box.map), map50=float(r.box.map50), n=len(imgs))
        print(d.name, {v[-6:]: round(x["map"], 3) for v, x in res[d.name].items()}, flush=True)
    json.dump(res, open(W / "results_by_video.json", "w"), indent=1)
    signs = np.array(list(itertools.product([-1, 1], repeat=len(vids))), float)
    def p_of(dd): return float(np.mean(np.abs((signs * dd).mean(1)) >= abs(dd.mean()) - 1e-12))
    def ci(dd):
        m_ = dd.mean(); grid = np.linspace(m_ - 3 * dd.std() - 0.05, m_ + 3 * dd.std() + 0.05, 601)
        ok = [g for g in grid if p_of(dd - g) > 0.05]; return (min(ok), max(ok)) if ok else (m_, m_)
    L = [f"DETECTION, video-level statistics ({len(vids)} videos, mAP50-95 per video, delta vs noisy input; exact sign-flip over videos, "
         "p and inverted-test 95% CI; NB: with 8 videos the smallest attainable two-sided p is 2/256 = 0.0078)"]
    for nk in NOISES:
        base = res.get(f"test_{nk}")
        if not base: continue
        L.append(f"\n  noise {nk}")
        for k in sorted(res):
            if not k.startswith(f"test_{nk}__"): continue
            dd = np.array([res[k][v]["map"] - base[v]["map"] for v in vids]); lo, hi = ci(dd)
            L.append(f"    {k.split('__')[1]:<24} {dd.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  p {p_of(dd):.4f}  videos improved {(dd > 0).sum()}/{len(vids)}")
    (W / "summary_det_video.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

def pix():
    """Known-answer check: PSNR / SSIM of every restored set against the clean frames (synthetic noise -> clean is truth)."""
    from eval_fold import ssim01
    names = json.load(open(W / "test_names.json")); L = ["PIXEL FIDELITY vs clean (synthetic noise): PSNR dB / SSIM, mean over frames"]
    clean = {n: imread_gray(next((W / "test_clean" / "images").glob(f"{n}.*"))).astype(np.float32) / 255 for n in names}
    for d in sorted(W.glob("test_*")):
        if not d.is_dir() or d.name == "test_clean": continue
        ps, ss = [], []
        for n in names:
            f = d / "images" / f"{n}.png"
            if not f.exists(): continue
            y = imread_gray(f).astype(np.float32) / 255; c = clean[n]
            ps.append(10 * np.log10(1 / max(np.mean((y - c) ** 2), 1e-12))); ss.append(ssim01(y, c))
        if ps: L.append(f"  {d.name:<44} PSNR {np.mean(ps):6.2f}  SSIM {np.mean(ss):.3f}  (n={len(ps)})")
    (W / "summary_pix.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L))

if __name__ == "__main__":
    {"prep": prep, "restore": restore, "train": train, "val": val, "pix": pix, "valvideo": valvideo}[sys.argv[1]]()
