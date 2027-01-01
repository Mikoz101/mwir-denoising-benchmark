#!/usr/bin/env python3
r"""
difiisr_x1_train.py -- DifIISR (CVPR 2025; one-step ResShift/SinSR student, latent VQ-f4) adapted to x1 and trained with
the SAME two-stage protocol as the other paper-2 models.  Initialisation = released DifIISR weights (an IR diffusion
prior; the only difference to Real-ESRGAN, which started from scratch -- reported in the paper).
  Stage 1 pretrain : DF2K+FLIR grey, Real-ESRGAN noise generator mode A or C, patch 256, batch 2, PT_ITERS iterations
  Stage 2 finetune : the 6 real 150K/180K pairs (Real-ESRGAN PairedIRDataset), patch 256, batch 2, FT_ITERS iterations
Objective: the deployed one-step path -- z_T = z_y + kappa*sqrt(eta_T)*eps, model(z_T, T, lq) -> z_0, MSE to the latent
of the clean target (SinSR "finetune_use_gt" regression of the student).
Run with the gen_env310 python, cwd = ..\gen_models\DifIISR :
  python difiisr_x1_train.py --stage pretrain --mode A      (resumable)
  python difiisr_x1_train.py --stage finetune --mode A
Then inference: difiisr_x1.py <in> <out> --ckpt <physgan>\diffusion_ir\difiisr_x1_A_finetune.pth
"""
import argparse, importlib.util, json, sys, time, random
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from omegaconf import OmegaConf
REPO = Path.cwd(); sys.path.insert(0, str(REPO))
PHYS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("resr", PHYS.parent / "realesrgan" / "pretrain_realesrgan_modes_fixed.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
from sampler import DifIISRSampler
PT_ITERS, FT_ITERS = 8000, 4000

class PretrainNP(R.PretrainDataset):
    @staticmethod
    def _load_gray(path):
        if path.lower().endswith(".npy"): return R.PretrainDataset._load_gray(path)
        import cv2; return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["pretrain", "finetune"])
    ap.add_argument("--mode", required=True, choices=["A", "C"]); ap.add_argument("--clean5", action="store_true", help="fine-tune on the 5 clean pairs (no IKEA): loso_runs/fold_ikea/train_pairs.json"); ap.add_argument("--patch", type=int, default=256)
    a = ap.parse_args(); random.seed(42); np.random.seed(42); torch.manual_seed(42); dev = torch.device("cuda")
    out = PHYS / "diffusion_ir"; out.mkdir(exist_ok=True)
    w = REPO / "weights"
    cfg = OmegaConf.load(REPO / "configs" / "DifIISR_test.yaml")
    cfg.model.ckpt_path = str(w / "DifIISR.pth"); cfg.autoencoder.ckpt_path = str(w / "autoencoder_vq_f4.pth")
    cfg.diffusion.params.sf = 1
    s = DifIISRSampler(cfg, sf=1, use_fp16=False, seed=42, ddim=True)
    model, ae, diff = s.model, s.autoencoder, s.base_diffusion
    if a.stage == "finetune":
        model.load_state_dict(torch.load(out / f"difiisr_x1_{a.mode}_pretrain.pth", map_location=dev))
    for p in model.parameters(): p.requires_grad = True
    model.train()
    fwd = model.forward
    def fwd_x1(x, timesteps, lq=None, **kw):
        if lq is not None and lq.shape[-2:] != x.shape[-2:]:
            lq = F.interpolate(lq.float(), size=x.shape[-2:], mode="area").to(lq.dtype)
        return fwd(x, timesteps, lq=lq, **kw)
    model.forward = fwd_x1
    TT = diff.num_timesteps - 1

    def batches(patch):
        if a.stage == "pretrain":
            ds = PretrainNP([str(PHYS / "flir_gray"), str(PHYS / "df2k_gray")], a.mode, patch_size=patch, augment=True, in_memory=True)
        else:
            if a.clean5:
                pd = json.load(open(PHYS / "loso_runs" / "fold_ikea" / "train_pairs.json", encoding="utf-8"))["pairs"]
                pairs = [[q["path_150k"], q["path_180k"], float(q["it_150k"]), float(q["it_180k"])] for q in pd]
            else:
                c = json.load(open(PHYS.parent / "realesrgan" / "realesrgan_config.json", encoding="utf-8"))
                pairs = [[p[0].replace("\\\\", "\\"), p[1].replace("\\\\", "\\")] + list(p[2:]) for p in c["pairs"]]
            print("fine-tune pairs:", len(pairs), flush=True)
            ds = R.PairedIRDataset(pairs, patch_size=patch, augment=True)
        while True:
            for b in torch.utils.data.DataLoader(ds, batch_size=2, shuffle=True, num_workers=0, drop_last=True):
                if a.stage == "pretrain":
                    clean = R.gpu_augment_batch(b.to(dev)); noisy = R.add_noise_batch_gpu(clean, a.mode, dev)
                else:
                    noisy, clean = b[0].to(dev), b[1].to(dev)
                yield noisy.repeat(1, 3, 1, 1) * 2 - 1, clean.repeat(1, 3, 1, 1) * 2 - 1

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5 if a.stage == "pretrain" else 1e-5, weight_decay=0)
    scaler = torch.cuda.amp.GradScaler(); n_it = PT_ITERS if a.stage == "pretrain" else FT_ITERS
    SUF = "_c5" if (a.clean5 and a.stage == "finetune") else ""
    ck = out / f"difiisr_x1_{a.mode}_{a.stage}{SUF}_ckpt.pth"; it0 = 0
    if ck.exists():
        c = torch.load(ck, map_location=dev); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); it0 = c["it"]
        print("resumed at", it0)
    patch = a.patch; gen = batches(patch); t0 = time.time(); L = []
    print(f"DifIISR-x1 {a.stage} mode {a.mode}: {sum(p.numel() for p in model.parameters()):,} params, patch {patch}, "
          f"{n_it} iterations", flush=True)
    it = it0
    while it < n_it:
        y, x = next(gen)
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                z_y = diff.encode_first_stage(y, ae, up_sample=True); z0 = diff.encode_first_stage(x, ae)
                zT = diff.prior_sample(z_y, torch.randn_like(z_y))
                t = torch.full((y.shape[0],), TT, device=dev, dtype=torch.long)
                pred = model(diff._scale_input(zT, t), t, lq=y)
            loss = F.mse_loss(pred.float(), z0.float())
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        except torch.cuda.OutOfMemoryError:
            if patch <= 128: raise
            torch.cuda.empty_cache(); patch //= 2; gen = batches(patch); print("OOM -> patch", patch, flush=True); continue
        it += 1; L.append(loss.item())
        if it % 200 == 0:
            print(f"  it {it}/{n_it}  loss {np.mean(L[-200:]):.5f}  {(time.time() - t0) / max(1, it - it0):.2f}s/it", flush=True)
        if it % 1000 == 0 or it == n_it:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), it=it), ck)
    torch.save(model.state_dict(), out / f"difiisr_x1_{a.mode}_{a.stage}{SUF}.pth"); print("saved", a.stage, SUF)

if __name__ == "__main__":
    main()
