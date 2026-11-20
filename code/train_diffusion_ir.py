#!/usr/bin/env python3
r"""
train_diffusion_ir.py -- "DiffIR-S": a small conditional diffusion denoiser trained with EXACTLY the protocol of the
other paper-2 models (same data, same synthetic noise, same paired fine-tuning set, same epochs/batch as Real-ESRGAN):
  Stage 1  pretrain : DF2K+FLIR grey (physgan/df2k_gray, flir_gray), on-the-fly noise mode A or C (the Real-ESRGAN
                      generator's GPU noise function), patch 64, batch 8, 50 epochs
  Stage 2  finetune : the 6 real 150K/180K pairs of realesrgan_config.json (PairedIRDataset of the Real-ESRGAN script),
                      patch 64, batch 4, 30 epochs
Diffusion: residual-shifting formulation (ResShift; Yue et al., NeurIPS 2023 -- the basis of DifIISR), pixel space,
x0-prediction, T=15, exponential eta schedule (power 0.3, sqrt(eta_1)=0.04, eta_T=0.99), kappa=1.
  x_t = x0 + eta_t (y - x0) + kappa sqrt(eta_t) eps ;  sampling starts at y + kappa sqrt(eta_T) eps (fixed seed)
Network: small time-conditioned U-Net (~2.5M parameters), input = [x_t, y].
  python train_diffusion_ir.py --stage pretrain --mode A
  python train_diffusion_ir.py --stage finetune --mode A
  python train_diffusion_ir.py --stage infer   --mode A --which pretrain|finetune [--samples 8 --subset unc]
Resumable (checkpoint every epoch).  Outputs: physgan/diffusion_ir/<mode>/ ; ..\gen_models\out\diffirS_<mode>_<which>\
"""
import argparse, importlib.util, json, math, os, sys, time, random
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
PHYS = Path(__file__).resolve().parent
GEN = PHYS.parent / "gen_models"
spec = importlib.util.spec_from_file_location("resr", PHYS.parent / "realesrgan" / "pretrain_realesrgan_modes_fixed.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)

# ---------------------------------------------------------------- diffusion schedule (ResShift, exponential)
T, KAPPA = 15, 1.0
def eta_schedule(T=T, eta1=0.04 ** 2, etaT=0.99, power=0.3):
    b0 = math.exp(1.0 / (2 * (T - 1)) * math.log(etaT / eta1))
    beta = np.power(np.linspace(0, 1, T), power) * (T - 1)
    sqrt_eta = np.power(b0, beta) * math.sqrt(eta1)
    return torch.tensor(sqrt_eta ** 2, dtype=torch.float32)
ETA = eta_schedule()

def scale_in(x, t):                                    # ResShift pixel-space input normalisation
    return x / (torch.sqrt(ETA.to(x.device)[t]).view(-1, 1, 1, 1) * KAPPA * 3 + 1)

# ---------------------------------------------------------------- network
def temb(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)

class RB(nn.Module):
    def __init__(s, ci, co, td):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(8, ci), nn.Conv2d(ci, co, 3, padding=1)
        s.t = nn.Linear(td, co); s.n2, s.c2 = nn.GroupNorm(8, co), nn.Conv2d(co, co, 3, padding=1)
        s.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
    def forward(s, x, e):
        h = s.c1(F.silu(s.n1(x))) + s.t(e)[:, :, None, None]
        return s.sk(x) + s.c2(F.silu(s.n2(h)))

class DiffUNet(nn.Module):
    def __init__(s, ch=(32, 64, 128), td=128):
        super().__init__()
        s.td = td; s.emb = nn.Sequential(nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        s.inp = nn.Conv2d(2, ch[0], 3, padding=1)
        s.down = nn.ModuleList(); s.pool = nn.ModuleList(); c = ch[0]
        for i, co in enumerate(ch):
            s.down.append(nn.ModuleList([RB(c, co, td), RB(co, co, td)])); c = co
            s.pool.append(nn.Conv2d(co, co, 3, stride=2, padding=1) if i < len(ch) - 1 else nn.Identity())
        s.mid = nn.ModuleList([RB(c, c, td), RB(c, c, td)])
        s.up = nn.ModuleList(); s.ups = nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            s.up.append(nn.ModuleList([RB(c + co, co, td), RB(co, co, td)])); c = co
            s.ups.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
        s.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
    def forward(s, xt, y, t):
        e = s.emb(temb(t, s.td)); h = s.inp(torch.cat([xt, y], 1)); skips = []
        for blk, p in zip(s.down, s.pool):
            h = blk[1](blk[0](h, e), e); skips.append(h); h = p(h)
        for b in s.mid: h = b(h, e)
        for blk, u in zip(s.up, s.ups):
            sk = skips.pop()
            if h.shape[-2:] != sk.shape[-2:]: h = F.interpolate(h, size=sk.shape[-2:], mode="nearest")
            h = blk[1](blk[0](torch.cat([h, sk], 1), e), e); h = u(h)
        return s.out(h)

def loss_fn(net, x0, y, regress=False):                 # x0, y in [-1, 1]
    if regress:                                         # diagnostic: same U-Net as a plain L1 regressor
        return F.l1_loss(net(y, y, torch.zeros((x0.shape[0],), device=x0.device, dtype=torch.long)), x0)
    t = torch.randint(0, T, (x0.shape[0],), device=x0.device); eta = ETA.to(x0.device)[t].view(-1, 1, 1, 1)
    xt = x0 + eta * (y - x0) + KAPPA * eta.sqrt() * torch.randn_like(x0)
    return F.mse_loss(net(scale_in(xt, t), y, t), x0)

@torch.no_grad()
def sample(net, y, gen, sampler="stoch"):              # y [-1,1] (B,1,H,W); returns x0 estimate in [-1,1]
    eta = ETA.to(y.device)
    if sampler == "reg":
        return net(y, y, torch.zeros((y.shape[0],), device=y.device, dtype=torch.long)).clamp(-1, 1)
    nz = (lambda: torch.randn(y.shape, generator=gen, device=y.device)) if sampler == "stoch" else (lambda: torch.zeros_like(y))
    x = y + KAPPA * eta[-1].sqrt() * nz()
    if sampler == "onestep":
        return net(scale_in(x, torch.full((y.shape[0],), T - 1, device=y.device, dtype=torch.long)), y,
                   torch.full((y.shape[0],), T - 1, device=y.device, dtype=torch.long)).clamp(-1, 1)
    for i in reversed(range(T)):
        t = torch.full((y.shape[0],), i, device=y.device, dtype=torch.long)
        x0 = net(scale_in(x, t), y, t).clamp(-1, 1)
        if i == 0: return x0
        a = eta[i] - eta[i - 1]
        mean = eta[i - 1] / eta[i] * x + a / eta[i] * x0
        x = mean + KAPPA * torch.sqrt(eta[i - 1] / eta[i] * a) * nz()

# ---------------------------------------------------------------- training loops (Real-ESRGAN data + schedule)
class PretrainNP(R.PretrainDataset):                    # unicode-safe loader for any non-npy file
    @staticmethod
    def _load_gray(path):
        if path.lower().endswith(".npy"): return R.PretrainDataset._load_gray(path)
        import cv2
        im = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE); return im

class MeanTargetPaired(R.PairedIRDataset):            # diagnostic: target = temporal mean of the 150K stack
    def __init__(s, *a, **k):
        super().__init__(*a, **k); i = 0; new = []
        for lab in s.labels:
            n = lab[2]; m = np.mean(np.stack([s.data[j][0] for j in range(i, i + n)]), 0).astype(np.float32)
            new += [(m, s.data[j][1]) for j in range(i, i + n)]; i += n
        assert i == len(s.data); s.data = new; print(f"   mean-target: {len(s.labels)} pairs, {i} frames")

def run(stage, mode, out, dev, regress=False, target="frame", init_dir=None, clean5=False):
    out.mkdir(parents=True, exist_ok=True)
    net = DiffUNet().to(dev)
    if stage == "pretrain":
        data = [str(PHYS / "flir_gray"), str(PHYS / "df2k_gray")]
        ds = PretrainNP(data, mode, patch_size=R.PATCH_SIZE, augment=True, in_memory=True); bs, epochs, lr = 8, 50, 2e-4
    else:
        if clean5:
            pd = json.load(open(PHYS / "loso_runs" / "fold_ikea" / "train_pairs.json", encoding="utf-8"))["pairs"]
            pairs = [[q["path_150k"], q["path_180k"], float(q["it_150k"]), float(q["it_180k"])] for q in pd]
        else:
            cfg = json.load(open(PHYS.parent / "realesrgan" / "realesrgan_config.json", encoding="utf-8"))
            pairs = [[p[0].replace("\\\\", "\\"), p[1].replace("\\\\", "\\")] + list(p[2:]) for p in cfg["pairs"]]
        print("fine-tune pairs:", len(pairs), flush=True)
        DS = MeanTargetPaired if target == "mean" else R.PairedIRDataset
        ds = DS(pairs, patch_size=R.PATCH_SIZE, augment=True); bs, epochs, lr = 4, 30, 1e-4
        pt = torch.load((init_dir or out) / "pretrain.pth", map_location=dev); net.load_state_dict(pt["model"])
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.99))
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.5); scaler = torch.cuda.amp.GradScaler()
    ck, ep0 = out / f"{stage}_ckpt.pth", 1
    if ck.exists():
        c = torch.load(ck, map_location=dev); net.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        sch.load_state_dict(c["sch"]); ep0 = c["epoch"] + 1; print("resumed at epoch", ep0)
    print(f"DiffIR-S {stage} mode {mode}: {sum(p.numel() for p in net.parameters()):,} params, {len(ds)} samples/epoch, "
          f"batch {bs}, {epochs} epochs", flush=True)
    for ep in range(ep0, epochs + 1):
        net.train(); t0 = time.time(); L = []
        for b in dl:
            if stage == "pretrain":
                clean = R.gpu_augment_batch(b.to(dev)); noisy = R.add_noise_batch_gpu(clean, mode, dev)
            else:
                noisy, clean = b[0].to(dev), b[1].to(dev)
            with torch.autocast("cuda", dtype=torch.float16):
                l = loss_fn(net, clean * 2 - 1, noisy * 2 - 1, regress)
            opt.zero_grad(set_to_none=True); scaler.scale(l).backward(); scaler.step(opt); scaler.update(); L.append(l.item())
        sch.step()
        print(f"  epoch {ep}/{epochs}  loss {np.mean(L):.5f}  {time.time() - t0:.0f}s", flush=True)
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), epoch=ep), ck)
    torch.save(dict(model=net.state_dict(), mode=mode, stage=stage, T=T, kappa=KAPPA), out / f"{stage}.pth")

def infer(mode, which, out, dev, samples=1, subset="all", sampler="stoch", tag=""):
    import cv2
    net = DiffUNet().to(dev); net.load_state_dict(torch.load(out / f"{which}.pth", map_location=dev)["model"]); net.eval()
    names = json.load(open(GEN / "inputs" / "unc_list.json")) if subset == "unc" else [p.stem for p in sorted((GEN / "ref").glob("*.npz"))]
    od = GEN / "out" / f"diffirS_{mode}{tag}_{which}{'' if sampler == 'stoch' else '_' + sampler}{'_unc' if subset == 'unc' else ''}"; od.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=dev); t0 = time.time()
    for n in names:
        x = np.load(GEN / "ref" / f"{n}.npz")["x"].astype(np.float32)
        H, W = x.shape; ph, pw = (-H) % 8, (-W) % 8
        y = F.pad(torch.from_numpy(x)[None, None].to(dev) * 2 - 1, (0, pw, 0, ph), mode="reflect")
        for k in range(samples):
            gen.manual_seed(1000 + k)
            with torch.autocast("cuda", dtype=torch.float16):
                o = sample(net, y, gen, sampler)
            o = ((o.float()[0, 0, :H, :W] + 1) / 2).clamp(0, 1).cpu().numpy()
            ok, buf = cv2.imencode(".png", (o * 65535 + 0.5).astype(np.uint16))
            buf.tofile(str(od / (f"{n}_{k}.png" if samples > 1 else f"{n}.png")))
    print(f"inference {which}: {len(names)} frames x {samples} samples, {(time.time() - t0) / len(names) / samples:.2f} s/frame -> {od}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["pretrain", "finetune", "infer"])
    ap.add_argument("--mode", required=True, choices=["A", "C"]); ap.add_argument("--which", default="finetune")
    ap.add_argument("--samples", type=int, default=1); ap.add_argument("--subset", default="all")
    ap.add_argument("--sampler", default="stoch", choices=["stoch", "det", "onestep", "reg"])
    ap.add_argument("--regress", action="store_true"); ap.add_argument("--clean5", action="store_true"); ap.add_argument("--target", default="frame", choices=["frame", "mean"])
    a = ap.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    dev = torch.device("cuda"); tag = ("_reg" if a.regress else "") + ("_meanT" if a.target == "mean" else "") + ("_c5" if a.clean5 else "")
    base = PHYS / "diffusion_ir" / a.mode; out = PHYS / "diffusion_ir" / (a.mode + tag) if tag else base
    if a.regress and a.sampler == "stoch": a.sampler = "reg"
    if a.stage == "infer": infer(a.mode, a.which, out, dev, a.samples, a.subset, a.sampler, tag)
    else: run(a.stage, a.mode, out, dev, a.regress, a.target, init_dir=base if ((a.target == "mean" or a.clean5) and not a.regress) else None, clean5=a.clean5)
