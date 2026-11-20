"""
=============================================================================
  Fine-tune Pretrained Models on IR Data
  
  Takes pretrained weights from pretrain_df2k.py and fine-tunes on
  5 paired 150K/180K captures. Evaluates with unified Pareto metrics.
  
  For each model runs:
    - Pretrained eval (no fine-tune, zero-shot)
    - Fine-tuned L1
    - Fine-tuned L1 + VGG
  
  שימוש:
      python finetune_ir.py
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler
from pathlib import Path
from scipy.ndimage import median_filter
import time
import json
import random
import sys
import os
import threading
import queue

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from main_pipeline import load_bin_file, HEIGHT, WIDTH
from pretrain_df2k_optimized_full import build_model, NOISE_SIGMA, PrefetchLoader
from benchmark_all import FFDNet, IRPairDataset, extract_patches, display_to_01, fast_bpr

try:
    from train_wavelet import DC_OFFSET
except ImportError:
    DC_OFFSET = 758.0

try:
    from basicsr.archs.vgg_arch import VGGFeatureExtractor
    HAS_VGG = True
except ImportError:
    HAS_VGG = False

try:
    import pyiqa
    HAS_PYIQA = True
except ImportError:
    HAS_PYIQA = False


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     CONSTANTS                                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

FT_EPOCHS = 30
FT_LR = 5e-5       # Lower LR for fine-tuning (vs 2e-4 for pretrain)
FT_BATCH = 4
FT_PATIENCE = 15
PATCH_SIZE = 128


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     INFERENCE & EVALUATION                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def infer_model(model, image_dc_sub, device, is_ffdnet=False):
    """Run model inference with AMP. Input: DC-subtracted rate. Output: [0,1]."""
    vmin = float(np.percentile(image_dc_sub, 0.5))
    vmax = float(np.percentile(image_dc_sub, 99.5))
    vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
    img_01 = np.clip((image_dc_sub - vmin) / vr, 0, 1).astype(np.float32)
    
    t = torch.from_numpy(img_01).unsqueeze(0).unsqueeze(0).float().to(device)
    h, w = t.shape[2:]
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    
    device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    with autocast(device_type=device_type):
        out = model(t, sigma=NOISE_SIGMA) if is_ffdnet else model(t)
    
    if pad_h or pad_w:
        out = out[:, :, :h, :w]
    return np.clip(out.float().squeeze().cpu().numpy(), 0, 1)


def evaluate_on_pairs(model, eval_pairs, device, is_ffdnet=False,
                      niqe_m=None, brisque_m=None):
    """Evaluate model on all eval pairs. Returns mean metrics."""
    model.eval()
    all_psnr, all_niqe, all_brisque = [], [], []
    
    for ep in eval_pairs:
        output_01 = infer_model(model, ep['dc_sub'], device, is_ffdnet)
        
        # PSNR vs unified GT
        mse = np.mean((output_01 - ep['gt_01'])**2)
        psnr = 10 * np.log10(1.0 / mse) if mse > 1e-10 else 100
        all_psnr.append(psnr)
        
        # NR metrics
        if niqe_m is not None:
            try:
                t = torch.from_numpy(output_01).float().unsqueeze(0).unsqueeze(0)
                t = t.repeat(1, 3, 1, 1).to(device)
                all_niqe.append(niqe_m(t).item())
            except:
                all_niqe.append(float('nan'))
        
        if brisque_m is not None:
            try:
                t = torch.from_numpy(output_01).float().unsqueeze(0).unsqueeze(0)
                t = t.repeat(1, 3, 1, 1).to(device)
                all_brisque.append(brisque_m(t).item())
            except:
                all_brisque.append(float('nan'))
    
    return {
        'psnr': float(np.mean(all_psnr)),
        'niqe': float(np.nanmean(all_niqe)) if all_niqe else float('nan'),
        'brisque': float(np.nanmean(all_brisque)) if all_brisque else float('nan'),
    }


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     FINE-TUNING                                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def build_vgg(device):
    if not HAS_VGG:
        return None, None
    vgg = VGGFeatureExtractor(
        layer_name_list=['conv1_2', 'conv2_2', 'conv3_4', 'conv4_4'],
        vgg_type='vgg19', use_input_norm=True
    ).to(device).eval()
    for p in vgg.parameters():
        p.requires_grad = False
    weights = {'conv1_2': 0.1, 'conv2_2': 0.1, 'conv3_4': 1.0, 'conv4_4': 1.0}
    return vgg, weights


def finetune_model(model, train_loader, val_loader, device,
                   epochs=FT_EPOCHS, vgg=None, vgg_weights=None,
                   is_ffdnet=False):
    """Fine-tune with L1 + optional VGG. AMP + GPU loss accumulation."""
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=FT_LR, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=FT_LR * 0.01)
    scaler = GradScaler('cuda' if device.type == 'cuda' else 'cpu')
    device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    
    best_psnr = 0
    best_state = None
    patience = 0
    
    for epoch in range(1, epochs + 1):
        model.train()
        # GPU tensor accumulation — אפס .item() בלולאה
        loss_accum = torch.zeros(1, device=device)
        n = 0
        
        for noisy, clean in train_loader:
            noisy, clean = noisy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            
            with autocast(device_type=device_type):
                output = model(noisy, sigma=0.1) if is_ffdnet else model(noisy)
                loss = F.l1_loss(output, clean)
                
                if vgg is not None:
                    out_c = torch.clamp(output, 0, 1).repeat(1, 3, 1, 1)
                    tgt_c = clean.repeat(1, 3, 1, 1)
                    pf, tf = vgg(out_c), vgg(tgt_c)
                    vgg_l = sum(w * F.l1_loss(pf[k], tf[k]) for k, w in vgg_weights.items())
                    loss = loss + 0.05 * vgg_l
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            
            loss_accum += loss.detach()
            n += 1
        
        scheduler.step()
        avg_loss = loss_accum.item() / max(n, 1)  # sync יחיד לסוף epoch
        
        # Validate
        model.eval()
        val_psnr = 0
        val_n = 0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
                with autocast(device_type=device_type):
                    out = model(noisy, sigma=0.1) if is_ffdnet else model(noisy)
                for b in range(out.shape[0]):
                    mse = torch.mean((out[b] - clean[b])**2).item()
                    if mse > 1e-10:
                        val_psnr += 10 * np.log10(1.0 / mse)
                    val_n += 1
        
        avg_psnr = val_psnr / max(val_n, 1)
        
        improved = ""
        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
            improved = " *"
        else:
            patience += 1
        
        if epoch <= 3 or epoch % 10 == 0 or improved or epoch == epochs:
            print(f"        E{epoch:>2}/{epochs} loss:{avg_loss:.4f} "
                  f"val:{avg_psnr:.2f}dB{improved}")
        
        if patience >= FT_PATIENCE:
            print(f"        Early stop")
            break
    
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return best_psnr


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

FAILED = []


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune pretrained models on IR")
    parser.add_argument('--pretrained', type=str, default=None,
                        help='Path to pretrained weights dir (e.g. pretrained_df2k or pretrained_flir)')
    parser.add_argument('--epochs', type=int, default=FT_EPOCHS)
    parser.add_argument('--batch', type=int, default=FT_BATCH,
                        help=f'Batch size (default: {FT_BATCH}). Use 2-4 for swinir_large)')
    parser.add_argument('--model', type=str, default=None,
                        help='Filter models by name (partial match). e.g. swinir, dncnn, rrdbnet')
    parser.add_argument('--mean-target', action='store_true',
                        help='use the temporal mean of the 150K stack as the target (diagnostic; default: a random single 150K frame)')
    parser.add_argument('--seed', type=int, default=None, help='seed for random/numpy/torch (16/11: fine-tuning variance)')
    parser.add_argument('--suffix', type=str, default='', help='appended to the saved checkpoint names (e.g. _s1)')
    parser.add_argument('--l1-only', action='store_true', help='skip the L1+VGG run')
    parser.add_argument('--front', choices=['bpr5', 'median3'], default='bpr5',
                        help='input front end of the 180K frames: outlier-only BPR (default, as in the paper) or full 3x3 median')
    args = parser.parse_args()
    if args.seed is not None:
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        print(f"  seed {args.seed}")
    if args.front == 'median3':
        import benchmark_all as _BA, reference_diagnostics as _RD
        _BA.fast_bpr = _RD.fast_bpr                      # extract_patches looks the name up in benchmark_all
        globals()['fast_bpr'] = _RD.fast_bpr             # evaluation pairs inside this script
        print("  front end: full 3x3 median (reference_diagnostics.fast_bpr)")
    
    print("=" * 75)
    print("  Fine-tune Pretrained Models on IR Data")
    print("=" * 75)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    
    # ── Find pretrained directories ──
    if args.pretrained:
        pt_dirs = [Path(args.pretrained)]
    else:
        # Auto-detect all pretrained_* directories
        pt_dirs = sorted(Path(".").glob("pretrained_*"))
        if not pt_dirs:
            print("  ⚠ No pretrained_* directories found. Run pretrain_df2k.py first.")
            return
    
    # Collect all pretrained models from all directories
    all_pretrained = []  # (model_name, pt_path, domain_tag)
    for pt_dir in pt_dirs:
        if not pt_dir.is_dir():
            continue
        tag = pt_dir.name.replace("pretrained_", "")
        available = sorted(pt_dir.glob("best_*.pth"))
        for p in available:
            model_name = p.stem.replace("best_", "")
            all_pretrained.append((model_name, p, tag))
    
    if not all_pretrained:
        print("  ⚠ No pretrained weights found")
        return
    
    # ── Filter by --model (partial match) ──
    if args.model:
        if args.model.startswith('='):                  # 16/11: '=name' selects exactly one architecture
            filtered = [(n, p, t) for n, p, t in all_pretrained if n.lower() == args.model[1:].lower()]
        else:
            filtered = [(n, p, t) for n, p, t in all_pretrained
                        if args.model.lower() in n.lower()]
        if not filtered:
            print(f"  ⚠ No models matching '{args.model}'. Available:")
            for name, _, tag in all_pretrained:
                print(f"    [{tag}] {name}")
            return
        all_pretrained = filtered
        print(f"\n  Filter: '{args.model}' → {len(all_pretrained)} model(s)")
    
    print(f"\n  {len(all_pretrained)} pretrained models from {len(pt_dirs)} domains:")
    for name, path, tag in all_pretrained:
        print(f"    [{tag}] {name}")
    
    FT_EPOCHS_RUN = args.epochs
    
    # ── Load IR data ──
    config_path = Path("wavelet_config.json")
    if not config_path.exists():
        print("  ⚠ wavelet_config.json not found!")
        return
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pair_configs = cfg.get("pairs", [])
    print(f"\n  {len(pair_configs)} IR pairs: {', '.join(p['name'] for p in pair_configs)}")
    
    # ── Load eval pairs ──
    print("\n  Loading evaluation data...")
    eval_pairs = []
    for pc in pair_configs:
        f180 = load_bin_file(pc["path_180k"], HEIGHT, WIDTH, num_frames=999)
        r180 = f180 / pc["it_180k"]
        f150 = load_bin_file(pc["path_150k"], HEIGHT, WIDTH, num_frames=999)
        r150 = f150 / pc["it_150k"]
        single = fast_bpr(r180[0])
        eval_pairs.append({
            "name": pc["name"],
            "dc_sub": single - DC_OFFSET,
            "gt_01": display_to_01(np.mean(r150, axis=0)),
        })
        print(f"    ✓ {pc['name']}")
    
    # ── Load training patches ──
    print("\n  Extracting IR training patches...")
    all_noisy, all_clean = [], []
    for pc in pair_configs:
        f180 = load_bin_file(pc["path_180k"], HEIGHT, WIDTH, num_frames=999)
        r180 = f180 / pc["it_180k"]
        f150 = load_bin_file(pc["path_150k"], HEIGHT, WIDTH, num_frames=999)
        r150 = f150 / pc["it_150k"]
        n, c = extract_patches(r180, (r150.mean(axis=0, keepdims=True) if args.mean_target else r150), pairs_per_seq=300)
        all_noisy.extend(n)
        all_clean.extend(c)
    
    combined = list(zip(all_noisy, all_clean))
    random.shuffle(combined)
    all_noisy, all_clean = zip(*combined)
    all_noisy, all_clean = list(all_noisy), list(all_clean)
    
    n_val = max(int(len(all_noisy) * 0.1), 50)
    n_train = len(all_noisy) - n_val
    
    train_ds = IRPairDataset(all_noisy[:n_train], all_clean[:n_train])
    val_ds = IRPairDataset(all_noisy[n_train:], all_clean[n_train:], augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=0, pin_memory=False)
    # PrefetchLoader — מעביר batch לGPU ב-thread רקע
    train_loader = PrefetchLoader(train_loader, device=device, queue_size=3)
    
    print(f"  IR patches: {n_train} train, {n_val} val (batch={args.batch})")
    
    # ── NR metrics ──
    niqe_m, brisque_m = None, None
    if HAS_PYIQA:
        niqe_m = pyiqa.create_metric('niqe', device=device)
        brisque_m = pyiqa.create_metric('brisque', device=device)
        print("  ✓ NIQE + BRISQUE")
    
    # ── VGG (shared) ──
    vgg, vgg_w = build_vgg(device)
    if args.l1_only:
        vgg = None
    if vgg:
        print("  ✓ VGG19")
    
    # ── Run all models ──
    save_dir = Path("finetune_output")
    save_dir.mkdir(exist_ok=True)
    
    all_results = []
    t_total = time.time()
    
    for model_idx, (model_name, pt_path, domain_tag) in enumerate(all_pretrained):
        print(f"\n{'='*75}")
        print(f"  [{model_idx+1}/{len(all_pretrained)}] {model_name} (pretrained on {domain_tag})")
        print(f"{'='*75}")
        
        is_ffdnet = 'ffdnet' in model_name
        
        # ── Mode A: Pretrained zero-shot ──
        print(f"\n    Mode A: Pretrained (zero-shot on IR)")
        try:
            model, n_params = build_model(model_name, device)
            data = torch.load(pt_path, map_location=device, weights_only=False)
            model.load_state_dict(data['model_state_dict'])
            model.eval()
            
            metrics_a = evaluate_on_pairs(model, eval_pairs, device, is_ffdnet, niqe_m, brisque_m)
            print(f"      PSNR={metrics_a['psnr']:.2f} NIQE={metrics_a['niqe']:.2f} "
                  f"BRISQ={metrics_a['brisque']:.1f}")
            
            all_results.append({
                'name': f"{model_name}_{domain_tag}_pretrained",
                'mode': 'pretrained', 'arch': model_name, 'domain': domain_tag,
                **metrics_a,
            })
        except Exception as e:
            FAILED.append(str(e)[:200])
            print(f"      ⚠ {e}")
            metrics_a = {'psnr': 0, 'niqe': 99, 'brisque': 99}
        
        # ── Mode B: Fine-tuned L1 ──
        print(f"\n    Mode B: Fine-tuned (L1 only)")
        try:
            model, _ = build_model(model_name, device)
            data = torch.load(pt_path, map_location=device, weights_only=False)
            model.load_state_dict(data['model_state_dict'])
            
            ft_psnr = finetune_model(model, train_loader, val_loader, device,
                                     epochs=FT_EPOCHS_RUN, is_ffdnet=is_ffdnet)
            metrics_b = evaluate_on_pairs(model, eval_pairs, device, is_ffdnet, niqe_m, brisque_m)
            print(f"      PSNR={metrics_b['psnr']:.2f} NIQE={metrics_b['niqe']:.2f} "
                  f"BRISQ={metrics_b['brisque']:.1f}")
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'arch': model_name, 'mode': 'finetune_L1',
                'domain': domain_tag, 'val_psnr': ft_psnr,
            }, save_dir / f"ft_L1_{model_name}_{domain_tag}{args.suffix}.pth")
            
            all_results.append({
                'name': f"{model_name}_{domain_tag}_ft_L1",
                'mode': 'finetune_L1', 'arch': model_name, 'domain': domain_tag,
                **metrics_b,
            })
            
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        except Exception as e:
            FAILED.append(str(e)[:200])
            print(f"      ⚠ {e}")
            metrics_b = {'psnr': 0, 'niqe': 99, 'brisque': 99}
        
        # ── Mode C: Fine-tuned L1 + VGG ──
        if vgg is not None:
            print(f"\n    Mode C: Fine-tuned (L1 + VGG)")
            try:
                model, _ = build_model(model_name, device)
                data = torch.load(pt_path, map_location=device, weights_only=False)
                model.load_state_dict(data['model_state_dict'])
                
                ft_psnr = finetune_model(model, train_loader, val_loader, device,
                                         epochs=FT_EPOCHS_RUN,
                                         vgg=vgg, vgg_weights=vgg_w, is_ffdnet=is_ffdnet)
                metrics_c = evaluate_on_pairs(model, eval_pairs, device, is_ffdnet, niqe_m, brisque_m)
                print(f"      PSNR={metrics_c['psnr']:.2f} NIQE={metrics_c['niqe']:.2f} "
                      f"BRISQ={metrics_c['brisque']:.1f}")
                
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'arch': model_name, 'mode': 'finetune_L1+VGG',
                    'domain': domain_tag, 'val_psnr': ft_psnr,
                }, save_dir / f"ft_VGG_{model_name}_{domain_tag}{args.suffix}.pth")
                
                all_results.append({
                    'name': f"{model_name}_{domain_tag}_ft_VGG",
                    'mode': 'finetune_L1+VGG', 'arch': model_name, 'domain': domain_tag,
                    **metrics_c,
                })
                
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
            except Exception as e:
                FAILED.append(str(e)[:200])
                print(f"      ⚠ {e}")
        
        total_min = (time.time() - t_total) / 60
        print(f"\n    Delta (pretrained → ft_L1): "
              f"PSNR {metrics_b['psnr']-metrics_a['psnr']:+.2f} dB")
        print(f"    [{total_min:.0f} min elapsed]")
    
    # ── Combined perceptual score ──
    niqe_vals = [r['niqe'] for r in all_results if not np.isnan(r['niqe'])]
    brisq_vals = [r['brisque'] for r in all_results if not np.isnan(r['brisque'])]
    if niqe_vals and brisq_vals:
        nmin, nmax = min(niqe_vals), max(niqe_vals)
        bmin, bmax = min(brisq_vals), max(brisq_vals)
        nr = nmax - nmin if (nmax - nmin) > 1e-6 else 1.0
        br = bmax - bmin if (bmax - bmin) > 1e-6 else 1.0
        for r in all_results:
            nn = (r['niqe'] - nmin) / nr if not np.isnan(r['niqe']) else 1.0
            bn = (r['brisque'] - bmin) / br if not np.isnan(r['brisque']) else 1.0
            r['perceptual'] = (nn + bn) / 2
    
    # ── Final table ──
    total_h = (time.time() - t_total) / 3600
    print(f"\n{'='*90}")
    print(f"  COMPLETE — {total_h:.1f} hours | {len(all_results)} evaluations")
    print(f"{'='*90}")
    print(f"  {'#':<3} {'Method':<35} {'Domain':<6} {'Mode':<12} {'PSNR':>6} {'NIQE↓':>6} {'BQ↓':>6} {'Perc↓':>6}")
    print(f"  {'─'*85}")
    for i, r in enumerate(sorted(all_results, key=lambda x: x.get('perceptual', 1))):
        print(f"  {i+1:<3} {r['name']:<35} {r.get('domain','?'):<6} {r['mode']:<12} {r['psnr']:>6.1f} "
              f"{r['niqe']:>6.2f} {r['brisque']:>6.1f} {r.get('perceptual',1):>6.3f}")
    
    # Save
    res_name = f"finetune_results{args.suffix}_{args.front}_{Path(args.pretrained).name if args.pretrained else 'all'}.json"
    with open(save_dir / res_name, "w", encoding="utf-8") as f:
        json.dump({
            'results': all_results,
            'n_pairs': len(eval_pairs),
            'ft_epochs': FT_EPOCHS_RUN,
            'note': 'Unified PSNR vs display_to_01(mean 150K)',
        }, f, indent=2, ensure_ascii=False, default=float)
    
    print(f"\n  Saved: {save_dir / res_name}")
    if FAILED:
        print("  FINE-TUNING FAILURES:", FAILED)
        sys.exit(1)
    print("Done!")


if __name__ == "__main__":
    main()
