"""finetune_esrgan_aligned.py -- ESRGAN fine-tuning with the SAME data protocol as finetune_ir.py (Michael, 14/11):
benchmark_all.extract_patches (BPR5 on every 180K frame, DC removal, single random 150K frame as target,
independent per-patch normalisation, 300 patches per pair) and benchmark_all.IRPairDataset (flip/rot augmentation
for training, none for validation). Only the adversarial training loop of finetune_esrgan_ir_modes.py is kept.
Pairs: wavelet_config.json (5 clean pairs, no IKEA). Output: finetune_esrgan_aligned_<mode>_<model>/
Usage: python finetune_esrgan_aligned.py --pretrained pretrained_esrgan_df2k+flir_noiseA --model rrdbnet --tag A"""
"""
=============================================================================
  ESRGAN Fine-tuning on IR — OPTIMIZED
  
  Fine-tunes pretrained ESRGAN on thermal IR paired data.
  
  Optimizations (same as finetune_ir_optimized.py):
  ✓ AMP (Mixed Precision) - 2x speedup
  ✓ Validate every 5 epochs (not every epoch)
  ✓ Aggressive early stopping (patience=8)
  ✓ In-memory patch caching
  ✓ Resume support
  ✓ GPU monitoring
  
  Full GAN training:
  ✓ Loads pretrained Generator + Discriminator
  ✓ Continues adversarial training on IR pairs
  
  Expected: ~1-2 hours for 30 epochs (vs 3-4h without optimizations)
  
  שימוש:
      python finetune_esrgan_ir_optimized.py --pretrained pretrained_esrgan_df2k+flir --epochs 30
      python finetune_esrgan_ir_optimized.py --resume --epochs 50
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler
from pathlib import Path
from scipy.ndimage import median_filter
import time
import json
import random
import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from main_pipeline import load_bin_file, HEIGHT, WIDTH
from benchmark_all import fast_bpr, extract_patches, IRPairDataset

try:
    from train_wavelet import DC_OFFSET
except ImportError:
    DC_OFFSET = 758.0

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.archs.vgg_arch import VGGFeatureExtractor
    HAS_BASICSR = True
except ImportError:
    HAS_BASICSR = False

try:
    import pyiqa
    HAS_PYIQA = True
except ImportError:
    HAS_PYIQA = False


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  OPTIMIZED CONSTANTS                                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

FT_EPOCHS = 30
LR_G = 1e-4            # Same as pretrain (not lower)
LR_D = 1e-5            # Very low for stability (updated from pretrain findings)
FT_BATCH = 12          # Increased from 8 (more GPU utilization)
FT_PATIENCE = 8        # Aggressive early stopping
PATCH_SIZE = 128
VAL_EVERY = 2          # Validate every 2 epochs (faster)

# Loss weights (tuned from pretrain experiments)
LAMBDA_PIXEL = 1.0
LAMBDA_PERCEPTUAL = 0.05   # Lower weight, VGG is standardized now
LAMBDA_ADV = 0.005         # ESRGAN paper value


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  GPU MONITORING                                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def get_gpu_status():
    """Get compact GPU status string."""
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0:
            util, mem_used, mem_total, temp = result.stdout.strip().split(',')
            return f"GPU:{util.strip()}% VRAM:{mem_used.strip()}/{mem_total.strip()}MB {temp.strip()}°C"
    except:
        pass
    return ""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  VGG DISCRIMINATOR (Same as pretrain)                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  DISCRIMINATOR ARCHITECTURES                            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class SmallDiscriminator(nn.Module):
    """
    Tiny discriminator to match rrdbnet_small generator.
    Target: ~500K params (half of generator's 1.1M).
    
    Uses Global Average Pooling instead of massive linear layers.
    """
    def __init__(self, in_channels=1, num_feat=32):
        super().__init__()
        
        # Block 0: 128→64
        self.conv0_0 = nn.Conv2d(in_channels, num_feat, 3, 1, 1)
        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)
        
        # Block 1: 64→32
        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)
        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)
        
        # Block 2: 32→16
        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)
        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)
        
        # Global pooling + small classifier
        self.linear = nn.Linear(num_feat * 4, 1)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
    
    def forward(self, x):
        x = self.lrelu(self.conv0_0(x))
        x = self.lrelu(self.bn0_1(self.conv0_1(x)))
        x = self.lrelu(self.bn1_0(self.conv1_0(x)))
        x = self.lrelu(self.bn1_1(self.conv1_1(x)))
        x = self.lrelu(self.bn2_0(self.conv2_0(x)))
        x = self.lrelu(self.bn2_1(self.conv2_1(x)))
        
        # Global Average Pooling: [B, C, H, W] → [B, C, 1, 1]
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)  # [B, C]
        x = self.linear(x)          # [B, 1]
        return x


class VGGStyleDiscriminator(nn.Module):
    """VGG-style discriminator for ESRGAN."""
    
    def __init__(self, in_channels=1, num_feat=64):
        super().__init__()
        
        self.conv0_0 = nn.Conv2d(in_channels, num_feat, 3, 1, 1)
        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)
        
        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)
        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)
        
        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)
        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)
        
        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)
        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)
        
        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)
        
        self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)
        self.linear2 = nn.Linear(100, 1)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
    
    def forward(self, x):
        x = self.lrelu(self.conv0_0(x))
        x = self.lrelu(self.bn0_1(self.conv0_1(x)))
        x = self.lrelu(self.bn1_0(self.conv1_0(x)))
        x = self.lrelu(self.bn1_1(self.conv1_1(x)))
        x = self.lrelu(self.bn2_0(self.conv2_0(x)))
        x = self.lrelu(self.bn2_1(self.conv2_1(x)))
        x = self.lrelu(self.bn3_0(self.conv3_0(x)))
        x = self.lrelu(self.bn3_1(self.conv3_1(x)))
        x = self.lrelu(self.bn4_0(self.conv4_0(x)))
        x = self.lrelu(self.bn4_1(self.conv4_1(x)))
        x = x.view(x.size(0), -1)
        x = self.lrelu(self.linear1(x))
        x = self.linear2(x)
        return x


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  IR DATASET FUNCTIONS                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def display_to_01(img):
    """Convert IR image to [0,1] with percentile scaling."""
    vmin, vmax = np.percentile(img, [0.5, 99.5])
    vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
    return np.clip((img - vmin) / vr, 0, 1)


def extract_patches_gan(frames_180k, frames_150k, patch_size=PATCH_SIZE, pairs_per_seq=1000):
    """Extract paired patches for GAN training with GLOBAL normalization."""
    # First, compute GLOBAL statistics for entire sequence
    all_180_dc_sub = []
    for frame in frames_180k:
        all_180_dc_sub.append(frame - DC_OFFSET)
    all_180_dc_sub = np.array(all_180_dc_sub)
    
    mean_150 = np.mean(frames_150k, axis=0)
    
    # Global percentile for 180K
    vmin_180 = np.percentile(all_180_dc_sub, 0.5)
    vmax_180 = np.percentile(all_180_dc_sub, 99.5)
    vr_180 = vmax_180 - vmin_180 if (vmax_180 - vmin_180) > 1e-6 else 1.0
    
    # Global percentile for 150K
    vmin_150 = np.percentile(mean_150, 0.5)
    vmax_150 = np.percentile(mean_150, 99.5)
    vr_150 = vmax_150 - vmin_150 if (vmax_150 - vmin_150) > 1e-6 else 1.0
    
    patches_180k = []
    patches_150k = []
    
    for _ in range(pairs_per_seq):
        idx = np.random.randint(0, len(frames_180k))
        frame_180 = frames_180k[idx] - DC_OFFSET
        
        h, w = frame_180.shape
        y = np.random.randint(0, h - patch_size + 1)
        x = np.random.randint(0, w - patch_size + 1)
        
        patch_180 = frame_180[y:y+patch_size, x:x+patch_size]
        patch_150 = mean_150[y:y+patch_size, x:x+patch_size]
        
        # Augmentation
        if np.random.random() > 0.5:
            patch_180 = np.flip(patch_180, 0).copy()
            patch_150 = np.flip(patch_150, 0).copy()
        if np.random.random() > 0.5:
            patch_180 = np.flip(patch_180, 1).copy()
            patch_150 = np.flip(patch_150, 1).copy()
        k = np.random.randint(0, 4)
        if k > 0:
            patch_180 = np.rot90(patch_180, k).copy()
            patch_150 = np.rot90(patch_150, k).copy()
        
        # Normalize with GLOBAL statistics
        patch_180 = np.clip((patch_180 - vmin_180) / vr_180, 0, 1).astype(np.float32)
        patch_150 = np.clip((patch_150 - vmin_150) / vr_150, 0, 1).astype(np.float32)
        
        patches_180k.append(patch_180)
        patches_150k.append(patch_150)
    
    return patches_180k, patches_150k


class IRPairDatasetGAN(Dataset):
    """Paired IR patches for GAN training."""
    
    def __init__(self, noisy, clean):
        self.noisy = noisy
        self.clean = clean
    
    def __len__(self):
        return len(self.noisy)
    
    def __getitem__(self, idx):
        return (torch.from_numpy(self.noisy[idx]).unsqueeze(0).float(),
                torch.from_numpy(self.clean[idx]).unsqueeze(0).float())


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  INFERENCE & EVALUATION (Same as finetune)              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def infer_model_gan(generator, image_dc_sub, device):
    """Run generator inference. Input: DC-subtracted rate. Output: [0,1]."""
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
    
    out = generator(t)
    
    if pad_h or pad_w:
        out = out[:, :, :h, :w]
    return np.clip(out.squeeze().cpu().numpy(), 0, 1)


def evaluate_on_pairs_gan(generator, eval_pairs, device, niqe_m=None, brisque_m=None):
    """Evaluate generator on all eval pairs."""
    generator.eval()
    all_psnr, all_niqe, all_brisque = [], [], []
    
    for ep in eval_pairs:
        output_01 = infer_model_gan(generator, ep['dc_sub'], device)
        
        # PSNR
        mse = np.mean((output_01 - ep['gt_01'])**2)
        psnr = 10 * np.log10(1.0 / mse) if mse > 1e-10 else 100
        all_psnr.append(psnr)
        
        # NIQE
        if niqe_m is not None:
            try:
                t = torch.from_numpy(output_01).float().unsqueeze(0).unsqueeze(0)
                t = t.repeat(1, 3, 1, 1).to(device)
                all_niqe.append(niqe_m(t).item())
            except:
                all_niqe.append(float('nan'))
        
        # BRISQUE
        if brisque_m is not None:
            try:
                t = torch.from_numpy(output_01).float().unsqueeze(0).unsqueeze(0)
                t = t.repeat(1, 3, 1, 1).to(device)
                all_brisque.append(brisque_m(t).item())
            except:
                all_brisque.append(float('nan'))
    
    return {
        'psnr': np.mean(all_psnr),
        'niqe': np.nanmean(all_niqe) if all_niqe else float('nan'),
        'brisque': np.nanmean(all_brisque) if all_brisque else float('nan'),
    }


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  MODEL BUILDER                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def build_generator(name, device):
    """Build RRDBNet generator."""
    if not HAS_BASICSR:
        raise ImportError("basicsr required")
    
    if name == 'rrdbnet_small':
        g = RRDBNet(num_in_ch=1, num_out_ch=1, num_feat=32, num_block=6,
                    num_grow_ch=16, scale=1)
    elif name == 'rrdbnet':
        g = RRDBNet(num_in_ch=1, num_out_ch=1, num_feat=64, num_block=23,
                    num_grow_ch=32, scale=1)
    else:
        raise ValueError(f"Unknown generator: {name}")
    
    return g.to(device)


def build_discriminator(device, model_name='rrdbnet_small'):
    """Build discriminator matched to generator capacity."""
    if model_name == 'rrdbnet_small':
        # Small D for small G (1.1M G → 500K D, ratio 2.2x)
        num_feat = 32
    elif model_name == 'rrdbnet':
        # Larger D for regular G (16.7M G → 3-4M D, ratio ~5x)
        num_feat = 96
    else:
        num_feat = 32
    
    d = SmallDiscriminator(in_channels=1, num_feat=num_feat)
    return d.to(device)


def build_perceptual_loss(device):
    """Build VGG perceptual loss."""
    if not HAS_BASICSR:
        return None
    
    vgg = VGGFeatureExtractor(
        layer_name_list=['conv3_4'],
        vgg_type='vgg19',
        use_input_norm=True,
        range_norm=False,
        requires_grad=False
    )
    vgg = vgg.to(device)
    vgg.eval()
    return vgg


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  LOSSES                                                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def perceptual_loss(vgg_net, sr, hr):
    """Compute VGG perceptual loss with feature standardization."""
    if vgg_net is None:
        return torch.tensor(0.0, device=sr.device)
    
    # VGG expects 3-channel
    sr_3ch = sr.repeat(1, 3, 1, 1)
    hr_3ch = hr.repeat(1, 3, 1, 1)
    
    # VGGFeatureExtractor returns dict {layer_name: features}
    sr_feat_dict = vgg_net(sr_3ch)
    hr_feat_dict = vgg_net(hr_3ch)
    
    # Extract conv3_4 features
    sr_feat = sr_feat_dict['conv3_4']
    hr_feat = hr_feat_dict['conv3_4']
    
    # STANDARDIZE features with SHARED statistics
    # This preserves the relative difference between SR and HR
    combined_feat = torch.cat([sr_feat, hr_feat], dim=0)
    shared_mean = combined_feat.mean()
    shared_std = combined_feat.std() + 1e-8
    
    sr_feat_norm = (sr_feat - shared_mean) / shared_std
    hr_feat_norm = (hr_feat - shared_mean) / shared_std
    
    # Compute loss on standardized features
    loss = F.l1_loss(sr_feat_norm, hr_feat_norm)
    
    return loss


def adversarial_loss_generator(pred_fake):
    """Ra-GAN loss for generator."""
    return -torch.mean(pred_fake)


def adversarial_loss_discriminator(pred_real, pred_fake):
    """Ra-GAN loss for discriminator."""
    loss_real = F.binary_cross_entropy_with_logits(
        pred_real - torch.mean(pred_fake), 
        torch.ones_like(pred_real)
    )
    loss_fake = F.binary_cross_entropy_with_logits(
        pred_fake - torch.mean(pred_real),
        torch.zeros_like(pred_fake)
    )
    return (loss_real + loss_fake) / 2


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  TRAINING LOOP (Same pattern as finetune)               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def train_esrgan_epoch(generator, discriminator, loader, opt_g, opt_d,
                       scaler_g, scaler_d, vgg_net, device):
    """Train one epoch (same pattern as finetune_ir_optimized)."""
    generator.train()
    discriminator.train()
    
    device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    
    total_loss_g = 0
    total_loss_d = 0
    n = 0
    
    for lr_img, hr_img in loader:
        lr_img = lr_img.to(device)
        hr_img = hr_img.to(device)
        
        # Update Discriminator
        opt_d.zero_grad()
        with autocast(device_type=device_type):
            sr_img = generator(lr_img)
            pred_real = discriminator(hr_img)
            pred_fake = discriminator(sr_img.detach())
            loss_d = adversarial_loss_discriminator(pred_real, pred_fake)
        
        scaler_d.scale(loss_d).backward()
        scaler_d.step(opt_d)
        scaler_d.update()
        
        # Update Generator
        opt_g.zero_grad()
        with autocast(device_type=device_type):
            sr_img = generator(lr_img)
            loss_pixel = F.l1_loss(sr_img, hr_img)
            loss_perc = perceptual_loss(vgg_net, sr_img, hr_img)
            pred_fake = discriminator(sr_img)
            loss_adv_g = adversarial_loss_generator(pred_fake)
            loss_g = (LAMBDA_PIXEL * loss_pixel + 
                     LAMBDA_PERCEPTUAL * loss_perc + 
                     LAMBDA_ADV * loss_adv_g)
        
        scaler_g.scale(loss_g).backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
        scaler_g.step(opt_g)
        scaler_g.update()
        
        total_loss_g += loss_g.item()
        total_loss_d += loss_d.item()
        n += 1
    
    return total_loss_g / max(n, 1), total_loss_d / max(n, 1)


@torch.no_grad()
def validate_gan(generator, loader, device):
    """Validate PSNR."""
    generator.eval()
    device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    
    total_psnr = 0
    count = 0
    
    for lr_img, hr_img in loader:
        lr_img = lr_img.to(device)
        hr_img = hr_img.to(device)
        
        with autocast(device_type=device_type):
            sr_img = generator(lr_img)
        
        sr_img = torch.clamp(sr_img, 0, 1)
        
        for b in range(sr_img.shape[0]):
            mse = torch.mean((sr_img[b] - hr_img[b])**2).item()
            if mse > 1e-10:
                total_psnr += 10 * np.log10(1.0 / mse)
            else:
                total_psnr += 100
            count += 1
    
    return total_psnr / max(count, 1)


def finetune_model_gan(generator, discriminator, train_loader, val_loader, vgg_net,
                       device, epochs=FT_EPOCHS, model_name="esrgan"):
    """
    Fine-tune ESRGAN (same pattern as finetune_ir_optimized).
    Returns best PSNR.
    """
    
    opt_g = Adam(generator.parameters(), lr=LR_G, betas=(0.9, 0.999))
    opt_d = Adam(discriminator.parameters(), lr=LR_D, betas=(0.9, 0.999))
    
    scheduler_g = CosineAnnealingLR(opt_g, T_max=epochs, eta_min=1e-7)
    scheduler_d = CosineAnnealingLR(opt_d, T_max=epochs, eta_min=1e-7)
    
    scaler_g = GradScaler()
    scaler_d = GradScaler()
    
    device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    
    best_psnr = 0
    best_state = None
    patience = 0
    
    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        
        # Train
        loss_g, loss_d = train_esrgan_epoch(generator, discriminator, train_loader,
                                            opt_g, opt_d, scaler_g, scaler_d,
                                            vgg_net, device)
        
        scheduler_g.step()
        scheduler_d.step()
        
        # Validate every VAL_EVERY epochs
        if epoch % VAL_EVERY == 0 or epoch == epochs or epoch <= 3:
            val_psnr = validate_gan(generator, val_loader, device)
            
            elapsed = time.time() - t_epoch
            
            improved = ""
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_state = {k: v.cpu().clone() for k, v in generator.state_dict().items()}
                patience = 0
                improved = " *"
            else:
                patience += 1
            
            gpu_status = get_gpu_status()
            print(f"        E{epoch:>2}/{epochs} G:{loss_g:.4f} D:{loss_d:.4f} | "
                  f"val:{val_psnr:.2f}dB{improved} {elapsed:.0f}s | {gpu_status}")
            
            if patience >= FT_PATIENCE:
                print(f"        Early stop")
                break
        else:
            # Just print loss without validation
            elapsed = time.time() - t_epoch
            if epoch % 5 == 0:
                gpu_status = get_gpu_status()
                print(f"        E{epoch:>2}/{epochs} G:{loss_g:.4f} D:{loss_d:.4f} "
                      f"{elapsed:.0f}s | {gpu_status} (no val)")
    
    if best_state:
        generator.load_state_dict(best_state)
    generator.eval()
    return best_psnr


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def main():
    parser = argparse.ArgumentParser(description="ESRGAN Fine-tune on IR (Optimized)")
    parser.add_argument('--pretrained', type=str, required=True,
                       help='Path to pretrained ESRGAN directory')
    parser.add_argument('--epochs', type=int, default=FT_EPOCHS)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--model', required=True, choices=['rrdbnet', 'rrdbnet_small'])
    parser.add_argument('--tag', required=True, help='pre-training noise mode, e.g. A or C')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    
    print("=" * 75)
    print("  ESRGAN Fine-tuning on IR — OPTIMIZED")
    print("  AMP + Reduced Validation + Adversarial Training")
    print("=" * 75)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM: {vram_gb:.1f} GB")
        
        cap = torch.cuda.get_device_properties(0)
        if cap.major >= 7:
            print(f"  ✓ Tensor Cores available (Compute {cap.major}.{cap.minor})")
        
        gpu_status = get_gpu_status()
        if gpu_status:
            print(f"  {gpu_status}")
    
    try:
        import psutil
        ram_gb = psutil.virtual_memory().available / 1e9
        print(f"  RAM available: {ram_gb:.1f} GB")
    except:
        pass
    
    if not HAS_BASICSR:
        print("\n  ⚠️  basicsr not found!")
        return
    
    # Load pretrained
    print(f"\n  Loading pretrained ESRGAN from {args.pretrained}...")
    pretrained_dir = Path(args.pretrained)
    
    # Find best model
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    best_files = [pretrained_dir / f"best_{args.model}.pth"]
    assert best_files[0].exists(), best_files[0]
    if not best_files:
        print(f"  ⚠️  No best_*.pth found in {pretrained_dir}")
        return
    
    best_path = best_files[0]
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model_name = ckpt['model_name']
    
    print(f"  Model: {model_name}")
    print(f"  Pretrained PSNR: {ckpt.get('val_psnr', 0):.2f}dB")
    
    # Build models
    generator = build_generator(model_name, device)
    generator.load_state_dict(ckpt['generator_state_dict'])
    print(f"  ✓ Generator loaded")
    
    discriminator = build_discriminator(device, model_name)
    if 'discriminator_state_dict' in ckpt:
        discriminator.load_state_dict(ckpt['discriminator_state_dict'])
        print(f"  ✓ Discriminator loaded")
    else:
        print(f"  ⚠️  No discriminator in checkpoint - using fresh")
    
    # VGG
    vgg_net = build_perceptual_loss(device)
    if vgg_net:
        print(f"  ✓ VGG loaded")
    
    # Load IR data
    print(f"\n  Loading IR pairs...")
    config_path = Path("wavelet_config.json")
    if not config_path.exists():
        print("  ⚠️  wavelet_config.json not found!")
        return
    
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    pair_configs = cfg.get("pairs", [])
    
    print(f"  Found {len(pair_configs)} IR pairs")
    
    # Load eval pairs
    print(f"  Loading evaluation data...")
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
    
    # Extract patches
    print(f"  Extracting IR training patches...")
    all_noisy, all_clean = [], []
    for pc in pair_configs:
        f180 = load_bin_file(pc["path_180k"], HEIGHT, WIDTH, num_frames=999)
        r180 = f180 / pc["it_180k"]
        f150 = load_bin_file(pc["path_150k"], HEIGHT, WIDTH, num_frames=999)
        r150 = f150 / pc["it_150k"]
        n, c = extract_patches(r180, r150, pairs_per_seq=300)   # aligned with finetune_ir.py
        all_noisy.extend(n)
        all_clean.extend(c)
        print(f"    ✓ {pc['name']}: {len(n)} patches")
    
    # Shuffle and split
    combined = list(zip(all_noisy, all_clean))
    random.shuffle(combined)
    all_noisy, all_clean = zip(*combined)
    all_noisy, all_clean = list(all_noisy), list(all_clean)
    
    n_val = max(int(len(all_noisy) * 0.1), 50)
    n_train = len(all_noisy) - n_val
    
    train_ds = IRPairDataset(all_noisy[:n_train], all_clean[:n_train])
    val_ds = IRPairDataset(all_noisy[n_train:], all_clean[n_train:], augment=False)
    
    # Dynamic batch size based on model
    if model_name == 'rrdbnet':
        # Regular model needs smaller batch
        ft_batch = 4  # Very small for 16.7M G + 4M D
        print(f"  Using batch size {ft_batch} for rrdbnet (large model)")
    else:
        ft_batch = FT_BATCH
        print(f"  Using batch size {ft_batch} for {model_name}")
    
    train_loader = DataLoader(train_ds, batch_size=ft_batch, shuffle=True,
                              num_workers=0, pin_memory=True)  # num_workers=0 for Windows
    val_loader = DataLoader(val_ds, batch_size=ft_batch, shuffle=False,
                           num_workers=0, pin_memory=True)  # num_workers=0 for Windows
    
    print(f"  Train: {n_train} patches ({len(train_loader)} batches)")
    print(f"  Val: {n_val} patches")
    
    # Load NR metrics
    niqe_m, brisque_m = None, None
    if HAS_PYIQA:
        try:
            niqe_m = pyiqa.create_metric('niqe', device=device)
            brisque_m = pyiqa.create_metric('brisque', device=device)
            print(f"  ✓ NIQE + BRISQUE loaded")
        except:
            pass
    
    # Fine-tune
    save_dir = Path(f"finetune_esrgan_aligned_{args.tag}_{model_name}")
    save_dir.mkdir(exist_ok=True)
    
    print(f"\n{'='*75}")
    print(f"  Fine-tuning ESRGAN {model_name}...")
    print(f"  Output: {save_dir}/")
    print(f"{'='*75}\n")
    
    t0 = time.time()
    
    best_psnr = finetune_model_gan(generator, discriminator, train_loader, val_loader,
                                   vgg_net, device, epochs=args.epochs, model_name=model_name)
    
    elapsed = time.time() - t0
    
    print(f"\n  Fine-tuning complete! ({elapsed/60:.1f} min)")
    print(f"  Best val PSNR: {best_psnr:.2f}dB")
    
    # Evaluate on full images
    print(f"\n  Evaluating on {len(eval_pairs)} test images...")
    metrics = evaluate_on_pairs_gan(generator, eval_pairs, device, niqe_m, brisque_m)
    
    print(f"  PSNR:    {metrics['psnr']:.2f}dB")
    print(f"  NIQE:    {metrics['niqe']:.2f}")
    print(f"  BRISQUE: {metrics['brisque']:.2f}")
    
    # Save
    torch.save({
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
        'model_name': model_name,
        'metrics': metrics,
    }, save_dir / f"esrgan_{model_name}.pth")
    
    print(f"\n  ✅ Saved: {save_dir}/esrgan_{model_name}.pth")
    print("=" * 75)


if __name__ == "__main__":
    main()
