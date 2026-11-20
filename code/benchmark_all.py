"""
=============================================================================
  Multi-Algorithm IR Enhancement Benchmark
  
  Comprehensive comparison framework with unified Pareto evaluation.
  Supports pretrained (zero-shot) and fine-tuned modes.
  
  Algorithms:
    Classical:  BM3D, NLM, Bilateral, Wiener
    CNN:        DnCNN, FFDNet (implemented here)
    GAN:        ESRGAN/RRDBNet, SRGAN (basicsr)
    Transformer: SwinIR (basicsr)
    IR-specific: HetSRWGAN (implemented here)
    Self-supervised: Noise2Noise (existing)
    Wavelet:    WaveletDenoiser (existing)
  
  For each DL method, runs:
    - Pretrained (if weights available)
    - Fine-tuned L1 only
    - Fine-tuned L1 + VGG perceptual
  
  שימוש:
      python benchmark_all.py
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from scipy.ndimage import median_filter
import time
import json
import random
import cv2
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from main_pipeline import load_bin_file, HEIGHT, WIDTH

try:
    from train_wavelet import (
        WaveletDenoiser, dwt2_to_tensor, tensor_to_dwt2,
        DC_OFFSET, GLOBAL_SCALE
    )
    HAS_WAVELET = True
except ImportError:
    HAS_WAVELET = False
    DC_OFFSET = 758.0
    GLOBAL_SCALE = 300.0

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.archs.swinir_arch import SwinIR
    from basicsr.archs.vgg_arch import VGGFeatureExtractor
    from basicsr.archs.discriminator_arch import UNetDiscriminatorSN
    HAS_BASICSR = True
except ImportError:
    HAS_BASICSR = False

try:
    import pyiqa
    HAS_PYIQA = True
except ImportError:
    HAS_PYIQA = False

try:
    import bm3d as bm3d_lib
    HAS_BM3D = True
except ImportError:
    HAS_BM3D = False


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     CONSTANTS                                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

PATCH_SIZE = 128
BATCH_SIZE = 32
LR = 1e-4
PATIENCE = 15
NUM_WORKERS = 2


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     DATASET                                             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class IRPairDataset(Dataset):
    """Paired patches in [0,1] for spatial-domain training."""
    def __init__(self, noisy, clean, augment=True):
        self.noisy = noisy
        self.clean = clean
        self.augment = augment
    
    def __len__(self):
        return len(self.noisy)
    
    def __getitem__(self, idx):
        n = self.noisy[idx].copy()
        c = self.clean[idx].copy()
        if self.augment:
            if random.random() > 0.5: n = np.flip(n, -1).copy(); c = np.flip(c, -1).copy()
            if random.random() > 0.5: n = np.flip(n, -2).copy(); c = np.flip(c, -2).copy()
            if random.random() > 0.5: n = np.rot90(n, 1, (-2,-1)).copy(); c = np.rot90(c, 1, (-2,-1)).copy()
        return torch.from_numpy(n).unsqueeze(0).float(), torch.from_numpy(c).unsqueeze(0).float()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     PREPROCESSING                                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def fast_bpr(image, kernel_size=5, threshold=5.0):
    img = image.astype(np.float64)
    med = median_filter(img, size=kernel_size)
    dev = np.abs(img - med)
    sigma = np.median(dev) * 1.4826
    mask = dev > threshold * sigma
    result = img.copy()
    result[mask] = med[mask]
    return result.astype(image.dtype)


def display_to_01(image):
    vmin, vmax = np.percentile(image, [0.5, 99.5])
    vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
    return np.clip((image - vmin) / vr, 0, 1).astype(np.float32)


def extract_patches(frames_180k, frames_150k, pairs_per_seq=300, patch_size=PATCH_SIZE):
    """Extract paired patches, each independently normalized to [0,1]."""
    h, w = frames_180k[0].shape
    max_y, max_x = h - patch_size, w - patch_size
    
    # Preprocess 180K frames
    processed = [fast_bpr(f) - DC_OFFSET for f in frames_180k]
    
    noisy_p, clean_p = [], []
    for _ in range(pairs_per_seq):
        i = random.randint(0, len(processed) - 1)
        j = random.randint(0, len(frames_150k) - 1)
        y, x = random.randint(0, max_y), random.randint(0, max_x)
        
        np_ = processed[i][y:y+patch_size, x:x+patch_size]
        cp_ = frames_150k[j][y:y+patch_size, x:x+patch_size]
        
        # Independent normalization
        for arr, lst in [(np_, noisy_p), (cp_, clean_p)]:
            mn, mx = np.percentile(arr, [0.5, 99.5])
            rng = mx - mn if (mx - mn) > 1e-6 else 1.0
            lst.append(np.clip((arr - mn) / rng, 0, 1).astype(np.float32))
    
    return noisy_p, clean_p


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     ARCHITECTURE IMPLEMENTATIONS                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

# ── DnCNN ──
class DnCNN(nn.Module):
    """DnCNN (Zhang et al. 2017) — residual denoising CNN."""
    def __init__(self, in_ch=1, out_ch=1, n_features=64, n_layers=17):
        super().__init__()
        layers = [nn.Conv2d(in_ch, n_features, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(n_layers - 2):
            layers += [nn.Conv2d(n_features, n_features, 3, padding=1),
                       nn.BatchNorm2d(n_features), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(n_features, out_ch, 3, padding=1))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return x - self.net(x)  # residual learning


# ── FFDNet ──
class FFDNet(nn.Module):
    """FFDNet-style: noise level map as extra input channel."""
    def __init__(self, in_ch=1, n_features=64, n_layers=15):
        super().__init__()
        # Input: image (1ch) + noise map (1ch) = 2ch
        layers = [nn.Conv2d(in_ch + 1, n_features, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(n_layers - 2):
            layers += [nn.Conv2d(n_features, n_features, 3, padding=1),
                       nn.BatchNorm2d(n_features), nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(n_features, in_ch, 3, padding=1))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x, sigma=None):
        if sigma is None:
            sigma = 0.1
        noise_map = torch.full_like(x, sigma)
        return x - self.net(torch.cat([x, noise_map], dim=1))


# ── HetConvBlock (for HetSRWGAN) ──
class HetConvBlock(nn.Module):
    """Heterogeneous kernel residual block: 3×3 + 1×1 parallel convolution."""
    def __init__(self, n_feat):
        super().__init__()
        self.conv3 = nn.Conv2d(n_feat, n_feat, 3, padding=1)
        self.conv1 = nn.Conv2d(n_feat, n_feat, 1)
        self.relu = nn.LeakyReLU(0.2, inplace=True)
        self.conv_out = nn.Conv2d(n_feat, n_feat, 3, padding=1)
    
    def forward(self, x):
        res = self.relu(self.conv3(x) + self.conv1(x))
        res = self.conv_out(res)
        return x + res * 0.2


class HetSRWGAN_Generator(nn.Module):
    """
    HetSRWGAN generator (Huang et al. 2021).
    Lightweight GAN for IR image enhancement with heterogeneous kernels.
    Adapted for ×1 (denoising/enhancement, no upsampling).
    """
    def __init__(self, in_ch=1, out_ch=1, n_feat=64, n_blocks=8):
        super().__init__()
        self.conv_first = nn.Conv2d(in_ch, n_feat, 3, padding=1)
        self.body = nn.Sequential(*[HetConvBlock(n_feat) for _ in range(n_blocks)])
        self.conv_body = nn.Conv2d(n_feat, n_feat, 3, padding=1)
        self.conv_last = nn.Conv2d(n_feat, out_ch, 3, padding=1)
    
    def forward(self, x):
        feat = self.conv_first(x)
        body = self.conv_body(self.body(feat))
        return self.conv_last(feat + body)


# ── SRResNet / SRGAN Generator ──
class ResidualBlock_SRGAN(nn.Module):
    def __init__(self, n_feat=64):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, 3, padding=1), nn.BatchNorm2d(n_feat),
            nn.PReLU(),
            nn.Conv2d(n_feat, n_feat, 3, padding=1), nn.BatchNorm2d(n_feat),
        )
    def forward(self, x):
        return x + self.block(x)


class SRResNet(nn.Module):
    """
    SRGAN generator (Ledig et al. 2017).
    Adapted for ×1 — no upsampling, residual denoising/enhancement.
    """
    def __init__(self, in_ch=1, out_ch=1, n_feat=64, n_blocks=16):
        super().__init__()
        self.conv_first = nn.Sequential(nn.Conv2d(in_ch, n_feat, 9, padding=4), nn.PReLU())
        self.body = nn.Sequential(*[ResidualBlock_SRGAN(n_feat) for _ in range(n_blocks)])
        self.conv_body = nn.Sequential(nn.Conv2d(n_feat, n_feat, 3, padding=1), nn.BatchNorm2d(n_feat))
        self.conv_last = nn.Conv2d(n_feat, out_ch, 9, padding=4)
    
    def forward(self, x):
        feat = self.conv_first(x)
        body = self.conv_body(self.body(feat))
        return self.conv_last(feat + body)


# ── CycleGAN Generator (ResNet-based) ──
class ResBlock_CycleGAN(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(n_feat, n_feat, 3),
            nn.InstanceNorm2d(n_feat), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1), nn.Conv2d(n_feat, n_feat, 3),
            nn.InstanceNorm2d(n_feat),
        )
    def forward(self, x):
        return x + self.block(x)


class CycleGAN_Generator(nn.Module):
    """
    CycleGAN generator (Zhu et al. 2017).
    ResNet-based, InstanceNorm. For 180K→150K domain transfer.
    """
    def __init__(self, in_ch=1, out_ch=1, n_feat=64, n_blocks=9):
        super().__init__()
        # Encoder
        self.enc = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(in_ch, n_feat, 7),
            nn.InstanceNorm2d(n_feat), nn.ReLU(inplace=True),
            nn.Conv2d(n_feat, n_feat*2, 3, stride=2, padding=1),
            nn.InstanceNorm2d(n_feat*2), nn.ReLU(inplace=True),
            nn.Conv2d(n_feat*2, n_feat*4, 3, stride=2, padding=1),
            nn.InstanceNorm2d(n_feat*4), nn.ReLU(inplace=True),
        )
        # Residual blocks
        self.body = nn.Sequential(*[ResBlock_CycleGAN(n_feat*4) for _ in range(n_blocks)])
        # Decoder
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(n_feat*4, n_feat*2, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(n_feat*2), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(n_feat*2, n_feat, 3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(n_feat), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(3), nn.Conv2d(n_feat, out_ch, 7), nn.Tanh(),
        )
    
    def forward(self, x):
        return (self.dec(self.body(self.enc(x))) + 1) / 2  # Tanh [-1,1] → [0,1]


# ── Restormer-lite (simplified Transformer blocks for restoration) ──
class MDTA(nn.Module):
    """Multi-DConv Head Transposed Attention (simplified Restormer)."""
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3)
        self.proj = nn.Conv2d(dim, dim, 1)
    
    def forward(self, x):
        B, C, H, W = x.shape
        qkv = self.dw(self.qkv(x)).reshape(B, 3, self.heads, C // self.heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = (q @ k.transpose(-2, -1)) * (C // self.heads) ** -0.5
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(B, C, H, W)
        return self.proj(out)


class GDFN(nn.Module):
    """Gated-DConv Feed-Forward (simplified Restormer)."""
    def __init__(self, dim, mult=2):
        super().__init__()
        hidden = dim * mult
        self.proj_in = nn.Conv2d(dim, hidden * 2, 1)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2)
        self.proj_out = nn.Conv2d(hidden, dim, 1)
    
    def forward(self, x):
        x1, x2 = self.dw(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.gelu(x1) * x2)


class RestormerBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.attn = MDTA(dim, heads)
        self.norm2 = nn.GroupNorm(1, dim)
        self.ffn = GDFN(dim)
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class RestormerLite(nn.Module):
    """
    Simplified Restormer (Zamir et al. 2022) for IR denoising.
    Lightweight version — single-scale, no progressive stages.
    """
    def __init__(self, in_ch=1, out_ch=1, dim=48, n_blocks=6, heads=4):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, dim, 3, padding=1)
        self.body = nn.Sequential(*[RestormerBlock(dim, heads) for _ in range(n_blocks)])
        self.conv_out = nn.Conv2d(dim, out_ch, 3, padding=1)
    
    def forward(self, x):
        feat = self.conv_in(x)
        return x + self.conv_out(self.body(feat))  # residual


# ── NAFBlock / NAFNet (simplified) ──
class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Simplified NAFNet block (Chen et al. 2022)."""
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, dim)
        self.conv1 = nn.Conv2d(dim, dim * 2, 1)
        self.dw = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2)
        self.sg = SimpleGate()
        self.conv2 = nn.Conv2d(dim, dim, 1)
        self.norm2 = nn.GroupNorm(1, dim)
        self.conv3 = nn.Conv2d(dim, dim * 2, 1)
        self.dw2 = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2)
        self.sg2 = SimpleGate()
        self.conv4 = nn.Conv2d(dim, dim, 1)
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
    
    def forward(self, x):
        y = self.conv2(self.sg(self.dw(self.conv1(self.norm1(x)))))
        x = x + y * self.beta
        y = self.conv4(self.sg2(self.dw2(self.conv3(self.norm2(x)))))
        return x + y * self.gamma


class NAFNetLite(nn.Module):
    """
    Simplified NAFNet (Chen et al. 2022) for IR denoising.
    Uses SimpleGate instead of GELU, no channel attention for efficiency.
    """
    def __init__(self, in_ch=1, out_ch=1, dim=32, n_blocks=8):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, dim, 3, padding=1)
        self.body = nn.Sequential(*[NAFBlock(dim) for _ in range(n_blocks)])
        self.conv_out = nn.Conv2d(dim, out_ch, 3, padding=1)
    
    def forward(self, x):
        feat = self.conv_in(x)
        return x + self.conv_out(self.body(feat))


# ── Noise2Void (blind spot network) ──
class N2V_UNet(nn.Module):
    """
    Small UNet architecture (inspired by Noise2Void structure).
    NOTE: Trained here in supervised mode (paired L1), not true blind-spot.
    True N2V would require pixel masking during training.
    Used as baseline "simple UNet" for comparison.
    """
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_ch, base, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(base, base, 3, padding=1), nn.ReLU())
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(nn.Conv2d(base, base*2, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(base*2, base*2, 3, padding=1), nn.ReLU())
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(nn.Conv2d(base*2, base*4, 3, padding=1), nn.ReLU(),
                                        nn.Conv2d(base*4, base*4, 3, padding=1), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(base*4, base*2, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(base*2, base*2, 3, padding=1), nn.ReLU())
        self.up1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(base*2, base, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(base, base, 3, padding=1), nn.ReLU())
        self.head = nn.Conv2d(base, out_ch, 1)
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     ALGORITHM REGISTRY                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def build_model(name, device):
    """Build a model by algorithm name. Returns (model, n_params)."""
    
    if name == 'dncnn':
        m = DnCNN(1, 1, 64, 17)
    elif name == 'dncnn_small':
        m = DnCNN(1, 1, 32, 10)
    elif name == 'ffdnet':
        m = FFDNet(1, 64, 15)
    elif name == 'hetsrwgan':
        m = HetSRWGAN_Generator(1, 1, 64, 8)
    elif name == 'hetsrwgan_small':
        m = HetSRWGAN_Generator(1, 1, 32, 4)
    elif name == 'srgan':
        m = SRResNet(1, 1, 64, 16)
    elif name == 'srgan_small':
        m = SRResNet(1, 1, 32, 8)
    elif name == 'cyclegan':
        m = CycleGAN_Generator(1, 1, 32, 6)
    elif name == 'restormer':
        m = RestormerLite(1, 1, dim=48, n_blocks=6, heads=4)
    elif name == 'restormer_small':
        m = RestormerLite(1, 1, dim=32, n_blocks=4, heads=4)
    elif name == 'nafnet':
        m = NAFNetLite(1, 1, dim=32, n_blocks=8)
    elif name == 'nafnet_small':
        m = NAFNetLite(1, 1, dim=16, n_blocks=4)
    elif name in ('nafnet_faithful', 'nafnet_faithful_small'):
        # official NAFNet (LayerNorm2d, SCA, U-shape) -- nafnet_faithful.py, added 15/11
        from nafnet_faithful import build_nafnet_faithful
        m = build_nafnet_faithful(name)
    elif name in ('ffdnet_faithful', 'restormer_faithful', 'restormer_faithful_small', 'hetsrwgan_faithful', 'hetsrwgan_faithful_small'):
        # faithful re-implementations (ledger part 24) -- faithful_models.py, added 15/11
        from faithful_models import build_faithful
        m = build_faithful(name)
    elif name == 'n2v':
        m = N2V_UNet(1, 1, base=32)
    elif name == 'rrdbnet_small' and HAS_BASICSR:
        m = RRDBNet(num_in_ch=1, num_out_ch=1, num_feat=32, num_block=6, num_grow_ch=16, scale=1)
    elif name == 'rrdbnet' and HAS_BASICSR:
        m = RRDBNet(num_in_ch=1, num_out_ch=1, num_feat=64, num_block=23, num_grow_ch=32, scale=1)
    elif name == 'swinir_small' and HAS_BASICSR:
        m = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8, img_range=1.0,
                   depths=[4,4,4,4], heads=[4,4,4,4], embed_dim=60, mlp_ratio=2,
                   upsampler='', resi_connection='1conv')
    elif name == 'swinir' and HAS_BASICSR:
        m = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8, img_range=1.0,
                   depths=[6,6,6,6], heads=[6,6,6,6], embed_dim=180, mlp_ratio=2,
                   upsampler='', resi_connection='1conv')
    else:
        raise ValueError(f"Unknown or unavailable model: {name}")
    
    m = m.to(device)
    n = sum(p.numel() for p in m.parameters())
    return m, n


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     CLASSICAL METHODS                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def classical_denoise(image_01, method, sigma=25):
    """Apply classical denoising. Input/output: [0,1] float32."""
    
    if method == 'bm3d':
        if not HAS_BM3D:
            return image_01
        return bm3d_lib.bm3d(image_01, sigma_psd=sigma/255.0).astype(np.float32)
    
    elif method == 'nlm':
        u8 = (np.clip(image_01, 0, 1) * 255).astype(np.uint8)
        h = max(1, sigma // 5)
        result = cv2.fastNlMeansDenoising(u8, None, h=h, templateWindowSize=7, searchWindowSize=21)
        return result.astype(np.float32) / 255.0
    
    elif method == 'bilateral':
        u8 = (np.clip(image_01, 0, 1) * 255).astype(np.uint8)
        result = cv2.bilateralFilter(u8, d=9, sigmaColor=sigma, sigmaSpace=sigma)
        return result.astype(np.float32) / 255.0
    
    elif method == 'wiener':
        # Simple Wiener-like: FFT → attenuate high freq → IFFT
        f = np.fft.fft2(image_01)
        fshift = np.fft.fftshift(f)
        h, w = image_01.shape
        y, x = np.ogrid[-h//2:h//2, -w//2:w//2]
        d = np.sqrt(x**2 + y**2) + 1e-6
        # Wiener filter with noise power
        snr = 1.0 / (sigma / 255.0 + 1e-6)
        H = d / (d + 1.0 / snr)
        result = np.real(np.fft.ifft2(np.fft.ifftshift(fshift * H)))
        return np.clip(result, 0, 1).astype(np.float32)
    
    elif method == 'median':
        u8 = (np.clip(image_01, 0, 1) * 255).astype(np.uint8)
        result = cv2.medianBlur(u8, ksize=3)
        return result.astype(np.float32) / 255.0
    
    return image_01


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     TRAINING                                            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def build_vgg_loss(device):
    """Build VGG perceptual loss from basicsr."""
    if not HAS_BASICSR:
        return None, None
    vgg = VGGFeatureExtractor(
        layer_name_list=['conv1_2', 'conv2_2', 'conv3_4', 'conv4_4'],
        vgg_type='vgg19', use_input_norm=True
    ).to(device).eval()
    for p in vgg.parameters():
        p.requires_grad = False
    weights = {'conv1_2': 0.1, 'conv2_2': 0.1, 'conv3_4': 1.0, 'conv4_4': 1.0}
    return vgg, weights


def train_one_model(model, train_loader, val_loader, device,
                    epochs=50, vgg=None, vgg_weights=None, model_name="model"):
    """Train a model with L1 + optional VGG loss. Returns best val PSNR."""
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=LR * 0.01)
    
    best_psnr = 0
    best_state = None
    patience_count = 0
    is_ffdnet = isinstance(model, FFDNet)
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        n_batch = 0
        
        for noisy, clean in train_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            
            if is_ffdnet:
                output = model(noisy, sigma=0.1)
            else:
                output = model(noisy)
            
            loss = F.l1_loss(output, clean)
            
            if vgg is not None:
                # Clamp to [0,1] for VGG — some models lack final activation
                out_clamped = torch.clamp(output, 0, 1)
                pred_3 = out_clamped.repeat(1, 3, 1, 1)
                targ_3 = clean.repeat(1, 3, 1, 1)
                pf = vgg(pred_3)
                tf = vgg(targ_3)
                vgg_loss = sum(w * F.l1_loss(pf[k], tf[k]) for k, w in vgg_weights.items())
                loss = loss + 0.05 * vgg_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batch += 1
        
        scheduler.step()
        
        # Validate
        model.eval()
        val_psnr = 0
        val_count = 0
        with torch.no_grad():
            for noisy, clean in val_loader:
                noisy, clean = noisy.to(device), clean.to(device)
                if is_ffdnet:
                    output = model(noisy, sigma=0.1)
                else:
                    output = model(noisy)
                for b in range(output.shape[0]):
                    mse = torch.mean((output[b] - clean[b])**2).item()
                    if mse > 1e-10:
                        val_psnr += 10 * np.log10(1.0 / mse)
                    val_count += 1
        
        avg_psnr = val_psnr / max(val_count, 1)
        
        improved = ""
        if avg_psnr > best_psnr:
            best_psnr = avg_psnr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
            improved = " *"
        else:
            patience_count += 1
        
        if epoch <= 3 or epoch % 10 == 0 or improved or epoch == epochs:
            print(f"      E{epoch:>3}/{epochs} loss:{total_loss/n_batch:.4f} "
                  f"val:{avg_psnr:.2f}dB{improved}")
        
        if patience_count >= PATIENCE:
            print(f"      Early stop (patience={PATIENCE})")
            break
    
    # Restore best
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    return best_psnr


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     INFERENCE                                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def infer_dl(model, image_dc_sub, device):
    """DL model inference: normalize→pad→model→unpad→[0,1]."""
    vmin, vmax = float(np.percentile(image_dc_sub, 0.5)), float(np.percentile(image_dc_sub, 99.5))
    vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
    img_01 = np.clip((image_dc_sub - vmin) / vr, 0, 1).astype(np.float32)
    
    t = torch.from_numpy(img_01).unsqueeze(0).unsqueeze(0).float().to(device)
    h, w = t.shape[2:]
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    
    is_ffdnet = isinstance(model, FFDNet)
    out = model(t, sigma=0.1) if is_ffdnet else model(t)
    
    if pad_h or pad_w:
        out = out[:, :, :h, :w]
    
    return np.clip(out.squeeze().cpu().numpy(), 0, 1)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     EVALUATION                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def evaluate_method(method_name, output_01, gt_01, niqe_metric, brisque_metric, device):
    """Compute unified PSNR + NR metrics."""
    # PSNR vs gt_01 (unified)
    mse = np.mean((output_01 - gt_01)**2)
    psnr_val = 10 * np.log10(1.0 / mse) if mse > 1e-10 else 100
    
    # NR metrics
    niqe_val = float('nan')
    brisque_val = float('nan')
    
    if niqe_metric is not None:
        try:
            t = torch.from_numpy(output_01).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1).to(device)
            niqe_val = niqe_metric(t).item()
        except:
            pass
    
    if brisque_metric is not None:
        try:
            t = torch.from_numpy(output_01).float().unsqueeze(0).unsqueeze(0).repeat(1,3,1,1).to(device)
            brisque_val = brisque_metric(t).item()
        except:
            pass
    
    return {'psnr': psnr_val, 'niqe': niqe_val, 'brisque': brisque_val}


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     BENCHMARK CONFIGURATIONS                            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def get_benchmark_configs():
    """Return list of (name, type, details) for all methods to benchmark."""
    configs = []
    
    # ── Classical methods (parameter sweep) ──
    for sigma in [10, 20, 35, 50, 75]:
        configs.append((f"NLM_s{sigma}", "classical", {"method": "nlm", "sigma": sigma}))
        configs.append((f"Bilateral_s{sigma}", "classical", {"method": "bilateral", "sigma": sigma}))
    
    configs.append(("Median_3x3", "classical", {"method": "median", "sigma": 0}))
    
    if HAS_BM3D:
        for sigma in [10, 20, 35, 50, 75]:
            configs.append((f"BM3D_s{sigma}", "classical", {"method": "bm3d", "sigma": sigma}))
    
    configs.append(("Wiener_s25", "classical", {"method": "wiener", "sigma": 25}))
    configs.append(("Wiener_s50", "classical", {"method": "wiener", "sigma": 50}))
    
    # ── DL methods — fine-tuned ──
    dl_archs = [
        # CNN denoisers
        ("DnCNN", "dncnn"),
        ("DnCNN_small", "dncnn_small"),
        ("FFDNet", "ffdnet"),
        # GAN generators
        ("SRGAN", "srgan"),
        ("SRGAN_small", "srgan_small"),
        ("HetSRWGAN", "hetsrwgan"),
        ("HetSRWGAN_small", "hetsrwgan_small"),
        # CycleGAN (trained as paired here, CycleGAN arch)
        ("CycleGAN", "cyclegan"),
        # Transformers
        ("Restormer", "restormer"),
        ("Restormer_small", "restormer_small"),
        # NAFNet
        ("NAFNet", "nafnet"),
        ("NAFNet_small", "nafnet_small"),
        # Self-supervised
        ("N2V", "n2v"),
    ]
    
    if HAS_BASICSR:
        dl_archs += [
            ("RRDBNet_small", "rrdbnet_small"),
            ("RRDBNet", "rrdbnet"),
            ("SwinIR_small", "swinir_small"),
        ]
    
    for display_name, arch_name in dl_archs:
        # L1 only
        configs.append((f"{display_name}_L1", "finetune",
                        {"arch": arch_name, "use_vgg": False}))
        # L1 + VGG
        if HAS_BASICSR:
            configs.append((f"{display_name}_L1+VGG", "finetune",
                            {"arch": arch_name, "use_vgg": True}))
    
    return configs


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     FILE UTILS                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def pick_file(prompt, extensions=('.bin', '.npy', '.tiff', '.tif')):
    while True:
        raw = input(f"\n  {prompt}\n  (Enter to skip): ").strip().strip('"').strip("'")
        if not raw: return None
        p = Path(raw)
        if p.is_file(): return p
        if p.is_dir():
            files = sorted([f for f in p.rglob("*") if f.suffix.lower() in extensions])
            if not files: print("    No files"); continue
            for i, f in enumerate(files): print(f"    {i+1}. {f.name}")
            try: return files[int(input("    Select: ").strip()) - 1]
            except: pass
        else: print(f"    Not found")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def main():
    print("=" * 80)
    print("  Multi-Algorithm IR Enhancement Benchmark")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    
    # Check dependencies
    print(f"  basicsr: {'OK' if HAS_BASICSR else 'NOT FOUND'}")
    print(f"  pyiqa:   {'OK' if HAS_PYIQA else 'NOT FOUND'}")
    print(f"  bm3d:    {'OK' if HAS_BM3D else 'NOT FOUND (pip install bm3d)'}")
    print(f"  wavelet: {'OK' if HAS_WAVELET else 'NOT FOUND'}")
    
    # ── Load data ──
    config_path = Path("wavelet_config.json")
    if not config_path.exists():
        print("  ⚠ wavelet_config.json not found!")
        return
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pair_configs = cfg.get("pairs", [])
    if not pair_configs:
        print("  No pairs!"); return
    
    print(f"\n  {len(pair_configs)} pairs: {', '.join(p['name'] for p in pair_configs)}")
    
    # ── Get configs ──
    all_configs = get_benchmark_configs()
    print(f"\n  {len(all_configs)} benchmark configurations:")
    
    n_classical = sum(1 for _, t, _ in all_configs if t == "classical")
    n_finetune = sum(1 for _, t, _ in all_configs if t == "finetune")
    print(f"    Classical: {n_classical}")
    print(f"    Fine-tune: {n_finetune}")
    
    # ── Training params ──
    epochs = 30
    pairs_per_seq = 300
    
    val = input(f"\n  Epochs for fine-tune [{epochs}]: ").strip()
    if val: epochs = int(val)
    
    if input(f"\n  Start benchmark? [Y/n]: ").strip().lower() == 'n':
        return
    
    # ── Load evaluation data ──
    print("\n  Loading evaluation pairs...")
    eval_pairs = []
    for pc in pair_configs:
        f180 = load_bin_file(pc["path_180k"], HEIGHT, WIDTH, num_frames=999)
        r180 = f180 / pc["it_180k"]
        f150 = load_bin_file(pc["path_150k"], HEIGHT, WIDTH, num_frames=999)
        r150 = f150 / pc["it_150k"]
        
        single = fast_bpr(r180[0])
        dc_sub = single - DC_OFFSET
        gt_mean = np.mean(r150, axis=0)
        gt_01 = display_to_01(gt_mean)
        input_01 = display_to_01(dc_sub)
        
        eval_pairs.append({
            "name": pc["name"], "dc_sub": dc_sub,
            "input_01": input_01, "gt_01": gt_01,
        })
        print(f"    ✓ {pc['name']}")
    
    # ── Load training patches (for fine-tune methods) ──
    print("\n  Extracting training patches...")
    all_noisy, all_clean = [], []
    for pc in pair_configs:
        f180 = load_bin_file(pc["path_180k"], HEIGHT, WIDTH, num_frames=999)
        r180 = f180 / pc["it_180k"]
        f150 = load_bin_file(pc["path_150k"], HEIGHT, WIDTH, num_frames=999)
        r150 = f150 / pc["it_150k"]
        n, c = extract_patches(r180, r150, pairs_per_seq=pairs_per_seq)
        all_noisy.extend(n); all_clean.extend(c)
    
    combined = list(zip(all_noisy, all_clean))
    random.shuffle(combined)
    all_noisy, all_clean = zip(*combined)
    all_noisy, all_clean = list(all_noisy), list(all_clean)
    
    n_val = max(int(len(all_noisy) * 0.1), 50)
    n_train = len(all_noisy) - n_val
    
    train_ds = IRPairDataset(all_noisy[:n_train], all_clean[:n_train])
    val_ds = IRPairDataset(all_noisy[n_train:], all_clean[n_train:], augment=False)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    
    print(f"  Patches: {n_train} train, {n_val} val")
    
    # ── NR metrics ──
    niqe_m, brisque_m = None, None
    if HAS_PYIQA:
        niqe_m = pyiqa.create_metric('niqe', device=device)
        brisque_m = pyiqa.create_metric('brisque', device=device)
        print("  ✓ NIQE + BRISQUE")
    
    # ── Run benchmark ──
    save_dir = Path("benchmark_output")
    save_dir.mkdir(exist_ok=True)
    
    # Build VGG once (shared across all VGG runs)
    shared_vgg, shared_vgg_weights = None, None
    if any(d.get("use_vgg") for _, _, d in all_configs):
        print("\n  Loading shared VGG loss...")
        shared_vgg, shared_vgg_weights = build_vgg_loss(device)
        if shared_vgg is not None:
            print("    ✓ VGG19 loaded once, shared across runs")
    
    all_results = []
    t_total = time.time()
    
    for cfg_idx, (cfg_name, cfg_type, cfg_details) in enumerate(all_configs):
        print(f"\n  [{cfg_idx+1}/{len(all_configs)}] {cfg_name} ({cfg_type})")
        t0 = time.time()
        
        scores = []
        
        if cfg_type == "classical":
            method = cfg_details["method"]
            sigma = cfg_details["sigma"]
            
            for ep in eval_pairs:
                output_01 = classical_denoise(ep["input_01"], method, sigma)
                s = evaluate_method(cfg_name, output_01, ep["gt_01"], niqe_m, brisque_m, device)
                scores.append(s)
        
        elif cfg_type == "finetune":
            arch = cfg_details["arch"]
            use_vgg = cfg_details["use_vgg"]
            
            # Select VGG for this run
            run_vgg = shared_vgg if use_vgg else None
            run_vgg_w = shared_vgg_weights if use_vgg else None
            
            try:
                model, n_params = build_model(arch, device)
                print(f"    {arch}: {n_params:,} params | VGG={'yes' if use_vgg else 'no'}")
                
                best_psnr = train_one_model(model, train_loader, val_loader, device,
                                            epochs=epochs, vgg=run_vgg, vgg_weights=run_vgg_w,
                                            model_name=cfg_name)
                print(f"    Training done: {best_psnr:.2f} dB")
                
                # Evaluate
                for ep in eval_pairs:
                    output_01 = infer_dl(model, ep["dc_sub"], device)
                    s = evaluate_method(cfg_name, output_01, ep["gt_01"], niqe_m, brisque_m, device)
                    scores.append(s)
                
                # Save checkpoint
                ckpt_dir = save_dir / cfg_name
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "arch": arch, "method": cfg_name,
                    "val_psnr": best_psnr, "use_vgg": use_vgg,
                }, ckpt_dir / "best_model.pth")
                
                del model
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
            except Exception as e:
                print(f"    ⚠ Error: {e}")
                continue
        
        if scores:
            valid = [s for s in scores if not np.isnan(s['niqe'])]
            if valid:
                result = {
                    'name': cfg_name, 'type': cfg_type,
                    'psnr': float(np.mean([s['psnr'] for s in valid])),
                    'niqe': float(np.nanmean([s['niqe'] for s in valid])),
                    'brisque': float(np.nanmean([s['brisque'] for s in valid])),
                    'psnr_std': float(np.std([s['psnr'] for s in valid])),
                }
                all_results.append(result)
                
                elapsed = time.time() - t0
                total_min = (time.time() - t_total) / 60
                print(f"    PSNR={result['psnr']:.1f} NIQE={result['niqe']:.2f} "
                      f"BRISQ={result['brisque']:.1f} ({elapsed:.0f}s) [{total_min:.0f}min total]")
    
    # ── Compute combined perceptual ──
    if all_results:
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
    
    # ── Results table ──
    total_time = (time.time() - t_total) / 60
    print(f"\n{'='*90}")
    print(f"  BENCHMARK COMPLETE — {total_time:.0f} min ({total_time/60:.1f} hours)")
    print(f"  {len(all_results)} methods evaluated")
    print(f"{'='*90}")
    
    print(f"\n  {'#':<3} {'Method':<30} {'Type':<10} {'PSNR':>6} {'NIQE↓':>6} {'BRISQ↓':>6} {'Perc↓':>6}")
    print(f"  {'─'*75}")
    
    for i, r in enumerate(sorted(all_results, key=lambda x: x.get('perceptual', 1))):
        print(f"  {i+1:<3} {r['name']:<30} {r['type']:<10} {r['psnr']:>6.1f} "
              f"{r['niqe']:>6.2f} {r.get('brisque',0):>6.1f} {r.get('perceptual',1):>6.3f}")
    
    # ── Save ──
    with open(save_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "results": all_results,
            "n_pairs": len(eval_pairs),
            "epochs": epochs,
            "note": "Unified PSNR: all vs display_to_01(mean 150K)"
        }, f, indent=2, ensure_ascii=False, default=float)
    
    print(f"\n  Saved: {save_dir / 'benchmark_results.json'}")
    print(f"\n  To add results to Pareto: run eval_all_checkpoints.py")
    print("\nDone!")


if __name__ == "__main__":
    main()
