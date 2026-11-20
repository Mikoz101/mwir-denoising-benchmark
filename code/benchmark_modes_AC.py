#!/usr/bin/env python3
"""
=============================================================================
  Comprehensive Benchmark: Mode A + Mode C + Classical + Extra Models
  
  Compares:
  - Mode A pretrained models
  - Mode C pretrained models  
  - Classical methods (BM3D, NLM, Bilateral, Wiener)
  - Extra model directories (ESRGAN, RealESRGAN, DEAL, etc.)
  - Fine-tune output directory (finetune_ir.py results)
  
  Usage:
      # Original usage (unchanged):
      python benchmark_modes_AC.py
      python benchmark_modes_AC.py --skip-classical
      
      # Add extra directories:
      python benchmark_modes_AC.py \
          --extra-dirs "ESRGAN:./esrgan_output" \
                       "REALESRGAN:./realesrgan_output" \
                       "DEAL:./deal_output"
      
      # Each extra directory is scanned for:
      #   best_*.pth, ft_*.pth, checkpoint_*.pth, *.pth
      # Arch is read from checkpoint metadata when possible,
      # or inferred from filename. Override with label:arch:path:
      python benchmark_modes_AC.py \
          --extra-dirs "ESRGAN:rrdbnet:./esrgan_output"
      
      # Also load from finetune_ir.py output:
      python benchmark_modes_AC.py \
          --finetune-dir finetune_output
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import time
import json
import cv2
import argparse

from main_pipeline import load_bin_file, HEIGHT, WIDTH
from pretrain_df2k_optimized_full import build_model, NOISE_SIGMA


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  DEAL / NE ARCHITECTURE (inline)                        ║
# ║  Copied from model_ne.py so no external dependency is needed.           ║
# ║  Input/Output: 3 channels.  For grayscale IR: repeat→model→mean.       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class _ReflectiveConvLayer(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size, stride, dilation=1):
        super().__init__()
        pad = int(dilation * (kernel_size - 1) / 2)
        self.reflection_pad = nn.ReflectionPad2d(pad)
        self.conv2d = nn.Conv2d(in_dim, out_dim, kernel_size, stride, dilation=dilation)
    def forward(self, x):
        return self.conv2d(self.reflection_pad(x))


class _BatchNormLayer(nn.Module):
    """BatchNorm2d — per DEAL CVPR 2025 paper (was InstanceNorm in RGB version)."""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.BatchNorm2d(dim)
    def forward(self, x):
        return self.norm(x)


class _SpikeQuantizer(nn.Module):
    class _q4(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp):
            ctx.save_for_backward(inp)
            return torch.round(torch.clamp(inp, 0, 4))
        @staticmethod
        def backward(ctx, g):
            inp, = ctx.saved_tensors
            return g * ((inp >= 0) & (inp <= 4))
    def forward(self, x):
        return self._q4.apply(x)


class _LIFNeuron(nn.Module):
    def __init__(self, decay=0.25):
        super().__init__()
        self.decay = decay
        self.sq = _SpikeQuantizer()
    def forward(self, x):
        T, B, C, H, W = x.shape
        out = torch.empty_like(x)
        mem = x[0].clone()
        spike = self.sq(mem)
        out[0] = spike
        for i in range(1, T):
            mem = (mem - spike.detach()) * self.decay + x[i]
            spike = self.sq(mem)
            out[i] = spike
        return out


class _SpikingConvLayer(nn.Module):
    def __init__(self, c1, c2, k=1, s=1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, _autopad(k), bias=False)
        self.lif  = _LIFNeuron()
        self.bn   = nn.BatchNorm2d(c2)
        self.s    = s
    def forward(self, x):
        T, B, C, H, W = x.shape
        x = self.lif(x)
        x = self.bn(self.conv(x.flatten(0, 1))).reshape(
            T, B, -1, H // self.s, W // self.s)
        return x


class _SpikeSeparationBlock(nn.Module):
    def __init__(self, in_dim=32, out_dim=32, res_dim=32,
                 k1_size=3, k2_size=1, dilation=1):
        super().__init__()
        self.conv1     = _ReflectiveConvLayer(in_dim, in_dim, 3, 1)
        self.conv2     = _ReflectiveConvLayer(in_dim, in_dim, 3, 1)
        self.up_conv   = _ReflectiveConvLayer(in_dim, res_dim, k1_size, 1, dilation)
        self.spiking_conv = _SpikingConvLayer(32, 32)
        self.down_conv = _ReflectiveConvLayer(res_dim, out_dim, k2_size, 1)
        self.relu      = nn.ReLU()
    def forward(self, x, res):
        x_r = x
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x) + x_r)
        x = self.relu(self.up_conv(x) + res)
        res = x
        x = self.down_conv(x)
        x = x.unsqueeze(0).expand(4, -1, -1, -1, -1).clone()
        x = self.spiking_conv(x).mean(dim=0)
        x = self.relu(x + x_r)
        return x, res


class _ScaleTransformBlock(nn.Module):
    def __init__(self, in_dim=32, out_dim=32, res_dim=32,
                 k1_size=3, k2_size=1, dilation=1):
        super().__init__()
        self.conv1       = _ReflectiveConvLayer(in_dim, in_dim, 3, 1)
        self.first_norm  = _BatchNormLayer(in_dim)
        self.conv2       = _ReflectiveConvLayer(in_dim, in_dim, 3, 1)
        self.second_norm = _BatchNormLayer(in_dim)
        self.up_conv     = _ReflectiveConvLayer(in_dim, res_dim, k1_size, 1, dilation)
        self.upscale_norm= _BatchNormLayer(res_dim)
        self.down_conv   = _ReflectiveConvLayer(res_dim, out_dim, k2_size, 1)
        self.downscale_norm = _BatchNormLayer(out_dim)
        self.relu        = nn.ReLU()
    def forward(self, x, res):
        x_r = x
        x = self.relu(self.first_norm(self.conv1(x)))
        x = self.relu(self.second_norm(self.conv2(x) + x_r))
        x = self.relu(self.upscale_norm(self.up_conv(x)) + res)
        res = x
        x = self.relu(self.downscale_norm(self.down_conv(x)) + x_r)
        return x, res


class DEAL_NE(nn.Module):
    """
    DEAL Noise Enhancer — CVPR 2025, adapted for single-channel IR.
    Changes from RGB version:
      - 1-channel input/output  (was 3)
      - Block order: STM→SSM→STM→SSM  (was STM→SSM→SSM→STM)
      - BatchNorm2d in STM  (was InstanceNorm)
    ~572K params.
    """
    def __init__(self):
        super().__init__()
        self.input_conv   = _ReflectiveConvLayer(1, 32, 3, 1)   # 1-ch IR
        self.feature_conv = _ReflectiveConvLayer(32, 32, 3, 1)
        self.refine_conv  = _ReflectiveConvLayer(32, 32, 3, 1)
        self.output_conv  = _ReflectiveConvLayer(32, 1, 3, 1)   # 1-ch IR
        # Paper Fig.2b: STM→SSM (cascade 1) → STM→SSM (cascade 2)
        self.scale_block1 = _ScaleTransformBlock(k1_size=7,  k2_size=5, dilation=1)
        self.spike_block1 = _SpikeSeparationBlock(k1_size=7,  k2_size=5, dilation=2)
        self.scale_block2 = _ScaleTransformBlock(k1_size=11, k2_size=5, dilation=1)
        self.spike_block2 = _SpikeSeparationBlock(k1_size=11, k2_size=7, dilation=2)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, x):
        out = self.relu(self.input_conv(x))
        out = self.relu(self.feature_conv(out))
        res = out
        out, res = self.scale_block1(out, res)   # STM
        out, res = self.spike_block1(out, res)   # SSM
        out, res = self.scale_block2(out, res)   # STM
        out, res = self.spike_block2(out, res)   # SSM
        out = self.relu(self.refine_conv(out))
        out = self.tanh(self.output_conv(out))
        return out + x   # residual → stays in ≈[0,1]


# ============================================================
# RealESRGAN - Custom RRDBNet (1-channel, residual output)
# Architecture from pretrain_realesrgan_modes.py.
# Inference: clean = (G(noisy) + noisy).clamp(0,1)
# ============================================================

class _ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf,       gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf+gc,    gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf+2*gc,  gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf+3*gc,  gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf+4*gc,  nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], 1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], 1)))
        x4 = self.lrelu(self.conv4(torch.cat([x, x1, x2, x3], 1)))
        return self.conv5(torch.cat([x, x1, x2, x3, x4], 1)) * 0.2 + x


class _RRDB_Block(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1 = _ResidualDenseBlock(nf, gc)
        self.rdb2 = _ResidualDenseBlock(nf, gc)
        self.rdb3 = _ResidualDenseBlock(nf, gc)
    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet_RealESRGAN(nn.Module):
    """
    Custom RRDBNet from pretrain_realesrgan_modes.py.
    1-channel in/out. Forward returns RESIDUAL.
    Inference: (model(noisy) + noisy).clamp(0,1)
    """
    RESIDUAL_OUTPUT = True

    def __init__(self, in_nc=1, out_nc=1, nf=64, nb=23, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1)
        self.body       = nn.Sequential(*[_RRDB_Block(nf, gc) for _ in range(nb)])
        self.conv_body  = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last  = nn.Conv2d(nf, out_nc, 3, 1, 1)

    def forward(self, x):
        fea   = self.conv_first(x)
        trunk = self.conv_body(self.body(fea))
        return self.conv_last(fea + trunk)   # residual only


try:
    from train_wavelet import DC_OFFSET
except ImportError:
    DC_OFFSET = 758.0

try:
    import bm3d as bm3d_lib
    HAS_BM3D = True
except ImportError:
    HAS_BM3D = False

# DEAL architecture — import directly from model_ne_fixed.py if present
# Copy model_ne_fixed.py to the same folder as this script.
try:
    from model_ne_fixed import NE as _DEAL_NE_FROM_FILE
    _DEAL_NE_CLS = _DEAL_NE_FROM_FILE
    print("  DEAL: using NE from model_ne_fixed.py ✓")
except ImportError:
    _DEAL_NE_CLS = None  # resolved later via inline DEAL_NE fallback

try:
    import pyiqa
    HAS_PYIQA = True
except ImportError:
    HAS_PYIQA = False

# NR-IQA metrics from the paper (all no-reference, lower = better)
# NIQE    - Mittal et al. 2012  (Natural Image Quality Evaluator)
# BRISQUE - Mittal et al. 2012  (Blind/Referenceless Image Spatial Quality)
# PIQE    - Venkatanath et al. 2015 (Perception-based Image Quality Evaluator)
# IL-NIQE - Zhang et al. 2015   (Integrated Local NIQE)
NR_METRIC_NAMES = ['niqe', 'brisque', 'piqe', 'ilniqe']

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    HAS_BASICSR = True
except ImportError:
    HAS_BASICSR = False


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     UTILITIES                                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def fast_bpr(frame):
    return cv2.medianBlur(frame.astype(np.float32), 3)

def display_to_01(img):
    vmin, vmax = np.percentile(img, [0.5, 99.5])
    vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
    return np.clip((img - vmin) / vr, 0, 1)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                 FLEXIBLE CHECKPOINT LOADER                              ║
# ║                                                                         ║
# ║  Handles multiple formats:                                              ║
# ║    1. Our format:     {'model_state_dict': ..., 'arch': ...}           ║
# ║    2. basicsr format: {'params': ...} or {'params_ema': ...}           ║
# ║    3. Raw state dict  (flat dict of tensors)                            ║
# ║    4. finetune_ir.py: {'model_state_dict': ..., 'arch': ...,          ║
# ║                         'mode': 'finetune_L1', 'domain': ...}          ║
# ║    5. DEAL format:    {'ne_model_state': ..., 'ng_model_state': ...,  ║
# ║                         'epoch': int, 'best_psnr': float, 'config':{}} ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def load_checkpoint_flexible(path, device):
    """
    Load a checkpoint from any of the known formats.
    Returns: (state_dict, metadata_dict)
    metadata_dict may contain 'arch', 'mode', 'domain', 'val_psnr', etc.
    """
    data = torch.load(path, map_location=device, weights_only=False)
    
    metadata = {}
    
    # Format 1 & 4: our format — has 'model_state_dict' key
    if isinstance(data, dict) and 'model_state_dict' in data:
        state_dict = data['model_state_dict']
        for k in ('arch', 'mode', 'domain', 'val_psnr', 'model_name',
                  'epoch', 'best_psnr', 'noise_sigma', 'patch_size'):
            if k in data:
                metadata[k] = data[k]
        return state_dict, metadata
    
    # Format 5: DEAL — {'ne_model_state': ..., 'ng_model_state': ..., 'epoch': ..., 'best_psnr': ...}
    if isinstance(data, dict) and 'ne_model_state' in data:
        state_dict = data['ne_model_state']
        metadata['arch'] = 'deal'
        for k in ('epoch', 'best_psnr'):
            if k in data:
                metadata[k] = data[k]
        if 'config' in data:
            metadata['deal_config'] = data['config']
        return state_dict, metadata
    
    # Format 7: ESRGAN pretraining (pretrain_df2k_optimized_full GAN stage) —
    #   {'generator_state_dict': ..., 'discriminator_state_dict': ...,
    #    'model_name': str, 'epoch': int, 'val_psnr': float}
    if isinstance(data, dict) and 'generator_state_dict' in data:
        state_dict = data['generator_state_dict']
        for k in ('model_name', 'epoch', 'val_psnr', 'best_psnr'):
            if k in data:
                metadata[k] = data[k]
        # model_name stored in checkpoint (e.g. 'rrdbnet', 'rrdbnet_small')
        if 'model_name' in data:
            metadata['arch'] = data['model_name']
        return state_dict, metadata

    # Format 6: RealESRGAN (pretrain_realesrgan_modes.py) —
    #   {'G_state': ..., 'D_state': ..., 'noise_mode': ..., 'config': {...}}
    if isinstance(data, dict) and 'G_state' in data:
        state_dict = data['G_state']
        metadata['arch'] = 'realesrgan'
        for k in ('epoch', 'best_psnr', 'val_psnr', 'noise_mode'):
            if k in data:
                metadata[k] = data[k]
        if 'config' in data:
            metadata['realesrgan_config'] = data['config']
        return state_dict, metadata

    # Format 2: basicsr — has 'params_ema' (preferred) or 'params'
    if isinstance(data, dict) and ('params_ema' in data or 'params' in data):
        state_dict = data.get('params_ema', data.get('params'))
        return state_dict, metadata
    
    # Format 3: raw state dict — all values are tensors
    if isinstance(data, dict) and all(isinstance(v, torch.Tensor) for v in data.values()):
        return data, metadata
    
    raise ValueError(
        f"Unrecognized checkpoint format in {path}. "
        f"Keys found: {list(data.keys()) if isinstance(data, dict) else type(data)}"
    )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                 EXTENDED MODEL BUILDER                                  ║
# ║                                                                         ║
# ║  Wraps the standard build_model() and adds ESRGAN / RealESRGAN /       ║
# ║  DEAL variants that are not in the pretraining registry.               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

# Known arch aliases → canonical name in build_model() or special handler
ARCH_ALIASES = {
    # Standard aliases
    'esrgan':       'rrdbnet',
    'realesrgan':   'realesrgan',   # custom 1-ch residual RRDBNet
    'real_esrgan':  'realesrgan',
    'rrdb':         'rrdbnet',
    'rrdbnet':      'rrdbnet',
    'rrdbnet_small':'rrdbnet_small',
    # DEAL — Spiking NE network (model_ne.py), built-in above
    'deal':         'deal',
    'deal_sigin':   'deal_sigin',
    'deal_off':     'deal_off',
    'deal_released':'deal_released',
    # GAN generator suffixes — _G / _gen / generator are standard naming
    # for the generator network in GAN training pipelines
    'realesrgan':   'realesrgan',   # custom 1-ch residual RRDBNet
    'real_esrgan':  'realesrgan',
    'ft_g':         'realesrgan',  # best_ft_G.pth — custom 1-ch residual
    'net_g':        'realesrgan',  # basicsr convention (assume 1-ch custom here)
    'generator':    'rrdbnet',
    # Others
    'dncnn':        'dncnn',
    'ffdnet':       'ffdnet',
    'srgan':        'srgan',
    'nafnet':       'nafnet',
    'swinir':       'swinir',
    'restormer':    'restormer',
    'n2v':          'n2v',
    'n2v_unet':     'n2v_unet',
    'cyclegan':     'cyclegan',
    'hetsrwgan':    'hetsrwgan',
    # _small variants — listed explicitly so they beat base-name substring matches
    'dncnn_small':     'dncnn_small',
    'nafnet_small':    'nafnet_small',
    'srgan_small':     'srgan_small',
    'hetsrwgan_small': 'hetsrwgan_small',
    'restormer_small': 'restormer_small',
    'swinir_small':    'swinir_small',
    'rrdbnet_small':   'rrdbnet_small',
}


def _load_deal_ne_class():
    """Returns NE class — from model_ne_fixed.py if imported, else inline DEAL_NE."""
    if _DEAL_NE_CLS is not None:
        return _DEAL_NE_CLS
    print("    DEAL: model_ne_fixed.py not found — using inline DEAL_NE (may differ!)")
    return DEAL_NE



def build_model_extended(arch_name, device):
    """
    Build model — tries standard registry first, then extended variants.
    Returns (model, n_params).
    """
    canonical = ARCH_ALIASES.get(arch_name.lower(), arch_name.lower())
    
    # Try standard registry
    try:
        return build_model(canonical, device)
    except (ValueError, Exception):
        pass
    
    # Extended: RealESRGAN custom RRDBNet (1-ch, residual output)
    if canonical == 'realesrgan':
        nb = 23   # standard RealESRGAN — override with arch 'realesrgan_small' for nb=6
        m = RRDBNet_RealESRGAN(in_nc=1, out_nc=1, nf=64, nb=nb, gc=32).to(device)
        n = sum(p.numel() for p in m.parameters())
        return m, n

    # Extended: DEAL NE — loads from model_ne_fixed.py if available,
    # falls back to inline DEAL_NE definition.
    if canonical == 'deal_off':
        # DEAL re-trained faithfully to the official code (official block order, no sigmoid) -- deal_faithful.py
        from deal_faithful import NEOfficialOrder
        m = NEOfficialOrder().to(device)
        return m, sum(p.numel() for p in m.parameters())

    if canonical == 'deal_released':
        # officially released DEAL checkpoint (github.com/LiuZhu-CV/DEAL @472764e, models/snn.py cleaner, 3-ch, M3FD)
        from ext_deal_official.snn import cleaner
        m = cleaner().to(device)
        return m, sum(p.numel() for p in m.parameters())

    if canonical == 'deal_sigin':
        # DEAL pre-training checkpoints: NE was trained on sigmoid(NG(img)) inputs (train_deal_FIXED_1ch.py),
        # so zero-shot inference must feed sigmoid(x). Same weights/keys as 'deal'. (deal_zeroshot_diag / deal_fix_diag)
        NE_cls = _load_deal_ne_class()
        class _NESigIn(NE_cls):
            def forward(self, x):
                return super().forward(torch.sigmoid(x))
        m = _NESigIn().to(device)
        return m, sum(p.numel() for p in m.parameters())

    if canonical == 'deal':
        NE_cls = _load_deal_ne_class()
        m = NE_cls().to(device)
        n = sum(p.numel() for p in m.parameters())
        return m, n
    
    # Extended: RRDBNet variants not in the standard registry
    if canonical == 'rrdbnet' and HAS_BASICSR:
        # Standard RealESRGAN/ESRGAN: 64 features, 23 blocks, scale=1 for IR
        m = RRDBNet(num_in_ch=1, num_out_ch=1, num_feat=64,
                    num_block=23, num_grow_ch=32, scale=1)
        m = m.to(device)
        n = sum(p.numel() for p in m.parameters())
        return m, n
    
    # Add more special cases here as needed:
    # elif canonical == 'deal':
    #     from my_deal_module import DEALNet
    #     m = DEALNet(...).to(device)
    #     ...
    
    raise ValueError(
        f"Cannot build arch '{arch_name}' (canonical: '{canonical}'). "
        f"Add it to ARCH_ALIASES and build_model_extended()."
    )


def infer_arch_from_filename(stem):
    """
    Try to guess the architecture from a checkpoint filename.
    e.g. 'best_rrdbnet_small' → 'rrdbnet_small'
         'ft_L1_srgan_df2k'   → 'srgan'
         'esrgan_finetune'     → 'esrgan'
    """
    stem = stem.lower()
    # Strip common prefixes
    for prefix in ('best_', 'ft_l1_', 'ft_vgg_', 'ft_', 'checkpoint_', 'epoch_'):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break

    candidates = sorted(ARCH_ALIASES.keys(), key=len, reverse=True)

    # Check BEFORE stripping suffix (catches 'ft_g', 'net_g', 'realesrgan_x4plus')
    for alias in candidates:
        if alias in stem:
            return ARCH_ALIASES[alias]

    # Strip common GAN suffixes and check again
    # e.g. 'ft_g' → 'ft' (bare generator, no arch name) → rrdbnet
    for suffix in ('_generator', '_gen', '_g'):
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break

    # Bare _G / empty after stripping = standalone generator checkpoint = RRDBNet
    if not stem or stem in ('ft', 'net', 'model'):
        return 'rrdbnet'

    for alias in candidates:
        if alias in stem:
            return ARCH_ALIASES[alias]

    return None


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                 COLLECT MODELS FROM EXTRA DIRECTORIES                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def parse_extra_dir_spec(spec):
    """
    Parse one --extra-dirs entry. Handles Windows absolute paths (C:/... or C:\\...).

    Supported formats:
        "LABEL:path/to/dir"              relative or Unix path
        "LABEL:C:\\path\\to\\dir"  Windows absolute path
        "LABEL:arch_name:path"           with explicit arch (relative/Unix)
        "LABEL:arch_name:C:\\path"     with explicit arch + Windows path

    A single-letter token after LABEL is always treated as a Windows drive
    letter, never as an arch name.
    """
    parts = spec.split(":")

    def _is_drive(s):
        return len(s) == 1 and s.isalpha()

    label = parts[0].strip()

    if len(parts) == 2:
        # LABEL:path  (relative or Unix)
        return label, None, Path(parts[1].strip())

    if len(parts) == 3:
        if _is_drive(parts[1].strip()):
            # LABEL:C:\path  — Windows absolute, no arch
            path_str = parts[1] + ":" + parts[2]
            return label, None, Path(path_str.strip())
        else:
            # LABEL:arch:relative_path
            return label, parts[1].strip().lower(), Path(parts[2].strip())

    # 4+ parts
    if _is_drive(parts[1].strip()):
        # LABEL:C:\long\path\with\colons  (rare but safe)
        path_str = ":".join(parts[1:])
        return label, None, Path(path_str.strip())

    # LABEL:arch:C:\path  or  LABEL:arch:C:\path\with\colons
    arch = parts[1].strip().lower()
    if _is_drive(parts[2].strip()):
        path_str = ":".join(parts[2:])
    else:
        path_str = ":".join(parts[2:])
    return label, arch, Path(path_str.strip())


def collect_models_from_dir(directory, label, arch_override, mode_tag):
    """
    Collect checkpoint(s) from a path. Supports:
      - Single file:  "LABEL:./runs/checkpoint_best.pt"  -> use that file only
      - Directory:    "LABEL:./runs/"                    -> smart selection (see below)

    Directory selection logic (priority order):
      1. Files matching *best*           -> use only these
      2. Files matching *final*/*last*   -> use only these
      3. Highest epoch_N                 -> only the latest epoch
      4. All .pth/.pt files              -> fallback
    """
    import re
    path = Path(directory)

    # Single file
    if path.is_file():
        if path.suffix not in ('.pth', '.pt'):
            print(f"  Warning: {path} is not a .pth/.pt file")
        arch = arch_override or infer_arch_from_filename(path.stem)
        return [{
            'name': f"{label}_{path.stem}", 'mode': mode_tag,
            'model_name': arch, 'path': path, 'type': 'dl', 'label': label,
        }]

    if not path.exists():
        print(f"  Warning: path not found: {path}")
        return []

    all_pth = sorted(path.glob("*.pth")) + sorted(path.glob("*.pt"))
    if not all_pth:
        all_pth = sorted(path.glob("**/*.pth")) + sorted(path.glob("**/*.pt"))
    if not all_pth:
        print(f"  Warning: no .pth/.pt files in {path}")
        return []

    # Priority 1: best
    best = [f for f in all_pth if "best" in f.stem.lower()]
    if best:
        selected, reason = best, "best checkpoint(s)"
    else:
        # Priority 2: final/last
        final = [f for f in all_pth if any(w in f.stem.lower() for w in ("final", "last"))]
        if final:
            selected, reason = final, "final/last checkpoint(s)"
        else:
            # Priority 3: highest epoch
            epoch_files = [(f, int(m.group(1)))
                           for f in all_pth
                           for m in [re.search(r"epoch[_\-]?(\d+)", f.stem.lower())]
                           if m]
            if epoch_files:
                max_ep = max(e for _, e in epoch_files)
                selected = [f for f, e in epoch_files if e == max_ep]
                reason = f"latest epoch ({max_ep})"
            else:
                selected, reason = all_pth, f"all {len(all_pth)} (no pattern found)"

    print(f"    -> {reason}: {[f.name for f in selected]}")
    return [
        {'name': f"{label}_{p.stem}", 'mode': mode_tag,
         'model_name': arch_override or infer_arch_from_filename(p.stem),
         'path': p, 'type': 'dl', 'label': label}
        for p in selected
    ]


def collect_finetune_output(finetune_dir):
    """
    Parse a finetune_output/ directory produced by finetune_ir.py.
    Files: ft_L1_{arch}_{domain}.pth and ft_VGG_{arch}_{domain}.pth
    The 'arch' is stored in the checkpoint metadata.
    """
    directory = Path(finetune_dir)
    if not directory.exists():
        print(f"  ⚠ finetune-dir not found: {directory}")
        return []
    
    models = []
    for pth in sorted(directory.glob("ft_*.pth")):
        stem = pth.stem
        # e.g. ft_L1_srgan_df2k_gray  →  mode=ft_L1, label=FT
        if stem.startswith("ft_L1_"):
            mode_tag = "FT_L1"
        elif stem.startswith("ft_VGG_"):
            mode_tag = "FT_VGG"
        else:
            mode_tag = "FT"
        
        models.append({
            'name':       f"FT_{stem}",
            'mode':       mode_tag,
            'model_name': None,   # will be read from checkpoint metadata
            'path':       pth,
            'type':       'dl',
            'label':      'FT',
        })
    
    return models


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     CLASSICAL METHODS                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def classical_denoise(img_01, method, sigma):
    if method == "bm3d":
        if not HAS_BM3D:
            return img_01
        out = bm3d_lib.bm3d(img_01.astype(np.float32), sigma_psd=sigma,
                            stage_arg=bm3d_lib.BM3DStages.ALL_STAGES)
        return np.clip(out, 0, 1)
    
    elif method == "nlm":
        img_u8 = (img_01 * 255).astype(np.uint8)
        h = int(sigma * 255 * 1.5)
        out = cv2.fastNlMeansDenoising(img_u8, None, h=h,
                                       templateWindowSize=7, searchWindowSize=21)
        return out.astype(np.float32) / 255.0
    
    elif method == "bilateral":
        img_u8 = (img_01 * 255).astype(np.uint8)
        out = cv2.bilateralFilter(img_u8, 9, sigma * 255 * 2.0, 75)
        return out.astype(np.float32) / 255.0
    
    elif method == "wiener":
        from scipy.signal import wiener as wiener_filter
        kernel_size = max(3, int(sigma * 10))
        if kernel_size % 2 == 0:
            kernel_size += 1
        out = wiener_filter(img_01, (kernel_size, kernel_size))
        return np.clip(out, 0, 1)
    
    return img_01


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     EVALUATION                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _to_tensor3ch(arr, device):
    t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return t.repeat(1, 3, 1, 1).to(device)


def compute_metrics(output_01, gt_01, niqe_m=None, brisque_m=None, device=None,
                    piqe_m=None, ilniqe_m=None):
    """PSNR + NIQE + BRISQUE + PIQE + IL-NIQE. All NR: lower = better."""
    mse = np.mean((output_01 - gt_01) ** 2)
    psnr = 10 * np.log10(1.0 / mse) if mse > 1e-10 else 100

    result = {'psnr': psnr, 'niqe': float('nan'), 'brisque': float('nan'),
              'piqe': float('nan'), 'ilniqe': float('nan')}

    if device is not None:
        try:
            t = _to_tensor3ch(output_01, device)
            for key, metric in [('niqe', niqe_m), ('brisque', brisque_m),
                                 ('piqe', piqe_m), ('ilniqe', ilniqe_m)]:
                if metric is not None:
                    try:
                        result[key] = metric(t).item()
                    except Exception:
                        pass
        except Exception:
            pass

    return result


@torch.no_grad()
def run_dl_inference(model, input_01, device, is_ffdnet=False):
    """
    Run a DL model on a full-resolution image.
    
    Handles two cases:
    - Standard 1-ch models (all our pretrained models): direct inference
    - 3-ch models (DEAL/NE): grayscale → repeat(3) → model → mean(channels)
    
    Pads to multiple of 8, runs model, crops back.
    """
    img = input_01.astype(np.float32)
    
    # Detect if model expects 3 channels (check first conv weight)
    is_3ch = _model_expects_3ch(model)
    
    if is_3ch:
        # Grayscale IR → 3-channel → model → mean back to grayscale
        t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)   # [1,1,H,W]
        t = t.repeat(1, 3, 1, 1).to(device)                   # [1,3,H,W]
    else:
        t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,H,W]
    
    h, w = t.shape[2:]
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
    
    # Standard forward
    raw = model(t, sigma=NOISE_SIGMA) if is_ffdnet else model(t)
    # Residual models (RealESRGAN): output = residual, clean = residual + noisy
    if getattr(model, 'RESIDUAL_OUTPUT', False):
        out = (raw + t).clamp(0, 1)
    else:
        out = raw
    
    if pad_h or pad_w:
        out = out[:, :, :h, :w]
    
    result = out.squeeze(0).cpu().numpy()  # [C,H,W] or [H,W]
    
    if is_3ch:
        result = result.mean(axis=0)       # [3,H,W] → [H,W]
    elif result.ndim == 3:
        result = result[0]                 # [1,H,W] → [H,W]
    
    return np.clip(result, 0, 1)


def _model_expects_3ch(model):
    """Detect if model's first conv expects 3 input channels."""
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            return module.in_channels == 3
    return False


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Mode A + C + Classical + Extra models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Extra directory format:
  "LABEL:path"            — arch inferred from checkpoint / filename
  "LABEL:arch:path"       — arch explicitly specified (overrides metadata)

Examples:
  --extra-dirs "ESRGAN:./esrgan_runs" "DEAL:rrdbnet:./deal_runs"
  --finetune-dir finetune_output
        """
    )
    parser.add_argument('--skip-classical', action='store_true',
                       help='Skip classical methods')
    parser.add_argument('--mode-a-dir', type=str,
                       default='pretrained_df2k_gray_noiseA',
                       help='Mode A directory (pretrained noise level A)')
    parser.add_argument('--mode-c-dir', type=str,
                       default='pretrained_df2k_gray_noiseC',
                       help='Mode C directory (pretrained noise level C)')
    parser.add_argument('--extra-dirs', nargs='+', default=[],
                       metavar='LABEL[:arch]:PATH',
                       help='Additional model directories to benchmark. '
                            'Format: "LABEL:path" or "LABEL:arch:path"')
    parser.add_argument('--finetune-dir', type=str, default=None,
                       help='Path to finetune_output/ from finetune_ir.py')
    parser.add_argument('--output', type=str,
                       default='benchmark_output/modes_AC_comparison.json',
                       help='Output JSON path')
    args = parser.parse_args()
    
    print("=" * 80)
    print("  Comprehensive Benchmark: Mode A + Mode C + Classical + Extra")
    print("=" * 80)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    print(f"  basicsr: {'✓' if HAS_BASICSR else '✗ (rrdbnet variants unavailable)'}")
    
    # ── Metrics ──
    # Load all NR-IQA metrics
    nr_metrics = {}
    if HAS_PYIQA:
        for mname in NR_METRIC_NAMES:
            try:
                nr_metrics[mname] = pyiqa.create_metric(mname, device=device)
                print(f"  ✓ {mname.upper()}")
            except Exception as e:
                print(f"  ⚠ {mname}: {e}")
    niqe_m    = nr_metrics.get('niqe')
    brisque_m = nr_metrics.get('brisque')
    piqe_m    = nr_metrics.get('piqe')
    ilniqe_m  = nr_metrics.get('ilniqe')
    
    # ── IR data ──
    config_path = Path("wavelet_config.json")
    if not config_path.exists():
        print("  ⚠ wavelet_config.json not found!")
        return
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pair_configs = cfg.get("pairs", [])
    
    print(f"\n  {len(pair_configs)} IR pairs")
    print("\n  Loading evaluation pairs...")
    eval_pairs = []
    for pc in pair_configs:
        f180 = load_bin_file(pc["path_180k"], HEIGHT, WIDTH, num_frames=999)
        r180 = f180 / pc["it_180k"]
        f150 = load_bin_file(pc["path_150k"], HEIGHT, WIDTH, num_frames=999)
        r150 = f150 / pc["it_150k"]
        
        single = fast_bpr(r180[0])
        dc_sub = single - DC_OFFSET
        gt_01 = display_to_01(np.mean(r150, axis=0))
        input_01 = display_to_01(dc_sub)
        
        eval_pairs.append({
            "name":     pc["name"],
            "input_01": input_01.astype(np.float32),
            "gt_01":    gt_01.astype(np.float32),
            "r180_all": r180,
            "n_frames": len(r180),
        })
        print(f"    ✓ {pc['name']} ({len(r180)} frames)")
    
    # ══════════════════════════════════════════════════════════════
    #  Collect all model descriptors
    # ══════════════════════════════════════════════════════════════
    
    all_models = []
    
    # ── Mode A / C — auto-detect if defaults not found ──
    mode_a_dir = Path(args.mode_a_dir)
    mode_c_dir = Path(args.mode_c_dir)
    auto_extras = []

    using_defaults = (args.mode_a_dir == 'pretrained_df2k_gray_noiseA' and
                      args.mode_c_dir == 'pretrained_df2k_gray_noiseC')

    if not mode_a_dir.exists() and not mode_c_dir.exists() and using_defaults:
        print("\n  Defaults not found — auto-detecting pretrained_* directories...")
        detected_a, detected_c, auto_extras = _auto_detect_dirs()
        if detected_a:
            mode_a_dir = detected_a
            print(f"  ✓ Mode A auto-detected: {mode_a_dir.name}")
        if detected_c:
            mode_c_dir = detected_c
            print(f"  ✓ Mode C auto-detected: {mode_c_dir.name}")
        if not detected_a and not detected_c:
            _show_available_pretrained_dirs()

    # ── Mode A ──
    if mode_a_dir.exists():
        for pth_file in sorted(mode_a_dir.glob("best_*.pth")):
            model_name = pth_file.stem.replace("best_", "")
            all_models.append({
                'name': f"ModeA_{model_name}",
                'mode': 'A',
                'model_name': model_name,
                'path': pth_file,
                'type': 'dl',
            })
        print(f"\n  Mode A: {sum(1 for m in all_models if m.get('mode')=='A')} models "
              f"← {mode_a_dir}")
    else:
        print(f"\n  ⚠ Mode A directory not found: {mode_a_dir}")
        _show_available_pretrained_dirs()

    # ── Mode C ──
    if mode_c_dir.exists():
        for pth_file in sorted(mode_c_dir.glob("best_*.pth")):
            model_name = pth_file.stem.replace("best_", "")
            all_models.append({
                'name': f"ModeC_{model_name}",
                'mode': 'C',
                'model_name': model_name,
                'path': pth_file,
                'type': 'dl',
            })
        print(f"  Mode C: {sum(1 for m in all_models if m.get('mode')=='C')} models "
              f"← {mode_c_dir}")
    else:
        print(f"  ⚠ Mode C directory not found: {mode_c_dir}")
    
    # ── Auto-detected extras (from pretrained_* scan) ──
    for label, extra_path in auto_extras:
        models = collect_models_from_dir(extra_path, label, None, label)
        all_models.extend(models)
        print(f"  {label}: {len(models)} models ← {extra_path} (auto-detected)")

    # ── Extra directories (ESRGAN, RealESRGAN, DEAL, …) ──
    for spec in args.extra_dirs:
        try:
            label, arch_override, extra_path = parse_extra_dir_spec(spec)
        except Exception as e:
            print(f"  ⚠ Cannot parse --extra-dirs entry '{spec}': {e}")
            continue
        
        models = collect_models_from_dir(extra_path, label, arch_override, label)
        all_models.extend(models)
        print(f"  {label}: {len(models)} models ← {extra_path}"
              + (f" [arch forced: {arch_override}]" if arch_override else ""))
    
    # ── finetune_output/ directory ──
    if args.finetune_dir:
        ft_models = collect_finetune_output(args.finetune_dir)
        all_models.extend(ft_models)
        print(f"  Finetune: {len(ft_models)} models ← {args.finetune_dir}")
    
    # ── Classical methods ──
    # Temporal averaging — key IR baseline
    for n in [2, 5, 10, 30, 100]:
        all_models.append({'name': f"TemporalAvg_N{n:03d}",
                           'type': 'temporal_avg', 'n_frames': n})

    if not args.skip_classical:
        classical_configs = [
            ("Classical_BM3D_0.10",    "bm3d",      0.10),
            ("Classical_NLM_10",       "nlm",        10/255),
            ("Classical_Bilateral_30", "bilateral",  30/255),
            ("Classical_Wiener_0.10",  "wiener",     0.10),
        ]
        for name, method, sigma in classical_configs:
            all_models.append({
                'name': name, 'method': method, 'sigma': sigma, 'type': 'classical',
            })
        print(f"  Classical: {len(classical_configs)} methods")
    
    if not all_models:
        print("\n  ⚠ No models to benchmark! Check your paths.")
        return
    
    print(f"\n  Total: {len(all_models)} configurations to evaluate")
    
    # ══════════════════════════════════════════════════════════════
    #  Run benchmark
    # ══════════════════════════════════════════════════════════════
    
    print(f"\n  Running benchmark...\n")
    all_results = []
    t_total = time.time()
    
    for idx, model_cfg in enumerate(all_models):
        cfg_name = model_cfg['name']
        print(f"  [{idx+1}/{len(all_models)}] {cfg_name}")
        
        # ── Classical ──
        if model_cfg['type'] == 'classical':
            scores = []
            for ep in eval_pairs:
                output_01 = classical_denoise(ep["input_01"], model_cfg['method'], model_cfg['sigma'])
                s = compute_metrics(output_01, ep["gt_01"], niqe_m, brisque_m, device, piqe_m, ilniqe_m)
                scores.append(s)
            
            result = {
                'name': cfg_name,
                'mode': 'Classical',
                'psnr':    float(np.mean([s['psnr'] for s in scores])),
                'niqe':    float(np.nanmean([s['niqe'] for s in scores])),
                'brisque': float(np.nanmean([s['brisque'] for s in scores])),
            }
            all_results.append(result)
            print(f"    PSNR={result['psnr']:.2f} NIQE={result['niqe']:.2f} "
                  f"BRISQ={result['brisque']:.1f}")
            continue

        # ── Temporal Averaging ──
        if model_cfg['type'] == 'temporal_avg':
            n = model_cfg['n_frames']
            scores = []
            for ep in eval_pairs:
                n_use = min(n, ep['n_frames'])
                avg_rate  = np.mean(ep['r180_all'][:n_use], axis=0)
                output_01 = display_to_01(avg_rate).astype(np.float32)
                s = compute_metrics(output_01, ep["gt_01"],
                                    niqe_m, brisque_m, device, piqe_m, ilniqe_m)
                scores.append(s)
            result = {
                'name': cfg_name, 'mode': 'Temporal',
                'psnr':    float(np.mean([s['psnr'] for s in scores])),
                'niqe':    float(np.nanmean([s['niqe'] for s in scores])),
                'brisque': float(np.nanmean([s['brisque'] for s in scores])),
                'piqe':    float(np.nanmean([s.get('piqe',   float('nan')) for s in scores])),
                'ilniqe':  float(np.nanmean([s.get('ilniqe', float('nan')) for s in scores])),
            }
            all_results.append(result)
            print(f"    N={n:3d} → PSNR={result['psnr']:.2f} dB")
            continue

        # ── Deep Learning ──
        try:
            # 1. Load checkpoint (flexible format)
            state_dict, metadata = load_checkpoint_flexible(model_cfg['path'], device)
            
            # 2. Determine architecture
            arch = (
                metadata.get('arch')                            # checkpoint knows best
                or metadata.get('model_name')                   # alternative key
                or model_cfg.get('model_name')                  # CLI override or filename
                or infer_arch_from_filename(model_cfg['path'].stem)
            )
            
            if arch is None:
                print(f"    ⚠ Cannot determine architecture for {model_cfg['path'].name}. "
                      f"Use 'LABEL:arch:path' format to specify it explicitly. Skipping.")
                continue
            
            # 3. Build model
            model, n_params = build_model_extended(arch, device)
            
            # 4. Load weights — try strict=True first, then strict=False
            try:
                model.load_state_dict(state_dict, strict=True)
            except RuntimeError as e_strict:
                print(f"    ⚠ strict load failed ({e_strict}), trying strict=False...")
                missing, unexpected = model.load_state_dict(state_dict, strict=False)
                if missing:
                    print(f"      Missing keys: {missing[:5]}{'...' if len(missing)>5 else ''}")
                if unexpected:
                    print(f"      Unexpected keys: {unexpected[:5]}{'...' if len(unexpected)>5 else ''}")
            
            model.eval()
            
            is_ffdnet = ('ffdnet' in arch.lower())
            print(f"    arch={arch} | {n_params:,} params "
                  + (f"| from checkpoint metadata" if metadata.get('arch') else ""))
            
            # 5. Evaluate on all IR pairs
            scores = []
            with torch.no_grad():
                for ep in eval_pairs:
                    output_01 = run_dl_inference(model, ep["input_01"], device, is_ffdnet)
                    s = compute_metrics(output_01, ep["gt_01"], niqe_m, brisque_m, device, piqe_m, ilniqe_m)
                    scores.append(s)
            
            result = {
                'name':    cfg_name,
                'mode':    model_cfg.get('mode', 'Extra'),
                'arch':    arch,
                'label':   model_cfg.get('label', ''),
                'psnr':    float(np.mean([s['psnr'] for s in scores])),
                'niqe':    float(np.nanmean([s['niqe'] for s in scores])),
                'brisque': float(np.nanmean([s['brisque'] for s in scores])),
            }
            # Copy useful metadata
            for k in ('domain', 'val_psnr', 'epoch'):
                if k in metadata:
                    result[k] = metadata[k]
            
            all_results.append(result)
            print(f"    PSNR={result['psnr']:.2f} NIQE={result['niqe']:.2f} "
                  f"BRISQ={result['brisque']:.1f}")
            
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        except Exception as e:
            print(f"    ⚠ Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # ══════════════════════════════════════════════════════════════
    #  Results table
    # ══════════════════════════════════════════════════════════════
    
    if not all_results:
        print("\n  ⚠ No results collected.")
        return
    
    # Sort by PSNR (primary) — perceptual score removed (not a standard metric)
    
    total_time = (time.time() - t_total) / 60
    print(f"\n{'='*90}")
    print(f"  ✅ COMPLETE — {total_time:.1f} min | {len(all_results)} results")
    print(f"{'='*90}")
    
    # Sort by PSNR descending
    all_results.sort(key=lambda x: x['psnr'], reverse=True)
    
    print(f"\n  {'#':<3} {'Name':<40} {'Mode':^10} {'PSNR':>6} "
          f"{'NIQE↓':>6} {'BRISQ↓':>6} {'PIQE↓':>6} {'ILNIQE↓':>8}")
    print(f"  {'─'*85}")
    
    for i, r in enumerate(all_results):
        perc = f"{r['perceptual']:.3f}" if 'perceptual' in r else "  N/A"
        print(f"  {i+1:<3} {r['name']:<40} {r.get('mode','?'):^10} "
              f"{r['psnr']:>6.2f} {r['niqe']:>6.2f} {r['brisque']:>6.1f} "
              f"{r.get('piqe', float('nan')):>6.1f} {r.get('ilniqe', float('nan')):>8.2f}")
    
    # Best per mode / label
    print(f"\n{'='*90}")
    print("  Best per group (by PSNR):")
    print(f"{'='*90}")
    all_modes = sorted(set(r.get('mode', 'N/A') for r in all_results))
    for mode in all_modes:
        group = [r for r in all_results if r.get('mode') == mode]
        if group:
            best = group[0]  # already sorted by PSNR
            print(f"  {mode:<15}: {best['name']:<40} {best['psnr']:.2f} dB")
    
    # Save
    out_path = Path(args.output)
    out_path.parent.mkdir(exist_ok=True)
    
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "results":   all_results,
            "n_pairs":   len(eval_pairs),
            "modes":     all_modes,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, f, indent=2, ensure_ascii=False, default=float)
    
    print(f"\n  Saved: {out_path}")
    print("  Done!\n")


def _show_available_pretrained_dirs():
    available = sorted(Path(".").glob("pretrained_*"))
    if available:
        print("  Available pretrained directories:")
        for d in available:
            count = len(
                [f for f in d.glob("*.pth") if "best" in f.stem.lower()] +
                [f for f in d.glob("*.pt")  if "best" in f.stem.lower()])
            print(f"    {d.name}  ({count} models)")
        print("  Use --mode-a-dir / --mode-c-dir to point to them.")


def _auto_detect_dirs():
    """
    Scan pretrained_* directories and auto-assign Mode A / Mode C
    based on name patterns. Returns (mode_a, mode_c, extras).
    extras = list of (label, path) for everything else.
    """
    # Auto-detection scans ONLY pretrained_* directories.
    # Other dirs (deal, esrgan, realesrgan, checkpoints_*) must be
    # passed explicitly via --extra-dirs to avoid collecting epoch checkpoints.
    candidates = sorted(d for d in Path(".").glob("pretrained_*") if d.is_dir())
    mode_a, mode_c = None, None
    extras = []

    for d in candidates:
        n = d.name.lower()
        # Count only "best" files — resume checkpoints (checkpoint_*.pth)
        # should not cause a directory to be included in the benchmark.
        # checkpoint_best.pt is included because "best" is in the name.
        best_files = (
            [f for f in d.glob("*.pth") if "best" in f.stem.lower()] +
            [f for f in d.glob("*.pt")  if "best" in f.stem.lower()]
        )
        count = len(best_files)
        if count == 0:
            continue
        # Model-specific dirs (deal, esrgan, srgan, etc.) always go to extras
        # even if their name contains modeA/modeC
        model_specific = any(m in n for m in (
            'deal', 'esrgan', 'realesrgan', 'srgan', 'cyclegan',
            'dncnn', 'ffdnet', 'nafnet', 'restormer', 'swinir', 'rrdb'))

        is_mode_a = (not model_specific and
                     any(p in n for p in ("noisea", "noisemodea", "noise_a", "mode_a", "modea")))
        is_mode_c = (not model_specific and
                     any(p in n for p in ("noisec", "noisemodec", "noise_c", "mode_c", "modec")))

        if is_mode_a:
            if mode_a is None:
                mode_a = d
            else:
                extras.append((d.name.upper().replace("-","_"), d))
        elif is_mode_c:
            if mode_c is None:
                mode_c = d
            else:
                extras.append((d.name.upper().replace("-","_"), d))
        else:
            extras.append((d.name.upper().replace("-","_"), d))

    return mode_a, mode_c, extras


if __name__ == "__main__":
    main()
