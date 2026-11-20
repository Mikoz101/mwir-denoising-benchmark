"""
=============================================================================
  Optimized Pretraining — All 16 Architectures + 3 Noise Modes
  
  Trains all 16 architectures with balanced speed + efficiency:
  ✓ Mixed Precision (AMP) - 2x speedup
  ✓ In-Memory Dataset - 2x speedup  
  ✓ Batch 64 (2x original) - Good speed without GPU bottleneck
  ✓ 64px patches - Fast training
  ✓ Multi-dataset support (df2k + flir + ...)
  ✓ THREE NOISE MODES for comparison (A/B/C)
  
  Total speedup: ~5x vs original code!
  
  ══════════════════════════════════════════════════════════════════════════
  NOISE MODES - For Comparative Study
  ══════════════════════════════════════════════════════════════════════════
  
  Mode A: Strong Gaussian (10%)
    - Standard in denoising literature
    - σ = 25/255 ≈ 0.098 (10%)
    - Used in our BEST result: 37.85dB pretrain → 30.06dB fine-tune
    - Good for GANs (clear discriminable signal)
  
  Mode B: Weak Gaussian (0.7%)  
    - Matches real IR sensor noise LEVEL
    - σ = 0.007 (0.7%)
    - Pure Gaussian, no FPN structure
    - Tests: Does weaker noise help or hurt?
  
  Mode C: Realistic FPN + Gaussian
    - Most realistic for IR sensors
    - 84% FPN (row/column patterns) + 16% Gaussian
    - Total σ ≈ 0.007 (0.7%)
    - Tests: Does structure matter?
  
  CRITICAL: Each noise mode saves to SEPARATE directory to prevent overwriting!
    - Mode A → pretrained_df2k_noiseA/
    - Mode B → pretrained_df2k_noiseB/
    - Mode C → pretrained_df2k_noiseC/
  
  ══════════════════════════════════════════════════════════════════════════
  
  Performance with Batch 64:
  - Speed: ~70-80s/epoch (vs 50s baseline, 136s with batch 96)
  - VRAM: ~2.5-3.5GB (40-60% of 6GB)
  - GPU: 90-100% utilization
  - Quality: Good for pretraining (fine-tune on 128px later)
  
  Models: DnCNN, FFDNet, SRResNet/SRGAN, HetSRWGAN, CycleGAN,
          Restormer, NAFNet, N2V_UNet, RRDBNet/ESRGAN, SwinIR
  
  Hardware: Optimized for 6GB VRAM (RTX 4050)
  
  שימוש:
      # Default: Mode A (10% Gaussian - our best)
      python pretrain_df2k_optimized_full.py --in-memory --data df2k_gray --epochs 30
      
      # Mode B: Weak Gaussian (0.7%)
      python pretrain_df2k_optimized_full.py --in-memory --data df2k_gray --noise-mode B --epochs 30
      
      # Mode C: Realistic FPN+Gaussian
      python pretrain_df2k_optimized_full.py --in-memory --data df2k_gray --noise-mode C --epochs 30
      
      # Multiple datasets with noise mode
      python pretrain_df2k_optimized_full.py --in-memory --data df2k_gray flir_gray --noise-mode A --epochs 30
      
      # Single model test
      python pretrain_df2k_optimized_full.py --model dncnn --noise-mode B --epochs 10
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast, GradScaler  # ← Updated for PyTorch 2.0+
from pathlib import Path
import time
import json
import random
import argparse
import os
import subprocess
import threading
import queue

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║              PREFETCH LOADER — אפס GPU idle בין batches                 ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class PrefetchLoader:
    """
    עוטף DataLoader ומעביר את הbatch הבא לGPU ב-thread רקע,
    בזמן שהGPU עובד על הbatch הנוכחי.
    מונע GPU idle שנגרם מ-num_workers=0 בWindows.
    """
    def __init__(self, loader, device, queue_size=3):
        self.loader     = loader
        self.device     = device
        self.queue_size = queue_size

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        q      = queue.Queue(maxsize=self.queue_size)
        _DONE  = object()  # sentinel

        def producer():
            try:
                for batch in self.loader:
                    if isinstance(batch, torch.Tensor):
                        batch = batch.to(self.device, non_blocking=True)
                    elif isinstance(batch, (list, tuple)):
                        batch = tuple(
                            t.to(self.device, non_blocking=True)
                            if isinstance(t, torch.Tensor) else t
                            for t in batch
                        )
                    q.put(batch)
            finally:
                q.put(_DONE)

        t = threading.Thread(target=producer, daemon=True)
        t.start()
        while True:
            item = q.get()
            if item is _DONE:
                break
            yield item
        t.join()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║              GPU NOISE + GPU AUGMENTATION                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def add_noise_batch_gpu(clean_batch, noise_mode, device):
    """
    מחשב רעש על GPU לכל הbatch בבת אחת — vectorized, מהיר מאוד.
    clean_batch: (B, 1, H, W) float32 על GPU, ערכים ב-[0,1]
    מחזיר: noisy_batch (B, 1, H, W) על GPU
    """
    B, C, H, W = clean_batch.shape

    if noise_mode == 'A':
        sigma = 25.0 / 255.0
        noise = torch.randn(B, C, H, W, device=device) * sigma

    elif noise_mode == 'B':
        sigma = 0.007
        noise = torch.randn(B, C, H, W, device=device) * sigma

    elif noise_mode == 'C':
        sigma = 0.05
        fpn_row = torch.randn(B, C, H, 1, device=device) * sigma * (0.42 ** 0.5)
        fpn_col = torch.randn(B, C, 1, W, device=device) * sigma * (0.42 ** 0.5)
        temporal = torch.randn(B, C, H, W, device=device) * sigma * (0.16 ** 0.5)
        noise = fpn_row + fpn_col + temporal

    else:
        raise ValueError(f"Unknown noise_mode: {noise_mode}")

    return (clean_batch + noise).clamp(0.0, 1.0)


# sigma per mode — for FFDNet sigma input
FFDNET_SIGMA_BY_MODE = {
    'A': 25.0 / 255.0,
    'B': 0.007,
    'C': 0.05,
}


def gpu_augment_batch(batch):
    """
    Augmentation על GPU לכל הbatch בפעולה אחת.
    במקום per-sample numpy ops בـ__getitem__.
    """
    if random.random() > 0.5:
        batch = torch.flip(batch, dims=[3])   # horizontal flip
    if random.random() > 0.5:
        batch = torch.flip(batch, dims=[2])   # vertical flip
    k = random.randint(0, 3)
    if k:
        batch = torch.rot90(batch, k, dims=[2, 3])
    return batch

# Import all architectures from benchmark
from benchmark_all import (
    DnCNN, FFDNet, HetSRWGAN_Generator, SRResNet,
    CycleGAN_Generator, RestormerLite, NAFNetLite, N2V_UNet,
)

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.archs.swinir_arch import SwinIR
    HAS_BASICSR = True
except ImportError:
    HAS_BASICSR = False


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     CONFIGURATION - OPTIMAL SPEED                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

# ══════════════════════════════════════════════════════════════════════════════
# Three Noise Modes for Comparison
# ══════════════════════════════════════════════════════════════════════════════

def create_noise_mode_A(shape):
    """
    Mode A: Strong Gaussian (25/255 ≈ 10%)
    
    - Standard in denoising literature
    - What df2k pretrain originally used  
    - Works well for GANs (clear discriminable signal)
    - Used in our best result (37.85dB pretrain → 30.06dB fine-tune)
    """
    sigma = 25.0 / 255.0  # 0.098 ≈ 10%
    return np.random.randn(*shape).astype(np.float32) * sigma


def create_noise_mode_B(shape):
    """
    Mode B: Weak Gaussian (0.7%)
    
    - Matches real IR sensor noise LEVEL
    - σ_total ≈ 0.007 from analysis
    - Pure Gaussian (no FPN structure)
    - Tests: does weaker noise help or hurt?
    """
    sigma = 0.007  # 0.7% - matches real IR
    return np.random.randn(*shape).astype(np.float32) * sigma


def create_noise_mode_C(shape):
    """
    Mode C: Medium noise with FPN structure
    
    - 5% noise level (σ=0.05, intermediate between A and B)
    - 84% FPN (structured row/column patterns)
    - 16% Gaussian (temporal noise)
    - Tests: does FPN structure help at moderate noise level?
    
    Variance breakdown:
    - Total variance: σ²_total = 0.05² = 0.0025
    - Temporal (16%): 0.0025 × 0.16 = 0.0004
    - FPN rows (42%): 0.0025 × 0.42 = 0.00105
    - FPN cols (42%): 0.0025 × 0.42 = 0.00105
    """
    h, w = shape
    sigma_total = 0.05  # 5% noise (12.75/255)
    
    # Component 1: Temporal Gaussian (16% of variance)
    temporal_sigma = sigma_total * np.sqrt(0.16)
    temporal = np.random.randn(h, w).astype(np.float32) * temporal_sigma
    
    # Component 2: FPN row patterns (42% of variance)
    fpn_sigma_row = sigma_total * np.sqrt(0.42)
    row_pattern = np.random.randn(h, 1).astype(np.float32) * fpn_sigma_row
    fpn_row = np.tile(row_pattern, (1, w))
    
    # Component 3: FPN column patterns (42% of variance)
    fpn_sigma_col = sigma_total * np.sqrt(0.42)
    col_pattern = np.random.randn(1, w).astype(np.float32) * fpn_sigma_col
    fpn_col = np.tile(col_pattern, (h, 1))
    
    return temporal + fpn_row + fpn_col


# Legacy constant for backwards compatibility
NOISE_SIGMA = 25.0 / 255.0
PATCH_SIZE = 64   # Fast training patches
BATCH_SIZE = 64   # ← Sweet spot: 2x original, good speed/VRAM balance
LR = 2e-4
NUM_WORKERS = 2
DEFAULT_EPOCHS = 10
ACCUMULATION_STEPS = 1

# Model configurations - optimized for 64px patches, batch 64
# Expected: ~70-80s/epoch (vs 50s baseline, 136s with batch 96, 346s with 128px)
# VRAM usage: ~2.5-3.5GB depending on model
MODEL_CONFIGS = [
    # CNN denoisers
    ("dncnn",           1.5),  # ~75s/epoch × 50 = 3,750s = 1.0h
    ("dncnn_small",     0.9),  # ~60s/epoch
    ("ffdnet",          1.5),
    
    # GAN generators
    ("srgan",           2.5),  # ~95s/epoch
    ("srgan_small",     1.3),
    ("hetsrwgan",       2.2),
    ("hetsrwgan_small", 1.3),
    ("cyclegan",        2.0),
    
    # Transformers
    ("restormer",       3.5),  # ~120s/epoch
    ("restormer_small", 2.0),
    
    # NAFNet
    ("nafnet",          1.5),
    ("nafnet_small",    0.9),
    ("nafnet_faithful",       2.0),   # official NAFNet, nafnet_faithful.py (15/11)
    ("nafnet_faithful_small", 1.0),
    ("ffdnet_faithful",          1.5),   # faithful_models.py (15/11)
    ("restormer_faithful",       3.0),
    ("restormer_faithful_small", 1.5),
    ("hetsrwgan_faithful",       2.0),
    ("hetsrwgan_faithful_small", 1.0),
    
    # Self-supervised
    ("n2v_unet",        1.3),
]

BASICSR_CONFIGS = [
    ("rrdbnet_small", 1.5),
    ("rrdbnet",       5.5),  # heavy
    ("swinir_small",  4.8),  # heavy
    ("swinir_large",  7.0),  # heavy - embed_dim=180
]


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                 IN-MEMORY DATASET (OPTIMIZED)                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class InMemoryDF2KDataset(Dataset):
    """
    In-Memory Dataset - loads all images into RAM once!
    Data loading: 1500ms → 10ms (150x speedup!)
    
    Supports multiple data directories - combines all into single dataset.
    Supports three noise modes: A (10%), B (0.7%), C (FPN+Gaussian).
    """
    
    def __init__(self, data_dirs, patch_size=PATCH_SIZE, noise_mode='A', 
                 augment=True, limit=None):
        # Handle single directory or list of directories
        if isinstance(data_dirs, (str, Path)):
            data_dirs = [data_dirs]
        
        self.patch_size = patch_size
        self.noise_mode = noise_mode
        self.augment = augment
        
        # Select noise generation function
        if noise_mode == 'A':
            self.noise_fn = create_noise_mode_A
            noise_desc = "10% Gaussian (standard)"
        elif noise_mode == 'B':
            self.noise_fn = create_noise_mode_B
            noise_desc = "0.7% Gaussian (matched level)"
        elif noise_mode == 'C':
            self.noise_fn = create_noise_mode_C
            noise_desc = "0.7% FPN+Gaussian (realistic)"
        else:
            raise ValueError(f"Unknown noise_mode: {noise_mode}. Use A, B, or C.")
        
        print(f"  📥 Loading images into RAM from {len(data_dirs)} dataset(s)...")
        print(f"  🔊 Noise mode: {noise_mode} ({noise_desc})")
        
        self.images = []
        self.source_tags = []  # Track which dataset each image came from
        total_loaded = 0
        
        for data_dir in data_dirs:
            data_dir = Path(data_dir)
            if not data_dir.exists():
                print(f"    ⚠ Skipping {data_dir} - not found")
                continue
            
            files = sorted(data_dir.glob("*.npy"))
            if not files:
                print(f"    ⚠ Skipping {data_dir} - no .npy files")
                continue
            
            dataset_name = data_dir.name
            n_before = len(self.images)
            
            for i, f in enumerate(files):
                # Apply global limit across all datasets
                if limit and total_loaded >= limit:
                    break
                    
                try:
                    img = np.load(f)
                    if img.shape[0] >= patch_size and img.shape[1] >= patch_size:
                        # Normalize to [0,1] - handle both uint8 and float32
                        if img.dtype == np.uint8:
                            img = img.astype(np.float32) / 255.0
                        elif img.max() > 1.0:
                            # If float but not normalized, normalize
                            img = img.astype(np.float32) / 255.0
                        else:
                            img = img.astype(np.float32)
                        
                        self.images.append(img)
                        self.source_tags.append(dataset_name)
                        total_loaded += 1
                    
                    if (i + 1) % 1000 == 0:
                        print(f"      {dataset_name}: {i+1}/{len(files)}...")
                except Exception as e:
                    pass
            
            n_loaded = len(self.images) - n_before
            print(f"    ✓ {dataset_name}: {n_loaded} images loaded")
        
        print(f"  ✅ Total: {len(self.images)} images in RAM!")
        
        # Diagnostic: check data range
        if self.images:
            sample = self.images[0]
            print(f"  📊 Data range check: shape={sample.shape}, dtype={sample.dtype}, "
                  f"range=[{sample.min():.3f}, {sample.max():.3f}]")
        
        self.crops_per_image = 3  # ← 3 crops per image (64px patches)
        
    def __len__(self):
        return len(self.images) * self.crops_per_image
    
    def __getitem__(self, idx):
        img_idx = idx % len(self.images)
        img = self.images[img_idx]  # ← Fast! Already in RAM
        
        h, w = img.shape
        ps = self.patch_size
        
        # Random crop
        y = random.randint(0, h - ps)
        x = random.randint(0, w - ps)
        clean = img[y:y+ps, x:x+ps].copy()
        
        # NOTE: augmentation + noise moved to GPU (gpu_augment_batch + add_noise_batch_gpu)
        # returning clean only — training loop adds noise on GPU
        clean = clean.astype(np.float32)
        return torch.from_numpy(clean).unsqueeze(0)


class DF2KGrayDataset(Dataset):
    """
    Standard lazy-loading dataset (fallback if not enough RAM).
    """
    
    def __init__(self, data_dir, patch_size=PATCH_SIZE, sigma=NOISE_SIGMA, augment=True):
        self.data_dir = Path(data_dir)
        self.files = sorted(self.data_dir.glob("*.npy"))
        if not self.files:
            raise ValueError(f"No .npy files in {data_dir}")
        
        # Filter valid files
        valid = []
        for f in self.files:
            try:
                arr = np.load(f, mmap_mode='r')
                if arr.shape[0] >= patch_size and arr.shape[1] >= patch_size:
                    valid.append(f)
            except:
                pass
        
        self.files = valid
        self.patch_size = patch_size
        self.sigma = sigma
        self.augment = augment
        self.crops_per_image = 3  # ← 3 crops (64px patches)
        
        print(f"    {len(self.files)} valid images (lazy loading)")
    
    def __len__(self):
        return len(self.files) * self.crops_per_image
    
    def __getitem__(self, idx):
        img_idx = idx % len(self.files)
        img = np.load(self.files[img_idx])
        
        # Normalize to [0,1]
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0
        elif img.max() > 1.0:
            img = img.astype(np.float32) / 255.0
        else:
            img = img.astype(np.float32)
        
        h, w = img.shape
        ps = self.patch_size
        y = random.randint(0, h - ps)
        x = random.randint(0, w - ps)
        
        clean = img[y:y+ps, x:x+ps].copy()
        
        # NOTE: augmentation + noise moved to GPU (gpu_augment_batch + add_noise_batch_gpu)
        # returning clean only — training loop adds noise on GPU
        return torch.from_numpy(clean.astype(np.float32)).unsqueeze(0)


class DF2KGrayValDataset(Dataset):
    """
    Validation set — fixed center crops from last N images per dataset.
    Supports multiple data directories and three noise modes.
    Uses fixed random seed for reproducible validation.
    """
    
    def __init__(self, data_dirs=None, images=None, patch_size=PATCH_SIZE, 
                 noise_mode='A', n_val_per_dir=50):
        self.patches_noisy = []
        self.patches_clean = []
        
        # Select noise generation function
        if noise_mode == 'A':
            noise_fn = create_noise_mode_A
        elif noise_mode == 'B':
            noise_fn = create_noise_mode_B
        elif noise_mode == 'C':
            noise_fn = create_noise_mode_C
        else:
            raise ValueError(f"Unknown noise_mode: {noise_mode}")
        
        if images is not None:
            # In-memory mode: use provided images (already normalized)
            # Take n_val_per_dir from the end
            val_images = images[-n_val_per_dir:] if len(images) > n_val_per_dir else images
        else:
            # Lazy mode: load from disk and normalize
            if isinstance(data_dirs, (str, Path)):
                data_dirs = [data_dirs]
            
            val_images = []
            for data_dir in data_dirs:
                data_dir = Path(data_dir)
                if not data_dir.exists():
                    continue
                    
                files = sorted(data_dir.glob("*.npy"))
                # Take last n_val_per_dir files from this directory
                val_files = files[-n_val_per_dir:] if len(files) > n_val_per_dir else files
                
                for f in val_files:
                    img = np.load(f)
                    # Normalize to [0,1]
                    if img.dtype == np.uint8:
                        img = img.astype(np.float32) / 255.0
                    elif img.max() > 1.0:
                        img = img.astype(np.float32) / 255.0
                    else:
                        img = img.astype(np.float32)
                    val_images.append(img)
        
        # Create fixed validation patches with selected noise mode
        # Use fixed seed to make validation noise deterministic
        for i, img in enumerate(val_images):
            if img.shape[0] < patch_size or img.shape[1] < patch_size:
                continue
            h, w = img.shape
            y = (h - patch_size) // 2
            x = (w - patch_size) // 2
            clean = img[y:y+patch_size, x:x+patch_size].astype(np.float32)
            
            # Generate noise with fixed seed for reproducibility
            np.random.seed(42 + i)  # Unique seed per patch
            noise = noise_fn(clean.shape)
            np.random.seed()  # Reset to random state
            
            noisy = np.clip(clean + noise, 0, 1).astype(np.float32)
            self.patches_noisy.append(noisy)
            self.patches_clean.append(clean)
    
    def __len__(self):
        return len(self.patches_noisy)
    
    def __getitem__(self, idx):
        return (torch.from_numpy(self.patches_noisy[idx]).unsqueeze(0),
                torch.from_numpy(self.patches_clean[idx]).unsqueeze(0))


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     MODEL BUILDER                                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def build_model(name, device):
    """Build model by name. Returns (model, n_params)."""
    
    if name == 'dncnn':
        m = DnCNN(1, 1, 64, 17)
    elif name == 'dncnn_small':
        m = DnCNN(1, 1, 32, 10)
    elif name == 'ffdnet':
        m = FFDNet(1, 64, 15)
    elif name == 'srgan':
        m = SRResNet(1, 1, 64, 16)
    elif name == 'srgan_small':
        m = SRResNet(1, 1, 32, 8)
    elif name == 'hetsrwgan':
        m = HetSRWGAN_Generator(1, 1, 64, 8)
    elif name == 'hetsrwgan_small':
        m = HetSRWGAN_Generator(1, 1, 32, 4)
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
    elif name == 'n2v_unet':
        m = N2V_UNet(1, 1, base=32)
    elif name == 'rrdbnet_small' and HAS_BASICSR:
        m = RRDBNet(num_in_ch=1, num_out_ch=1, num_feat=32, num_block=6,
                    num_grow_ch=16, scale=1)
    elif name == 'rrdbnet' and HAS_BASICSR:
        m = RRDBNet(num_in_ch=1, num_out_ch=1, num_feat=64, num_block=23,
                    num_grow_ch=32, scale=1)
    elif name == 'swinir_small' and HAS_BASICSR:
        m = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8,
                   img_range=1.0, depths=[4,4,4,4], heads=[4,4,4,4],
                   embed_dim=60, mlp_ratio=2, upsampler='',
                   resi_connection='1conv')
    elif name == 'swinir_large' and HAS_BASICSR:
        m = SwinIR(upscale=1, in_chans=1, img_size=64, window_size=8,
                   img_range=1.0, depths=[6,6,6,6], heads=[6,6,6,6],
                   embed_dim=180, mlp_ratio=2, upsampler='',
                   resi_connection='1conv',
                   use_checkpoint=True)  # ← חייב להיות בconstructor, לא אחרי
    else:
        raise ValueError(f"Unknown model: {name}")
    
    m = m.to(device)
    n = sum(p.numel() for p in m.parameters())
    return m, n


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                 GPU MONITORING                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def get_gpu_status():
    """Get compact GPU status string."""
    try:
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
# ║               TRAINING WITH AMP (OPTIMIZED)                             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def train_one_epoch_amp(model, loader, optimizer, scaler, device,
                        is_ffdnet=False, noise_mode='A'):
    """
    Training loop — כל האופטימיזציות:
    ✓ GPU noise (add_noise_batch_gpu) — במקום CPU per-sample
    ✓ GPU augmentation (gpu_augment_batch) — במקום CPU per-sample
    ✓ אפס .item() בלולאה — צבירה על GPU tensor → sync אחד בסוף
    ✓ AMP autocast
    ✓ zero_grad(set_to_none=True) — מהיר יותר מ-zero_grad()
    ✓ PrefetchLoader (מחוץ לפונקציה) — batch הבא מועבר לGPU ב-thread רקע
    """
    model.train()
    device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    accumulation_steps = ACCUMULATION_STEPS
    ffdnet_sigma = FFDNET_SIGMA_BY_MODE.get(noise_mode, NOISE_SIGMA)

    # צבירה על GPU — אפס CPU-GPU sync בתוך הלולאה
    loss_accum = torch.zeros(1, device=device)
    n = 0

    for i, clean in enumerate(loader):
        # clean כבר על GPU (PrefetchLoader העביר אותו)
        # אם לא — העבר (fallback)
        if clean.device != device:
            clean = clean.to(device, non_blocking=True)

        # 1. GPU augmentation — כל הbatch בפעולה אחת
        clean = gpu_augment_batch(clean)

        # 2. GPU noise — vectorized, אפס CPU
        noisy = add_noise_batch_gpu(clean, noise_mode, device)

        # 3. AMP forward + loss
        with autocast(device_type=device_type):
            output = model(noisy, sigma=ffdnet_sigma) if is_ffdnet else model(noisy)
            loss = F.l1_loss(output, clean)
            if accumulation_steps > 1:
                loss = loss / accumulation_steps

        # 4. AMP backward
        scaler.scale(loss).backward()

        if accumulation_steps == 1 or (i + 1) % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)  # ← מהיר יותר

        # צבירה על GPU — אפס sync
        loss_accum += loss.detach() * (accumulation_steps if accumulation_steps > 1 else 1)
        n += 1

    # sync יחיד לסוף epoch
    return loss_accum.item() / max(n, 1)


@torch.no_grad()
def validate(model, loader, device, is_ffdnet=False):
    model.eval()
    device_type = 'cuda' if device.type == 'cuda' else 'cpu'
    total_psnr = 0
    count = 0
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        
        with autocast(device_type=device_type):  # ← AMP for validation too
            output = model(noisy, sigma=NOISE_SIGMA) if is_ffdnet else model(noisy)
        
        output = torch.clamp(output, 0, 1)
        for b in range(output.shape[0]):
            mse = torch.mean((output[b] - clean[b])**2).item()
            if mse > 1e-10:
                total_psnr += 10 * np.log10(1.0 / mse)
            else:
                total_psnr += 100
            count += 1
    return total_psnr / max(count, 1)


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_psnr,
                    model_name, save_dir, noise_mode='A'):
    """Save full checkpoint for resume."""
    ckpt = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'scaler_state_dict': scaler.state_dict(),  # ← Save AMP scaler
        'epoch': epoch,
        'best_psnr': best_psnr,
        'model_name': model_name,
        'noise_mode': noise_mode,  # ← Save noise mode
        'patch_size': PATCH_SIZE,
        'optimizations': ['AMP', 'GradAccum'],
    }
    torch.save(ckpt, save_dir / f"checkpoint_{model_name}.pth")
    return ckpt


def load_checkpoint(model, optimizer, scheduler, scaler, save_dir, model_name, device):
    """Load checkpoint for resume. Returns (epoch, best_psnr) or (0, 0)."""
    ckpt_path = save_dir / f"checkpoint_{model_name}.pth"
    if not ckpt_path.exists():
        return 0, 0
    
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    if 'scaler_state_dict' in ckpt:
        scaler.load_state_dict(ckpt['scaler_state_dict'])
    
    return ckpt['epoch'], ckpt['best_psnr']


def train_model(model_name, train_loader, val_loader, device,
                epochs, save_dir, noise_mode='A', resume=False):
    """Train a single model with AMP. Returns best val PSNR."""
    
    t_model_start = time.time()  # ← Track total time including warmup
    
    model, n_params = build_model(model_name, device)
    print(f"    {model_name}: {n_params:,} params")
    
    # VRAM estimation (rough) - with 64px patches, batch 64
    heavy_models = ['rrdbnet', 'swinir_small', 'swinir_large']  # Only the heaviest
    if model_name in heavy_models:
        print(f"    ⚠️  Very heavy model - use --batch 8 if OOM")
    
    is_ffdnet = isinstance(model, FFDNet)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=LR * 0.01)
    scaler = torch.amp.GradScaler('cuda')  # ← Fixed for PyTorch 2.0+
    
    # Resume
    start_epoch = 0
    best_psnr = 0
    best_state = None
    
    if resume:
        start_epoch, best_psnr = load_checkpoint(
            model, optimizer, scheduler, scaler, save_dir, model_name, device)
        if start_epoch > 0:
            print(f"    Resumed from epoch {start_epoch}, best PSNR {best_psnr:.2f}")
            # Load best model state
            best_path = save_dir / f"best_{model_name}.pth"
            if best_path.exists():
                best_data = torch.load(best_path, map_location=device, weights_only=False)
                best_state = {k: v.cpu().clone() for k, v in best_data['model_state_dict'].items()}
    
    if start_epoch >= epochs:
        print(f"    Already completed {epochs} epochs")
        return best_psnr
    
    patience = 0
    max_patience = 12
    
    # ── CUDA Warmup (only for first training run) ──
    if start_epoch == 0:
        print(f"    🔥 CUDA warmup...", end='', flush=True)
        model.train()
        try:
            ffdnet_sigma = FFDNET_SIGMA_BY_MODE.get(noise_mode, NOISE_SIGMA)
            for clean in train_loader:
                if clean.device != device:
                    clean = clean.to(device, non_blocking=True)
                noisy = add_noise_batch_gpu(clean, noise_mode, device)
                with torch.amp.autocast(device_type='cuda' if device.type == 'cuda' else 'cpu'):
                    _ = model(noisy, sigma=ffdnet_sigma) if is_ffdnet else model(noisy)
                break  # Just one batch
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            print(" done!")
        except:
            print(" skipped")
    
    for epoch in range(start_epoch + 1, epochs + 1):
        t0 = time.time()
        
        train_loss = train_one_epoch_amp(model, train_loader, optimizer, scaler,
                                         device, is_ffdnet, noise_mode)
        val_psnr = validate(model, val_loader, device, is_ffdnet)
        scheduler.step()
        
        elapsed = time.time() - t0
        
        improved = ""
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            patience = 0
            improved = " *"
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_name': model_name,
                'epoch': epoch,
                'val_psnr': val_psnr,
                'noise_mode': noise_mode,  # ← Save noise mode
                'patch_size': PATCH_SIZE,
                'optimizations': ['AMP', 'GradAccum'],
            }, save_dir / f"best_{model_name}.pth")
        else:
            patience += 1
        
        # Save resume checkpoint every 3 epochs
        if epoch % 3 == 0 or improved:
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_psnr,
                          model_name, save_dir, noise_mode)
        
        # Print status with GPU monitoring
        gpu_status = get_gpu_status()
        if epoch <= 3 or epoch % 5 == 0 or improved or epoch == epochs:
            print(f"      E{epoch:>3}/{epochs} loss:{train_loss:.5f} "
                  f"val:{val_psnr:.2f}dB{improved} {elapsed:.0f}s | {gpu_status}")
        
        if patience >= max_patience:
            print(f"      Early stop (patience={max_patience})")
            break
    
    # Final save
    save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_psnr,
                   model_name, save_dir, noise_mode)
    
    # Restore best model
    if best_state:
        model.load_state_dict(best_state)
    
    # Report total time (including warmup)
    total_model_time = time.time() - t_model_start
    print(f"    ⏱️  Total time: {total_model_time/60:.1f} min (includes CUDA warmup)")
    
    del model, optimizer, scheduler, scaler
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    return best_psnr


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def main():
    parser = argparse.ArgumentParser(description="Optimized pretraining on grayscale dataset(s)")
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoints')
    parser.add_argument('--model', type=str, default=None, help='Train single model by name')
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS, help='Number of epochs')
    parser.add_argument('--batch', type=int, default=BATCH_SIZE,
                        help=f'Batch size override (default: {BATCH_SIZE}). Use 8 for SwinIR/heavy models)')
    parser.add_argument('--data', type=str, nargs='+', default=['df2k_gray'],
                        help='Path(s) to prepared data dirs (e.g. df2k_gray flir_gray)')
    parser.add_argument('--tag', type=str, default=None, 
                        help='Output tag (default: auto from data paths)')
    parser.add_argument('--noise-mode', type=str, default='A', choices=['A', 'B', 'C'],
                        help='Noise mode: A=10%% Gaussian, B=0.7%% Gaussian, C=FPN+Gaussian (default: A)')
    parser.add_argument('--in-memory', action='store_true', help='Load all images into RAM')
    parser.add_argument('--limit', type=int, default=None, 
                        help='Limit total images across all datasets (e.g., 5000)')
    args = parser.parse_args()
    
    # ── Auto-detect tag from data paths ──
    if args.tag is None:
        tags = []
        for d in args.data:
            name = Path(d).name.lower()
            if 'flir' in name:
                tags.append('flir')
            elif 'df2k' in name or 'div2k' in name:
                tags.append('df2k')
            else:
                tags.append(name)
        args.tag = '+'.join(tags) if tags else 'combined'
    
    print("\n" + "="*80)
    print(f"  🚀 Optimized Pretraining — All 16 Architectures")
    print(f"  Datasets: {', '.join(args.data)} (tag: {args.tag})")
    print(f"  Optimizations: AMP + InMemory + GPU-noise + GPU-augment + PrefetchLoader + cudnn.benchmark")
    print(f"  Config: {PATCH_SIZE}×{PATCH_SIZE} patches, batch {args.batch}, {args.epochs} epochs")
    print(f"  Expected: ~70-80s/epoch | VRAM: ~2.5-3.5GB")
    print(f"  Total speedup: ~5x faster than original!")
    print("="*80 + "\n")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True  # ← patch size קבוע → cuDNN מתכוונן אוטומטית
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM: {vram_gb:.1f} GB")
        
        # Check Tensor Cores
        cap = torch.cuda.get_device_properties(0)
        if cap.major >= 7:
            print(f"  ✓ Tensor Cores available (Compute {cap.major}.{cap.minor})")
    
    # Check RAM
    try:
        import psutil
        ram_gb = psutil.virtual_memory().available / 1e9
        print(f"  RAM available: {ram_gb:.1f} GB")
        
        if args.in_memory or args.limit:
            required = 93 if not args.limit else (args.limit * 10.9 / 1024)
            if ram_gb < required:
                print(f"  ⚠️  Warning: May need {required:.0f}GB but only {ram_gb:.0f}GB available")
    except:
        pass
    
    # Check data directories
    valid_dirs = []
    total_files = 0
    
    for data_path in args.data:
        data_dir = Path(data_path)
        if not data_dir.exists():
            print(f"  ⚠️  Directory not found: {data_path}")
            continue
        
        npy_files = list(data_dir.glob("*.npy"))
        if not npy_files:
            print(f"  ⚠️  No .npy files in: {data_path}")
            continue
        
        valid_dirs.append(data_dir)
        total_files += len(npy_files)
        print(f"  ✓ {data_dir.name}: {len(npy_files)} images")
    
    if not valid_dirs:
        print(f"\n  ⚠️  No valid data directories found!")
        print(f"  Run: python prepare_df2k.py --dataset df2k")
        return
    
    print(f"  📊 Total: {total_files} images across {len(valid_dirs)} dataset(s)")
    
    # Build model list
    all_models = [(name, est) for name, est in MODEL_CONFIGS]
    if HAS_BASICSR:
        all_models += [(name, est) for name, est in BASICSR_CONFIGS]
    
    if args.model:
        matching = [(n, e) for n, e in all_models if args.model.lower() in n.lower()]
        if not matching:
            print(f"  ⚠️  Model '{args.model}' not found. Available:")
            for n, _ in all_models:
                print(f"    {n}")
            return
        all_models = matching
    
    total_est = sum(e for _, e in all_models)
    print(f"\n  {len(all_models)} models to train:")
    print(f"  {'#':<3} {'Model':<20} {'~Hours':>6}")
    print(f"  {'─'*32}")
    for i, (name, est) in enumerate(all_models):
        print(f"  {i+1:<3} {name:<20} {est:>5.1f}h")
    print(f"  {'─'*32}")
    print(f"  Estimated total: {total_est:.0f}h ({total_est/24:.1f} days)")
    
    # Load data
    print(f"\n  Loading datasets...")
    
    if args.in_memory or args.limit:
        # In-Memory mode - pass list of directories
        train_ds = InMemoryDF2KDataset(valid_dirs, PATCH_SIZE, noise_mode=args.noise_mode, 
                                       augment=True, limit=args.limit)
        val_ds = DF2KGrayValDataset(images=train_ds.images, patch_size=PATCH_SIZE, 
                                    noise_mode=args.noise_mode, n_val_per_dir=50)
    else:
        # Lazy loading mode - pass list of directories
        # Note: DF2KGrayDataset doesn't support multiple dirs yet
        # For now, use first directory only in lazy mode
        if len(valid_dirs) > 1:
            print(f"  ⚠️  Lazy mode only supports single dataset. Using: {valid_dirs[0]}")
        train_ds = DF2KGrayDataset(valid_dirs[0], PATCH_SIZE, NOISE_SIGMA, augment=True)
        val_ds = DF2KGrayValDataset(data_dirs=[valid_dirs[0]], patch_size=PATCH_SIZE, 
                                    noise_mode=args.noise_mode, n_val_per_dir=50)
    
    # ── InMemoryDataset needs num_workers=0 (data already in RAM) ──
    use_workers = 0 if args.in_memory or args.limit else NUM_WORKERS
    
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=use_workers, pin_memory=False, drop_last=True,
                              persistent_workers=(use_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=0, pin_memory=True)
    
    # ── PrefetchLoader — מעביר batch הבא לGPU ב-thread רקע ──
    train_loader = PrefetchLoader(train_loader, device=device, queue_size=3)
    
    print(f"  Train: {len(train_ds)} samples ({len(train_loader)} batches, batch={args.batch})")
    print(f"  Val: {len(val_ds)} samples")
    if use_workers == 0 and (args.in_memory or args.limit):
        print(f"  ✓ InMemory mode: num_workers=0 (data already in RAM)")
    print(f"  ✓ PrefetchLoader: GPU prefetch active (queue=3)")
    
    # Output directory - include noise_mode to prevent overwriting
    save_dir = Path(f"pretrained_{args.tag}_noise{args.noise_mode}")
    save_dir.mkdir(exist_ok=True)
    print(f"  💾 Save directory: {save_dir}/")
    
    # Train all models
    results = []
    t_total = time.time()
    
    for idx, (model_name, est_hours) in enumerate(all_models):
        print(f"\n{'='*80}")
        print(f"  [{idx+1}/{len(all_models)}] {model_name}")
        print(f"  Estimated: {est_hours:.1f}h | Elapsed: {(time.time()-t_total)/3600:.1f}h")
        print(f"{'='*80}")
        
        t0 = time.time()
        
        try:
            best_psnr = train_model(
                model_name, train_loader, val_loader, device,
                epochs=args.epochs, save_dir=save_dir, noise_mode=args.noise_mode, 
                resume=args.resume
            )
            
            elapsed_h = (time.time() - t0) / 3600
            print(f"    ✓ Best: {best_psnr:.2f} dB ({elapsed_h:.2f}h)")
            
            results.append({
                'model': model_name,
                'best_psnr': best_psnr,
                'hours': elapsed_h,
            })
            
        except Exception as e:
            print(f"    ⚠️  Error: {e}")
            import traceback
            traceback.print_exc()
            results.append({'model': model_name, 'best_psnr': 0, 'hours': 0, 'error': str(e)})
    
    # Summary
    total_h = (time.time() - t_total) / 3600
    print(f"\n{'='*80}")
    print(f"  ✅ PRETRAINING COMPLETE — {total_h:.2f} hours ({total_h/24:.1f} days)")
    print(f"{'='*80}")
    print(f"  {'#':<3} {'Model':<20} {'PSNR':>7} {'Hours':>6}")
    print(f"  {'─'*40}")
    for i, r in enumerate(sorted(results, key=lambda x: -x['best_psnr'])):
        err = " ⚠️" if 'error' in r else ""
        print(f"  {i+1:<3} {r['model']:<20} {r['best_psnr']:>7.2f} {r['hours']:>5.2f}h{err}")
    
    # Save summary
    with open(save_dir / "pretrain_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            'results': results,
            'dataset': args.data,
            'noise_mode': args.noise_mode,  # ← Added!
            'patch_size': PATCH_SIZE,
            'noise_sigma': NOISE_SIGMA * 255,
            'epochs': args.epochs,
            'total_hours': total_h,
            'optimizations': ['AMP', 'GradAccum'] + (['InMemory'] if args.in_memory or args.limit else []),
        }, f, indent=2, ensure_ascii=False, default=float)
    
    print(f"\n  Checkpoints saved in {save_dir}/")
    print(f"  Best weights: best_*.pth")
    print(f"  Resume checkpoints: checkpoint_*.pth")
    print(f"\n  🎯 Next: python finetune_ir.py --pretrained {save_dir}")
    print("Done!\n")


if __name__ == "__main__":
    main()
