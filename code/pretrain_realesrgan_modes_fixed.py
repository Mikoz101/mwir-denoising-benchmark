"""
=============================================================================
  Real-ESRGAN — Thermal IR Denoising — Two-Stage Training
  Based on Real-ESRGAN (Wang et al., 2021) with domain-specific noise models

  ══════════════════════════════════════════════════════════════════════════
  ARCHITECTURE DIFFERENCES vs plain ESRGAN
  ══════════════════════════════════════════════════════════════════════════
  Generator : RRDBNet (same as ESRGAN, 23 RRDB blocks)
  Discriminator: U-Net with Spectral Normalization (Real-ESRGAN upgrade)
               → Better local texture / fine detail preservation
  Loss      : L1 + Perceptual (VGG) + Relativistic Adversarial

  ══════════════════════════════════════════════════════════════════════════
  NOISE MODES (replacing Real-ESRGAN's complex degradation pipeline)
  ══════════════════════════════════════════════════════════════════════════
  Mode A : 10% pure Gaussian
           σ ~ U(0.08, 0.12), noise added per-image
           Standard denoising benchmark noise

  Mode C : 5% Gaussian + FPN (adapted to our IR sensor)
           σ_total = 0.05
           FPN structure: 84% variance in row+col patterns (42%+42%)
                          16% variance in temporal Gaussian
           fpn_row  = N(0,1) × σ × √0.42  → shape (H,1) tiled to (H,W)
           fpn_col  = N(0,1) × σ × √0.42  → shape (1,W) tiled to (H,W)
           gaussian = N(0,1) × σ × √0.16  → shape (H,W)
           Total noise = fpn_row + fpn_col + gaussian
           Most realistic for MWIR FPA sensors (NUC-corrected)

  ══════════════════════════════════════════════════════════════════════════
  TWO-STAGE TRAINING
  ══════════════════════════════════════════════════════════════════════════
  Stage 1 — Pre-training (50 epochs) on DF2K / FLIR grayscale
    Epochs 1-25  : Generator only (PSNR-oriented, L1 loss)
    Epochs 26-50 : Full GAN (Generator + U-Net Discriminator)

  Stage 2 — Fine-tuning (30 epochs) on paired 150K / 180K IR images
    Loads Stage-1 checkpoint, fine-tunes end-to-end on real sensor pairs
    (Supported in Real-ESRGAN because both stages use identical G architecture)

  ══════════════════════════════════════════════════════════════════════════
  USAGE
  ══════════════════════════════════════════════════════════════════════════
  # Stage 1 — pretrain, Mode A
  python pretrain_realesrgan_modes.py --stage pretrain --noise-mode A \
      --data df2k_gray flir_gray --epochs 50

  # Stage 1 — pretrain, Mode C
  python pretrain_realesrgan_modes.py --stage pretrain --noise-mode C \
      --data df2k_gray flir_gray --epochs 50

  # Stage 2 — fine-tune on real IR pairs (loads Stage-1 checkpoint)
  python pretrain_realesrgan_modes.py --stage finetune \
      --pretrained ./checkpoints_realesrgan_noiseA/best_G.pth \
      --data-150k ./data/150K --data-180k ./data/180K --ft-epochs 30

  ══════════════════════════════════════════════════════════════════════════
=============================================================================
"""

import os
import sys
import glob
import time
import json
import random
import argparse
import warnings
import threading
import queue
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import torchvision.models as tv_models

# ─────────────────────────────────────────────────────────────
# OPTIONAL IMPORTS
# ─────────────────────────────────────────────────────────────
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    from torchvision.ops import spectral_norm as tv_spectral_norm
    HAS_TV_SN = True
except ImportError:
    HAS_TV_SN = False

warnings.filterwarnings('ignore')


# ═══════════════════════════════════════════════════════════════
# PREFETCH LOADER — מחסן batch רקע לניצול מלא של ה-GPU
# ═══════════════════════════════════════════════════════════════

class PrefetchLoader:
    """
    עוטף DataLoader רגיל ומכין את ה-batch הבא ב-thread רקע
    בזמן שה-GPU עובד על הbatch הנוכחי.
    מונע את ה-GPU idle שנגרם מ-num_workers=0 ב-Windows.
    """
    def __init__(self, loader, device, queue_size: int = 3):
        self.loader     = loader
        self.device     = device
        self.queue_size = queue_size

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        q = queue.Queue(maxsize=self.queue_size)
        _DONE = object()   # sentinel

        def producer():
            try:
                for batch in self.loader:
                    # העברה ל-GPU בthread הרקע (non_blocking)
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

# ═══════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════
PATCH_SIZE   = 64          # Training patch size
BATCH_SIZE   = 8           # Optimal for 6 GB VRAM — higher causes memory pressure
NUM_WORKERS  = 0 if sys.platform == 'win32' else 4   # Windows: must be 0 (spawn)
LR_G         = 1e-4        # Generator learning rate
LR_D         = 1e-4        # Discriminator learning rate
PERCEPTUAL_W = 1.0         # VGG perceptual loss weight
ADV_W        = 0.1         # Adversarial loss weight (keep small for denoising)
L1_W         = 1.0         # L1 pixel loss weight
GRAD_CLIP    = 1.0

# Noise sigma ranges
MODE_A_SIGMA_MIN = 0.08    # 8%
MODE_A_SIGMA_MAX = 0.12    # 12%  → mean 10%
MODE_C_SIGMA     = 0.05    # 5% fixed
MODE_C_FPN_ROW   = 0.42    # fraction of variance in row FPN
MODE_C_FPN_COL   = 0.42    # fraction of variance in col FPN
MODE_C_GAUSS     = 0.16    # fraction of variance in temporal Gaussian

# IR sensor specs
IR_H = 512
IR_W = 640

# ═══════════════════════════════════════════════════════════════
# NOISE FUNCTIONS
# ═══════════════════════════════════════════════════════════════

# ── GPU Batch Noise (עיקרי — מהיר) ─────────────────────────────
def add_noise_batch_gpu(clean_batch: torch.Tensor,
                        noise_mode: str,
                        device: torch.device) -> torch.Tensor:
    """
    מחשב רעש על GPU לכל ה-batch בבת אחת — vectorized, מהיר מאוד.

    clean_batch: (B, 1, H, W) float32 על GPU, ערכים ב-[0,1]
    מחזיר: noisy_batch (B, 1, H, W) על GPU

    Mode A: σ ~ U(8%,12%) — שונה לכל תמונה ב-batch
    Mode C: FPN = row-stripes + col-stripes + Gaussian
            σ_total=5%, חלוקת שונות: 42% row + 42% col + 16% temporal
    """
    B, C, H, W = clean_batch.shape

    if noise_mode == 'A':
        # sigma שונה לכל תמונה, shape (B,1,1,1) לbroadcast
        sigma = (torch.rand(B, 1, 1, 1, device=device)
                 * (MODE_A_SIGMA_MAX - MODE_A_SIGMA_MIN)
                 + MODE_A_SIGMA_MIN)
        noise = torch.randn_like(clean_batch) * sigma

    elif noise_mode == 'C':
        sigma = MODE_C_SIGMA
        # Row FPN: (B, 1, H, 1) broadcast → (B, 1, H, W)
        fpn_row = (torch.randn(B, 1, H, 1, device=device)
                   * sigma * (MODE_C_FPN_ROW ** 0.5))
        # Col FPN: (B, 1, 1, W) broadcast → (B, 1, H, W)
        fpn_col = (torch.randn(B, 1, 1, W, device=device)
                   * sigma * (MODE_C_FPN_COL ** 0.5))
        # Temporal Gaussian: (B, 1, H, W)
        temporal = (torch.randn(B, 1, H, W, device=device)
                    * sigma * (MODE_C_GAUSS ** 0.5))
        noise = fpn_row + fpn_col + temporal
    else:
        raise ValueError(f"Unknown noise mode: {noise_mode}")

    return (clean_batch + noise).clamp(0.0, 1.0)


# ── CPU per-sample (נשמר לתאימות עם PairedIRDataset בלבד) ───
def add_noise_mode_A(clean: np.ndarray):
    sigma = np.random.uniform(MODE_A_SIGMA_MIN, MODE_A_SIGMA_MAX)
    return np.clip(clean + np.random.randn(*clean.shape).astype(np.float32) * sigma, 0, 1), sigma


def add_noise_mode_C(clean: np.ndarray):
    sigma = MODE_C_SIGMA
    h, w = clean.shape[0], clean.shape[1] if clean.ndim > 1 else 1
    fpn_row  = np.tile(np.random.randn(h,1).astype(np.float32)*sigma*(MODE_C_FPN_ROW**0.5),(1,w))
    fpn_col  = np.tile(np.random.randn(1,w).astype(np.float32)*sigma*(MODE_C_FPN_COL**0.5),(h,1))
    gaussian = np.random.randn(h,w).astype(np.float32)*sigma*(MODE_C_GAUSS**0.5)
    noise = (fpn_row + fpn_col + gaussian)
    if clean.ndim == 3: noise = noise[:,:,np.newaxis]
    return np.clip(clean + noise, 0, 1), sigma


def apply_noise(clean: np.ndarray, noise_mode: str):
    if noise_mode == 'A': return add_noise_mode_A(clean)
    elif noise_mode == 'C': return add_noise_mode_C(clean)
    else: raise ValueError(f"Unknown noise mode: {noise_mode}")



# ═══════════════════════════════════════════════════════════════
# BIN FRAME DETECTION — זיהוי אוטומטי של גודל וכמות פריימים
# ═══════════════════════════════════════════════════════════════

BIN_KNOWN_SHAPES = [(512, 640), (640, 512), (320, 256), (256, 320)]

def detect_bin_frames(path: str):
    """
    טוען קובץ BIN ומזהה אוטומטית גודל פריים ומספר פריימים.

    מחזיר: (frames, h, w) — numpy array (N, H, W) uint16
    או None אם הקובץ לא מוכר.

    לוגיקה:
      לכל גודל ידוע (H, W):
        אם raw.size % (H*W) == 0 → N = raw.size // (H*W)
        ← תומך בפריים בודד (N=1) ועד 300 פריימים
    """
    try:
        raw = np.fromfile(path, dtype=np.uint16)
        for (h, w) in BIN_KNOWN_SHAPES:
            frame_pixels = h * w
            if raw.size > 0 and raw.size % frame_pixels == 0:
                n_frames = raw.size // frame_pixels
                if 1 <= n_frames <= 500:   # סנן גדלים לא הגיוניים
                    return raw.reshape(n_frames, h, w), h, w
    except Exception:
        pass
    return None, None, None


def normalize_frame_to_uint8(frame_uint16: np.ndarray) -> np.ndarray:
    """נרמול פריים uint16 ל-uint8 לאחסון יעיל ב-RAM."""
    f = frame_uint16.astype(np.float32)
    lo, hi = f.min(), f.max()
    f = (f - lo) / (hi - lo) if hi > lo else np.zeros_like(f)
    return (f * 255).astype(np.uint8)


def normalize_frame_to_float32(frame_uint16: np.ndarray) -> np.ndarray:
    """נרמול פריים uint16 ל-float32 [0,1] לאימון."""
    f = frame_uint16.astype(np.float32)
    lo, hi = f.min(), f.max()
    return (f - lo) / (hi - lo) if hi > lo else np.zeros_like(f)


def _fast_bpr(image: np.ndarray, kernel_size: int = 5,
              threshold: float = 5.0) -> np.ndarray:
    """
    Bad Pixel Removal — זהה לפונקציה ב-benchmark_all.py.
    מחליף פיקסלים חריגים בחציון מקומי.
    """
    from scipy.ndimage import median_filter
    img = image.astype(np.float64)
    med = median_filter(img, size=kernel_size)
    dev = np.abs(img - med)
    sigma = np.median(dev) * 1.4826
    mask = dev > threshold * sigma
    result = img.copy()
    result[mask] = med[mask]
    return result.astype(image.dtype)


def _percentile_norm(arr: np.ndarray,
                     lo_pct: float = 0.5,
                     hi_pct: float = 99.5) -> np.ndarray:
    """
    Percentile normalization [0,1] — זהה ל-display_to_01() ב-benchmark_all.py.
    מאפשר עקביות מלאה בין אימון לבנצ'מרק.
    """
    vmin = np.percentile(arr, lo_pct)
    vmax = np.percentile(arr, hi_pct)
    vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
    return np.clip((arr - vmin) / vr, 0, 1).astype(np.float32)

# ═══════════════════════════════════════════════════════════════
# RRDB GENERATOR (same as ESRGAN/Real-ESRGAN)
# ═══════════════════════════════════════════════════════════════

class ResidualDenseBlock(nn.Module):
    """Residual Dense Block with 5 layers (from RRDB-Net)."""
    def __init__(self, nf=64, gc=32, bias=True):
        super().__init__()
        self.conv1 = nn.Conv2d(nf,      gc,       3, 1, 1, bias=bias)
        self.conv2 = nn.Conv2d(nf + gc, gc,       3, 1, 1, bias=bias)
        self.conv3 = nn.Conv2d(nf+2*gc, gc,       3, 1, 1, bias=bias)
        self.conv4 = nn.Conv2d(nf+3*gc, gc,       3, 1, 1, bias=bias)
        self.conv5 = nn.Conv2d(nf+4*gc, nf,       3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self._init_weights()

    def _init_weights(self):
        for m in [self.conv1, self.conv2, self.conv3, self.conv4, self.conv5]:
            nn.init.kaiming_normal_(m.weight, a=0.2)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        # Scale last conv for residual stability
        nn.init.constant_(self.conv5.weight, 0)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat([x, x1, x2, x3], dim=1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """
    RRDBNet Generator — 1-channel grayscale in / 1-channel grayscale out.
    Scale=1 (denoising, not super-resolution).
    """
    def __init__(self, in_nc=1, out_nc=1, nf=64, nb=23, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(in_nc, nf, 3, 1, 1, bias=True)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1, bias=True)
        self.conv_last = nn.Conv2d(nf, out_nc, 3, 1, 1, bias=True)
        # אפס init: G(noisy)≈0 בהתחלה → restored≈noisy → L1≈sigma → PSNR≈26dB
        # בלי זה: 1.2^23≈66× amplification דרך הRRDBs → output גדול → PSNR≈4dB
        nn.init.constant_(self.conv_last.weight, 0)
        nn.init.constant_(self.conv_last.bias, 0)
        nn.init.constant_(self.conv_body.weight, 0)
        nn.init.constant_(self.conv_body.bias, 0)

    def forward(self, x):
        fea = self.conv_first(x)
        trunk = self.conv_body(self.body(fea))
        fea = fea + trunk
        return self.conv_last(fea)   # residual output — add to input for clean


# ═══════════════════════════════════════════════════════════════
# U-NET DISCRIMINATOR (Real-ESRGAN innovation)
# ═══════════════════════════════════════════════════════════════

def _sn(module):
    """Apply spectral normalization."""
    return nn.utils.spectral_norm(module)


class UNetDiscriminatorSN(nn.Module):
    """
    U-Net discriminator with spectral normalization.
    Outputs per-pixel real/fake scores (better local texture feedback).
    Input: grayscale (1-channel).
    """
    def __init__(self, num_in_ch=1, num_feat=64, skip_connection=True):
        super().__init__()
        self.skip_connection = skip_connection

        # Encoder
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.conv1 = _sn(nn.Conv2d(num_feat,   num_feat*2, 4, 2, 1, bias=False))
        self.conv2 = _sn(nn.Conv2d(num_feat*2, num_feat*4, 4, 2, 1, bias=False))
        self.conv3 = _sn(nn.Conv2d(num_feat*4, num_feat*8, 4, 2, 1, bias=False))

        # Decoder (upsampling)
        self.conv4 = _sn(nn.Conv2d(num_feat*8, num_feat*4, 3, 1, 1, bias=False))
        self.conv5 = _sn(nn.Conv2d(num_feat*4, num_feat*2, 3, 1, 1, bias=False))
        self.conv6 = _sn(nn.Conv2d(num_feat*2, num_feat,   3, 1, 1, bias=False))

        # Final output (per-pixel score)
        self.conv7 = _sn(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv8 = _sn(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(num_feat, 1, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        # Encoder
        e0 = self.lrelu(self.conv0(x))
        e1 = self.lrelu(self.conv1(e0))
        e2 = self.lrelu(self.conv2(e1))
        e3 = self.lrelu(self.conv3(e2))

        # Decoder with skip connections
        d = self.lrelu(self.conv4(e3))
        d = F.interpolate(d, scale_factor=2, mode='bilinear', align_corners=False)
        if self.skip_connection:
            d = d + e2
        d = self.lrelu(self.conv5(d))
        d = F.interpolate(d, scale_factor=2, mode='bilinear', align_corners=False)
        if self.skip_connection:
            d = d + e1
        d = self.lrelu(self.conv6(d))
        d = F.interpolate(d, scale_factor=2, mode='bilinear', align_corners=False)
        if self.skip_connection:
            d = d + e0

        d = self.lrelu(self.conv7(d))
        d = self.lrelu(self.conv8(d))
        return self.conv9(d)       # (B, 1, H, W) — per-pixel logits


# ═══════════════════════════════════════════════════════════════
# VGG PERCEPTUAL LOSS
# ═══════════════════════════════════════════════════════════════

class VGGPerceptualLoss(nn.Module):
    """
    VGG-based perceptual loss on ReLU3_4 features.
    Adapts 1-channel input by repeating to 3 channels.
    """
    def __init__(self, device):
        super().__init__()
        vgg = tv_models.vgg19(weights=tv_models.VGG19_Weights.DEFAULT)
        # Use up to relu3_4 (block 3, 4th conv → index 18)
        self.feature_extractor = nn.Sequential(*list(vgg.features)[:18]).to(device)
        for p in self.feature_extractor.parameters():
            p.requires_grad = False
        self.feature_extractor.eval()

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """חישוב VGG features — קורא ישירות לcache או מחשב."""
        return self.feature_extractor(x.repeat(1, 3, 1, 1))

    def forward(self, pred, target, target_features=None):
        """
        target_features: אם סופק, מדלג על VGG(target) → חוסך forward pass שלם.
        קרא get_features(clean) פעם אחת לbatch ועבור כאן.
        """
        feat_p = self.get_features(pred)
        feat_t = target_features if target_features is not None else self.get_features(target)
        return F.l1_loss(feat_p, feat_t)


# ═══════════════════════════════════════════════════════════════
# DATASETS
# ═══════════════════════════════════════════════════════════════

class PretrainDataset(Dataset):
    """
    In-memory pretrain dataset.
    Loads grayscale images from disk, adds synthetic noise at runtime.
    """
    def __init__(self, image_dirs, noise_mode, patch_size=PATCH_SIZE,
                 augment=True, in_memory=True, allow_empty=False):
        self.patch_size  = patch_size
        self.in_memory   = in_memory

        # Collect all image paths (PNG/JPG + NPY)
        self.paths = []
        exts = ['*.png', '*.jpg', '*.jpeg', '*.bmp', '*.tif', '*.tiff', '*.npy']
        for d in image_dirs:
            for ext in exts:
                self.paths += glob.glob(os.path.join(d, '**', ext), recursive=True)
                self.paths += glob.glob(os.path.join(d, '**', ext.upper()), recursive=True)
        self.paths = sorted(list(set(self.paths)))

        if len(self.paths) == 0 and not allow_empty:
            raise RuntimeError(f"No images found in: {image_dirs}")

        # Load to RAM
        if in_memory:
            n_npy = sum(1 for p in self.paths if p.lower().endswith('.npy'))
            n_img = len(self.paths) - n_npy
            print(f"   Loading {len(self.paths)} files to RAM  "
                  f"({n_img} images + {n_npy} NPY) ...")
            self.images = []
            skipped = 0
            for p in self.paths:
                img = self._load_gray(p)
                if img is not None and min(img.shape[:2]) >= patch_size:
                    self.images.append(img)
                else:
                    skipped += 1
            if skipped:
                print(f"   Skipped {skipped} too-small / unreadable files.")
            print(f"   ✅ {len(self.images)} images in memory.")
        else:
            self.images = None

    @staticmethod
    def _load_gray(path):
        """
        טוען תמונה כ-uint8 (לא float32) — פי 4 פחות RAM.
        המרה ל-float32 מתבצעת רק ב-__getitem__ בעת הפקת ה-patch.
        """
        try:
            if path.lower().endswith('.npy'):
                img = np.load(path)
                if img.ndim == 3:
                    img = img[:, :, 0]
                # נרמל ל-[0,255] ושמור כ-uint8
                img = img.astype(np.float32)
                lo, hi = img.min(), img.max()
                img = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)
                return (img * 255).clip(0, 255).astype(np.uint8)
            if HAS_CV2:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                return img if img is not None else None   # כבר uint8
            else:
                from PIL import Image
                img = Image.open(path).convert('L')
                return np.array(img, dtype=np.uint8)
        except Exception:
            return None

    def __len__(self):
        return max(len(self.images if self.in_memory else self.paths), 1)

    def __getitem__(self, idx):
        # Pick a random image
        if self.in_memory:
            img = self.images[idx % len(self.images)]
        else:
            img = self._load_gray(self.paths[idx % len(self.paths)])
            if img is None:
                img = np.zeros((self.patch_size, self.patch_size), dtype=np.uint8)

        # Random crop
        h, w = img.shape[:2]
        ps = self.patch_size
        if h > ps and w > ps:
            y = random.randint(0, h - ps - 1)
            x = random.randint(0, w - ps - 1)
            clean = img[y:y+ps, x:x+ps]
        else:
            clean = img[:ps, :ps]
            clean = np.pad(clean,
                           ((0, max(0, ps-clean.shape[0])),
                            (0, max(0, ps-clean.shape[1]))),
                           mode='reflect')

        # Augmentation מבוצעת על GPU לכל ה-batch — ראה gpu_augment_batch()
        # המרה ל-float32 תמיד ב-255 — כל התמונות בRAM הן uint8
        clean = np.ascontiguousarray(clean, dtype=np.float32)
        clean *= (1.0 / 255.0)
        clean_t = torch.from_numpy(clean[np.newaxis])   # כבר float32
        return clean_t


class BinPretrainDataset(PretrainDataset):
    """Loads 16-bit BIN files (512×640 IR frames) in addition to images."""
    def _load_bin(self, path):
        """
        טוען BIN עם זיהוי אוטומטי של גודל ופריימים.
        מחזיר רשימת פריימים כ-uint8 (כל פריים נפרד לאימון).
        """
        frames, h, w = detect_bin_frames(path)
        if frames is None:
            return None
        # מחזיר רשימה — כל פריים ייכנס לself.images בנפרד
        return [normalize_frame_to_uint8(frames[i]) for i in range(len(frames))]

    def __init__(self, image_dirs, noise_mode, patch_size=PATCH_SIZE,
                 augment=True, in_memory=True):
        # Collect .bin paths separately BEFORE calling super
        self.bin_paths = []
        for d in image_dirs:
            self.bin_paths += glob.glob(os.path.join(d, '**', '*.bin'), recursive=True)
        if self.bin_paths:
            print(f"   Found {len(self.bin_paths)} BIN files.")

        # Normal init for PNGs / JPGs — allow_empty=True so BIN-only dirs don't crash
        super().__init__(image_dirs, noise_mode, patch_size, augment,
                         in_memory=False, allow_empty=True)

        # Load all images (PNG/JPG) + BINs to RAM
        if in_memory:
            loaded_images = []

            # Load regular images (if any)
            if self.paths:
                print(f"   Loading {len(self.paths)} regular images to RAM ...")
                for p in self.paths:
                    img = self._load_gray(p)
                    if img is not None and min(img.shape[:2]) >= patch_size:
                        loaded_images.append(img)

            # Load BIN files — כל BIN יכול להכיל N פריימים
            if self.bin_paths:
                print(f"   Loading {len(self.bin_paths)} BIN files to RAM ...")
                total_frames = 0
                for p in self.bin_paths:
                    result = self._load_bin(p)
                    if result is not None:
                        loaded_images.extend(result)   # result הוא רשימת פריימים
                        total_frames += len(result)
                if total_frames:
                    print(f"   BIN: {total_frames} פריימים מתוך {len(self.bin_paths)} קבצים")

            if len(loaded_images) == 0:
                raise RuntimeError(
                    f"No loadable images or BIN files found in: {image_dirs}")
            self.images = loaded_images
            print(f"   ✅ {len(self.images)} total images in memory "
                  f"({len(self.paths)} regular + "
                  f"{len(self.bin_paths)} BIN).")
        else:
            self.images = None

        self.in_memory = in_memory


class PairedIRDataset(Dataset):
    """
    Fine-tuning dataset — זוגות 150K/180K שהוגדרו ידנית ב-config.
    כל זוג הוא [path_150k, path_180k] — אין הנחות על שם קובץ או ספרייה.

    נרמול (תוקן לעקביות עם benchmark_all.py / finetune_ir.py):
      150K (clean): uint16 → DN/ms → percentile [0,1]
      180K (noisy): uint16 → DN/ms → BPR → percentile [0,1]

    השינוי ביחס לגרסה הקודמת:
      לפני: normalize_frame_to_float32  →  (f-min)/(max-min)  [min-max מוחלט]
      אחרי: rate normalization + BPR + percentile  →  [0,1]  [עקבי עם benchmark]
    """
    def __init__(self, pairs: list, patch_size=PATCH_SIZE, augment=True):
        self.patch_size = patch_size
        self.augment    = augment

        if not pairs:
            raise RuntimeError("רשימת הזוגות ריקה — הוסף זוגות דרך ממשק Stage 2")

        print(f"   טוען {len(pairs)} זוגות לRAM ...")
        self.data    = []   # (clean_frame, noisy_frame) float32
        self.it_data = []   # (it_clean_ms, it_noisy_ms) per frame
        self.labels  = []
        for pair in pairs:
            p150, p180 = pair[0], pair[1]
            it150, it180 = _pair_it(pair)
            # נרמול עקבי עם הבנצ'מרק: rate (DN/ms) → BPR (180K) → percentile [0,1]
            arr150 = self._load_normalized(p150, it_ms=it150, is_noisy=False)
            arr180 = self._load_normalized(p180, it_ms=it180, is_noisy=True)
            if arr150 is None or arr180 is None:
                print(f"   ⚠️  דולג: {Path(p150).name} / {Path(p180).name}")
                continue
            n150, n180 = len(arr150), len(arr180)
            n_pairs = min(n150, n180)
            if n150 != n180:
                print(f"   ⚠️  {Path(p150).name}: {n150} פריימים, "
                      f"{Path(p180).name}: {n180} → משתמש ב-{n_pairs}")
            for i in range(n_pairs):
                self.data.append((arr150[i], arr180[i]))
                self.it_data.append((it150, it180))
            self.labels.append((Path(p150).name, Path(p180).name, n_pairs, it150, it180))

        if not self.data:
            raise RuntimeError("לא נטען אף זוג — בדוק את הנתיבים")
        print(f"   ✅ {len(self.data)} זוגות פריימים מ-{len(pairs)} קבצים:")
        for i, (n150, n180, nf, it150, it180) in enumerate(self.labels, 1):
            print(f"      {i:2d}. {n150} ({it150}ms)  |  {n180} ({it180}ms)  [{nf} פריימים]")

    @staticmethod
    def _load(path):
        """
        [נשמר לתאימות לאחור — לא בשימוש ב-PairedIRDataset]
        """
        ext = Path(path).suffix.lower()
        if ext == '.bin':
            frames, h, w = detect_bin_frames(path)
            if frames is None:
                return None
            return np.stack([normalize_frame_to_float32(frames[i])
                             for i in range(len(frames))])
        else:
            if HAS_CV2:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None: return None
                return (img.astype(np.float32) / 255.0)[np.newaxis]
            else:
                try:
                    from PIL import Image
                    img = np.array(Image.open(path).convert('L'), dtype=np.float32)
                    return (img / 255.0)[np.newaxis]
                except Exception:
                    return None

    @staticmethod
    def _load_normalized(path, it_ms: float, is_noisy: bool = False):
        """
        טוען קובץ BIN עם נרמול עקבי עם הבנצ'מרק:
          1. uint16 גולמי
          2. חלוקה בזמן אינטגרציה → DN/ms (rate)
          3. BPR על פריימים רועשים (180K)
          4. Percentile normalization → [0,1]

        זהה לנרמול של finetune_ir.py / benchmark_all.py.

        Args:
            path:      נתיב לקובץ BIN
            it_ms:     זמן אינטגרציה במילישניות (15.0 ל-150K, 5.5 ל-180K)
            is_noisy:  True עבור 180K (מפעיל BPR), False עבור 150K (clean)

        Returns:
            numpy array (N, H, W) float32 [0,1], או None בשגיאה
        """
        ext = Path(path).suffix.lower()
        if ext != '.bin':
            # תמונות רגילות — נרמול uint8/255 (אין IT לתמונות)
            if HAS_CV2:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None: return None
                return (img.astype(np.float32) / 255.0)[np.newaxis]
            else:
                try:
                    from PIL import Image
                    img = np.array(Image.open(path).convert('L'), dtype=np.float32)
                    return (img / 255.0)[np.newaxis]
                except Exception:
                    return None

        frames, h, w = detect_bin_frames(path)
        if frames is None:
            return None

        result = []
        for i in range(len(frames)):
            # שלב 1: המרה ל-rate (DN/ms) — מסיר תלות בזמן אינטגרציה
            rate = frames[i].astype(np.float32) / it_ms

            # שלב 2: BPR — רק על הפריים הרועש (180K)
            if is_noisy:
                rate = _fast_bpr(rate)

            # שלב 3: Percentile normalization
            result.append(_percentile_norm(rate))

        return np.stack(result)   # (N, H, W) float32 [0,1]

    def __len__(self):
        return len(self.data) * 30   # repeat — עם ~800 פריימים: ~24K samples

    def __getitem__(self, idx):
        real_idx = idx % len(self.data)
        clean_img, noisy_img = self.data[real_idx]
        it_clean, it_noisy   = self.it_data[real_idx]
        ps = self.patch_size

        # Aligned random crop
        h, w = clean_img.shape[:2]
        if h > ps and w > ps:
            y = random.randint(0, h - ps - 1)
            x = random.randint(0, w - ps - 1)
            clean = clean_img[y:y+ps, x:x+ps].copy()
            noisy = noisy_img[y:y+ps, x:x+ps].copy()
        else:
            clean = clean_img[:ps, :ps].copy()
            noisy = noisy_img[:ps, :ps].copy()

        # Augmentation (same for both)
        if self.augment:
            if random.random() > 0.5:
                clean = np.fliplr(clean); noisy = np.fliplr(noisy)
            if random.random() > 0.5:
                clean = np.flipud(clean); noisy = np.flipud(noisy)
            k = random.randint(0, 3)
            if k:
                clean = np.rot90(clean, k); noisy = np.rot90(noisy, k)

        clean = np.ascontiguousarray(clean)
        noisy = np.ascontiguousarray(noisy)

        # integration times כ-scalar tensors (ms) — מוכן לFiLM conditioning
        it_clean_t = torch.tensor(it_clean, dtype=torch.float32)
        it_noisy_t = torch.tensor(it_noisy, dtype=torch.float32)

        return (torch.from_numpy(noisy[np.newaxis]).float(),
                torch.from_numpy(clean[np.newaxis]).float(),
                it_noisy_t, it_clean_t)


# ═══════════════════════════════════════════════════════════════
# PSNR UTILITY
# ═══════════════════════════════════════════════════════════════

def compute_psnr(pred: torch.Tensor, target: torch.Tensor, max_val=1.0) -> float:
    """PSNR on a batch (mean over batch)."""
    with torch.no_grad():
        mse = F.mse_loss(pred.clamp(0, 1), target.clamp(0, 1))
        if mse == 0:
            return 100.0
        return (20 * torch.log10(torch.tensor(max_val, device=pred.device))
                - 10 * torch.log10(mse)).item()


# ═══════════════════════════════════════════════════════════════
# CHECKPOINT UTILITIES
# ═══════════════════════════════════════════════════════════════

def save_checkpoint(state: dict, path: str):
    torch.save(state, path)


def load_checkpoint(path: str, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt



def gpu_augment_batch(batch: torch.Tensor) -> torch.Tensor:
    """
    Augmentation על GPU לכל ה-batch בפעולה אחת.
    random מ-Python (CPU) — אין GPU sync בניגוד ל-torch.rand().item()
    """
    if random.random() > 0.5:
        batch = torch.flip(batch, dims=[3])
    if random.random() > 0.5:
        batch = torch.flip(batch, dims=[2])
    k = random.randint(0, 3)
    if k:
        batch = torch.rot90(batch, k, dims=[2, 3])
    return batch


# ═══════════════════════════════════════════════════════════════
# STAGE 1 — PRE-TRAINING
# ═══════════════════════════════════════════════════════════════

def run_pretrain(args, device):
    """
    Stage 1: Train on DF2K / FLIR with synthetic noise.
    Epochs 1 – gan_start : Generator only (L1 + Perceptual)
    Epochs gan_start – total : Full GAN (add U-Net discriminator)
    """
    noise_mode = args.noise_mode
    total_epochs = args.epochs          # 50
    gan_start    = args.gan_start       # default 26

    tag = args.tag or f"noiseMode{noise_mode}"
    out_dir = Path(f"checkpoints_realesrgan_{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*70)
    print(f"  Real-ESRGAN — Stage 1: Pre-training")
    print(f"  Noise Mode : {noise_mode}  "
          f"({'10% Gaussian' if noise_mode == 'A' else '5% FPN+Gaussian'})")
    print(f"  Data       : {args.data}")
    print(f"  Total Epochs: {total_epochs}  "
          f"(Generator-only: 1-{gan_start-1},  Full GAN: {gan_start}-{total_epochs})")
    print(f"  Output Dir : {out_dir}")
    print("="*70 + "\n")

    # ── Dataset ──────────────────────────────────────────────
    dataset = BinPretrainDataset(
        image_dirs=args.data,
        noise_mode=noise_mode,
        patch_size=PATCH_SIZE,
        augment=True,
        in_memory=not args.no_memory,
    )
    _nw = NUM_WORKERS
    loader = PrefetchLoader(
        DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                   num_workers=_nw, pin_memory=False,   # num_workers=0 → pin_memory חסר תועלת
                   persistent_workers=(_nw > 0), drop_last=True),
        device=device, queue_size=3)

    # ── Models ───────────────────────────────────────────────
    G = RRDBNet(in_nc=1, out_nc=1, nf=64, nb=args.nb, gc=32).to(device)
    D = UNetDiscriminatorSN(num_in_ch=1, num_feat=64).to(device)

    perceptual_loss = VGGPerceptualLoss(device)

    # ── Optimizers ───────────────────────────────────────────
    opt_G = optim.Adam(G.parameters(), lr=LR_G, betas=(0.9, 0.99))
    opt_D = optim.Adam(D.parameters(), lr=LR_D, betas=(0.9, 0.99))

    # LR schedule: halve every 20 epochs
    sched_G = optim.lr_scheduler.StepLR(opt_G, step_size=20, gamma=0.5)
    sched_D = optim.lr_scheduler.StepLR(opt_D, step_size=20, gamma=0.5)

    scaler = GradScaler()

    # ── Resume ───────────────────────────────────────────────
    start_epoch = 1
    best_psnr   = 0.0
    log_history = []

    ckpt_path = out_dir / "checkpoint_G.pth"
    if ckpt_path.exists() and not args.fresh:
        print(f"   Resuming from {ckpt_path} ...")
        ckpt = load_checkpoint(str(ckpt_path), device)
        G.load_state_dict(ckpt['G_state'])
        if 'D_state' in ckpt and ckpt['epoch'] >= gan_start:
            D.load_state_dict(ckpt['D_state'])
        opt_G.load_state_dict(ckpt['optG_state'])
        if 'optD_state' in ckpt:
            opt_D.load_state_dict(ckpt['optD_state'])
        if 'scaler_state' in ckpt:
            scaler.load_state_dict(ckpt['scaler_state'])
        start_epoch = ckpt['epoch'] + 1
        best_psnr   = ckpt.get('best_psnr', 0.0)
        log_history = ckpt.get('log_history', [])
        print(f"   Resumed at epoch {start_epoch}, best PSNR {best_psnr:.2f} dB")

    # ── Val batch — ישירות מdataset (לא דרך PrefetchLoader) ──
    _val_indices = list(range(min(8, len(dataset))))
    _val_clean = torch.stack([dataset[i] for i in _val_indices]).to(device)
    _val_noisy = add_noise_batch_gpu(_val_clean, noise_mode, device)

    # ── Training Loop ────────────────────────────────────────
    for epoch in range(start_epoch, total_epochs + 1):
        G.train()
        D.train()
        gan_active = epoch >= gan_start

        # GPU tensors לצבירה — אין .item() בלולאה → אין CPU-GPU sync
        ep_l1_t  = torch.zeros(1, device=device)
        ep_perc_t = torch.zeros(1, device=device)
        ep_adv_t  = torch.zeros(1, device=device)
        ep_disc_t = torch.zeros(1, device=device)
        n_batches = 0
        t0 = time.time()

        for clean in loader:
            # 1. GPU augmentation → noise (סדר נכון: אותה אוגמנטציה לשניהם)
            clean = gpu_augment_batch(clean)
            noisy = add_noise_batch_gpu(clean, noise_mode, device)

            # 2. Cache VGG features של clean בתוך autocast (fp16, עקבי)
            with torch.no_grad(), autocast():
                feat_clean = perceptual_loss.get_features(clean)

            # ─ Generator step ─
            opt_G.zero_grad(set_to_none=True)
            with autocast():
                restored = (G(noisy) + noisy).clamp(0, 1)
                loss_l1   = F.l1_loss(restored, clean) * L1_W
                # target_features=feat_clean → מדלג על VGG(clean) כפול
                loss_perc = perceptual_loss(restored, clean,
                                            target_features=feat_clean) * PERCEPTUAL_W
                loss_G = loss_l1 + loss_perc

                if gan_active:
                    # Freeze D weights — G step צריך grad רק דרך restored, לא דרך D params
                    for p in D.parameters(): p.requires_grad_(False)
                    fake_pred_G = D(restored)
                    with torch.no_grad():
                        real_pred_G = D(clean)     # רק ערך, אין צורך בgrad
                    for p in D.parameters(): p.requires_grad_(True)

                    loss_adv = F.binary_cross_entropy_with_logits(
                        fake_pred_G - real_pred_G.mean(),
                        torch.ones_like(fake_pred_G)) * ADV_W
                    loss_G = loss_G + loss_adv
                else:
                    loss_adv = clean.new_zeros(1)  # GPU tensor, ללא CPU sync

            scaler.scale(loss_G).backward()
            scaler.unscale_(opt_G)
            torch.nn.utils.clip_grad_norm_(G.parameters(), GRAD_CLIP)
            scaler.step(opt_G)

            # ─ Discriminator step (only when GAN is active) ─
            if gan_active:
                opt_D.zero_grad(set_to_none=True)
                with autocast():
                    real_pred = D(clean)
                    fake_pred = D(restored.detach())
                    loss_D_real = F.binary_cross_entropy_with_logits(
                        real_pred - fake_pred.mean(), torch.ones_like(real_pred))
                    loss_D_fake = F.binary_cross_entropy_with_logits(
                        fake_pred - real_pred.mean(), torch.zeros_like(fake_pred))
                    loss_D = (loss_D_real + loss_D_fake) * 0.5
                scaler.scale(loss_D).backward()
                scaler.unscale_(opt_D)
                torch.nn.utils.clip_grad_norm_(D.parameters(), GRAD_CLIP)
                scaler.step(opt_D)

            scaler.update()
            ep_l1_t  += loss_l1.detach()
            ep_perc_t += loss_perc.detach()
            ep_adv_t  += loss_adv.detach()
            ep_disc_t += loss_D.detach() if gan_active else ep_disc_t.new_zeros(1)
            n_batches += 1

        sched_G.step()
        if gan_active:
            sched_D.step()

        # ── Validation PSNR — val_batch קבוע (לא re-samples בכל epoch) ──
        G.eval()
        val_psnr = 0.0
        with torch.no_grad():
            with autocast():
                rest_v = (G(_val_noisy) + _val_noisy).clamp(0, 1)
            val_psnr = compute_psnr(rest_v, _val_clean)

        elapsed = time.time() - t0
        phase = "GAN" if gan_active else "G-only"
        # sync יחיד לסוף epoch — לא בתוך הלולאה
        ep_l1  = ep_l1_t.item()  / n_batches
        ep_perc = ep_perc_t.item() / n_batches
        ep_adv  = ep_adv_t.item()  / n_batches
        ep_disc = ep_disc_t.item() / n_batches
        print(
            f"  Epoch {epoch:3d}/{total_epochs} [{phase}]  "
            f"L1={ep_l1:.4f}  "
            f"Perc={ep_perc:.4f}  "
            f"Adv={ep_adv:.4f}  "
            f"D={ep_disc:.4f}  "
            f"PSNR={val_psnr:.2f}dB  "
            f"({elapsed:.0f}s)"
        )

        # ── Save checkpoint ──────────────────────────────────
        ckpt_state = {
            'epoch':      epoch,
            'G_state':    G.state_dict(),
            'D_state':    D.state_dict(),
            'optG_state': opt_G.state_dict(),
            'optD_state': opt_D.state_dict(),
            'best_psnr':  best_psnr,
            'val_psnr':   val_psnr,
            'noise_mode': noise_mode,
            'scaler_state': scaler.state_dict(),
            'log_history': log_history,
            'config': {
                'stage': 'pretrain',
                'noise_mode': noise_mode,
                'nb': args.nb,
                'epochs': total_epochs,
                'gan_start': gan_start,
            }
        }
        save_checkpoint(ckpt_state, str(out_dir / "checkpoint_G.pth"))

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(ckpt_state, str(out_dir / "best_G.pth"))
            print(f"   ★ New best PSNR: {best_psnr:.2f} dB  → saved best_G.pth")

        log_history.append({
            'epoch': epoch, 'phase': phase,
            'val_psnr': round(val_psnr, 4),
            'l1': round(ep_l1, 5),
            'perc': round(ep_perc, 5),
            'adv': round(ep_adv, 5),
        })

    # ── Save training summary ────────────────────────────────
    summary = {
        'stage':       'pretrain',
        'noise_mode':  noise_mode,
        'best_psnr':   best_psnr,
        'total_epochs': total_epochs,
        'gan_start':   gan_start,
        'data':        args.data,
        'timestamp':   datetime.now().isoformat(),
        'history':     log_history,
    }
    with open(out_dir / "pretrain_summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Pre-training complete! Best PSNR: {best_psnr:.2f} dB")
    print(f"   Checkpoints saved in: {out_dir}/")
    print(f"   Use --stage finetune --pretrained {out_dir}/best_G.pth for Stage 2")


# ═══════════════════════════════════════════════════════════════
# STAGE 2 — FINE-TUNING ON REAL IR PAIRS (150K / 180K)
# ═══════════════════════════════════════════════════════════════

def run_finetune(args, device):
    """
    Stage 2: Fine-tune pre-trained RRDBNet on real paired 150K / 180K data.
    30 epochs end-to-end (full GAN from the start, since we have a pretrained G).
    """
    pretrained_path = args.pretrained
    ft_epochs       = args.ft_epochs        # 30
    out_dir         = Path(args.ft_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*70)
    print(f"  Real-ESRGAN — Stage 2: Fine-Tuning on Real IR Pairs")
    print(f"  Pretrained G : {pretrained_path}")
    print(f"  זוגות       : {len(args.pairs)}")
    print(f"  Fine-tune epochs: {ft_epochs}")
    print(f"  Output dir   : {out_dir}")
    print("="*70 + "\n")

    # ── Dataset ──────────────────────────────────────────────
    dataset = PairedIRDataset(
        pairs=args.pairs,
        patch_size=PATCH_SIZE,
        augment=True,
    )
    _nw = NUM_WORKERS
    loader = PrefetchLoader(
        DataLoader(dataset, batch_size=args.batch_size,
                   shuffle=True, num_workers=_nw,
                   pin_memory=False,   # num_workers=0 → pin_memory חסר תועלת
                   persistent_workers=(_nw > 0), drop_last=True),
        device=device, queue_size=3)

    # ── Models ───────────────────────────────────────────────
    G = RRDBNet(in_nc=1, out_nc=1, nf=64, nb=args.nb, gc=32).to(device)
    D = UNetDiscriminatorSN(num_in_ch=1, num_feat=64).to(device)
    perceptual_loss = VGGPerceptualLoss(device)

    # Load pre-trained generator
    if pretrained_path:
        print(f"   Loading pretrained G from {pretrained_path} ...")
        ckpt = load_checkpoint(pretrained_path, device)
        # Allow loading from Stage-1 checkpoint
        if 'G_state' in ckpt:
            G.load_state_dict(ckpt['G_state'])
            noise_mode_pretrain = ckpt.get('noise_mode', '?')
            print(f"   ✅ Loaded pretrained G (pretrain noise mode: {noise_mode_pretrain})")
        else:
            G.load_state_dict(ckpt)
            print(f"   ✅ Loaded G weights (plain state dict)")
    else:
        print("   ⚠️  No pretrained G provided — training from scratch!")

    # ── Optimizers (lower LR for fine-tuning) ────────────────
    lr_ft = LR_G * 0.1   # 1e-5 default
    opt_G = optim.Adam(G.parameters(), lr=lr_ft, betas=(0.9, 0.99))
    opt_D = optim.Adam(D.parameters(), lr=lr_ft, betas=(0.9, 0.99))
    sched_G = optim.lr_scheduler.StepLR(opt_G, step_size=10, gamma=0.5)
    sched_D = optim.lr_scheduler.StepLR(opt_D, step_size=10, gamma=0.5)
    scaler  = GradScaler()

    # Resume finetune if checkpoint exists
    start_epoch = 1
    best_psnr   = 0.0
    log_history = []
    ft_ckpt     = out_dir / "checkpoint_ft_G.pth"
    if ft_ckpt.exists() and not args.fresh:
        print(f"   Resuming fine-tune from {ft_ckpt} ...")
        c = load_checkpoint(str(ft_ckpt), device)
        G.load_state_dict(c['G_state'])
        D.load_state_dict(c['D_state'])
        opt_G.load_state_dict(c['optG_state'])
        if 'optD_state' in c:
            opt_D.load_state_dict(c['optD_state'])
        if 'scaler_state' in c:
            scaler.load_state_dict(c['scaler_state'])
        start_epoch = c['epoch'] + 1
        best_psnr   = c.get('best_psnr', 0.0)
        log_history = c.get('log_history', [])
        print(f"   Resumed at epoch {start_epoch}, best PSNR {best_psnr:.2f} dB")

    # ── Fine-Tuning Loop ─────────────────────────────────────
    for epoch in range(start_epoch, ft_epochs + 1):
        G.train(); D.train()
        ep_l1_t  = torch.zeros(1, device=device)
        ep_perc_t = torch.zeros(1, device=device)
        ep_adv_t  = torch.zeros(1, device=device)
        ep_disc_t = torch.zeros(1, device=device)
        n_batches = 0
        t0 = time.time()

        for noisy, clean, it_noisy, it_clean in loader:
            # it_noisy/it_clean: (B,) tensors עם זמן אינטגרציה בms
            # מוכן לFiLM conditioning — כרגע מועבר ל-loss weighting
            # ─ Generator ─
            with torch.no_grad(), autocast():
                feat_clean = perceptual_loss.get_features(clean)
            opt_G.zero_grad(set_to_none=True)
            with autocast():
                restored = (G(noisy) + noisy).clamp(0, 1)
                loss_l1   = F.l1_loss(restored, clean) * L1_W
                loss_perc = perceptual_loss(restored, clean,
                                            target_features=feat_clean) * PERCEPTUAL_W
                for p in D.parameters(): p.requires_grad_(False)
                fake_pred = D(restored)
                with torch.no_grad():
                    real_pred = D(clean)
                for p in D.parameters(): p.requires_grad_(True)
                loss_adv  = F.binary_cross_entropy_with_logits(
                    fake_pred - real_pred.mean(),
                    torch.ones_like(fake_pred)) * ADV_W
                loss_G = loss_l1 + loss_perc + loss_adv

            scaler.scale(loss_G).backward()
            scaler.unscale_(opt_G)
            torch.nn.utils.clip_grad_norm_(G.parameters(), GRAD_CLIP)
            scaler.step(opt_G)

            # ─ Discriminator ─
            opt_D.zero_grad(set_to_none=True)
            with autocast():
                real_pred = D(clean)
                fake_pred = D(restored.detach())
                loss_D = (F.binary_cross_entropy_with_logits(
                              real_pred - fake_pred.mean(),
                              torch.ones_like(real_pred))
                          + F.binary_cross_entropy_with_logits(
                              fake_pred - real_pred.mean(),
                              torch.zeros_like(fake_pred))) * 0.5
            scaler.scale(loss_D).backward()
            scaler.unscale_(opt_D)
            torch.nn.utils.clip_grad_norm_(D.parameters(), GRAD_CLIP)
            scaler.step(opt_D)

            scaler.update()

            ep_l1_t  += loss_l1.detach()
            ep_perc_t += loss_perc.detach()
            ep_adv_t  += loss_adv.detach()
            ep_disc_t += loss_D.detach()
            n_batches += 1

        sched_G.step(); sched_D.step()

        # ── Validation PSNR ─────────────────────────────────
        G.eval()
        val_psnr = 0.0
        with torch.no_grad():
            _bv = next(iter(loader))
            noisy_v, clean_v = _bv[0][:8], _bv[1][:8]
            with autocast():
                rest_v = (G(noisy_v) + noisy_v).clamp(0, 1)
            val_psnr = compute_psnr(rest_v, clean_v)

        elapsed = time.time() - t0
        ep_l1  = ep_l1_t.item()  / n_batches
        ep_perc = ep_perc_t.item() / n_batches
        ep_adv  = ep_adv_t.item()  / n_batches
        ep_disc = ep_disc_t.item() / n_batches
        print(
            f"  FT Epoch {epoch:2d}/{ft_epochs}  "
            f"L1={ep_l1:.4f}  "
            f"Perc={ep_perc:.4f}  "
            f"Adv={ep_adv:.4f}  "
            f"D={ep_disc:.4f}  "
            f"PSNR={val_psnr:.2f}dB  "
            f"({elapsed:.0f}s)"
        )

        ckpt_state = {
            'epoch':       epoch,
            'G_state':     G.state_dict(),
            'D_state':     D.state_dict(),
            'optG_state':  opt_G.state_dict(),
            'optD_state':  opt_D.state_dict(),
            'scaler_state': scaler.state_dict(),
            'best_psnr':   best_psnr,
            'val_psnr':    val_psnr,
            'pretrained':  str(pretrained_path),
            'log_history': log_history,
            'config': {
                'stage':    'finetune',
                'ft_epochs': ft_epochs,
                'nb':        args.nb,
            }
        }
        save_checkpoint(ckpt_state, str(out_dir / "checkpoint_ft_G.pth"))

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            save_checkpoint(ckpt_state, str(out_dir / "best_ft_G.pth"))
            print(f"   ★ New best FT PSNR: {best_psnr:.2f} dB  → saved best_ft_G.pth")

        log_history.append({
            'epoch': epoch, 'val_psnr': round(val_psnr, 4),
            'l1': round(ep_l1, 5),
        })

    # ── Save summary ─────────────────────────────────────────
    summary = {
        'stage':       'finetune',
        'pretrained':  str(pretrained_path),
        'best_psnr':   best_psnr,
        'ft_epochs':   ft_epochs,
        'n_pairs':     len(args.pairs),
        'it_150_ms':   [_pair_it(p)[0] for p in args.pairs],
        'it_180_ms':   [_pair_it(p)[1] for p in args.pairs],
        'timestamp':   datetime.now().isoformat(),
        'history':     log_history,
    }
    with open(out_dir / "finetune_summary.json", 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Fine-tuning complete! Best PSNR: {best_psnr:.2f} dB")
    print(f"   Checkpoints saved in: {out_dir}/")


# ═══════════════════════════════════════════════════════════════
# CONFIG FILE — שמירה וטעינה של נתיבים
# ═══════════════════════════════════════════════════════════════

CONFIG_FILE = Path(__file__).parent / "realesrgan_config.json"


def load_config() -> dict:
    """טוען config קיים, מחזיר dict ריק אם לא קיים."""
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_config(cfg: dict):
    """שומר config לקובץ JSON."""
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"   💾 Config saved → {CONFIG_FILE}")


# ═══════════════════════════════════════════════════════════════
# INTERACTIVE SETUP
# ═══════════════════════════════════════════════════════════════

def ask_dir(prompt: str, cfg_key: str, cfg: dict, must_exist=True) -> str:
    """
    מבקש נתיב מהמשתמש.
    מציג את הערך השמור (אם קיים) ומאפשר לאשר בלחיצת Enter.
    """
    saved = cfg.get(cfg_key, '')
    if saved:
        print(f"   [{cfg_key}] נתיב שמור: {saved}")
        val = input(f"   {prompt} [Enter לשימוש בנתיב הנ\"ל, או הזן חדש]: ").strip()
        if val == '':
            val = saved
    else:
        val = input(f"   {prompt}: ").strip()

    val = val.strip('"').strip("'")   # הסרת גרשיים שנוספו בהעתק-הדבק מ-Windows

    if must_exist and not os.path.isdir(val):
        print(f"   ⚠️  תיקייה לא קיימת: '{val}'")
        create = input("   ליצור אותה? (y/n): ").strip().lower()
        if create == 'y':
            os.makedirs(val, exist_ok=True)
            print(f"   ✅ נוצרה: {val}")
        else:
            print("   ❌ נתיב לא תקין — יוצא.")
            sys.exit(1)

    return val


def ask_file(prompt: str, cfg_key: str, cfg: dict) -> str:
    """מבקש נתיב לקובץ (checkpoint) עם אפשרות שמור."""
    saved = cfg.get(cfg_key, '')
    if saved:
        print(f"   [{cfg_key}] נתיב שמור: {saved}")
        val = input(f"   {prompt} [Enter לשימוש בנתיב הנ\"ל, או הזן חדש]: ").strip()
        if val == '':
            val = saved
    else:
        val = input(f"   {prompt}: ").strip()

    val = val.strip('"').strip("'")
    if not os.path.isfile(val):
        print(f"   ❌ קובץ לא נמצא: '{val}'")
        sys.exit(1)
    return val


def interactive_pretrain_config(cfg: dict) -> dict:
    """
    בחירה אינטראקטיבית של הגדרות pre-training.
    מחזיר dict עם כל ההגדרות.
    """
    print("\n" + "="*70)
    print("  Real-ESRGAN — Stage 1: Pre-Training — הגדרות")
    print("="*70)

    # ── בחירת noise mode ────────────────────────────────────
    print("\n📌 בחר מצב רעש:")
    print("   A  →  10% Gaussian  (σ ~ U(8%,12%), random per image)")
    print("   C  →   5% FPN + Gaussian  (מותאם לחיישן MWIR שלנו)")
    saved_mode = cfg.get('noise_mode', 'C')
    nm = input(f"   בחירה [A/C, Enter={saved_mode}]: ").strip().upper()
    if nm == '':
        nm = saved_mode
    if nm not in ('A', 'C'):
        print("   ❌ בחירה לא תקינה. ברירת מחדל: C")
        nm = 'C'
    cfg['noise_mode'] = nm

    # ── ספריות נתונים ───────────────────────────────────────
    print("\n📁 ספריות תמונות לאימון (PNG/JPG אפורות):")
    print("   ניתן להזין מספר ספריות, מופרדות בפסיק.")
    print("   לדוגמה:  C:\\datasets\\df2k_gray, C:\\datasets\\flir_gray")
    saved_data = cfg.get('pretrain_data_dirs', '')
    if saved_data:
        print(f"   [pretrain_data_dirs] נתיבים שמורים: {saved_data}")
        raw = input("   הזן נתיבים חדשים, או Enter לשימוש בנ\"ל: ").strip()
        if raw == '':
            raw = saved_data
    else:
        raw = input("   הזן נתיבים (מופרדים בפסיק): ").strip()

    data_dirs = [p.strip().strip('"').strip("'")
                 for p in raw.replace(';', ',').split(',') if p.strip()]

    # בדיקת קיום
    valid_dirs = []
    for d in data_dirs:
        if os.path.isdir(d):
            # ספירת קבצים
            n = sum(1 for ext in ['png','jpg','jpeg','bmp','tif','tiff','npy']
                    for _ in glob.glob(os.path.join(d,'**',f'*.{ext}'), recursive=True))
            n_npy = sum(1 for _ in glob.glob(os.path.join(d,'**','*.npy'), recursive=True))
            print(f"   ✅ {d}  ({n} קבצים, מתוכם {n_npy} NPY)")
            valid_dirs.append(d)
        else:
            print(f"   ❌ לא נמצאה: {d}  (מדולגת)")

    if not valid_dirs:
        print("   ❌ אין ספריות תקינות — יוצא.")
        sys.exit(1)

    cfg['pretrain_data_dirs'] = ', '.join(valid_dirs)

    # ── epochs ──────────────────────────────────────────────
    saved_ep = cfg.get('pretrain_epochs', 50)
    ep_raw = input(f"\n⏱  מספר epochs [Enter={saved_ep}]: ").strip()
    epochs = int(ep_raw) if ep_raw.isdigit() else saved_ep
    cfg['pretrain_epochs'] = epochs

    # ── batch size ──────────────────────────────────────────
    print("\n🖥  Batch size (לפי VRAM):")
    print("     6  GB →  8  ← RTX 4050 Laptop (מניסיון)")
    print("     8  GB → 16")
    print("    12+ GB → 24")
    print("    הערה: VRAM בקצה = GPU עצור. מרווח = GPU רץ")
    saved_bs = cfg.get('batch_size', 8)
    bs_raw = input(f"   הזן batch size [Enter={saved_bs}]: ").strip()
    batch_size = int(bs_raw) if bs_raw.isdigit() else saved_bs
    cfg['batch_size'] = batch_size

    # gan_start מחושב אוטומטית — מחצית ראשונה G בלבד, מחצית שנייה G+D
    gan_start = epochs // 2 + 1   # e.g. 26 for 50 epochs
    cfg['gan_start'] = gan_start

    nb = 23   # Real-ESRGAN standard — fixed
    cfg['nb'] = nb

    return cfg, valid_dirs, nm, epochs, gan_start, nb, batch_size


# זמני אינטגרציה כברירת מחדל (ms)
IT_150_DEFAULT = 15.0   # 150K — זמן אינטגרציה ארוך → איכות גבוהה יותר
IT_180_DEFAULT = 5.5    # 180K — זמן אינטגרציה קצר → רועש יותר


def _pair_it(pair: list):
    """שליפת integration times מזוג — תאים 3,4 אם קיימים, אחרת defaults."""
    it150 = float(pair[2]) if len(pair) > 2 else IT_150_DEFAULT
    it180 = float(pair[3]) if len(pair) > 3 else IT_180_DEFAULT
    return it150, it180


def manage_pairs(cfg: dict) -> list:
    """
    ממשק לניהול זוגות 150K/180K.
    פורמט כל זוג: [path_150, path_180, it_150_ms, it_180_ms]
    integration time בmilliseconds — ברירת מחדל: 15ms / 5.5ms
    """
    pairs = [list(p) for p in cfg.get('pairs', [])]

    while True:
        print("\n" + "─"*60)
        print(f"  📋 זוגות 150K/180K מוגדרים: {len(pairs)}")
        print("─"*60)
        if pairs:
            for i, p in enumerate(pairs, 1):
                p150, p180 = p[0], p[1]
                it150, it180 = _pair_it(p)
                ok150 = "✅" if os.path.isfile(p150) else "❌"
                ok180 = "✅" if os.path.isfile(p180) else "❌"
                print(f"  {i:2d}. {ok150} 150K ({it150:5.1f}ms): {Path(p150).name}")
                print(f"      {ok180} 180K ({it180:5.1f}ms): {Path(p180).name}")
        else:
            print("  (אין זוגות עדיין)")

        print("\n  פעולות:  a=הוסף  r=הסר  v=הצג נתיבים מלאים  d=סיים")
        action = input("  בחירה: ").strip().lower()

        if action == 'a':
            print("\n  הוספת זוג:")
            p150 = input("    נתיב קובץ 150K: ").strip().strip('"').strip("'")
            if not os.path.isfile(p150):
                print(f"  ❌ לא נמצא: {p150}"); continue
            p180 = input("    נתיב קובץ 180K: ").strip().strip('"').strip("'")
            if not os.path.isfile(p180):
                print(f"  ❌ לא נמצא: {p180}"); continue
            # integration times
            it150_raw = input(f"    זמן אינטגרציה 150K ms [Enter={IT_150_DEFAULT}]: ").strip()
            it180_raw = input(f"    זמן אינטגרציה 180K ms [Enter={IT_180_DEFAULT}]: ").strip()
            try:    it150 = float(it150_raw) if it150_raw else IT_150_DEFAULT
            except: it150 = IT_150_DEFAULT
            try:    it180 = float(it180_raw) if it180_raw else IT_180_DEFAULT
            except: it180 = IT_180_DEFAULT
            pairs.append([p150, p180, it150, it180])
            cfg['pairs'] = pairs
            save_config(cfg)
            print(f"  ✅ זוג {len(pairs)} נוסף (it={it150}ms / {it180}ms).")

        elif action == 'r':
            if not pairs: print("  אין זוגות."); continue
            idx_raw = input(f"  מספר להסרה [1-{len(pairs)}]: ").strip()
            if idx_raw.isdigit() and 1 <= int(idx_raw) <= len(pairs):
                rm = pairs.pop(int(idx_raw)-1)
                cfg['pairs'] = pairs
                save_config(cfg)
                print(f"  ✅ הוסר: {Path(rm[0]).name}")
            else:
                print("  ❌ מספר לא תקין.")

        elif action == 'v':
            for i, p in enumerate(pairs, 1):
                it150, it180 = _pair_it(p)
                print(f"  {i}.")
                print(f"     150K ({it150}ms): {p[0]}")
                print(f"     180K ({it180}ms): {p[1]}")

        elif action == 'd':
            if not pairs:
                print("  ❌ חייב להגדיר לפחות זוג אחד."); continue
            missing = [i+1 for i,(p150,p180) in enumerate(pairs)
                       if not os.path.isfile(p150) or not os.path.isfile(p180)]
            if missing:
                print(f"  ⚠️  זוגות עם קבצים חסרים: {missing}")
                if input("  להמשיך בכל זאת? (y/n): ").strip().lower() != 'y':
                    continue
            break
        else:
            print("  בחירה לא מוכרת.")

    cfg['pairs'] = pairs
    return pairs



def find_pretrained_checkpoint(cfg: dict) -> str:
    """מוצא best_G.pth אוטומטית לפי noise_mode + data_dirs מה-config."""
    noise_mode = cfg.get('noise_mode', '')
    data_dirs  = [d.strip() for d in cfg.get('pretrain_data_dirs', '').split(',') if d.strip()]
    if not noise_mode or not data_dirs:
        return None
    tags = []
    for d in data_dirs:
        name = Path(d).name.lower()
        if 'flir' in name:     tags.append('flir')
        elif 'df2k' in name or 'div2k' in name: tags.append('df2k')
        else:                  tags.append(Path(d).name[:10])
    tag  = ('+'.join(tags) or 'data') + f"_noiseMode{noise_mode}"
    ckpt = Path(f"checkpoints_realesrgan_{tag}") / "best_G.pth"
    return str(ckpt) if ckpt.exists() else None

def interactive_finetune_config(cfg: dict) -> dict:
    """הגדרות fine-tuning: checkpoint + זוגות ידניים + epochs."""
    print("\n" + "="*70)
    print("  Real-ESRGAN — Stage 2: Fine-Tuning — הגדרות")
    print("="*70)

    # ── Checkpoint — אוטומטי לפי config ────────────────────
    pretrained = find_pretrained_checkpoint(cfg)
    if pretrained:
        print(f"\n✅ Checkpoint נמצא: {pretrained}")
    else:
        saved = cfg.get('pretrained_path', '')
        print("\n⚠️  Checkpoint לא נמצא בנתיב הצפוי.")
        if saved and os.path.isfile(saved):
            print(f"   נתיב שמור: {saved}")
            pretrained = saved if input("   להשתמש בו? (y/n): ").strip().lower() == 'y' else None
        if not pretrained:
            p = input("   הזן נתיב ידני ל-best_G.pth: ").strip().strip('"').strip("'")
            if not os.path.isfile(p):
                print(f"   ❌ לא נמצא: {p}"); sys.exit(1)
            pretrained = p
    cfg['pretrained_path'] = pretrained

    print("\n📋 ניהול זוגות 150K/180K (ניתן לציין כל נתיב, כל שם):")
    pairs = manage_pairs(cfg)

    saved_ft = cfg.get('ft_epochs', 30)
    ft_raw = input(f"\n⏱  epochs לfine-tune [Enter={saved_ft}]: ").strip()
    ft_epochs = int(ft_raw) if ft_raw.isdigit() else saved_ft
    cfg['ft_epochs'] = ft_epochs

    nb = 23
    cfg['nb'] = nb
    ft_bs = max(4, cfg.get('batch_size', 8) // 2)
    cfg['ft_batch_size'] = ft_bs
    print(f"   Batch size: {ft_bs}")

    return cfg, pretrained, pairs, ft_epochs, nb, ft_bs


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    # ── בחירת שלב ───────────────────────────────────────────
    print("\n" + "="*70)
    print("  Real-ESRGAN — Thermal IR Denoising — Two-Stage Training")
    print("="*70)
    print("\nבחר שלב אימון:")
    print("  1  →  Stage 1: Pre-training  (DF2K / FLIR + רעש סינטטי, 50 epochs)")
    print("  2  →  Stage 2: Fine-tuning   (זוגות 150K/180K אמיתיים, 30 epochs)")
    stage_raw = input("\nבחירה [1/2]: ").strip()
    if stage_raw == '1':
        stage = 'pretrain'
    elif stage_raw == '2':
        stage = 'finetune'
    else:
        print("❌ בחירה לא תקינה.")
        sys.exit(1)

    # ── טעינת config ────────────────────────────────────────
    cfg = load_config()
    if cfg:
        print(f"\n📋 נמצא config קיים ({CONFIG_FILE.name}):")
        for k, v in cfg.items():
            print(f"   {k}: {v}")

    # ── הגדרות לפי שלב ──────────────────────────────────────
    if stage == 'pretrain':
        cfg, data_dirs, noise_mode, epochs, gan_start, nb, batch_size = \
            interactive_pretrain_config(cfg)
    else:
        cfg, pretrained, pairs, ft_epochs, nb, batch_size = \
            interactive_finetune_config(cfg)

    # ── אישור סופי ──────────────────────────────────────────
    print("\n" + "="*70)
    print("  סיכום הגדרות:")
    if stage == 'pretrain':
        print(f"  Stage      : Pre-training")
        print(f"  Noise Mode : {noise_mode}  "
              f"({'10% Gaussian' if noise_mode == 'A' else '5% FPN+Gaussian'})")
        print(f"  Data dirs  : {data_dirs}")
        print(f"  Batch size : {batch_size}")
        print(f"  Epochs     : {epochs}  (G-only: 1-{gan_start-1}, GAN: {gan_start}-{epochs})")
    else:
        print(f"  Stage      : Fine-tuning")
        print(f"  Pretrained : {pretrained}")
        for i, (p150, p180) in enumerate(pairs, 1):
            print(f"  זוג {i:2d}      : {Path(p150).name}  |  {Path(p180).name}")
        print(f"  זוגות      : {len(pairs)}")
        print(f"  Batch size : {batch_size}")
        print(f"  FT Epochs  : {ft_epochs}")
    print("="*70)

    confirm = input("\nלהתחיל? (y/n): ").strip().lower()
    if confirm != 'y':
        print("❌ בוטל.")
        sys.exit(0)

    # ── שמירת config ────────────────────────────────────────
    save_config(cfg)

    # ── הגדרות reproducibility ───────────────────────────────
    seed = cfg.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True   # fixed patch size → cuDNN auto-tunes
    print(f"\n🖥  Device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── הרצה ────────────────────────────────────────────────
    if stage == 'pretrain':
        # בניית args namespace
        args = argparse.Namespace(
            stage='pretrain',
            noise_mode=noise_mode,
            data=data_dirs,
            epochs=epochs,
            gan_start=gan_start,
            nb=nb,
            batch_size=batch_size,
            tag=None,
            no_memory=False,
            fresh=False,
            seed=seed,
        )
        # Auto-tag
        tags = []
        for d in data_dirs:
            name = Path(d).name.lower()
            if 'flir' in name:
                tags.append('flir')
            elif 'df2k' in name or 'div2k' in name:
                tags.append('df2k')
            else:
                tags.append(Path(d).name[:10])
        args.tag = ('+'.join(tags) or 'data') + f"_noiseMode{noise_mode}"
        run_pretrain(args, device)

    else:
        args = argparse.Namespace(
            stage='finetune',
            pretrained=pretrained,
            pairs=pairs,
            ft_epochs=ft_epochs,
            ft_out_dir=None,
            nb=nb,
            batch_size=batch_size,
            no_memory=False,
            fresh=False,
            seed=seed,
        )
        # Auto output dir
        stem = Path(pretrained).parent.name
        args.ft_out_dir = f"checkpoints_realesrgan_finetune_{stem}"
        run_finetune(args, device)


if __name__ == '__main__':
    main()
