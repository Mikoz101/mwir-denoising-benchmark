"""
=============================================================================
  Wavelet-Domain Denoising for MWIR 180K
  
  Domain analysis showed: in Wavelet db4 HH1, noise is 83% of signal
  (vs 20% in raw domain). Training in wavelet domain lets the model
  see and learn to remove noise effectively.
  
  Pipeline:
      180K → DC sub → DWT(db4, L2) → [LL2, LH2, HL2, HH2, LH1, HL1, HH1]
      → Model denoises detail bands → IDWT → Clean frame
  
  Training modes:
      supervised: paired 150K/180K in wavelet domain
      n2n: frame pairs from same 180K sequence in wavelet domain
  
  שימוש:
      python train_wavelet.py
=============================================================================
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
import time
import json
import random
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    import pywt
except ImportError:
    print("ERROR: PyWavelets required. Install with: pip install PyWavelets")
    sys.exit(1)

from main_pipeline import (
    IRDenoisingUNet, CharbonnierLoss,
    load_bin_file, remove_hot_pixels,
    HEIGHT, WIDTH, HOT_PIXEL_REMOVAL, HOT_PIXEL_THRESHOLD
)
from inference import (
    normalize_for_display, psnr,
    find_all_checkpoints, display_checkpoint_menu, detect_model_config,
    ask_path, ask_float, ask_int
)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        PARAMETERS                                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

DC_OFFSET = 758.0
WAVELET = 'db4'
WAVELET_LEVEL = 2
GLOBAL_SCALE = 300.0   # Fixed scale: typical DC-subtracted range (~120-440 → /300 ≈ 0.4-1.5)
PATCH_SIZE = 128       # spatial domain patch size (wavelet patches will be smaller)
BATCH_SIZE = 16
LR = 5e-4
EPOCHS = 100
PATIENCE = 20
SEED = 42
NUM_WORKERS = 4
WAVELET_CONFIG_FILE = "wavelet_config.json"


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     WAVELET UTILITIES                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def dwt2_to_tensor(image, wavelet=WAVELET, level=WAVELET_LEVEL):
    """
    DWT decomposition → stacked tensor of detail bands.
    
    Level 2 decomposition gives:
        coeffs = [LL2, (LH2, HL2, HH2), (LH1, HL1, HH1)]
    
    We stack 6 detail bands as channels (skip LL — mostly signal).
    Order: LH2, HL2, HH2, LH1, HL1, HH1
    
    Args:
        image: (H, W) float image (DC-subtracted, normalized)
    Returns:
        detail_stack: (6, H', W') stacked detail coefficients
        ll: (H'', W'') LL approximation (kept separate)
        slices: for reconstruction
    """
    coeffs = pywt.wavedec2(image, wavelet, level=level)
    
    ll = coeffs[0]  # LL at deepest level
    
    # Collect detail bands — deepest level first
    details = []
    for level_coeffs in coeffs[1:]:
        for band in level_coeffs:  # LH, HL, HH
            details.append(band)
    
    # Detail bands have different sizes at different levels
    # Level 2 details are smaller than level 1
    # We process each level separately
    
    return ll, details, coeffs


def tensor_to_dwt2(ll, details, coeffs_template, wavelet=WAVELET):
    """
    Reconstruct image from LL + denoised detail bands.
    
    Args:
        ll: LL approximation (unchanged)
        details: list of 6 detail bands [LH2, HL2, HH2, LH1, HL1, HH1]
        coeffs_template: original pywt coefficients (for structure)
    Returns:
        (H, W) reconstructed image
    """
    # Rebuild coeffs structure
    new_coeffs = [ll]
    idx = 0
    for level_coeffs in coeffs_template[1:]:
        level_details = []
        for _ in level_coeffs:
            level_details.append(details[idx])
            idx += 1
        new_coeffs.append(tuple(level_details))
    
    return pywt.waverec2(new_coeffs, wavelet)


def normalize_band(band):
    """Normalize a wavelet band to [-1, 1] range for network input."""
    max_abs = np.max(np.abs(band))
    if max_abs < 1e-10:
        return band.astype(np.float32), 1.0
    return (band / max_abs).astype(np.float32), float(max_abs)


def denormalize_band(band, scale):
    """Reverse normalization."""
    return band * scale


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     DATASET                                             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class WaveletPairDataset(Dataset):
    """
    Dataset of wavelet-domain patches — ALL bands including LL.
    
    Each sample returns: noisy_ll, noisy_l2, noisy_l1, clean_ll, clean_l2, clean_l1
    LL is (1, H2, W2) — same spatial size as L2 detail bands.
    """
    
    def __init__(self, noisy_list, clean_list, augment=True):
        """
        Args:
            noisy_list: list of dicts {'ll': array, 'details': tuple of 6 arrays}
            clean_list: matching list
        """
        self.noisy = noisy_list
        self.clean = clean_list
        self.augment = augment
    
    def __len__(self):
        return len(self.noisy)
    
    def __getitem__(self, idx):
        # LL band (same size as L2 details)
        noisy_ll = self.noisy[idx]['ll'][np.newaxis, ...]   # (1, H2, W2)
        clean_ll = self.clean[idx]['ll'][np.newaxis, ...]
        
        # Detail bands per level
        noisy_l2 = np.stack(self.noisy[idx]['details'][:3])  # (3, H2, W2)
        clean_l2 = np.stack(self.clean[idx]['details'][:3])
        noisy_l1 = np.stack(self.noisy[idx]['details'][3:])  # (3, H1, W1)
        clean_l1 = np.stack(self.clean[idx]['details'][3:])
        
        if self.augment:
            if random.random() > 0.5:
                noisy_ll = np.flip(noisy_ll, axis=-1).copy()
                clean_ll = np.flip(clean_ll, axis=-1).copy()
                noisy_l2 = np.flip(noisy_l2, axis=-1).copy()
                clean_l2 = np.flip(clean_l2, axis=-1).copy()
                noisy_l1 = np.flip(noisy_l1, axis=-1).copy()
                clean_l1 = np.flip(clean_l1, axis=-1).copy()
            if random.random() > 0.5:
                noisy_ll = np.flip(noisy_ll, axis=-2).copy()
                clean_ll = np.flip(clean_ll, axis=-2).copy()
                noisy_l2 = np.flip(noisy_l2, axis=-2).copy()
                clean_l2 = np.flip(clean_l2, axis=-2).copy()
                noisy_l1 = np.flip(noisy_l1, axis=-2).copy()
                clean_l1 = np.flip(clean_l1, axis=-2).copy()
        
        return (torch.from_numpy(noisy_ll.copy()).float(),
                torch.from_numpy(noisy_l2.copy()).float(),
                torch.from_numpy(noisy_l1.copy()).float(),
                torch.from_numpy(clean_ll.copy()).float(),
                torch.from_numpy(clean_l2.copy()).float(),
                torch.from_numpy(clean_l1.copy()).float())


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     WAVELET DENOISING MODEL                             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class WaveletDenoiser(nn.Module):
    """
    Denoises ALL wavelet bands including LL.
    
    Three sub-networks:
    - LL denoiser: gentle denoising of approximation (1ch → 1ch)
    - Level 2 denoiser: LH2, HL2, HH2 (3ch → 3ch)
    - Level 1 denoiser: LH1, HL1, HH1 (3ch → 3ch)
    
    Residual learning: output = input - predicted_noise
    """
    
    def __init__(self, n_features=32, n_blocks=4):
        super().__init__()
        
        # LL denoiser — gentle, fewer blocks
        self.denoise_ll = self._build_denoiser(1, n_features // 2, max(n_blocks // 2, 2))
        
        # Level 2 denoiser
        self.denoise_l2 = self._build_denoiser(3, n_features, n_blocks)
        
        # Level 1 denoiser
        self.denoise_l1 = self._build_denoiser(3, n_features, n_blocks)
    
    def _build_denoiser(self, in_ch, features, n_blocks):
        """Residual CNN for band denoising."""
        layers = [
            nn.Conv2d(in_ch, features, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        for _ in range(n_blocks):
            layers.extend([
                nn.Conv2d(features, features, 3, padding=1),
                nn.BatchNorm2d(features),
                nn.LeakyReLU(0.2, inplace=True),
            ])
        layers.append(nn.Conv2d(features, in_ch, 3, padding=1))
        return nn.Sequential(*layers)
    
    def forward(self, noisy_ll, noisy_l2, noisy_l1):
        """
        Args:
            noisy_ll: (B, 1, H2, W2) LL approximation
            noisy_l2: (B, 3, H2, W2) level-2 detail bands
            noisy_l1: (B, 3, H1, W1) level-1 detail bands
        Returns:
            clean_ll, clean_l2, clean_l1
        """
        # Residual learning: clean = noisy - noise
        clean_ll = noisy_ll - self.denoise_ll(noisy_ll)
        clean_l2 = noisy_l2 - self.denoise_l2(noisy_l2)
        clean_l1 = noisy_l1 - self.denoise_l1(noisy_l1)
        
        return clean_ll, clean_l2, clean_l1
    
    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     DATA LOADING                                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def pick_one_file(prompt="Enter directory or file path",
                  extensions=('.bin', '.npy', '.tiff', '.tif')):
    """Pick a single file interactively."""
    while True:
        raw = input(f"\n  {prompt}\n  (Enter to skip): ").strip().strip('"').strip("'")
        if not raw:
            return None
        p = Path(raw)
        if p.is_file():
            print(f"    ✓ {p.name}")
            return p
        if p.is_dir():
            seen = set()
            files = []
            for f in sorted(p.glob("*")):
                if f.is_file() and f.suffix.lower() in extensions:
                    key = str(f).lower()
                    if key not in seen:
                        seen.add(key)
                        files.append(f)
            for sub in sorted(p.iterdir()):
                if sub.is_dir():
                    for f in sorted(sub.glob("*")):
                        if f.is_file() and f.suffix.lower() in extensions:
                            key = str(f).lower()
                            if key not in seen:
                                seen.add(key)
                                files.append(f)
            if not files:
                print(f"    No matching files in {p}")
                continue
            print(f"\n    Found {len(files)} files:")
            print(f"    {'─' * 60}")
            for i, f in enumerate(files):
                rel = f.relative_to(p) if f.is_relative_to(p) else f.name
                size_mb = f.stat().st_size / (1024 * 1024)
                print(f"    {i + 1:>3}. {rel}  ({size_mb:.1f} MB)")
            print(f"    {'─' * 60}")
            choice = input("    Select number: ").strip()
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(files):
                    print(f"    ✓ {files[idx].name}")
                    return files[idx]
                print(f"    ⚠ Out of range")
            except ValueError:
                print(f"    ⚠ Invalid number")
        else:
            print(f"    Not found: {p}")


def load_frames(path, it_ms, dc_subtract=True):
    """Load frames, convert to rate domain. DC subtraction only for 180K."""
    frames = load_bin_file(path, HEIGHT, WIDTH, num_frames=999)
    rates = frames / it_ms
    if dc_subtract:
        rates = rates - DC_OFFSET
        print(f"    {len(rates)} frames, range: {rates.min():.1f}-{rates.max():.1f} DN/ms (after DC)")
    else:
        print(f"    {len(rates)} frames, range: {rates.min():.1f}-{rates.max():.1f} DN/ms")
    return rates


def extract_wavelet_patches(frames_noisy, frames_clean, 
                            pairs_per_seq=200, patch_size=PATCH_SIZE):
    """
    Extract paired wavelet-domain patches.
    
    No per-patch normalization — work in rate domain (DN/ms after DC sub).
    Divide by GLOBAL_SCALE to keep values in reasonable range for training.
    DWT is linear, so consistent scale → consistent noise level in bands.
    
    Args:
        frames_noisy: (N, H, W) noisy frames in rate domain (DC-subtracted)
        frames_clean: (N, H, W) clean frames in rate domain (DC-subtracted)
        pairs_per_seq: number of patch pairs to extract
        patch_size: spatial patch size
    Returns:
        noisy_details: list of tuples (LH2, HL2, HH2, LH1, HL1, HH1)
        clean_details: matching list
    """
    n_frames = len(frames_noisy)
    n_clean = len(frames_clean)
    h, w = frames_noisy[0].shape
    max_y = h - patch_size
    max_x = w - patch_size
    
    noisy_details_list = []
    clean_details_list = []
    
    for _ in range(pairs_per_seq):
        # Random frame indices
        i = random.randint(0, n_frames - 1)
        j = random.randint(0, n_clean - 1)
        
        # Random spatial location (same for both)
        y = random.randint(0, max_y)
        x = random.randint(0, max_x)
        
        patch_noisy = frames_noisy[i][y:y + patch_size, x:x + patch_size]
        patch_clean = frames_clean[j][y:y + patch_size, x:x + patch_size]
        
        # Fixed global normalization — same for all patches and inference
        patch_noisy_norm = patch_noisy / GLOBAL_SCALE
        patch_clean_norm = patch_clean / GLOBAL_SCALE
        
        # DWT
        ll_noisy, noisy_bands, _ = dwt2_to_tensor(patch_noisy_norm.astype(np.float64))
        ll_clean, clean_bands, _ = dwt2_to_tensor(patch_clean_norm.astype(np.float64))
        
        # Store as float32: dict with 'll' and 'details'
        noisy_details_list.append({
            'll': ll_noisy.astype(np.float32),
            'details': tuple(b.astype(np.float32) for b in noisy_bands)
        })
        clean_details_list.append({
            'll': ll_clean.astype(np.float32),
            'details': tuple(b.astype(np.float32) for b in clean_bands)
        })
    
    return noisy_details_list, clean_details_list


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     TRAINING                                            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def make_laplacian_kernel(device):
    """Fixed Laplacian kernel for edge-preservation loss."""
    kernel = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], 
                          dtype=torch.float32, device=device).view(1, 1, 3, 3)
    return kernel


def laplacian_loss(pred, target, kernel):
    """Compare Laplacian of pred vs target — penalizes over-smoothing."""
    lap_pred = F.conv2d(pred, kernel, padding=1)
    lap_target = F.conv2d(target, kernel, padding=1)
    return F.l1_loss(lap_pred, lap_target)


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    count = 0
    
    # Band weights: [LH, HL, HH]
    detail_weights = torch.tensor([2.0, 2.0, 0.5], device=device).view(1, 3, 1, 1)
    lap_kernel = make_laplacian_kernel(device)
    
    for noisy_ll, noisy_l2, noisy_l1, clean_ll, clean_l2, clean_l1 in loader:
        noisy_ll = noisy_ll.to(device)
        noisy_l2 = noisy_l2.to(device)
        noisy_l1 = noisy_l1.to(device)
        clean_ll = clean_ll.to(device)
        clean_l2 = clean_l2.to(device)
        clean_l1 = clean_l1.to(device)
        
        optimizer.zero_grad()
        out_ll, out_l2, out_l1 = model(noisy_ll, noisy_l2, noisy_l1)
        
        # LL loss — gentle (structure preservation)
        loss_ll = F.l1_loss(out_ll, clean_ll)
        
        # Detail band losses — weighted
        diff_l2 = (out_l2 - clean_l2) ** 2 * detail_weights
        diff_l1 = (out_l1 - clean_l1) ** 2 * detail_weights
        loss_l2 = torch.mean(torch.sqrt(diff_l2 + 1e-6))
        loss_l1 = torch.mean(torch.sqrt(diff_l1 + 1e-6))
        
        # Laplacian loss on LL — preserve edges/sharpness
        loss_lap = laplacian_loss(out_ll, clean_ll, lap_kernel)
        
        # Combined: LL + details + Laplacian
        loss = 1.0 * loss_ll + loss_l2 + 2.0 * loss_l1 + 0.5 * loss_lap
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        count += 1
    return total_loss / max(count, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_psnr = 0
    count = 0
    
    detail_weights = torch.tensor([2.0, 2.0, 0.5], device=device).view(1, 3, 1, 1)
    lap_kernel = make_laplacian_kernel(device)
    
    for noisy_ll, noisy_l2, noisy_l1, clean_ll, clean_l2, clean_l1 in loader:
        noisy_ll = noisy_ll.to(device)
        noisy_l2 = noisy_l2.to(device)
        noisy_l1 = noisy_l1.to(device)
        clean_ll = clean_ll.to(device)
        clean_l2 = clean_l2.to(device)
        clean_l1 = clean_l1.to(device)
        
        out_ll, out_l2, out_l1 = model(noisy_ll, noisy_l2, noisy_l1)
        
        loss_ll = F.l1_loss(out_ll, clean_ll)
        diff_l2 = (out_l2 - clean_l2) ** 2 * detail_weights
        diff_l1 = (out_l1 - clean_l1) ** 2 * detail_weights
        loss_l2 = torch.mean(torch.sqrt(diff_l2 + 1e-6))
        loss_l1 = torch.mean(torch.sqrt(diff_l1 + 1e-6))
        loss_lap = laplacian_loss(out_ll, clean_ll, lap_kernel)
        loss = 1.0 * loss_ll + loss_l2 + 2.0 * loss_l1 + 0.5 * loss_lap
        
        total_loss += loss.item()
        
        # PSNR on LL (dominates reconstruction quality)
        data_range = torch.max(clean_ll) - torch.min(clean_ll)
        data_range = max(data_range.item(), 1e-6)
        mse = torch.mean((out_ll - clean_ll) ** 2).item()
        if mse > 1e-10:
            total_psnr += 10 * np.log10(data_range ** 2 / mse)
        else:
            total_psnr += 100
        count += 1
    
    return total_loss / max(count, 1), total_psnr / max(count, 1)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     INFERENCE & EVALUATION                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def wavelet_denoise_image(model, image_rate, device):
    """
    Full wavelet denoising pipeline for a single image.
    
    Matches training exactly: DC subtract → divide by GLOBAL_SCALE → DWT
    → denoise detail bands → IDWT → multiply by GLOBAL_SCALE
    
    Args:
        image_rate: (H, W) raw 180K in DN/ms
        device: torch device
    Returns:
        denoised: (H, W) denoised image in rate domain (DC-subtracted)
    """
    # DC subtract — same as training
    dc_sub = image_rate - DC_OFFSET
    
    # Fixed global normalization — same as training
    img_norm = (dc_sub / GLOBAL_SCALE).astype(np.float64)
    
    # DWT
    ll, details, coeffs = dwt2_to_tensor(img_norm)
    
    # Split into LL, level 2 and level 1
    bands_l2 = details[:3]   # LH2, HL2, HH2
    bands_l1 = details[3:6]  # LH1, HL1, HH1
    
    # To tensors
    t_ll = torch.from_numpy(ll[np.newaxis, ...]).unsqueeze(0).float().to(device)  # (1,1,H2,W2)
    t_l2 = torch.from_numpy(np.stack(bands_l2)).unsqueeze(0).float().to(device)
    t_l1 = torch.from_numpy(np.stack(bands_l1)).unsqueeze(0).float().to(device)
    
    # Denoise all bands including LL
    model.eval()
    out_ll, out_l2, out_l1 = model(t_ll, t_l2, t_l1)
    
    # Back to numpy
    denoised_ll = out_ll[0, 0].cpu().numpy()
    denoised_l2 = [out_l2[0, i].cpu().numpy() for i in range(3)]
    denoised_l1 = [out_l1[0, i].cpu().numpy() for i in range(3)]
    
    # Reconstruct with denoised LL
    denoised_details = denoised_l2 + denoised_l1
    reconstructed = tensor_to_dwt2(denoised_ll, denoised_details, coeffs)
    
    # Reverse normalization
    output_rate = (reconstructed * GLOBAL_SCALE).astype(np.float32)
    
    return output_rate


def evaluate_against_150k(model, path_180k, path_150k, it_180k, it_150k, device):
    """Evaluate: single frame 180K + wavelet model vs single frame 150K."""
    
    frames_180k = load_bin_file(path_180k, HEIGHT, WIDTH, num_frames=999)
    rates_180k = frames_180k / it_180k
    single_180k = rates_180k[0]
    
    frames_150k = load_bin_file(path_150k, HEIGHT, WIDTH, num_frames=999)
    rates_150k = frames_150k / it_150k
    gt_mean = np.mean(rates_150k, axis=0)
    single_150k = rates_150k[0]
    
    gt_norm = normalize_for_display(gt_mean)
    s150_norm = normalize_for_display(single_150k)
    
    # Target
    target_psnr = psnr(s150_norm, gt_norm)
    
    # DC subtract baseline
    dc_sub = single_180k - DC_OFFSET
    dc_norm = normalize_for_display(dc_sub)
    dc_psnr = psnr(dc_norm, gt_norm)
    
    # Wavelet model
    output = wavelet_denoise_image(model, single_180k, device)
    output_norm = normalize_for_display(output)
    model_psnr = psnr(output_norm, gt_norm)
    
    # Noise analysis
    noise_input = dc_sub - gt_mean
    noise_output = output - gt_mean
    noise_150k = single_150k - gt_mean
    
    noise_std_in = float(np.std(noise_input))
    noise_std_out = float(np.std(noise_output))
    noise_std_150 = float(np.std(noise_150k))
    reduction = noise_std_in / max(noise_std_out, 1e-6)
    
    print(f"\n  ── Evaluation ──")
    print(f"  {'Method':<40} {'PSNR':>8}")
    print(f"  {'─' * 55}")
    print(f"  {'>>> TARGET: single frame 150K':<40} {target_psnr:>8.2f} dB ★")
    print(f"  {'DC subtract only':<40} {dc_psnr:>8.2f} dB")
    print(f"  {'Wavelet denoising':<40} {model_psnr:>8.2f} dB")
    print(f"  {'─' * 55}")
    
    print(f"\n  ── Noise Analysis ──")
    print(f"  Input noise std:   {noise_std_in:.4f} DN/ms")
    print(f"  Output noise std:  {noise_std_out:.4f} DN/ms")
    print(f"  150K noise std:    {noise_std_150:.4f} DN/ms")
    print(f"  Noise reduction:   {reduction:.2f}×")
    
    if reduction > 1.5:
        print(f"  ✅ Actual denoising! ({reduction:.1f}× reduction)")
    elif reduction > 1.0:
        print(f"  ⚠ Mild denoising ({reduction:.1f}× reduction)")
    else:
        print(f"  ❌ No denoising (ratio {reduction:.2f}×)")
    
    gap = target_psnr - model_psnr
    print(f"\n  Gap to 150K: {gap:.2f} dB")
    
    # Range check
    print(f"\n  ── Range Check ──")
    print(f"  Input:  {dc_sub.min():.1f} - {dc_sub.max():.1f} (range {dc_sub.max()-dc_sub.min():.1f})")
    print(f"  Output: {output.min():.1f} - {output.max():.1f} (range {output.max()-output.min():.1f})")
    print(f"  GT:     {gt_mean.min():.1f} - {gt_mean.max():.1f} (range {gt_mean.max()-gt_mean.min():.1f})")
    
    return {"target": target_psnr, "dc": dc_psnr, "model": model_psnr,
            "gap": gap, "noise_reduction": reduction}


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     CONFIG                                              ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def collect_pairs():
    pairs = []
    print("\n  Add 150K/180K pairs for wavelet training.\n")
    pair_num = 1
    while True:
        print(f"  ══ Pair {pair_num} ══")
        path_180 = pick_one_file("180K file (directory or path)")
        if path_180 is None:
            if pair_num == 1:
                print("  Need at least one pair!")
                continue
            break
        path_150 = pick_one_file("Matching 150K file")
        if path_150 is None:
            print("  ⚠ Skipped")
            continue
        name = input(f"  Name [{path_180.stem}]: ").strip() or path_180.stem
        it_180k = ask_float("IT 180K (ms)", 5.5)
        it_150k = ask_float("IT 150K (ms)", 15.0)
        pairs.append({"name": name, "path_180k": str(path_180),
                      "path_150k": str(path_150),
                      "it_180k": it_180k, "it_150k": it_150k})
        print(f"  ✓ {name}")
        pair_num += 1
        if input("  Add another? [Y/n]: ").strip().lower() == 'n':
            break
    return pairs


def save_config(pairs, eval_pair):
    config = {"pairs": pairs, "eval_pair": eval_pair}
    with open(WAVELET_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"  💾 Config saved to {WAVELET_CONFIG_FILE}")


def load_config():
    p = Path(WAVELET_CONFIG_FILE)
    if not p.exists():
        return None, None
    with open(p, "r", encoding="utf-8") as f:
        config = json.load(f)
    pairs = [pc for pc in config.get("pairs", [])
             if Path(pc["path_180k"]).exists() and Path(pc["path_150k"]).exists()]
    eval_pair = config.get("eval_pair")
    if eval_pair and not (Path(eval_pair["path_180k"]).exists() and 
                          Path(eval_pair["path_150k"]).exists()):
        eval_pair = None
    return pairs if pairs else None, eval_pair


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                           MAIN                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def main():
    print("=" * 70)
    print("  Wavelet-Domain Denoising for MWIR 180K")
    print("  Domain analysis: noise is 83% of signal in HH1 (vs 20% raw)")
    print("=" * 70)
    
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    
    # ── Config ──
    pair_configs = None
    eval_pair = None
    
    if Path(WAVELET_CONFIG_FILE).exists():
        print(f"\n  Found config: {WAVELET_CONFIG_FILE}")
        saved_pairs, saved_eval = load_config()
        if saved_pairs:
            print(f"    {len(saved_pairs)} pairs:")
            for p in saved_pairs:
                print(f"      - {p['name']}")
            if input("\n  Use saved config? [Y/n]: ").strip().lower() != 'n':
                pair_configs = saved_pairs
                eval_pair = saved_eval
    
    if pair_configs is None:
        pair_configs = collect_pairs()
        if not pair_configs:
            print("  No pairs. Exiting.")
            return
        
        # Eval pair
        print("\n  Evaluation pair (optional):")
        if input("  Add eval pair? [Y/n]: ").strip().lower() != 'n':
            p180 = pick_one_file("180K eval file")
            p150 = pick_one_file("150K eval file")
            if p180 and p150:
                eval_pair = {"path_180k": str(p180), "path_150k": str(p150),
                             "it_180k": ask_float("IT 180K", 5.5),
                             "it_150k": ask_float("IT 150K", 15.0)}
        
        save_config(pair_configs, eval_pair)
    
    # ── Mode ──
    print("\n  Run mode:")
    print("    quick — 20 epochs, 32 features, 4 blocks (~78K params)")
    print("    full  — 100 epochs, 64 features, 8 blocks (~600K params)")
    mode = input("    Mode [quick/full]: ").strip().lower()
    if mode == 'full':
        epochs = 100
        n_features = 64
        n_blocks = 8
    else:
        epochs = 20
        n_features = 32
        n_blocks = 4
    pairs_per_seq = ask_int("Patches per pair", 500)
    
    # ── Load data ──
    print("\n" + "=" * 70)
    print("  LOADING DATA & EXTRACTING WAVELET PATCHES")
    print("=" * 70)
    
    all_noisy = []
    all_clean = []
    
    for pc in pair_configs:
        name = pc["name"]
        print(f"\n  {name}:")
        
        print(f"    Loading 180K...")
        rates_180k = load_frames(pc["path_180k"], pc["it_180k"], dc_subtract=True)
        
        print(f"    Loading 150K...")
        rates_150k = load_frames(pc["path_150k"], pc["it_150k"], dc_subtract=False)
        
        print(f"    Extracting wavelet patches...")
        noisy, clean = extract_wavelet_patches(
            rates_180k, rates_150k, pairs_per_seq=pairs_per_seq
        )
        print(f"    ✓ {len(noisy)} patch pairs")
        
        all_noisy.extend(noisy)
        all_clean.extend(clean)
    
    # Shuffle and split
    combined = list(zip(all_noisy, all_clean))
    random.shuffle(combined)
    all_noisy, all_clean = zip(*combined)
    all_noisy = list(all_noisy)
    all_clean = list(all_clean)
    
    n_total = len(all_noisy)
    n_val = max(int(n_total * 0.1), 50)
    n_train = n_total - n_val
    
    train_ds = WaveletPairDataset(all_noisy[:n_train], all_clean[:n_train])
    val_ds = WaveletPairDataset(all_noisy[n_train:], all_clean[n_train:], augment=False)
    
    print(f"\n  Total: {n_total} pairs → Train: {n_train}, Val: {n_val}")
    
    # ── Model ──
    print("\n" + "=" * 70)
    print("  MODEL")
    print("=" * 70)
    
    model = WaveletDenoiser(n_features=n_features, n_blocks=n_blocks).to(device)
    print(f"  WaveletDenoiser: {model.count_params():,} parameters")
    print(f"  Residual learning: output = input - predicted_noise")
    print(f"  Two sub-networks: Level 2 (3ch) + Level 1 (3ch)")
    
    # ── Train ──
    print("\n" + "=" * 70)
    print("  TRAINING")
    print("=" * 70)
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)
    
    criterion = CharbonnierLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=LR * 0.01)
    
    save_dir = Path("experiments")
    save_dir.mkdir(exist_ok=True)
    existing = sorted(save_dir.glob("wavelet_*"))
    run_num = len(existing) + 1
    run_dir = save_dir / f"wavelet_{run_num:03d}"
    run_dir.mkdir()
    
    print(f"  Run: {run_dir.name}")
    print(f"  Epochs: {epochs}, LR: {LR}")
    print(f"  Batches/epoch: {len(train_loader)}")
    
    best_psnr = 0
    best_epoch = 0
    patience_counter = 0
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_psnr = validate(model, val_loader, criterion, device)
        scheduler.step()
        
        elapsed = time.time() - t0
        remaining = elapsed * (epochs - epoch) / 60
        
        improved = ""
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            best_epoch = epoch
            patience_counter = 0
            improved = " ★"
            
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_psnr": val_psnr,
                "method": "wavelet_denoising",
                "wavelet": WAVELET,
                "wavelet_level": WAVELET_LEVEL,
                "global_scale": GLOBAL_SCALE,
                "n_features": n_features,
                "n_blocks": n_blocks,
            }, run_dir / "best_wavelet.pth")
        else:
            patience_counter += 1
        
        if epoch <= 5 or epoch % 5 == 0 or improved or epoch == epochs:
            print(f"    Epoch {epoch:>3}/{epochs} | "
                  f"Train: {train_loss:.5f} | Val: {val_loss:.5f} | "
                  f"PSNR: {val_psnr:.2f} dB{improved} | "
                  f"{elapsed:.1f}s | ~{remaining:.0f}min left")
        
        if patience_counter >= PATIENCE:
            print(f"    ⏹ Early stopping (no improvement for {PATIENCE} epochs)")
            break
    
    print(f"\n    ✓ Best: {best_psnr:.2f} dB (epoch {best_epoch})")
    print(f"    💾 Saved: {run_dir / 'best_wavelet.pth'}")
    
    # ── Evaluation ──
    if eval_pair:
        print("\n" + "=" * 70)
        print("  EVALUATION vs 150K")
        print("=" * 70)
        
        ckpt = torch.load(run_dir / "best_wavelet.pth", map_location=device,
                          weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        
        results = evaluate_against_150k(
            model, eval_pair["path_180k"], eval_pair["path_150k"],
            eval_pair["it_180k"], eval_pair["it_150k"], device
        )
        
        with open(run_dir / "eval_results.json", "w", encoding="utf-8") as f:
            json.dump({k: float(v) for k, v in results.items()}, f, indent=2)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
