"""
=============================================================================
  IR Thermal Image Inference Script (Interactive)
  
  Key insight: The model was trained with 'independent' normalization where
  both 180K input and 150K target are separately normalized to [0,1].
  
  At inference, we normalize the input image to [0,1] by its OWN range
  (not the training norm_params). The model outputs [0,1] which we then
  de-normalize back using the input image's range.
  
  Usage:
      python inference.py
=============================================================================
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from main_pipeline import (
    IRDenoisingUNet, load_bin_file,
    HEIGHT, WIDTH, DTYPE,
    remove_hot_pixels, HOT_PIXEL_REMOVAL, HOT_PIXEL_THRESHOLD
)


def load_image(path, it_ms, height=HEIGHT, width=WIDTH):
    """
    Load a single IR image and convert to signal rate (DN/ms).
    Supports: .tiff/.tif, .bin (first frame), .npy
    """
    path = Path(path)
    ext = path.suffix.lower()
    
    if ext in ('.tiff', '.tif'):
        try:
            from PIL import Image
            img = np.array(Image.open(path)).astype(np.float64)
        except ImportError:
            try:
                import tifffile
                img = tifffile.imread(str(path)).astype(np.float64)
            except ImportError:
                print("    Error: Need 'Pillow' or 'tifffile' to read TIFF.")
                return None
        
        if img.ndim == 3:
            img = img[:, :, 0] if img.shape[2] <= 4 else img[0]
        
        print(f"    TIFF: {img.shape[0]}x{img.shape[1]}, "
              f"range: {img.min():.0f}-{img.max():.0f} DN")
        
    elif ext in ('.bin', ''):
        frames = load_bin_file(path, height, width, num_frames=1)
        if HOT_PIXEL_REMOVAL:
            frames, _ = remove_hot_pixels(frames, HOT_PIXEL_THRESHOLD)
        img = frames[0]
        print(f"    BIN: {img.shape[0]}x{img.shape[1]}, first frame, "
              f"range: {img.min():.0f}-{img.max():.0f} DN")
    
    elif ext == '.npy':
        img = np.load(str(path)).astype(np.float64)
        if img.ndim == 3:
            img = img[0]
        print(f"    NPY: {img.shape[0]}x{img.shape[1]}, "
              f"range: {img.min():.1f}-{img.max():.1f}")
        if img.max() < 2000:
            print(f"    Detected rate domain, skipping IT division")
            return img
    else:
        print(f"    Unsupported format: {ext}")
        return None
    
    rate = img / it_ms
    print(f"    Rate (IT={it_ms}ms): {rate.min():.1f}-{rate.max():.1f} DN/ms")
    return rate


@torch.no_grad()
def run_inference_per_image(model, image_rate, device):
    """
    Run model with per-image normalization.
    
    The input image is normalized to [0,1] by its own percentiles.
    The model (trained with independent mode) learned to map [0,1] noisy → [0,1] clean.
    The output is de-normalized back to the input's rate domain.
    
    Args:
        model: trained model
        image_rate: (H,W) image in rate domain (DN/ms)
        device: torch device
    Returns:
        output_rate: (H,W) restored image in rate domain (DN/ms)
        output_norm: (H,W) restored image in [0,1] for display
    """
    # Normalize input by its own range
    vmin = float(np.percentile(image_rate, 1))
    vmax = float(np.percentile(image_rate, 99))
    vrange = vmax - vmin
    if vrange < 1e-6:
        vrange = 1.0
    
    img_norm = np.clip((image_rate - vmin) / vrange, 0, 1)
    
    tensor = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).float().to(device)
    
    # Pad for U-Net
    h, w = tensor.shape[2:]
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    if pad_h > 0 or pad_w > 0:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
    
    output = model(tensor)
    
    if pad_h > 0 or pad_w > 0:
        output = output[:, :, :h, :w]
    
    output_norm = output.squeeze().cpu().numpy()
    
    # De-normalize: map [0,1] back to rate domain using INPUT range
    # (not training range — this is the key difference)
    output_rate = output_norm * vrange + vmin
    
    return output_rate, output_norm


def psnr(pred, target):
    mse = np.mean((pred - target) ** 2)
    if mse < 1e-10:
        return 100.0
    dr = target.max() - target.min()
    return 10 * np.log10(dr ** 2 / mse)


def normalize_for_display(img):
    """Normalize image to [0,1] by its own percentiles"""
    vmin = float(np.percentile(img, 1))
    vmax = float(np.percentile(img, 99))
    vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
    return np.clip((img - vmin) / vr, 0, 1)


def ask_path(prompt, must_exist=True):
    while True:
        path = input(f"  {prompt}: ").strip().strip('"').strip("'")
        if not path:
            return None
        p = Path(path)
        if must_exist and not p.exists():
            print(f"    File not found: {p}")
            continue
        if p.is_dir():
            print(f"    That's a directory. Please specify a file.")
            continue
        return p


def ask_float(prompt, default):
    val = input(f"  {prompt} [{default}]: ").strip()
    if not val:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def ask_int(prompt, default):
    val = input(f"  {prompt} [{default}]: ").strip()
    if not val:
        return default
    try:
        return int(val)
    except ValueError:
        return default


def find_all_checkpoints():
    """
    Discover all available checkpoints from both checkpoints/ and experiments/ dirs.
    Same discovery logic as main_pipeline Stage 3 standalone.
    
    Returns list of (path, info_str) tuples sorted by location.
    """
    all_ckpts = []
    
    # 1. checkpoints/ directory (best_*.pth)
    ckpt_dir = Path("checkpoints")
    if ckpt_dir.exists():
        all_ckpts.extend(sorted(ckpt_dir.glob("best_*.pth")))
    
    # 2. experiments/ subdirectories (experiments/run_XXX/best_*.pth)
    exp_dir = Path("experiments")
    if exp_dir.exists():
        all_ckpts.extend(sorted(exp_dir.glob("*/best_*.pth")))
    
    return all_ckpts


def display_checkpoint_menu(checkpoints, device="cpu"):
    """
    Display detailed checkpoint info and let user choose.
    Shows: base features, epoch, val PSNR, stage, run_id.
    
    Args:
        checkpoints: list of Path objects to .pth files
        device: torch device string for loading
    Returns:
        (ckpt_path, ckpt_data) or (None, None) if no valid choice
    """
    print("  Available checkpoints:")
    valid = []
    
    for i, cp in enumerate(checkpoints):
        try:
            cd = torch.load(cp, map_location="cpu", weights_only=False)
            epoch = cd.get("epoch", "?")
            vpsnr = cd.get("val_psnr", 0)
            rid = cd.get("run_id", "")
            stage = cd.get("stage", "")
            
            # Detect base features from weights
            sd = cd["model_state_dict"]
            base = 64
            for k, v in sd.items():
                if "encoders.0" in k and "weight" in k and v.dim() == 4:
                    base = v.shape[0]
                    break
            
            info = f"base={base}, epoch {epoch}, PSNR {vpsnr:.2f} dB"
            if stage:
                info += f", stage={stage}"
            if rid:
                info += f", {rid}"
            elif "experiments" in str(cp):
                folder = cp.parent.name
                if folder.startswith("run_"):
                    info += f", {folder}"
            
            label = f"{cp.parent.name}/{cp.name}"
            print(f"    {i+1}. {label} ({info})")
            valid.append((cp, cd))
        except Exception as e:
            print(f"    {i+1}. {cp.parent.name}/{cp.name} (cannot read: {e})")
            valid.append((cp, None))
    
    choice = input(f"  Select checkpoint [1]: ").strip()
    idx = int(choice) - 1 if choice.isdigit() else 0
    idx = max(0, min(idx, len(valid) - 1))
    
    cp_path, cp_data = valid[idx]
    if cp_data is None:
        # Retry loading on actual device
        try:
            cp_data = torch.load(cp_path, map_location=device, weights_only=False)
        except Exception as e:
            print(f"  Error loading checkpoint: {e}")
            return None, None
    
    return cp_path, cp_data


def detect_model_config(state_dict):
    for key, val in state_dict.items():
        if "encoders.0" in key and "weight" in key and val.dim() == 4:
            base_features = val.shape[0]
            break
    else:
        base_features = 64
    
    num_levels = 0
    for key in state_dict:
        if key.startswith("encoders."):
            try:
                level = int(key.split(".")[1])
                num_levels = max(num_levels, level + 1)
            except (ValueError, IndexError):
                pass
    if num_levels == 0:
        num_levels = 4
    
    return base_features, num_levels


def save_visualization(out_dir, name, gt, output_rate, output_norm, input_rate):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("    matplotlib not available, skipping PNG")
        return

    def normalize_for_display(img):
        vmin = float(np.percentile(img, 1))
        vmax = float(np.percentile(img, 99))
        vr = vmax - vmin if (vmax - vmin) > 1e-6 else 1.0
        return np.clip((img - vmin) / vr, 0, 1)

    inp_disp = normalize_for_display(input_rate)
    out_disp = np.clip(output_norm, 0, 1)

    if gt is not None:
        gt_disp = normalize_for_display(gt)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'Inference: {name}', fontsize=16, fontweight='bold')

        axes[0, 0].imshow(gt_disp, cmap='gray', vmin=0, vmax=1)
        axes[0, 0].set_title(f'GT (150K)')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(out_disp, cmap='gray', vmin=0, vmax=1)
        p = psnr(output_norm, normalize_for_display(gt))
        axes[0, 1].set_title(f'Model output\nPSNR={p:.1f} dB')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(inp_disp, cmap='gray', vmin=0, vmax=1)
        axes[0, 2].set_title(f'Input 180K')
        axes[0, 2].axis('off')

        # Residual
        res = output_norm - normalize_for_display(gt)
        rmax = np.percentile(np.abs(res), 99)
        if rmax < 1e-6:
            rmax = 1.0
        im = axes[1, 0].imshow(res, cmap='RdBu_r', vmin=-rmax, vmax=rmax)
        axes[1, 0].set_title(f'Residual (model-GT)\nstd={np.std(res):.2f}')
        axes[1, 0].axis('off')
        plt.colorbar(im, ax=axes[1, 0], fraction=0.046)

        # Center crop detail
        h, w = gt.shape
        ch, cw = h // 2, w // 2
        crop = min(h, w) // 4
        sl = (slice(ch - crop, ch + crop), slice(cw - crop, cw + crop))
        
        axes[1, 1].imshow(gt_disp[sl], cmap='gray', vmin=0, vmax=1)
        axes[1, 1].set_title('GT detail (center)')
        axes[1, 1].axis('off')

        axes[1, 2].imshow(out_disp[sl], cmap='gray', vmin=0, vmax=1)
        axes[1, 2].set_title('Model detail (center)')
        axes[1, 2].axis('off')
    else:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f'Inference: {name}', fontsize=16, fontweight='bold')

        axes[0].imshow(inp_disp, cmap='gray', vmin=0, vmax=1)
        axes[0].set_title(f'Input 180K')
        axes[0].axis('off')

        axes[1].imshow(out_disp, cmap='gray', vmin=0, vmax=1)
        axes[1].set_title(f'Model output')
        axes[1].axis('off')

    plt.tight_layout()
    png_path = out_dir / f"{name}_result.png"
    fig.savefig(png_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    Saved {png_path}")


def main():
    print("=" * 60)
    print("  IR Thermal Image Inference")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    # ── 1. Select checkpoint ──
    print("\n  Step 1: Select model checkpoint")
    print("  " + "-" * 40)
    checkpoints = find_all_checkpoints()
    if checkpoints:
        ckpt_path, ckpt_data = display_checkpoint_menu(checkpoints, device)
        if ckpt_path is None:
            print("  No valid checkpoint selected. Exiting.")
            return
        
        # Reload on actual device if needed
        if str(device) != "cpu":
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        else:
            ckpt = ckpt_data
    else:
        print("  No checkpoints found in checkpoints/ or experiments/")
        ckpt_path = ask_path("Path to checkpoint (.pth)")
        if ckpt_path is None:
            print("  No checkpoint found. Exiting.")
            return
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    state_dict = ckpt["model_state_dict"]
    base_features, num_levels = detect_model_config(state_dict)

    model = IRDenoisingUNet(in_ch=1, out_ch=1, base=base_features,
                            levels=num_levels, residual=False).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"  Loaded: {ckpt_path.parent.name}/{ckpt_path.name} (base={base_features}, levels={num_levels}, "
          f"epoch {ckpt.get('epoch', '?')}, PSNR {ckpt.get('val_psnr', 0):.2f} dB)")
    if ckpt.get('stage'):
        print(f"  Stage: {ckpt['stage']}")
    print(f"  Inference mode: per-image normalization (input → [0,1] → model → [0,1] → output)")

    # ── 2. Inference loop ──
    while True:
        print("\n" + "=" * 60)
        print("  NEW INFERENCE")
        print("=" * 60)
        print("  Supported: .tiff, .tif, .bin, .npy")

        input_path = ask_path("Path to 180K image (Enter to quit)")
        if input_path is None:
            break

        it_180k = ask_float("Integration time 180K (ms)", 5.5)

        print(f"\n  Loading {input_path.name}...")
        input_rate = load_image(input_path, it_180k)
        if input_rate is None:
            continue

        # Run model with per-image normalization
        print("\n  Running model...")
        output_rate, output_norm = run_inference_per_image(model, input_rate, device)
        print(f"    Input range:  {input_rate.min():.1f}-{input_rate.max():.1f} DN/ms")
        print(f"    Output range: {output_rate.min():.1f}-{output_rate.max():.1f} DN/ms")

        # Optional GT
        print("\n  Optional: provide 150K for PSNR comparison")
        gt_path = ask_path("Path to 150K image (Enter to skip)")
        gt = None
        if gt_path:
            it_150k = ask_float("Integration time 150K (ms)", 15.0)
            gt = load_image(gt_path, it_150k)
            if gt is not None:
                # Normalize GT to [0,1] for fair comparison
                gt_norm = normalize_for_display(gt)
                
                # PSNR in normalized [0,1] space (fair comparison)
                p_model_norm = psnr(output_norm, gt_norm)
                
                # DC-subtract baseline (in normalized space)
                dc_sub = input_rate - np.mean(input_rate - gt)
                dc_norm = normalize_for_display(dc_sub)
                p_dc_norm = psnr(dc_norm, gt_norm)
                
                print(f"\n  {'=' * 45}")
                print(f"  PSNR: {input_path.stem}")
                print(f"  {'=' * 45}")
                print(f"    Model:       PSNR = {p_model_norm:.2f} dB")
                print(f"    DC-subtract: PSNR = {p_dc_norm:.2f} dB")
                print(f"    Model vs DC: +{p_model_norm - p_dc_norm:.2f} dB")

        # Save
        out_dir = Path("inference_output")
        out_dir.mkdir(parents=True, exist_ok=True)
        name = input_path.stem

        np.save(out_dir / f"{name}_output.npy", output_rate)
        print(f"\n    Saved .npy to {out_dir}/")

        save_visualization(out_dir, name, gt, output_rate, output_norm, input_rate)

        print()
        again = input("  Run on another image? [Y/n]: ").strip().lower()
        if again == 'n':
            break

    print("\nDone!")


if __name__ == "__main__":
    main()
