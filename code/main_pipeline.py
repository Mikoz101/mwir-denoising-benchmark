"""
=============================================================================
  Paired IR Thermal Image Restoration Pipeline
  150K ↔ 180K MWIR Camera Denoising - Single File
  
  Key: Data is normalized to signal rate (DN/ms) before any processing
  to account for different integration times (150K=15ms, 180K=5.5ms).
  
  Usage:
      python main_pipeline.py
      
  The script interactively asks for file paths and parameters, then:
      1. Analyze noise characteristics (in rate domain)
      2. Train Stage 1 on all pairs (general noise/residual learning)
      3. Train Stage 2 fine-tune on high-frequency pair (detail restoration)
      4. Evaluate on USAF target
=============================================================================
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from pathlib import Path
from collections import defaultdict
import time
import json
import random
import sys
from experiment_tracker import ExperimentTracker


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        DEFAULT PARAMETERS                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

HEIGHT = 512
WIDTH = 640
DTYPE = "uint16"

# Integration times (ms) — critical for normalization
IT_150K = 15.0   # ms — default, can be overridden per pair
IT_180K = 5.5    # ms — default, can be overridden per pair
DARK_CURRENT_OFFSET = 760.0  # DN/ms — consistent across all pairs, used for IT estimation

PATCH_SIZE = 128
PATCHES_PER_IMAGE = 32
STAGE1_EPOCHS = 100
STAGE2_EPOCHS = 50
STAGE1_LR = 1e-3
STAGE2_LR = 1e-4
STAGE3_EPOCHS = 30
STAGE3_LR = 5e-5
BATCH_SIZE = 16
INPUT_MODE = "single_frame"
RESIDUAL_LEARNING = False  # Direct prediction — better when DC offset is large
BASE_FEATURES = 64
NUM_LEVELS = 4
LOSS_FN = "charbonnier+edge"
SSIM_WEIGHT = 0.3
EDGE_WEIGHT = 0.2
FFT_WEIGHT = 0.1
SEED = 42
SAVE_DIR = "checkpoints"
NUM_WORKERS = 4

# Hot pixel removal
HOT_PIXEL_REMOVAL = True      # Enable/disable hot pixel detection and replacement
HOT_PIXEL_THRESHOLD = 5.0     # Std deviations from local median to flag as hot pixel

# Normalization mode:
#   "per_image"    — each image normalized to [0,1] by its own range
#   "independent" — each temperature normalized to [0,1] by its own range (recommended for training)
#   "joint"       — both normalized by combined range
NORM_MODE = "independent"

# Run mode presets (applied at startup)
# "quick"  — small model, few epochs, fast iteration (~15-30 min total)
# "full"   — large model, many epochs, final quality (~hours)
QUICK_PRESETS = {
    "base_features": 32,      # 32 vs 64 → ~4x fewer params
    "num_levels": 3,          # 3 vs 4 → smaller receptive field but faster
    "stage1_epochs": 20,      # 20 vs 100
    "stage2_epochs": 10,      # 10 vs 50
    "patches_per_image": 8,   # 8 vs 32 → 4x less data per epoch
    "batch_size": 32,         # larger batches = fewer steps per epoch
    "max_frames": 30,         # use only 30 frames per pair instead of all
}

FULL_PRESETS = {
    "base_features": 64,
    "num_levels": 4,
    "stage1_epochs": 100,
    "stage2_epochs": 50,
    "patches_per_image": 32,
    "batch_size": 16,
    "max_frames": None,       # use all frames
}

RUN_MODE = "quick"  # default to quick for fast iteration
MAX_FRAMES = None    # limit frames per pair (None = use all)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   INTERACTIVE DATA CONFIGURATION                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def ask_yes_no(prompt, default=True):
    """Ask a yes/no question"""
    hint = "[Y/n]" if default else "[y/N]"
    answer = input(f"  {prompt} {hint}: ").strip().lower()
    if answer == "":
        return default
    return answer in ("y", "yes", "כ", "כן")


def ask_int(prompt, default):
    """Ask for an integer with default"""
    answer = input(f"  {prompt} [{default}]: ").strip()
    if answer == "":
        return default
    try:
        return int(answer)
    except ValueError:
        print(f"    ⚠ Invalid number, using default: {default}")
        return default


def ask_path(prompt):
    """Ask for a file path. If user gives a directory, list BIN files inside it."""
    while True:
        path = input(f"  {prompt}: ").strip().strip('"').strip("'")
        if path == "":
            return None
        p = Path(path)
        
        # If it's a directory, list BIN files and let user choose
        if p.is_dir():
            bin_files = sorted(
                [f for f in p.iterdir() if f.suffix.lower() == ".bin"],
                key=lambda f: f.name
            )
            if len(bin_files) == 0:
                print(f"    ⚠ No .bin files found in: {path}")
                retry = input(f"    Try again? [Y/n]: ").strip().lower()
                if retry in ("n", "no"):
                    return None
                continue
            elif len(bin_files) == 1:
                print(f"    → Found 1 file: {bin_files[0].name}")
                return str(bin_files[0])
            else:
                print(f"    Found {len(bin_files)} .bin files:")
                for i, f in enumerate(bin_files, 1):
                    size_mb = f.stat().st_size / (1024 * 1024)
                    print(f"      {i}. {f.name}  ({size_mb:.1f} MB)")
                choice = input(f"    Choose file number [1-{len(bin_files)}]: ").strip()
                try:
                    idx = int(choice) - 1
                    if 0 <= idx < len(bin_files):
                        return str(bin_files[idx])
                    else:
                        print(f"    ⚠ Invalid choice")
                        continue
                except ValueError:
                    print(f"    ⚠ Invalid input")
                    continue
        
        # It's a file path
        elif p.exists():
            return str(p)
        
        else:
            # Maybe they forgot extension?
            p_bin = p.with_suffix(".bin")
            if p_bin.exists():
                print(f"    → Found: {p_bin.name}")
                return str(p_bin)
            
            print(f"    ⚠ Not found: {path}")
            # Check if parent directory exists and show available files
            if p.parent.is_dir():
                bins = sorted([f.name for f in p.parent.iterdir() if f.suffix.lower() == ".bin"])
                if bins:
                    print(f"    Available .bin files in {p.parent}:")
                    for b in bins[:10]:
                        print(f"      • {b}")
                    if len(bins) > 10:
                        print(f"      ... and {len(bins)-10} more")
            
            retry = input(f"    Try again? [Y/n]: ").strip().lower()
            if retry in ("n", "no"):
                return None


def ask_pair(pair_num, role="training"):
    """Interactively ask for a 150K/180K pair"""
    print(f"\n  ── Pair {pair_num} ({role}) ──")
    
    name = input(f"  Name/label for this pair (e.g. scene01): ").strip()
    if name == "":
        name = f"pair_{pair_num:02d}"
    
    print(f"  Enter paths for '{name}':")
    print(f"  (You can give a directory path — I'll show the BIN files inside)")
    
    # Option: give a single directory containing both files
    first_input = input(f"    150K BIN file or shared directory: ").strip().strip('"').strip("'")
    if first_input == "":
        return None
    
    first_path = Path(first_input)
    
    # If it's a directory with BIN files, let user pick both from same dir
    if first_path.is_dir():
        bin_files = sorted(
            [f for f in first_path.iterdir() if f.suffix.lower() == ".bin"],
            key=lambda f: f.name
        )
        if len(bin_files) == 0:
            print(f"    ⚠ No .bin files in {first_input}")
            return None
        
        print(f"    Found {len(bin_files)} .bin files:")
        for i, f in enumerate(bin_files, 1):
            size_mb = f.stat().st_size / (1024 * 1024)
            # Try to estimate frames from file size
            frame_size = HEIGHT * WIDTH * np.dtype(DTYPE).itemsize
            est_frames = f.stat().st_size // frame_size
            print(f"      {i}. {f.name}  ({size_mb:.1f} MB, ~{est_frames} frames)")
        
        # Pick 150K file
        choice = input(f"    Which is the 150K file? [1-{len(bin_files)}]: ").strip()
        try:
            idx_150 = int(choice) - 1
            path_150k = str(bin_files[idx_150])
        except (ValueError, IndexError):
            print(f"    ⚠ Invalid choice")
            return None
        
        # Pick 180K file
        choice = input(f"    Which is the 180K file? [1-{len(bin_files)}]: ").strip()
        try:
            idx_180 = int(choice) - 1
            path_180k = str(bin_files[idx_180])
        except (ValueError, IndexError):
            print(f"    ⚠ Invalid choice")
            return None
        
        if path_150k == path_180k:
            print(f"    ⚠ 150K and 180K files must be different!")
            return None
    
    else:
        # Standard mode: separate paths
        path_150k = _resolve_file_path(first_input)
        if path_150k is None:
            return None
        
        path_180k = ask_path("    180K BIN file path")
        if path_180k is None:
            return None
    
    # Estimate frames from file size
    file_size = Path(path_150k).stat().st_size
    frame_size = HEIGHT * WIDTH * np.dtype(DTYPE).itemsize
    est_frames = file_size // frame_size
    
    num_frames = ask_int(f"    Number of frames (estimated: {est_frames})", est_frames)
    
    print(f"    ✓ 150K: {Path(path_150k).name}")
    print(f"    ✓ 180K: {Path(path_180k).name}")
    print(f"    ✓ Frames: {num_frames}")
    
    # ── Integration times ──
    it_150k = IT_150K  # always 15ms
    
    print(f"\n    Integration times:")
    print(f"    150K IT = {it_150k} ms (fixed)")
    print(f"    180K IT options:")
    print(f"      1. Use default ({IT_180K} ms)")
    print(f"      2. Enter manually")
    print(f"      3. Estimate from data (using dark current offset)")
    
    it_choice = input(f"    Choice [1/2/3]: ").strip()
    
    if it_choice == "2":
        it_str = input(f"    180K IT in ms: ").strip()
        try:
            it_180k = float(it_str)
        except ValueError:
            print(f"    ⚠ Invalid, using default: {IT_180K}")
            it_180k = IT_180K
    elif it_choice == "3":
        print(f"    Estimating IT from data...", end=" ")
        it_180k = estimate_IT_180k(path_150k, path_180k, num_frames, it_150k)
        print(f"estimated: {it_180k} ms")
        if not ask_yes_no(f"    Use {it_180k} ms?", default=True):
            it_str = input(f"    Enter manually: ").strip()
            try:
                it_180k = float(it_str)
            except ValueError:
                it_180k = IT_180K
    else:
        it_180k = IT_180K
    
    print(f"    ✓ IT: 150K={it_150k}ms, 180K={it_180k}ms (ratio {it_150k/it_180k:.2f}x)")
    
    return (name, path_150k, path_180k, num_frames, it_150k, it_180k)


def _resolve_file_path(path_str):
    """Resolve a path string to an existing file"""
    p = Path(path_str)
    if p.is_file():
        return str(p)
    p_bin = p.with_suffix(".bin")
    if p_bin.is_file():
        return str(p_bin)
    print(f"    ⚠ File not found: {path_str}")
    return None


CONFIG_FILE = "pipeline_config.json"


def save_config(config):
    """Save full configuration to JSON file"""
    config_save = {
        "train_pairs": list(config["train_pairs"]),
        "finetune_pair": config["finetune_pair"],
        "eval_pair": config["eval_pair"],
        "unpaired_150k": config.get("unpaired_150k", []),
        "run_analysis": config["run_analysis"],
        "run_training": config["run_training"],
        "run_evaluation": config["run_evaluation"],
        "params": {
            "IT_150K_ms": IT_150K,
            "IT_180K_ms": IT_180K,
            "stage1_epochs": STAGE1_EPOCHS,
            "stage2_epochs": STAGE2_EPOCHS,
            "stage3_epochs": STAGE3_EPOCHS,
            "stage1_lr": STAGE1_LR,
            "stage2_lr": STAGE2_LR,
            "stage3_lr": STAGE3_LR,
            "batch_size": BATCH_SIZE,
            "patch_size": PATCH_SIZE,
            "patches_per_image": PATCHES_PER_IMAGE,
            "input_mode": INPUT_MODE,
            "base_features": BASE_FEATURES,
            "num_levels": NUM_LEVELS,
            "loss_fn": LOSS_FN,
            "ssim_weight": SSIM_WEIGHT,
            "edge_weight": EDGE_WEIGHT,
            "fft_weight": FFT_WEIGHT,
            "residual_learning": RESIDUAL_LEARNING,
            "norm_mode": NORM_MODE,
            "run_mode": RUN_MODE,
            "max_frames": MAX_FRAMES,
            "registration": REGISTRATION,
            "hot_pixel_removal": HOT_PIXEL_REMOVAL,
            "hot_pixel_threshold": HOT_PIXEL_THRESHOLD,
            "seed": SEED,
        }
    }
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config_save, f, indent=2, ensure_ascii=False)
    print(f"  💾 Config saved to {CONFIG_FILE}")


def load_config():
    """
    Load configuration from JSON file.
    Returns config dict or None if file doesn't exist or is invalid.
    """
    global IT_150K, IT_180K, STAGE1_EPOCHS, STAGE2_EPOCHS, STAGE1_LR, STAGE2_LR
    global STAGE3_EPOCHS, STAGE3_LR
    global BATCH_SIZE, PATCH_SIZE, PATCHES_PER_IMAGE, INPUT_MODE
    global BASE_FEATURES, NUM_LEVELS, LOSS_FN, SSIM_WEIGHT, EDGE_WEIGHT, FFT_WEIGHT, RESIDUAL_LEARNING
    global NORM_MODE, RUN_MODE, MAX_FRAMES, SEED
    
    config_path = Path(CONFIG_FILE)
    if not config_path.exists():
        return None
    
    try:
        with open(config_path, encoding="utf-8") as f:
            saved = json.load(f)
    except (json.JSONDecodeError, IOError):
        print(f"  ⚠ Could not read {CONFIG_FILE}")
        return None
    
    # Validate that all BIN files still exist
    all_pairs = list(saved.get("train_pairs", []))
    if saved.get("finetune_pair"):
        all_pairs.append(saved["finetune_pair"])
    if saved.get("eval_pair"):
        all_pairs.append(saved["eval_pair"])
    
    missing = []
    for pair in all_pairs:
        name = pair[0]
        p150, p180 = pair[1], pair[2]
        if not Path(p150).exists():
            missing.append(p150)
        if not Path(p180).exists():
            missing.append(p180)
    
    if missing:
        print(f"  ⚠ Some files from saved config no longer exist:")
        for m in missing[:5]:
            print(f"      • {m}")
        if len(missing) > 5:
            print(f"      ... and {len(missing)-5} more")
        return None
    
    # Apply saved parameters to globals
    params = saved.get("params", {})
    IT_150K = params.get("IT_150K_ms", IT_150K)
    IT_180K = params.get("IT_180K_ms", IT_180K)
    STAGE1_EPOCHS = params.get("stage1_epochs", STAGE1_EPOCHS)
    STAGE2_EPOCHS = params.get("stage2_epochs", STAGE2_EPOCHS)
    STAGE3_EPOCHS = params.get("stage3_epochs", STAGE3_EPOCHS)
    STAGE1_LR = params.get("stage1_lr", STAGE1_LR)
    STAGE2_LR = params.get("stage2_lr", STAGE2_LR)
    STAGE3_LR = params.get("stage3_lr", STAGE3_LR)
    BATCH_SIZE = params.get("batch_size", BATCH_SIZE)
    PATCH_SIZE = params.get("patch_size", PATCH_SIZE)
    PATCHES_PER_IMAGE = params.get("patches_per_image", PATCHES_PER_IMAGE)
    INPUT_MODE = params.get("input_mode", INPUT_MODE)
    BASE_FEATURES = params.get("base_features", BASE_FEATURES)
    NUM_LEVELS = params.get("num_levels", NUM_LEVELS)
    LOSS_FN = params.get("loss_fn", LOSS_FN)
    SSIM_WEIGHT = params.get("ssim_weight", SSIM_WEIGHT)
    EDGE_WEIGHT = params.get("edge_weight", EDGE_WEIGHT)
    FFT_WEIGHT = params.get("fft_weight", FFT_WEIGHT)
    RESIDUAL_LEARNING = params.get("residual_learning", RESIDUAL_LEARNING)
    NORM_MODE = params.get("norm_mode", NORM_MODE)
    RUN_MODE = params.get("run_mode", RUN_MODE)
    # Reapply mode presets — ensures changing run_mode in config overrides all related params
    apply_run_mode(RUN_MODE)
    MAX_FRAMES = params.get("max_frames", MAX_FRAMES)
    global REGISTRATION
    REGISTRATION = params.get("registration", REGISTRATION)
    global HOT_PIXEL_REMOVAL, HOT_PIXEL_THRESHOLD
    HOT_PIXEL_REMOVAL = params.get("hot_pixel_removal", HOT_PIXEL_REMOVAL)
    HOT_PIXEL_THRESHOLD = params.get("hot_pixel_threshold", HOT_PIXEL_THRESHOLD)
    SEED = params.get("seed", SEED)
    
    def _compat_pair(p):
        """Ensure pair tuple has 6 elements (backward compat with 4-element tuples)"""
        t = tuple(p)
        if len(t) == 4:
            return t + (IT_150K, IT_180K)
        return t
    
    config = {
        "train_pairs": [_compat_pair(p) for p in saved.get("train_pairs", [])],
        "finetune_pair": _compat_pair(saved["finetune_pair"]) if saved.get("finetune_pair") else None,
        "eval_pair": _compat_pair(saved["eval_pair"]) if saved.get("eval_pair") else None,
        "unpaired_150k": [tuple(p) for p in saved.get("unpaired_150k", [])],
        "run_analysis": saved.get("run_analysis", True),
        "run_training": saved.get("run_training", True),
        "run_evaluation": saved.get("run_evaluation", True),
    }
    
    return config


def print_config_summary(config):
    """Print a summary of the current configuration"""
    print("\n" + "─" * 60)
    print("  📋 CONFIGURATION SUMMARY")
    print("─" * 60)
    print(f"  Training pairs:  {len(config['train_pairs'])}")
    for pair in config['train_pairs']:
        name, p150, p180, nf = pair[0], pair[1], pair[2], pair[3]
        it150 = pair[4] if len(pair) > 4 else IT_150K
        it180 = pair[5] if len(pair) > 5 else IT_180K
        print(f"    • {name}: {nf} frames, IT=({it150}/{it180}ms)")
        print(f"      150K: {Path(p150).name}")
        print(f"      180K: {Path(p180).name}")
    if config["finetune_pair"]:
        p = config["finetune_pair"]
        print(f"  Fine-tune pair:  {p[0]} ({p[3]} frames, IT={p[4] if len(p)>4 else IT_150K}/{p[5] if len(p)>5 else IT_180K}ms)")
    else:
        print(f"  Fine-tune pair:  None")
    if config["eval_pair"]:
        p = config["eval_pair"]
        print(f"  Eval pair:       {p[0]} ({p[3]} frames, IT={p[4] if len(p)>4 else IT_150K}/{p[5] if len(p)>5 else IT_180K}ms)")
    else:
        print(f"  Eval pair:       None")
    print(f"  Steps:           {'Analysis ' if config['run_analysis'] else ''}"
          f"{'→ Training ' if config['run_training'] else ''}"
          f"{'→ Evaluation' if config['run_evaluation'] else ''}")
    if config["run_training"]:
        print(f"  Run mode:        {RUN_MODE.upper()}"
              f"{f' (max {MAX_FRAMES} frames/pair)' if MAX_FRAMES else ''}")
        print(f"  IT:              150K={IT_150K}ms, 180K={IT_180K}ms (ratio {IT_150K/IT_180K:.2f}x)")
        print(f"  Epochs:          Stage1={STAGE1_EPOCHS}"
              f"{f', Stage2={STAGE2_EPOCHS}' if config['finetune_pair'] else ''}")
        print(f"  LR:              Stage1={STAGE1_LR}, Stage2={STAGE2_LR}")
        print(f"  Batch/Patch:     {BATCH_SIZE} / {PATCH_SIZE}×{PATCH_SIZE}")
        print(f"  Patches/image:   {PATCHES_PER_IMAGE}")
        print(f"  Input mode:      {INPUT_MODE}")
        print(f"  Model:           base={BASE_FEATURES}, levels={NUM_LEVELS}, "
              f"residual={RESIDUAL_LEARNING}")
        print(f"  Normalization:   {NORM_MODE}")
        print(f"  Hot pixel removal: {'ON (threshold={:.1f}σ)'.format(HOT_PIXEL_THRESHOLD) if HOT_PIXEL_REMOVAL else 'OFF'}")
        print(f"  Loss:            {LOSS_FN}" +
              (f" (edge={EDGE_WEIGHT}, fft={FFT_WEIGHT})" if "edge" in LOSS_FN or "fft" in LOSS_FN else "") +
              (f" (SSIM weight={SSIM_WEIGHT})" if "ssim" in LOSS_FN else ""))
    print("─" * 60)


def apply_run_mode(mode):
    """Apply quick/full presets to global parameters"""
    global RUN_MODE, MAX_FRAMES, BASE_FEATURES, NUM_LEVELS
    global STAGE1_EPOCHS, STAGE2_EPOCHS, PATCHES_PER_IMAGE, BATCH_SIZE
    
    presets = QUICK_PRESETS if mode == "quick" else FULL_PRESETS
    RUN_MODE = mode
    BASE_FEATURES = presets["base_features"]
    NUM_LEVELS = presets["num_levels"]
    STAGE1_EPOCHS = presets["stage1_epochs"]
    STAGE2_EPOCHS = presets["stage2_epochs"]
    PATCHES_PER_IMAGE = presets["patches_per_image"]
    BATCH_SIZE = presets["batch_size"]
    MAX_FRAMES = presets["max_frames"]


def ask_run_mode():
    """Ask user for quick/full run mode"""
    print("\n  🚀 RUN MODE")
    print("    quick — small model, 20 epochs, ~15-30 min (for testing)")
    print("    full  — large model, 100 epochs, ~hours (for final results)")
    mode = input(f"    Choice [{RUN_MODE}]: ").strip().lower()
    if mode in ("quick", "full"):
        apply_run_mode(mode)
    else:
        apply_run_mode(RUN_MODE)
    print(f"    → {RUN_MODE} mode: {BASE_FEATURES} features, {STAGE1_EPOCHS} epochs, "
          f"{PATCHES_PER_IMAGE} patches/img"
          f"{f', max {MAX_FRAMES} frames/pair' if MAX_FRAMES else ''}")


def interactive_setup():
    """
    Interactive configuration — checks for saved config first,
    then asks user for paths and parameters if needed.
    Returns a config dict.
    """
    # ── Check for saved config ──
    saved_config = load_config()
    
    if saved_config is not None:
        print("\n" + "=" * 60)
        print(f"  📂 Found saved configuration ({CONFIG_FILE})")
        print("=" * 60)
        
        print_config_summary(saved_config)
        
        print("\n  Options:")
        print("    1. Use saved config as-is")
        print("    2. Use saved config but change which steps/mode to run")
        print("    3. Start fresh (new configuration)")
        
        choice = input("\n  Choose [1/2/3]: ").strip()
        
        if choice == "1":
            print("  ✓ Using saved configuration")
            return saved_config
        
        elif choice == "2":
            # Always ask run mode when changing settings
            ask_run_mode()
            
            print("\n  🔄 SELECT STEPS TO RUN")
            saved_config["run_analysis"] = ask_yes_no("Run noise analysis?", 
                                                       default=saved_config["run_analysis"])
            saved_config["run_training"] = ask_yes_no("Run training?",
                                                       default=saved_config["run_training"])
            if saved_config["eval_pair"]:
                saved_config["run_evaluation"] = ask_yes_no("Run evaluation?",
                                                             default=saved_config["run_evaluation"])
            
            # Allow changing key training params
            if saved_config["run_training"]:
                if ask_yes_no("Change training parameters?", default=False):
                    _ask_training_params(saved_config)
            
            save_config(saved_config)
            return saved_config
        
        # choice == "3" or anything else → fall through to fresh setup
        print("  Starting fresh configuration...\n")
    
    # ── Fresh interactive setup ──
    print("\n" + "=" * 60)
    print("  🔧 NEW CONFIGURATION")
    print("=" * 60)
    
    # Run mode first — sets defaults for everything
    ask_run_mode()
    
    config = {
        "train_pairs": [],
        "finetune_pair": None,
        "eval_pair": None,
        "run_analysis": True,
        "run_training": True,
        "run_evaluation": True,
    }
    
    # ── Training pairs ──
    print("\n  📂 TRAINING PAIRS")
    print("  Add your 150K/180K BIN file pairs for training.")
    print("  These can include low-frequency and high-frequency scenes.")
    print("  Enter an empty name or path to stop adding pairs.\n")
    
    pair_num = 1
    while True:
        pair = ask_pair(pair_num, "training")
        if pair is None:
            if pair_num == 1:
                print("  ⚠ No training pairs entered!")
                if not ask_yes_no("Continue anyway (evaluation only)?", default=False):
                    sys.exit(0)
                config["run_training"] = False
            break
        config["train_pairs"].append(pair)
        pair_num += 1
        
        if not ask_yes_no("Add another training pair?", default=True):
            break
    
    print(f"\n  ✓ {len(config['train_pairs'])} training pairs configured")
    
    # ── Fine-tune pair ──
    if config["run_training"] and len(config["train_pairs"]) > 0:
        print("\n  📂 FINE-TUNE PAIR (Stage 2)")
        print("  Optional: a pair with rich high-frequency content for detail refinement.")
        
        if ask_yes_no("Add a fine-tune pair?", default=True):
            pair = ask_pair(1, "fine-tune")
            config["finetune_pair"] = pair
    
    # ── Evaluation pair ──
    print("\n  📂 EVALUATION PAIR")
    print("  Optional: USAF target or similar for quantitative evaluation.")
    print("  This pair will NOT be used for training.")
    
    if ask_yes_no("Add an evaluation pair?", default=True):
        pair = ask_pair(1, "evaluation")
        config["eval_pair"] = pair
        config["run_evaluation"] = pair is not None
    else:
        config["run_evaluation"] = False
    
    # ── Training parameters ──
    if config["run_training"]:
        _ask_training_params(config)
    
    # ── Which steps to run ──
    print("\n  🔄 PIPELINE STEPS")
    config["run_analysis"] = ask_yes_no("Run noise analysis?", default=True)
    if not config["run_training"]:
        print("  Training: skipped (no training pairs)")
    
    # ── Summary ──
    print_config_summary(config)
    
    if not ask_yes_no("Start pipeline?", default=True):
        print("  Aborted.")
        sys.exit(0)
    
    # ── Save config ──
    save_config(config)
    
    return config


def _ask_training_params(config):
    """Ask user for training parameters, updating globals"""
    print("\n  ⚙️  TRAINING PARAMETERS")
    print("  Press Enter to accept defaults.\n")
    
    global STAGE1_EPOCHS, STAGE2_EPOCHS, BATCH_SIZE, PATCH_SIZE
    global PATCHES_PER_IMAGE, INPUT_MODE, BASE_FEATURES
    global IT_150K, IT_180K, NORM_MODE, RESIDUAL_LEARNING, MAX_FRAMES
    
    # Integration times
    print("  Integration times (critical for normalization):")
    it_150 = input(f"    150K integration time in ms [{IT_150K}]: ").strip()
    if it_150:
        try:
            IT_150K = float(it_150)
        except ValueError:
            print(f"    ⚠ Invalid, using default: {IT_150K}")
    
    it_180 = input(f"    180K integration time in ms [{IT_180K}]: ").strip()
    if it_180:
        try:
            IT_180K = float(it_180)
        except ValueError:
            print(f"    ⚠ Invalid, using default: {IT_180K}")
    
    print(f"    → IT ratio: 150K/180K = {IT_150K/IT_180K:.2f}x\n")
    
    # Normalization mode
    print("  Normalization mode:")
    print("    per_image    — each image normalized by its own range (most robust)")
    print("    independent — each temp normalized separately (removes DC offset)")
    print("    joint       — both normalized by combined range")
    nm = input(f"    Choice [{NORM_MODE}]: ").strip()
    if nm in ("per_image", "independent", "joint"):
        NORM_MODE = nm
    
    STAGE1_EPOCHS = ask_int("Stage 1 epochs", STAGE1_EPOCHS)
    if config.get("finetune_pair"):
        STAGE2_EPOCHS = ask_int("Stage 2 epochs", STAGE2_EPOCHS)
    BATCH_SIZE = ask_int("Batch size", BATCH_SIZE)
    PATCH_SIZE = ask_int("Patch size", PATCH_SIZE)
    PATCHES_PER_IMAGE = ask_int("Patches per image", PATCHES_PER_IMAGE)
    BASE_FEATURES = ask_int("Base features (model width)", BASE_FEATURES)
    
    mode = input(f"  Input mode - single_frame / mean_frame [{INPUT_MODE}]: ").strip()
    if mode in ("single_frame", "mean_frame"):
        INPUT_MODE = mode


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        BIN FILE LOADER                                  ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def load_bin_file(path, height=HEIGHT, width=WIDTH, num_frames=100, dtype=DTYPE):
    """Load raw BIN file into numpy array → (num_frames, height, width) float32"""
    np_dtype = np.dtype(dtype)
    raw = np.fromfile(path, dtype=np_dtype)
    
    expected_size = num_frames * height * width
    actual_size = raw.size
    
    if actual_size != expected_size:
        frame_size = height * width
        inferred_frames = actual_size // frame_size
        if inferred_frames * frame_size == actual_size:
            print(f"    ⚠ Expected {num_frames} frames, found {inferred_frames} in {Path(path).name}")
            num_frames = inferred_frames
        else:
            raise ValueError(
                f"File size mismatch: {path}\n"
                f"  Expected: {expected_size} pixels ({num_frames}×{height}×{width})\n"
                f"  Got: {actual_size} pixels"
            )
    
    return raw.reshape(num_frames, height, width).astype(np.float32)


def normalize_to_rate(frames, integration_time_ms):
    """
    Convert raw DN values to signal rate (DN/ms).
    This removes the integration time dependency so that
    150K (IT=15ms) and 180K (IT=5.5ms) are directly comparable.
    
    Args:
        frames: (N, H, W) raw frames
        integration_time_ms: integration time in milliseconds
    Returns:
        (N, H, W) signal rate in DN/ms
    """
    return frames / integration_time_ms


def estimate_IT_180k(path_150k, path_180k, num_frames, it_150k=None):
    """
    Estimate the 180K integration time from the data using the known
    dark current offset between 150K and 180K (~760 DN/ms).
    
    Logic:
        mean_150k_rate = mean(raw_150k) / it_150k
        mean_180k_rate = mean(raw_180k) / it_180k
        residual ≈ DARK_CURRENT_OFFSET
        → it_180k ≈ mean(raw_180k) / (mean(raw_150k)/it_150k + DARK_CURRENT_OFFSET)
    """
    if it_150k is None:
        it_150k = IT_150K
    
    n_sample = min(10, num_frames)
    raw_150k = load_bin_file(path_150k, num_frames=num_frames)[:n_sample]
    raw_180k = load_bin_file(path_180k, num_frames=num_frames)[:n_sample]
    
    mean_raw_150k = float(np.mean(raw_150k))
    mean_raw_180k = float(np.mean(raw_180k))
    
    rate_150k = mean_raw_150k / it_150k
    expected_rate_180k = rate_150k + DARK_CURRENT_OFFSET
    
    it_180k_est = mean_raw_180k / expected_rate_180k
    return round(it_180k_est, 2)



def phase_correlation_shift(img_ref, img_mov):
    """
    Estimate (dy, dx) translation between two images using phase correlation.
    Works in frequency domain - immune to DC offset and brightness differences.
    
    Args:
        img_ref: reference image (2D numpy array)
        img_mov: image to align (2D numpy array)
    Returns:
        (dy, dx): integer pixel shift to apply to img_mov
        confidence: peak sharpness (higher = more reliable)
    """
    ref = (img_ref - np.mean(img_ref)) / (np.std(img_ref) + 1e-10)
    mov = (img_mov - np.mean(img_mov)) / (np.std(img_mov) + 1e-10)
    
    F_ref = np.fft.fft2(ref)
    F_mov = np.fft.fft2(mov)
    
    cross = F_ref * np.conj(F_mov)
    cross /= (np.abs(cross) + 1e-10)
    
    corr = np.fft.ifft2(cross).real
    
    h, w = corr.shape
    peak_idx = np.unravel_index(np.argmax(corr), corr.shape)
    
    dy = peak_idx[0] if peak_idx[0] < h // 2 else peak_idx[0] - h
    dx = peak_idx[1] if peak_idx[1] < w // 2 else peak_idx[1] - w
    
    peak_val = corr[peak_idx]
    corr_no_peak = corr.copy()
    py, px = peak_idx
    y1, y2 = max(0, py-2), min(h, py+3)
    x1, x2 = max(0, px-2), min(w, px+3)
    corr_no_peak[y1:y2, x1:x2] = 0
    confidence = peak_val / (np.std(corr_no_peak) + 1e-10)
    
    return (int(dy), int(dx)), float(confidence)


def align_and_crop(frames_a, frames_b, dy, dx):
    """
    Crop two frame stacks to their overlapping region after a (dy,dx) shift.
    No interpolation - integer pixel crop only.
    
    Args:
        frames_a: (N, H, W) reference frames
        frames_b: (N, H, W) frames to align  
        dy, dx: shift of b relative to a
    Returns:
        cropped_a, cropped_b: aligned and cropped frame stacks
    """
    h, w = frames_a.shape[1], frames_a.shape[2]
    
    y_start_a = max(0, dy)
    y_start_b = max(0, -dy)
    x_start_a = max(0, dx)
    x_start_b = max(0, -dx)
    
    overlap_h = h - abs(dy)
    overlap_w = w - abs(dx)
    
    if overlap_h <= 0 or overlap_w <= 0:
        raise ValueError(f"No overlap after shift dy={dy}, dx={dx}")
    
    cropped_a = frames_a[:, y_start_a:y_start_a+overlap_h, x_start_a:x_start_a+overlap_w]
    cropped_b = frames_b[:, y_start_b:y_start_b+overlap_h, x_start_b:x_start_b+overlap_w]
    
    return cropped_a, cropped_b


# Registration settings
REGISTRATION = "none"           # "none", "auto"
REG_MIN_CONFIDENCE = 5.0        # below this, skip (unreliable)
REG_MAX_SHIFT = 100             # above this, skip (probably wrong)


def remove_hot_pixels(frames, threshold=HOT_PIXEL_THRESHOLD):
    """
    Detect and replace hot/dead pixels in a frame stack.
    
    Method: For each pixel, compute its temporal mean across frames.
    Compare each pixel's mean to the median of its 5x5 spatial neighborhood.
    If |pixel - local_median| > threshold * local_std → hot pixel.
    Replace hot pixels with their local median value in each frame.
    
    Only flagged pixels are modified — the rest of the image is untouched.
    
    Args:
        frames: (N, H, W) frame stack
        threshold: number of local std deviations to flag as hot
    Returns:
        cleaned: (N, H, W) frame stack with hot pixels replaced
        mask: (H, W) boolean mask of detected hot pixels
    """
    from scipy.ndimage import median_filter, generic_filter
    
    # Use temporal mean to build a stable hot pixel map
    temporal_mean = np.mean(frames, axis=0)
    
    # Local median in 5x5 neighborhood
    local_med = median_filter(temporal_mean, size=5)
    
    # Local MAD (median absolute deviation) as robust std estimate
    def mad_filter(x):
        med = np.median(x)
        return np.median(np.abs(x - med)) * 1.4826  # scale to match std
    
    local_std = generic_filter(temporal_mean, mad_filter, size=5)
    local_std = np.maximum(local_std, 1e-6)  # avoid division by zero
    
    # Detect hot/dead pixels
    deviation = np.abs(temporal_mean - local_med) / local_std
    mask = deviation > threshold
    
    n_hot = np.sum(mask)
    if n_hot == 0:
        return frames, mask
    
    pct = n_hot / mask.size * 100
    print(f"    Hot pixel removal: {n_hot} pixels ({pct:.2f}%) detected, replacing with local median")
    
    # Replace hot pixels in each frame
    cleaned = frames.copy()
    for i in range(len(cleaned)):
        frame_med = median_filter(cleaned[i], size=5)
        cleaned[i][mask] = frame_med[mask]
    
    return cleaned, mask


def load_pair_as_rates(path_150k, path_180k, num_frames, it_150k=None, it_180k=None, apply_reg=True):
    """
    Load a 150K/180K pair and normalize both to signal rate (DN/ms).
    If MAX_FRAMES is set, loads only that many frames for speed.
    
    Args:
        it_150k, it_180k: per-pair integration times (ms). Defaults to globals.
    """
    if it_150k is None:
        it_150k = IT_150K
    if it_180k is None:
        it_180k = IT_180K
    
    frames_to_load = num_frames
    if MAX_FRAMES is not None and MAX_FRAMES < num_frames:
        frames_to_load = MAX_FRAMES
    
    frames_150k = load_bin_file(path_150k, num_frames=num_frames)
    frames_180k = load_bin_file(path_180k, num_frames=num_frames)
    
    if frames_to_load < num_frames:
        frames_150k = frames_150k[:frames_to_load]
        frames_180k = frames_180k[:frames_to_load]
    
    # Hot pixel removal (before rate conversion)
    if HOT_PIXEL_REMOVAL:
        frames_150k, _ = remove_hot_pixels(frames_150k, HOT_PIXEL_THRESHOLD)
        frames_180k, _ = remove_hot_pixels(frames_180k, HOT_PIXEL_THRESHOLD)
    
    rates_150k = normalize_to_rate(frames_150k, it_150k)
    rates_180k = normalize_to_rate(frames_180k, it_180k)
    
    # ── Registration (phase correlation) ──
    if REGISTRATION == "auto" and apply_reg:
        mean_150 = np.mean(rates_150k, axis=0)
        mean_180 = np.mean(rates_180k, axis=0)
        (dy, dx), confidence = phase_correlation_shift(mean_150, mean_180)
        
        shift_mag = (dy**2 + dx**2) ** 0.5
        if shift_mag < 0.5:
            pass  # no shift needed
        elif confidence < REG_MIN_CONFIDENCE:
            print(f"      ⚠ Registration skipped: low confidence ({confidence:.1f})")
        elif shift_mag > REG_MAX_SHIFT:
            print(f"      ⚠ Registration skipped: shift too large ({dy},{dx} = {shift_mag:.0f}px)")
        else:
            h_orig, w_orig = rates_150k.shape[1], rates_150k.shape[2]
            rates_150k, rates_180k = align_and_crop(rates_150k, rates_180k, dy, dx)
            h_new, w_new = rates_150k.shape[1], rates_150k.shape[2]
            lost_pct = (1 - (h_new * w_new) / (h_orig * w_orig)) * 100
            print(f"      Registration: shift=({dy},{dx}), conf={confidence:.1f}, "
                  f"crop={h_new}x{w_new} ({lost_pct:.1f}% lost)")
    
    return rates_150k, rates_180k


def compute_temporal_stats(frames):
    """Compute temporal mean, std, variance from frame stack"""
    return {
        "mean": np.mean(frames, axis=0),
        "std": np.std(frames, axis=0),
        "var": np.var(frames, axis=0),
    }


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        NOISE ANALYSIS                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def analyze_pair(name, path_150k, path_180k, num_frames, it_150k=None, it_180k=None):
    """Analyze noise characteristics of a single 150K/180K pair (IT-normalized)"""
    if it_150k is None:
        it_150k = IT_150K
    if it_180k is None:
        it_180k = IT_180K
    print(f"\n  {'─'*45}")
    print(f"  📊 {name}")
    print(f"  {'─'*45}")
    
    # Load and normalize to signal rate (DN/ms)
    rates_150k, rates_180k = load_pair_as_rates(path_150k, path_180k, num_frames, it_150k, it_180k)
    
    stats_150k = compute_temporal_stats(rates_150k)
    stats_180k = compute_temporal_stats(rates_180k)
    
    result = {"name": name}
    
    # Also load raw for reference
    raw_150k = load_bin_file(path_150k, num_frames=num_frames)
    raw_180k = load_bin_file(path_180k, num_frames=num_frames)
    
    # Raw signal levels
    raw_mean_150k = float(np.mean(raw_150k))
    raw_mean_180k = float(np.mean(raw_180k))
    print(f"    Raw signal: 150K={raw_mean_150k:.0f} (IT={IT_150K}ms), "
          f"180K={raw_mean_180k:.0f} (IT={IT_180K}ms)")
    
    # Signal rates (should be comparable now)
    result["rate_150k"] = float(np.mean(stats_150k["mean"]))
    result["rate_180k"] = float(np.mean(stats_180k["mean"]))
    rate_diff_pct = (result["rate_180k"] - result["rate_150k"]) / result["rate_150k"] * 100
    print(f"    Signal rate: 150K={result['rate_150k']:.1f}, "
          f"180K={result['rate_180k']:.1f} DN/ms "
          f"(diff: {rate_diff_pct:+.1f}%)")
    
    # Residual difference after IT normalization (should be small if NUC + IT correction works)
    residual = stats_180k["mean"] - stats_150k["mean"]
    result["residual_mean"] = float(np.mean(residual))
    result["residual_std"] = float(np.std(residual))
    print(f"    Residual (180K-150K rate): {result['residual_mean']:.2f} ± {result['residual_std']:.2f} DN/ms")
    
    # Temporal noise in rate domain
    result["noise_rate_150k"] = float(np.mean(stats_150k["std"]))
    result["noise_rate_180k"] = float(np.mean(stats_180k["std"]))
    result["noise_ratio"] = result["noise_rate_180k"] / max(result["noise_rate_150k"], 1e-6)
    print(f"    Noise rate: 150K={result['noise_rate_150k']:.3f}, "
          f"180K={result['noise_rate_180k']:.3f} DN/ms "
          f"(×{result['noise_ratio']:.2f})")
    
    # SNR comparison
    snr_150k = result["rate_150k"] / max(result["noise_rate_150k"], 1e-6)
    snr_180k = result["rate_180k"] / max(result["noise_rate_180k"], 1e-6)
    print(f"    SNR: 150K={snr_150k:.1f}, 180K={snr_180k:.1f}")
    
    # Frequency content
    fft = np.fft.fftshift(np.fft.fft2(stats_150k["mean"]))
    magnitude = np.abs(fft)
    cy, cx = HEIGHT // 2, WIDTH // 2
    y, x = np.ogrid[:HEIGHT, :WIDTH]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)
    r_max = min(cy, cx)
    radial = np.zeros(r_max)
    for ri in range(r_max):
        mask = r == ri
        if mask.sum() > 0:
            radial[ri] = np.mean(magnitude[mask])
    
    mid = r_max // 3
    hf_ratio = np.sum(radial[mid:]) / max(np.sum(radial[:mid]), 1e-6)
    result["hf_ratio"] = float(hf_ratio)
    label = "🔷 high-freq" if hf_ratio > 0.1 else "🔶 low-freq"
    print(f"    Frequency content: {label} (ratio={hf_ratio:.4f})")
    
    return result


def run_analysis(pairs):
    """Analyze all pairs and print summary"""
    print("\n" + "=" * 60)
    print("  STEP 1: NOISE ANALYSIS")
    print("=" * 60)
    
    all_results = []
    for pair in pairs:
        name, p150, p180, nf = pair[0], pair[1], pair[2], pair[3]
        it150 = pair[4] if len(pair) > 4 else IT_150K
        it180 = pair[5] if len(pair) > 5 else IT_180K
        result = analyze_pair(name, p150, p180, nf, it150, it180)
        all_results.append(result)
    
    # Summary
    residuals = [r["residual_mean"] for r in all_results]
    noise_ratios = [r["noise_ratio"] for r in all_results]
    print(f"\n  {'─'*45}")
    print(f"  Summary across {len(all_results)} scenes (IT-normalized to DN/ms):")
    print(f"    Residual (180K-150K rate): {np.mean(residuals):.2f} ± {np.std(residuals):.2f} DN/ms")
    print(f"    Noise ratio (180K/150K):   {np.mean(noise_ratios):.2f} ± {np.std(noise_ratios):.2f}")
    
    if abs(np.mean(residuals)) < 1.0:
        print(f"    → IT normalization effective ✓ (small residual)")
    else:
        print(f"    → Residual signal difference remains (may include temperature-dependent effects)")
    
    hf = [r for r in all_results if r["hf_ratio"] > 0.1]
    lf = [r for r in all_results if r["hf_ratio"] <= 0.1]
    print(f"    High-freq scenes: {len(hf)}, Low-freq scenes: {len(lf)}")
    
    # Save
    save_path = Path(SAVE_DIR) / "noise_analysis.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)
    print(f"    Saved to {save_path}")
    
    return all_results


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        DATASET                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class PairedPatchDataset(Dataset):
    """
    Paired dataset: input = 180K frames, ground truth = mean of 150K frames.
    Extracts random patches for training.
    """
    
    def __init__(self, patches, augment=True):
        self.patches = patches
        self.augment = augment
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        inp, gt = self.patches[idx]
        inp = inp.copy()
        gt = gt.copy()
        
        if self.augment:
            if random.random() > 0.5:
                inp = np.flip(inp, axis=1).copy()
                gt = np.flip(gt, axis=1).copy()
            if random.random() > 0.5:
                inp = np.flip(inp, axis=0).copy()
                gt = np.flip(gt, axis=0).copy()
            k = random.randint(0, 3)
            if k > 0:
                inp = np.rot90(inp, k).copy()
                gt = np.rot90(gt, k).copy()
        
        return (
            torch.from_numpy(inp).unsqueeze(0).float(),
            torch.from_numpy(gt).unsqueeze(0).float(),
        )


def extract_patches_from_pair(path_150k, path_180k, num_frames, 
                                patch_size=PATCH_SIZE, patches_per_image=PATCHES_PER_IMAGE,
                                input_mode="single_frame", it_150k=None, it_180k=None):
    """
    Extract normalized paired patches from a 150K/180K pair.
    
    Both channels are first converted to signal rate (DN/ms) to remove
    integration time differences (150K=15ms, 180K=5.5ms).
    
    Normalization modes:
      "independent": each temperature normalized by its own range → [0,1]
          - Implicitly removes DC offset (~760 DN/ms)
          - Network focuses on noise removal + structural mapping
          - Both input and target have full [0,1] dynamic range
      "joint": both normalized by combined range
          - Preserves absolute relationship
          - Input in [0.7-1.0], target in [0.05-0.12] — large gap
    
    Returns: patches list, norm_params dict
    """
    # Load and normalize to signal rate
    rates_150k, rates_180k = load_pair_as_rates(path_150k, path_180k, num_frames, it_150k, it_180k)
    
    # Ground truth: temporal mean of 150K rates (low noise, long IT)
    gt_full = np.mean(rates_150k, axis=0)
    
    # Normalization
    if NORM_MODE == "per_image":
        # Each image normalized to [0,1] by its OWN range
        # This makes the model agnostic to absolute signal levels
        # and robust to different scenes/temperatures at inference
        norm_params = {"mode": "per_image"}
        
        def normalize_image(img):
            vmin = float(np.percentile(img, 1))
            vmax = float(np.percentile(img, 99))
            vrange = vmax - vmin
            if vrange < 1e-6:
                vrange = 1.0
            return np.clip((img - vmin) / vrange, 0, 1)
        
        gt_norm = normalize_image(gt_full)
    
    elif NORM_MODE == "independent":
        # 150K normalized by 150K range, 180K by 180K range
        gt_vals = rates_150k.ravel()
        inp_vals = rates_180k.ravel()
        
        vmin_150 = float(np.percentile(gt_vals, 0.5))
        vmax_150 = float(np.percentile(gt_vals, 99.5))
        vrange_150 = vmax_150 - vmin_150
        if vrange_150 < 1e-6:
            vrange_150 = 1.0
        
        vmin_180 = float(np.percentile(inp_vals, 0.5))
        vmax_180 = float(np.percentile(inp_vals, 99.5))
        vrange_180 = vmax_180 - vmin_180
        if vrange_180 < 1e-6:
            vrange_180 = 1.0
        
        norm_params = {
            "mode": "independent",
            "vmin_150": vmin_150, "vmax_150": vmax_150, "vrange_150": vrange_150,
            "vmin_180": vmin_180, "vmax_180": vmax_180, "vrange_180": vrange_180,
        }
        
        def normalize_gt(img):
            return np.clip((img - vmin_150) / vrange_150, 0, 1)
        
        def normalize_input(img):
            return np.clip((img - vmin_180) / vrange_180, 0, 1)
    
    else:  # joint
        all_vals = np.concatenate([rates_150k.ravel(), rates_180k.ravel()])
        vmin = float(np.percentile(all_vals, 0.5))
        vmax = float(np.percentile(all_vals, 99.5))
        vrange = vmax - vmin
        if vrange < 1e-6:
            vrange = 1.0
        
        norm_params = {
            "mode": "joint",
            "vmin": vmin, "vmax": vmax, "vrange": vrange,
        }
        
        def normalize_gt(img):
            return np.clip((img - vmin) / vrange, 0, 1)
        
        def normalize_input(img):
            return np.clip((img - vmin) / vrange, 0, 1)
    
    if NORM_MODE != "per_image":
        gt_norm = normalize_gt(gt_full)
    
    # Choose input frames
    if input_mode == "single_frame":
        input_frames = rates_180k
    else:
        input_frames = np.mean(rates_180k, axis=0)[np.newaxis, ...]
    
    patches = []
    ps = patch_size
    h, w = HEIGHT, WIDTH
    
    for frame_idx in range(len(input_frames)):
        if NORM_MODE == "per_image":
            inp_norm = normalize_image(input_frames[frame_idx])
        else:
            inp_norm = normalize_input(input_frames[frame_idx])
        for _ in range(patches_per_image):
            top = random.randint(0, h - ps)
            left = random.randint(0, w - ps)
            patches.append((
                inp_norm[top:top+ps, left:left+ps].copy(),
                gt_norm[top:top+ps, left:left+ps].copy(),
            ))
    
    return patches, norm_params


def build_all_datasets(pairs, input_mode="single_frame", val_fraction=0.1):
    """Build train/val datasets from all pairs"""
    all_patches = []
    all_norm_params = []
    
    for i, pair in enumerate(pairs):
        name, p150, p180, nf = pair[0], pair[1], pair[2], pair[3]
        it150 = pair[4] if len(pair) > 4 else IT_150K
        it180 = pair[5] if len(pair) > 5 else IT_180K
        print(f"    Loading pair {i+1}/{len(pairs)}: {name} (IT={it150}/{it180})...", end=" ")
        patches, norm_params = extract_patches_from_pair(p150, p180, nf, input_mode=input_mode, it_150k=it150, it_180k=it180)
        all_patches.extend(patches)
        norm_params["name"] = name
        all_norm_params.append(norm_params)
        print(f"{len(patches)} patches")
    
    random.shuffle(all_patches)
    
    n_val = max(1, int(len(all_patches) * val_fraction))
    n_train = len(all_patches) - n_val
    
    train_ds = PairedPatchDataset(all_patches[:n_train], augment=True)
    val_ds = PairedPatchDataset(all_patches[n_train:], augment=False)
    
    print(f"    Total: {len(all_patches)} patches → Train: {n_train}, Val: {n_val}")
    
    return train_ds, val_ds, all_norm_params


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                  STAGE 3: SYNTHETIC NOISE ON 150K IMAGES                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def build_noise_model(noise_analysis_path="checkpoints/noise_analysis.json"):
    """
    Build a synthetic noise model from the noise analysis of real paired data.
    
    Returns dict with parameters to generate 180K-like noise from 150K images:
    - dc_offset: mean residual (180K - 150K) in rate domain
    - temporal_noise_std: std of 180K temporal noise in rate domain
    - noise_ratio: ratio of 180K to 150K noise
    """
    path = Path(noise_analysis_path)
    if not path.exists():
        print(f"    ⚠ Noise analysis not found: {path}")
        print(f"    Using default noise model")
        return {
            "dc_offset": 762.0,
            "temporal_noise_std": 3.0,
            "noise_ratio": 2.5,
        }
    
    with open(path, "r") as f:
        analysis = json.load(f)
    
    # Handle both list and dict formats
    if isinstance(analysis, list):
        scenes = analysis
    else:
        scenes = analysis.get("scenes", [])
    if not scenes:
        return {"dc_offset": 762.0, "temporal_noise_std": 3.0, "noise_ratio": 2.5}
    
    dc_offsets = [s["residual_mean"] for s in scenes if "residual_mean" in s]
    noise_stds = [s.get("noise_rate_180k", 3.0) for s in scenes]
    noise_ratios = [s.get("noise_ratio", 2.5) for s in scenes]
    
    model = {
        "dc_offset": float(np.mean(dc_offsets)) if dc_offsets else 762.0,
        "dc_offset_std": float(np.std(dc_offsets)) if len(dc_offsets) > 1 else 5.0,
        "temporal_noise_std": float(np.mean(noise_stds)),
        "noise_ratio": float(np.mean(noise_ratios)),
    }
    
    print(f"    Noise model: DC offset={model['dc_offset']:.1f}±{model['dc_offset_std']:.1f} DN/ms, "
          f"noise_std={model['temporal_noise_std']:.2f} DN/ms")
    
    return model


def add_synthetic_180k_noise(clean_150k_rate, noise_model):
    """
    Add synthetic 180K-like noise to a clean 150K rate image.
    
    The synthetic noise includes:
    1. DC offset (dark current difference between 150K and 180K)
    2. Gaussian temporal noise (scaled by noise ratio)
    3. Column FPN (fixed pattern noise — low amplitude stripes)
    
    Args:
        clean_150k_rate: (H, W) clean 150K image in rate domain
        noise_model: dict from build_noise_model()
    Returns:
        noisy_180k_rate: (H, W) synthetic 180K image in rate domain
    """
    h, w = clean_150k_rate.shape
    
    # 1. DC offset with slight spatial variation
    dc = noise_model["dc_offset"]
    dc_variation = np.random.normal(0, noise_model.get("dc_offset_std", 5.0))
    
    # 2. Gaussian temporal noise
    noise_std = noise_model["temporal_noise_std"]
    temporal_noise = np.random.normal(0, noise_std, (h, w))
    
    # 3. Column FPN (stripes) — low amplitude
    col_fpn_std = noise_std * 0.5  # FPN is typically lower than temporal
    col_fpn = np.random.normal(0, col_fpn_std, (1, w))
    col_fpn = np.tile(col_fpn, (h, 1))
    
    # 4. Row FPN
    row_fpn_std = noise_std * 0.3
    row_fpn = np.random.normal(0, row_fpn_std, (h, 1))
    row_fpn = np.tile(row_fpn, (1, w))
    
    noisy = clean_150k_rate + dc + dc_variation + temporal_noise + col_fpn + row_fpn
    
    return noisy.astype(np.float32)


def build_stage3_dataset(unpaired_150k_paths, noise_model, 
                         patch_size=PATCH_SIZE, patches_per_image=PATCHES_PER_IMAGE,
                         replay_patches=None, replay_ratio=0.3):
    """
    Build Stage 3 training dataset from unpaired 150K images + synthetic noise.
    
    Key fixes vs original:
    1. Normalization is GLOBAL across all frames (like stages 1/2), not per-frame
    2. Supports replay_patches from stages 1/2 to prevent catastrophic forgetting
    
    Args:
        unpaired_150k_paths: list of (name, path, num_frames, it_150k) tuples
        noise_model: dict from build_noise_model()
        patch_size: patch size for training
        patches_per_image: patches to extract per image
        replay_patches: list of (input, target) patches from stages 1/2 for replay
        replay_ratio: fraction of final dataset that should be replay data (0.0-0.5)
    Returns:
        train_ds, val_ds
    """
    synthetic_patches = []
    
    for i, entry in enumerate(unpaired_150k_paths):
        name = entry[0]
        path = entry[1]
        num_frames = entry[2] if len(entry) > 2 else 100
        it_150k = entry[3] if len(entry) > 3 else IT_150K
        
        print(f"    Loading 150K: {name} (IT={it_150k}ms)...")
        
        frames = load_bin_file(path, num_frames=num_frames)
        
        # Hot pixel removal
        if HOT_PIXEL_REMOVAL:
            frames, _ = remove_hot_pixels(frames, HOT_PIXEL_THRESHOLD)
        
        rates = normalize_to_rate(frames, it_150k)
        
        # Use temporal mean as clean GT
        gt_full = np.mean(rates, axis=0)
        
        # Generate all synthetic noisy frames first, then compute GLOBAL stats
        n_synthetic = min(len(rates), MAX_FRAMES or len(rates))
        noisy_frames = []
        for frame_idx in range(n_synthetic):
            noisy_frames.append(add_synthetic_180k_noise(rates[frame_idx], noise_model))
        noisy_frames = np.array(noisy_frames)
        
        # GLOBAL normalization — percentiles over ALL frames (same as stages 1/2)
        gt_vals = rates.ravel()
        vmin_gt = float(np.percentile(gt_vals, 0.5))
        vmax_gt = float(np.percentile(gt_vals, 99.5))
        vrange_gt = vmax_gt - vmin_gt
        if vrange_gt < 1e-6:
            vrange_gt = 1.0
        
        inp_vals = noisy_frames.ravel()
        vmin_noisy = float(np.percentile(inp_vals, 0.5))
        vmax_noisy = float(np.percentile(inp_vals, 99.5))
        vrange_noisy = vmax_noisy - vmin_noisy
        if vrange_noisy < 1e-6:
            vrange_noisy = 1.0
        
        gt_norm = np.clip((gt_full - vmin_gt) / vrange_gt, 0, 1)
        
        h, w = gt_full.shape
        ps = patch_size
        
        for frame_idx in range(n_synthetic):
            # Same global normalization for all frames
            inp_norm = np.clip((noisy_frames[frame_idx] - vmin_noisy) / vrange_noisy, 0, 1)
            
            for _ in range(patches_per_image):
                top = random.randint(0, h - ps)
                left = random.randint(0, w - ps)
                synthetic_patches.append((
                    inp_norm[top:top+ps, left:left+ps].copy(),
                    gt_norm[top:top+ps, left:left+ps].copy(),
                ))
        
        print(f"      {n_synthetic} synthetic frames → {n_synthetic * patches_per_image} patches")
        print(f"      GT norm: [{vmin_gt:.1f}, {vmax_gt:.1f}], "
              f"Input norm: [{vmin_noisy:.1f}, {vmax_noisy:.1f}]")
    
    # Mix in replay patches from stages 1/2 to prevent catastrophic forgetting
    all_patches = list(synthetic_patches)
    if replay_patches and replay_ratio > 0:
        n_replay = int(len(synthetic_patches) * replay_ratio / (1 - replay_ratio))
        n_replay = min(n_replay, len(replay_patches))
        replay_sample = random.sample(replay_patches, n_replay)
        all_patches.extend(replay_sample)
        print(f"    Replay: {n_replay} patches from stages 1/2 "
              f"({n_replay / len(all_patches) * 100:.0f}% of total)")
    
    random.shuffle(all_patches)
    n_val = max(1, int(len(all_patches) * 0.1))
    n_train = len(all_patches) - n_val
    
    train_ds = PairedPatchDataset(all_patches[:n_train], augment=True)
    val_ds = PairedPatchDataset(all_patches[n_train:], augment=False)
    
    print(f"    Stage 3 total: {len(all_patches)} patches → Train: {n_train}, Val: {n_val}")
    
    return train_ds, val_ds


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        MODEL                                            ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x):
        return self.conv(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)
    def forward(self, x):
        feat = self.conv(x)
        return self.down(feat), feat


class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.conv = ConvBlock(out_ch * 2, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class IRDenoisingUNet(nn.Module):
    """U-Net for IR thermal restoration with optional residual learning"""
    
    def __init__(self, in_ch=1, out_ch=1, base=64, levels=4, residual=True):
        super().__init__()
        self.residual = residual
        
        # Encoder
        self.encoders = nn.ModuleList()
        ch = in_ch
        for i in range(levels):
            o = base * (2 ** i)
            self.encoders.append(DownBlock(ch, o))
            ch = o
        
        # Bottleneck
        bn = base * (2 ** levels)
        self.bottleneck = ConvBlock(ch, bn)
        
        # Decoder
        self.decoders = nn.ModuleList()
        ch = bn
        for i in range(levels - 1, -1, -1):
            o = base * (2 ** i)
            self.decoders.append(UpBlock(ch, o))
            ch = o
        
        # Output head
        self.head = nn.Sequential(
            nn.Conv2d(base, base // 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base // 2, out_ch, 1),
        )
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        identity = x
        skips = []
        h = x
        for enc in self.encoders:
            h, skip = enc(h)
            skips.append(skip)
        h = self.bottleneck(h)
        for i, dec in enumerate(self.decoders):
            h = dec(h, skips[-(i + 1)])
        out = self.head(h)
        return (identity - out) if self.residual else out
    
    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        LOSSES                                           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class CharbonnierLoss(nn.Module):
    """Smooth L1 variant — less aggressive than L1 near zero, better gradients"""
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps2 = eps ** 2
    
    def forward(self, pred, target):
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps2))


class EdgeLoss(nn.Module):
    """Sobel gradient loss — penalizes loss of edges"""
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))
    
    def _gradient_magnitude(self, x):
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
    
    def forward(self, pred, target):
        return F.l1_loss(self._gradient_magnitude(pred), self._gradient_magnitude(target))


class FFTLoss(nn.Module):
    """Frequency domain loss — penalizes loss of high frequencies (blur)"""
    def __init__(self):
        super().__init__()
    
    def forward(self, pred, target):
        fft_pred = torch.fft.rfft2(pred)
        fft_target = torch.fft.rfft2(target)
        return F.l1_loss(torch.abs(fft_pred), torch.abs(fft_target))


class SSIMLoss(nn.Module):
    def __init__(self, win_size=11):
        super().__init__()
        sigma = 1.5
        coords = torch.arange(win_size, dtype=torch.float32) - win_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        window = (g.unsqueeze(1) * g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        self.register_buffer("window", window)
        self.pad = win_size // 2
    
    def forward(self, pred, target):
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        mu_p = F.conv2d(pred, self.window, padding=self.pad)
        mu_t = F.conv2d(target, self.window, padding=self.pad)
        s_pp = F.conv2d(pred ** 2, self.window, padding=self.pad) - mu_p ** 2
        s_tt = F.conv2d(target ** 2, self.window, padding=self.pad) - mu_t ** 2
        s_pt = F.conv2d(pred * target, self.window, padding=self.pad) - mu_p * mu_t
        ssim = ((2*mu_p*mu_t + C1) * (2*s_pt + C2)) / ((mu_p**2 + mu_t**2 + C1) * (s_pp + s_tt + C2))
        return 1 - ssim.mean()


class CombinedLoss(nn.Module):
    """Flexible combined loss with named components"""
    def __init__(self, config_str="charbonnier", edge_weight=0.0, fft_weight=0.0, ssim_weight=0.0):
        super().__init__()
        self.config_str = config_str
        self.edge_weight = edge_weight
        self.fft_weight = fft_weight
        self.ssim_weight = ssim_weight
        
        # Primary loss
        if "charbonnier" in config_str:
            self.primary = CharbonnierLoss()
            self.primary_name = "charb"
        elif "mse" in config_str or "l2" in config_str:
            self.primary = nn.MSELoss()
            self.primary_name = "mse"
        else:
            self.primary = nn.L1Loss()
            self.primary_name = "l1"
        
        # Optional components
        self.edge = EdgeLoss() if edge_weight > 0 else None
        self.fft = FFTLoss() if fft_weight > 0 else None
        self.ssim = SSIMLoss() if ssim_weight > 0 else None
        
        parts = [self.primary_name]
        if edge_weight > 0: parts.append(f"edge({edge_weight})")
        if fft_weight > 0: parts.append(f"fft({fft_weight})")
        if ssim_weight > 0: parts.append(f"ssim({ssim_weight})")
        self.description = " + ".join(parts)
    
    def forward(self, pred, target):
        primary_w = 1.0 - self.edge_weight - self.fft_weight - self.ssim_weight
        loss_primary = self.primary(pred, target)
        loss = primary_w * loss_primary
        
        l_edge = torch.tensor(0.0, device=pred.device)
        l_fft = torch.tensor(0.0, device=pred.device)
        
        if self.edge is not None:
            l_edge = self.edge(pred, target)
            loss = loss + self.edge_weight * l_edge
        if self.fft is not None:
            l_fft = self.fft(pred, target)
            loss = loss + self.fft_weight * l_fft
        if self.ssim is not None:
            loss = loss + self.ssim_weight * self.ssim(pred, target)
        
        return loss, loss_primary, l_edge


def build_criterion():
    if LOSS_FN == "charbonnier":
        return CombinedLoss("charbonnier")
    elif LOSS_FN == "charbonnier+edge":
        return CombinedLoss("charbonnier", edge_weight=EDGE_WEIGHT)
    elif LOSS_FN == "charbonnier+edge+fft":
        return CombinedLoss("charbonnier", edge_weight=EDGE_WEIGHT, fft_weight=FFT_WEIGHT)
    elif LOSS_FN == "l1+ssim":
        return CombinedLoss("l1", ssim_weight=SSIM_WEIGHT)
    elif LOSS_FN == "l1":
        return CombinedLoss("l1")
    elif LOSS_FN == "mse":
        return CombinedLoss("mse")
    else:
        return CombinedLoss("charbonnier")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        METRICS                                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def psnr_torch(pred, target, data_range=1.0):
    mse = torch.mean((pred - target) ** 2).item()
    if mse < 1e-10:
        return 100.0
    return 10 * np.log10(data_range ** 2 / mse)


def psnr_numpy(pred, target):
    mse = np.mean((pred - target) ** 2)
    if mse < 1e-10:
        return 100.0
    dr = target.max() - target.min()
    return 10 * np.log10(dr ** 2 / mse)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        TRAINING LOOP                                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    count = 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        if isinstance(criterion, CombinedLoss):
            loss, _, _ = criterion(outputs, targets)
        else:
            loss = criterion(outputs, targets)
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
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        if isinstance(criterion, CombinedLoss):
            loss, _, _ = criterion(outputs, targets)
        else:
            loss = criterion(outputs, targets)
        total_loss += loss.item()
        total_psnr += psnr_torch(outputs, targets)
        count += 1
    return total_loss / max(count, 1), total_psnr / max(count, 1)


def train_stage(model, train_ds, val_ds, num_epochs, lr, device, criterion, stage_name,
                tracker=None, run_id=None):
    """Run a full training stage with early stopping"""
    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Checkpoint name includes run_id to avoid overwriting
    ckpt_suffix = f"_{run_id}" if run_id else ""
    ckpt_filename = f"best_{stage_name}{ckpt_suffix}.pth"
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, 
                               num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=lr * 0.001)
    
    best_psnr = 0
    patience_counter = 0
    patience = 10 if RUN_MODE == "quick" else 20  # epochs without improvement
    history = []
    
    est_time = "?"
    
    print(f"\n  {'─'*45}")
    print(f"  Training: {stage_name} ({num_epochs} epochs, lr={lr}, "
          f"patience={patience}, mode={RUN_MODE})")
    print(f"  Batches/epoch: {len(train_loader)}")
    print(f"  {'─'*45}")
    
    stage_start = time.time()
    
    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_psnr = validate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        
        # Estimate remaining time
        if epoch == 1:
            est_time = f"~{elapsed * num_epochs / 60:.0f} min"
            print(f"    Estimated total time: {est_time}")
        
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "val_loss": val_loss, "val_psnr": val_psnr
        })
        
        if epoch % 5 == 0 or epoch == 1:
            remaining = elapsed * (num_epochs - epoch) / 60
            print(f"    Epoch {epoch:3d}/{num_epochs} | "
                  f"Train: {train_loss:.5f} | Val: {val_loss:.5f} | "
                  f"PSNR: {val_psnr:.2f} dB | {elapsed:.1f}s | "
                  f"~{remaining:.0f}min left")
        
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_psnr": best_psnr,
                "stage": stage_name,
                "run_mode": RUN_MODE,
                "run_id": run_id,
            }, save_dir / ckpt_filename)
            # Also save as latest (for backward compat)
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_psnr": best_psnr,
                "stage": stage_name,
                "run_mode": RUN_MODE,
                "run_id": run_id,
            }, save_dir / f"best_{stage_name}.pth")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                total_time = (time.time() - stage_start) / 60
                print(f"    ⏹ Early stopping at epoch {epoch} "
                      f"(no improvement for {patience} epochs)")
                print(f"    Total time: {total_time:.1f} min")
                break
        
        # Log to tracker
        if tracker and run_id:
            tracker.log_epoch(run_id, epoch, train_loss, val_loss, val_psnr)
    
    total_time = (time.time() - stage_start) / 60
    
    with open(save_dir / f"history_{stage_name}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    
    print(f"    ✓ Best val PSNR: {best_psnr:.2f} dB ({total_time:.1f} min total)")
    return best_psnr


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        EVALUATION                                       ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@torch.no_grad()
def run_inference(model, image_rate, norm_params, device):
    """
    Run model on a single (H,W) image in rate domain.
    
    Args:
        model: trained model
        image_rate: (H,W) 180K signal rate (DN/ms)
        norm_params: dict with normalization parameters
        device: torch device
    Returns:
        output: (H,W) restored image. 
            per_image mode: output in [0,1] normalized range
            independent/joint mode: output in 150K rate domain (DN/ms)
    """
    # Normalize input (180K)
    if norm_params["mode"] == "per_image":
        vmin = float(np.percentile(image_rate, 1))
        vmax = float(np.percentile(image_rate, 99))
        vrange = vmax - vmin
        if vrange < 1e-6:
            vrange = 1.0
        img_norm = np.clip((image_rate - vmin) / vrange, 0, 1)
    elif norm_params["mode"] == "independent":
        img_norm = np.clip(
            (image_rate - norm_params["vmin_180"]) / norm_params["vrange_180"], 0, 1
        )
    else:
        img_norm = np.clip(
            (image_rate - norm_params["vmin"]) / norm_params["vrange"], 0, 1
        )
    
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
    
    # De-normalize output
    if norm_params["mode"] == "per_image":
        # Output stays in [0,1] — already a clean normalized image
        return output_norm
    elif norm_params["mode"] == "independent":
        return output_norm * norm_params["vrange_150"] + norm_params["vmin_150"]
    else:
        return output_norm * norm_params["vrange"] + norm_params["vmin"]


def run_evaluation(model, name, path_150k, path_180k, num_frames, device, it_150k=None, it_180k=None):
    """Full evaluation on a 150K/180K pair"""
    if it_150k is None:
        it_150k = IT_150K
    if it_180k is None:
        it_180k = IT_180K
    print(f"\n  {'─'*45}")
    print(f"  📐 Evaluating: {name} (IT: {it_150k}/{it_180k}ms)")
    print(f"  {'─'*45}")
    
    # Load and normalize to signal rate
    rates_150k, rates_180k = load_pair_as_rates(path_150k, path_180k, num_frames, it_150k, it_180k)
    
    gt = np.mean(rates_150k, axis=0)          # clean GT in rate domain
    mean_180k = np.mean(rates_180k, axis=0)   # mean input in rate domain
    
    # Build normalization params (same logic as training)
    if NORM_MODE == "per_image":
        norm_params = {"mode": "per_image"}
        
        # For PSNR comparison, normalize GT by its own range
        gt_vmin = float(np.percentile(gt, 1))
        gt_vmax = float(np.percentile(gt, 99))
        gt_vrange = gt_vmax - gt_vmin if (gt_vmax - gt_vmin) > 1e-6 else 1.0
        gt_norm = np.clip((gt - gt_vmin) / gt_vrange, 0, 1)
        
        def normalize_for_display(img):
            v0 = float(np.percentile(img, 1))
            v1 = float(np.percentile(img, 99))
            vr = v1 - v0 if (v1 - v0) > 1e-6 else 1.0
            return np.clip((img - v0) / vr, 0, 1)
    
    elif NORM_MODE == "independent":
        gt_vals = rates_150k.ravel()
        inp_vals = rates_180k.ravel()
        norm_params = {
            "mode": "independent",
            "vmin_150": float(np.percentile(gt_vals, 0.5)),
            "vmax_150": float(np.percentile(gt_vals, 99.5)),
            "vmin_180": float(np.percentile(inp_vals, 0.5)),
            "vmax_180": float(np.percentile(inp_vals, 99.5)),
        }
        norm_params["vrange_150"] = norm_params["vmax_150"] - norm_params["vmin_150"]
        norm_params["vrange_180"] = norm_params["vmax_180"] - norm_params["vmin_180"]
    else:
        all_vals = np.concatenate([rates_150k.ravel(), rates_180k.ravel()])
        vmin = float(np.percentile(all_vals, 0.5))
        vmax = float(np.percentile(all_vals, 99.5))
        norm_params = {"mode": "joint", "vmin": vmin, "vmax": vmax, "vrange": vmax - vmin}
    
    # Baseline: compare rates directly
    baseline_psnr = psnr_numpy(mean_180k, gt)
    residual_mean = float(np.mean(mean_180k - gt))
    print(f"    Baseline (mean 180K rate): PSNR={baseline_psnr:.2f} dB, "
          f"residual={residual_mean:.2f} DN/ms")
    
    # Model on mean of 180K
    model.eval()
    output_mean = run_inference(model, mean_180k, norm_params, device)
    
    # For per_image mode, PSNR is computed in [0,1] normalized space
    if NORM_MODE == "per_image":
        model_mean_psnr = psnr_numpy(output_mean, gt_norm)
        residual_after = float(np.mean(output_mean - gt_norm))
    else:
        model_mean_psnr = psnr_numpy(output_mean, gt)
        residual_after = float(np.mean(output_mean - gt))
    print(f"    Model (mean 180K rate):    PSNR={model_mean_psnr:.2f} dB "
          f"(+{model_mean_psnr - baseline_psnr:.2f} dB), residual={residual_after:.2f}")
    
    # Model on individual frames + save first for visual comparison
    n_test = min(20, len(rates_180k))
    psnrs_before, psnrs_after = [], []
    single_frame_input = rates_180k[0].copy()
    single_frame_output = run_inference(model, rates_180k[0], norm_params, device)
    
    eval_gt = gt_norm if NORM_MODE == "per_image" else gt
    
    for i in range(n_test):
        if NORM_MODE == "per_image":
            psnrs_before.append(psnr_numpy(normalize_for_display(rates_180k[i]), eval_gt))
        else:
            psnrs_before.append(psnr_numpy(rates_180k[i], gt))
        output = run_inference(model, rates_180k[i], norm_params, device)
        psnrs_after.append(psnr_numpy(output, eval_gt))
    
    before_avg = np.mean(psnrs_before)
    after_avg = np.mean(psnrs_after)
    after_std = np.std(psnrs_after)
    print(f"    Single frames (avg):  Before={before_avg:.2f} → After={after_avg:.2f} ± {after_std:.2f} dB "
          f"(+{after_avg - before_avg:.2f} dB)")
    
    # DC-subtracted comparison: raw 180K frame shifted to 150K domain
    dc_subtracted = single_frame_input - float(np.mean(single_frame_input - gt))
    if NORM_MODE == "per_image":
        dc_psnr = psnr_numpy(normalize_for_display(dc_subtracted), eval_gt)
    else:
        dc_psnr = psnr_numpy(dc_subtracted, gt)
    print(f"    DC-subtracted single frame: PSNR={dc_psnr:.2f} dB")
    print(f"    Model vs DC-subtract:       {'+' if psnrs_after[0] > dc_psnr else ''}"
          f"{psnrs_after[0] - dc_psnr:.2f} dB")
    
    # Save results
    results = {
        "name": name,
        "norm_mode": NORM_MODE,
        "baseline_psnr": baseline_psnr,
        "model_mean_psnr": model_mean_psnr,
        "improvement_mean": model_mean_psnr - baseline_psnr,
        "single_frame_before": before_avg,
        "single_frame_after": after_avg,
        "single_frame_improvement": after_avg - before_avg,
        "dc_subtracted_psnr": dc_psnr,
        "model_vs_dc_subtract": float(psnrs_after[0] - dc_psnr),
        "residual_before": residual_mean,
        "residual_after": residual_after,
        "IT_150K_ms": it_150k,
        "IT_180K_ms": it_180k,
        "norm_params": {k: v for k, v in norm_params.items()},
    }
    
    save_dir = Path(SAVE_DIR) / "eval_results"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    np.save(save_dir / "gt_rate_150k.npy", gt)
    np.save(save_dir / "input_rate_180k.npy", mean_180k)
    np.save(save_dir / "output_model_rate.npy", output_mean)
    np.save(save_dir / "diff_before.npy", mean_180k - gt)
    np.save(save_dir / "diff_after.npy", output_mean - gt)
    np.save(save_dir / "single_frame_180k_rate.npy", single_frame_input)
    np.save(save_dir / "single_frame_output_rate.npy", single_frame_output)
    dc_subtracted = single_frame_input - float(np.mean(single_frame_input - gt))
    np.save(save_dir / "single_frame_dc_subtracted.npy", dc_subtracted)
    
    # Helper for numpy types in JSON
    def _json_default(obj):
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    
    # Save norm params for inference on new data
    with open(save_dir / "norm_params.json", "w", encoding="utf-8") as f:
        json.dump(norm_params, f, indent=2, default=_json_default)
    
    with open(save_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=_json_default)
    
    print(f"    Saved to {save_dir}")
    return results


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        MAIN PIPELINE                                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        INPUT DIAGNOSTICS                                ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def diagnose_pair(name, path_150k, path_180k, num_frames, it_150k=None, it_180k=None):
    """
    Run comprehensive diagnostics on a single 150K/180K pair.
    Returns a dict with results and a verdict: "OK", "WARN", or "FAIL".
    """
    if it_150k is None:
        it_150k = IT_150K
    if it_180k is None:
        it_180k = IT_180K
    issues = []  # (severity, message)  severity: "info", "warn", "fail"
    result = {"name": name, "issues": []}
    
    # ── Load raw frames ──
    try:
        frames_150k = load_bin_file(path_150k, num_frames=num_frames)
        frames_180k = load_bin_file(path_180k, num_frames=num_frames)
    except Exception as e:
        return {"name": name, "verdict": "FAIL", 
                "issues": [("fail", f"Cannot load files: {e}")]}
    
    n150, n180 = len(frames_150k), len(frames_180k)
    
    # ── 1. Saturation check ──
    dtype_max = np.iinfo(np.uint16).max  # 65535
    sat_high_150 = np.mean(frames_150k >= dtype_max * 0.99) * 100
    sat_high_180 = np.mean(frames_180k >= dtype_max * 0.99) * 100
    sat_low_150 = np.mean(frames_150k <= 1) * 100
    sat_low_180 = np.mean(frames_180k <= 1) * 100
    
    result["saturation_high_150k_pct"] = sat_high_150
    result["saturation_high_180k_pct"] = sat_high_180
    
    if sat_high_150 > 5 or sat_high_180 > 5:
        issues.append(("fail", f"Heavy saturation: 150K={sat_high_150:.1f}%, 180K={sat_high_180:.1f}% at max"))
    elif sat_high_150 > 0.5 or sat_high_180 > 0.5:
        issues.append(("warn", f"Some saturation: 150K={sat_high_150:.2f}%, 180K={sat_high_180:.2f}% at max"))
    
    if sat_low_150 > 5 or sat_low_180 > 5:
        issues.append(("warn", f"Many zero pixels: 150K={sat_low_150:.1f}%, 180K={sat_low_180:.1f}%"))
    
    # ── 2. Temporal stability — outlier frames ──
    frame_means_150 = np.mean(frames_150k, axis=(1, 2))
    frame_means_180 = np.mean(frames_180k, axis=(1, 2))
    
    # Z-score per frame
    z150 = np.abs(frame_means_150 - np.median(frame_means_150)) / max(np.std(frame_means_150), 1e-6)
    z180 = np.abs(frame_means_180 - np.median(frame_means_180)) / max(np.std(frame_means_180), 1e-6)
    
    outliers_150 = int(np.sum(z150 > 4))
    outliers_180 = int(np.sum(z180 > 4))
    result["outlier_frames_150k"] = outliers_150
    result["outlier_frames_180k"] = outliers_180
    
    if outliers_150 > n150 * 0.1 or outliers_180 > n180 * 0.1:
        issues.append(("fail", f"Many outlier frames: 150K={outliers_150}/{n150}, 180K={outliers_180}/{n180}"))
    elif outliers_150 > 0 or outliers_180 > 0:
        issues.append(("warn", f"Outlier frames: 150K={outliers_150}/{n150}, 180K={outliers_180}/{n180}"))
    
    # Temporal drift — is mean drifting over time?
    if n150 > 10:
        first_quarter = np.mean(frame_means_150[:n150//4])
        last_quarter = np.mean(frame_means_150[-n150//4:])
        drift_150 = abs(last_quarter - first_quarter) / max(np.std(frame_means_150), 1e-6)
        
        first_quarter = np.mean(frame_means_180[:n180//4])
        last_quarter = np.mean(frame_means_180[-n180//4:])
        drift_180 = abs(last_quarter - first_quarter) / max(np.std(frame_means_180), 1e-6)
        
        result["temporal_drift_150k"] = float(drift_150)
        result["temporal_drift_180k"] = float(drift_180)
        
        if drift_150 > 5 or drift_180 > 5:
            issues.append(("warn", f"Temporal drift detected: 150K={drift_150:.1f}σ, 180K={drift_180:.1f}σ"))
    
    # ── 3. Spatial alignment — cross-correlation of mean images ──
    mean_150 = np.mean(frames_150k, axis=0).astype(np.float64)
    mean_180 = np.mean(frames_180k, axis=0).astype(np.float64)
    
    # Phase correlation shift estimation
    (dy, dx), shift_conf = phase_correlation_shift(mean_150, mean_180)
    shift_mag = (dy**2 + dx**2) ** 0.5
    result["shift_dy"] = dy
    result["shift_dx"] = dx
    result["shift_confidence"] = shift_conf
    result["shift_magnitude"] = shift_mag
    
    if shift_mag > 2:
        issues.append(("info", f"Estimated shift: ({dy},{dx}) = {shift_mag:.1f}px (conf={shift_conf:.1f})"))
    
    # Normalize for correlation
    m150_norm = (mean_150 - np.mean(mean_150)) / max(np.std(mean_150), 1e-6)
    m180_norm = (mean_180 - np.mean(mean_180)) / max(np.std(mean_180), 1e-6)
    
    # Global correlation
    global_corr = float(np.mean(m150_norm * m180_norm))
    result["spatial_correlation"] = global_corr
    
    if global_corr < 0.5:
        issues.append(("fail", f"Very low spatial correlation: {global_corr:.3f} (possible misalignment or different scenes)"))
    elif global_corr < 0.85:
        issues.append(("warn", f"Low spatial correlation: {global_corr:.3f} (possible movement or misregistration)"))
    
    # Edge correlation — more sensitive to movement
    def sobel_magnitude(img):
        sx = np.zeros_like(img)
        sy = np.zeros_like(img)
        sx[:, 1:-1] = img[:, 2:] - img[:, :-2]
        sy[1:-1, :] = img[2:, :] - img[:-2, :]
        return np.sqrt(sx**2 + sy**2)
    
    edges_150 = sobel_magnitude(mean_150)
    edges_180 = sobel_magnitude(mean_180)
    e150_norm = (edges_150 - np.mean(edges_150)) / max(np.std(edges_150), 1e-6)
    e180_norm = (edges_180 - np.mean(edges_180)) / max(np.std(edges_180), 1e-6)
    edge_corr = float(np.mean(e150_norm * e180_norm))
    result["edge_correlation"] = edge_corr
    
    if edge_corr < 0.3:
        issues.append(("fail", f"Very low edge correlation: {edge_corr:.3f} (movement between captures)"))
    elif edge_corr < 0.7:
        issues.append(("warn", f"Low edge correlation: {edge_corr:.3f} (possible slight movement)"))
    
    # ── 4. GT quality — residual noise in temporal mean ──
    # Estimate GT noise: std of mean ≈ temporal_std / sqrt(N)
    temporal_std_150 = np.mean(np.std(frames_150k, axis=0))
    gt_noise_est = temporal_std_150 / np.sqrt(n150)
    signal_range = np.percentile(mean_150, 99) - np.percentile(mean_150, 1)
    gt_snr = signal_range / max(gt_noise_est, 1e-6)
    result["gt_noise_estimate"] = float(gt_noise_est)
    result["gt_snr"] = float(gt_snr)
    
    if gt_snr < 50:
        issues.append(("warn", f"GT may be noisy: estimated SNR={gt_snr:.0f} (consider more frames)"))
    
    # ── 5. Hot/dead pixel check ──
    temporal_std_map = np.std(frames_180k, axis=0)
    median_std = np.median(temporal_std_map)
    hot_pixels = np.sum(temporal_std_map > median_std * 10)
    dead_pixels = np.sum(temporal_std_map < median_std * 0.01)
    total_pixels = HEIGHT * WIDTH
    hot_pct = hot_pixels / total_pixels * 100
    dead_pct = dead_pixels / total_pixels * 100
    result["hot_pixels_pct"] = float(hot_pct)
    result["dead_pixels_pct"] = float(dead_pct)
    
    if hot_pct > 1:
        issues.append(("warn", f"Hot pixels: {hot_pixels} ({hot_pct:.2f}%)"))
    if dead_pct > 1:
        issues.append(("warn", f"Dead pixels: {dead_pixels} ({dead_pct:.2f}%)"))
    
    # ── 6. Signal dynamic range ──
    dr_150 = float(np.percentile(mean_150, 99.5) - np.percentile(mean_150, 0.5))
    dr_180 = float(np.percentile(mean_180, 99.5) - np.percentile(mean_180, 0.5))
    result["dynamic_range_150k"] = dr_150
    result["dynamic_range_180k"] = dr_180
    
    if dr_150 < 100 or dr_180 < 100:
        issues.append(("warn", f"Low dynamic range: 150K={dr_150:.0f}, 180K={dr_180:.0f} DN (flat scene)"))
    
    # ── 7. Inter-frame consistency (for movement detection) ──
    # Compare variance of per-pixel temporal std — high variance means some pixels 
    # change a lot (movement) while others don't
    std_map_150 = np.std(frames_150k, axis=0)
    std_map_180 = np.std(frames_180k, axis=0)
    cv_of_std_150 = np.std(std_map_150) / max(np.mean(std_map_150), 1e-6)
    cv_of_std_180 = np.std(std_map_180) / max(np.mean(std_map_180), 1e-6)
    result["noise_uniformity_150k"] = float(cv_of_std_150)
    result["noise_uniformity_180k"] = float(cv_of_std_180)
    
    if cv_of_std_150 > 3.0 or cv_of_std_180 > 3.0:
        issues.append(("warn", f"Non-uniform noise (possible movement): "
                       f"CV_150K={cv_of_std_150:.2f}, CV_180K={cv_of_std_180:.2f}"))
    
    # ── Verdict ──
    fails = [msg for sev, msg in issues if sev == "fail"]
    warns = [msg for sev, msg in issues if sev == "warn"]
    
    if fails:
        result["verdict"] = "FAIL"
    elif len(warns) >= 3:
        result["verdict"] = "WARN"
    elif warns:
        result["verdict"] = "WARN"
    else:
        result["verdict"] = "OK"
    
    result["issues"] = issues
    return result


def run_input_diagnostics(pairs):
    """
    Run diagnostics on all pairs. Print results and return list of diagnostics.
    """
    print("\n" + "=" * 60)
    print("  STEP 0: INPUT DIAGNOSTICS")
    print("=" * 60)
    
    all_diags = []
    
    for pair in pairs:
        name, p150, p180, nf = pair[0], pair[1], pair[2], pair[3]
        it150 = pair[4] if len(pair) > 4 else IT_150K
        it180 = pair[5] if len(pair) > 5 else IT_180K
        print(f"\n  {'─'*45}")
        diag = diagnose_pair(name, p150, p180, nf, it150, it180)
        all_diags.append(diag)
        
        # Print verdict
        v = diag["verdict"]
        icon = {"OK": "✅", "WARN": "⚠️", "FAIL": "❌"}[v]
        print(f"  {icon} {name}: {v}")
        
        # Print key metrics
        if "spatial_correlation" in diag:
            print(f"      Spatial corr: {diag['spatial_correlation']:.3f}, "
                  f"Edge corr: {diag['edge_correlation']:.3f}")
            if diag.get('shift_magnitude', 0) > 0.5:
                print(f"      Shift: ({diag['shift_dy']},{diag['shift_dx']}) = "
                      f"{diag['shift_magnitude']:.1f}px (conf={diag['shift_confidence']:.1f})")
        if "gt_snr" in diag:
            print(f"      GT SNR: {diag['gt_snr']:.0f}, "
                  f"GT noise: {diag['gt_noise_estimate']:.2f}")
        if "saturation_high_150k_pct" in diag:
            sat = max(diag["saturation_high_150k_pct"], diag["saturation_high_180k_pct"])
            if sat > 0.01:
                print(f"      Saturation: {sat:.2f}%")
        if "hot_pixels_pct" in diag:
            hp = diag["hot_pixels_pct"]
            if hp > 0.01:
                print(f"      Hot pixels: {hp:.2f}%")
        if "outlier_frames_150k" in diag:
            o150, o180 = diag["outlier_frames_150k"], diag["outlier_frames_180k"]
            if o150 > 0 or o180 > 0:
                print(f"      Outlier frames: 150K={o150}, 180K={o180}")
        
        # Print issues
        for sev, msg in diag.get("issues", []):
            marker = {"info": "  ", "warn": "⚠ ", "fail": "❌"}[sev]
            print(f"      {marker}{msg}")
    
    # ── Summary ──
    n_ok = sum(1 for d in all_diags if d["verdict"] == "OK")
    n_warn = sum(1 for d in all_diags if d["verdict"] == "WARN")
    n_fail = sum(1 for d in all_diags if d["verdict"] == "FAIL")
    
    print(f"\n  {'─'*45}")
    print(f"  Diagnostics summary: {n_ok} OK, {n_warn} warnings, {n_fail} failed")
    
    # Check cross-pair consistency
    if len(all_diags) > 1:
        corrs = [d["spatial_correlation"] for d in all_diags if "spatial_correlation" in d]
        gt_snrs = [d["gt_snr"] for d in all_diags if "gt_snr" in d]
        
        if corrs:
            min_corr = min(corrs)
            min_corr_name = [d["name"] for d in all_diags 
                            if d.get("spatial_correlation") == min_corr][0]
            if min_corr < 0.85:
                print(f"  ⚠ Weakest alignment: {min_corr_name} (corr={min_corr:.3f})")
        
        if gt_snrs:
            min_snr = min(gt_snrs)
            min_snr_name = [d["name"] for d in all_diags 
                           if d.get("gt_snr") == min_snr][0]
            if min_snr < 200:
                print(f"  ⚠ Noisiest GT: {min_snr_name} (SNR={min_snr:.0f})")
    
    # Save diagnostics
    save_dir = Path(SAVE_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)
    diag_save = []
    for d in all_diags:
        d_copy = {k: v for k, v in d.items() if k != "issues"}
        d_copy["issues"] = [(sev, msg) for sev, msg in d.get("issues", [])]
        diag_save.append(d_copy)
    with open(save_dir / "diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(diag_save, f, indent=2, ensure_ascii=False,
                  default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else x)
    
    return all_diags


def main():
    print("  IR Thermal Image Restoration Pipeline")
    print("  150K ↔ 180K Paired Training")
    print("=" * 60)
    
    # Interactive configuration
    cfg = interactive_setup()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")
    
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    
    # ── Step 0: Input Diagnostics (skip if only running Stage 3) ──
    run_stage3_only = (not cfg["run_training"] and len(cfg.get("unpaired_150k", [])) > 0)
    
    if not run_stage3_only:
        all_pairs_for_diag = list(cfg["train_pairs"])
        if cfg["finetune_pair"]:
            all_pairs_for_diag.append(cfg["finetune_pair"])
        if cfg["eval_pair"]:
            all_pairs_for_diag.append(cfg["eval_pair"])
        
        diag_results = run_input_diagnostics(all_pairs_for_diag)
        
        # Check if we should continue
        n_bad = sum(1 for d in diag_results if d["verdict"] == "FAIL")
        n_warn = sum(1 for d in diag_results if d["verdict"] == "WARN")
        n_ok = sum(1 for d in diag_results if d["verdict"] == "OK")
        
        if n_bad > len(diag_results) // 2:
            print(f"\n  🛑 {n_bad}/{len(diag_results)} pairs FAILED diagnostics.")
            print(f"  This suggests a systematic problem (wrong IT values? wrong file pairing?)")
            if not ask_yes_no("Continue anyway?", default=False):
                sys.exit(1)
        elif n_bad > 0:
            print(f"\n  ⚠ {n_bad} pair(s) failed, {n_warn} warning(s), {n_ok} OK.")
            
            # Ask about each failed training pair
            if cfg["run_training"]:
                failed_names = {d["name"] for d in diag_results if d["verdict"] == "FAIL"}
                pairs_to_remove = []
                for p in cfg["train_pairs"]:
                    if p[0] in failed_names:
                        if not ask_yes_no(f"  Keep '{p[0]}' in training despite FAIL?", default=True):
                            pairs_to_remove.append(p[0])
                
                if pairs_to_remove:
                    cfg["train_pairs"] = [p for p in cfg["train_pairs"] if p[0] not in pairs_to_remove]
                    print(f"  Removed {len(pairs_to_remove)} pair(s): {', '.join(pairs_to_remove)}")
                    print(f"  Remaining training pairs: {len(cfg['train_pairs'])}")
                    if len(cfg["train_pairs"]) == 0:
                        print(f"  No training pairs left!")
                        if not ask_yes_no("Continue with evaluation only?", default=False):
                            sys.exit(1)
                        cfg["run_training"] = False
    
    # ── Step 1: Analysis ──
    if cfg["run_analysis"] and not run_stage3_only:
        all_pairs = list(cfg["train_pairs"])
        if cfg["finetune_pair"]:
            all_pairs.append(cfg["finetune_pair"])
        if cfg["eval_pair"]:
            all_pairs.append(cfg["eval_pair"])
        run_analysis(all_pairs)
    
    # ── Step 2: Training ──
    model = None
    tracker = None
    run_id = None
    if cfg["run_training"] and len(cfg["train_pairs"]) > 0:
        print("\n" + "=" * 60)
        print("  STEP 2: TRAINING")
        print("=" * 60)
        
        model = IRDenoisingUNet(
            in_ch=1, out_ch=1, base=BASE_FEATURES,
            levels=NUM_LEVELS, residual=RESIDUAL_LEARNING
        ).to(device)
        print(f"  Model parameters: {model.count_params():,}")
        
        criterion = build_criterion().to(device)
        print(f"  Loss function: {criterion.description}")
        
        # Start experiment tracking
        tracker = ExperimentTracker("experiments")
        tracker_config = {
            "train_pairs": cfg["train_pairs"],
            "norm_mode": NORM_MODE,
            "run_mode": RUN_MODE,
            "loss_config": criterion.description,
            "base_features": BASE_FEATURES,
            "num_levels": NUM_LEVELS,
            "num_params": model.count_params(),
            "stage1_epochs": STAGE1_EPOCHS,
            "learning_rate": STAGE1_LR,
            "patience": 10 if RUN_MODE == "quick" else 20,
            "patch_size": PATCH_SIZE,
            "patches_per_image": PATCHES_PER_IMAGE,
            "batch_size": BATCH_SIZE,
            "max_frames": MAX_FRAMES,
            "input_mode": INPUT_MODE,
            "residual_learning": RESIDUAL_LEARNING,
            "image_dims": f"{HEIGHT}x{WIDTH}",
            "seed": SEED,
            "finetune_pair": cfg["finetune_pair"][0] if cfg["finetune_pair"] else None,
            "eval_pair": cfg["eval_pair"][0] if cfg["eval_pair"] else None,
        }
        run_id = tracker.start_run(tracker_config)
        
        # Stage 1: All training pairs
        print(f"\n  📦 Building Stage 1 dataset...")
        pairs_for_ds = [(p[1], p[2], p[3]) for p in cfg["train_pairs"]]  # (path150, path180, nf)
        train_ds, val_ds, _ = build_all_datasets(cfg["train_pairs"], input_mode=INPUT_MODE)
        
        # Update tracker with actual dataset size
        if tracker and run_id:
            run = tracker._get_run(run_id)
            if run:
                run["config"]["total_patches"] = len(train_ds) + len(val_ds)
                run["config"]["train_patches"] = len(train_ds)
                run["config"]["val_patches"] = len(val_ds)
                tracker._save_registry()
        
        train_stage(model, train_ds, val_ds, STAGE1_EPOCHS, STAGE1_LR,
                     device, criterion, "stage1_all_pairs",
                     tracker=tracker, run_id=run_id)
        
        # Stage 2: Fine-tune
        if cfg["finetune_pair"]:
            print(f"\n  📦 Building Stage 2 dataset...")
            name, p150, p180, nf = cfg["finetune_pair"][0], cfg["finetune_pair"][1], cfg["finetune_pair"][2], cfg["finetune_pair"][3]
            it150 = cfg["finetune_pair"][4] if len(cfg["finetune_pair"]) > 4 else IT_150K
            it180 = cfg["finetune_pair"][5] if len(cfg["finetune_pair"]) > 5 else IT_180K
            ft_patches, _ = extract_patches_from_pair(
                p150, p180, nf, patches_per_image=PATCHES_PER_IMAGE * 2, input_mode=INPUT_MODE, it_150k=it150, it_180k=it180
            )
            random.shuffle(ft_patches)
            n_val = max(1, int(len(ft_patches) * 0.1))
            ft_train = PairedPatchDataset(ft_patches[n_val:], augment=True)
            ft_val = PairedPatchDataset(ft_patches[:n_val], augment=False)
            print(f"    {name}: {len(ft_patches)} patches → Train: {len(ft_train)}, Val: {len(ft_val)}")
            
            train_stage(model, ft_train, ft_val, STAGE2_EPOCHS, STAGE2_LR,
                         device, criterion, "stage2_finetune",
                         tracker=tracker, run_id=run_id)
        
        # Stage 3: Synthetic noise on unpaired 150K images
        unpaired_list = cfg.get("unpaired_150k", [])
        if unpaired_list and len(unpaired_list) > 0:
            print(f"\n  📦 Building Stage 3 dataset (synthetic noise on {len(unpaired_list)} unpaired 150K)...")
            
            # Collect replay patches from stages 1/2 to prevent forgetting
            print(f"    Collecting replay patches from real paired data...")
            replay_patches = []
            for pair in cfg["train_pairs"]:
                name_r, p150_r, p180_r, nf_r = pair[0], pair[1], pair[2], pair[3]
                it150_r = pair[4] if len(pair) > 4 else IT_150K
                it180_r = pair[5] if len(pair) > 5 else IT_180K
                rp, _ = extract_patches_from_pair(
                    p150_r, p180_r, nf_r,
                    patches_per_image=max(4, PATCHES_PER_IMAGE // 4),
                    input_mode=INPUT_MODE, it_150k=it150_r, it_180k=it180_r
                )
                replay_patches.extend(rp)
            print(f"    Collected {len(replay_patches)} replay patches")
            
            noise_model = build_noise_model()
            s3_train, s3_val = build_stage3_dataset(
                unpaired_list, noise_model,
                replay_patches=replay_patches, replay_ratio=0.3
            )
            
            # Lower LR to avoid overwriting stages 1/2 knowledge
            stage3_lr = STAGE3_LR * 0.2  # 1e-5 instead of 5e-5
            print(f"    Stage 3 LR: {stage3_lr:.1e} (reduced to protect stages 1/2)")
            
            train_stage(model, s3_train, s3_val, STAGE3_EPOCHS, stage3_lr,
                         device, criterion, "stage3_synthetic",
                         tracker=tracker, run_id=run_id)
    
    # ── Stage 3: Synthetic noise (can also run standalone with loaded checkpoint) ──
    unpaired_list = cfg.get("unpaired_150k", [])
    if unpaired_list and len(unpaired_list) > 0 and not cfg.get("run_training"):
        print("\n" + "=" * 60)
        print("  STAGE 3: SYNTHETIC NOISE TRAINING (standalone)")
        print("=" * 60)
        
        # Load model from checkpoint — auto-detect architecture
        if model is None:
            # Find all available checkpoints
            all_ckpts = []
            ckpt_dir = Path(SAVE_DIR)
            if ckpt_dir.exists():
                all_ckpts.extend(sorted(ckpt_dir.glob("best_*.pth")))
            exp_dir = Path("experiments")
            if exp_dir.exists():
                all_ckpts.extend(sorted(exp_dir.glob("*/best_*.pth")))
            
            if not all_ckpts:
                print("  No checkpoints found. Exiting.")
                return
            
            # Show available checkpoints
            print("\n  Available checkpoints:")
            ckpt_info = []
            for i, cp in enumerate(all_ckpts):
                try:
                    cd = torch.load(cp, map_location="cpu", weights_only=False)
                    epoch = cd.get("epoch", "?")
                    vpsnr = cd.get("val_psnr", 0)
                    rid = cd.get("run_id", "")
                    stage = cd.get("stage", "")
                    # Detect size
                    sd = cd["model_state_dict"]
                    b = 64
                    for k, v in sd.items():
                        if "encoders.0" in k and "weight" in k and v.dim() == 4:
                            b = v.shape[0]
                            break
                    info = f"base={b}, epoch {epoch}, PSNR {vpsnr:.2f} dB"
                    # Get run_id from checkpoint or from path
                    if rid:
                        info += f", {rid}"
                    elif "experiments" in str(cp):
                        # Extract run_id from path like experiments/run_008/best_...
                        folder = cp.parent.name
                        if folder.startswith("run_"):
                            info += f", {folder}"
                    print(f"    {i+1}. {cp.parent.name}/{cp.name} ({info})")
                    ckpt_info.append(cp)
                except Exception:
                    print(f"    {i+1}. {cp.name} (cannot read)")
                    ckpt_info.append(cp)
            
            choice = input(f"  Select checkpoint [1]: ").strip()
            idx = int(choice) - 1 if choice.isdigit() else 0
            idx = max(0, min(idx, len(ckpt_info) - 1))
            ckpt_path = ckpt_info[idx]
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            
            # Auto-detect base_features and num_levels from checkpoint
            state_dict = ckpt["model_state_dict"]
            det_base = BASE_FEATURES
            det_levels = NUM_LEVELS
            for key, val in state_dict.items():
                if "encoders.0" in key and "weight" in key and val.dim() == 4:
                    det_base = val.shape[0]
                    break
            for key in state_dict:
                if key.startswith("encoders."):
                    try:
                        level = int(key.split(".")[1])
                        det_levels = max(det_levels, level + 1)
                    except (ValueError, IndexError):
                        pass
            
            model = IRDenoisingUNet(
                in_ch=1, out_ch=1, base=det_base,
                levels=det_levels, residual=RESIDUAL_LEARNING
            ).to(device)
            model.load_state_dict(state_dict)
            print(f"  Loaded checkpoint: {ckpt_path} (base={det_base}, levels={det_levels}, "
                  f"epoch {ckpt.get('epoch', '?')}, PSNR {ckpt.get('val_psnr', 0):.2f} dB)")
        
        criterion = build_criterion().to(device)
        
        # Start tracker for Stage 3 standalone
        if tracker is None:
            tracker = ExperimentTracker("experiments")
            tracker_config = {
                "train_pairs": cfg.get("train_pairs", []),
                "unpaired_150k": unpaired_list,
                "norm_mode": NORM_MODE,
                "run_mode": RUN_MODE,
                "loss_config": criterion.description,
                "base_features": BASE_FEATURES,
                "num_levels": NUM_LEVELS,
                "num_params": model.count_params(),
                "stage3_epochs": STAGE3_EPOCHS,
                "learning_rate": STAGE3_LR,
                "image_dims": f"{HEIGHT}x{WIDTH}",
            }
            run_id = tracker.start_run(tracker_config)
        
        print(f"\n  📦 Building Stage 3 dataset ({len(unpaired_list)} unpaired 150K)...")
        
        # Collect replay patches from real paired data if available in config
        replay_patches = []
        train_pairs = cfg.get("train_pairs", [])
        if train_pairs:
            print(f"    Collecting replay patches from {len(train_pairs)} real pairs...")
            for pair in train_pairs:
                name_r, p150_r, p180_r, nf_r = pair[0], pair[1], pair[2], pair[3]
                it150_r = pair[4] if len(pair) > 4 else IT_150K
                it180_r = pair[5] if len(pair) > 5 else IT_180K
                # Check files still exist
                if not Path(p150_r).exists() or not Path(p180_r).exists():
                    print(f"      ⚠ Skipping {name_r} (files not found)")
                    continue
                rp, _ = extract_patches_from_pair(
                    p150_r, p180_r, nf_r,
                    patches_per_image=max(4, PATCHES_PER_IMAGE // 4),
                    input_mode=INPUT_MODE, it_150k=it150_r, it_180k=it180_r
                )
                replay_patches.extend(rp)
            print(f"    Collected {len(replay_patches)} replay patches")
        else:
            print(f"    ⚠ No train_pairs in config — Stage 3 without replay (risk of forgetting)")
        
        noise_model = build_noise_model()
        s3_train, s3_val = build_stage3_dataset(
            unpaired_list, noise_model,
            replay_patches=replay_patches if replay_patches else None,
            replay_ratio=0.3
        )
        
        # Lower LR to avoid overwriting earlier stage knowledge
        stage3_lr = STAGE3_LR * 0.2  # 1e-5 instead of 5e-5
        print(f"    Stage 3 LR: {stage3_lr:.1e} (reduced to protect stages 1/2)")
        
        train_stage(model, s3_train, s3_val, STAGE3_EPOCHS, stage3_lr,
                     device, criterion, "stage3_synthetic",
                     tracker=tracker, run_id=run_id)
    
    # ── Step 4: Evaluation ──
    if cfg["run_evaluation"] and cfg["eval_pair"]:
        print("\n" + "=" * 60)
        print("  STEP 4: EVALUATION")
        print("=" * 60)
        
        if model is None:
            model = IRDenoisingUNet(
                in_ch=1, out_ch=1, base=BASE_FEATURES,
                levels=NUM_LEVELS, residual=RESIDUAL_LEARNING
            ).to(device)
            
            ckpt_name = "best_stage2_finetune.pth" if cfg["finetune_pair"] else "best_stage1_all_pairs.pth"
            ckpt_path = Path(SAVE_DIR) / ckpt_name
            if ckpt_path.exists():
                ckpt = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(ckpt["model_state_dict"])
                print(f"  Loaded checkpoint: {ckpt_path}")
            else:
                print(f"  ⚠ Checkpoint not found: {ckpt_path}")
                return
        
        ep = cfg["eval_pair"]
        name = ep[0]
        p150, p180, nf = ep[1], ep[2], ep[3]
        it150 = ep[4] if len(ep) > 4 else IT_150K
        it180 = ep[5] if len(ep) > 5 else IT_180K
        results = run_evaluation(model, name, p150, p180, nf, device, it150, it180)
        
        print(f"\n  {'='*45}")
        print(f"  FINAL RESULTS")
        print(f"  {'='*45}")
        print(f"    Single 180K frame → Model: +{results['single_frame_improvement']:.2f} dB")
        print(f"    Mean 180K → Model:         +{results['improvement_mean']:.2f} dB")
        
        # Log evaluation to tracker
        if tracker and run_id:
            tracker.log_evaluation(run_id, name, results)
    
    # Finalize experiment tracking
    if tracker and run_id:
        ckpt_name = "best_stage2_finetune.pth" if cfg.get("finetune_pair") else "best_stage1_all_pairs.pth"
        ckpt_path = Path(SAVE_DIR) / ckpt_name
        tracker.finish_run(
            run_id,
            checkpoint_path=str(ckpt_path) if ckpt_path.exists() else None,
            notes=f"Pairs: {[p[0] for p in cfg['train_pairs']]}"
        )
        tracker.print_summary()
    
    print("\n✅ Pipeline complete!")


if __name__ == "__main__":
    main()
