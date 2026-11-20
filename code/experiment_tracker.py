"""
=============================================================================
  Experiment Tracker for IR Thermal Restoration Pipeline
  
  Automatically logs every training run with:
  - Timestamp, run ID
  - Config (pairs, norm_mode, run_mode, loss, architecture)
  - Training results (PSNR, epochs, time)
  - Inference results
  - Checkpoint path
  - Code version hash
  
  Usage:
      from experiment_tracker import ExperimentTracker
      tracker = ExperimentTracker("experiments")
      run_id = tracker.start_run(config_dict)
      tracker.log_training(run_id, epoch, train_loss, val_loss, val_psnr)
      tracker.log_inference(run_id, image_name, psnr, notes)
      tracker.finish_run(run_id, checkpoint_path)
      tracker.print_summary()
  
  Standalone:
      python experiment_tracker.py              # print all experiments
      python experiment_tracker.py --compare    # comparison table
=============================================================================
"""

import json
import hashlib
from pathlib import Path
from datetime import datetime
import shutil


class ExperimentTracker:
    def __init__(self, base_dir="experiments"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.base_dir / "registry.json"
        self.registry = self._load_registry()
    
    def _load_registry(self):
        if self.registry_path.exists():
            with open(self.registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"runs": []}
    
    def _save_registry(self):
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(self.registry, f, indent=2, ensure_ascii=False,
                      default=str)
    
    def _code_hash(self, filepath="main_pipeline.py"):
        """Hash the code file to track versions"""
        p = Path(filepath)
        if p.exists():
            content = p.read_bytes()
            return hashlib.md5(content).hexdigest()[:8]
        return "unknown"
    
    def _next_run_id(self):
        existing = [r["run_id"] for r in self.registry["runs"]]
        for i in range(1, 999):
            rid = f"run_{i:03d}"
            if rid not in existing:
                return rid
        return f"run_{len(existing)+1:03d}"
    
    def start_run(self, config):
        """
        Start a new experiment run.
        
        config should include:
            - train_pairs: list of (name, path_150k, path_180k, ...)
            - norm_mode, run_mode, loss_config
            - base_features, num_levels
            - stage1_epochs, learning_rate, patience
            - patch_size, patches_per_image, batch_size
            - any other relevant params
        """
        run_id = self._next_run_id()
        timestamp = datetime.now().isoformat()
        
        # Extract pair names for readable logging
        pair_names = []
        if "train_pairs" in config:
            for p in config["train_pairs"]:
                if isinstance(p, (list, tuple)):
                    pair_names.append(p[0])
                else:
                    pair_names.append(str(p))
        
        run = {
            "run_id": run_id,
            "timestamp": timestamp,
            "status": "running",
            "code_hash": self._code_hash(),
            "config": {
                "train_pairs": pair_names,
                "num_pairs": len(pair_names),
                "norm_mode": config.get("norm_mode", "unknown"),
                "run_mode": config.get("run_mode", "unknown"),
                "loss_config": config.get("loss_config", "unknown"),
                "base_features": config.get("base_features", "unknown"),
                "num_levels": config.get("num_levels", "unknown"),
                "num_params": config.get("num_params", "unknown"),
                "epochs": config.get("stage1_epochs", "unknown"),
                "learning_rate": config.get("learning_rate", "unknown"),
                "patience": config.get("patience", "unknown"),
                "patch_size": config.get("patch_size", "unknown"),
                "patches_per_image": config.get("patches_per_image", "unknown"),
                "batch_size": config.get("batch_size", "unknown"),
                "total_patches": config.get("total_patches", "unknown"),
                "image_dims": config.get("image_dims", "512x640"),
            },
            "training": {
                "best_val_psnr": None,
                "best_epoch": None,
                "final_train_loss": None,
                "final_val_loss": None,
                "total_time_min": None,
                "history": [],
            },
            "evaluation": {},
            "inference_tests": [],
            "checkpoint_path": None,
            "notes": "",
        }
        
        # Create run directory
        run_dir = self.base_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        
        # Save full config
        with open(run_dir / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False, default=str)
        
        self.registry["runs"].append(run)
        self._save_registry()
        
        print(f"\n  📋 Experiment {run_id} started ({timestamp})")
        print(f"     Pairs: {', '.join(pair_names)}")
        print(f"     Mode: {run['config']['run_mode']}, Norm: {run['config']['norm_mode']}")
        
        return run_id
    
    def log_epoch(self, run_id, epoch, train_loss, val_loss, val_psnr):
        """Log a training epoch"""
        run = self._get_run(run_id)
        if run is None:
            return
        
        run["training"]["history"].append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_psnr": float(val_psnr),
        })
        
        if run["training"]["best_val_psnr"] is None or val_psnr > run["training"]["best_val_psnr"]:
            run["training"]["best_val_psnr"] = float(val_psnr)
            run["training"]["best_epoch"] = epoch
        
        run["training"]["final_train_loss"] = float(train_loss)
        run["training"]["final_val_loss"] = float(val_loss)
        
        self._save_registry()
    
    def log_evaluation(self, run_id, name, results):
        """Log evaluation results for a pair"""
        run = self._get_run(run_id)
        if run is None:
            return
        run["evaluation"][name] = results
        self._save_registry()
    
    def log_inference(self, run_id, image_name, results):
        """
        Log inference test result.
        results dict: {psnr, dc_psnr, format, input_range, output_range, notes}
        """
        run = self._get_run(run_id)
        if run is None:
            return
        
        entry = {
            "timestamp": datetime.now().isoformat(),
            "image": image_name,
            **results,
        }
        run["inference_tests"].append(entry)
        self._save_registry()
    
    def finish_run(self, run_id, checkpoint_path=None, total_time_min=None,
                   notes=""):
        """Mark run as complete and save checkpoint info"""
        run = self._get_run(run_id)
        if run is None:
            return
        
        run["status"] = "complete"
        run["training"]["total_time_min"] = total_time_min
        run["notes"] = notes
        
        if checkpoint_path:
            # Copy checkpoint to experiment directory
            src = Path(checkpoint_path)
            if src.exists():
                dst = self.base_dir / run_id / src.name
                shutil.copy2(src, dst)
                run["checkpoint_path"] = str(dst)
                print(f"  💾 Checkpoint saved: {dst}")
        
        self._save_registry()
        print(f"  ✅ Experiment {run_id} complete")
    
    def add_note(self, run_id, note):
        """Add a note to a run"""
        run = self._get_run(run_id)
        if run is None:
            return
        if run["notes"]:
            run["notes"] += f"\n{note}"
        else:
            run["notes"] = note
        self._save_registry()
    
    def _get_run(self, run_id):
        for r in self.registry["runs"]:
            if r["run_id"] == run_id:
                return r
        print(f"  ⚠ Run {run_id} not found")
        return None
    
    def print_summary(self):
        """Print comparison table of all runs"""
        runs = self.registry["runs"]
        if not runs:
            print("  No experiments logged yet.")
            return
        
        print("\n" + "=" * 100)
        print("  EXPERIMENT HISTORY")
        print("=" * 100)
        
        # Header
        print(f"  {'ID':<8} {'Date':<12} {'Mode':<6} {'Norm':<12} "
              f"{'Pairs':<4} {'Params':<8} {'Epochs':<7} "
              f"{'Val PSNR':<10} {'Time':<8} {'Status':<8}")
        print("  " + "-" * 95)
        
        for r in runs:
            cfg = r["config"]
            tr = r["training"]
            
            date = r["timestamp"][:10]
            mode = str(cfg.get("run_mode", "?"))[:5]
            norm = str(cfg.get("norm_mode", "?"))[:11]
            pairs = str(cfg.get("num_pairs", "?"))
            params = cfg.get("num_params", "?")
            if isinstance(params, (int, float)) and params > 1000:
                params = f"{params/1e6:.1f}M"
            else:
                params = str(params)[:7]
            epochs = str(tr.get("best_epoch", "?"))
            psnr = tr.get("best_val_psnr")
            psnr_str = f"{psnr:.2f} dB" if psnr else "—"
            time_min = tr.get("total_time_min")
            time_str = f"{time_min:.0f}m" if time_min else "—"
            status = r["status"]
            
            print(f"  {r['run_id']:<8} {date:<12} {mode:<6} {norm:<12} "
                  f"{pairs:<4} {params:<8} {epochs:<7} "
                  f"{psnr_str:<10} {time_str:<8} {status:<8}")
        
        # Inference results
        has_inference = any(r["inference_tests"] for r in runs)
        if has_inference:
            print(f"\n  {'─' * 80}")
            print(f"  INFERENCE TESTS")
            print(f"  {'─' * 80}")
            print(f"  {'Run':<8} {'Image':<30} {'PSNR':<10} {'DC PSNR':<10} {'vs DC':<8} {'Notes'}")
            print(f"  {'-' * 78}")
            
            for r in runs:
                for inf in r["inference_tests"]:
                    psnr = inf.get("psnr")
                    dc = inf.get("dc_psnr")
                    psnr_s = f"{psnr:.2f}" if psnr else "—"
                    dc_s = f"{dc:.2f}" if dc else "—"
                    vs = f"+{psnr-dc:.2f}" if psnr and dc else "—"
                    notes = inf.get("notes", "")[:20]
                    img = inf.get("image", "?")[:29]
                    print(f"  {r['run_id']:<8} {img:<30} {psnr_s:<10} {dc_s:<10} {vs:<8} {notes}")
        
        print()


def backfill_historical_runs(tracker):
    """Add historical runs from conversation history"""
    
    # Run 1: Quick, no USAF
    r1 = tracker.start_run({
        "train_pairs": [("scd01",), ("ikea",), ("4b",)],
        "norm_mode": "independent", "run_mode": "quick",
        "loss_config": "charb + edge(0.2)",
        "base_features": 32, "num_levels": 3,
        "num_params": 2791425,
        "stage1_epochs": 20, "learning_rate": 0.001, "patience": 10,
        "patch_size": 128, "patches_per_image": 8, "batch_size": 32,
    })
    tracker.log_epoch(r1, 18, 0.04858, 0.04148, 24.36)
    tracker.log_evaluation(r1, "usaf", {
        "model_psnr_mean": 25.56, "model_psnr_single": 24.95,
        "dc_psnr": 21.17, "model_vs_dc": 3.91,
    })
    tracker.finish_run(r1, total_time_min=8.2, 
                       notes="First Charb+Edge run. No USAF in training.")
    
    # Run 2: Quick, +USAF (buggy run_mode)
    r2 = tracker.start_run({
        "train_pairs": [("scd01",), ("ikea",), ("4b",), ("usaf",)],
        "norm_mode": "independent", "run_mode": "quick",
        "loss_config": "charb + edge(0.2)",
        "base_features": 32, "num_levels": 3,
        "num_params": 2791425,
        "stage1_epochs": 20, "learning_rate": 0.001, "patience": 10,
        "patch_size": 128, "patches_per_image": 8, "batch_size": 32,
    })
    tracker.log_epoch(r2, 20, 0.05166, 0.04561, 22.84)
    tracker.log_evaluation(r2, "usaf", {
        "model_psnr_mean": 28.93, "model_psnr_single": 32.33,
        "dc_psnr": 21.17, "model_vs_dc": 11.09,
    })
    tracker.finish_run(r2, total_time_min=10.4,
                       notes="Added USAF to training. Huge improvement. run_mode bug present.")
    
    # Run 3: Full, 4 pairs — BEST
    r3 = tracker.start_run({
        "train_pairs": [("scd01",), ("ikea",), ("4b",), ("usaf",)],
        "norm_mode": "independent", "run_mode": "full",
        "loss_config": "charb + edge(0.2)",
        "base_features": 64, "num_levels": 4,
        "num_params": 44982273,
        "stage1_epochs": 100, "learning_rate": 0.001, "patience": 20,
        "patch_size": 128, "patches_per_image": 32, "batch_size": 16,
        "total_patches": 19200,
    })
    tracker.log_epoch(r3, 100, 0.02253, 0.02156, 32.26)  # val psnr approximate
    tracker.log_evaluation(r3, "usaf", {
        "model_psnr_mean": 28.67, "model_psnr_single": 37.72,
        "dc_psnr": 21.21, "model_vs_dc": 16.53,
    })
    tracker.finish_run(r3, total_time_min=500,
                       notes="BEST MODEL. 4 pairs, full mode. 37.72 dB single frame. Checkpoint lost.")
    
    # Run 4: per_image quick — failed
    r4 = tracker.start_run({
        "train_pairs": [("scd01",), ("ikea",), ("usaf",)],
        "norm_mode": "per_image", "run_mode": "quick",
        "loss_config": "charb + edge(0.2)",
        "base_features": 32, "num_levels": 3,
        "num_params": 2791425,
        "stage1_epochs": 20, "learning_rate": 0.001, "patience": 10,
    })
    tracker.log_epoch(r4, 20, 0.04680, 0.03979, 25.09)
    tracker.finish_run(r4, total_time_min=9,
                       notes="per_image norm. Looked OK in quick but unstable.")
    
    # Run 5: per_image full — collapsed
    r5 = tracker.start_run({
        "train_pairs": [("scd01",), ("ikea",), ("usaf",)],
        "norm_mode": "per_image", "run_mode": "full",
        "loss_config": "charb + edge(0.2)",
        "base_features": 64, "num_levels": 4,
        "num_params": 44982273,
        "stage1_epochs": 100, "learning_rate": 0.001, "patience": 20,
    })
    tracker.log_epoch(r5, 10, 0.04745, 0.06812, 9.37)
    tracker.finish_run(r5, total_time_min=None,
                       notes="FAILED. per_image norm collapsed. PSNR dropped to 9 dB. Stopped.")
    r5_run = tracker._get_run(r5)
    if r5_run:
        r5_run["status"] = "failed"
        tracker._save_registry()
    
    # Run 6: independent quick, no 4b
    r6 = tracker.start_run({
        "train_pairs": [("scd01",), ("ikea",), ("usaf",)],
        "norm_mode": "independent", "run_mode": "quick",
        "loss_config": "charb + edge(0.2)",
        "base_features": 32, "num_levels": 3,
        "num_params": 2791425,
        "stage1_epochs": 20, "learning_rate": 0.001, "patience": 10,
    })
    tracker.log_epoch(r6, 20, 0.04680, 0.03979, 25.09)
    tracker.log_inference(r6, "coli_usaf_180_2406_5500.bin", {
        "psnr": 27.08, "dc_psnr": 20.02,
        "format": "BIN", "input_range": "849-1070 DN/ms",
        "notes": "Quick model, USAF",
    })
    tracker.finish_run(r6, total_time_min=9,
                       notes="Reverted to independent. Quick mode test.")
    
    # Run 7: independent full, no 4b — CURRENT
    r7 = tracker.start_run({
        "train_pairs": [("scd01",), ("ikea",), ("usaf",)],
        "norm_mode": "independent", "run_mode": "full",
        "loss_config": "charb + edge(0.2)",
        "base_features": 64, "num_levels": 4,
        "num_params": 44982273,
        "stage1_epochs": 100, "learning_rate": 0.001, "patience": 20,
        "total_patches": 16000,
    })
    tracker.log_epoch(r7, 100, 0.02253, 0.02156, 32.26)
    tracker.log_inference(r7, "coli_usaf_180_2406_5500.bin", {
        "psnr": 31.18, "dc_psnr": 20.02,
        "format": "BIN", "input_range": "849-1070 DN/ms",
        "notes": "Good on USAF",
    })
    tracker.log_inference(r7, "sc2_180k_010.tiff", {
        "psnr": None, "dc_psnr": None,
        "format": "TIFF stretched", "input_range": "0-65535 DN",
        "notes": "Row artifacts, over-smoothed",
    })
    tracker.log_inference(r7, "Scenery2 BIN", {
        "psnr": None, "dc_psnr": None,
        "format": "BIN", "input_range": "165-1489 DN/ms",
        "notes": "Row artifacts, compressed range",
    })
    tracker.finish_run(r7, total_time_min=435,
                       notes="Current model. No 4b. Works on USAF, fails on field scenes.")


if __name__ == "__main__":
    import sys
    
    tracker = ExperimentTracker("experiments")
    
    if "--backfill" in sys.argv:
        print("Backfilling historical runs...")
        backfill_historical_runs(tracker)
    
    tracker.print_summary()
