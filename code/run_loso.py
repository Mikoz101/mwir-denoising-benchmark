#!/usr/bin/env python3
"""
run_loso.py
===========
Driver for the leave-one-scene-out fine-tuning experiment.  Runs the EXISTING training
scripts (unmodified) once per fold, each from the fold's own working directory.

Steps (per fold, per noise mode A/C):
  ir        finetune_ir.py                      CNN / Transformer / GAN families (L1 and L1+VGG variants)
  deal      run_deal_ft_fold.py                 DEAL            (train_deal_FIXED_1ch.run_finetuning)
  realesrgan run_realesrgan_ft_fold.py          Real-ESRGAN     (pretrain_realesrgan_modes_fixed.run_finetune)
  esrgan    finetune_esrgan_ir_modes.py         ESRGAN (RRDBNet + discriminator)   [optional, off by default]
  eval      eval_fold.py                        held-out scene only: PSNR/SSIM per frame (raw + aligned),
                                                identity, classical baselines calibrated on the fold's
                                                training scenes, params/latency/memory

Resumable: a finished step leaves a marker (DONE / done_<step>) and is skipped on re-run.
Every command, python/torch version and GPU name are saved to <fold>/run_manifest.json.

Examples (inside mir_env, from the physgan folder):
  python run_loso.py --folds scd01 --steps ir deal realesrgan eval --dry-run
  python run_loso.py                                   # all folds, default steps
  python run_loso.py --folds seq1 seq2 --steps eval
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:  # optional desktop/phone notifications used during the original runs; not needed to reproduce results
    from loso_notify import notify, configure as configure_notify
except ImportError:
    def notify(*args, **kwargs): pass
    def configure_notify(*args, **kwargs): pass

PHYS = Path(__file__).resolve().parent
ROOT = PHYS.parent                                   # ...\phyton gan models

SEED_RUNNER = (
    "import sys, os, random, runpy\n"
    "seed = int(os.environ.get('LOSO_SEED', '42'))\n"
    "random.seed(seed)\n"
    "import numpy as np; np.random.seed(seed)\n"
    "import torch; torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)\n"
    "script = sys.argv[1]; sys.argv = sys.argv[1:]\n"
    "sys.path.insert(0, os.path.dirname(os.path.abspath(script)))\n"
    "runpy.run_path(script, run_name='__main__')\n"
)


def seeded(py, script, *args):
    return [py, "-c", SEED_RUNNER, str(script), *map(str, args)]


def run(cmd, cwd, log_path, dry):
    cmd = [str(c) for c in cmd]                      # subprocess accepts only strings (ints crashed DEAL/Real-ESRGAN)
    shown = (["<python>", "<seeded>"] + [str(c) for c in cmd[3:]]) if len(cmd) > 2 and cmd[1] == "-c" else [str(c) for c in cmd[:6]]
    print("  $", " ".join(f'"{c}"' if " " in c else c for c in shown), "..." if (len(cmd) > 6 and cmd[1] != "-c") else "")
    if dry:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")   # piped child output is block-buffered otherwise: empty console/log for hours
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== {datetime.datetime.now().isoformat()}  cwd={cwd}\n{cmd}\n")
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", env=env)
        for line in p.stdout:
            sys.stdout.write(line); lf.write(line)
        return p.wait()


def manifest(fold_dir, entry):
    mp = fold_dir / "run_manifest.json"
    m = json.load(open(mp, encoding="utf-8")) if mp.exists() else dict(steps=[])
    m.setdefault("python", sys.version); m.setdefault("platform", platform.platform())
    try:
        import torch
        m["torch"] = torch.__version__
        if torch.cuda.is_available():
            m["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    m["steps"].append(entry)
    json.dump(m, open(mp, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


def ir_subset(fd, noise, include, exclude, dry):
    """Fold-local pretrained_* directory holding ONLY the chosen best_<arch>.pth files (hard links, else copies),
    so finetune_ir.py trains exactly those models.  Returns (dir, label)."""
    full = PHYS / f"pretrained_df2k+flir_noise{noise}"
    if not include and not exclude:
        return full, ""
    names = sorted(p.stem[len("best_"):] for p in full.glob("best_*.pth"))
    missing = [n for n in (include or []) if n not in names]
    if missing:
        sys.exit(f"--ir-models: not found in {full.name}: {missing}. Available: {names}")
    sel = [n for n in names if (not include or n in include) and n not in (exclude or [])]
    if not sel:
        sys.exit("--ir-models/--ir-exclude leave no model")
    label = hashlib.md5(",".join(sel).encode()).hexdigest()[:6]
    sub = fd / f"pt_subset_{label}_{noise}" / full.name          # name must start with 'pretrained_'
    print(f"  IR models ({len(sel)}): {', '.join(sel)}   [subset {label}]")
    if not dry:
        sub.mkdir(parents=True, exist_ok=True)
        for n in sel:
            src, dst = full / f"best_{n}.pth", sub / f"best_{n}.pth"
            if not dst.exists():
                try:
                    os.link(src, dst)
                except Exception:
                    shutil.copy(src, dst)
    return sub, label


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(PHYS / "loso_runs"))
    ap.add_argument("--folds", nargs="*", default=None, help="scene names (default: every fold_* directory)")
    ap.add_argument("--steps", nargs="+", default=["ir", "deal", "realesrgan", "eval"],
                    choices=["ir", "deal", "realesrgan", "esrgan", "eval"])
    ap.add_argument("--noise", nargs="+", default=["A", "C"], choices=["A", "C", "G5", "F5", "G3", "G2", "R"],
                    help="pre-training noise modes; deal/realesrgan/esrgan exist only for A and C")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ir-model-filter", default=None,
                    help="passed as --model to finetune_ir.py (partial name match, e.g. 'dncnn')")
    ap.add_argument("--ir-models", nargs="+", default=None,
                    help="EXACT architectures for the ir step (e.g. dncnn dncnn_small nafnet); default: all 17")
    ap.add_argument("--ir-exclude", nargs="+", default=None,
                    help="architectures to leave out of the ir step (e.g. swinir_large swinir_small)")
    ap.add_argument("--deal-dir", default=str(ROOT / "DEAL"))
    ap.add_argument("--resr-dir", default=str(ROOT / "realesrgan"))
    ap.add_argument("--resr-epochs", type=int, default=30)
    ap.add_argument("--resr-batch", type=int, default=4)
    ap.add_argument("--eval-args", nargs=argparse.REMAINDER, default=[],
                    help="extra arguments forwarded to eval_fold.py (put LAST)")
    ap.add_argument("--force", action="store_true", help="ignore done_* markers and re-run the selected steps")
    ap.add_argument("--no-sound", action="store_true", help="disable beeps")
    ap.add_argument("--popup", action="store_true", help="Windows popup when everything finishes or fails")
    ap.add_argument("--ntfy", default=None, help="ntfy.sh topic: phone push (status text only) per fold / finish / error")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    configure_notify(sound=not a.no_sound and not a.dry_run, popup=a.popup and not a.dry_run,
                     ntfy=None if a.dry_run else a.ntfy)
    runs = Path(a.runs_dir)
    if not (runs / "loso_master_pairs.json").exists():
        sys.exit(f"{runs} has no folds. Run make_loso_folds.py first.")
    found = sorted(d.name[len("fold_"):] for d in runs.glob("fold_*") if d.is_dir())
    folds = a.folds or found
    for f in folds:
        if f not in found:
            sys.exit(f"fold '{f}' not found in {runs}. Available: {found}")
    os.environ["LOSO_SEED"] = str(a.seed)

    resr_pt = {n: Path(a.resr_dir) / f"checkpoints_realesrgan_flir+df2k_noiseMode{n}" / "best_G.pth" for n in "AC"}
    # NOTE: physgan/pretrained_deal_mode* holds the FINE-TUNED paper DEAL (trained on scd01 etc.) -> never start from it
    deal_pt = {"A": Path(a.deal_dir) / "train_logs" / "DEAL_10percent" / "checkpoints" / "checkpoint_epoch_30.pt",
               "C": Path(a.deal_dir) / "train_logs" / "DEAL_5percent_FPN" / "checkpoints" / "checkpoint_latest.pt"}

    t_all = time.time()
    failed = []
    for fold in folds:
        fd = (runs / f"fold_{fold}").resolve()
        print(f"\n{'='*78}\n FOLD  test scene = {fold}   ({fd})\n{'='*78}")
        for step in a.steps:
            for noise in (a.noise if step != "eval" else [None]):
                label, pt_dir = "", None
                if step in ("deal", "realesrgan", "esrgan") and noise not in ("A", "C"):
                    sys.exit(f"step '{step}' has pre-trained weights only for noise A and C (got {noise})")
                if step == "ir":
                    pt_dir, label = ir_subset(fd, noise, a.ir_models, a.ir_exclude, a.dry_run)
                tag = (f"{step}_{noise}" if noise else step) + (f"_{label}" if label else "")
                marker = fd / f"done_{tag}"
                if marker.exists() and not a.force:
                    print(f"[skip] {tag} (done)"); continue
                t0 = time.time()
                if step == "ir":
                    args = ["--pretrained", pt_dir] + (["--model", a.ir_model_filter] if a.ir_model_filter else [])
                    cmds = [(seeded(a.python, PHYS / "finetune_ir.py", *args), fd)]
                elif step == "deal":
                    cmds = [([a.python, PHYS / "run_deal_ft_fold.py", "--deal-dir", a.deal_dir,
                              "--pairs", fd / "train_pairs.json", "--ckpt", deal_pt[noise],
                              "--workdir", fd / f"deal_{noise}", "--seed", a.seed], fd)]
                elif step == "realesrgan":
                    cmds = [([a.python, PHYS / "run_realesrgan_ft_fold.py", "--resr-dir", a.resr_dir,
                              "--pairs", fd / "train_pairs.json", "--pretrained", resr_pt[noise],
                              "--out-dir", fd / f"realesrgan_{noise}", "--epochs", a.resr_epochs,
                              "--batch", a.resr_batch, "--seed", a.seed], fd)]
                elif step == "esrgan":
                    cmds = []
                    for mname in ("rrdbnet", "rrdbnet_small"):
                        wd = fd / f"esrgan_{noise}_{mname}"
                        src = PHYS / f"pretrained_esrgan_df2k+flir_noise{noise}" / f"best_{mname}.pth"
                        if not a.dry_run:
                            (wd / "pt").mkdir(parents=True, exist_ok=True)
                            shutil.copy(src, wd / "pt" / src.name)
                            shutil.copy(fd / "wavelet_config.json", wd / "wavelet_config.json")
                        cmds.append((seeded(a.python, PHYS / "finetune_esrgan_ir_modes.py",
                                            "--pretrained", wd / "pt"), wd))
                elif step == "eval":
                    cmds = [([a.python, PHYS / "eval_fold.py", "--fold-dir", fd, "--phys-dir", PHYS,
                              "--classical", *a.eval_args], fd)]
                ok = True
                for cmd, cwd in cmds:
                    rc = run(cmd, cwd, fd / "logs" / f"{tag}.log", a.dry_run)
                    manifest(fd, dict(step=tag, cmd=[str(c) for c in cmd[:8]], rc=rc,
                                      started=datetime.datetime.fromtimestamp(t0).isoformat(),
                                      minutes=round((time.time() - t0) / 60, 1))) if not a.dry_run else None
                    if rc != 0:
                        ok = False
                        print(f"  !! {tag} exited with code {rc} — marker not written (will re-run next time)")
                        break
                if ok and not a.dry_run:
                    marker.write_text(datetime.datetime.now().isoformat())
                print(f"[{tag}] {(time.time()-t0)/60:.1f} min")
                if not ok:
                    failed.append(f"{fold}/{tag}")
                if not a.dry_run:
                    notify("step" if ok else "error",
                           f"fold {fold}: {tag} {'finished' if ok else 'FAILED'} ({(time.time()-t0)/60:.1f} min)")
        if not a.dry_run:
            notify("fold", f"fold {fold} finished all selected steps")
    print(f"\nall done in {(time.time()-t_all)/3600:.2f} h")
    if failed:
        print(f"FAILED steps: {failed}")
    if not a.dry_run:
        if failed:
            notify("error", f"finished in {(time.time()-t_all)/3600:.2f} h WITH {len(failed)} FAILED STEP(S): {', '.join(failed[:4])}")
        else:
            notify("done", f"all folds finished in {(time.time()-t_all)/3600:.2f} h  ({', '.join(folds)})")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise
    except BaseException as e:                       # crash of the driver itself -> alert, then re-raise
        if not isinstance(e, SystemExit) or e.code not in (None, 0):
            notify("error", f"run_loso stopped: {type(e).__name__}: {str(e)[:120]}")
        raise
