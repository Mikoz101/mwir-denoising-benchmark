#!/usr/bin/env python3
"""
run_noise_ablation.py
=====================
Pre-training noise ablation (answers reviewers R1 / R3.5: Mode A vs C changed noise LEVEL and STRUCTURE together).

Pre-training conditions (all other settings identical to the existing A / C pre-training:
DF2K + FLIR-ADAS gray, 64x64 patches, batch 64, 50 epochs, AdamW 2e-4, cosine, L1, AMP):
  round 1 (done):
    G5   5% pure Gaussian                       (same total std as C, no structure)
    F5   5% pure row/column banding             (same total std as C, no pixel Gaussian)
  round 2 (noise-LEVEL curve + blind training):
    G3   3% pure Gaussian
    G2   2% pure Gaussian                       (close to the measured temporal noise of the sensor, ~2% on display scale)
    R    blind range: sigma drawn per sample, log-uniform in [1%, 10%], pure Gaussian
  existing:  A = 10% Gaussian,   C = 5% = 42% rows + 42% columns + 16% pixel Gaussian

  G5 vs A  isolates the noise LEVEL           C vs G5  isolates the banding STRUCTURE
  G3, G2 vs G5: does the benefit keep growing as the level approaches the real sensor noise?
  R vs G3/G2/G5: does a level-blind model beat a hand-matched fixed level?

Trains one model per (model, mode) via pretrain_df2k_ablation.py (a copy of the original script with the
two extra modes; the original is untouched), resumable (ABLATION_DONE_<model> markers, --resume of
interrupted runs), then evaluates ZERO-SHOT on all six scenes with eval_zeroshot.py.
About 35-45 minutes per small model and mode (from the timestamps of the earlier A / C pre-training).

  python run_noise_ablation.py --dry-run
  python run_noise_ablation.py --popup                       # 5 small models x G3,G2,R  (~10-11 h)
  python run_noise_ablation.py --models dncnn_small --modes G3
  python run_noise_ablation.py --modes G5 F5 --out-name zeroshot_ablation   # reproduces round 1
  SEED REPEATS (reviewers R1 / R3.5): extra independent pre-trainings, saved in pretrained_df2k+flir_s<seed>_noise<mode>
  python run_noise_ablation.py --seed 1 --modes A C G5 F5 --models dncnn_small nafnet_small hetsrwgan_small --no-eval
  python run_noise_ablation.py --seed 2 --modes A C G5 F5 --models dncnn_small nafnet_small hetsrwgan_small --no-eval
"""
import argparse
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

PHYS = Path(__file__).resolve().parent
sys.path.insert(0, str(PHYS))
try:  # optional desktop/phone notifications used during the original runs; not needed to reproduce results
    from loso_notify import notify, configure as configure_notify   # noqa: E402
except ImportError:
    def notify(*args, **kwargs): pass
    def configure_notify(*args, **kwargs): pass
from run_loso import seeded                                       # noqa: E402

MODELS = ["dncnn_small", "nafnet_small", "rrdbnet_small", "n2v_unet", "hetsrwgan_small"]
MODES = ["G3", "G2", "R"]
ALL_MODES = ["A", "C", "G5", "F5", "G3", "G2", "R"]
EVAL_BASE = ["A", "C", "G5", "F5"]      # always included in the evaluation when their checkpoints exist


def run(cmd, cwd, log_path, dry):
    cmd = [str(c) for c in cmd]
    shown = ["<python>", "<seeded>"] + cmd[3:] if len(cmd) > 2 and cmd[1] == "-c" else cmd
    print("  $", " ".join(f'"{c}"' if " " in c else c for c in shown))
    if dry:
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== {datetime.datetime.now().isoformat()}\n")
        p = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env=env)
        for line in p.stdout:
            sys.stdout.write(line); lf.write(line)
        return p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--modes", nargs="+", default=MODES, choices=ALL_MODES)
    ap.add_argument("--epochs", type=int, default=50, help="50 = same as the existing A / C pre-training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--no-eval", action="store_true", help="skip the zero-shot evaluation at the end")
    ap.add_argument("--out-name", default="zeroshot_ablation2", help="evaluation output dir under loso_runs/ (round 1 lives in zeroshot_ablation)")
    ap.add_argument("--force", action="store_true", help="ignore ABLATION_DONE markers")
    ap.add_argument("--no-sound", action="store_true")
    ap.add_argument("--popup", action="store_true")
    ap.add_argument("--ntfy", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    configure_notify(sound=not a.no_sound and not a.dry_run, popup=a.popup and not a.dry_run,
                     ntfy=None if a.dry_run else a.ntfy)
    os.environ["LOSO_SEED"] = str(a.seed)
    script = PHYS / "pretrain_df2k_ablation.py"
    if not script.exists():
        sys.exit(f"{script} not found")
    for d in ("df2k_gray", "flir_gray"):
        if not (PHYS / d).exists():
            sys.exit(f"data directory missing: {PHYS / d}")

    t_all = time.time()
    failed = []
    tag = "df2k+flir" if a.seed == 42 else f"df2k+flir_s{a.seed}"     # seed 42 = the original ablation directories
    if a.seed == 42 and any(m in ("A", "C") for m in a.modes):
        sys.exit("modes A/C with seed 42 would overwrite the ORIGINAL paper pre-training; use --seed 1 / 2 for repeats")
    for model in a.models:                       # model-major order: partial results are already comparable
        for mode in a.modes:
            out_dir = PHYS / f"pretrained_{tag}_noise{mode}"
            marker = out_dir / f"ABLATION_DONE_{model}"
            label = f"{model}/{mode}/seed{a.seed}"
            if marker.exists() and not a.force:
                print(f"[skip] {label} (done)"); continue
            t0 = time.time()
            resume = (out_dir / f"checkpoint_{model}.pth").exists()
            cmd = seeded(a.python, script, "--in-memory", "--data", "df2k_gray", "flir_gray",
                         "--noise-mode", mode, "--epochs", a.epochs, "--model", model, "--tag", tag) + (["--resume"] if resume else [])
            print(f"\n{'='*78}\n PRE-TRAIN  {label}   -> {out_dir.name}  (epochs {a.epochs}{', resuming' if resume else ''})\n{'='*78}")
            logname = f"{mode}_{model}.log" if a.seed == 42 else f"{mode}_{model}_s{a.seed}.log"
            rc = run(cmd, PHYS, PHYS / "ablation_logs" / logname, a.dry_run)
            ok = rc == 0 and (a.dry_run or (out_dir / f"best_{model}.pth").exists())
            if ok and not a.dry_run:
                marker.write_text(datetime.datetime.now().isoformat())
            if not ok:
                failed.append(label)
            if not a.dry_run:
                notify("step" if ok else "error",
                       f"ablation {label} {'finished' if ok else 'FAILED'} ({(time.time()-t0)/60:.0f} min)")

    if not a.no_eval:
        noises = EVAL_BASE + [m for m in a.modes if m not in EVAL_BASE]
        noises = [n for n in noises if (PHYS / f"pretrained_df2k+flir_noise{n}").exists()]
        cmd = [a.python, PHYS / "eval_zeroshot.py", "--no-heavy", "--eval-frames", 20, "--noises", *noises,
               "--archs", *a.models, "--out", PHYS / "loso_runs" / a.out_name]
        if a.popup:
            cmd.insert(2, "--popup")
        print(f"\n{'='*78}\n ZERO-SHOT EVALUATION of the ablation ({', '.join(noises)}) on all scenes -> loso_runs/{a.out_name}\n{'='*78}")
        rc = run(cmd, PHYS, PHYS / "ablation_logs" / "eval_zeroshot_ablation.log", a.dry_run)
        if rc != 0:
            failed.append("eval_zeroshot")
    hours = (time.time() - t_all) / 3600
    if failed:
        print(f"FAILED: {failed}")
    if not a.dry_run:
        notify("error" if failed else "done",
               f"noise ablation finished in {hours:.2f} h" + (f" WITH FAILURES: {', '.join(failed[:4])}" if failed else ""))


if __name__ == "__main__":
    main()
