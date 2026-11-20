# MWIR denoising benchmark

Code and review data for the article

> M. Zadok, Z. Zalevsky, and B. Milgrom, "Infrared Image Denoising and Enhancement with Deep Learning: A Survey with a Controlled MWIR Benchmark," *IEEE Access* (under review, manuscript Access-2026-46707).

The repository contains:

- **`code/`**: everything needed to pre-train, fine-tune and evaluate the 16 networks, the adversarial and diffusion models and the classical filters of the benchmark, and to recompute every statistic and figure of Sections V–VII.
- **`systematic_review/`**: the protocol, the exact search strings and search log, the screening and charting scripts, the eligibility decisions, the list of the 600 included studies with their charted fields, and the script that draws the PRISMA 2020 flow diagram (Fig. 1).
  The raw exports of the manually searched databases (IEEE Xplore, Scopus) are not redistributed because of the databases' terms of use; the included records are identified by DOI or Scopus EID in `included_charted_600.csv`.
- **`results/`**: the output files behind the numbers printed in the article (main table, statistical families, complexity measurements).

## Data

The MWIR recordings (SCD Blackbird 640 xBn camera, 150 K / 180 K pairs) are proprietary and **are not distributed**. The scripts expect them as `.bin` frame stacks and read the pair list from a JSON file; they will run on any paired data in the same format.

Pre-training uses public data only: natural images and the FLIR ADAS thermal dataset, converted to greyscale. Download them from their providers and pass the folders to the pre-training script.

## Pipeline

All scripts print their options with `--help`.

| Step | Script | Article |
|---|---|---|
| Pre-training on synthetic noise (modes A and C, 16 networks) | `code/pretrain_df2k_optimized_full.py` | V-A |
| Fine-tuning on the five paired MWIR sequences | `code/finetune_ir.py` | V-A |
| Faithful re-implementations (FFDNet-F, Restormer-F, HetSRWGAN-F, NAFNet-F) | `code/faithful_models.py`, `code/nafnet_faithful.py` | III, V-B |
| Real-ESRGAN pre-training and fine-tuning | `code/pretrain_realesrgan_modes_fixed.py` | V-A |
| Small diffusion model (ResShift-S) and its regression twin | `code/train_diffusion_ir.py` | V-B, VII |
| Classical baselines with calibrated parameters | `code/classical_baselines_sweep.py` | V-B |
| Evaluation on the external pairs (registration-aware PSNR) | `code/eval_external.py`, `code/eval_gen_external.py` | IV-A, V-C |
| Main table and statistical families (cluster sign-flip test, Holm) | `code/main_table_stats.py` | VI-A to VI-C |
| Additional statistics (size correlation, raw PSNR, BPR5 front end, BM3D family) | `code/main_table_extra.py` | V-A, VI-A, VI-C, VIII |
| Paired tests of the post hoc families | `code/paired_tests.py` | VI, VII |
| Spurious-structure proxy and its controls | `code/radiometric_fidelity.py`, `code/hallucination_audit.py`, `code/spurious_recall.py` | VII |
| Reference and noise diagnostics | `code/reference_diagnostics.py`, `code/reviewer_data_analyses.py` | V-A, V-C |
| Complexity (parameters, GMACs, latency, memory) | `code/measure_complexity.py` | VI-E, Table III |
| Figures 19–21 | `code/make_final_visual.py`, `code/make_data_figs.py` | VI |

The statistics scripts expect the per-pair evaluation files under `code/loso_runs/external/` (created by `eval_external.py`).

## Evaluation metric

The primary metric is an aligned PSNR: a sub-pixel translation is estimated per pair by phase correlation, a gain and offset are fitted per processed frame and method, each image is mapped to its 0.5–99.5% percentile range, and a 16-pixel border is excluded. Gains are reported relative to the identity (the input after the common 3×3 median front end). Inference uses scene clusters as the independent unit (cluster sign-flip test, 20,000 flips, seed 0), with Holm correction within each pre-specified family. Details are in Sections IV-A and V of the article.

## Environment

Python 3.10, PyTorch 2.5.1, CUDA 11.8; see `requirements.txt`. All timings in the article were measured on an RTX 4050 Laptop GPU (6 GB) with a 640×512 frame, batch 1, FP32.

## Licence

MIT (see `LICENSE`). Code derived from other projects keeps the terms listed in `THIRD_PARTY.md`.
