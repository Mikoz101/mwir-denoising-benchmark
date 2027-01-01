# MWIR denoising benchmark

Code and review data for the article

> M. Zadok, Z. Zalevsky, and B. Milgrom, "Infrared Image Denoising and Enhancement with Deep Learning: A Survey with a Controlled MWIR Benchmark," *IEEE Access* (under review, manuscript Access-2026-64155).

The repository contains:

- **`code/`**: everything needed to pre-train, fine-tune and evaluate the 16 networks, the adversarial and diffusion models and the classical filters of the benchmark, and to recompute every statistic and figure of Sections V–VII.
- **`systematic_review/`**: the protocol, the exact search strings and search log, the screening and charting scripts, the eligibility decisions, the list of the 600 included studies with their charted fields, and the script that draws the PRISMA 2020 flow diagram (Fig. 1).
  Search strings and hit counts for all four sources are in `search_log.json` (OpenAlex and arXiv, main query), `supp/` and `supp2/search_log.json` (the two broadened queries; together with the main query they give the 6,500 OpenAlex and 531 arXiv records of Section II-G) and `supp3/ieee_search_log.json`, `supp3/scopus_search_log.json` (IEEE Xplore and Scopus; the full strings are written out in `supp3/search_strings_ieee_scopus.md`). The decisions on the records new in IEEE Xplore and Scopus are in `supp3/*_screened.tsv` and `supp3/fulltext_stage2.tsv`.
  The complete term lists of the rule-based exclusions, as they were run for each search, are in `sr_rules.py`; `sr_screen.py` holds the title rule of the supplementary searches and of Scopus.
  The verification of the AI-assisted screening is in `verification_screening_decisions.csv` (372 records: first-author and AI-assisted decision; the 4 records whose AI-assisted decision was "full text" are not counted, which gives 96.5% agreement and Cohen's kappa 0.79 over 368 records). The manual re-coding of task-based evaluation is in `supp3/task_eval_manual.json`. The charting check (40 studies) is in `charting_check_first_author.csv`, `charting_check_rule_coding.json` and `charting_check_RESULT.txt`. The 54-record check of the Scopus screening was done on the Scopus web pages; its result and both disagreements are recorded in `protocol.md` (Amendment 3).
  Abstracts and the raw exports of IEEE Xplore and Scopus are not redistributed because of the databases' terms of use; records are identified by title, DOI or Scopus EID.
- **`results/`**: the output files behind the numbers printed in the article: main table and statistical families, post hoc families (adversarial, diffusion, ESRGAN contrasts), zero-shot and noise-mode comparisons, seed study, spurious-structure audit, sensor-noise decomposition, LWIR task-based test and complexity measurements. `results/round2_analysis/` holds the sensitivity analyses of the revised article: pair and scene-cluster weighting and SSIM (Table VI), the spurious-structure proxy at different thresholds (Table VII), camera shift, clipping and hot spots (Section IV-A).
- **`code/loso_runs.zip`** (unpack it inside `code/`, so that the folder `code/loso_runs/` appears): the per-pair evaluation values of every evaluated model (PSNR, SSIM and the other per-pair metrics; no image data), the pair list without file paths, and the exploratory leave-one-sequence-out evaluations. With these files the statistics scripts `main_table_stats.py`, `main_table_extra.py`, `paired_tests.py`, `paired_tests_gen.py` and `esrgan_compare.py` run without the recordings and reproduce the corresponding files in `results/` (checked on a clean copy of this repository).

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
| Diffusion post hoc family | `code/paired_tests_gen.py` | VII |
| ESRGAN vs RRDBNet contrasts | `code/esrgan_compare.py` | VI-C |
| ESRGAN pre-training and fine-tuning (RRDB generator with discriminator) | `code/pretrain_esrgan_modes.py`, `code/finetune_esrgan_aligned.py` | V-A, VI-C |
| DifIISR ×1 fine-tuning (needs the official DifIISR repository) | `code/difiisr_x1_train.py` | V-B, VII |
| Noise-mode comparison before fine-tuning | `code/run_noise_ablation.py` | VI-B |
| Leave-one-sequence-out exploration behind the exclusion of the IKEA sequence | `code/run_loso.py`, `code/summarize_loso.py` | V-A |
| Sensor-noise decomposition and claim controls | `code/noise_decomp_validation.py`, `code/noise_decomp_median.py`, `code/claim_controls.py`, `code/task_proxy.py` | V-A, X |
| LWIR task-based test (FLIR ADAS, YOLOv8n) | `code/det_eval_flir.py` | VI-G |
| Spurious-structure proxy and its controls | `code/radiometric_fidelity.py`, `code/hallucination_audit.py`, `code/spurious_recall.py` | VII |
| Reference and noise diagnostics | `code/reference_diagnostics.py`, `code/reviewer_data_analyses.py` | V-A, V-C |
| Complexity (parameters, GMACs, latency, memory) | `code/measure_complexity.py` | VI-E, Table V |
| Figures 20–21 (from the per-pair files) | `code/make_data_figs.py` | VI |
| Figure 19 (needs the proprietary recordings) | `code/make_final_visual.py` | VI |

The statistics scripts read the per-pair evaluation files in `code/loso_runs/external/` (written by `eval_external.py`). `main_table_stats.py` run on these files reproduces `results/main_table_values.json` exactly.

## Evaluation metric

The primary metric is an aligned PSNR: a sub-pixel translation is estimated per pair by phase correlation, a gain and offset are fitted per processed frame and method, each image is mapped to its 0.5–99.5% percentile range, and a 16-pixel border is excluded. Gains are reported relative to the identity (the input after the common 3×3 median front end). Inference uses scene clusters as the independent unit (cluster sign-flip test, 20,000 flips, seed 0), with Holm correction within each pre-specified family. Details are in Sections IV-A and V of the article.

## Environment

Python 3.10, PyTorch 2.5.1, CUDA 11.8; see `requirements.txt`. All timings in the article were measured on an RTX 4050 Laptop GPU (6 GB) with a 640×512 frame, batch 1, FP32.

## Licence

MIT (see `LICENSE`). Code derived from other projects keeps the terms listed in `THIRD_PARTY.md`.
