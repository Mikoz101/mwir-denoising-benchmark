# Third-party code and models

Several networks in `code/` are re-implementations written to follow the official code of the published methods line by line, adapted to one input channel and ×1 scale. The original projects and their licences:

| Method | Original code | Licence | Used in |
|---|---|---|---|
| NAFNet | github.com/megvii-research/NAFNet | MIT | `code/nafnet_faithful.py` |
| FFDNet | github.com/cszn/KAIR (`models/network_ffdnet.py`) | MIT | `code/faithful_models.py` (FFDNetF) |
| Restormer | github.com/swz30/Restormer | MIT | `code/faithful_models.py` (RestormerF) |
| SwinIR | github.com/JingyunLiang/SwinIR, imported from BasicSR (github.com/XPixelGroup/BasicSR) | Apache-2.0 | `code/benchmark_all.py` (imported, not copied) |
| HetConv | Singh et al., CVPR 2019 (paper) | — | `code/faithful_models.py` (HetSRWGAN-F) |
| Real-ESRGAN | github.com/xinntao/Real-ESRGAN | BSD-3-Clause | `code/pretrain_realesrgan_modes_fixed.py` (own adaptation) |
| ResShift | github.com/zsyOAOA/ResShift | S-Lab License 1.0 (non-commercial) | `code/train_diffusion_ir.py`: the residual-shifting formulation only, implemented from the paper; no ResShift code is copied |

**DEAL** (github.com/LiuZhu-CV/DEAL) has no licence file in its repository, so its code is not redistributed here. The DEAL adaptation used in the paper (`model_ne_fixed.py`, `deal_faithful.py`) is not included; `code/benchmark_modes_AC.py` falls back to an inline description of the architecture when those files are absent. DEAL is reported as a post hoc model (Section VI-C) and is not in Table III.

**DiffBIR** and **DifIISR** were run from their official repositories and released weights, which are not included here. `code/difiisr_x1_train.py` is our ×1 fine-tuning script for DifIISR; it imports the sampler and configuration of the official DifIISR repository, which must be installed separately.

If you use these re-implementations, please also cite the original papers (see the reference list of the article).
