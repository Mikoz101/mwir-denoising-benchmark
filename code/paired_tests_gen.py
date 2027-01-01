"""paired_tests_gen.py -- internal review 2340 M4(b,d) and M8(b): paired tests that had no source file.
Same cluster sign-flip test, inverted CI and Holm as paired_tests.py (imported). Diffusion outputs are scored on the
same single frame per pair as eval_gen_external (identity = loso_runs/external_gen/models/identity.json).
Families (all POST-HOC, defined after the results were seen; stated as such in the paper):
  G1 diffusion diagnostics (aligned PSNR gap)    G2 spurious-structure proxy (sp_flow ppm, radiometric/audit.json)
  G3 Real-ESRGAN: effect of fine-tuning on five pairs (external/models, 4-frame protocol)
-> loso_runs/external/paired_tests_gen.{txt,json}"""
import json
from pathlib import Path
import numpy as np
import paired_tests as PT
PHYS = PT.PHYS; MG = PHYS / "loso_runs" / "external_gen" / "models"
IDG = json.load(open(MG / "identity.json"))["per_pair"]
assert all(n in IDG for n in PT.NAMES), "gen identity lacks some pairs"

def gg(key):
    f = MG / f"{key}.json"
    if not f.exists(): print("missing", key); return None
    pp = json.load(open(f))["per_pair"]; return np.array([pp[n]["psnr_al"] - IDG[n]["psnr_al"] for n in PT.NAMES])

def diff(a, b):
    x, y = gg(a), gg(b); return None if x is None or y is None else x - y

def main():
    L = ["PAIRED TESTS, post-hoc families (internal review 2340). Same test as paired_tests.py."]; R = {}
    rows = [("A c5 FT: one-step - stochastic", diff("diffirS_A_c5_finetune_onestep", "diffirS_A_c5_finetune")),
            ("C c5 FT: one-step - stochastic", diff("diffirS_C_c5_finetune_onestep", "diffirS_C_c5_finetune")),
            ("A FT (IKEA): deterministic - stochastic", diff("diffirS_A_finetune_det", "diffirS_A_finetune")),
            ("A FT (IKEA): one-step - stochastic", diff("diffirS_A_finetune_onestep", "diffirS_A_finetune")),
            ("C FT (IKEA): one-step - stochastic", diff("diffirS_C_finetune_onestep", "diffirS_C_finetune")),
            ("A stochastic: c5 - IKEA", diff("diffirS_A_c5_finetune", "diffirS_A_finetune")),
            ("C stochastic: c5 - IKEA", diff("diffirS_C_c5_finetune", "diffirS_C_finetune")),
            ("A c5 stochastic: mean target - single frame", diff("diffirS_A_meanT_c5_finetune", "diffirS_A_c5_finetune")),
            ("C c5 stochastic: mean target - single frame", diff("diffirS_C_meanT_c5_finetune", "diffirS_C_c5_finetune")),
            ("A c5 one-step: mean target - single frame", diff("diffirS_A_meanT_c5_finetune_onestep", "diffirS_A_c5_finetune_onestep")),
            ("C c5 one-step: mean target - single frame", diff("diffirS_C_meanT_c5_finetune_onestep", "diffirS_C_c5_finetune_onestep")),
            ("regression twin: FT - pretrain", diff("diffirS_A_reg_c5_finetune_reg", "diffirS_A_reg_c5_pretrain_reg")),
            ("A pretrain one-step - twin pretrain", diff("diffirS_A_pretrain_onestep", "diffirS_A_reg_c5_pretrain_reg")),
            ("C regression twin: FT - pretrain", diff("diffirS_C_reg_c5_finetune_reg", "diffirS_C_reg_c5_pretrain_reg")),
            ("C pretrain one-step - twin pretrain", diff("diffirS_C_pretrain_onestep", "diffirS_C_reg_c5_pretrain_reg")),
            ("C c5 FT one-step - twin FT", diff("diffirS_C_c5_finetune_onestep", "diffirS_C_reg_c5_finetune_reg")),
            ("A c5 FT one-step - twin FT", diff("diffirS_A_c5_finetune_onestep", "diffirS_A_reg_c5_finetune_reg")),
            ("HetSRWGAN A L1 - DiffIR-S A pretrain one-step", diff("hetsrwgan_A_paperL1", "diffirS_A_pretrain_onestep")),
            ("HetSRWGAN A L1 - DiffIR-S A c5 FT one-step", diff("hetsrwgan_A_paperL1", "diffirS_A_c5_finetune_onestep")),
            ("DifIISR A: c5 - IKEA", diff("difiisr_x1_ft_A_c5", "difiisr_x1_ft_A")),
            ("DifIISR C: c5 - IKEA", diff("difiisr_x1_ft_C_c5", "difiisr_x1_ft_C"))]
    PT.family("G1 Diffusion diagnostics, aligned PSNR (dB), single-frame protocol [post hoc]", rows, L, R)
    # G2: spurious-structure proxy, per pair (lower bound; positive values = more spurious structure)
    au = json.load(open(PHYS / "loso_runs" / "radiometric" / "audit.json"))
    lab = lambda pre: next((k for k in au if k.startswith(pre)), None)
    def sp(pre):
        k = lab(pre); return None if k is None else np.array([au[k][n]["sp_flow"] for n in PT.NAMES]) if all(n in au[k] for n in PT.NAMES) else None
    tw = sp("DiffIR-S A regression twin FT"); twc = sp("DiffIR-S C regression twin FT")
    rows = [(f"{a} - twin A (sp_flow ppm)", None if tw is None or sp(a) is None else sp(a) - tw)
            for a in ["DiffIR-S A FT [", "DiffIR-S A FT 1-step"]]
    rows += [(f"{a} - twin C (sp_flow ppm)", None if twc is None or sp(a) is None else sp(a) - twc)
             for a in ["DiffIR-S C FT [", "DiffIR-S C FT 1-step"]]
    rows.append(("twin - HetSRWGAN-G A L1 (sp_flow ppm)", None if tw is None or sp("HetSRWGAN-G A L1") is None else tw - sp("HetSRWGAN-G A L1")))
    PT.family("G2 Spurious-structure proxy vs regression twin, modes A and C [post hoc]", rows, L, R)
    # G3: Real-ESRGAN fine-tuning effect (4-frame protocol, external/models)
    rows = [(f"Real-ESRGAN {m}: clean5 - zero-shot", None if PT.gap(f"realesrgan__{m}__clean5") is None or PT.gap(f"realesrgan__{m}__zeroshot") is None
             else PT.gap(f"realesrgan__{m}__clean5") - PT.gap(f"realesrgan__{m}__zeroshot")) for m in "AC"]
    PT.family("G3 Real-ESRGAN: effect of fine-tuning on the five clean pairs [post hoc]", rows, L, R)
    (PHYS / "loso_runs" / "external" / "paired_tests_gen.txt").write_text("\n".join(L), encoding="utf-8")
    json.dump(R, open(PHYS / "loso_runs" / "external" / "paired_tests_gen.json", "w"), indent=1); print("\n".join(L))

if __name__ == "__main__":
    main()
