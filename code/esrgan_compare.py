"""esrgan_compare.py -- aligned ESRGAN (Michael 14/11) vs the paper ESRGAN and vs the same generator trained without
a discriminator (RRDBNet L1 / VGG), in both input pipelines. Same tests as paired_tests.py (post-hoc family).
-> loso_runs/external/esrgan_compare.txt"""
import json, glob
from pathlib import Path
import numpy as np
import paired_tests as PT
L = []; R = {}
for pipe, M in (("median3", PT.PHYS / "loso_runs" / "external" / "models"), ("BPR5", PT.PHYS / "loso_runs" / "external_bpr5" / "models")):
    PT.M = M; PT.IDN = json.load(open(next(iter(glob.glob(str(M / "*identity*.json"))))))["per_pair"]
    L.append(f"\n##### pipeline {pipe}")
    for a in ("rrdbnet", "rrdbnet_small"):
        for k in (f"esrgan_{a}__P__paperGAN", f"esrgan_{a}__A__aligned", f"esrgan_{a}__C__aligned", f"{a}__A__paperL1", f"{a}__A__paperVGG", f"{a}__C__paperL1", f"{a}__C__paperVGG"):
            g = PT.gap(k); L.append(f"  {k:<34} {'missing' if g is None else f'{g.mean():+.3f}  ({(g > 0).sum()}/84 > input)'}")
    rows = []
    for a in ("rrdbnet", "rrdbnet_small"):
        g = lambda k: PT.gap(k)
        rows.append((f"{a}: aligned C - paper ESRGAN (C)", None if g(f"esrgan_{a}__C__aligned") is None else g(f"esrgan_{a}__C__aligned") - g(f"esrgan_{a}__P__paperGAN")))
        for m in "AC":
            for loss in ("paperL1", "paperVGG"):
                x, y = g(f"esrgan_{a}__{m}__aligned"), g(f"{a}__{m}__{loss}")
                rows.append((f"{a} {m}: ESRGAN aligned - {loss} (same generator)", None if x is None or y is None else x - y))
    PT.family(f"[{pipe}] ESRGAN aligned vs paper ESRGAN and vs no-discriminator twin [post hoc]", rows, L, R)
txt = "\n".join(L); (PT.PHYS / "loso_runs" / "external" / "esrgan_compare.txt").write_text(txt, encoding="utf-8"); print(txt)
