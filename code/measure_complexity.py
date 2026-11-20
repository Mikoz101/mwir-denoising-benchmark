#!/usr/bin/env python3
"""
measure_complexity.py  (reviewers R2.13, R3.12)
Params, MACs (thop), median latency (10 runs after 3 warm-ups) and peak GPU memory for EVERY evaluated model,
under one condition: a single 640x512 frame, batch 1, the same inference routine used for all results
(benchmark_modes_AC.run_dl_inference: pad to x8, full frame, crop back), no pre/post-processing timed.
  python measure_complexity.py
Output: complexity.json / complexity.csv + printed table (also GPU name, torch/CUDA versions, precision).
"""
import csv, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
PHYS = Path(__file__).resolve().parent
sys.path.insert(0, str(PHYS))


def main():
    import torch
    import benchmark_modes_AC as bm
    import eval_external as EX
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = np.random.RandomState(0).rand(512, 640).astype(np.float32)
    ents = []
    for pth in sorted((PHYS / "pretrained_df2k+flir_noiseA").glob("best_*.pth")):
        ents.append(dict(name=pth.stem[5:], arch=pth.stem[5:], path=pth))
    ns = SimpleNamespace(paper_models=True, heavy_zeroshot=False, resr_dir=str(PHYS.parent / "realesrgan"),
                         deal_dir=str(PHYS.parent / "DEAL"))
    for e in EX.paper_and_heavy_entries(ns):
        if e["method"].split("|")[0] in ("esrgan_rrdbnet", "esrgan_rrdbnet_small") or e["method"] in ("realesrgan|A|paperFT", "deal|A|paperFT"):
            ents.append(dict(name=e["method"].split("|")[0], arch=e["arch"], path=e["path"], arch_override=e.get("arch_override")))
    rows = []
    for e in ents:
        try:
            sd, meta = bm.load_checkpoint_flexible(e["path"], device)
            arch = e.get("arch_override") or meta.get("arch") or meta.get("model_name") or e["arch"]
            model, _ = bm.build_model_extended(arch, device)
            try:
                model.load_state_dict(sd, strict=True)
            except RuntimeError:
                model.load_state_dict(sd, strict=False)
            model.eval()
            d = dict(model=e["name"], params=int(sum(p.numel() for p in model.parameters())))
            ch = 3 if bm._model_expects_3ch(model) else 1
            try:
                from thop import profile
                macs, _ = profile(model, inputs=(torch.randn(1, ch, 512, 640).to(device),), verbose=False)
                d["gmacs"] = float(macs) / 1e9
            except Exception as ex:
                d["gmacs"] = float("nan"); d["macs_error"] = str(ex)[:80]
            with torch.no_grad():
                if device.type == "cuda":
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                for _ in range(3):
                    bm.run_dl_inference(model, frame, device)
                ts = []
                for _ in range(10):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter(); bm.run_dl_inference(model, frame, device)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000)
            d["latency_ms"] = float(np.median(ts)); d["fps"] = 1000.0 / d["latency_ms"]
            d["peak_mem_mb"] = float(torch.cuda.max_memory_allocated() / 2 ** 20) if device.type == "cuda" else float("nan")
            d["dtype"] = str(next(model.parameters()).dtype)
            rows.append(d); print(f"  {d['model']:<22} {d['params']:>10,d} params  {d['gmacs']:>8.1f} GMACs  {d['latency_ms']:>8.1f} ms  {d['peak_mem_mb']:>7.0f} MB")
            del model
        except Exception as ex:
            print(f"  {e['name']} FAILED: {str(ex)[:100]}")
    info = dict(gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", torch=torch.__version__,
                cuda=torch.version.cuda, frame="640x512, batch 1")
    json.dump(dict(info=info, rows=rows), open(PHYS / "complexity.json", "w"), indent=1)
    with open(PHYS / "complexity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "params", "gmacs", "latency_ms", "fps", "peak_mem_mb", "dtype", "macs_error"]); w.writeheader(); w.writerows(rows)
    print(info)


if __name__ == "__main__":
    main()
