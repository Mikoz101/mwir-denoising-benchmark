#!/usr/bin/env python3
"""
sr_harvest_supp2.py -- SUPPLEMENTARY search B (protocol amendment 2).
DEAL (CVPR 2025) was still missed by supplementary search A: its abstract says "restore"/"degraded"/"degradations",
none of which is in the TASK block. Same IR block, broadened TASK block, method block = original OR broadened,
and (OpenAlex) NOT the original TASK block, so only NEW records are returned.
Writes supp2/openalex_records.jsonl, supp2/arxiv_records.jsonl, supp2/search_log.json
Run:  python sr_harvest_supp2.py
"""
import json, datetime
from pathlib import Path
import sr_harvest as h

OLD_TASK = list(h.TASK)
NEW_TASK = ['restore', 'restored', 'restoring', 'degradation', 'degradations', 'degraded', '"image quality"',
            '"high-quality"', 'denoise', 'denoised', 'denoiser', '"noise suppression"', '"super-resolve"',
            '"super-resolved"', 'upsampling', 'deblur', 'dehazing', 'stripe', 'striping', 'nonuniformity',
            '"non-uniformity"', '"fixed-pattern"', 'artifacts', '"detail enhancement"', '"contrast enhancement"']
METH = list(h.METH) + ['network', 'networks', 'adversarial', '"learning-based"', '"self-supervised"', 'unsupervised',
                       '"data-driven"', 'learned', 'Mamba', '"state space"', '"machine learning"']
h.OUT = Path(__file__).resolve().parent / "supp2"
h.OUT.mkdir(exist_ok=True)
h.BOOL = ("(" + " OR ".join(h.IR) + ") AND (" + " OR ".join(NEW_TASK) + ") AND (" + " OR ".join(METH) +
          ") NOT (" + " OR ".join(OLD_TASK) + ")")
h.TASK, h.METH = NEW_TASK, METH   # arXiv: no NOT clause; overlap removed at de-duplication

if __name__ == "__main__":
    log = dict(search_date=datetime.datetime.now().isoformat(timespec="seconds"), date_window=[h.DATE_FROM, h.DATE_TO],
               purpose="supplementary search B, protocol amendment 2", boolean_query=h.BOOL, results=[])
    for fn in (h.openalex, h.arxiv):
        try:
            log["results"].append(fn())
        except Exception as e:
            log["results"].append(dict(database=fn.__name__, error=str(e))); print("FAILED", fn.__name__, e)
        json.dump(log, open(h.OUT / "search_log.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(log, indent=1, ensure_ascii=False)[:1500])
