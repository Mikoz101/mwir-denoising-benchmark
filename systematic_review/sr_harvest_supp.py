#!/usr/bin/env python3
"""
sr_harvest_supp.py -- SUPPLEMENTARY search (protocol amendment 2).
Reason: known-item check against the manuscript's own reference list showed that in-scope DL papers whose
abstracts say only "network"/"adversarial learning" (e.g. DEAL, CVPR 2025; Real-infraredSR, Opt. Express 2023)
were missed by the original method block. Same IR and TASK blocks, broadened METHOD block, and (OpenAlex) NOT the
original method block, so only NEW records are returned.
Writes supp/openalex_records.jsonl, supp/arxiv_records.jsonl, supp/search_log.json
Run:  python sr_harvest_supp.py
"""
import json, datetime
from pathlib import Path
import sr_harvest as h

OLD_METH = list(h.METH)
NEW_METH = ['network', 'networks', 'adversarial', '"learning-based"', '"self-supervised"', 'unsupervised',
            '"data-driven"', 'learned', 'Mamba', '"state space"', '"machine learning"']
h.OUT = Path(__file__).resolve().parent / "supp"
h.OUT.mkdir(exist_ok=True)
h.BOOL = ("(" + " OR ".join(h.IR) + ") AND (" + " OR ".join(h.TASK) + ") AND (" + " OR ".join(NEW_METH) +
          ") NOT (" + " OR ".join(OLD_METH) + ")")
h.METH = NEW_METH          # arXiv: no NOT clause; overlap is removed at de-duplication

if __name__ == "__main__":
    log = dict(search_date=datetime.datetime.now().isoformat(timespec="seconds"), date_window=[h.DATE_FROM, h.DATE_TO],
               purpose="supplementary search, protocol amendment 2", boolean_query=h.BOOL, results=[])
    for fn in (h.openalex, h.arxiv):
        try:
            log["results"].append(fn())
        except Exception as e:
            log["results"].append(dict(database=fn.__name__, error=str(e))); print("FAILED", fn.__name__, e)
        json.dump(log, open(h.OUT / "search_log.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(log, indent=1, ensure_ascii=False)[:1500])
