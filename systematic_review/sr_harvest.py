#!/usr/bin/env python3
"""
sr_harvest.py -- reproducible literature search for the survey (reviewer R3.1, PRISMA 2020 / PRISMA-ScR).
Queries two open, scriptable databases with the SAME three-block Boolean query and logs everything:
  * OpenAlex (indexes Crossref: IEEE, Elsevier, Springer, MDPI, SPIE, ... journals and conference papers)
  * arXiv  (preprints)
Writes  openalex_records.jsonl, arxiv_records.jsonl, search_log.json  (exact query strings, date, hit counts).
No API key needed.  Run:   python sr_harvest.py          (about 5-20 minutes; resumable is not needed)
"""
import json, time, datetime, urllib.parse, urllib.request, urllib.error, xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATE_FROM, DATE_TO = "2016-01-01", datetime.date.today().isoformat()

IR = ['"infrared image"', '"infrared images"', '"infrared imaging"', '"infrared imagery"', '"thermal image"',
      '"thermal images"', '"thermal imaging"', '"thermal imagery"', '"thermal infrared"', 'MWIR', 'LWIR',
      '"mid-wave infrared"', '"midwave infrared"', '"long-wave infrared"', '"longwave infrared"']
TASK = ['denoising', '"noise removal"', '"noise reduction"', '"super-resolution"', '"super resolution"', 'enhancement',
        'restoration', '"non-uniformity correction"', '"nonuniformity correction"', 'destriping', '"stripe noise"',
        '"fixed pattern noise"', 'deblurring']
METH = ['"deep learning"', '"neural network"', 'convolutional', 'CNN', 'GAN', '"generative adversarial"',
        'transformer', 'diffusion']
BOOL = "(" + " OR ".join(IR) + ") AND (" + " OR ".join(TASK) + ") AND (" + " OR ".join(METH) + ")"


def get(url, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "survey-systematic-search/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            body = e.read()[:400].decode("utf-8", "replace")
            print(f"   HTTP {e.code}: {body}")
            if e.code in (400, 401, 403, 404):
                raise
            time.sleep(3 * (k + 1))
        except Exception as e:
            print(f"   retry {k + 1}: {e}"); time.sleep(3 * (k + 1))
    raise RuntimeError(url)


def abstract(inv):
    if not inv:
        return ""
    pos = [(p, w) for w, ps in inv.items() for p in ps]
    return " ".join(w for _, w in sorted(pos))


def openalex():
    """Basic page paging (no key needed up to 10,000 results); set env OPENALEX_API_KEY to use a key if required."""
    import os
    flt = f"title_and_abstract.search:{BOOL},from_publication_date:{DATE_FROM},to_publication_date:{DATE_TO}"
    sel = "id,doi,display_name,publication_year,publication_date,type,primary_location,authorships,abstract_inverted_index,cited_by_count,language"
    key = os.environ.get("OPENALEX_API_KEY")
    page, total, recs = 1, None, []
    while True:
        params = {"filter": flt, "per-page": 200, "page": page, "select": sel, "sort": "publication_date:asc"}
        if key:
            params["api_key"] = key
        d = json.loads(get("https://api.openalex.org/works?" + urllib.parse.urlencode(params)))
        total = d["meta"]["count"]
        for w in d["results"]:
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
            au = w.get("authorships") or []
            recs.append(dict(db="openalex", id=w["id"], doi=w.get("doi"), title=w.get("display_name"),
                             year=w.get("publication_year"), date=w.get("publication_date"), type=w.get("type"),
                             venue=src, first_author=(au[0]["author"]["display_name"] if au else None),
                             n_authors=len(au), cited_by=w.get("cited_by_count"), language=w.get("language"),
                             abstract=abstract(w.get("abstract_inverted_index"))))
        print(f"  OpenAlex {len(recs)}/{total}")
        if not d["results"] or len(recs) >= total or page * 200 >= 10000:
            break
        page += 1
        time.sleep(0.3)
    if total and total > 10000:
        print("  WARNING: more than 10,000 hits; only the first 10,000 retrieved (set OPENALEX_API_KEY and use cursor paging)")
    with open(OUT / "openalex_records.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dict(database="OpenAlex (api.openalex.org)", field="title_and_abstract", filter=flt, hits=total, retrieved=len(recs))


def arxiv():
    q = lambda terms: "(" + " OR ".join("abs:" + t for t in terms) + ")"
    sq = f"{q(IR)} AND {q(TASK)} AND {q(METH)} AND submittedDate:[{DATE_FROM.replace('-', '')}0000 TO {DATE_TO.replace('-', '')}2359]"
    ns = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
    start, recs, total = 0, [], None
    while True:
        url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": sq, "start": start, "max_results": 200, "sortBy": "submittedDate", "sortOrder": "ascending"})
        root = ET.fromstring(get(url))
        total = int(root.find("o:totalResults", ns).text)
        ents = root.findall("a:entry", ns)
        for e in ents:
            t = lambda k: (e.find(f"a:{k}", ns).text or "").strip() if e.find(f"a:{k}", ns) is not None else ""
            au = e.findall("a:author", ns)
            recs.append(dict(db="arxiv", id=t("id"), doi=None, title=" ".join(t("title").split()), year=int(t("published")[:4]),
                             date=t("published")[:10], type="preprint", venue="arXiv",
                             first_author=(au[0].find("a:name", ns).text if au else None), n_authors=len(au),
                             cited_by=None, language="en", abstract=" ".join(t("summary").split())))
        start += len(ents); print(f"  arXiv {start}/{total}")
        if not ents or start >= total:
            break
        time.sleep(3.1)                       # arXiv API etiquette
    with open(OUT / "arxiv_records.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return dict(database="arXiv (export.arxiv.org/api)", field="abstract (abs:)", query=sq, hits=total, retrieved=len(recs))


if __name__ == "__main__":
    log = dict(search_date=datetime.datetime.now().isoformat(timespec="seconds"), date_window=[DATE_FROM, DATE_TO],
               boolean_query=BOOL, results=[])
    for fn in (openalex, arxiv):
        try:
            log["results"].append(fn())
        except Exception as e:
            log["results"].append(dict(database=fn.__name__, error=str(e)))
            print("FAILED", fn.__name__, e)
        json.dump(log, open(OUT / "search_log.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(log, indent=1, ensure_ascii=False)[:2000])
