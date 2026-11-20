#!/usr/bin/env python3
r"""
prisma2020_flow_v4.py -- PRISMA 2020 flow diagram drawn ONLY from prisma_counts_v3.json (no hand-typed numbers).
Re-checks every arithmetic identity before drawing; aborts if any fails.
Output: systematic_review/prisma2020_flow_v4.png and .pdf
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
C = json.load(open(HERE / "prisma_counts_v3.json", encoding="utf-8"))
I, R, F = C["identification"], C["removed_before_screening"], C["fulltext_excluded"]

# ---- arithmetic checks (known-answer: every box must follow from the JSON) ----
chk = [
    ("databases sum", sum(v for k, v in I.items() if k != "total"), I["total"]),
    ("removed sum", sum(v for k, v in R.items() if k != "total"), R["total"]),
    ("screened", I["total"] - C["duplicates_removed"] - R["total"], C["records_screened_manually"]),
    ("eligible", C["records_screened_manually"] - C["excluded_title_abstract"], C["eligible"]),
    ("eligible split", C["included_on_title_abstract_without_fulltext"] + C["fulltext_sought"], C["eligible"]),
    ("assessed", C["fulltext_sought"] - C["not_retrieved"], C["fulltext_assessed"]),
    ("ft excl sum", sum(v for k, v in F.items() if k != "total"), F["total"]),
    ("ft included", C["fulltext_assessed"] - F["total"], C["included_after_fulltext"]),
    ("included", C["included_on_title_abstract_without_fulltext"] + C["included_after_fulltext"], C["included_total"]),
]
bad = [c for c in chk if c[1] != c[2]]
for name, got, want in chk:
    print(f"{'OK ' if got == want else 'BAD'} {name}: {got} vs {want}")
if bad:
    sys.exit("arithmetic check failed -- not drawing")

fmt = lambda n: f"{n:,}"
fig, ax = plt.subplots(figsize=(11, 13)); ax.set_xlim(0, 100); ax.set_ylim(-17, 130); ax.axis("off")

def box(x, y, w, h, text, fc="white", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec="black", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)

def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1))

for y, lab in ((112, "Identification"), (68, "Screening"), (12, "Included")):
    ax.text(1, y, lab, rotation=90, fontsize=11, weight="bold", va="center")

db = "\n".join(f"{k} (n = {fmt(v)})" for k, v in I.items() if k != "total")
box(6, 104, 40, 20, f"Records identified from databases\n(n = {fmt(I['total'])}):\n{db}")
box(54, 104, 42, 20,
    f"Records removed before screening:\n"
    f"Duplicates (n = {fmt(C['duplicates_removed'])})\n"
    f"Marked ineligible by automation tools\n"
    f"  title rule (n = {fmt(R['automation_title_rule'])}), abstract rule (n = {fmt(R['automation_abstract_rule'])})ᵃ\n"
    f"Removed on metadata: type/language (n = {fmt(R['metadata_type_language'])})\n"
    f"Records of type review set aside before screening\n(n = {fmt(R['reviews_to_background'])})ᵇ")
arrow(46, 114, 54, 114)

box(6, 84, 40, 10, f"Records screened (title/abstract)\n(n = {fmt(C['records_screened_manually'])})ᶜ")
box(54, 84, 42, 10, f"Records excluded\n(n = {fmt(C['excluded_title_abstract'])})")
arrow(26, 104, 26, 94); arrow(46, 89, 54, 89)

box(6, 66, 40, 10, f"Eligible after title/abstract\n(n = {fmt(C['eligible'])})")
arrow(26, 84, 26, 76)
box(54, 66, 42, 10, f"Included on title/abstract\n(full text not required)ᵈ\n(n = {fmt(C['included_on_title_abstract_without_fulltext'])})")
arrow(46, 71, 54, 71)

box(6, 48, 40, 10, f"Reports sought for retrieval\n(n = {fmt(C['fulltext_sought'])})")
box(54, 48, 42, 10, f"Reports not retrieved\n(n = {fmt(C['not_retrieved'])})")
arrow(26, 66, 26, 58); arrow(46, 53, 54, 53)

ex = "\n".join(f"{k.replace('_', ' ', 1).replace('_', ' ')} (n = {v})" for k, v in F.items() if k != "total")
box(6, 30, 40, 10, f"Reports assessed for eligibility\n(n = {fmt(C['fulltext_assessed'])})")
box(54, 26, 42, 18, f"Reports excluded (n = {F['total']}):\n{ex}", fs=8.5)
arrow(26, 48, 26, 40); arrow(46, 35, 54, 35)

box(6, 6, 40, 12, f"Studies included in the review\n(n = {fmt(C['included_total'])})\n"
    f"= {C['included_on_title_abstract_without_fulltext']} + {C['included_after_fulltext']} after full text\n"
    f"of which RGB/visible-guided subgroup n = {C['rgb_guided_subgroup']}", fc="#eeeeee")
arrow(26, 30, 26, 18)
ax.plot([96, 98.5, 98.5], [71, 71, 12], color="black", lw=1)
ax.annotate("", xy=(46, 12), xytext=(98.5, 12), arrowprops=dict(arrowstyle="->", lw=1))

foot = ("a Rule-based exclusion validated on random samples: title rule 1/250 relevant records missed "
        "(0.4 %, 95 % CI 0.01\u20132.2 %); abstract rule 1/100 (OpenAlex/arXiv rule exclusions; Scopus rule exclusions were not sampled).\n"
        "b Metadata type 'review'; removed automatically, not assessed for relevance. Separately, "
        f"{C['surveys_background']} surveys identified during screening and full-text assessment are used as background (different records).\n"
        "c Screening was AI-assisted with human verification (main search n = 370: 96.5 % agreement, \u03ba = 0.79; Scopus n = 54: 96.3 %, \u03ba = 0.90).\n"
        "d Full text was sought only for records undecidable from title/abstract and for studies discussed in detail.\n"
        "Charted shares are computed from titles and abstracts (152 title-only); full texts were not charted.")
import textwrap
foot = "\n".join(textwrap.fill(l, 125, subsequent_indent="   ") for l in foot.split("\n"))
ax.text(2, 3.5, foot, fontsize=7.5, va="top")
for ext in ("png", "pdf"):
    fig.savefig(HERE / f"prisma2020_flow_v4.{ext}", dpi=200, bbox_inches="tight")
print("written", HERE / "prisma2020_flow_v4.png")
