"""sr_rules.py -- the complete term lists of the rule-based exclusions of the systematic review, as they were run.

Main search (OpenAlex + arXiv, 5 Nov 2026):          title rule  MAIN_TASK / MAIN_EXCL
Supplementary searches A and B (5 Nov 2026):         title rule  TASK / EXCL (= sr_screen.py), then abstract rule ABS_TASK
Scopus (11 Nov 2026):                                title rule  TASK / EXCL, then abstract rule with TASK on title + abstract
Title rule:    excluded if the title matches EXCL and does not match TASK.
Abstract rule: excluded if neither title nor abstract matches the task list (records without abstract were screened manually;
               for Scopus the rule was applied to the title and whatever abstract text was present).
Usage: python sr_rules.py <folder with stage0_dedup.json, stage1_groups.json, supp_all.json>   -> compares with the stored groups.
"""
import json, re, sys, collections
from pathlib import Path
I = re.I
MAIN_TASK = re.compile(r'denois|noise (removal|reduction|suppress)|super[- ]?resolution|\bsr\b|enhanc|restor|non[- ]?uniformity|\bnuc\b|stripe|destrip|deblur|fixed[- ]pattern|\bfpn\b|upsampl|upscal|dehaz|detail|contrast', I)
MAIN_EXCL = re.compile(r'fusion|\bfus(e|ed|ing)\b|detect|segment|track|recogni|classif|locali[sz]|counting|re-?identification|saliency|colori[sz]|translation|visible[- ]to|rgb-?t\b|spectroscop|hyperspectral|astronom|\bstar\b|galax|near[- ]infrared|\bnir\b|ftir|raman|crowd|pose|depth estimation|odometry|slam\b|registration|fault diagnos|defect|inspection', I)
TASK = re.compile(r"super[- ]?resol|\bSR\b|enhanc|denois|noise (removal|reduction|suppression)|restor|deblur|non-?uniformity|\bNUC\b|destrip|stripe|fixed[- ]pattern|\bFPN\b|detail|contrast|dehaz|upsampl|high[- ]resolution|resolution (improvement|enhancement)|degrad|quality improvement|equaliz|sharpen|reconstruct|deturbul|turbulence|blind|low[- ]light|artifact|ghost|high[- ]quality|\bprior\b", I)
EXCL = re.compile(r"detect|\bfusion|\bfusing|\bfuse\b|recogni|segment|classif|tracking|tracker|defect|inspection|translation|hyperspectral|near[- ]infrared|\bNIR\b|SWIR|short[- ]wave|rgb-?t\b|colori[sz]|re-identification|locali[sz]|visible[- ]to[- ]infrared|infrared[- ]visible|visible[- ]infrared|salien|leak|hot ?spot|dual[- ]modal|\bpose\b|gesture|small[- ]target|registration|crowd|counting|landmine|photodetector|spectroscop|FTIR|Raman|astronom|telescope|surveillance|temperature (estimation|prediction|measurement)|diagnos|tumou?r|cancer|breast|fever|\bface\b|\bfacial|pedestrian|vehicle|\bships?\b|UAV detection|\bfire\b|wildfire|smoke|crop|soil|weather|forecast|emotion|captioning|retrieval", I)
ABS_TASK = re.compile(r"super[- ]?resol|denois|noise (removal|reduction|suppression)|restor|deblur|non-?uniformity|destrip|stripe noise|fixed[- ]pattern|image enhancement|enhancement of (the )?(infrared|thermal)|(infrared|thermal) image enhancement|detail enhancement|contrast enhancement|dehaz|upsampl|high[- ]resolution (infrared|thermal) image|reconstruct(ion|ing|s)? (the |a )?(high|clean)|degraded (infrared|thermal) image|image quality", I)

def title_rule(title, task, excl):
    t = title or ""
    return bool(excl.search(t)) and not task.search(t)

def abstract_rule(title, abstract, task):
    return not task.search((title or "") + " " + (abstract or ""))

if __name__ == "__main__":
    f = Path(sys.argv[1]); L = lambda n: json.load(open(f / n, encoding="utf-8"))
    m = [r for r in L("stage1_groups.json") if r["grp"].startswith("G")]
    a = [title_rule(r["title"], MAIN_TASK, MAIN_EXCL) for r in m]; b = [r["grp"] == "G2_excl_only" for r in m]
    print("main title rule:", sum(a), "excluded; disagreements with stored groups:", sum(x != y for x, y in zip(a, b)))
    s = [r for r in L("supp_all.json") if r["grp"].startswith("G")]
    a = [title_rule(r["title"], TASK, EXCL) for r in s]; b = [r["grp"] == "G2_excl_only" for r in s]
    print("supplementary title rule:", sum(a), "excluded; disagreements:", sum(x != y for x, y in zip(a, b)))
    s = [r for r, x in zip(s, a) if not x and r["abstract"]]
    a = [abstract_rule(r["title"], r["abstract"], ABS_TASK) for r in s]; b = [r["pre"] == "notask" for r in s]
    print("supplementary abstract rule:", sum(a), "excluded; disagreements:", sum(x != y for x, y in zip(a, b)))
    print("later reinstated after manual checks:", "main", sum(r["dec"] != "E2/3-rule" for r in L("screened.json") if r["grp"] == "G2_excl_only"),
          "abstract rule", sum(r["dec"] != "E3-absrule" for r, x in zip(s, a) if x))
