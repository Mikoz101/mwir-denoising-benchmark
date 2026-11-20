"""sr_screen.py -- rule-based title triage (protocol amendment 1), reconstructed and re-validated for amendment 2."""
import re
TASK = re.compile(r"super[- ]?resol|\bSR\b|enhanc|denois|noise (removal|reduction|suppression)|restor|deblur|"
                  r"non-?uniformity|\bNUC\b|destrip|stripe|fixed[- ]pattern|\bFPN\b|detail|contrast|dehaz|"
                  r"upsampl|high[- ]resolution|resolution (improvement|enhancement)|degrad|quality improvement|"
                  r"equaliz|sharpen|reconstruct|deturbul|turbulence|blind|low[- ]light|artifact|ghost|high[- ]quality|\bprior\b", re.I)
EXCL = re.compile(r"detect|\bfusion|\bfusing|\bfuse\b|recogni|segment|classif|tracking|tracker|defect|inspection|translation|"
                  r"hyperspectral|near[- ]infrared|\bNIR\b|SWIR|short[- ]wave|rgb-?t\b|colori[sz]|re-identification|"
                  r"locali[sz]|visible[- ]to[- ]infrared|infrared[- ]visible|visible[- ]infrared|salien|leak|hot ?spot|"
                  r"dual[- ]modal|\bpose\b|gesture|small[- ]target|registration|crowd|counting|landmine|photodetector|"
                  r"spectroscop|FTIR|Raman|astronom|telescope|surveillance|temperature (estimation|prediction|measurement)|"
                  r"diagnos|tumou?r|cancer|breast|fever|\bface\b|\bfacial|pedestrian|vehicle|\bships?\b|UAV detection|"
                  r"\bfire\b|wildfire|smoke|crop|soil|weather|forecast|emotion|captioning|retrieval", re.I)
def group(title):
    t, e = bool(TASK.search(title or "")), bool(EXCL.search(title or ""))
    return {(True, True): "G3_both", (True, False): "G1_task_only", (False, True): "G2_excl_only",
            (False, False): "G4_neither"}[(t, e)]
