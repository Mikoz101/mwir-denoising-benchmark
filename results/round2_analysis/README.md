# Additional analyses (second review round)
Scripts as they were run on the authors' machine, with their outputs. They read the stored per-pair scores and the stored model outputs; the MWIR recordings themselves cannot be released, so scripts that need them (shift_vs_gainoffset.py, clip.py, sat*.py, hallu.py) cannot be run from this repository alone. Paths point to the authors' folders.

- `weights.py`, `t6.py`: pair- and cluster-weighted tests against the tuned blur and BM3D (Table VI)
- `shift_vs_gainoffset.py`: effect of the camera shift and of the gain-and-offset fit
- `sat.py`, `sat2.py`, `file_format_output.txt`: clipping and file format of the external recordings
- `clip.py`: effect of the 3x3 median on synthetic hot spots
- `hallu.py`, `hsum.py`, `t7.py`, `proxy_per_pair/`: sensitivity of the spurious-structure proxy (Table VII)
