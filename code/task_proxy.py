#!/usr/bin/env python3
"""
task_proxy.py  -- label-free proxies for downstream vision tasks (reviewer R2.12), computed against the 150K reference.
  edge_f1        : Canny edges of output vs reference (same thresholds, set from the reference), 2-px tolerance.
  edge_precision : share of output edges that exist in the reference  (1 - precision = spurious / hallucinated edges)
  edge_recall    : share of reference edges recovered
  kp_repeat      : SIFT keypoints of the reference re-detected in the output within 2.5 px
  match_correct  : SIFT descriptor matches output->reference (ratio test 0.8) whose location is within 2.5 px,
                   divided by the number of reference keypoints (how many reliable correspondences survive)
All on the aligned, cropped, affine-matched pair (same geometry as the aligned PSNR).
"""
import numpy as np
import cv2

TOL = 2.5


def to_u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def edge_metrics(out01, ref01, pct=85.0, sigma=1.0):
    """Canny with thresholds fixed from the REFERENCE gradient distribution (hi = pct-th percentile, lo = 0.4*hi),
    applied identically to the output, so a method is not rewarded for changing contrast."""
    r = to_u8(ref01); o = to_u8(out01)
    rb = cv2.GaussianBlur(r, (0, 0), sigma); ob = cv2.GaussianBlur(o, (0, 0), sigma)
    gx = cv2.Sobel(rb, cv2.CV_32F, 1, 0); gy = cv2.Sobel(rb, cv2.CV_32F, 0, 1)
    hi = float(np.percentile(np.hypot(gx, gy), pct)); hi = max(hi, 8.0); lo = 0.4 * hi
    er = cv2.Canny(rb, lo, hi, L2gradient=True) > 0
    eo = cv2.Canny(ob, lo, hi, L2gradient=True) > 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))          # ~2 px tolerance
    er_d = cv2.dilate(er.astype(np.uint8), k) > 0
    eo_d = cv2.dilate(eo.astype(np.uint8), k) > 0
    p = float((eo & er_d).sum() / max(eo.sum(), 1))
    rc = float((er & eo_d).sum() / max(er.sum(), 1))
    f = 2 * p * rc / max(p + rc, 1e-9)
    return dict(edge_f1=f, edge_precision=p, edge_recall=rc, n_edges_out=int(eo.sum()), n_edges_ref=int(er.sum()))


_sift = None


def kp_metrics(out01, ref01):
    global _sift
    if _sift is None:
        _sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.02)
    r = to_u8(ref01); o = to_u8(out01)
    kr, dr = _sift.detectAndCompute(r, None)
    ko, do = _sift.detectAndCompute(o, None)
    if not kr or not ko or dr is None or do is None:
        return dict(kp_repeat=0.0, match_correct=0.0, n_kp_ref=len(kr or []), n_kp_out=len(ko or []))
    pr = np.array([k.pt for k in kr]); po = np.array([k.pt for k in ko])
    # repeatability: nearest output keypoint within TOL
    d = np.sqrt(((pr[:, None, :] - po[None, :, :]) ** 2).sum(-1)).min(1)     # nearest output keypoint
    rep = float((d <= TOL).mean())
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(do, dr, k=2)
    good = [a for a, *b in m if b and a.distance < 0.8 * b[0].distance]
    corr = sum(np.hypot(*(po[g.queryIdx] - pr[g.trainIdx])) <= TOL for g in good)
    return dict(kp_repeat=rep, match_correct=float(corr / len(kr)), n_kp_ref=len(kr), n_kp_out=len(ko),
                match_precision=float(corr / max(len(good), 1)))


def all_metrics(out01, ref01):
    d = edge_metrics(out01, ref01); d.update(kp_metrics(out01, ref01)); return d
