"""Surface ties (spec B6): the same spot on a curved part, seen in two photos.

A sphere, a dome, a trunk looks the same from every side: its outline holds a camera's distance and height, but
not where round the body it stands. L3's cameras slid round the sphere (photo-04 and photo-07, 0.76 degrees off)
because nothing else held them. A spot of the part's texture seen in two neighbouring photos does: camera a's ray
through it meets the part at one place, and camera b must see that place where it saw the spot.

- ``match(img_a, img_b)``: SIFT features, Lowe's ratio test, a RANSAC fundamental matrix, and one match kept per
  ``spacing_px`` of photo a (matches along one patch of texture share their error; L4 counted 1,623 rows as
  independent and its misfit per row was 0.32). Give a mask of the part in each photo when the scene has other
  texture (the ground): a match off the part is no tie to it.
- ``screen(...)``: RANSAC on the fundamental matrix holds a match only to its epipolar line, and on L3's truth set
  (seed 4, true cameras and ball) 10 to 20% of what it kept were other spots, 100 to 370 px off. Screen them with
  the cameras of the outline fit (a degree or so off gives gaps of a few pixels): a match whose gap is over
  ``gate_px`` is dropped before it enters the graph. What was left fit the truth at 0.78 px per axis (91 matches,
  8 neighbouring pairs): a sigma of 0.8 px, with that as its reason.
- ``add_ties(graph, ...)``: one ``surface_tie`` factor (contract factor-graph 1.1) per photo pair: nodes the part,
  camera a and camera b; 2 rows a match, each match its own gate group. The sigma is yours, with its reason: there
  is no calibration of ties yet, so the factor is ``uncalibrated`` and says so.

The error is ``tools.survey.parts.tie_gap``: exact for the part's union of balls, no mesh and no render.
"""

from __future__ import annotations

import numpy as np

#: Lowe's ratio: a match is kept when its best distance is under this share of the second best
RATIO = 0.75
#: RANSAC's threshold on the fundamental matrix, pixels
RANSAC_PX = 1.0
#: one match kept per this many pixels of photo a
SPACING_PX = 20.0
#: screen's gate: a match further than this from where the outline fit's cameras put it is another spot
GATE_PX = 10.0


def method_text(ratio: float = RATIO, ransac_px: float = RANSAC_PX, spacing_px: float = SPACING_PX) -> str:
    return f"sift ratio {ratio:g}, RANSAC F {ransac_px:g} px, one per {spacing_px:g} px"


def _grey(img):
    import cv2
    im = np.asarray(img)
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im


def match(img_a, img_b, *, mask_a=None, mask_b=None, ratio: float = RATIO, ransac_px: float = RANSAC_PX,
          spacing_px: float = SPACING_PX, most: int = 200) -> dict:
    """Matches between two photos (BGR or grey arrays): ``{"a": n x 2, "b": n x 2, "found", "afterRatio",
    "afterRansac", "kept", "method"}``. ``mask_*``: uint8, non-zero on the part. At most ``most`` are kept, the
    most distinct first, none nearer than ``spacing_px`` to another in photo a."""
    import cv2
    sift = cv2.SIFT_create()
    ka, da = sift.detectAndCompute(_grey(img_a), mask_a)
    kb, db = sift.detectAndCompute(_grey(img_b), mask_b)
    out = {"a": np.zeros((0, 2)), "b": np.zeros((0, 2)), "found": len(ka), "afterRatio": 0, "afterRansac": 0,
           "kept": 0, "method": method_text(ratio, ransac_px, spacing_px)}
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return out
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [(m.distance / max(n.distance, 1e-12), m) for m, n in (p for p in pairs if len(p) == 2)
            if m.distance < ratio * n.distance]
    out["afterRatio"] = len(good)
    if len(good) < 8:
        return out
    pa = np.float64([ka[m.queryIdx].pt for _, m in good])
    pb = np.float64([kb[m.trainIdx].pt for _, m in good])
    _, inl = cv2.findFundamentalMat(pa, pb, cv2.FM_RANSAC, ransac_px, 0.999)
    if inl is None:
        return out
    keep = inl.ravel().astype(bool)
    q = np.array([r for r, _ in good])[keep]
    pa, pb = pa[keep], pb[keep]
    out["afterRansac"] = int(keep.sum())
    chosen: list[int] = []
    for i in np.argsort(q):                          # most distinct first
        if all(np.hypot(*(pa[i] - pa[j])) >= spacing_px for j in chosen):
            chosen.append(int(i))
            if len(chosen) >= most:
                break
    out.update(a=pa[chosen], b=pb[chosen], kept=len(chosen))
    return out


def screen(part, Ra, ca, Ka, Rb, cb, Kb, a, b, *, gate_px: float = GATE_PX) -> dict:
    """The matches that agree with the current cameras and part to ``gate_px``: ``{"a", "b", "kept", "dropped",
    "gapPx"}`` (``gapPx``: every match's gap, for the record). Run it with the outline fit's estimates, not with
    a truth."""
    from . import parts
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    gap = np.linalg.norm(parts.tie_gap(part, Ra, ca, Ka, Rb, cb, Kb, a, b).reshape(-1, 2), axis=1)
    ok = gap <= gate_px
    return {"a": a[ok], "b": b[ok], "kept": int(ok.sum()), "dropped": int((~ok).sum()), "gapPx": gap.tolist()}


def add_ties(graph, *, id: str, part: str, camera_a: str, camera_b: str, Ka, Kb, a, b, sigma: float,
             sigma_reason: str, method: str | None = None, derived_from: list | None = None) -> dict:
    """One ``surface_tie`` factor for a photo pair. ``sigma`` (pixels, one number) is refused without its reason."""
    from tools.factorgraph import graph as G
    from . import parts  # noqa: F401  (registers surface_tie)
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or len(a) == 0:
        raise ValueError(f"ties {id}: a and b are the same number (one or more) of [u, v] pixels")
    if not sigma_reason or not str(sigma_reason).strip():
        raise ValueError(f"ties {id}: a sigma without its reason is refused (ties are not calibrated)")
    if not float(sigma) > 0:
        raise ValueError(f"ties {id}: sigma is pixels, above 0")
    K2 = lambda K: [list(map(float, r)) for r in np.asarray(K, dtype=np.float64)]   # noqa: E731
    f = G.Factor(id, "surface_tie", [part, camera_a, camera_b],
                 {"a": a.tolist(), "b": b.tolist(), "Kb": K2(Kb), "method": method or method_text()},
                 float(sigma), f"surface ties, not calibrated: {sigma_reason}", K=K2(Ka), kernel="huber",
                 kind="uncalibrated", derived_from=list(derived_from or []))
    graph.add_factor(f)
    return {"factor": f.id, "matches": int(len(a)), "rows": int(2 * len(a)), "sigma": float(sigma)}
