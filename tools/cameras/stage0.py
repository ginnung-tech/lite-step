"""Stage 0 of the staged alignment: which projection made the picture, and which pixels are the picture (spec
"Camera models and staged alignment", stage 0).

    out = stage0.projections(candidates, edges, sigma_px=1.0)   # camera-evidence 1.1 ``projections``
    area = stage0.picture_area(image)                          # camera-evidence 1.1 ``pictureArea``

**The straight-edge test works on rays, not pixels.** A straight edge in the world casts rays that lie in one plane
through the camera centre, whatever the projection. Each edge's pixels become rays through the candidate's own
numbers (``model.Camera.rays``); the residual is each ray's angle to the best such plane, whitened by the sample's
pixel sigma carried through the projection (the angle between the rays of the pixel and of the pixel one sigma
away). An edge needs at least 3 samples: two rays always lie in a plane.

An ``orthographic`` candidate's rays are parallel, so the plane test does not apply: a straight edge stays a straight
line in the picture, and the test is the pixels' distance from their best line, in sigmas.

A candidate is kept while its edges' chi-square stays within the 99.9 % quantile; the kept are ordered by fewest
unknowns, then cost. The others stay listed with their misfit and why. Fitting a fisheye's own numbers is P3's
(stage 0 per projection); here each candidate is tested at the numbers it is given (``unknowns``: how many were
fitted, 0 for these).

The picture area: a border of one colour (black bars, a white mat, a rotated crop's corners) is found from the
picture's outermost ring, and the area is the convex hull of the pixels that differ from it. A frame's outline is
never taken as evidence of where its centre was.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import chi2 as CHI2

from tools.cameras.model import Camera

#: an edge needs this many samples along it (two rays always lie in a plane)
MIN_SAMPLES = 3
#: a candidate is kept while its edges' chi-square is within this quantile
KEEP_QUANTILE = 0.999
#: the picture area: a pixel differs from the border by more than this (0-255, the largest channel difference)
BORDER_TOLERANCE = 12
#: hull vertices this near the line through their neighbours are raster steps, dropped (pixels)
STEP_PX = 1.5


class EdgeError(ValueError):
    """An edge the test cannot read (too few samples)."""


def _check(edges: list) -> list[np.ndarray]:
    out = []
    for i, e in enumerate(edges):
        P = np.asarray(e, dtype=np.float64).reshape(-1, 2)
        if len(P) < MIN_SAMPLES:
            raise EdgeError(f"edge {i}: {len(P)} samples; a straight-edge test needs at least {MIN_SAMPLES} "
                            "(two rays always lie in a plane)")
        out.append(P)
    return out


def ray_plane_misfit(cam: Camera, edges: list, sigma_px: float = 1.0) -> dict:
    """The straight-edge test for a central projection: per edge, each ray's angle to the best plane through the
    camera centre, whitened by the pixel sigma carried through the projection. ``{cost, chi2, dof, perEdge}``."""
    if cam.projection == "orthographic":
        raise ValueError("an orthographic camera's rays are parallel: use line_misfit")
    edges = _check(edges)
    chi2, dof, per = 0.0, 0, []
    for P in edges:
        _, d = cam.rays(P)
        _, dx = cam.rays(P + [sigma_px, 0.0])
        _, dy = cam.rays(P + [0.0, sigma_px])
        ang = lambda a, b: np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0))
        sig = 0.5 * (ang(d, dx) + ang(d, dy))
        n = np.linalg.svd(d, full_matrices=False)[2][-1]
        r = np.arcsin(np.clip(np.abs(d @ n), 0.0, 1.0)) / np.maximum(sig, 1e-15)
        c = float(r @ r)
        chi2 += c
        dof += len(P) - 2
        per.append({"samples": len(P), "chi2": c, "worstSigmas": float(np.abs(r).max())})
    return {"cost": 0.5 * chi2, "chi2": chi2, "dof": dof, "perEdge": per}


def line_misfit(edges: list, sigma_px: float = 1.0) -> dict:
    """The straight-edge test for an orthographic picture: each edge's pixels against their best line, in sigmas."""
    edges = _check(edges)
    chi2, dof, per = 0.0, 0, []
    for P in edges:
        c0 = P.mean(axis=0)
        n = np.linalg.svd(P - c0, full_matrices=False)[2][-1]
        r = ((P - c0) @ n) / sigma_px
        c = float(r @ r)
        chi2 += c
        dof += len(P) - 2
        per.append({"samples": len(P), "chi2": c, "worstSigmas": float(np.abs(r).max())})
    return {"cost": 0.5 * chi2, "chi2": chi2, "dof": dof, "perEdge": per}


def projections(candidates: list[tuple[dict, str]], edges: list, sigma_px: float = 1.0) -> list[dict]:
    """camera-evidence 1.1 ``projections``: each candidate (a cameras 1.0 camera, and where it came from) tested on
    the same edges. Kept while within the 99.9 % quantile; the kept first, fewest unknowns, then least cost."""
    out = []
    for doc, source in candidates:
        cam = Camera.from_doc(doc)
        m = line_misfit(edges, sigma_px) if cam.projection == "orthographic" else ray_plane_misfit(cam, edges, sigma_px)
        q = float(CHI2.ppf(KEEP_QUANTILE, max(m["dof"], 1)))
        kept = m["chi2"] <= q
        e = {"projection": cam.projection, "from": source, "kept": kept,
             "misfit": {"cost": m["cost"], "edges": len(m["perEdge"]), "unknowns": 0}}
        if not kept:
            worst = max(range(len(m["perEdge"])), key=lambda i: m["perEdge"][i]["worstSigmas"])
            e["why"] = (f"its edges bend: chi-square {m['chi2']:.4g} over {m['dof']} dof, above the 99.9 % quantile "
                        f"{q:.4g}; worst edge {worst} at {m['perEdge'][worst]['worstSigmas']:.3g} sigma")
        out.append(e)
    out.sort(key=lambda e: (not e["kept"], e["misfit"]["unknowns"], e["misfit"]["cost"]))
    return out


def _border_colour(img: np.ndarray) -> np.ndarray:
    ring = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, img.shape[2] if img.ndim == 3 else 1)
    return np.median(ring, axis=0)


def _simplify(poly: np.ndarray) -> np.ndarray:
    """Drop the hull's raster steps: the vertex nearest the line through its neighbours goes, while within
    ``STEP_PX`` of it."""
    poly = [np.asarray(p, float) for p in poly]
    while len(poly) > 3:
        dev = []
        for i in range(len(poly)):
            a, b, c = poly[i - 1], poly[i], poly[(i + 1) % len(poly)]
            ac = c - a
            dev.append(abs(ac[0] * (b - a)[1] - ac[1] * (b - a)[0]) / max(np.linalg.norm(ac), 1e-12))
        k = int(np.argmin(dev))
        if dev[k] > STEP_PX:
            break
        poly.pop(k)
    return np.array(poly)


def picture_area(img, tolerance: int = BORDER_TOLERANCE) -> dict:
    """camera-evidence 1.1 ``pictureArea`` of a picture (H x W or H x W x C, 0-255): the convex hull of the pixels
    that differ from its border's colour, in corner pixels. The whole frame when no border is found."""
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape[:2]
    full = {"polygonPx": [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]],
            "source": "stage 0: no border of one colour; the whole frame"}
    colour = _border_colour(a)
    diff = np.abs(a.reshape(h, w, -1) - colour).max(axis=2)
    ring = np.concatenate([diff[0], diff[-1], diff[:, 0], diff[:, -1]])
    if np.mean(ring <= tolerance) < 0.9:      # the outermost ring is no single colour: the picture runs to the frame
        return full
    mask = diff > tolerance
    if not mask.any():
        return full
    ys, xs = np.nonzero(mask)
    # every pixel's four corners: the hull of the area, in corner pixels (a pixel covers [x, x + 1])
    pts = np.unique(np.concatenate([np.c_[xs, ys], np.c_[xs + 1, ys], np.c_[xs, ys + 1], np.c_[xs + 1, ys + 1]]), axis=0)
    hull = pts[ConvexHull(pts).vertices].astype(np.float64)
    poly = _simplify(hull)
    if len(poly) == 4 and np.allclose(sorted(poly[:, 0])[::3], [0, w]) and np.allclose(sorted(poly[:, 1])[::3], [0, h]):
        return full
    c = ", ".join(f"{v:.0f}" for v in colour)
    return {"polygonPx": poly.tolist(),
            "source": f"stage 0: a border of one colour ({c}) around the picture, tolerance {tolerance}"}
