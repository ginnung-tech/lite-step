"""The model's outline against a photo: where the compiled geometry's silhouette lies, and where the photo's own
edge lies along it (after the L4 factor test, 2026-12-12: an agent judged a ball's fit by points it chose
on its own fitted curve, all "about 1 px", while the model as drawn sat 10 to 15 px inside the photo's outline).

    python -m tools.survey outline --ifc model.ifc --camera cam.json --photo photo-03.png --refs tube:main --out o/

1. Datum (or the ray caster) draws the model through the photo's solved camera: an element and a depth per pixel
   (``sensor.look``).
2. Each named element's silhouette is taken from that picture as contours, each point with its outward normal.
   A stretch where something nearer stands just outside is not the element's outline (the edge there belongs to
   what is in front) and is left out; a stretch over the background or a farther element is kept, a farther
   named element too (L4: the ball's rim against the dome behind it was the edge that mattered).
3. Along each kept stretch, ``edges.evidence_profiles`` reads the photo across the normal and ``smooth_outline``
   finds the photo's edge as one smooth path: an offset per point, positive outward (the photo's edge lies outside
   the model: the model is too small there).
4. Each point's photo edge is lifted into the world: the ray through the found pixel, at the model rim's depth.
   That is the ``trace`` a slide draws in 3D beside Datum's own ``outline`` of the same elements (tools/duck).

Known limit (L4 photo-01, the ball's left limb): where a lit rim makes two edges a few pixels apart, the region
change can be as strong at the inner one, and the smooth path may take it. The other limb then still shows how far
off the model is (there 8.5 px), but read the check picture before calling a stretch a fit.

It writes ``outline.json`` (per element: points, share within 1.5 and 3 px, median, largest, mean signed offset;
per point: pixel, normal, offset, found pixel, world place, evidence) and ``outline-check.png`` (the photo with the
model's silhouette and the photo's edge, for the agent's own look; the person sees the 3D marks).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from . import edges
from .camera import OrthoCamera, PerspectiveCamera

#: Points along the silhouette, in pixels of the photo.
STEP_PX = 2.0
#: Shorter visible stretches than this many points are not searched: too little for a smooth path.
MIN_RUN = 8
#: How far out (px) the neighbour is read that says whether the stretch is the elements' own outline.
LOOK_OUT_PX = 3.0
#: A neighbour nearer than this share of the rim's depth (plus 5 cm) stands in front.
NEARER = 0.01
WITHIN = (1.5, 3.0)


def _resample(chain: np.ndarray, step: float, closed: bool) -> np.ndarray:
    """A pixel chain (N, 2) as points every ``step`` px of its length."""
    pts = chain.astype(np.float64)
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < step:
        return chain[:1].astype(np.float64)
    at = np.arange(0.0, s[-1] - (step * 0.5 if closed else 0.0), step)
    return np.stack([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])], axis=1)


def _normals(pts: np.ndarray, closed: bool, sigma: float = 2.0) -> np.ndarray:
    """Unit normals of a polyline, from its tangent smoothed over ``sigma`` points (either side)."""
    k = max(1, int(round(3 * sigma)))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    w /= w.sum()
    if closed:
        ext = np.vstack([pts[-k:], pts, pts[:k]])
    else:
        ext = np.vstack([np.repeat(pts[:1], k, 0), pts, np.repeat(pts[-1:], k, 0)])
    sm = np.stack([np.convolve(ext[:, i], w, mode="valid") for i in range(2)], axis=1)
    t = np.gradient(sm, axis=0)
    nrm = np.stack([t[:, 1], -t[:, 0]], axis=1)
    return nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)


def _at(arr: np.ndarray, p: np.ndarray, fill):
    x, y = int(np.floor(p[0])), int(np.floor(p[1]))
    h, w = arr.shape[:2]
    return arr[y, x] if 0 <= x < w and 0 <= y < h else fill


def silhouette(element: np.ndarray, depth: np.ndarray, targets: Iterable[int], *, step: float = STEP_PX,
               min_run: int = MIN_RUN) -> list[dict]:
    """Each target's own outline in a sensed picture, as stretches ``{points, normals, closed, element, rimDepth}``:
    points on the boundary between pixels, normals outward, the element and its depth (metres along the ray). Each
    element is outlined on its own, so where two named elements meet, the nearer one's edge is measured. A stretch
    stops where something nearer stands just outside (that edge is the other thing's), or at the picture's edge."""
    out: list[dict] = []
    for t in sorted(set(int(t) for t in targets)):
        out.extend(_element_silhouette(element, depth, t, step, min_run))
    return out


def _element_silhouette(element: np.ndarray, depth: np.ndarray, target: int, step: float, min_run: int) -> list[dict]:
    mask = (element == target).astype(np.uint8)
    if not mask.any():
        return []
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    h, w = mask.shape
    out: list[dict] = []
    for c in contours:
        chain = c[:, 0, :].astype(np.float64) + 0.5        # pixel centres of the boundary pixels
        if len(chain) < 3:
            continue
        pts = _resample(chain, step, closed=True)
        if len(pts) < 3:
            continue
        nrm = _normals(pts, closed=True)
        # Outward: the pixel a step along the normal is not the element's.
        flip = np.array([bool(_at(mask, p + 1.5 * n, 0)) and not bool(_at(mask, p - 1.5 * n, 0)) for p, n in zip(pts, nrm)])
        nrm[flip] *= -1.0
        edge_pts = pts + 0.5 * nrm                          # on the boundary, half a pixel out from the centre
        keep = np.zeros(len(pts), dtype=bool)
        rim = np.full(len(pts), np.inf)
        for i, (p, n) in enumerate(zip(pts, nrm)):
            d_in = float(_at(depth, p, np.inf)) if int(_at(element, p, -1)) == target else float(_at(depth, p - 0.5 * n, np.inf))
            q = p + LOOK_OUT_PX * n
            if not (0 <= q[0] < w and 0 <= q[1] < h) or not np.isfinite(d_in):
                continue
            e_out = int(_at(element, q, -1))
            d_out = float(_at(depth, q, np.inf))
            if e_out == target:
                continue
            if e_out >= 0 and d_out < d_in * (1.0 - NEARER) - 0.05:
                continue                                    # what is just outside stands in front: its edge
            keep[i], rim[i] = True, d_in
        out.extend(_runs(edge_pts, nrm, keep, np.full(len(pts), target, dtype=np.int64), rim, min_run))
    return out


def _runs(pts, nrm, keep, el, rim, min_run) -> list[dict]:
    n = len(pts)
    if keep.all():
        return [{"points": pts, "normals": nrm, "closed": True, "element": el, "rimDepth": rim}]
    out = []
    # Start just after a gap, so a stretch that wraps round the contour's start is one stretch.
    start = int(np.argmin(keep))
    order = np.roll(np.arange(n), -start)
    run: list[int] = []
    for i in list(order) + [order[0]]:
        if keep[i] and (not run or i != run[0]):
            run.append(int(i))
            continue
        if len(run) >= min_run:
            idx = np.asarray(run)
            out.append({"points": pts[idx], "normals": nrm[idx], "closed": False, "element": el[idx], "rimDepth": rim[idx]})
        run = []
    return out


def lift(cam: PerspectiveCamera | OrthoCamera, px: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    """World places (N, 3) on the rays through ``px`` at ``depth_m`` metres along each ray."""
    px = np.atleast_2d(np.asarray(px, dtype=np.float64))
    if isinstance(cam, OrthoCamera):
        return np.stack([cam.to_world(p, float(d)) for p, d in zip(px, depth_m)])
    origin, dirs = cam.ray(px)
    return origin + dirs * np.asarray(depth_m, dtype=np.float64)[:, None]


def measure(photo: np.ndarray, element: np.ndarray, depth: np.ndarray, cam: PerspectiveCamera | OrthoCamera,
            targets: Sequence[int], *, labels: dict[int, str] | None = None, band: float = 20.0,
            window: float = 8.0, step: float = STEP_PX) -> dict:
    """The targets' outline against the photo (both the same size as the sensed picture). Returns
    ``{elements: [...], points: [...], trace: {points, values}, summary}``; see the module's docstring."""
    if photo.shape[:2] != element.shape:
        raise ValueError(f"the photo is {photo.shape[1]} x {photo.shape[0]} but the camera sees {element.shape[1]} x {element.shape[0]}")
    labels = labels or {}
    stretches = silhouette(element, depth, targets, step=step)
    maps = edges.edge_maps(photo)
    feats = edges.feature_stack(photo)
    rows: list[dict] = []
    trace_pts: list[list[float]] = []
    trace_vals: list[float] = []
    for k, st in enumerate(stretches):
        pts, nrm = st["points"], st["normals"]
        ts, scores = edges.evidence_profiles(photo, pts.tolist(), nrm.tolist(), band=band, window=window, maps=maps, features=feats)
        path = edges.smooth_outline(ts, scores, closed=st["closed"], breaks=edges.corners(nrm))
        found = pts + path[:, None] * nrm
        world = lift(cam, found, st["rimDepth"])
        for i in range(len(pts)):
            j = int(np.argmin(np.abs(ts - path[i])))
            rows.append({"stretch": k, "element": int(st["element"][i]), "px": [round(float(v), 2) for v in pts[i]],
                         "normal": [round(float(v), 4) for v in nrm[i]], "offset": round(float(path[i]), 2),
                         "found": [round(float(v), 2) for v in found[i]], "world": [round(float(v), 4) for v in world[i]],
                         "evidence": round(float(scores[i, j]), 3)})
            trace_pts.append(rows[-1]["world"])
            trace_vals.append(abs(rows[-1]["offset"]))
    per: dict[int, list[float]] = {}
    for r in rows:
        per.setdefault(r["element"], []).append(r["offset"])
    elements = [_stats(e, labels.get(e, str(e)), np.asarray(o)) for e, o in sorted(per.items())]
    allo = np.asarray([r["offset"] for r in rows]) if rows else np.zeros(0)
    summary = _stats(-1, "all", allo) if rows else {"points": 0}
    summary.pop("element", None)
    summary.pop("label", None)
    return {"elements": elements, "points": rows, "stretches": len(stretches), "summary": summary,
            "trace": {"points": trace_pts, "values": trace_vals, "unit": "px", "range": list(WITHIN)}}


def _stats(e: int, label: str, off: np.ndarray) -> dict:
    a = np.abs(off)
    mean = float(off.mean())
    return {"element": e, "label": label, "points": int(len(off)),
            "within1_5px": round(float((a <= WITHIN[0]).mean()), 3), "within3px": round(float((a <= WITHIN[1]).mean()), 3),
            "medianAbsOffsetPx": round(float(np.median(a)), 2), "largestOffsetPx": round(float(a.max()), 2),
            "meanOffsetPx": round(mean, 2),
            "side": "the photo's edge lies outside the model" if mean > 0.75 else
                    "the photo's edge lies inside the model" if mean < -0.75 else "on the model's outline"}


def check_picture(photo: np.ndarray, result: dict) -> np.ndarray:
    """The photo with the model's silhouette (green) and the photo's edge found along it (magenta)."""
    img = np.asarray(photo)
    img = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8) if img.dtype != np.uint8 else img.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for r in result["points"]:
        p = (int(round(r["px"][0] * 4)), int(round(r["px"][1] * 4)))
        q = (int(round(r["found"][0] * 4)), int(round(r["found"][1] * 4)))
        cv2.circle(img, p, 4, (60, 220, 60), -1, lineType=cv2.LINE_AA, shift=2)
        cv2.circle(img, q, 4, (230, 40, 230), -1, lineType=cv2.LINE_AA, shift=2)
    return img


def resolve(scene, refs: Sequence[str]) -> tuple[list[int], dict[int, str]]:
    """Element indices for refs (a name, a GlobalId, or an IFC class), with their labels. Raises KeyError naming a
    ref that matches nothing."""
    out: list[int] = []
    for ref in refs:
        hit = [e.index for e in scene.elements if ref in (e.name, e.guid, e.ifc_class)]
        if not hit:
            raise KeyError(f"no element is named {ref!r} (a name, a GlobalId or an IFC class)")
        out.extend(h for h in hit if h not in out)
    return out, {e.index: e.label for e in scene.elements if e.index in out}


def run(ifc: str | Path, camera: dict, photo: str | Path, refs: Sequence[str], out: str | Path, *,
        sensor: str = "auto", band: float = 20.0, window: float = 8.0) -> dict:
    """The command: senses the model through ``camera`` (a survey camera), measures the named elements' outline
    against ``photo``, and writes ``outline.json`` and ``outline-check.png`` into ``out``. Returns the summary."""
    from .camera import camera_from_contract
    from .sensor import look, open_sensor

    cam = camera_from_contract(camera)
    img = edges._read(Path(photo))
    if (img.shape[1], img.shape[0]) != (cam.image_w, cam.image_h):
        raise ValueError(f"the photo is {img.shape[1]} x {img.shape[0]} but the camera is {cam.image_w} x {cam.image_h}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s = open_sensor(ifc, backend=sensor)
    try:
        frame = look(s, cam, label="outline")
        targets, labels = resolve(s.scene, refs)
        result = measure(img, frame.element, frame.depth, cam, targets, labels=labels, band=band, window=window)
        result.update({"photo": str(photo), "camera": camera, "refs": list(refs), "sensor": s.backend})
    finally:
        s.close()
    (out / "outline.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    cv2.imwrite(str(out / "outline-check.png"), check_picture(img, result))
    return {"out": str(out), "stretches": result["stretches"], "summary": result["summary"],
            "elements": result["elements"], "file": str(out / "outline.json")}
