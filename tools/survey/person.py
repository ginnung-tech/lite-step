"""A person's drawn outline over a photo, read back as lines of pixels.

People see hard outlines that code does not: a body against its own shadow, a pale rim against a pale sky (L5,
2026-12-12: a person traced the humps' undersides over their shadows, the kind the snap measures worst). A person
draws on a copy of the photo (any colour, any stroke) and saves it as ``photo-NN-outline.png`` beside the photo
(``photo-NN-outline-2.png`` for a second drawing of the same photo). This reads the drawing back:

1. the drawn pixels are where the copy differs from the photo (``DIFF``: summed over the channels);
2. each stroke (a connected group of drawn pixels) becomes one ordered line: the stroke's pixels gathered into
   nodes every ``NODE_PX``, joined by their shortest spanning tree, ordered along the tree's longest path, each
   point moved to the middle of the stroke there;
3. ``person-lines.json`` lists the lines (pixels in the photo's own frame) and ``person-lines.png`` shows them
   numbered on the photo, so the agent can say which part each line outlines and what lies beyond it.

The agent then puts each line into its ``trace.json`` as a stretch with ``"source": "person"`` (and the line's
``owner`` and ``kind``, as for its own stretches). A person's line is evidence with a status, not the truth:
``tools.survey.trace`` snaps it like any stretch and keeps both the person's pixel and the snap's, and
``person_sigma`` measures how far the person's lines lie from the snap where the snap is calibrated. Where they
agree the person's line confirms the edge; where the snap cannot see (``shadow``, ``body``) the person's line is the
measurement, with that sigma; where the two disagree by more than three sigmas the point is flagged for a look.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path

DIFF = 60            # a drawn pixel differs from the photo by more than this, summed over B, G, R (0..765)
NODE_PX = 3.0        # stroke pixels are gathered into nodes this far apart
MIN_STROKE_PX = 20   # strokes with fewer drawn pixels are specks, not lines


def drawn_mask(photo, drawing) -> np.ndarray:
    a = cv2.imread(str(photo)) if isinstance(photo, (str, Path)) else np.asarray(photo)
    b = cv2.imread(str(drawing)) if isinstance(drawing, (str, Path)) else np.asarray(drawing)
    if a is None or b is None:
        raise ValueError(f"cannot read {photo} or {drawing}")
    if a.shape != b.shape:
        raise ValueError(f"the drawing is {b.shape[1]} x {b.shape[0]}, the photo {a.shape[1]} x {a.shape[0]}: "
                         "draw on a copy of the photo itself (not rotated, not resized)")
    d = np.abs(a.astype(np.int32) - b.astype(np.int32)).sum(2) > DIFF
    return cv2.morphologyEx(d.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def _order(pix: np.ndarray) -> np.ndarray:
    """One stroke's pixels (N x 2, x y) as an ordered line through its middle."""
    g = np.floor(pix / NODE_PX).astype(np.int64)
    keys, inv = np.unique(g, axis=0, return_inverse=True)
    inv = inv.ravel()
    nodes = np.stack([np.bincount(inv, weights=pix[:, k]) / np.bincount(inv) for k in range(2)], 1)
    n = len(nodes)
    if n < 2:
        return nodes
    d = np.linalg.norm(nodes[:, None, :] - nodes[None, :, :], axis=2)
    near = d <= 2.5 * NODE_PX
    np.fill_diagonal(near, False)
    i, j = np.nonzero(near)
    mst = minimum_spanning_tree(coo_matrix((d[i, j], (i, j)), shape=(n, n)).tocsr())
    sym = mst + mst.T
    far = shortest_path(sym, directed=False, indices=[0])[0]
    a = int(np.argmax(np.where(np.isfinite(far), far, -1)))
    da, pred = shortest_path(sym, directed=False, indices=[a], return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(da[0]), da[0], -1)))
    path = [b]
    while path[-1] != a and pred[0, path[-1]] >= 0:
        path.append(int(pred[0, path[-1]]))
    line = nodes[path[::-1]]
    # each point to the middle of the stroke around it
    out = []
    for p in line:
        near_pix = pix[np.linalg.norm(pix - p, axis=1) <= 2 * NODE_PX]
        out.append(near_pix.mean(0) if len(near_pix) else p)
    out = np.asarray(out)
    # the path steps across a wide stroke as well as along it: average along it, then space it evenly
    if len(out) >= 5:
        k = np.ones(5) / 5
        pad = np.r_[out[:1].repeat(2, 0), out, out[-1:].repeat(2, 0)]
        mid = np.stack([np.convolve(pad[:, c], k, "valid") for c in range(2)], 1)
        mid[[0, -1]] = out[[0, -1]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]
        t = np.linspace(0, s[-1], max(2, int(round(s[-1] / NODE_PX)) + 1))
        out = np.stack([np.interp(t, s, mid[:, c]) for c in range(2)], 1)
    return out


def lines(photo, drawing) -> list[np.ndarray]:
    """Every stroke of the drawing as an ordered line (pixels, the photo's frame), longest first."""
    m = drawn_mask(photo, drawing)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    out = []
    for k in range(1, n):
        ys, xs = np.nonzero(lab == k)
        if len(xs) < MIN_STROKE_PX:
            continue
        out.append(_order(np.stack([xs, ys], 1).astype(np.float64) + 0.5))   # pixel centres, corner convention
    return sorted(out, key=lambda l: -float(np.linalg.norm(np.diff(l, axis=0), axis=1).sum()))


def run(photo: str | Path, drawing: str | Path, out: str | Path) -> dict:
    ls = lines(photo, drawing)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"photo": str(photo), "drawing": str(drawing),
           "lines": [{"id": f"L{i + 1}", "points": np.round(l, 2).tolist(),
                      "lengthPx": round(float(np.linalg.norm(np.diff(l, axis=0), axis=1).sum()), 1)}
                     for i, l in enumerate(ls)]}
    (out / "person-lines.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    img = cv2.imread(str(photo))
    for i, l in enumerate(ls):
        cv2.polylines(img, [np.round(l).astype(np.int32)], False, (0, 0, 255), 1, cv2.LINE_AA)
        u, v = l[len(l) // 2]
        cv2.putText(img, f"L{i + 1}", (int(u) + 4, int(v) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "person-lines.png"), img)
    return {"lines": [{"id": d["id"], "points": len(d["points"]), "lengthPx": d["lengthPx"]} for d in doc["lines"]]}


def person_sigma(snapped: list[dict], min_points: int = 30) -> dict:
    """How far a person's lines lie from the snapped edge, where the snap is calibrated (the snap's own sigma taken
    out in quadrature): ``{sigmaPx, points, basis}``. With too few such points, the person's point sigma from
    ``source_calibration.json`` (``tools.survey.sources``), said so."""
    d, snap_var = [], []
    for sn in snapped:
        cal = sn.get("calibration", {})
        for r in sn["points"]:
            if r.get("source") == "person" and r.get("person") is not None and (cal.get(r["kind"]) or {}).get("inGraph"):
                n = np.asarray(r["normal"], float)
                d.append(float((np.asarray(r["person"]) - np.asarray(r["snapped"])) @ n))
                snap_var.append(float(cal[r["kind"]]["sigmaPx"]) ** 2)
    if len(d) < min_points:
        from . import sources
        cal = sources.load()
        sig = max(sources.point_sigma("person", k, cal) for k in sources.MEASURED_KINDS)
        return {"sigmaPx": round(sig, 3), "points": len(d),
                "basis": f"fewer than {min_points} person points on calibrated kinds: source_calibration.json, "
                         f"person ({cal['sources']['person']['status']}), line and point sigma in quadrature"}
    d = np.asarray(d)
    spread = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    sig = float(np.sqrt(max(spread ** 2 - float(np.mean(snap_var)), 0.25)))
    return {"sigmaPx": round(sig, 3), "points": len(d), "biasPx": round(float(np.median(d)), 3),
            "basis": "the person's lines against the snapped edge on calibrated kinds, the snap's sigma taken out"}
