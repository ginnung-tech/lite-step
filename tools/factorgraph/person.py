"""A person's mark in the factor graph: a point they clicked on a photo, where they see the edge.

A mark is evidence like any other. It enters the same graph as the cameras, every part and every other photo, and
the whole graph is solved again: nothing is reshaped by hand beside the graph, and no camera is locked to make a
mark fit. Three things make that work (README "A person's marks in the graph"):

- ``owner``: which part's outline a clicked pixel is nearest to, at the graph's present values, and how clear
  that choice is.
- ``mark``: the click as a ``part_outline`` factor (the part's outline passes through the pixel), with the sigma
  and source you state.
- ``set_aside``: the detected evidence the mark contradicts, taken out of the solve and kept on record. A
  detector's edge that sits beside the person's point but off it by several sigmas was the detector's mistake
  (a stripe inside the body, a shadow line); left in, such rows outvote the mark and the model barely moves.
- ``changes``: every factor's chi-squared per row before and after, and which got worse. A correction that
  mends one part and spoils another is not done. Detected rows of the marked part itself that got worse are
  the rest of the same detector fault (the mark moved the crest; the detector's sides are still inside): look
  at that part's edge again in every photo.

The person can be wrong too. A mark that stays outside its own gate after the solve, while the rest of that part's
evidence agrees with itself, is reported as doubtful by ``changes`` like any other factor; ask, do not force it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from tools.factorgraph import graph as G
from tools.survey import parts as P

P.register()

#: Detected evidence a mark can contradict: outline points and outline reach of the same part in the same photo.
DETECTED = ("part_outline", "part_support")


def _values(graph: G.Graph, part: str, camera: str):
    return G.node_value(graph.nodes[part]), G.node_value(graph.nodes[camera])


def owner(graph: G.Graph, camera: str, K, px, *, parts: list[str] | None = None) -> list[dict]:
    """Every part's outline distance to the pixel (``clearancePx``: positive outside the part's picture), nearest
    first. The first is the owner when the second is clearly farther; ``clear`` on the first says whether it is
    (the second at least 3 px and twice as far). A part not in this camera's picture is left out."""
    ids = parts if parts is not None else [n.id for n in graph.nodes.values() if n.type == "arc_part"]
    R, c = G.node_value(graph.nodes[camera])
    rows = []
    for pid in ids:
        try:
            d = float(P.clearance(G.node_value(graph.nodes[pid]), R, c, K, [px])[0])
        except ValueError:
            continue
        if np.isfinite(d):
            rows.append({"part": pid, "clearancePx": d})
    rows.sort(key=lambda r: abs(r["clearancePx"]))
    if rows:
        a = abs(rows[0]["clearancePx"])
        b = abs(rows[1]["clearancePx"]) if len(rows) > 1 else np.inf
        rows[0]["clear"] = bool(b >= 3.0 and b >= 2.0 * a)
    return rows


def mark(graph: G.Graph, *, id: str, part: str, camera: str, K, points, sigma, source: str,
         kind: str = "uncalibrated", correction: str | None = None) -> G.Factor:
    """Add the person's points on one photo as one ``part_outline`` factor on ``part`` and ``camera``. ``sigma``
    (px) and ``source`` are yours to state before the solve; ``kind`` stays ``uncalibrated`` until the sigma
    comes from a calibration of people's clicks."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    f = G.Factor(id=id, type="part_outline", nodes=[part, camera], measurement={"points": pts.tolist()},
                 sigma=sigma, source=source, K=[list(map(float, r)) for r in np.asarray(K)], kind=kind,
                 derived_from=[correction] if correction else [])
    graph.add_factor(f)
    return f


def _normal(part, R, c, K, px, h: float = 0.5) -> np.ndarray:
    """The outline's outward normal at a pixel: the slope of the outline distance (numeric, ``h`` px)."""
    px = np.asarray(px, dtype=np.float64)
    q = np.array([px + [h, 0], px - [h, 0], px + [0, h], px - [0, h]])
    d = P.clearance(part, R, c, K, q)
    n = np.array([d[0] - d[1], d[2] - d[3]])
    size = np.linalg.norm(n)
    return n / size if size > 0 else np.array([0.0, -1.0])


def set_aside(graph: G.Graph, mark_id: str, *, window_px: float = 60.0, k: float = 3.0) -> list[dict]:
    """Take the detected rows the mark contradicts out of the solve. For each of the mark's points ``p``, on the
    same part and camera:

    - an outline point ``q`` of a detected ``part_outline`` factor that lies beside ``p`` (within ``window_px``
      along the outline) and more than ``k`` of its own sigmas off it across the outline;
    - a reach of a detected ``part_support`` factor that falls more than ``k`` sigmas short of ``p`` in its own
      direction (the body reaches at least as far as a point on its edge).

    Such rows move to a new factor ``<id>~set-aside:<mark>``, not enabled, so the evidence set still shows them.
    Factors made from a person's evidence (``source`` starting with ``person``, or another mark) are never touched.
    Returns one record per factor changed: its id, how many rows went, how many stay."""
    m = next(f for f in graph.factors if f.id == mark_id)
    part_id, cam_id = m.nodes
    part, (R, c) = _values(graph, part_id, cam_id)
    pts = np.atleast_2d(np.asarray(m.measurement["points"], dtype=np.float64))
    normals = [_normal(part, R, c, m.K, p) for p in pts]
    out, added = [], []
    for f in list(graph.factors):
        if (f.id == mark_id or not f.enabled or f.type not in DETECTED or f.nodes != m.nodes
                or f.source.startswith("person") or "~set-aside:" in f.id):
            continue
        key = "points" if f.type == "part_outline" else "reach"
        n_rows = len(f.measurement[key])
        sig = np.broadcast_to(np.asarray(f.sigma, dtype=np.float64), (n_rows,))
        bad = np.zeros(n_rows, dtype=bool)
        if f.type == "part_outline":
            q = np.asarray(f.measurement["points"], dtype=np.float64)
            for p, n in zip(pts, normals):
                d = q - p
                across = np.abs(d @ n)
                along = np.abs(d @ np.array([-n[1], n[0]]))
                bad |= (along <= window_px) & (across > k * sig)
        else:
            dirs = np.asarray(f.measurement["dirs"], dtype=np.float64)
            reach = np.asarray(f.measurement["reach"], dtype=np.float64)
            for p in pts:
                bad |= (dirs @ p - reach) > k * sig
        if not bad.any():
            continue
        keep = ~bad
        other = "dirs" if f.type == "part_support" else None

        def cut(mask, f=f, key=key, other=other, sig=sig):
            meas = {**f.measurement, key: np.asarray(f.measurement[key])[mask].tolist()}
            if other:
                meas[other] = np.asarray(f.measurement[other])[mask].tolist()
            return meas, (sig[mask].tolist() if np.ndim(f.sigma) else f.sigma)

        gone_m, gone_s = cut(bad)
        added.append(replace(f, id=f"{f.id}~set-aside:{mark_id}", measurement=gone_m, sigma=gone_s, enabled=False,
                             derived_from=[*f.derived_from, f.id, mark_id]))
        if keep.any():
            f.measurement, f.sigma = cut(keep)
        else:
            f.enabled = False
        out.append({"factor": f.id, "type": f.type, "setAside": int(bad.sum()), "kept": int(keep.sum())})
    for f in added:
        graph.add_factor(f)
    return out


def changes(before: list, after: list, *, worse: float = 1.5, floor: float = 1.0) -> dict:
    """Each factor's chi-squared per row before and after (``residuals`` of two solutions, or
    ``graph.residual_rows``), by factor id. ``worse``: the factors whose chi-squared per row rose by the factor
    ``worse`` and stands above ``floor`` afterwards; ``better``: the same the other way; ``added`` and
    ``removed``: ids in one only. ``ok`` is true when nothing got worse."""
    def per_row(rows):
        return {r["id"]: (r["chi2"] / max(r["dof"], 1), r) for r in rows if r.get("enabled")}
    a, b = per_row(before), per_row(after)
    rows = [{"id": i, "type": b[i][1]["type"], "nodes": b[i][1]["nodes"], "before": a[i][0], "after": b[i][0]}
            for i in a if i in b]
    return {"factors": rows,
            "worse": [r for r in rows if r["after"] > worse * r["before"] and r["after"] > floor],
            "better": [r for r in rows if r["before"] > worse * r["after"] and r["before"] > floor],
            "added": sorted(set(b) - set(a)), "removed": sorted(set(a) - set(b)),
            "ok": not any(r["after"] > worse * r["before"] and r["after"] > floor for r in rows)}
