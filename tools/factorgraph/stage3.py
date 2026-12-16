"""Stage 3 of the staged alignment: what the residuals ask for (spec "Camera models and staged alignment", stage 3,
"Model tests").

    kept, tested, g = stage3.test_unknowns(graph, "cal/d750", assignment=None)

After stages 1 and 2 a calibration's pictures may still misfit in a way pose and focal length cannot absorb. Stage 3
adds the calibration's unknowns one at a time, in ``ORDER`` (a preference for exploring, not a ranking of truth),
and keeps each only when it pays:

1. **BIC**: ``2 (cost with - cost without) + k ln n`` below ``BIC_PAYS``, n the pixel rows through the calibration.
2. **Held-out**: with at least ``HELD_OUT_MIN`` pixel rows, the picture's quadrants are held out in turn (whole
   regions, never single points: neighbours share their errors), each model solved on the rest, and the held-out
   rows' cost summed. The unknown is kept only when that cost is lower with it.

The unknowns are ``graph.INTRINSICS``: the principal point (a perspective-corrected or tilt-shift picture: verticals
straightened is a level camera with its principal point shifted), the aspect, and radial distortion. A free
homography is never an unknown (it trades with rotation and focal length); the effective projective camera for a
general warp is not built yet.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from tools.factorgraph import graph as G

#: the order unknowns are tried in (architecture first: the principal point; spec stage 3)
ORDER = ("principalPoint", "aspect", "distortion")
#: an unknown pays when its BIC difference is below this (positive evidence, Kass and Raftery)
BIC_PAYS = -2.0
#: pixel rows needed before held-out regions confirm a BIC decision
HELD_OUT_MIN = 48
#: the residuals ask for stage 3 when a calibration's pixel rows fit worse than this (chi-squared per row, at the
#: stated sigmas): a picture that already fits as well as its sigmas say has nothing for an unknown to explain
ASKS = 2.0


def pixel_factors(graph: G.Graph, cal: str, assignment=None) -> list:
    """The reprojections seen through calibration ``cal`` under the assignment."""
    return [f for f in G.active_factors(graph, assignment) if f.type == "reprojection"
            and (f.camera or {}).get("calibration") == cal]


def _with(graph: G.Graph, cal: str, names) -> G.Graph:
    g = copy.copy(graph)
    g.intrinsics = {**graph.intrinsics, cal: tuple(names)}
    if not names:
        g.intrinsics.pop(cal)
    g.free_focal = set(graph.free_focal) | {cal}
    return g


def _values(graph: G.Graph, sol: G.Solution) -> dict:
    out = {}
    for nid, e in sol.estimates.items():
        if "R" in e:
            out[nid] = (np.asarray(e["R"], float), np.asarray(e["c"], float))
        elif "p" in e:
            out[nid] = np.asarray(e["p"], float)
        else:
            out[nid] = np.asarray(e["v"], float)
    return out


def _quadrants(factors: list) -> list:
    """The pixel factors split by the picture's quadrant around the K's principal point."""
    out = [[], [], [], []]
    for f in factors:
        K = np.asarray(f.K, float)
        u, v = (float(x) for x in f.measurement)
        out[(u >= K[0, 2]) + 2 * (v >= K[1, 2])].append(f)
    return [q for q in out if q]


def held_out_cost(graph: G.Graph, cal: str, assignment=None, *, max_iterations: int = 200) -> float:
    """Each quadrant's pixel rows held out in turn, the model solved on the rest, the held-out rows' cost summed."""
    total = 0.0
    for quad in _quadrants(pixel_factors(graph, cal, assignment)):
        ids = {f.id for f in quad}
        g = copy.deepcopy(graph)
        for f in g.factors:
            if f.id in ids:
                f.enabled = False
        sol = G.solve(g, max_iterations=max_iterations, marquardt=True, assignment=assignment)
        for f in g.factors:
            if f.id in ids:
                f.enabled = True
        rows = G.residual_rows(g, _values(g, sol), assignment=assignment)
        total += 0.5 * sum(r["chi2"] for r in rows if r["id"] in ids)
    return total


def test_unknowns(graph: G.Graph, cal: str, *, assignment=None, max_iterations: int = 200,
                  order=ORDER) -> tuple[list, list, G.Graph]:
    """Stage 3 for one calibration: the unknowns kept, each one tested (cameras 1.1 ``cameraModel.tested``
    entries), and the graph with the kept ones free."""
    if cal not in graph.camera_models:
        raise ValueError(f"no calibration {cal!r} in the graph")
    n = sum(2 for _ in pixel_factors(graph, cal, assignment))
    if n == 0:
        raise ValueError(f"{cal}: no pixel is seen through it under {assignment or 'the graph'}")
    kept = list(G.intrinsics_of(graph, cal))
    base = _with(graph, cal, kept)
    sol = G.solve(base, max_iterations=max_iterations, marquardt=True, assignment=assignment)
    tested = []
    for unk in order:
        if unk in kept:
            continue
        trial = _with(graph, cal, [*kept, unk])
        sol2 = G.solve(trial, max_iterations=max_iterations, marquardt=True, assignment=assignment)
        d_bic = 2.0 * (float(sol2.cost) - float(sol.cost)) + G.INTRINSICS[unk] * math.log(n)
        entry = {"unknown": unk, "kept": False, "test": "bic", "deltaBic": round(d_bic, 6)}
        pays = d_bic < BIC_PAYS
        if pays and n >= HELD_OUT_MIN:
            with_ = held_out_cost(trial, cal, assignment, max_iterations=max_iterations)
            without = held_out_cost(base, cal, assignment, max_iterations=max_iterations)
            entry.update(test="held-out", heldOutCost=round(with_, 6))
            pays = with_ < without
        entry["kept"] = bool(pays)
        tested.append(entry)
        if pays:
            kept, base, sol = [*kept, unk], trial, sol2
    if "projective" not in kept and asks(base, cal, sol) > ASKS:
        # no named edit explains it: the effective projective camera, which takes in the principal point and aspect
        names = [n for n in kept if n == "distortion"] + ["projective"]
        trial = _with(graph, cal, names)
        sol2 = G.solve(trial, max_iterations=max_iterations, marquardt=True, assignment=assignment)
        dk = G.INTRINSICS["projective"] - sum(G.INTRINSICS[n] for n in kept if n in ("principalPoint", "aspect"))
        d_bic = 2.0 * (float(sol2.cost) - float(sol.cost)) + dk * math.log(n)
        entry = {"unknown": "projective", "kept": False, "test": "bic", "deltaBic": round(d_bic, 6)}
        pays = d_bic < BIC_PAYS
        if pays and n >= HELD_OUT_MIN:
            with_ = held_out_cost(trial, cal, assignment, max_iterations=max_iterations)
            without = held_out_cost(base, cal, assignment, max_iterations=max_iterations)
            entry.update(test="held-out", heldOutCost=round(with_, 6))
            pays = with_ < without
        entry["kept"] = bool(pays)
        tested.append(entry)
        if pays:      # it takes in the principal point and the aspect: those are no longer kept on their own
            for t in tested[:-1]:
                if t["unknown"] in ("principalPoint", "aspect"):
                    t["kept"] = False
            kept, base = names, trial
    return kept, tested, base


def asks(graph: G.Graph, cal: str, sol: G.Solution) -> float:
    """The chi-squared per pixel row through ``cal`` in a solve: what stage 3 is asked by (``ASKS``)."""
    ids = {f.id for f in pixel_factors(graph, cal, (sol.settings or {}).get("assignment"))}
    rows = [r for r in sol.residuals if r.get("id") in ids and r.get("enabled")]
    n = sum(r["dof"] for r in rows)
    return sum(r["chi2"] for r in rows) / n if n else 0.0


def common(graph: G.Graph) -> G.Graph:
    """The graph with only the evidence that holds under every hypothesis (no factor under a ``when``): what the
    picture's model is tested on, so no one hypothesis's placing bends it, and a hypothesis turned away for a
    misfit the model explains comes back when the stages run again (spec "Reopening")."""
    g = copy.copy(graph)
    g.factors = [f for f in graph.factors if not f.when]
    g.choices = {}
    return g


def run(graph: G.Graph, *, force: bool | None = None, max_iterations: int = 200,
        assignment: dict | None = None) -> tuple:
    """Stage 3 over every free calibration that pixels are seen through, on the evidence common to every hypothesis
    (``common``): ``(graph with the kept unknowns free, {cal: {"kept", "tested", "asked"}})``. ``force``: True
    tests every one, False none, None those whose residuals ask (``ASKS``). A calibration with its focal length fixed
    is not opened here: stage 1 decides that. ``assignment``: a reopening, under one hypothesis with its own
    placing evidence (spec "Reopening"); the unknowns already free stay kept, and only the others are tested."""
    base = graph if assignment else common(graph)
    act = G.active_factors(base, assignment)
    # a pinhole held by a K: a calibration seen through the full camera model (another projection, distortion, a
    # turned or warped picture) keeps its stated numbers
    cals = [c for c in G.free_calibrations(base, act) if pixel_factors(base, c, assignment)
            and not any(f.K is None or G.general_model(base, c, f.camera.get("imageGeometry"))
                        for f in pixel_factors(base, c, assignment))]
    if force is False or not cals:
        return graph, {}
    sol = G.solve(base, max_iterations=max_iterations, marquardt=True, assignment=assignment)
    out, g = {}, base
    for cal in cals:
        asked = asks(base, cal, sol)
        if force is None and asked <= ASKS:
            continue
        kept, tested, g = test_unknowns(g, cal, assignment=assignment, max_iterations=max_iterations)
        out[cal] = {"kept": kept, "tested": tested, "asked": round(asked, 6)}
    if not out:
        return graph, {}
    full = copy.copy(graph)
    full.intrinsics = dict(g.intrinsics)
    full.free_focal = set(graph.free_focal) | set(out)
    return full, out


def calibration(graph: G.Graph, cal: str, sol: G.Solution) -> dict:
    """The calibration as a cameras 1.0 ``calibration`` with what the solve found: its focal length and stage 3's
    unknowns (the principal point moved, fy from the aspect, Brown-Conrady k1 and k2)."""
    c = copy.deepcopy(graph.camera_models[cal][2])
    if cal in sol.estimates:
        key = G._scale_key(c)
        c[key] = [float(v) for v in sol.estimates[cal][key]]
    e = sol.estimates.get(G.intrinsics_id(cal))
    if e is None:
        return c
    i, v = 0, np.asarray(e["v"], float)
    for n in e["names"]:
        if n in ("principalPoint", "projective"):
            c["principalPx"] = [float(c["principalPx"][0] + v[i]), float(c["principalPx"][1] + v[i + 1])]
        if n == "aspect":
            c["focalPx"] = [c["focalPx"][0], float(c["focalPx"][1] * (1.0 + v[i]))]
        elif n == "projective":
            c["focalPx"] = [c["focalPx"][0], float(c["focalPx"][1] * (1.0 + v[i + 2]))]
        elif n == "distortion":
            c["distortion"] = {"model": "brown-conrady", "coeffs": [float(v[i]), float(v[i + 1]), 0.0, 0.0, 0.0]}
        i += G.INTRINSICS[n]
    return c


def image_geometry(graph: G.Graph, cal: str, geo: dict, sol: G.Solution) -> dict:
    """The picture's ``imageGeometry`` with a kept projective camera's warp appended as a ``warp`` op: its skew, on
    the working picture's pixels (the principal point and the aspect are in the calibration)."""
    geo = copy.deepcopy(geo)
    e = sol.estimates.get(G.intrinsics_id(cal))
    if e is None or "projective" not in e["names"]:
        return geo
    i = sum(G.INTRINSICS[n] for n in e["names"][:e["names"].index("projective")])
    skew = float(np.asarray(e["v"], float)[i + 3])
    c = calibration(graph, cal, sol)
    (fx, fy), (cx, cy) = c["focalPx"], c["principalPx"]
    f = next(f for f in graph.factors if f.type == "reprojection" and (f.camera or {}).get("calibration") == cal)
    K = np.asarray(f.K, float)
    resize = K[0, 0] / float(graph.camera_models[cal][2]["focalPx"][0])
    # in working pixels: u' = u + fx s (v - cy) / fy, the skew about the principal point's row
    a = resize * fx * skew / (resize * fy)
    cyw = K[1, 2] + resize * (cy - float(graph.camera_models[cal][2]["principalPx"][1]))
    geo["ops"].append({"op": "warp", "H": [[1.0, a, -a * cyw], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                       "sizePx": list(geo["sizePx"])})
    return geo


def _angle_cost(graph: G.Graph, cal: str, sol: G.Solution) -> float:
    """Half the sum of each reprojection's angle between its pixel's ray and the solved point, in sigmas: the angle
    one pixel sigma spans at that pixel (as stage 0 whitens rays)."""
    from tools.cameras import model as cam_model

    c = calibration(graph, cal, sol)
    total = 0.0
    for f in pixel_factors(graph, cal):
        A, size, geo = G._sensor_to_working(graph, cal, f.camera.get("imageGeometry"))
        pose = sol.estimates[f.nodes[0]]
        cam = cam_model.Camera({"calibration": c, "imageGeometry": geo}, A, size, np.asarray(pose["R"], float),
                               np.asarray(pose["c"], float))
        uv = np.asarray(f.measurement, float)
        sig = float(np.max(np.atleast_1d(f.sigma)))
        o, d = cam.rays(np.array([uv, uv + [sig, 0.0], uv + [0.0, sig]]))
        to = np.asarray(sol.estimates[f.nodes[1]]["p"], float) - o[0]
        ang = math.acos(float(np.clip(d[0] @ to / np.linalg.norm(to), -1.0, 1.0)))
        one = max(math.acos(float(np.clip(d[0] @ d[k], -1.0, 1.0))) for k in (1, 2))
        total += 0.5 * (ang / one) ** 2
    return total


def compare_projections(graph: G.Graph, cal: str, projections, *, max_iterations: int = 200) -> list:
    """The pictures through ``cal`` solved under each projection in ``projections`` (its focal length free, from
    where each projection puts the same field of view), and each fit scored in pixels and in angles: ``[{
    "projection", "pixelCost", "angleCost"}]``, best by pixels first. Spec test 24: both orders agree."""
    from tools.factorgraph import alignment as A

    c0 = graph.camera_models[cal][2]
    width = float(c0["sensorPx"][0])
    fov = 2.0 * math.degrees(math.atan(0.5 * width / float(c0["focalPx"][0]))) if c0["projection"] == "pinhole" \
        else None
    out = []
    for proj in projections:
        g = copy.deepcopy(graph)
        c = copy.deepcopy(c0)
        c["projection"] = proj
        if fov is None:     # carry the stated focal length's field of view from the stated projection over
            half = 0.5 * width / float(c0["focalPx"][0])
            fov_deg = {"fisheye-equidistant": lambda r: 2 * math.degrees(r),
                       "fisheye-equisolid": lambda r: 4 * math.degrees(math.asin(min(r / 2, 1.0))),
                       "fisheye-stereographic": lambda r: 4 * math.degrees(math.atan(r / 2)),
                       "fisheye-orthographic": lambda r: 2 * math.degrees(math.asin(min(r, 1.0)))}[c0["projection"]](half)
        else:
            fov_deg = fov
        f = A._fov_focal(width, min(fov_deg, 179.0) if proj == "pinhole" else fov_deg, proj)
        c["focalPx"] = [f, f * float(c0["focalPx"][1]) / float(c0["focalPx"][0])]
        g.camera_models[cal] = (graph.camera_models[cal][0], graph.camera_models[cal][1], c)
        for fct in g.factors:
            if (fct.camera or {}).get("calibration") == cal:
                fct.K = None
        g.free_focal = set(g.free_focal) | {cal}
        sol = G.solve(g, max_iterations=max_iterations, marquardt=True)
        out.append({"projection": proj, "pixelCost": float(sol.cost), "angleCost": _angle_cost(g, cal, sol)})
    return sorted(out, key=lambda r: r["pixelCost"])
