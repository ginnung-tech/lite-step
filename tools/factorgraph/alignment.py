"""The staged alignment's stage 1 and its answer: paths over the focal length, candidates, hypotheses and the four
outcomes (spec "Camera models and staged alignment", stage 1, "Convergence", "Results are sets of candidates").

    path = alignment.focal_path(graph, "cam", assignment=None)     # stage 1: the fit along log f
    out = alignment.align(graph, round="round-3", solve_version=7)  # every hypothesis, every camera
    out.solutions["cam"]      # a cameras 1.2 ``solution`` (validated)
    out.records               # hypothesis records for ``survey/hypotheses.json`` (``solution.append_hypotheses``)

Every solve is ``graph.solve`` (``lm.py``); this module only decides what to solve and reads the answers:

- **The path** pins the camera's focal length at each sample (a ``focal_prior`` a ten-thousandth of it wide) with
  the evidence's own focal priors left out, since EXIF shades a path and never cuts it. Each sample starts from the
  last one's answer. The path ends where the fit falls off (an evidence end), at a stated bound (a computational end),
  or where the fit no longer changes and the distance grows with f (an infinite end, with an orthographic
  asymptote).
- **A hypothesis** is one assignment of the choices that ``when`` factors name; each is solved whole. Its log mass is
  ``log prior - cost - sum(log sigma) of its own factors' rows + 0.5 log det C`` (Laplace; the constants every
  hypothesis shares are left out). Below 1/1000 of the best, or past ``HYPOTHESIS_CAP``, it is dormant; two that agree
  within their sigmas are merged.
- **A candidate** is a camera's share of an active hypothesis: a path when its focal length's 95 % interval along
  the path is wider than ``log 1.1`` or the path does not end by evidence, else a point (or a region when other
  directions stay free). Its free and observable directions come from the camera's marginal information, in natural
  units (rad, m, log f), against the stated bounds.

- **The scale** of a relative frame (one fixed by a ``gauge_prior``, before a project exists) is in metres when
  evidence states a length; when none does, it is unobservable, and the solve's unit becomes the baseline between
  the gauge's camera and the first other camera with a clear one (a ``scale_gauge``), so distances come out in
  baseline units and the solutions say so (contract ``cameras`` 1.2 ``scale``), never as metres.
- **A project made later** places a relative solve through one similarity (``register``), solved from at least 3
  marked points known in both frames; the evidence is not touched, only the solutions move. Without the marks it is
  unsolved, and says why.

A fisheye walks its path over its own domain of fields of view; an equirectangular or orthographic picture walks
none. An orthographic camera is not searched along its view either (spec, "orthographic: scale; no search over
position along the view"): its position there is free by its nature, a free direction with no range, unless evidence
on its centre (a stated pose) pins it. What this does not do yet (it says so where it
matters): branches of a path split by a jump in the pose, and the ``split`` outcome of a prior's sensitivity.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2 as CHI2

from tools.cameras import solution as SOL
from tools.factorgraph import graph as G
from tools.factorgraph import stage3
from tools.factorgraph import lm, staged  # noqa: F401  (registers scale_gauge)

#: a sample's step along log f (spec: at most 1 % in f)
PATH_STEP = 0.01
#: the starting field of view of a pinhole's search, degrees (not limits: the search widens past them)
FOV_START = (5.0, 100.0)
#: the computational bounds: the narrowest and widest field of view searched, and the farthest distance in scenes
FOV_LIMIT = (0.1, 170.0)
#: a fisheye's own domain (spec test 11): its search starts between 100 and 220 degrees across the sensor's width
#: and runs from 40 degrees to 330 (an orthographic fisheye sees at most a hemisphere: 179)
FISHEYE_FOV_START = (100.0, 220.0)
FISHEYE_FOV_LIMIT = {"fisheye-orthographic": (40.0, 179.0)}
FISHEYE_FOV_LIMIT_DEFAULT = (40.0, 330.0)
#: the projections a path is walked for: a focal length that trades with distance. An equirectangular picture's
#: focal length is its width over 2 pi, and an orthographic one has none: no path (spec test 12)
PATH_PROJECTIONS = ("pinhole", "fisheye-equidistant", "fisheye-equisolid", "fisheye-stereographic",
                    "fisheye-orthographic")
DISTANCE_LIMIT = 1000.0
#: the profile's 95 % interval: half the chi-square quantile of one degree of freedom
PROFILE_95 = 0.5 * 3.841458820694124
#: a path ends by evidence where the fit is this far above its minimum (half the 99.9 % quantile of one dof)
PATH_END = 0.5 * 10.827566170662733
#: the pin's width, relative to the focal length it holds
PIN = 1e-4
#: free when the 95 % interval is wider than: 0.1 rad, this share of the scene, log 1.1
BOUND_ROT, BOUND_SCENE, BOUND_LOGF = 0.1, 0.1, math.log(1.1)
#: active hypotheses per solve, and the share of the best's weight below which one is dormant
HYPOTHESIS_CAP = 32
#: reopenings of stage 3 under the best active hypothesis before a camera that has not settled is non-converged
REOPEN_CAP = 3
DORMANT = 1e-3
#: priors re-solved without (spec "What the priors decided")
DECIDING = ("focal_prior", "place_region", "rotation_prior", "stated_pose", "heading_prior", "camera_geo", "camera_height")
#: the parameters of a candidate, in natural units
PARAMETERS = ["rot.x", "rot.y", "rot.z", "centre.x", "centre.y", "centre.z"]
#: factor types that state metres: any one makes a relative frame's scale observable. A ``place_region`` gives no
#: derivative inside its region, so the numerical test (``scale_information``) alone would miss it
METRIC_TYPES = ("length", "marker_size", "control_prior", "station", "camera_geo", "camera_height", "place_region",
                "line_of_sight")
#: the nodes a change of scale moves (with every camera centre)
POINT_TYPES = ("tie_point", "marker_point", "control_point")
#: a baseline shorter than this share of the scene's depth is no clear one (a hand's shake in a panorama): the spec's
#: "its 95 % interval excludes 0", read from where the solve starts
CLEAR_BASELINE = 0.01


# -- the scale of a relative frame ---------------------------------------------------------------------------------

def _scaled(graph: G.Graph, p: G.Problem, vals: list, origin: np.ndarray, s: float) -> list:
    out = []
    for nid, kind, v in zip(p.ids, p.kinds, vals):
        if kind == "pose":
            out.append((v[0], origin + s * (np.asarray(v[1], float) - origin)))
        elif nid in graph.nodes and graph.nodes[nid].type in POINT_TYPES:
            out.append(origin + s * (np.asarray(v, float) - origin))
        else:
            out.append(v)
    return out


def scale_information(graph: G.Graph, assignment: dict | None = None, *, origin=None) -> float:
    """The evidence's information on the log of the scene's scale (cameras and points moved together about
    ``origin``, the first camera's centre by default), at where the solve starts. A gauge and a regulariser are no
    evidence and are left out. Reprojections never change under it; a length, a control point or a place does."""
    p = G.problem(graph, assignment)
    if origin is None:
        origin = next(np.asarray(v[1], float) for v, k in zip(p.values, p.kinds) if k == "pose")
    keep = [lf for f, lf in zip(p.active, p.factors) if f.kind not in ("gauge", "regulariser")]
    eps = 1e-5
    up, down = (_scaled(graph, p, p.values, origin, math.exp(e)) for e in (eps, -eps))
    info = 0.0
    for lf in keep:
        d = (lm._whitened(lf, up, False)[0] - lm._whitened(lf, down, False)[0]) / (2 * eps)
        info += float(d @ d)
    return info


def relative_scale(graph: G.Graph, assignment: dict | None = None) -> tuple[G.Graph, dict, str]:
    """The solve's frame and its scale: ``(graph to solve, cameras 1.2 scale, frame kind)``. A frame fixed by a
    ``gauge_prior`` is ``relative``; its scale is ``metres`` when evidence states a length. When none does, the graph
    returned is a copy with every camera and point moved so that the baseline from the gauge's camera to the first
    other camera with a clear one is 1, held there by a ``scale_gauge``; with no clear baseline (every picture from
    one place) nothing is added and the scale says why."""
    p = G.problem(graph, assignment)
    gauges = [f for f in p.active if f.type == "gauge_prior"]
    if not gauges:
        return graph, {"kind": "metres"}, "project"
    if any(f.type in METRIC_TYPES for f in p.active):
        return graph, {"kind": "metres"}, "relative"
    cam0 = gauges[0].nodes[0]
    c0 = np.asarray(graph.nodes[cam0].value["c"], float)
    info = scale_information(graph, assignment, origin=c0)
    if info > 0 and 1.96 / math.sqrt(info) <= BOUND_LOGF:
        return graph, {"kind": "metres"}, "relative"
    seen = {f.nodes[1] for f in p.active if f.type == "reprojection" and f.nodes[0] == cam0}
    pts = [G.node_value(graph.nodes[n]) for n in seen if n in graph.nodes and graph.nodes[n].type in POINT_TYPES]
    depth = float(np.median([np.linalg.norm(np.asarray(q, float) - c0) for q in pts])) if pts else 0.0
    cams = [n for n, node in graph.nodes.items() if node.type == "camera_pose" and n != cam0]
    clear = [n for n in cams if depth and np.linalg.norm(np.asarray(graph.nodes[n].value["c"], float) - c0)
             > CLEAR_BASELINE * depth]
    if not clear:
        return graph, {"kind": "unobservable", "baseline": None,
                       "why": "no evidence states a length, and no camera has a clear baseline from "
                              f"{cam0}: the points' depths are unobservable"}, "relative"
    cam1 = clear[0]
    s = 1.0 / float(np.linalg.norm(np.asarray(graph.nodes[cam1].value["c"], float) - c0))
    g = copy.deepcopy(graph)
    for node in g.nodes.values():
        if node.type == "camera_pose":
            node.value = {**node.value, "c": (c0 + s * (np.asarray(node.value["c"], float) - c0)).tolist()}
        elif node.type in POINT_TYPES:
            node.value = {**node.value, "p": (c0 + s * (np.asarray(node.value["p"], float) - c0)).tolist()}
    g.add_factor(G.Factor("gauge/scale", "scale_gauge", [cam0, cam1], 1.0, 1e-6,
                          f"the relative frame's unit: the baseline from {cam0} to {cam1} is 1", kind="gauge"))
    return g, {"kind": "unobservable", "baseline": [cam0, cam1],
               "why": f"no evidence states a length: distances are in units of the {cam0}-{cam1} baseline"}, "relative"


# -- what a camera is seen through ---------------------------------------------------------------------------------

def camera_model(graph: G.Graph, cam: str) -> tuple[str | None, str | None, list | None]:
    """The calibration and image geometry a camera's reprojections name, and their K: ``(cal, geo, K)``.
    ``(None, None, K)`` for a 1.0 graph whose reprojections carry K alone; all None for a camera seen by none."""
    for f in graph.factors:
        if f.type == "reprojection" and f.nodes[0] == cam:
            cm = f.camera or {}
            return cm.get("calibration"), cm.get("imageGeometry"), f.K
    return None, None, None


def scene_size(graph: G.Graph, cam: str) -> float:
    """The size of what a camera sees: the diagonal of its reprojected points' box (10 m when it sees none)."""
    ids = {f.nodes[1] for f in graph.factors if f.type == "reprojection" and f.nodes[0] == cam}
    pts = [G.node_value(graph.nodes[i]) for i in ids if i in graph.nodes]
    if len(pts) < 2:
        return 10.0
    P = np.asarray(pts, float)
    return float(max(np.linalg.norm(P.max(0) - P.min(0)), 1e-3))


def _fov_focal(width: float, fov_deg: float, projection: str = "pinhole") -> float:
    """The focal length that puts a field of view ``fov_deg`` across ``width`` pixels: half the width over the
    projection's radius at half the angle."""
    t = math.radians(fov_deg) / 2
    r = {"pinhole": math.tan, "fisheye-equidistant": lambda a: a, "fisheye-equisolid": lambda a: 2 * math.sin(a / 2),
         "fisheye-stereographic": lambda a: 2 * math.tan(a / 2), "fisheye-orthographic": math.sin}[projection](t)
    return 0.5 * width / r


# -- stage 1: the path ---------------------------------------------------------------------------------------------

@dataclass
class Path:
    cal: str
    samples: list           # [{"focalPx", "R", "centreM", "cost", "converged"}], by focal length
    ends: list              # two pathEnd dicts: the short and the long end
    best: int               # the sample with the least cost
    interval: tuple         # the focal lengths whose fit is within PROFILE_95 of the best
    likely: list = field(default_factory=list)

    @property
    def bounded(self) -> bool:
        return all(e["kind"] == "evidence" for e in self.ends)

    @property
    def log_width(self) -> float:
        return math.log(self.interval[1] / self.interval[0])

    def doc(self) -> dict:
        d = {"samples": [{k: s[k] for k in ("focalPx", "R", "centreM", "cost")} for s in self.samples],
             "ends": self.ends}
        if self.likely:
            d["likely"] = self.likely
        return d


def _set_start(g: G.Graph, sol: G.Solution) -> None:
    for nid, est in sol.estimates.items():
        if nid in g.nodes:
            g.nodes[nid].value = {k: np.asarray(v).tolist() for k, v in est.items()}
        elif nid in g.camera_models:
            g.focal_start[nid] = float(est["v"][0])


def focal_path(graph: G.Graph, cam: str, *, assignment: dict | None = None, step: float = PATH_STEP,
               fov_start: tuple = FOV_START, size: float | None = None, max_iterations: int = 100,
               start: G.Solution | None = None) -> Path:
    """Stage 1 for a pinhole or fisheye camera: its pose at each focal length along log f, the fit at each, and how
    the path ends. Starts at ``start``'s focal length (default the calibration's stated one) and walks both ways, a
    fisheye over its own domain of fields of view (``FISHEYE_FOV_START``)."""
    cal, _, _ = camera_model(graph, cam)
    if cal is None:
        raise ValueError(f"{cam}: no reprojection through a camera model; a path needs its calibration")
    model = graph.camera_models[cal][2]
    proj = model["projection"]
    if proj not in PATH_PROJECTIONS:
        raise ValueError(f"{cal}: a {proj} picture has no path (its focal length does not trade with distance)")
    if proj != "pinhole":
        fov_start = FISHEYE_FOV_START if fov_start == FOV_START else fov_start
    limit = FOV_LIMIT if proj == "pinhole" else FISHEYE_FOV_LIMIT.get(proj, FISHEYE_FOV_LIMIT_DEFAULT)
    fov_start = (max(fov_start[0], limit[0]), min(fov_start[1], limit[1]))
    width = float(model["sensorPx"][0])
    size = size or scene_size(graph, cam)
    centre = _scene_centre(graph, cam)
    g = copy.deepcopy(graph)
    lens = [f for f in g.factors if f.type == "focal_prior" and f.nodes[0] == cal]
    g.factors = [f for f in g.factors if not (f.type == "focal_prior" and f.nodes[0] == cal)]
    pin = G.Factor("path/pin", "focal_prior", [cal], 1.0, 1.0, "the path's focal length", kind="prior")
    g.factors.append(pin)
    f_lo, f_hi = _fov_focal(width, fov_start[1], proj), _fov_focal(width, fov_start[0], proj)
    f_min, f_max = _fov_focal(width, limit[1], proj), _fov_focal(width, limit[0], proj)
    f0 = float(start.estimates[cal]["v"][0]) if start is not None and cal in start.estimates else float(model["focalPx"][0])
    f0 = min(max(f0, f_lo), f_hi)
    if start is not None:
        _set_start(g, start)

    def at(f: float) -> dict:
        pin.measurement, pin.sigma = f, PIN * f
        g.focal_start[cal] = f
        sol = G.solve(g, max_iterations=max_iterations, marquardt=True, assignment=assignment)
        _set_start(g, sol)
        est = sol.estimates[cam]
        return {"focalPx": f, "R": est["R"].tolist(), "centreM": est["c"].tolist(),
                "cost": max(float(sol.cost), 0.0), "converged": bool(sol.converged),
                "distance": float(np.linalg.norm(est["c"] - centre))}

    first = at(f0)
    snapshot = {n: copy.deepcopy(v.value) for n, v in g.nodes.items()}, dict(g.focal_start)
    walks = {}
    for sign in (+1, -1):
        g_nodes, g_focal = snapshot
        for n, v in g_nodes.items():
            g.nodes[n].value = copy.deepcopy(v)
        g.focal_start.update(g_focal)
        out, f, best = [first], f0, first["cost"]
        end = None
        while end is None:
            f = f * (1 + step) if sign > 0 else f / (1 + step)
            s = at(f)
            out.append(s)
            best = min(best, s["cost"])
            inside = f_lo <= f <= f_hi
            if s["cost"] - best > PATH_END and (not inside or s["cost"] - best > 10 * PATH_END):
                end = {"kind": "evidence", "focalPx": f}
            elif sign > 0 and (f >= f_max or s["distance"] > DISTANCE_LIMIT * size):
                end = {"kind": "computational", "focalPx": f}
            elif sign < 0 and f <= f_min:
                end = {"kind": "computational", "focalPx": f}
            elif sign > 0 and proj == "pinhole" and _asymptote(out):
                end = {"kind": "infinite", "focalPx": None, "asymptote": "orthographic"}
        walks[sign] = (out, end)
    samples = list(reversed(walks[-1][0][1:])) + walks[+1][0]
    costs = np.array([s["cost"] for s in samples])
    b = int(np.argmin(costs))
    near = [s["focalPx"] for s, c in zip(samples, costs) if c - costs[b] <= PROFILE_95]
    likely = []
    for lf in lens:
        lo, hi = lf.measurement - 2 * lf.sigma, lf.measurement + 2 * lf.sigma
        likely.append({"focalPx": [max(lo, 1e-6), hi], "from": lf.source, "sigma": float(lf.sigma)})
    return Path(cal, samples, [walks[-1][1], walks[+1][1]], b, (min(near), max(near)), likely)


def _scene_centre(graph: G.Graph, cam: str) -> np.ndarray:
    ids = {f.nodes[1] for f in graph.factors if f.type == "reprojection" and f.nodes[0] == cam}
    pts = [G.node_value(graph.nodes[i]) for i in ids if i in graph.nodes]
    return np.mean(np.asarray(pts, float), axis=0) if pts else np.zeros(3)


def _asymptote(samples: list) -> bool:
    """The fit has stopped changing over the last doubling of f, and the distance has doubled with it."""
    last = samples[-1]
    half = [s for s in samples if s["focalPx"] <= last["focalPx"] / 2]
    if not half:
        return False
    h = half[-1]
    ratio = last["distance"] / max(h["distance"], 1e-12)
    flat = abs(last["cost"] - h["cost"]) < 0.01 * PROFILE_95
    return flat and 1.8 < ratio * h["focalPx"] / last["focalPx"] * 2 < 2.2


# -- a camera's directions -----------------------------------------------------------------------------------------

def _values(p: G.Problem, sol: G.Solution) -> list:
    out = []
    for nid, kind in zip(p.ids, p.kinds):
        est = sol.estimates[nid]
        if kind == "pose":
            out.append((np.asarray(est["R"], float), np.asarray(est["c"], float)))
        elif "p" in est:
            out.append(np.asarray(est["p"], float))
        else:
            out.append(np.asarray(est["v"], float))
    return out


def marginal_information(graph: G.Graph, sol: G.Solution, cam: str, *, assignment=None, leave_out=()) -> tuple:
    """The camera's information (with its free calibration's focal length, as log f) from the evidence, the rest of
    the unknowns marginalised: ``(H, parameters)`` in natural units (project-frame rotation, metres, log f).
    ``leave_out``: factor ids not counted (a regulariser never is)."""
    p = G.problem(graph, assignment)
    keep = [i for i, f in enumerate(p.active) if f.kind != "regulariser" and f.id not in leave_out]
    H, o = lm.information(p.kinds, _values(p, sol), [p.factors[i] for i in keep])
    H = H.toarray() if hasattr(H, "toarray") else np.asarray(H, float)
    pos = {nid: i for i, nid in enumerate(p.ids)}
    cal, _, _ = camera_model(graph, cam)
    ids = [cam] + ([cal] if cal in p.free else [])
    idx = np.concatenate([np.arange(o[pos[n]], o[pos[n] + 1]) for n in ids])
    rest = np.setdiff1d(np.arange(H.shape[0]), idx)
    Hm = H[np.ix_(idx, idx)]
    if rest.size:
        Hm = Hm - H[np.ix_(idx, rest)] @ np.linalg.pinv(H[np.ix_(rest, rest)], hermitian=True) @ H[np.ix_(rest, idx)]
    R = np.asarray(sol.estimates[cam]["R"], float)
    J = np.zeros((len(idx), len(idx)))          # tangent -> natural
    J[:3, :3], J[3:6, 3:6] = R, R
    if len(ids) == 2:
        J[6, 6] = 1.0 / float(sol.estimates[cal]["v"][0])
    Ji = np.linalg.inv(J)
    Hn = Ji.T @ Hm @ Ji
    return 0.5 * (Hn + Hn.T), PARAMETERS + (["logFocal"] if len(ids) == 2 else [])


def _extent(m: dict, c: np.ndarray, axis: np.ndarray, frame: str | None) -> float | None:
    """How far the centre can move along ``axis`` and stay as far in the region as it is (a solve leaves it on the
    edge, a hair outside), or None when it never leaves (or the region is in another frame)."""
    if frame is not None:
        return None
    held = staged.region_distance(m, c) + 1e-6
    t = 0.01
    while staged.region_distance(m, c + t * axis) <= held:
        t *= 2.0
        if t > 1e4:
            return None
    lo, hi = t / 2.0 if t > 0.01 else 0.0, t
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if staged.region_distance(m, c + mid * axis) <= held else (lo, mid)
    return lo


def region_information(graph: G.Graph, cam: str, sol: G.Solution, assignment=None) -> np.ndarray:
    """What the placing regions holding the camera say about its centre that its information at one point cannot:
    a region is flat inside, so along each project axis on which a region the camera stands in is w wide, the
    centre is spread uniformly over w, information 12 / w^2 (the variance of a uniform spread). 3 x 3, metres."""
    c = np.asarray(sol.estimates[cam]["c"], float)
    H = np.zeros((3, 3))
    for f in G.active_factors(graph, assignment):
        if f.type != "place_region" or f.nodes[0] != cam or f.measurement.get("shape") == "excluded":
            continue
        if staged.region_distance(f.measurement, c) > max(float(np.max(f.sigma)), staged.REGION_EDGE):
            continue                             # outside it: its slope is in the information already
        for k in range(3):
            e = np.eye(3)[k]
            a, b = _extent(f.measurement, c, e, f.frame), _extent(f.measurement, c, -e, f.frame)
            if a is not None and b is not None and a + b > 0:
                H[k, k] = max(H[k, k], 12.0 / (a + b) ** 2)
    return H


def split_free(H: np.ndarray) -> np.ndarray:
    """An effective projective camera's information: its centre is determined, but which rotation and focal length
    (and so which warp) is the physical split is not (spec stage 3). The rotation and log f are marginalised out
    and left with no information, so ``directions`` reports them free, with no range."""
    H = np.asarray(H, float)
    c = np.arange(3, 6)
    rf = np.setdiff1d(np.arange(H.shape[0]), c)
    out = np.zeros_like(H)
    out[np.ix_(c, c)] = H[np.ix_(c, c)] - H[np.ix_(c, rf)] @ np.linalg.pinv(H[np.ix_(rf, rf)], hermitian=True) \
        @ H[np.ix_(rf, c)]
    return out


def directions(H: np.ndarray, size: float) -> tuple[list, list, np.ndarray | None]:
    """Observable and free directions of a natural-unit information ``H`` against the stated bounds, and the
    covariance when every direction is observed."""
    n = H.shape[0]
    D = np.array([BOUND_ROT] * 3 + [BOUND_SCENE * size] * 3 + [BOUND_LOGF] * (n - 6))
    Hs = D[:, None] * H * D[None, :]
    mu, U = np.linalg.eigh(Hs)
    top = max(float(mu.max()), 1e-300)
    observable, free = [], []
    for m, u in zip(mu, U.T):
        v = D * u
        norm = float(np.linalg.norm(v))
        vec = (v / norm).tolist()
        if m <= 1e-10 * top or m <= 1e-14:
            free.append({"vector": vec, "range": None})
            continue
        sigma = norm / math.sqrt(m)
        if 1.96 / math.sqrt(m) > 1.0:
            free.append({"vector": vec, "sigma": sigma, "range": [-1.96 * sigma, 1.96 * sigma]})
        else:
            observable.append({"vector": vec, "sigma": sigma})
    C = None
    if not any(d["range"] is None for d in free):
        try:
            C = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            C = None
    return observable, free, C


def _centre_sigma(H: np.ndarray) -> float | None:
    try:
        C = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    ev = np.linalg.eigvalsh(0.5 * (C[3:6, 3:6] + C[3:6, 3:6].T))
    if not np.all(np.isfinite(ev)) or ev.min() < -1e-9 * max(abs(ev.max()), 1.0):
        return None
    return float(math.sqrt(max(ev.max(), 0.0)))


# -- hypotheses ----------------------------------------------------------------------------------------------------

@dataclass
class Hypothesis:
    id: str
    assignment: dict
    refs: list                      # the when-factors active under it: the evidence that defines it
    solution: G.Solution
    log_mass: float
    nullity: int = 0
    weight: float | None = None
    support: float = 0.0
    status: str = "active"
    reason: str | None = None
    into: str | None = None


def assignments(graph: G.Graph) -> list[dict]:
    """Every assignment of the choices the ``when`` factors name (one empty assignment when none do)."""
    used = sorted({c for f in graph.factors for c in (f.when or {})})
    for c in used:
        if c not in graph.choices:
            raise ValueError(f"a factor holds under choice {c!r}, which the graph does not hold")
    values = [[v["id"] for v in graph.choices[c][1]["values"]] for c in used]
    return [dict(zip(used, combo)) for combo in itertools.product(*values)] if used else [{}]


def _prior(graph: G.Graph, a: dict) -> float:
    lp = 0.0
    for c, v in a.items():
        lp += math.log(next(x["prior"] for x in graph.choices[c][1]["values"] if x["id"] == v))
    return lp


def _information(graph: G.Graph, a: dict, sol: G.Solution) -> np.ndarray:
    p = G.problem(graph, a or None)
    keep = [lf for lf, f in zip(p.factors, p.active) if f.kind != "regulariser"]
    H, _ = lm.information(p.kinds, _values(p, sol), keep)
    return H.toarray() if hasattr(H, "toarray") else np.asarray(H, float)


def _log_mass(graph: G.Graph, a: dict, sol: G.Solution) -> tuple[float, int]:
    """The hypothesis's log mass (Laplace), and how many directions its evidence leaves free. A region prior is
    flat inside its region, so a camera placed only by regions has free directions; the determinant is then taken
    over the observed ones (masses compare only between hypotheses with as many free directions)."""
    ev = np.linalg.eigvalsh(_information(graph, a, sol))
    top = max(float(ev.max()), 1e-300)
    seen = ev[ev > 1e-9 * top]
    norm = 0.0
    for f in G.active_factors(graph, a or None):
        if f.when:
            sig = np.broadcast_to(np.asarray(G.row_sigma(f), float), (G._dim(f),))
            norm += float(np.log(sig).sum())
    return _prior(graph, a) - float(sol.cost) - norm - 0.5 * float(np.log(seen).sum()), int(ev.size - seen.size)


def _agree(graph: G.Graph, x: Hypothesis, y: Hypothesis) -> bool:
    """Two hypotheses whose cameras, free focal lengths and other numbers (a clock, a place, a heading, the sun's
    angles: every vector node) agree within their sigmas. Points are not compared: they follow the cameras."""
    for nid, node in graph.nodes.items():
        if node.type in G.SCALAR_NODES and nid in x.solution.estimates and nid in y.solution.estimates:
            vx, vy = (np.asarray(h.solution.estimates[nid]["v"], float) for h in (x, y))
            cs = [h.solution.covariance.get(nid) for h in (x, y)]
            tol = max(math.sqrt(max(float(np.max(np.diag(np.atleast_2d(c)))), 0.0)) for c in cs) \
                if all(c is not None for c in cs) else 1e-6 * (1.0 + float(np.max(np.abs(vx))))
            if float(np.max(np.abs(vx - vy))) > tol:
                return False
        if node.type != "camera_pose":
            continue
        cx, cy = x.solution.covariance.get(nid), y.solution.covariance.get(nid)
        if cx is None or cy is None:
            return False
        sig_c = max(math.sqrt(max(np.linalg.eigvalsh(c[3:, 3:]).max(), 0.0)) for c in (cx, cy))
        sig_r = max(math.sqrt(max(np.linalg.eigvalsh(c[:3, :3]).max(), 0.0)) for c in (cx, cy))
        ex, ey = x.solution.estimates[nid], y.solution.estimates[nid]
        if np.linalg.norm(ex["c"] - ey["c"]) > max(sig_c, 1e-9):
            return False
        if np.linalg.norm(lm.so3_log(ex["R"].T @ ey["R"])) > max(sig_r, 1e-12):
            return False
    for cid in x.solution.estimates:
        if cid in graph.camera_models and cid in y.solution.estimates:
            fx, fy = float(x.solution.estimates[cid]["v"][0]), float(y.solution.estimates[cid]["v"][0])
            s = max(math.sqrt(float(x.solution.covariance.get(cid, np.zeros((1, 1)))[0, 0])),
                    math.sqrt(float(y.solution.covariance.get(cid, np.zeros((1, 1)))[0, 0])))
            if abs(fx - fy) > max(s, 1e-9):
                return False
    return True


def impossible(graph: G.Graph, a: dict, sol: G.Solution) -> str | None:
    """Why a solved hypothesis is impossible, or None: a camera standing inside a verified solid (beyond its
    accuracy) of a layer its line-of-sight evidence reads, at that evidence's date; or a focal length outside its
    domain (not positive). A line cut by verified geometry is not this: it lowers the fit, and the hypothesis is
    dormant (a block can later be marked incomplete, test 29)."""
    for cid, e in sol.estimates.items():
        if cid in graph.camera_models and not (np.all(np.isfinite(e["v"])) and float(e["v"][0]) > 0):
            return f"the focal length of {cid} is {float(e['v'][0]):.4g} px, outside its domain"
    for f in G.active_factors(graph, a or None):
        if f.type != "line_of_sight" or f.nodes[0] not in sol.estimates:
            continue
        layer = staged.standing(f.measurement["layer"])
        on = staged._date(f.measurement.get("date"), f"factor {f.id}: date")
        c = np.asarray(sol.estimates[f.nodes[0]]["c"], float)
        for it in layer.items.values():
            if it.kind == "solid" and staged.cuts(it, on):
                d = staged.depth_in(it, c, layer)
                if d > 0:
                    return (f"{f.nodes[0]} stands {d:.3g} m inside {it.id} (verified, in {layer.name}), beyond its "
                            f"accuracy of {it.accuracy:.3g} m")
    return None


def solve_hypotheses(graph: G.Graph, *, max_iterations: int = 200, cap: int = HYPOTHESIS_CAP) -> list[Hypothesis]:
    """Each assignment solved whole, weighed, and given its status (active, dormant, merged, excluded)."""
    hs = []
    for a in assignments(graph):
        sol = G.solve(graph, max_iterations=max_iterations, marquardt=True, assignment=a or None)
        refs = sorted(f.id for f in G.active_factors(graph, a or None) if f.when)
        mass, nullity = _log_mass(graph, a, sol)
        hs.append(Hypothesis(SOL.hypothesis_id(a, refs), a, refs, sol, mass, nullity))
    out = hs
    for h in hs:                              # an impossible one is out of the weighing, whatever its fit
        why = impossible(graph, h.assignment, h.solution)
        if why is not None:
            h.status, h.reason, h.weight, h.support = "excluded", why, None, 0.0
    hs = [h for h in hs if h.status != "excluded"]
    if not hs:
        return out
    # masses compare between hypotheses leaving as many directions free; which those are is judged among the ones
    # the fit alone does not already turn away
    fit = [_prior(graph, h.assignment) - float(h.solution.cost) for h in hs]
    standing = [h for h, s in zip(hs, fit) if s - max(fit) >= math.log(DORMANT)]
    comparable = len({h.nullity for h in standing}) == 1
    score = [h.log_mass if comparable and h.nullity == standing[0].nullity else s for h, s in zip(hs, fit)]
    if comparable:
        best = max(s for h, s in zip(hs, score) if h.nullity == standing[0].nullity)
        z = sum(math.exp(s - best) for h, s in zip(hs, score) if h.nullity == standing[0].nullity)
        for h, s in zip(hs, score):
            h.weight = math.exp(s - best) / z if h.nullity == standing[0].nullity else None
            h.support = min(s - best, 0.0) if h.nullity == standing[0].nullity else min(s - max(fit), 0.0)
    else:
        for h, s in zip(hs, fit):
            h.support = min(s - max(fit), 0.0)
    order = sorted(range(len(hs)), key=lambda i: (-hs[i].support, hs[i].id))
    active = []
    for rank, i in enumerate(order):
        h = hs[i]
        if h.support < math.log(DORMANT):
            h.status, h.reason = "dormant", (f"its support {h.support:.3g} is below 1/1000 of the best's "
                                             f"(log {math.log(DORMANT):.3g})")
            continue
        twin = next((k for k in active if _agree(graph, k, h)), None)
        if twin is not None:
            h.status, h.into = "merged", twin.id
            h.reason = f"its cameras agree with {twin.id}'s within their sigmas"
            if twin.weight is not None and h.weight is not None:
                twin.weight = min(twin.weight + h.weight, 1.0)
            continue
        if len(active) >= cap:
            h.status, h.reason = "dormant", f"beyond the cap of {cap} active hypotheses"
            continue
        active.append(h)
    return out


# -- candidates, solutions -----------------------------------------------------------------------------------------

def _rows_for(graph: G.Graph, cam: str, cal: str | None, a: dict) -> tuple[list, list]:
    """The factors that kept a candidate (on the camera or its calibration, under ``a``), and those of other
    assignments that turned the others away."""
    on = {cam} | ({cal} if cal else set())
    kept = [f.id for f in G.active_factors(graph, a or None) if on & set(f.nodes)]
    away = [f.id for f in graph.factors if f.when and on & set(f.nodes) and f.id not in kept]
    return kept, away


def prior_sensitivity(graph: G.Graph, cam: str, h: Hypothesis, size: float, *, max_iterations: int = 200) -> list:
    """Per deciding prior on the camera or its calibration: the camera solved again without it."""
    cal, _, _ = camera_model(graph, cam)
    on = {cam} | ({cal} if cal else set())
    Hw, _ = marginal_information(graph, h.solution, cam, assignment=h.assignment or None)
    s_with = _centre_sigma(Hw)
    out = []
    for f in G.active_factors(graph, h.assignment or None):
        if f.type not in DECIDING or not (on & set(f.nodes)):
            continue
        g = copy.deepcopy(graph)
        next(x for x in g.factors if x.id == f.id).enabled = False
        if f.type == "focal_prior":
            g.free_focal.add(f.nodes[0])        # without its prior the focal length stays an unknown, not fixed
        _set_start(g, h.solution)
        try:
            sol = G.solve(g, max_iterations=max_iterations, marquardt=True, assignment=h.assignment or None)
            Hn, _ = marginal_information(g, sol, cam, assignment=h.assignment or None) if cam in sol.estimates else (None, None)
        except ValueError:
            sol, Hn = None, None
        s_without = _centre_sigma(Hn) if Hn is not None else None
        rec = {"prior": f.id, "sigmaWithM": s_with if s_with is not None else 0.0}
        if sol is None or s_without is None or s_without > DISTANCE_LIMIT * size:
            rec.update(outcome="unbounded", centreShiftM=None, sigmaWithoutM=None,
                       about=f"without {f.id} the camera is not determined: {f.id} decided it")
        else:
            shift = float(np.linalg.norm(sol.estimates[cam]["c"] - h.solution.estimates[cam]["c"]))
            base = max(s_with or 0.0, 1e-9)
            # the prior decided when the data alone are much less sure, or put the camera elsewhere
            big = s_without > 1.5 * base or shift > 2 * max(s_without, 1e-9)
            rec.update(outcome="changed" if big else "small", centreShiftM=shift, sigmaWithoutM=s_without,
                       about=(f"without {f.id} the centre moves {shift:.3g} m and its sigma goes from "
                              f"{base:.3g} m to {s_without:.3g} m"))
        out.append(rec)
    return out


def _calibration(graph: G.Graph, cam: str, sol: G.Solution) -> tuple[dict, dict]:
    cal, geo, K = camera_model(graph, cam)
    if cal is not None:
        c = stage3.calibration(graph, cal, sol)
        ig = copy.deepcopy(graph.camera_models[geo][2]) if geo in graph.camera_models else {
            "ops": [], "sizePx": list(c["sensorPx"])}
        return c, stage3.image_geometry(graph, cal, ig, sol)
    K = np.asarray(K, float)
    size = [int(round(2 * K[0, 2])), int(round(2 * K[1, 2]))]
    return ({"id": cam, "projection": "pinhole", "sensorPx": size, "principalPx": [float(K[0, 2]), float(K[1, 2])],
             "distortion": {"model": "none", "coeffs": []}, "focalPx": [float(K[0, 0]), float(K[1, 1])]},
            {"ops": [], "sizePx": size})


def _pose(sol: G.Solution, cam: str, frame: str = "project") -> dict:
    e = sol.estimates[cam]
    return {"frame": {"kind": frame}, "R": np.asarray(e["R"], float).tolist(),
            "centreM": np.asarray(e["c"], float).tolist()}


def candidate(graph: G.Graph, cam: str, h: Hypothesis, *, size: float | None = None, path: bool = True,
              max_iterations: int = 200, frame: str = "project", model_tests: dict | None = None
              ) -> tuple[dict, Path | None]:
    """A camera's share of a hypothesis, as a cameras 1.1 ``candidate``, and its path when one was walked.
    ``model_tests``: stage 3's per calibration (``stage3.run``), for ``cameraModel.kept`` and ``tested``."""
    size = size or scene_size(graph, cam)
    cal, _, _ = camera_model(graph, cam)
    walk = None
    if path and cal is not None and graph.camera_models[cal][2]["projection"] in PATH_PROJECTIONS:
        walk = focal_path(graph, cam, assignment=h.assignment or None, size=size, max_iterations=max_iterations,
                          start=h.solution if cal in h.solution.estimates else None)
    free_cal = cal in h.solution.estimates
    lens = [f.id for f in graph.factors if f.type == "focal_prior" and cal and f.nodes[0] == cal]
    on_path = walk is not None and (not walk.bounded or walk.log_width > 2 * BOUND_LOGF)
    if on_path and free_cal:
        H, params = marginal_information(graph, h.solution, cam, assignment=h.assignment or None, leave_out=lens)
    else:
        H, params = marginal_information(graph, h.solution, cam, assignment=h.assignment or None)
    H = H.copy()
    if "projective" in (model_tests or {}).get(cal, {}).get("kept", []):
        H = split_free(H)
    H[3:6, 3:6] += region_information(graph, cam, h.solution, h.assignment or None)
    observable, free, C = directions(H, size)
    if on_path and walk is not None and not free_cal:
        params = params + ["logFocal"]          # the path walked a focal length the solve held fixed
        observable = [{**d, "vector": d["vector"] + [0.0]} for d in observable]
        free = [{**d, "vector": d["vector"] + [0.0]} for d in free] + [{"vector": [0.0] * 6 + [1.0], "range": None}]
        C = None
    rep = "path" if on_path else ("region" if free else "point")
    kept, away = _rows_for(graph, cam, cal, h.assignment)
    c = {"id": SOL.candidate_id(rep, [*kept, f"camera:{cam}", h.id]), "hypotheses": [h.id], "representation": rep,
         "pose": _pose(h.solution, cam, frame), "parameters": params, "observable": observable, "free": free,
         "cameraModel": {"calibration": _calibration(graph, cam, h.solution)[0],
                         "imageGeometry": _calibration(graph, cam, h.solution)[1],
                         "kept": list((model_tests or {}).get(cal, {}).get("kept", [])),
                         "tested": copy.deepcopy((model_tests or {}).get(cal, {}).get("tested", []))},
         "stage": 2 if any(f.type in ("place_region", "line_of_sight") and cam in f.nodes
                           for f in G.active_factors(graph, h.assignment or None)) else 1 if walk else 0,
         "evidence": {"kept": kept, "turnedAway": away},
         "priorSensitivity": prior_sensitivity(graph, cam, h, size, max_iterations=max_iterations),
         "weight": h.weight}
    if h.weight is None:
        c["weightReason"] = ("the hypotheses' masses cannot be compared: their evidence leaves different numbers of "
                             "directions free")
    if rep != "path" and C is not None:
        c["covariance"] = C.tolist()
    if rep == "point" and "covariance" not in c:
        c["representation"] = "region"
    if walk is not None and rep == "path":
        c["path"] = walk.doc()
    return c, walk


@dataclass
class Alignment:
    hypotheses: list
    records: list
    solutions: dict
    paths: dict
    #: the passes of stage 3 and the hypotheses: [{"pass", "kept": {cal: [...]}, "active": [ids]}], the first on the
    #: evidence every hypothesis shares, each reopening under the best active one (spec "Reopening")
    passes: list = field(default_factory=list)


def _chi2(sol: G.Solution) -> tuple[float, int] | None:
    rows = [r for r in sol.residuals if r.get("enabled") and r["kind"] in ("measurement", "prior", "uncalibrated")]
    value = float(sum(r["chi2"] for r in rows))
    if not sol.variance_factor:
        return None
    dof = int(round(value / sol.variance_factor))
    return (value, dof) if dof >= 1 else None


def _conflicts(sol: G.Solution) -> list:
    rows = [r for r in sol.residuals if r.get("enabled") and r["kind"] in ("measurement", "prior", "uncalibrated")]
    z = sorted(((r["id"], math.sqrt(r["chi2"] / max(r["dof"], 1))) for r in rows), key=lambda x: -x[1])
    big = [{"factor": i, "standardisedResidual": s} for i, s in z if s > 3.0]
    return big[:10] or [{"factor": z[0][0], "standardisedResidual": z[0][1]}]


def camera_status(graph: G.Graph, cam: str, active: list, cands: list, paths: list, hs: list, *,
                  max_iterations: int) -> dict:
    """The camera's outcome and, for the two that stop, where and why."""
    best = active[0]
    for h in active:
        if not h.solution.converged:
            kind = "iterations" if h.solution.iterations >= max_iterations else "no-descent"
            return {"status": "non-converged", "stoppedAt": {"stage": 1, "why": f"{h.id}: {h.solution.message}"},
                    "limit": {"kind": kind, "about": f"the solve under {h.id} stopped after "
                                                    f"{h.solution.iterations} of {max_iterations} iterations"}}
    for p in paths:
        if p is not None and any(e["kind"] == "computational" for e in p.ends):
            e = next(e for e in p.ends if e["kind"] == "computational")
            return {"status": "non-converged", "stoppedAt": {"stage": 1, "why": "the path reached a stated bound"},
                    "limit": {"kind": "search-bound", "about": f"the focal length search stopped at {e['focalPx']:.4g} px "
                                                              "with the fit still significant"}}
    capped = [h for h in hs if h.status == "dormant" and h.reason and h.reason.startswith("beyond the cap")]
    if capped:
        return {"status": "non-converged", "stoppedAt": {"stage": 2, "why": "too many hypotheses stay active"},
                "limit": {"kind": "hypothesis-cap", "about": f"{len(capped)} hypotheses within the threshold were "
                                                             f"left dormant by the cap of {HYPOTHESIS_CAP}"}}
    c2 = _chi2(best.solution)
    if c2 is not None:
        value, dof = c2
        q = float(CHI2.ppf(0.999, dof))
        if value > q:
            return {"status": "inconsistent",
                    "stoppedAt": {"stage": max(c["stage"] for c in cands), "why": "the best hypothesis misfits "
                                  "beyond its noise"},
                    "chi2": {"value": value, "dof": dof, "quantile999": q}, "conflicts": _conflicts(best.solution)}
    weights = [c["weight"] for c in cands]
    top = cands[0]
    alone = len(cands) == 1
    held = alone or (top["weight"] is not None and top["weight"] >= SOL.POINT_WEIGHT)
    if held and not top["free"] and top["representation"] == "point" and (alone or weights[0] is not None):
        return {"status": "converged-point"}
    return {"status": "converged-set"}


def align(graph: G.Graph, *, round: str, solve_version: int, cameras: list | None = None,
          path: bool = True, max_iterations: int = 200, previous: list | None = None,
          cap: int = HYPOTHESIS_CAP, stage3_tests: bool | None = None) -> Alignment:
    """Every hypothesis solved and weighed; every camera's candidates and outcome, as cameras 1.1 solutions; and the
    hypothesis records to append (a record that comes back keeps its id; its earlier records are its history).
    A relative frame with no stated length is solved in baseline units (``relative_scale``). Stage 3 tests the
    unknowns beyond a free focal length where the residuals ask (``stage3.run``; ``stage3_tests`` True: always,
    False: never), on the evidence every hypothesis shares; what it keeps is free in every hypothesis, so stages
    1 and 2 run again with it."""
    graph, scale, frame = relative_scale(graph, assignments(graph)[0] or None)
    graph, model_tests = stage3.run(graph, force=stage3_tests, max_iterations=max_iterations)
    hs = solve_hypotheses(graph, max_iterations=max_iterations, cap=cap)

    def ranked(hs_):
        return sorted([h for h in hs_ if h.status == "active"], key=lambda h: (-h.support, h.id))

    def kept_now(tests):
        return {c: list(t["kept"]) for c, t in sorted(tests.items())}

    active = ranked(hs)
    passes = [{"pass": 0, "kept": kept_now(model_tests), "active": [h.id for h in active]}]
    unsettled = None
    if stage3_tests is not False and graph.choices and active:
        # Reopening: stage 3 again under the best active hypothesis, with its own placing evidence, then the
        # hypotheses again with what it keeps; until a pass changes neither the unknowns nor the active set
        settled = False
        for k in range(1, REOPEN_CAP + 1):
            g2, t2 = stage3.run(graph, force=stage3_tests, max_iterations=max_iterations,
                                assignment=active[0].assignment)
            grown = {c: t for c, t in t2.items() if set(t["kept"]) != set(model_tests.get(c, {}).get("kept", []))}
            if not grown:
                settled = True
                break
            for c, t in grown.items():
                old = model_tests.get(c, {})
                model_tests[c] = {"kept": t["kept"], "tested": list(old.get("tested", [])) + t["tested"],
                                  "asked": t["asked"]}
            graph = g2
            hs = solve_hypotheses(graph, max_iterations=max_iterations, cap=cap)
            active = ranked(hs)
            passes.append({"pass": k, "kept": kept_now(model_tests), "active": [h.id for h in active]})
            if not active:
                break
        if not settled and active:
            unsettled = (f"{REOPEN_CAP} reopenings without settling: "
                         + "; ".join(f"pass {p['pass']} kept {p['kept'] or 'nothing'}, active {p['active']}"
                                     for p in passes))
    if not active:
        raise ValueError("every hypothesis is excluded: " + "; ".join(f"{h.id}: {h.reason}" for h in hs))
    before = SOL.current(previous or [])
    # a hypothesis whose defining evidence changed has a new id: the old one is superseded by it, its parent
    ids = {h.id for h in hs}
    superseded, parents = [], {}
    for old in before.values():
        if old["id"] in ids or old["status"] in ("superseded", "merged", "excluded"):
            continue
        child = next((h for h in hs if h.assignment == old["assignments"]), None)
        if child is None:
            continue
        parents.setdefault(child.id, []).append(old["id"])
        gained = sorted(set(child.refs) - set(old["evidenceRefs"]))
        lost = sorted(set(old["evidenceRefs"]) - set(child.refs))
        superseded.append({
            "id": old["id"], "parents": list(old["parents"]), "assignments": dict(old["assignments"]),
            "status": "superseded", "weight": None, "support": float(old["support"]), "solveVersion": solve_version,
            "solutionRef": {"round": round, "solveVersion": solve_version, "hypothesis": old["id"]},
            "evidenceRefs": list(old["evidenceRefs"]), "into": child.id,
            "reason": f"its evidence changed (gained {gained or 'none'}, lost {lost or 'none'}): {child.id} holds "
                      "its assignments now"})
    records = list(superseded)
    for h in hs:
        ref = {"round": round, "solveVersion": solve_version, "hypothesis": h.id}
        rec = {"id": h.id, "parents": list(before[h.id]["parents"]) if h.id in before else parents.get(h.id, []),
               "assignments": dict(h.assignment), "status": h.status, "weight": h.weight, "support": h.support,
               "solveVersion": solve_version, "solutionRef": ref, "evidenceRefs": list(h.refs), "reason": h.reason}
        if h.into:
            rec["into"] = h.into
        records.append(rec)
    if cameras is None:
        cameras = [n for n, node in graph.nodes.items() if node.type == "camera_pose"
                   and any(x is not None for x in (camera_model(graph, n)[0], camera_model(graph, n)[2]))]
    solutions, paths = {}, {}
    for cam in cameras:
        size = scene_size(graph, cam)
        cands, walks = [], []
        for h in active:
            c, w = candidate(graph, cam, h, size=size, path=path, max_iterations=max_iterations, frame=frame,
                             model_tests=model_tests)
            cands.append(c)
            walks.append(w)
        st = camera_status(graph, cam, active, cands, walks, hs, max_iterations=max_iterations)
        if unsettled:
            st = {"status": "non-converged", "stoppedAt": {"stage": 3, "why": unsettled},
                  "limit": {"kind": "reopenings", "about": f"stage 3 and the hypotheses did not settle in "
                                                          f"{REOPEN_CAP} reopenings"}}
        calib, ig = _calibration(graph, cam, active[0].solution)
        doc = {"version": "1.2", "picture": cam, **st,
               "solutionRef": {"round": round, "solveVersion": solve_version, "hypothesis": active[0].id,
                               "candidate": cands[0]["id"]},
               "camera": {"version": "1.0", "calibration": calib, "imageGeometry": ig, "pose": cands[0]["pose"]},
               "set": st["status"] != "converged-point", "candidates": cands, "scale": scale}
        doc = SOL._plain(doc)
        errs = SOL.validate(doc)
        if errs:
            raise ValueError(f"{cam}: the solution breaks contract cameras 1.2:\n  " + "\n  ".join(errs[:10]))
        solutions[cam] = doc
        paths[cam] = walks[0]
    return Alignment(hs, SOL._plain(records), solutions, paths, passes)


# -- a relative solve into a project ------------------------------------------------------------------------------

@dataclass
class Registration:
    #: ``{"scale", "R", "t", "marks", "rmsM"}`` (project = scale R relative + t), or None when unsolved
    similarity: dict | None
    #: why it is unsolved (None when solved)
    why: str | None
    #: the solutions in the project frame, metres (empty when unsolved)
    solutions: dict


def _moved_pose(pose: dict, s: float, Rs: np.ndarray, t: np.ndarray) -> dict:
    return {"frame": {"kind": "project"}, "R": (Rs @ np.asarray(pose["R"], float)).tolist(),
            "centreM": (s * Rs @ np.asarray(pose["centreM"], float) + t).tolist()}


def _moved_candidate(c: dict, s: float, Rs: np.ndarray, t: np.ndarray) -> dict:
    c = copy.deepcopy(c)
    c["pose"] = _moved_pose(c["pose"], s, Rs, t)
    n = len(c["parameters"])
    T = np.eye(n)
    T[:3, :3], T[3:6, 3:6] = Rs, s * Rs                 # rot (left, project frame), centre; log f is unchanged
    if "covariance" in c:
        c["covariance"] = (T @ np.asarray(c["covariance"], float) @ T.T).tolist()
    for key in ("observable", "free"):
        out = []
        for d in c[key]:
            v = T @ np.asarray(d["vector"], float)
            k = float(np.linalg.norm(v))
            d = {**d, "vector": (v / k).tolist()}
            if "sigma" in d:
                d["sigma"] = d["sigma"] * k
            if d.get("range") is not None:
                d["range"] = [r * k for r in d["range"]]
            out.append(d)
        c[key] = out
    if "path" in c:
        for smp in c["path"]["samples"]:
            smp["R"] = (Rs @ np.asarray(smp["R"], float)).tolist()
            smp["centreM"] = (s * Rs @ np.asarray(smp["centreM"], float) + t).tolist()
    for ps in c.get("priorSensitivity", []):
        for k in ("centreShiftM", "sigmaWithM", "sigmaWithoutM"):
            if ps.get(k) is not None:
                ps[k] = ps[k] * s
    return c


def register(out: Alignment, marks: dict) -> Registration:
    """A relative solve placed in a project through one similarity (spec "the solve's frame": a project made after
    the photos were solved). ``marks``: ``{point node id: [x, y, z] in the project}``, the points a person marked as
    model corners (or control points). At least 3, not in a line; fewer, and the similarity is unsolved and says why.
    The evidence is not touched: only the solutions are moved, into the project frame, in metres."""
    best = next((h for h in out.hypotheses if h.status == "active"), None)
    if best is None:
        return Registration(None, "no active hypothesis to register", {})
    est = best.solution.estimates
    known = [(n, xyz) for n, xyz in marks.items() if n in est and "p" in est[n]]
    unknown = sorted(set(marks) - {n for n, _ in known})
    if len(known) < 3:
        why = (f"{len(known)} of the marks name points the solve placed; a similarity needs 3 not in a line"
               + (f" (not placed: {', '.join(unknown)})" if unknown else ""))
        return Registration(None, why if marks else "no registration evidence: mark at least 3 model corners", {})
    X = np.array([np.asarray(est[n]["p"], float) for n, _ in known])
    Y = np.array([np.asarray(xyz, float) for _, xyz in known])
    sv = np.linalg.svd(X - X.mean(0), compute_uv=False)
    if sv[1] < 1e-6 * max(sv[0], 1e-12):
        return Registration(None, "the marked points lie in a line: the similarity's roll about it is free", {})
    from tools.factorgraph import se3
    s, Rs, t = se3.umeyama(X, Y, with_scale=True)
    rms = float(np.sqrt(np.mean(np.sum((Y - (s * (Rs @ X.T).T + t)) ** 2, axis=1))))
    sols = {}
    for cam, sol in out.solutions.items():
        doc = copy.deepcopy(sol)
        doc["camera"]["pose"] = _moved_pose(doc["camera"]["pose"], s, Rs, t)
        doc["candidates"] = [_moved_candidate(c, s, Rs, t) for c in doc["candidates"]]
        doc["scale"] = {"kind": "metres"}
        errs = SOL.validate(doc)
        if errs:
            raise ValueError(f"{cam}: the registered solution breaks contract cameras 1.2:\n  " + "\n  ".join(errs[:10]))
        sols[cam] = doc
    return Registration({"scale": float(s), "R": Rs.tolist(), "t": t.tolist(), "marks": [n for n, _ in known],
                         "rmsM": rms}, None, sols)


#: worst first: a joint answer is as good as its worst camera
_WORST = ("non-converged", "inconsistent", "converged-set", "converged-point")


def result_fields(out: Alignment, names: dict | None = None) -> dict:
    """The fields ``factortest-result`` 1.2 adds, from an alignment: ``status`` (the worst camera's), ``statusWhy``
    when it stopped, ``hypotheses`` (the records) and per camera its ``solution``, under ``names`` (camera node id
    -> the result's camera name, ``photo-NN``; the node id when not named)."""
    names = names or {}
    sols = {names.get(cam, cam): {**s, "picture": names.get(cam, cam)} for cam, s in out.solutions.items()}
    if not sols:
        raise ValueError("the alignment holds no camera solution (no camera seen through a model or a K)")
    worst = min(sols.values(), key=lambda s: _WORST.index(s["status"]))
    fields = {"status": worst["status"], "hypotheses": out.records, "solutions": sols}
    if worst["status"] in ("inconsistent", "non-converged"):
        why = worst.get("limit", {}).get("about") or worst["stoppedAt"]["why"]
        if worst["status"] == "inconsistent":
            why = (f"chi-square {worst['chi2']['value']:.4g} over {worst['chi2']['dof']} dof, above "
                   f"{worst['chi2']['quantile999']:.4g}; largest: "
                   + ", ".join(c["factor"] for c in worst["conflicts"][:3]))
        fields["statusWhy"] = f"{worst['picture']}: {why}"
    return fields


#: factor types measured in a picture's pixels: the families the self-prediction check reads
PIXEL_TYPES = ("reprojection", "outline_line", "part_outline", "corner_group", "horizon_line", "horizon",
               "ground_line", "shadow_line", "line_samples")


def predicted_families(sol: G.Solution) -> list[str]:
    """Pixel families that fit better than any measurement can (the report page's ``FAKE_RMS`` over at least
    ``FAKE_MIN_ROWS`` rows): they are most likely the solve's own reprojection, not something measured."""
    from tools.factorgraph.report import FAKE_MIN_ROWS, FAKE_RMS

    fams: dict = {}
    for r in sol.residuals:
        if r.get("enabled") and r["kind"] == "measurement" and r["type"] in PIXEL_TYPES:
            n, c2 = fams.get(r["type"], (0, 0.0))
            fams[r["type"]] = (n + int(r["dof"]), c2 + float(r["chi2"]))
    return [f"{t}: {n} rows fit to {math.sqrt(c2 / n):.3g} sigma rms; a measurement does not fit that well, so these "
            "are most likely the solve's own prediction" for t, (n, c2) in sorted(fams.items())
            if n >= FAKE_MIN_ROWS and math.sqrt(c2 / n) < FAKE_RMS]


def add_to_result(result: dict, out: Alignment, names: dict | None = None) -> dict:
    """A factortest result (1.0 or 1.1) raised to 1.2 with the alignment's fields; refused, every reason, when the
    result then breaks the contract (``score.validate``), or when its best hypothesis's pixels are its own
    prediction (``predicted_families``)."""
    from tools.results import contract as score

    best = next((h for h in out.hypotheses if h.status == "active"), None)
    predicted = predicted_families(best.solution) if best is not None else []
    if predicted:
        raise score.ResultError(["self-predicted: " + p for p in predicted])
    f = result_fields(out, names)
    doc = copy.deepcopy(result)
    doc["version"] = "1.2"
    doc["status"], doc["hypotheses"] = f["status"], f["hypotheses"]
    if "statusWhy" in f:
        doc["statusWhy"] = f["statusWhy"]
    missing = [n for n in f["solutions"] if n not in doc.get("cameras", {})]
    if missing:
        raise ValueError(f"the result has no camera {missing}: name the alignment's cameras (names=)")
    for n, s in f["solutions"].items():
        doc["cameras"][n]["solution"] = s
    unsolved = [n for n, c in doc["cameras"].items() if "solution" not in c]
    if unsolved:
        raise ValueError(f"1.2 needs a solution for every camera; the alignment gives none for {unsolved}")
    errs = score.validate(doc)
    if errs:
        raise score.ResultError(errs)
    return doc
