"""Model a scene with the factor graph: evidence in, solved graph out (tools/factortest/README.md "A run").

The evidence is what a person on site would hand over, as one JSON file (``evidence.json``):

    {"photos":   [{"id", "image" (path, relative to the file), "K" (3x3, corner-convention pixels),
                   "distortion": null | {"model": "brown-conrady", "coeffs": [k1, k2, p1, p2, k3]} (a known lens)}],
     "markers":  {"dictionary": "DICT_4X4_50", "size": metres, "sizeSigma": metres},
     "control":  [{"point": "m<marker>c<corner>", "p": [x, y, z] project frame, "sigma": metres}],   (optional)
     "gnss":     {"origin": [lat, lon], "heading": deg, "fixes": [{"photo", "lat", "lon", "h", "sigma": [e, n, u] m}]}
                 (optional: each camera centre's fix, as camera_geo factors; the project frame is the origin's
                 east-north-up turned by the heading, held by tight heading and geo priors: the person's choice)
     "scans":    [{"id", "points": [{"point": "m<marker>c<corner>", "p": [x, y, z] scanner frame}], "sigma": m}]
                 (optional: a static scan's points, as scan_point factors on a scan_pose node of its own)
     "sketch":   [{"a": "m<marker>c<corner>", "b": ..., "length": metres, "sigma": metres}]
                 (optional: a sketch's dimensions between marker corners, as length factors)
     "settings": {"reprojectionSigmaPx": 0.07, "kernel": "huber"}}                                (optional)

``markers.size`` is the printed marker's side as measured once on the print, ``sizeSigma`` that measurement's
1-sigma: one measurement, shared by every marker of the print (they were printed together).

Steps: the front-end detects the markers in every photo; initialization puts every camera and marker corner in
one frame (a marker seen in one photo only is left out: nothing confirms it; then a pose per marker and photo
from IPPE, chained breadth-first from the most-seen marker, then the
planar ambiguity resolved across markers and each camera re-solved from all its corners); the graph
gets a reprojection factor per corner and photo, a size factor per marker side, and either the control points
(an absolute solve, in the project frame) or a prior on the first photo's pose (a local frame: the first
photo's initial pose, with the printed size fixing the scale). GTSAM solves it.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import numpy as np

from tools.factorgraph import frontend, se3
from tools.factorgraph import graph as G

# reprojectionSigmaPx: the front-end's per-axis corner error, measured on the L0 renders against the truth:
# 0.056 px (C1, clean) to 0.084 px (C2, T1 noise + JPEG); 0.5 px was ~8x too wide (whitened RMS 0.08-0.12)
DEFAULT_SETTINGS = {"reprojectionSigmaPx": 0.07, "kernel": "huber"}


def corner_id(marker: int, corner: int) -> str:
    return f"m{marker}c{corner}"


def _marker_object(size: float) -> np.ndarray:
    """ArUco's corner order in the marker's own frame (x right, y up as printed, z out of the print)."""
    h = size / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def _marker_poses(K, corners, size) -> list:
    """Both IPPE solutions T_cam_marker (R, t) of one detection, best first. A single small square seen far
    away or at a grazing angle fits two poses about equally (the planar ambiguity); initialization keeps both
    and lets the other markers decide."""
    import cv2
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(_marker_object(size), corners.reshape(-1, 1, 2), np.asarray(K),
                                                 None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or not len(rvecs):
        return []
    order = np.argsort(np.asarray(errs).ravel())
    return [(cv2.Rodrigues(rvecs[i])[0], tvecs[i].ravel()) for i in order]


def _reproj_rms(K, R, c, P, uv) -> float:
    got, z = se3.project_points(K, R, c, P)
    if (z <= 0).any():
        return float("inf")
    return float(np.sqrt(np.mean(np.sum((got - uv) ** 2, axis=1))))


def _camera_from_points(K, P, uv):
    """A camera pose (R_frame_cam, centre) from 3D-2D pairs (SQPnP: no initial guess, no planar ambiguity once
    the points span more than one small square)."""
    import cv2
    ok, rvec, tvec = cv2.solvePnP(P.reshape(-1, 1, 3), uv.reshape(-1, 1, 2), np.asarray(K), None,
                                  flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    Rc = cv2.Rodrigues(rvec)[0]  # frame -> camera
    return Rc.T, -Rc.T @ tvec.ravel()


def initialize(detections: dict, Ks: dict, size: float, rounds: int = 3) -> tuple[dict, dict, dict]:
    """Camera poses ``{photo: (R_frame_cam, centre)}`` and marker poses ``{marker: (R, t)}`` in the frame of
    the most-seen marker, and a report. Breadth-first from that marker using each detection's better IPPE pose;
    then ``rounds`` of: each marker keeps the candidate pose (either IPPE solution, from any camera that sees
    it) that best explains every camera seeing it, and each camera is re-solved from all its markers' corners.
    Photos or markers not connected to the reference are left out (and the report counts them)."""
    obs = {(p, m): _marker_poses(Ks[p], c, size) for p, d in detections.items() for m, c in d.items()}
    obs = {k: v for k, v in obs.items() if v}
    seen: dict = {}
    for (_, m) in obs:
        seen[m] = seen.get(m, 0) + 1
    if not seen:
        return {}, {}, {"rounds": 0}
    ref = max(sorted(seen), key=lambda m: seen[m])
    markers = {ref: (np.eye(3), np.zeros(3))}
    cams: dict = {}
    queue = deque([("m", ref)])
    while queue:
        kind, x = queue.popleft()
        if kind == "m":
            Rm, tm = markers[x]
            for (p, m), sols in obs.items():
                if m != x or p in cams:
                    continue
                Rc, tc = sols[0]
                R = Rm @ Rc.T  # T_frame_cam = T_frame_marker @ inv(T_cam_marker)
                cams[p] = (R, tm - R @ tc)
                queue.append(("p", p))
        else:
            R, c = cams[x]
            for (p, m), sols in obs.items():
                if p != x or m in markers:
                    continue
                Rc, tc = sols[0]
                markers[m] = (R @ Rc, R @ tc + c)
                queue.append(("m", m))
    obj = _marker_object(size)
    for _ in range(rounds):
        # markers: the candidate that best explains every placed camera seeing it (the reference stays put)
        for m in list(markers):
            if m == ref:
                continue
            viewers = [p for (p, mm) in obs if mm == m and p in cams]
            cands = []
            for p in viewers:
                R, c = cams[p]
                cands.extend((R @ Rc, R @ tc + c) for Rc, tc in obs[(p, m)])
            def cost(cand):
                Rm, tm = cand
                P = obj @ Rm.T + tm
                return sum(min(_reproj_rms(Ks[p], *cams[p], P, detections[p][m]), 1e6) for p in viewers)
            if cands:
                markers[m] = min(cands, key=cost)
        # cameras: from every placed marker's corners at once
        for p in list(cams):
            ms = [m for m in detections[p] if m in markers]
            P = np.concatenate([obj @ markers[m][0].T + markers[m][1] for m in ms])
            uv = np.concatenate([detections[p][m] for m in ms])
            if len(ms) >= 2:
                pose = _camera_from_points(Ks[p], P, uv)
                if pose is not None and _reproj_rms(Ks[p], *pose, P, uv) < _reproj_rms(Ks[p], *cams[p], P, uv):
                    cams[p] = pose
    rms = {}
    for p in cams:
        ms = [m for m in detections[p] if m in markers]
        P = np.concatenate([obj @ markers[m][0].T + markers[m][1] for m in ms])
        rms[p] = _reproj_rms(Ks[p], *cams[p], P, np.concatenate([detections[p][m] for m in ms]))
    return cams, markers, {"referenceMarker": int(ref), "rounds": rounds,
                           "initReprojRmsPx": {"median": float(np.median(list(rms.values()))),
                                               "max": float(max(rms.values()))}}


def load_evidence(path: Path) -> dict:
    ev = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("photos", "markers"):
        if key not in ev:
            raise ValueError(f"{path}: evidence has no {key!r}")
    unknown = set(ev) - {"photos", "markers", "control", "gnss", "scans", "sketch", "settings"}
    if unknown:
        raise ValueError(f"{path}: unknown evidence keys {sorted(unknown)}")
    return ev


def build(evidence: dict, base: Path, *, log=print) -> tuple[G.Graph, dict]:
    """The graph of an evidence set, and a report of what the front-end and initialization did."""
    settings = {**DEFAULT_SETTINGS, **evidence.get("settings", {})}
    mk = evidence["markers"]
    size = float(mk["size"])
    det = frontend.detector(mk["dictionary"])
    detections, Ks = {}, {}
    for ph in evidence["photos"]:
        Ks[ph["id"]] = np.asarray(ph["K"], dtype=np.float64)
        lens = ph.get("distortion")
        if lens and (lens.get("model") != "brown-conrady" or len(lens.get("coeffs", [])) != 5):
            raise ValueError(f"photo {ph['id']}: distortion must be brown-conrady with 5 coefficients")
        # A known lens (a calibration's) is taken out of the picture before detection, so the graph sees pinhole
        # pixels through K. A lens to be found is the staged alignment's stage 3, not this front-end.
        detections[ph["id"]] = frontend.detect(base / ph["image"], mk["dictionary"], det,
                                               lens=(Ks[ph["id"]], lens["coeffs"]) if lens else None)
    # A marker seen in one photo only is left out: no other photo can confirm it (a false detection in a
    # textured surface looks like this), and one view cannot fix its four corners.
    seen: dict[int, int] = {}
    for d in detections.values():
        for m in d:
            seen[m] = seen.get(m, 0) + 1
    once = sorted(m for m, n in seen.items() if n < 2)
    for d in detections.values():
        for m in once:
            d.pop(m, None)
    cams, markers, init = initialize(detections, Ks, size)
    report = {"photos": len(evidence["photos"]), "photosPlaced": len(cams),
              "detections": sum(len(d) for d in detections.values()), "markersPlaced": len(markers),
              "markersSeenOnce": once,
              "initialization": init, "settings": settings}
    control = evidence.get("control") or []
    gnss = evidence.get("gnss")
    if control and gnss:
        raise ValueError("evidence: control and gnss together are not modelled yet (one frame source per run)")
    # Points: every corner of every placed marker, in the initialization frame.
    pts = {corner_id(m, k): R @ p + t for m, (R, t) in markers.items() for k, p in enumerate(_marker_object(size))}
    if control:
        # Move the initialization onto the control points (rigid: the printed size already fixes the scale).
        have = [c for c in control if c["point"] in pts]
        if len(have) < 3:
            raise ValueError(f"control: {len(have)} of the control points are on placed markers; 3 are needed")
        _, Ra, ta = se3.umeyama([pts[c["point"]] for c in have], [c["p"] for c in have], with_scale=False)
        pts = {k: Ra @ v + ta for k, v in pts.items()}
        cams = {k: (Ra @ R, Ra @ c + ta) for k, (R, c) in cams.items()}
        report["frame"] = "project (control points)"
    elif gnss:
        # Move the initialization onto the fixes (rigid: the printed size fixes the scale).
        from tools.factorgraph import place
        at = {f["photo"]: place.to_project(f["lat"], f["lon"], f["h"], gnss["origin"], gnss["heading"])
              for f in gnss["fixes"] if f["photo"] in cams}
        if len(at) < 3:
            raise ValueError(f"gnss: {len(at)} of the fixes are on placed photos; 3 are needed")
        _, Ra, ta = se3.umeyama([cams[p][1] for p in at], list(at.values()), with_scale=False)
        pts = {k: Ra @ v + ta for k, v in pts.items()}
        cams = {k: (Ra @ R, Ra @ c + ta) for k, (R, c) in cams.items()}
        report["frame"] = "project (GNSS fixes)"
    else:
        report["frame"] = "local: the first placed photo's initial pose; scale from the printed marker size"
    g = G.Graph()
    for p, (R, c) in cams.items():
        g.add_node(G.Node(p, "camera_pose", [p], {"R": R, "c": c}))
    for k, v in pts.items():
        g.add_node(G.Node(k, "marker_point", [], {"p": v}))
    sig = float(settings["reprojectionSigmaPx"])
    for ph in evidence["photos"]:
        p = ph["id"]
        if p not in cams:
            continue
        for m, cs in detections[p].items():
            if m not in markers:
                continue
            for k in range(4):
                g.add_factor(G.Factor(f"reproj/{p}/{corner_id(m, k)}", "reprojection", [p, corner_id(m, k)],
                                      cs[k].tolist(), sig, f"photo:{p}", kernel=settings["kernel"],
                                      K=Ks[p].tolist()))
    # The printed size is ONE measurement shared by every side (markers.sizeSigma), not one per side: n factors
    # at sizeSigma each would know the print's scale sqrt(n) times better than the evidence says. Each side gets
    # sizeSigma * sqrt(n), so together they carry one measurement's information about the shared scale.
    n_sides = 4 * len(markers)
    side_sigma = float(mk["sizeSigma"]) * float(np.sqrt(max(n_sides, 1)))
    report["sizeFactorSigma"] = side_sigma
    for m in markers:
        for k in range(4):
            a, b = corner_id(m, k), corner_id(m, (k + 1) % 4)
            g.add_factor(G.Factor(f"size/{a}-{b}", "marker_size", [a, b], size, side_sigma, "markers:print"))
    report["scans"] = []
    for sc in evidence.get("scans") or []:
        seen = [q for q in sc["points"] if q["point"] in pts]
        if len(seen) < 3:
            report["scans"].append({"id": sc["id"], "skipped": f"{len(seen)} of its points are placed; 3 are needed"})
            continue
        # its start: the scan's points moved rigidly onto the photos' start (a scan's scale is its own)
        _, Rs, ts = se3.umeyama([q["p"] for q in seen], [pts[q["point"]] for q in seen], with_scale=False)
        g.add_node(G.Node(sc["id"], "scan_pose", [sc["id"]], {"R": Rs, "c": ts}))
        for q in seen:
            g.add_factor(G.Factor(f"{sc['id']}/{q['point']}", "scan_point", [sc["id"], q["point"]], list(q["p"]),
                                  float(sc["sigma"]), f"scan:{sc['id']}", kernel=settings["kernel"]))
        report["scans"].append({"id": sc["id"], "points": len(seen)})
    sketch = [d for d in evidence.get("sketch") or [] if d["a"] in pts and d["b"] in pts]
    report["sketchDimensions"] = len(sketch)
    for d in sketch:
        g.add_factor(G.Factor(f"sketch/{d['a']}-{d['b']}", "length", [d["a"], d["b"]], float(d["length"]),
                              float(d["sigma"]), "sketch"))
    if control:
        for c in control:
            if c["point"] in pts:
                g.add_factor(G.Factor(f"control/{c['point']}", "control_prior", [c["point"]], list(c["p"]),
                                      float(c["sigma"]), "survey"))
    elif gnss:
        from tools.factorgraph import place  # noqa: F401  (registers camera_geo)
        g.add_node(G.Node("heading", "heading", [], {"v": [float(gnss["heading"])]}))
        g.add_node(G.Node("geo", "geo", [], {"v": [float(v) for v in gnss["origin"]]}))
        # The project frame is the person's choice, not a measurement: held as tight priors.
        g.add_factor(G.Factor("project/heading", "heading_prior", ["heading"], float(gnss["heading"]), 1e-7,
                              "project frame: its stated heading"))
        g.add_factor(G.Factor("project/geo", "geo_prior", ["geo"], [float(v) for v in gnss["origin"]], 1e-10,
                              "project frame: its stated origin"))
        for f in gnss["fixes"]:
            if f["photo"] in cams:
                g.add_factor(G.Factor(f"gnss/{f['photo']}", "camera_geo", [f["photo"], "heading", "geo"],
                                      {"lat": f["lat"], "lon": f["lon"], "h": f["h"]},
                                      [float(v) for v in f["sigma"]], f"gnss:{f['photo']}"))
    else:
        first = next(p["id"] for p in evidence["photos"] if p["id"] in cams)
        R, c = cams[first]
        g.add_factor(G.Factor(f"gauge/{first}", "gauge_prior", [first], {"R": R.tolist(), "c": c.tolist()}, 1e-6,
                              "gauge: fixes the local frame"))
        report["gaugePhoto"] = first
    log(f"model: {report['photosPlaced']}/{report['photos']} photos placed, {report['markersPlaced']} markers, "
        f"{len(g.factors)} factors; frame {report['frame']}")
    return g, report


def model_scene(evidence_path: Path, *, log=print) -> tuple[G.Solution, dict]:
    evidence_path = Path(evidence_path)
    ev = load_evidence(evidence_path)
    g, report = build(ev, evidence_path.parent, log=log)
    sol = G.solve(g)
    log(f"model: {sol.message}; gauge fixed: {sol.settings.get('gaugeFixed')}; version {sol.version}")
    return sol, report
