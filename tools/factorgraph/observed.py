"""A graph from named observations: any front-end's (or an agent's) pixels, with the place's and the day's facts.

``model.py`` builds a graph from printed markers (L0). Everything else (a building's corners, a sphere's ground
line, a figure "1") reaches the graph as named points seen in photos; this module takes them as one JSON file
(``observations.json``) and adds the facts the handoff gives:

    {"photos":       [{"id", "K"}],                              # from evidence.json
     "points":       {"<id>": {"p": [x, y, z]}},                   # initial guesses, in the frame you chose
     "observations": [{"photo", "point", "px": [u, v], "sigmaPx"}],
     "groups":       [{"photo", "points": [ids], "px": [[u, v], ...], "covariance": 2N x 2N}],   # corners.py
     "lengths":      [{"a", "b", "m", "sigma", "source"}],         # a tape; two corners of the figure "1"
     "where":        {"latitude", "longitude", "sigmaDeg"},        # evidence.json's, as given
     "when":         {"time", "sigmaS"},                           # evidence.json's, as given
     "shadows":      [{"caster", "shadow", "sigmaRad"}],           # a point and where its shadow falls
     "settings":     {"kernel": "huber"}}                          # optional

A body with corners (L1's case) gets its corners from ``tools/survey/corners.py``: the agent names each corner and
its two edges in the photo's trace, the tool measures the crossing, and the photo's corners come back as one group
with their joint covariance (corners that share an edge share its error). ``corners.as_group`` writes the entry;
it enters as one ``corner_group`` factor. A corner the tool refused enters as an ordinary observation, its hint
with the agent's point sigma.

Every photo with four or more observed points gets an initial pose (SQPnP on the initial points). The frame is the
first placed photo's (a gauge prior on it); lengths give the scale. With ``where``, ``when`` and at least one
shadow, the heading (the compass bearing of the frame's +Y), the clock (seconds after the stated time) and the
place are nodes with their priors, and each shadow is a ``sun_shadow`` factor: north comes out with its sigma, and
a wrong clock or place is a residual.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import sun as SUN
from tools.factorgraph.model import _camera_from_points

KEYS = {"photos", "points", "observations", "groups", "lengths", "where", "when", "shadows", "settings"}


def load(path: Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    unknown = set(doc) - KEYS
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)} (known: {sorted(KEYS)})")
    if "observations" not in doc and "groups" not in doc:
        raise ValueError(f"{path}: no 'observations' and no 'groups'")
    for key in ("photos", "points"):
        if key not in doc:
            raise ValueError(f"{path}: no {key!r}")
    return doc


def initial_heading(doc: dict, pts: dict) -> float:
    """The heading that turns the first shadow onto the sun's azimuth at the stated place and time."""
    s = doc["shadows"][0]
    d = np.asarray(pts[s["caster"]]) - np.asarray(pts[s["shadow"]])
    az, _ = SUN.position(doc["where"]["latitude"], doc["where"]["longitude"], doc["when"]["time"])
    bearing_in_frame = float(np.degrees(np.arctan2(d[0], d[1])))   # from the frame's +Y, toward +X
    return (az - bearing_in_frame) % 360.0


def build(doc: dict, *, log=print) -> tuple[G.Graph, dict]:
    settings = {"kernel": "huber", **doc.get("settings", {})}
    pts = {k: np.asarray(v["p"], dtype=float) for k, v in doc["points"].items()}
    Ks = {p["id"]: np.asarray(p["K"], dtype=float) for p in doc["photos"]}
    seen: dict[str, list] = {}
    for gr in doc.get("groups", []):
        if gr["photo"] not in Ks:
            raise ValueError(f"group in unknown photo {gr['photo']}")
        if len(gr["points"]) != len(gr["px"]) or np.shape(gr["covariance"]) != (2 * len(gr["px"]),) * 2:
            raise ValueError(f"group in {gr['photo']}: a pixel per point and a 2N x 2N covariance")
        for k, px in zip(gr["points"], gr["px"]):
            if k not in pts:
                raise ValueError(f"group in {gr['photo']}: unknown point {k}")
            seen.setdefault(gr["photo"], []).append({"photo": gr["photo"], "point": k, "px": px})
    for o in doc.get("observations", []):
        if o["photo"] not in Ks:
            raise ValueError(f"observation of {o['point']} in unknown photo {o['photo']}")
        if o["point"] not in pts:
            raise ValueError(f"observation in {o['photo']} of unknown point {o['point']}")
        seen.setdefault(o["photo"], []).append(o)
    cams, skipped = {}, []
    for ph in doc["photos"]:
        obs = seen.get(ph["id"], [])
        if len(obs) < 4:
            skipped.append({"photo": ph["id"], "why": f"{len(obs)} observed points; 4 are needed to place it"})
            continue
        P = np.array([pts[o["point"]] for o in obs])
        uv = np.array([o["px"] for o in obs], dtype=float)
        pose = _camera_from_points(Ks[ph["id"]], P, uv)
        if pose is None:
            skipped.append({"photo": ph["id"], "why": "SQPnP found no pose from the initial points"})
            continue
        cams[ph["id"]] = pose
    if not cams:
        raise ValueError("no photo could be placed")
    for s in skipped:
        log(f"observed: {s['photo']} left out: {s['why']}")
    g = G.Graph()
    for p, (R, c) in cams.items():
        g.add_node(G.Node(p, "camera_pose", [p], {"R": R, "c": c}))
    for k, v in pts.items():
        g.add_node(G.Node(k, "tie_point", [], {"p": v}))
    for o in doc.get("observations", []):
        if o["photo"] in cams:
            g.add_factor(G.Factor(f"reproj/{o['photo']}/{o['point']}", "reprojection", [o["photo"], o["point"]],
                                  list(map(float, o["px"])), float(o["sigmaPx"]), f"photo:{o['photo']}",
                                  kernel=settings["kernel"], K=Ks[o["photo"]].tolist()))
    if doc.get("groups"):
        from tools.survey import corners as CORNERS
        CORNERS.register()
    for gr in doc.get("groups", []):
        if gr["photo"] in cams and gr["points"]:
            g.add_factor(G.Factor(f"corners/{gr['photo']}", "corner_group", [gr["photo"], *gr["points"]],
                                  {"corners": list(gr["points"]), "px": gr["px"], "covariance": gr["covariance"],
                                   "method": gr.get("method")}, 1.0, gr.get("source", f"photo:{gr['photo']}"),
                                  kernel=settings["kernel"], K=Ks[gr["photo"]].tolist(),
                                  kind=gr.get("kind", "uncalibrated")))
    for i, ln in enumerate(doc.get("lengths", [])):
        g.add_factor(G.Factor(f"length/{i}/{ln['a']}-{ln['b']}", "length", [ln["a"], ln["b"]], float(ln["m"]),
                              float(ln["sigma"]), ln.get("source", "length")))
    first = next(p["id"] for p in doc["photos"] if p["id"] in cams)
    R, c = cams[first]
    g.add_factor(G.Factor(f"gauge/{first}", "gauge_prior", [first], {"R": R.tolist(), "c": c.tolist()}, 1e-6,
                          "gauge: fixes the frame (the first placed photo's initial pose)"))
    report = {"photos": len(doc["photos"]), "photosPlaced": len(cams), "skipped": skipped, "gaugePhoto": first,
              "lengths": len(doc.get("lengths", [])), "shadows": 0}
    if doc.get("shadows"):
        if not (doc.get("where") and doc.get("when")):
            raise ValueError("shadows need where and when: the sun's direction is the place's at that time")
        w, t = doc["where"], doc["when"]
        h0 = initial_heading(doc, pts)
        g.add_node(G.Node("heading", "heading", [], {"v": [h0]}))
        g.add_node(G.Node("clock", "clock", [], {"v": [0.0]}))
        g.add_node(G.Node("geo", "geo", [], {"v": [w["latitude"], w["longitude"]]}))
        # the heading is free (any bearing): a prior 1e4 deg wide only keeps the solve well posed
        g.add_factor(G.Factor("heading/free", "heading_prior", ["heading"], h0, 1e4, "none: north is unknown"))
        g.add_factor(G.Factor("clock/stated", "clock_prior", ["clock"], 0.0, float(t["sigmaS"]), "when: the clock"))
        g.add_factor(G.Factor("geo/stated", "geo_prior", ["geo"], [w["latitude"], w["longitude"]],
                              float(w["sigmaDeg"]), "where: the phone"))
        for i, s in enumerate(doc["shadows"]):
            g.add_factor(G.Factor(f"sun/{i}/{s['caster']}-{s['shadow']}", "sun_shadow",
                                  ["heading", "clock", "geo", s["caster"], s["shadow"]], {"when": t["time"]},
                                  float(s.get("sigmaRad", 0.005)), "the sun"))
        report.update(shadows=len(doc["shadows"]), initialHeadingDeg=h0)
    log(f"observed: {len(cams)}/{len(doc['photos'])} photos placed, {len(pts)} points, {len(g.factors)} factors")
    return g, report


def model(path: Path, *, log=print) -> tuple[G.Solution, dict]:
    g, report = build(load(path), log=log)
    sol = G.solve(g)
    if "heading" in sol.estimates:
        report["headingDeg"] = float(sol.estimates["heading"]["v"][0]) % 360.0
        cov = sol.covariance.get("heading")
        report["headingSigmaDeg"] = float(np.sqrt(cov[0, 0])) if cov is not None else None
    log(f"observed: {sol.message}; gauge fixed: {sol.settings.get('gaugeFixed')}")
    return sol, report
