"""The factor graph as a document: contract ``factor-graph`` 1.1 (infrastructure ``contracts/factor-graph``).

    doc = document.to_document(graph, about="...")      # every node and factor, kind written out
    graph = document.from_document(doc)                  # refuses a document that breaks the contract
    document.validate(doc)                               # [] when the contract takes it

The contract lists every node and factor type with its shape (``contracts/factor-graph/schema.json``) and each
factor's node types in order (``types.json``). A type registered by a tool but not listed there is refused, here and
by ``unlisted_types``: a new kind of evidence is added to the contract first. ``to_document`` then
``from_document`` gives a graph with the same evidence hash, so a solve can be replayed from its file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from tools.factorgraph import graph as G
from tools.cameras import model as cam_model
from tools.factorgraph import schema_lite

VERSION = "1.1"
CAMERA_MODEL_TYPES = ("camera_calibration", "image_geometry")
#: nodes that are not unknowns of the continuous solve: kept beside the graph's nodes
HELD_TYPES = (*CAMERA_MODEL_TYPES, "choice")
HERE = Path(__file__).resolve().parent / "contracts" / "factor-graph"
SCHEMA = json.loads((HERE / "schema.json").read_text(encoding="utf-8"))
TYPES = json.loads((HERE / "types.json").read_text(encoding="utf-8"))
POINT_TYPES = tuple(TYPES["pointTypes"])


def register_all() -> None:
    """Import every module that registers a type, so a document of any listed type can be read."""
    from tools.factorgraph import levels, place, runs, sky, staged  # noqa: F401
    levels.register()
    runs.register()
    staged.register()
    sky.register()
    try:
        from tools.survey import corners, horizon, parts
    except ImportError:          # the survey tools need cv2; a graph without their types is read without them
        return
    parts.register()
    corners.register()
    horizon.register()


def unlisted_types() -> dict:
    """Registered node and factor types the contract does not list (should be empty)."""
    register_all()
    return {"nodes": sorted(set(G.NODE_TYPES) - set(TYPES["nodes"])),
            "factors": sorted(set(G.FACTOR_TYPES) - set(TYPES["factors"]))}


def _plain(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def to_document(graph: G.Graph, *, about: str | None = None) -> dict:
    """The graph as a document: 1.1 with ``pixels: corner``, or 1.0 for a graph read from a 1.0 document."""
    nodes = [{"id": n.id, "type": n.type, "evidence": list(n.evidence), "value": _plain(n.value)}
             for n in graph.nodes.values()]
    nodes += [{"id": nid, "type": t, "evidence": list(ev), "value": _plain(v)}
              for nid, (t, ev, v) in graph.camera_models.items()]
    nodes += [{"id": nid, "type": "choice", "evidence": list(ev), "value": _plain(v)}
              for nid, (ev, v) in graph.choices.items()]
    factors = []
    for f in graph.factors:
        d = {"id": f.id, "type": f.type, "nodes": list(f.nodes), "measurement": _plain(f.measurement),
             "sigma": _plain(f.sigma), "source": f.source, "kind": f.kind, "kernel": f.kernel, "enabled": f.enabled}
        if f.K is not None and not f.camera:          # a camera model's K is derived, never written
            d["K"] = _plain(f.K)
        if f.switchable:
            d["switchable"] = True
        if f.timestamp:
            d["timestamp"] = f.timestamp
        if f.derived_from:
            d["derivedFrom"] = [str(x) for x in f.derived_from]
        if f.frame:
            d["frame"] = f.frame
        if f.camera:
            d["camera"] = dict(f.camera)
        if f.when:
            d["when"] = dict(f.when)
        factors.append(d)
    if graph.pixels == "opencv":
        if graph.camera_models or graph.choices:
            raise ValueError("a graph read from a 1.0 document (OpenCV pixels) holds no camera models or choices")
        head = {"version": "1.0"}
    else:
        head = {"version": VERSION, "pixels": "corner"}
    doc = {**head, **({"about": about} if about else {}), "nodes": nodes, "factors": factors}
    errs = validate(doc)
    if errs:
        raise ValueError(f"the graph breaks contract factor-graph {head['version']}:\n  " + "\n  ".join(errs[:20]))
    return doc


def _wanted(spec: list, count: int) -> list[str]:
    """The node type each of a factor's ``count`` nodes must have (``*`` repeats the one before it)."""
    if spec[-1] == "*":
        return [spec[i] if i < len(spec) - 1 else spec[-2] for i in range(count)]
    return [spec[min(i, len(spec) - 1)] for i in range(count)]


def _fits(node_type: str, want: str) -> bool:
    if want == "point":
        return node_type in POINT_TYPES
    if want == "any":
        return node_type not in POINT_TYPES and node_type not in ("camera_pose", "scan_pose")
    return node_type == want


def _factor_errors(f: dict, types: dict) -> list[str]:
    missing = [n for n in f["nodes"] if n not in types]
    if missing:
        return [f"factor {f['id']}: nodes {missing} are not in the graph"]
    errs = []
    spec = TYPES["factors"][f["type"]]
    by_frame = spec.get("nodesByFrame", {})
    listed = by_frame.get(f.get("frame"), spec["nodes"])
    want = _wanted(listed, len(f["nodes"]))
    if by_frame and len(f["nodes"]) != len(listed):
        errs.append(f"factor {f['id']}: {len(f['nodes'])} nodes, a {f['type']}"
                    f"{' in frame ' + f['frame'] if f.get('frame') in by_frame else ''} has {len(listed)}")
    for i, (nid, w) in enumerate(zip(f["nodes"], want)):
        if not _fits(types[nid], w):
            errs.append(f"factor {f['id']}: node {i} ({nid}) is a {types[nid]}, the type wants a {w}")
    if isinstance(f["sigma"], list) and len(f["sigma"]) not in (1, _rows(f)):
        errs.append(f"factor {f['id']}: {len(f['sigma'])} sigmas for {_rows(f)} rows")
    if f["type"] == "corner_group":
        errs += _corner_group_errors(f)
    if f["type"] == "rotation_prior":
        n = sum(a in f["measurement"] for a in ("heading", "pitch", "roll"))
        k = len(f["sigma"]) if isinstance(f["sigma"], list) else 1
        if k != n:
            errs.append(f"factor {f['id']}: {k} sigmas for {n} angles (one per given angle: heading, pitch, roll)")
    return errs


def _choice_errors(n: dict) -> list[str]:
    vals = n["value"]["values"]
    ids = [v["id"] for v in vals]
    errs = []
    if len(set(ids)) != len(ids):
        errs.append(f"node {n['id']}: a choice with one value twice: {ids}")
    total = sum(float(v["prior"]) for v in vals)
    if abs(total - 1.0) > 1e-6:
        errs.append(f"node {n['id']}: its priors sum to {total:.6g}, not 1")
    return errs


def _when_errors(f: dict, types: dict, values: dict) -> list[str]:
    errs = []
    for cid, vid in f.get("when", {}).items():
        if types.get(cid) != "choice":
            errs.append(f"factor {f['id']}: when names {cid!r}, which is not a choice node")
        elif vid not in [v["id"] for v in values[cid]["values"]]:
            errs.append(f"factor {f['id']}: when gives choice {cid!r} the value {vid!r}, which it does not have")
    return errs


def _corner_group_errors(f: dict) -> list[str]:
    m, n = f["measurement"], len(f["nodes"]) - 1
    errs = []
    if len(m["corners"]) != n or len(m["px"]) != n:
        errs.append(f"factor {f['id']}: {n} points, {len(m['corners'])} corners, {len(m['px'])} pixels")
    if len(m["covariance"]) != 2 * n or any(len(r) != 2 * n for r in m["covariance"]):
        errs.append(f"factor {f['id']}: the covariance is not {2 * n} x {2 * n}")
    return errs


def validate(doc: Any) -> list[str]:
    """Every way ``doc`` breaks factor-graph 1.0 or 1.1: the schema, then what it cannot check (ids, node types in
    order, a corner group's sizes, camera models against contract ``cameras`` and the K rule)."""
    errs = schema_lite.errors(SCHEMA, doc)
    if errs:
        return errs
    types: dict[str, str] = {}
    values: dict[str, Any] = {}
    since11 = TYPES.get("since11", {})
    for n in doc["nodes"]:
        if n["id"] in types:
            errs.append(f"node {n['id']}: twice")
        types[n["id"]] = n["type"]
        values[n["id"]] = n["value"]
        if doc["version"] == "1.0" and n["type"] in since11.get("nodes", ()):
            errs.append(f"node {n['id']}: a {n['type']} needs factor-graph 1.1")
        if n["type"] == "choice":
            errs += _choice_errors(n)
        if n["type"] in CAMERA_MODEL_TYPES:
            target = "calibration" if n["type"] == "camera_calibration" else "imageGeometry"
            errs += [f"node {n['id']}: {e}" for e in cam_model.validate(n["value"], target)]
    seen: set[str] = set()
    for f in doc["factors"]:
        if f["id"] in seen:
            errs.append(f"factor {f['id']}: twice")
        seen.add(f["id"])
        if doc["version"] == "1.0":
            if f["type"] in since11.get("factors", ()):
                errs.append(f"factor {f['id']}: a {f['type']} needs factor-graph 1.1")
            errs += [f"factor {f['id']}: {k} needs factor-graph 1.1" for k in since11.get("fields", ()) if k in f]
        ferrs = _factor_errors(f, types) + _when_errors(f, types, values)
        errs += ferrs
        if "camera" in f and not ferrs:
            try:
                _camera_K(f, types, values)
            except ValueError as e:
                errs.append(f"factor {f['id']}: {e}")
    return errs


def _camera_K(f: dict, types: dict, values: dict) -> list:
    """The effective K of a factor's camera model (the K rule): refused when its given K disagrees, or when the
    model is not yet one a solve can hold (a plain pinhole with crop and resize kept in K)."""
    cal_id, geo_id = f["camera"]["calibration"], f["camera"]["imageGeometry"]
    if types.get(cal_id) != "camera_calibration" or types.get(geo_id) != "image_geometry":
        raise ValueError(f"camera {f['camera']} must name a camera_calibration and an image_geometry node")
    cal, geo = values[cal_id], values[geo_id]
    doc = {"version": "1.0", "calibration": cal, "imageGeometry": geo,
           "pose": {"frame": {"kind": "project"}, "R": np.eye(3).tolist(), "centreM": [0.0, 0.0, 0.0]}}
    A = cam_model.Camera.from_doc(doc).A
    general = cal["projection"] != "pinhole" or cal["distortion"]["model"] != "none" or \
        abs(A[0, 1]) > 1e-12 or abs(A[1, 0]) > 1e-12 or np.abs(A[2] - [0, 0, 1]).max() > 1e-12
    if general:     # no K holds it: the solve projects through the camera model itself (``graph.built``)
        if "K" in f:
            raise ValueError(f"a K is given for a {cal['projection']} camera with {cal['distortion']['model']} "
                             "distortion or turned, mirrored or warped picture, which no K holds: the K rule "
                             "refuses it")
        return None
    (fx, fy), (cx, cy) = cal["focalPx"], cal["principalPx"]
    K = (A @ np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])).tolist()
    if "K" in f:
        given = np.asarray(f["K"], dtype=np.float64)
        if np.abs(given - np.asarray(K)).max() > 1e-6 * max(1.0, float(np.abs(K).max())):
            raise ValueError(f"its K {np.round(given, 4).tolist()} disagrees with its camera model's "
                             f"{np.round(K, 4).tolist()}: the K rule refuses it")
    return K


def _rows(f: dict) -> int:
    """The rows of a factor, for the sigma count (None-safe: an unknown count takes any length)."""
    fixed = {"reprojection": 2, "control_prior": 3, "gauge_prior": 6, "marker_size": 1, "length": 1,
             "heading_prior": 1, "clock_prior": 1, "geo_prior": 2, "sun_shadow": 3, "station": 3,
             "sun_direction": 3, "sun_ephemeris": 2, "camera_geo": 3, "camera_height": 1, "run_member": 6,
             "run_point": 3, "run_prior": 7, "part_prior": 11, "horizon_line": 2, "line_offset_prior": 1,
             "level_prior": 1, "corner_on_level": 3, "focal_prior": 1, "place_region": 1, "stated_pose": 2,
             "rig_offset": 2, "scan_point": 3}
    if f["type"] in fixed:
        return fixed[f["type"]]
    m = f["measurement"]
    if f["type"] == "surface_tie":           # its "b" is matched pixels, 2 rows each, not a linear "b"
        return 2 * len(m["a"])
    for key in ("points", "reach", "b"):
        if isinstance(m, dict) and key in m:
            return len(m[key])
    if f["type"] == "corner_group":
        return 2 * len(m["px"])
    if f["type"] == "line_of_sight":
        return len(f["nodes"]) - 1
    if f["type"] == "rotation_prior":
        return sum(a in m for a in ("heading", "pitch", "roll"))
    return len(f["sigma"])


def from_document(doc: dict) -> G.Graph:
    errs = validate(doc)
    if errs:
        raise ValueError("not a factor-graph 1.0 or 1.1 document:\n  " + "\n  ".join(errs[:20]))
    register_all()
    g = G.Graph(pixels="corner" if doc["version"] == "1.1" else "opencv")
    types = {n["id"]: n["type"] for n in doc["nodes"]}
    values = {n["id"]: n["value"] for n in doc["nodes"]}
    for n in doc["nodes"]:
        if n["type"] in CAMERA_MODEL_TYPES:
            g.camera_models[n["id"]] = (n["type"], list(n["evidence"]), n["value"])
        elif n["type"] == "choice":
            g.choices[n["id"]] = (list(n["evidence"]), n["value"])
        else:
            g.add_node(G.Node(n["id"], n["type"], list(n["evidence"]), n["value"]))
    for f in doc["factors"]:
        K = _camera_K(f, types, values) if "camera" in f else f.get("K")
        g.add_factor(G.Factor(f["id"], f["type"], list(f["nodes"]), f["measurement"], f["sigma"], f["source"],
                              timestamp=f.get("timestamp"), kernel=f["kernel"], switchable=f.get("switchable", False),
                              enabled=f["enabled"], K=K, kind=f["kind"],
                              derived_from=list(f.get("derivedFrom", [])), frame=f.get("frame"),
                              camera=dict(f["camera"]) if "camera" in f else None,
                              when=dict(f["when"]) if "when" in f else None))
    return g


def write(graph: G.Graph, path: Path, *, about: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_document(graph, about=about), indent=1), encoding="utf-8")
    return path


def read(path: Path) -> G.Graph:
    return from_document(json.loads(Path(path).read_text(encoding="utf-8")))
