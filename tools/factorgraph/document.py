"""The factor graph as a document: contract ``factor-graph`` 1.0 (infrastructure ``contracts/factor-graph``).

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
from tools.factorgraph import schema_lite

VERSION = "1.0"
HERE = Path(__file__).resolve().parent / "contracts" / "factor-graph"
SCHEMA = json.loads((HERE / "schema.json").read_text(encoding="utf-8"))
TYPES = json.loads((HERE / "types.json").read_text(encoding="utf-8"))
POINT_TYPES = tuple(TYPES["pointTypes"])


def register_all() -> None:
    """Import every module that registers a type, so a document of any listed type can be read."""
    from tools.factorgraph import levels, place, runs  # noqa: F401
    levels.register()
    runs.register()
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
    nodes = [{"id": n.id, "type": n.type, "evidence": list(n.evidence), "value": _plain(n.value)}
             for n in graph.nodes.values()]
    factors = []
    for f in graph.factors:
        d = {"id": f.id, "type": f.type, "nodes": list(f.nodes), "measurement": _plain(f.measurement),
             "sigma": _plain(f.sigma), "source": f.source, "kind": f.kind, "kernel": f.kernel, "enabled": f.enabled}
        if f.K is not None:
            d["K"] = _plain(f.K)
        if f.switchable:
            d["switchable"] = True
        if f.timestamp:
            d["timestamp"] = f.timestamp
        if f.derived_from:
            d["derivedFrom"] = [str(x) for x in f.derived_from]
        if f.frame:
            d["frame"] = f.frame
        factors.append(d)
    doc = {"version": VERSION, **({"about": about} if about else {}), "nodes": nodes, "factors": factors}
    errs = validate(doc)
    if errs:
        raise ValueError("the graph breaks contract factor-graph 1.0:\n  " + "\n  ".join(errs[:20]))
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
        return node_type not in POINT_TYPES and node_type != "camera_pose"
    return node_type == want


def _factor_errors(f: dict, types: dict) -> list[str]:
    missing = [n for n in f["nodes"] if n not in types]
    if missing:
        return [f"factor {f['id']}: nodes {missing} are not in the graph"]
    errs = []
    want = _wanted(TYPES["factors"][f["type"]]["nodes"], len(f["nodes"]))
    for i, (nid, w) in enumerate(zip(f["nodes"], want)):
        if not _fits(types[nid], w):
            errs.append(f"factor {f['id']}: node {i} ({nid}) is a {types[nid]}, the type wants a {w}")
    if isinstance(f["sigma"], list) and len(f["sigma"]) not in (1, _rows(f)):
        errs.append(f"factor {f['id']}: {len(f['sigma'])} sigmas for {_rows(f)} rows")
    if f["type"] == "corner_group":
        errs += _corner_group_errors(f)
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
    """Every way ``doc`` breaks factor-graph 1.0: the schema, then what it cannot check (ids, node types in order,
    a corner group's sizes)."""
    errs = schema_lite.errors(SCHEMA, doc)
    if errs:
        return errs
    types: dict[str, str] = {}
    for n in doc["nodes"]:
        if n["id"] in types:
            errs.append(f"node {n['id']}: twice")
        types[n["id"]] = n["type"]
    seen: set[str] = set()
    for f in doc["factors"]:
        if f["id"] in seen:
            errs.append(f"factor {f['id']}: twice")
        seen.add(f["id"])
        errs += _factor_errors(f, types)
    return errs


def _rows(f: dict) -> int:
    """The rows of a factor, for the sigma count (None-safe: an unknown count takes any length)."""
    fixed = {"reprojection": 2, "control_prior": 3, "gauge_prior": 6, "marker_size": 1, "length": 1,
             "heading_prior": 1, "clock_prior": 1, "geo_prior": 2, "sun_shadow": 3, "station": 3,
             "sun_direction": 3, "sun_ephemeris": 2, "camera_geo": 3, "camera_height": 1, "run_member": 6,
             "run_point": 3, "run_prior": 7, "part_prior": 11, "horizon_line": 2, "line_offset_prior": 1,
             "level_prior": 1, "corner_on_level": 3}
    if f["type"] in fixed:
        return fixed[f["type"]]
    m = f["measurement"]
    for key in ("points", "reach", "b"):
        if isinstance(m, dict) and key in m:
            return len(m[key])
    if f["type"] == "corner_group":
        return 2 * len(m["px"])
    return len(f["sigma"])


def from_document(doc: dict) -> G.Graph:
    errs = validate(doc)
    if errs:
        raise ValueError("not a factor-graph 1.0 document:\n  " + "\n  ".join(errs[:20]))
    register_all()
    g = G.Graph()
    for n in doc["nodes"]:
        g.add_node(G.Node(n["id"], n["type"], list(n["evidence"]), n["value"]))
    for f in doc["factors"]:
        g.add_factor(G.Factor(f["id"], f["type"], list(f["nodes"]), f["measurement"], f["sigma"], f["source"],
                              timestamp=f.get("timestamp"), kernel=f["kernel"], switchable=f.get("switchable", False),
                              enabled=f["enabled"], K=f.get("K"), kind=f["kind"],
                              derived_from=list(f.get("derivedFrom", [])), frame=f.get("frame")))
    return g


def write(graph: G.Graph, path: Path, *, about: str | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_document(graph, about=about), indent=1), encoding="utf-8")
    return path


def read(path: Path) -> G.Graph:
    return from_document(json.loads(Path(path).read_text(encoding="utf-8")))
