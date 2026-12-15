"""A solved factor graph as one HTML page: its nodes, its factors, what each factor's error is in sigmas, how much each
kind of evidence weighs, where the misfit sits, and what comes out with how sure.

    python -m tools.factorgraph.report graph.json --out graph.html [--photos DIR] [--title TEXT]

The graph is a ``factor-graph`` 1.0 document (``document.py``); it is solved here (``graph.solve``) and every number
on the page is read from that solve: nothing is typed. ``--photos``: a folder with a picture per camera, named as
the camera node's id ends (``cam/v05`` -> ``v05.png`` or ``v05.jpg``), shown when the pointer is over the camera.

The page has no prose: the families are named by their factor type and their source strings, as the graph holds them.

``--solutions FILE`` (``{camera node id: cameras 1.1 solution}``, as ``alignment.align`` gives them) or ``--align``
(the solutions made here, ``alignment.align``) adds the camera section: each camera's status, its candidates with
their stage, weight and what decided them, and a path drawn as the camera's distance from what it sees against its
focal length, with the fit along it below on the same focal axis.

Before anything is drawn the input is checked (``check``): a file that is not a factor-graph document (an agent's
``result.json`` is a summary, not a graph), one that breaks the contract, one with no factor to solve, or a solve
that fails gives a page that says only that, with why. A graph that solves but is suspect (not converged, nodes no
factor ties, a camera without a measurement, a family that fits far inside its sigma as a solve's own prediction
would) is drawn, with those findings listed at the top. ``"usable"`` in the data says which.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

from tools.factorgraph import document as DOC
from tools.factorgraph import graph as G

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "report_template.html"
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")

#: the unit of a family's rows, where the factor type's module says it; a family without one is weighed only against
#: itself on the page
UNITS = {"reprojection": "px", "corner_group": "px", "control_prior": "m", "marker_size": "m", "length": "m",
         "heading_prior": "deg", "clock_prior": "s", "geo_prior": "deg", "camera_height": "m",
         "corner_on_level": "m", "level_prior": "m", "station": "m", "camera_geo": "m",
         "sun_ephemeris": "deg", "sun_direction": "rad"}
#: the unit of a scalar node's numbers
NODE_UNITS = {"heading": "deg", "clock": "s", "geo": "deg", "level_offset": "m", "camera_calibration": "px"}
NODE_LABELS = {"geo": ["latitude", "longitude"], "heading": ["bearing"], "clock": ["clock adjustment"],
               "level_offset": ["offset"], "camera_calibration": ["focal length"]}


def _f(x) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _factor_cost(row: dict, k: float | None) -> tuple[float, int]:
    """A factor's cost as the solver counts it (½ e², or Huber's on the factor's norm, per group for a block
    factor), and how many of its norms are beyond ``k``."""
    norms = [math.sqrt(g["chi2"]) for g in row["groups"]] if "groups" in row else [math.sqrt(row["chi2"])]
    cost, beyond = 0.0, 0
    for e in norms:
        if k is not None and e > k:
            cost += k * e - 0.5 * k * k
            beyond += 1
        else:
            cost += 0.5 * e * e
    return cost, beyond


def _type(g: G.Graph, nid: str) -> str:
    return g.nodes[nid].type if nid in g.nodes else g.camera_models[nid][0]


def _node_numbers(node_type: str, est: dict, cov: np.ndarray | None) -> dict:
    """The numbers a node holds, with labels, units and (when the solve gives a covariance) sigmas."""
    sd = None if cov is None else np.sqrt(np.clip(np.diag(np.asarray(cov, float)), 0, None))
    if "R" in est:  # a camera: its centre, and how sure its direction is (the largest turn sigma, degrees)
        out = {"labels": ["x", "y", "z"], "units": ["m"] * 3, "value": [_f(v) for v in est["c"]],
               "sigma": None if sd is None else [_f(v) for v in sd[3:]]}
        if cov is not None:
            out["turnSigmaDeg"] = _f(math.degrees(math.sqrt(max(np.linalg.eigvalsh(np.asarray(cov)[:3, :3]).max(), 0))))
            out["positionSigmaM"] = _f(math.sqrt(max(float(np.trace(np.asarray(cov)[3:, 3:])), 0)))
        return out
    if "v" in est:
        v = np.atleast_1d(np.asarray(est["v"], float))
        labels = NODE_LABELS.get(node_type) or [f"v{i}" for i in range(len(v))]
        unit = NODE_UNITS.get(node_type, "")
        return {"labels": labels[: len(v)], "units": [unit] * len(v), "value": [_f(x) for x in v],
                "sigma": None if sd is None else [_f(x) for x in sd]}
    p = np.asarray(est["p"], float)
    return {"labels": ["x", "y", "z"][: len(p)], "units": ["m"] * len(p), "value": [_f(x) for x in p],
            "sigma": None if sd is None else [_f(x) for x in sd]}


def _short(m) -> str:
    s = json.dumps(m)
    return s if len(s) <= 120 else s[:117] + "..."


def camera_section(g: G.Graph, solutions: dict) -> list[dict]:
    """Per camera with a solution: its status and candidates, each path as focal length against the distance from
    the centre of what the camera sees (``alignment``'s scene centre), with the fit along it."""
    from tools.factorgraph import alignment as AL

    out = []
    for cam, sol in solutions.items():
        if cam not in g.nodes:
            raise ValueError(f"a solution for {cam!r}, which is no node of the graph")
        centre = AL._scene_centre(g, cam)
        cands = []
        for c in sol["candidates"]:
            e = {k: c[k] for k in ("id", "representation", "weight", "stage", "hypotheses", "priorSensitivity")}
            e["free"] = len(c["free"])
            e["centreM"] = c["pose"]["centreM"]
            e["distanceM"] = float(np.linalg.norm(np.asarray(c["pose"]["centreM"], float) - centre))
            if "path" in c:
                e["path"] = {"samples": [{"f": s["focalPx"], "d": float(np.linalg.norm(np.asarray(s["centreM"], float) - centre)),
                                          "cost": s["cost"]} for s in c["path"]["samples"]],
                             "ends": c["path"]["ends"], "likely": c["path"].get("likely", [])}
            cands.append(e)
        entry = {"camera": cam, "status": sol["status"], "set": sol["set"], "candidates": cands,
                 "focalPx": sol["camera"]["calibration"].get("focalPx")}
        for k in ("limit", "stoppedAt", "chi2", "conflicts"):
            if k in sol:
                entry[k] = sol[k]
        out.append(entry)
    return out


def build(graph_path: Path, photos: Path | None = None, out_dir: Path | None = None) -> dict:
    return build_with(graph_path, photos, out_dir)


def build_with(graph_path: Path, photos: Path | None = None, out_dir: Path | None = None, *,
               solutions: dict | None = None, align: bool = False) -> dict:
    """The page's data: the graph read from ``graph_path``, solved, and taken apart."""
    graph_path = Path(graph_path)
    doc = json.loads(graph_path.read_text(encoding="utf-8"))
    g = DOC.from_document(doc)
    sol = G.solve(g)
    start_rows = G.residual_rows(g, {nid: G.node_value(n) for nid, n in g.nodes.items()})
    k = sol.settings.get("huberK")
    kernel_of = {f.id: f.kernel for f in g.factors}
    # a calibration whose focal length the solve freed is an unknown like a node: it is drawn as one
    free = [c for c in sol.estimates if c in g.camera_models]
    ids = list(g.nodes) + free
    index = {nid: i for i, nid in enumerate(ids)}

    start_cost = sum(_factor_cost(r, k if kernel_of[r["id"]] == "huber" else None)[0]
                     for r in start_rows if r.get("enabled"))
    factors, per_node = [], [{"factors": 0, "rows": 0, "cost": 0.0, "chi2": 0.0} for _ in ids]
    for r in sol.residuals:
        if not r.get("enabled"):
            continue
        kk = k if kernel_of[r["id"]] == "huber" else None
        cost, beyond = _factor_cost(r, kk)
        sig = np.broadcast_to(np.asarray(r["sigma"], float), (r["dof"],))
        w = [float(v) for v in r["whitened"]]
        fac = {"i": len(factors), "id": r["id"], "family": r["type"], "kind": r["kind"],
               "nodes": [index[n] for n in r["nodes"]], "rows": r["dof"], "sigma": [float(s) for s in sig],
               "w": w, "chi2": r["chi2"], "cost": cost, "huber": kk, "beyond": beyond,
               "over3": int(sum(abs(v) > 3 for v in w)), "inlier": bool(r["inlier"]),
               "rms": math.sqrt(r["chi2"] / max(r["dof"], 1)), "weight": float(np.sum(1.0 / sig ** 2)),
               "source": r["source"], "measurement": _short(r["measurement"])}
        factors.append(fac)
        for n in fac["nodes"]:
            pn = per_node[n]
            pn["factors"] += 1
            pn["rows"] += fac["rows"]
            pn["cost"] += cost
            pn["chi2"] += fac["chi2"]

    fam = {}
    for f in factors:
        e = fam.setdefault(f["family"], {"name": f["family"], "kinds": set(), "unit": UNITS.get(f["family"], ""),
                                         "factors": 0, "rows": 0, "chi2": 0.0, "cost": 0.0, "beyond": 0,
                                         "over3": 0, "outsideGate": 0, "weight": 0.0, "huber": f["huber"],
                                         "sigmas": {}, "ties": set(), "sources": {}})
        e["kinds"].add(f["kind"])
        e["factors"] += 1
        e["rows"] += f["rows"]
        e["chi2"] += f["chi2"]
        e["cost"] += f["cost"]
        e["beyond"] += f["beyond"]
        e["over3"] += f["over3"]
        e["outsideGate"] += 0 if f["inlier"] else 1
        e["weight"] += f["weight"]
        for s in f["sigma"]:
            key = f"{s:.6g}"
            e["sigmas"][key] = e["sigmas"].get(key, 0) + 1
        e["ties"].add(" + ".join(_type(g, ids[n]) for n in f["nodes"]))
        src = f["source"].split(":")[0][:80]
        e["sources"][src] = e["sources"].get(src, 0) + 1
    families = []
    for e in sorted(fam.values(), key=lambda e: ("prior" in e["kinds"], -e["rows"])):
        e["kinds"] = sorted(e["kinds"])
        e["rms"] = math.sqrt(e["chi2"] / max(e["rows"], 1))
        e["sigmas"] = [{"sigma": float(s), "rows": n} for s, n in sorted(e["sigmas"].items(), key=lambda t: float(t[0]))]
        e["ties"] = sorted(e["ties"])
        e["sources"] = [{"source": s, "factors": n} for s, n in sorted(e["sources"].items(), key=lambda t: -t[1])][:4]
        families.append(e)

    photo_of = {}
    if photos is not None:
        files = {p.stem: p for p in Path(photos).iterdir() if p.suffix.lower() in PHOTO_SUFFIXES}
        for nid in ids:
            p = files.get(nid.split("/")[-1])
            if p is not None and nid in g.nodes and g.nodes[nid].type == "camera_pose":
                # a URL: a name with "#" or "?" in it is still the file
                photo_of[nid] = quote(Path(os.path.relpath(p, out_dir)).as_posix()) if out_dir else p.resolve().as_uri()

    nodes = []
    for i, nid in enumerate(ids):
        if nid in g.camera_models:
            f0 = float(g.camera_models[nid][2]["focalPx"][0])
            nums = _node_numbers("camera_calibration", sol.estimates[nid], sol.covariance.get(nid))
            nodes.append({"i": i, "id": nid, "type": "camera_calibration", "role": "global",
                          "evidence": list(g.camera_models[nid][1]), "start": [f0], **nums, **per_node[i],
                          "photo": None})
            continue
        n = g.nodes[nid]
        start = _node_numbers(n.type, {"R": n.value["R"], "c": n.value["c"]} if n.type == "camera_pose"
                              else n.value, None)
        nums = _node_numbers(n.type, sol.estimates[nid], sol.covariance.get(nid))
        nodes.append({"i": i, "id": nid, "type": n.type, "role": "camera" if n.type == "camera_pose" else
                      "global" if n.type in G.SCALAR_NODES else "model", "evidence": list(n.evidence),
                      "start": start["value"], **nums, **per_node[i], "photo": photo_of.get(nid)})

    cameras = None
    if align:
        from tools.factorgraph import alignment as AL
        solutions = AL.align(g, round="report", solve_version=0).solutions
    if solutions is not None:
        cameras = camera_section(g, solutions)
    s = sol.settings
    return {"cameras": cameras, "source": {"graph": graph_path.as_posix(), "about": doc.get("about"), "version": sol.version,
                       "evidenceHash": sol.evidence_hash, "contract": doc.get("version")},
            "solve": {"cost": sol.cost, "start": start_cost, "iterations": sol.iterations,
                      "converged": sol.converged, "message": sol.message,
                      "unknowns": sum(6 if n["role"] == "camera" else len(n["value"]) for n in nodes),
                      "rows": sum(f["rows"] for f in factors), "chi2": sum(f["chi2"] for f in factors),
                      "varianceFactor": sol.variance_factor, "gaugeFixed": s.get("gaugeFixed"),
                      "covarianceWhyNot": s.get("covarianceWhyNot"), "huberK": k},
            "nodes": nodes, "factors": factors, "families": families}


#: a measurement family fitting inside this many sigmas (rms, over at least FAKE_MIN_ROWS rows) fits better than
#: any measurement can: its numbers are most likely the solve's own prediction, not something measured
FAKE_RMS = 0.05
FAKE_MIN_ROWS = 8
#: factor types on a camera that say where it stood, not what it saw
PLACE_ONLY = {"camera_geo", "camera_height"}
#: a variance factor above this: the stated sigmas are far smaller than the misfit
VARIANCE_HIGH = 10.0


def find_graph(path: Path) -> Path:
    """``path`` itself, or for a folder the one ``graph.json`` in it (test fixtures aside)."""
    path = Path(path)
    if not path.is_dir():
        return path
    found = sorted(p for p in path.rglob("graph.json") if "fixtures" not in p.relative_to(path).parts)
    if len(found) != 1:
        raise FileNotFoundError(f"{len(found)} graph.json files under {path.as_posix()}"
                                + (": " + ", ".join(p.relative_to(path).as_posix() for p in found[:5]) if found else ""))
    return found[0]


def check(path: Path) -> tuple[dict | None, list[str]]:
    """The document, or None and why it cannot be drawn."""
    try:
        path = find_graph(path)
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return None, [f"not readable: {e}"]
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        return None, [f"{path.name} is not JSON: {e}"]
    if not isinstance(doc, dict) or "nodes" not in doc or "factors" not in doc:
        keys = ", ".join(list(doc)[:12]) if isinstance(doc, dict) else type(doc).__name__
        return None, [f"{path.name} is not a factor-graph document (no nodes and factors); it holds: {keys}"]
    try:
        g = DOC.from_document(doc)
    except (ValueError, KeyError, TypeError) as e:
        return None, [f"{path.name} breaks the factor-graph contract: {e}"]
    if not any(f.enabled for f in g.factors):
        return None, [f"{path.name} has {len(g.factors)} factors and none is enabled: nothing to solve"]
    return doc, []


def findings(data: dict) -> list[str]:
    """What is suspect in a graph that solved."""
    out, sv = [], data["solve"]
    if not sv["converged"]:
        out.append(f"the solve did not converge: {sv['message']}")
    if sv["covarianceWhyNot"]:
        out.append(f"no sigmas on the results: {sv['covarianceWhyNot']}")
    if sv["varianceFactor"] is not None and sv["varianceFactor"] > VARIANCE_HIGH:
        out.append(f"variance factor {sv['varianceFactor']:.1f}: the misfit is far larger than the stated sigmas")
    for n in data["nodes"]:
        if n["factors"] == 0:
            out.append(f"{n['id']}: no enabled factor ties it")
        elif n["role"] == "camera" and not any(
                f["kind"] != "prior" and n["i"] in f["nodes"] and f["family"] not in PLACE_ONLY
                for f in data["factors"]):
            out.append(f"{n['id']}: no pixel measurement on this camera")
    for f in data["families"]:
        if "prior" not in f["kinds"] and f["rows"] >= FAKE_MIN_ROWS and f["rms"] < FAKE_RMS:
            out.append(f"{f['name']}: {f['rows']} rows fit to {f['rms']:.3f} sigma; a measurement does not fit that "
                       "well, so these may be the solve's own prediction")
    cams = [n for n in data["nodes"] if n["role"] == "camera"]
    if data.get("photosAsked") and cams and not any(n["photo"] for n in cams):
        out.append("no camera's id matched a picture in the photos folder")
    return out


def write(graph_path: Path, out: Path, *, photos: Path | None = None, title: str | None = None,
          solutions: dict | None = None, align: bool = False) -> tuple[Path, dict]:
    """The page at ``out``, and its data (``usable`` and ``problems`` say whether it could be drawn and what is
    suspect)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc, problems = check(graph_path)
    if doc is None:
        data = {"usable": False, "problems": problems, "source": {"graph": Path(graph_path).as_posix()}}
    else:
        graph_path = find_graph(graph_path)
        try:
            data = build_with(graph_path, photos, out.parent.resolve(), solutions=solutions, align=align)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
            data = {"usable": False, "problems": [f"the solve or its camera section failed: {e}"], "source": {"graph": graph_path.as_posix()}}
        else:
            if not math.isfinite(data["solve"]["cost"]):
                data = {"usable": False, "problems": ["the solve's cost is not finite"],
                        "source": data["source"]}
            else:
                data["photosAsked"] = photos is not None
                data["usable"] = True
                data["problems"] = findings(data)
    page = TEMPLATE.read_text(encoding="utf-8")
    title = title or f"Factor graph: {Path(graph_path).parent.name}/{Path(graph_path).name}"
    data["title"] = title
    page = page.replace("<!--TITLE-->", _html(title)).replace(
        "/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c"))
    out.write_text(page, encoding="utf-8")
    return out, data


def _html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _solutions_file(given: str, graph: str) -> Path:
    """The ``--solutions`` file: a JSON file under the working folder or the graph's own folder, nowhere else."""
    p = Path(given).resolve()
    roots = [Path.cwd().resolve(), Path(graph).resolve().parent if Path(graph).suffix else Path(graph).resolve()]
    if p.suffix.lower() != ".json" or not p.is_file():
        raise ValueError(f"--solutions {given}: not a JSON file")
    if not any(p.is_relative_to(r) for r in roots):
        raise ValueError(f"--solutions {given}: outside the working folder and the graph's folder")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.factorgraph.report", description=__doc__.split("\n\n")[0])
    ap.add_argument("graph", help="a factor-graph 1.0 document (graph.json), or a folder holding one")
    ap.add_argument("--out", required=True, help="the HTML page to write")
    ap.add_argument("--photos", help="a folder with a picture per camera, named as the camera node's id ends")
    ap.add_argument("--title")
    ap.add_argument("--solutions", help="cameras 1.1 solutions, {camera node id: solution}: the camera section")
    ap.add_argument("--align", action="store_true", help="make the camera section here (alignment.align)")
    a = ap.parse_args(argv)
    try:
        sols = json.loads(_solutions_file(a.solutions, a.graph).read_text(encoding="utf-8")) if a.solutions else None
        p, data = write(Path(a.graph), Path(a.out), photos=Path(a.photos) if a.photos else None, title=a.title,
                        solutions=sols, align=a.align)
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps({"page": str(p), "usable": data["usable"], "problems": data["problems"]}))
    return 0 if data["usable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
