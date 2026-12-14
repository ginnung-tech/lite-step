"""A solved factor graph as one HTML page: its nodes, its factors, what each factor's error is in sigmas, how much each
kind of evidence weighs, where the misfit sits, and what comes out with how sure.

    python -m tools.factorgraph.report graph.json --out graph.html [--photos DIR] [--title TEXT]

The graph is a ``factor-graph`` 1.0 document (``document.py``); it is solved here (``graph.solve``) and every number
on the page is read from that solve: nothing is typed. ``--photos``: a folder with a picture per camera, named as
the camera node's id ends (``cam/v05`` -> ``v05.png`` or ``v05.jpg``), shown when the pointer is over the camera.

The page has no prose: the families are named by their factor type and their source strings, as the graph holds them.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from tools.factorgraph import document as DOC
from tools.factorgraph import graph as G

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "report_template.html"
PHOTO_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")

#: the unit of a family's rows, where the factor type says it; other families show none
UNITS = {"reprojection": "px", "corner_group": "px", "control_prior": "m", "marker_size": "m", "length": "m",
         "heading_prior": "deg", "clock_prior": "s", "geo_prior": "deg", "camera_height": "m",
         "corner_on_level": "m", "level_prior": "m", "station": "m"}
#: the unit of a scalar node's numbers
NODE_UNITS = {"heading": "deg", "clock": "s", "geo": "deg", "level_offset": "m"}
NODE_LABELS = {"geo": ["latitude", "longitude"], "heading": ["bearing"], "clock": ["clock adjustment"],
               "level_offset": ["offset"]}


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


def build(graph_path: Path, photos: Path | None = None, out_dir: Path | None = None) -> dict:
    """The page's data: the graph read from ``graph_path``, solved, and taken apart."""
    graph_path = Path(graph_path)
    doc = json.loads(graph_path.read_text(encoding="utf-8"))
    g = DOC.from_document(doc)
    sol = G.solve(g)
    start_rows = G.residual_rows(g, {nid: G.node_value(n) for nid, n in g.nodes.items()})
    k = sol.settings.get("huberK")
    kernel_of = {f.id: f.kernel for f in g.factors}
    ids = list(g.nodes)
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
        e = fam.setdefault(f["family"], {"name": f["family"], "kind": f["kind"], "unit": UNITS.get(f["family"], ""),
                                         "factors": 0, "rows": 0, "chi2": 0.0, "cost": 0.0, "beyond": 0,
                                         "over3": 0, "outsideGate": 0, "weight": 0.0, "huber": f["huber"],
                                         "sigmas": {}, "ties": set(), "sources": {}})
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
        e["ties"].add(" + ".join(g.nodes[ids[n]].type for n in f["nodes"]))
        src = f["source"].split(":")[0][:80]
        e["sources"][src] = e["sources"].get(src, 0) + 1
    families = []
    for e in sorted(fam.values(), key=lambda e: (e["kind"] != "measurement", -e["rows"])):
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
            if p is not None and g.nodes[nid].type == "camera_pose":
                photo_of[nid] = Path(os.path.relpath(p, out_dir)).as_posix() if out_dir else p.as_posix()

    nodes = []
    for i, nid in enumerate(ids):
        n = g.nodes[nid]
        start = _node_numbers(n.type, {"R": n.value["R"], "c": n.value["c"]} if n.type == "camera_pose"
                              else n.value, None)
        nums = _node_numbers(n.type, sol.estimates[nid], sol.covariance.get(nid))
        nodes.append({"i": i, "id": nid, "type": n.type, "role": "camera" if n.type == "camera_pose" else
                      "global" if n.type in G.SCALAR_NODES else "model", "evidence": list(n.evidence),
                      "start": start["value"], **nums, **per_node[i], "photo": photo_of.get(nid)})

    s = sol.settings
    return {"source": {"graph": graph_path.as_posix(), "about": doc.get("about"), "version": sol.version,
                       "evidenceHash": sol.evidence_hash, "contract": doc.get("version")},
            "solve": {"cost": sol.cost, "start": start_cost, "iterations": sol.iterations,
                      "converged": sol.converged, "message": sol.message,
                      "unknowns": int(sum(3 if n["role"] != "camera" else 6 for n in nodes if n["role"] != "global")
                                      + sum(len(n["value"]) for n in nodes if n["role"] == "global")),
                      "rows": sum(f["rows"] for f in factors), "chi2": sum(f["chi2"] for f in factors),
                      "varianceFactor": sol.variance_factor, "gaugeFixed": s.get("gaugeFixed"),
                      "covarianceWhyNot": s.get("covarianceWhyNot"), "huberK": k},
            "nodes": nodes, "factors": factors, "families": families}


def write(graph_path: Path, out: Path, *, photos: Path | None = None, title: str | None = None) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = build(graph_path, photos, out.parent.resolve())
    page = TEMPLATE.read_text(encoding="utf-8")
    title = title or f"Factor graph: {Path(graph_path).parent.name}/{Path(graph_path).name}"
    page = page.replace("<!--TITLE-->", _html(title)).replace(
        "/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    out.write_text(page, encoding="utf-8")
    return out


def _html(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.factorgraph.report", description=__doc__.split("\n\n")[0])
    ap.add_argument("graph", help="a factor-graph 1.0 document (graph.json)")
    ap.add_argument("--out", required=True, help="the HTML page to write")
    ap.add_argument("--photos", help="a folder with a picture per camera, named as the camera node's id ends")
    ap.add_argument("--title")
    a = ap.parse_args(argv)
    try:
        p = write(Path(a.graph), Path(a.out), photos=Path(a.photos) if a.photos else None, title=a.title)
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps({"page": str(p)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
