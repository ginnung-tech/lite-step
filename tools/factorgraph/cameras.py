"""What a solve knows of each camera before it looks: contract ``camera-evidence`` 1.1 (``camera-evidence.json``).

    doc = cameras.load(path)                       # a file, or a folder holding one; refuses a broken file
    K = cameras.intrinsics(doc, "v12")             # 3 x 3, or None with lensMissing
    added = cameras.add(graph, doc, "v12", camera="cam/v12")

``add`` puts every used position in as a ``camera_geo`` factor (nodes camera, heading, geo) and the height as a
``camera_height`` factor. The grade sets the kind: a ``device`` fix is a measurement, a ``pin``, ``station`` or
``reading`` is uncalibrated (its sigma is someone's estimate). A position with ``use: false`` is listed, never added.
A ``direction`` (1.1) becomes a ``rotation_prior``: from true north through the heading node, or in the project's
frame; one from magnetic north is listed as skipped (the declination is not held).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from tools.factorgraph import graph as G

# place registers camera_geo and camera_height
from tools.factorgraph import (
    place,  # noqa: F401
    schema_lite,
    staged,  # noqa: F401
)

VERSION = "1.1"
SCHEMA = json.loads((Path(__file__).resolve().parent / "contracts" / "camera-evidence" / "schema.json")
                    .read_text(encoding="utf-8"))
#: the z sigma of a position with no stated height: it says nothing of z
NO_Z_SIGMA_M = 1000.0


def validate(doc: Any) -> list[str]:
    return schema_lite.errors(SCHEMA, doc)


#: the file name since 2026-12-15 (spec "Camera representation and interoperability", where files live):
#: ``cameras.json`` is the published cameras (contract ``survey``), not the evidence
FILE = "camera-evidence.json"
OLD_FILE = "cameras.json"


def find(folder: Path) -> Path:
    """The camera evidence in ``folder``: ``camera-evidence.json``; else, for one version, an old ``cameras.json``
    that holds camera evidence (``photos``), with a warning. A ``cameras.json`` of published cameras is not it."""
    folder = Path(folder)
    new = folder / FILE
    if new.is_file():
        return new
    old = folder / OLD_FILE
    if old.is_file():
        try:
            doc = json.loads(old.read_text(encoding="utf-8"))
        except ValueError:
            doc = None
        if isinstance(doc, dict) and "photos" in doc:
            import warnings
            warnings.warn(f"{old}: camera evidence under its old name; rename it {FILE} (the old name is read until "
                          "camera-evidence 1.2)", FutureWarning, stacklevel=2)
            return old
    raise FileNotFoundError(f"no {FILE} in {folder}" + (f" ({OLD_FILE} there holds published cameras, not evidence)"
                                                          if old.is_file() else ""))


def load(path: Path) -> dict:
    path = Path(path)
    if path.is_dir():
        path = find(path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    errs = validate(doc)
    if errs:
        raise ValueError(f"{path}: not a camera-evidence 1.0 or 1.1 file:\n  " + "\n  ".join(errs[:20]))
    return doc


def intrinsics(doc: dict, photo: str) -> np.ndarray | None:
    p = doc["photos"][photo]
    if "lens" not in p:
        return None
    lens, (w, h) = p["lens"], p["image"]["size"]
    cx, cy = lens.get("principalPx", [w / 2.0, h / 2.0])
    f = float(lens["focalPx"])
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


def add(graph: G.Graph, doc: dict, photo: str, *, camera: str, heading: str = "heading", geo: str = "geo") -> dict:
    """The photo's used positions and its height as factors on ``camera``. Returns what was added and skipped."""
    p = doc["photos"][photo]
    out: dict = {"positions": [], "unused": [], "height": None, "direction": None, "skipped": []}
    used = [q for q in p.get("positions", []) if q["use"]]
    out["unused"] = [{"grade": q["grade"], "why": q["unusedWhy"]} for q in p.get("positions", []) if not q["use"]]
    for i, pos in enumerate(used):
        twice = sum(1 for q in used if q["grade"] == pos["grade"]) > 1     # an index only when a grade repeats
        fid = f"{pos['grade']}/{photo}" + (f"/{i}" if twice else "")
        m = {"lat": pos["lat"], "lon": pos["lon"], **({"h": pos["zM"]} if "zM" in pos else {})}
        sz = pos.get("sigmaZM", NO_Z_SIGMA_M)
        graph.add_factor(G.Factor(fid, "camera_geo", [camera, heading, geo], m,
                                  [pos["sigmaM"], pos["sigmaM"], sz], f"cameras.json {photo} ({pos['grade']}): {pos['source']}",
                                  kernel=pos["kernel"], kind="measurement" if pos["grade"] == "device" else "uncalibrated"))
        out["positions"].append(fid)
    if "height" in p:
        h = p["height"]
        fid = f"height/{photo}"
        graph.add_factor(G.Factor(fid, "camera_height", [camera], h["zM"], h["sigmaM"],
                                  f"cameras.json {photo} height: {h['source']}", kind="prior"))
        out["height"] = fid
    if "direction" in p:
        d = p["direction"]
        names = [a for a in ("heading", "pitch", "roll") if a + "Deg" in d]
        given = {a: d[a + "Deg"] for a in names}
        sigma = dict(zip(names, d["sigmaDeg"]))
        if d["reference"] == "magnetic-north" and "heading" in given:
            given.pop("heading")
            out["skipped"].append({"what": f"direction/{photo} heading", "why": "a heading from magnetic north: the "
                                   "declination is not held"})
        if given:
            fid = f"direction/{photo}"
            geo_frame = d["reference"] == "true-north" and "heading" in given
            graph.add_factor(G.Factor(fid, "rotation_prior", [camera, heading] if geo_frame else [camera], given,
                                      [sigma[a] for a in given], f"camera-evidence {photo} direction: {d['source']}",
                                      kind="prior", frame="geo" if geo_frame else None))
            out["direction"] = fid
    return out
