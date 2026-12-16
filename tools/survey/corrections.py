"""A person's corrections from Datum: what they marked on a picture and submitted.

In Datum's correction workspace a person looks at the model over a photo (or at the model alone), clicks points
and may write a comment. On Submit Datum writes ``survey/corrections/<id>.json`` (contract ``repo-files``,
``correction.schema.json``) with a picture of what they saw beside it (``<id>.png``). When the person says they
left input in Datum, it is here.

**The file records no meaning.** A point may mark where the body's true edge is in the photo (the assumption to
start from), a place where something is missing, or the element the comment is about. Read the points, the
comment, the picture and the model together and decide; say in the round's notes how you read each one.

- ``python -m tools.survey corrections [--workdir DIR] [--all]``: the corrections not yet used (``--all``: every
  one), each with its picture, its points (pixel, and the element under it), the comment, and whether the model
  has changed since.
- ``python -m tools.survey corrections --as-trace ID --owner PART --kind KIND --out FILE``: where you read the
  points as the true edge on a photo, they become one stretch of a trace (``"source": "person"``, see
  ``tools.survey.trace``) to put into that photo's ``trace.json``. A captured screen is a picture of the model,
  not of the building: its points are never a trace.
- ``python -m tools.survey corrections --use ID --round N``: mark it answered by round N. Never edit the file by
  hand.

A file that breaks its contract is listed under ``refused`` with the place and the reason, never skipped
silently.

Correction 1.8 (contract repo-files 1.10) adds, all optional, so a 1.7 file reads as before:

- the camera: ``orthographic`` with its ``viewToWorldScale`` (a plan or an elevation), the picture's
  ``projection``, the solve it came from (``from``: round, solve version, candidate), whether the person set the
  field of view (``fieldOfViewFrom``, with the frame's own), and the point they chose on a path
  (``pathFocalPx``; ``path_point`` reads that pose back off the candidate's path, ``on_path`` the whole
  correction through the survey's ``cameras.json``, refusing a camera that does not stand there);
- per point the workspace's ``zoom`` and the view's ``screenToPicture`` (``point_cov``: the click's covariance in
  the picture's pixels; none without it);
- ``places``, where the person clicked that the camera stood (``place_factors``: a region on the camera's
  centre, never a pixel);
- ``pixelConvention`` ``corner``.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np

FOLDER = "survey/corrections"
_ID = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
_KEYS = {"schema", "id", "at", "by", "model", "source", "frame", "screen", "camera", "imageOpacity", "points",
         "comment", "status", "round", "places", "pixelConvention"}
_CAMERA = {"kind", "viewPoint", "direction", "upVector", "fieldOfView", "imageW", "imageH", "principalPointPx",
           "distortion", "viewToWorldScale", "projection", "from", "fieldOfViewFrom", "frameFieldOfView", "pathFocalPx"}
_FISHEYE = ("fisheye-equidistant", "fisheye-equisolid", "fisheye-stereographic", "fisheye-orthographic", "kannala-brandt")
_PROJECTIONS = ("pinhole", *_FISHEYE, "equirectangular")

#: a click's sigma on the screen, in screen pixels (a person's): carried to the picture by ``screenToPicture``
CLICK_SIGMA_SCREEN_PX = 0.5
#: a place the person clicked as where the camera stood: a square this far (metres) each way around it ...
PLACE_HALF_M = 1.0
#: ... and the camera's centre from the clicked point up to this far above it (metres; a person's eye, a tripod)
PLACE_UP_M = (0.0, 3.0)
#: the region's sigma (metres): a person's click on the place, not a survey
PLACE_SIGMA_M = 0.5


class Refused(ValueError):
    """A correction file that breaks its contract: ``at`` (the place in the file) and ``reason``."""

    def __init__(self, at: str, reason: str):
        super().__init__(f"{at or '(file)'}: {reason}")
        self.at, self.reason = at, reason


def _need(ok: bool, at: str, reason: str) -> None:
    if not ok:
        raise Refused(at, reason)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _xyz(v) -> bool:
    return isinstance(v, list) and len(v) == 3 and all(_num(x) for x in v)


def _size(d, at: str) -> tuple[int, int]:
    for k in ("imageW", "imageH"):
        _need(isinstance(d.get(k), int) and not isinstance(d.get(k), bool) and d[k] >= 1, f"{at}.{k}", "a whole number, 1 or more")
    return d["imageW"], d["imageH"]


def _positive(v) -> bool:
    return _num(v) and v > 0


def _camera(cam: dict) -> None:
    """The camera of correction 1.8: perspective (a field of view; a projection, the solve it came from, the path's
    focal length) or orthographic (a scale, nothing of a lens)."""
    _need(isinstance(cam, dict), "camera", "not an object")
    _need(cam.get("kind") in ("perspective", "orthographic"), "camera.kind", "not a perspective or orthographic camera")
    for k in cam:
        _need(k in _CAMERA, f"camera.{k}", "not a key of a camera")
    for k in ("viewPoint", "direction", "upVector"):
        _need(_xyz(cam.get(k)), f"camera.{k}", "not three numbers")
    if cam["kind"] == "orthographic":
        _need(_positive(cam.get("viewToWorldScale")), "camera.viewToWorldScale", "an orthographic camera needs its scale, above 0")
        for k in ("fieldOfView", "projection", "fieldOfViewFrom", "frameFieldOfView", "pathFocalPx"):
            _need(k not in cam, f"camera.{k}", "an orthographic camera has no lens")
    else:
        _need("viewToWorldScale" not in cam, "camera.viewToWorldScale", "only an orthographic camera has a scale")
        _need(_num(cam.get("fieldOfView")) and 0 < cam["fieldOfView"] < 180, "camera.fieldOfView", "not between 0 and 180")
    if "projection" in cam:
        pr = cam["projection"]
        _need(isinstance(pr, dict) and set(pr) <= {"model", "focalPx", "principalPx", "coeffs"}, "camera.projection",
              "not model, focalPx, principalPx and coeffs")
        _need(pr.get("model") in _PROJECTIONS, "camera.projection.model", f"not one of {', '.join(_PROJECTIONS)}")
        if pr["model"] == "equirectangular":
            for k in ("focalPx", "principalPx"):
                _need(k not in pr, f"camera.projection.{k}", "a 360 picture has no focal length or principal point")
        _need("focalPx" in pr or pr["model"] not in _FISHEYE, "camera.projection.focalPx", "a fisheye needs its focal length")
        if "focalPx" in pr:
            _need(_positive(pr["focalPx"]), "camera.projection.focalPx", "not above 0")
        if "principalPx" in pr:
            _need(isinstance(pr["principalPx"], list) and len(pr["principalPx"]) == 2 and all(_num(v) for v in pr["principalPx"]),
                  "camera.projection.principalPx", "not two numbers")
        if pr["model"] == "kannala-brandt":
            c = pr.get("coeffs")
            _need(isinstance(c, list) and len(c) == 4 and all(_num(v) for v in c), "camera.projection.coeffs", "Kannala-Brandt needs four coefficients")
        else:
            _need("coeffs" not in pr, "camera.projection.coeffs", "only Kannala-Brandt has coefficients")
    if "from" in cam:
        fr = cam["from"]
        _need(isinstance(fr, dict) and set(fr) == {"round", "solveVersion", "candidate"}, "camera.from", "needs round, solveVersion and candidate")
        _need(isinstance(fr["round"], str) and 0 < len(fr["round"]) <= 200, "camera.from.round", "the solve's round id, as its solutionRef wrote it")
        sv = fr["solveVersion"]
        _need(isinstance(sv, int) and not isinstance(sv, bool) and sv >= 0, "camera.from.solveVersion", "a whole number, 0 or more")
        _need(isinstance(fr["candidate"], str) and 0 < len(fr["candidate"]) <= 200, "camera.from.candidate", "not a candidate's id")
    if "fieldOfViewFrom" in cam:
        _need(cam["fieldOfViewFrom"] in ("frame", "person"), "camera.fieldOfViewFrom", "not frame or person")
    if cam.get("fieldOfViewFrom") == "person":
        _need(_num(cam.get("frameFieldOfView")) and 0 < cam["frameFieldOfView"] < 180, "camera.frameFieldOfView",
              "the person set the field of view: the frame's own, between 0 and 180, goes with it")
    else:
        _need("frameFieldOfView" not in cam, "camera.frameFieldOfView", "only where the person set the field of view")
    if "pathFocalPx" in cam:
        _need("from" in cam, "camera.from", "a point on a path names the solve the path came from")
        _need(_positive(cam["pathFocalPx"]), "camera.pathFocalPx", "not above 0")


def _matrix2(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(isinstance(r, list) and len(r) == 2 and all(_num(x) for x in r) for r in v)


def _element(hit, at: str, keys: set) -> None:
    _need(isinstance(hit, dict) and set(hit) == keys, at, f"not {', '.join(sorted(keys))}")
    for k in ("globalId", "name"):
        _need(hit[k] is None or (isinstance(hit[k], str) and hit[k]), f"{at}.{k}", "not a name or null")


def check(doc: dict, name: str | None = None) -> dict:
    """``doc`` checked against the contract, and returned. ``name``: the file's name, which must be ``<id>.json``."""
    _need(isinstance(doc, dict), "", "not an object")
    for k in doc:
        _need(k in _KEYS, k, "not a key of a correction")
    _need(doc.get("schema") == "correction/1", "schema", "not correction/1")
    for k in ("id", "at", "by", "model", "source", "camera", "points", "status"):
        _need(k in doc, k, "missing")
    _need(isinstance(doc["id"], str) and bool(_ID.match(doc["id"])), "id", "not <UTC time>-<frame>")
    _need(name is None or name == doc["id"] + ".json", "id", f"the file is {name}, not <id>.json")
    _need(isinstance(doc["at"], str) and bool(re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", doc["at"])), "at", "not a UTC time")
    _need(isinstance(doc["by"], str) and 0 < len(doc["by"]) <= 200, "by", "not a name")
    m = doc["model"]
    _need(isinstance(m, dict) and set(m) == {"commit", "dirty"}, "model", "needs commit and dirty, nothing else")
    _need(m["commit"] is None or (isinstance(m["commit"], str) and bool(re.match(r"^[0-9a-f]{40}$", m["commit"]))),
          "model.commit", "not a commit")
    _need(isinstance(m["dirty"], bool), "model.dirty", "not true or false")
    src = doc["source"]
    _need(isinstance(src, dict) and src.get("kind") in ("view", "screen"), "source.kind", "not view or screen")
    _need(set(src) <= {"kind", "presentation", "slide"}, "source", "an unknown key")
    _need(("presentation" in src) == ("slide" in src), "source.presentation", "presentation and slide go together")
    cam = doc["camera"]
    _camera(cam)
    cw, ch = _size(cam, "camera")
    if src["kind"] == "view":
        _need("screen" not in doc, "screen", "a correction from a view has no captured screen")
        _need(isinstance(doc.get("frame"), dict), "frame", "missing: a correction from a view names its frame")
        fr = doc["frame"]
        _need(set(fr) == {"layer", "frame", "imageW", "imageH"}, "frame", "needs layer, frame, imageW and imageH")
        _need(isinstance(fr["layer"], str) and isinstance(fr["frame"], str) and fr["frame"], "frame.frame", "not a name")
        _need(_num(doc.get("imageOpacity")) and 0 <= doc["imageOpacity"] <= 1, "imageOpacity", "missing, or not 0 to 1")
        w, h = _size(fr, "frame")
        _need(doc["id"].split("-", 1)[1] == re.sub(r"[^A-Za-z0-9_.-]", "-", fr["frame"]), "id", "names another frame")
    else:
        _need("presentation" not in src, "source.presentation", "a captured screen comes from no slide")
        _need("frame" not in doc, "frame", "a captured screen has no frame")
        _need("imageOpacity" not in doc, "imageOpacity", "a captured screen has no photo over it")
        sc = doc.get("screen")
        _need(isinstance(sc, dict) and set(sc) == {"file", "imageW", "imageH"}, "screen", "missing, or not file, imageW and imageH")
        _need(sc["file"] == doc["id"] + "-screen.png", "screen.file", "not <id>-screen.png")
        w, h = _size(sc, "screen")
    _need((cw, ch) == (w, h), "camera.imageW", "the camera's picture is another size than the picture the points are on")
    pts = doc["points"]
    _need(isinstance(pts, list) and len(pts) <= 500, "points", "not a list of at most 500")
    for i, p in enumerate(pts):
        at = f"points[{i}]"
        _need(isinstance(p, dict) and set(p) <= {"px", "hit", "zoom", "screenToPicture"}, at, "not px, hit, zoom and screenToPicture")
        if "zoom" in p:
            _need(_num(p["zoom"]) and 1 <= p["zoom"] <= 40, f"{at}.zoom", "not 1 to 40")
        if "screenToPicture" in p:
            _need(_matrix2(p["screenToPicture"]), f"{at}.screenToPicture", "not 2 x 2 numbers")
        px = p.get("px")
        _need(isinstance(px, list) and len(px) == 2 and all(_num(v) for v in px), f"{at}.px", "not two numbers")
        for k, lim in enumerate((w, h)):
            _need(0 <= px[k] <= lim, f"{at}.px[{k}]", "outside the picture")
        _need("hit" in p, f"{at}.hit", "missing (null on sky or ground)")
        hit = p["hit"]
        if hit is not None:
            _element(hit, f"{at}.hit", {"globalId", "name", "pointMm"})
            _need(_xyz(hit["pointMm"]), f"{at}.hit.pointMm", "not three numbers")
    if "places" in doc:
        pl = doc["places"]
        _need(isinstance(pl, list) and 1 <= len(pl) <= 20, "places", "not a list of 1 to 20")
        for i, q in enumerate(pl):
            at = f"places[{i}]"
            _need(isinstance(q, dict) and set(q) <= {"pointMm", "hit"}, at, "not pointMm and hit")
            _need(_xyz(q.get("pointMm")), f"{at}.pointMm", "not three numbers")
            _need("hit" in q, f"{at}.hit", "missing: the element the place is on")
            _element(q["hit"], f"{at}.hit", {"globalId", "name"})
    if "pixelConvention" in doc:
        _need(doc["pixelConvention"] == "corner", "pixelConvention", "not corner")
    if "comment" in doc:
        _need(isinstance(doc["comment"], str) and 0 < len(doc["comment"]) <= 500, "comment", "empty, or over 500 characters")
    _need(bool(pts) or "comment" in doc or "places" in doc, "", "neither a point, a place nor a comment")
    _need(doc["status"] in ("new", "used"), "status", "not new or used")
    if doc["status"] == "used":
        _need(isinstance(doc.get("round"), int) and not isinstance(doc.get("round"), bool) and doc["round"] >= 1, "round", "a used correction names its round")
    else:
        _need("round" not in doc, "round", "only a used correction has a round")
    return doc


def point_cov(point: dict, sigma_screen: float = CLICK_SIGMA_SCREEN_PX) -> list | None:
    """The 2 x 2 covariance (picture px²) of a clicked point: ``sigma² J Jᵀ``, J its ``screenToPicture``. None
    when the file does not carry J (a 1.7 file, or a 1.8 writer that left it out): the zoom alone does not say how
    a screen pixel maps to the picture's, so no sigma is made up from it."""
    J = point.get("screenToPicture")
    if J is None:
        return None
    J = np.asarray(J, float)
    return (sigma_screen ** 2 * J @ J.T).tolist()


def place_factors(doc: dict, camera: str) -> list[dict]:
    """The correction's ``places`` as ``place_region`` factors on ``camera``'s centre (``tools.factorgraph.staged``):
    per place a square ``PLACE_HALF_M`` each way around the clicked point (project metres) and the centre from the
    point up to ``PLACE_UP_M`` above it, sigma ``PLACE_SIGMA_M``, provenance the person's correction. A place
    is where the camera stood, never a pixel. Read it as the person meant it before adding it to a graph."""
    out = []
    for i, q in enumerate(doc.get("places", [])):
        x, y, z = (v / 1000.0 for v in q["pointMm"])
        h = PLACE_HALF_M
        on = q["hit"]["name"] or q["hit"]["globalId"] or "nothing named"
        out.append({"id": f"place-{i}@{camera}/{doc['id']}", "type": "place_region", "nodes": [camera],
                    "measurement": {"shape": "polygon", "provenance": f"person:{FOLDER}/{doc['id']}.json",
                                    "outline": [[x - h, y - h], [x + h, y - h], [x + h, y + h], [x - h, y + h]],
                                    "z": [z + PLACE_UP_M[0], z + PLACE_UP_M[1]]},
                    "sigma": PLACE_SIGMA_M, "source": f"{doc['by']} clicked where the camera stood, on {on}",
                    "kind": "prior", "kernel": "huber", "enabled": True})
    return out


def _log_r(R: np.ndarray) -> np.ndarray:
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    a = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if a < 1e-9:
        return 0.5 * w
    if a > math.pi - 1e-6:                               # half a turn: the axis from R + I
        k = int(np.argmax(np.diag(R)))
        v = (R[:, k] + np.eye(3)[:, k]) / math.sqrt(2.0 * (1.0 + R[k, k]))
        return a * v / np.linalg.norm(v)
    return a / (2.0 * math.sin(a)) * w


def _exp_r(w: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(w))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if a < 1e-12:
        return np.eye(3) + K
    K = K / a
    return np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K


def path_point(candidate: dict, focal_px: float) -> dict:
    """The pose on a candidate's path (contract ``cameras``, ``path.samples``) at ``focal_px``, the focal length a
    person chose with the path slider (``camera.pathFocalPx``): between the two samples around it, the centre
    and the rotation interpolated in log f (the rotation along the shortest turn between them). Refused outside
    the path's samples: past its ends the path says nothing."""
    path = candidate.get("path")
    if not path or not path.get("samples"):
        raise ValueError(f"candidate {candidate.get('id')}: no path")
    smp = sorted(path["samples"], key=lambda q: q["focalPx"])
    lo, hi = smp[0]["focalPx"], smp[-1]["focalPx"]
    if not lo <= focal_px <= hi:
        raise ValueError(f"candidate {candidate.get('id')}: {focal_px:g} px is off its path ({lo:g} to {hi:g} px)")
    j = next(k for k in range(1, len(smp)) if smp[k]["focalPx"] >= focal_px) if len(smp) > 1 else 0
    a, b = smp[max(j - 1, 0)], smp[j]
    t = 0.0 if a is b or b["focalPx"] == a["focalPx"] else \
        math.log(focal_px / a["focalPx"]) / math.log(b["focalPx"] / a["focalPx"])
    Ra, Rb = np.asarray(a["R"], float), np.asarray(b["R"], float)
    R = Ra @ _exp_r(t * _log_r(Ra.T @ Rb))
    c = (1 - t) * np.asarray(a["centreM"], float) + t * np.asarray(b["centreM"], float)
    return {"focalPx": float(focal_px), "R": R.tolist(), "centreM": c.tolist(),
            "between": [a["focalPx"], b["focalPx"]], "t": t}


#: How far a correction's camera may stand from the place its ``pathFocalPx`` names on the solve's path, and how far
#: its direction may turn: Datum writes the camera it showed at that place, so they agree to rounding.
ON_PATH_M = 0.005
ON_PATH_RAD = 1e-4


def on_path(doc: dict, cameras: dict) -> dict:
    """A correction made on a path camera, read back as a point on the path. ``doc`` is a checked correction with
    ``camera.from`` and ``camera.pathFocalPx``; ``cameras`` is the survey's ``cameras.json`` (contract ``survey``
    1.10). The solve is the frame's source's camera version whose ``solution.solutionRef`` has ``from``'s round and
    solve version; its candidate ``from.candidate``; the point ``path_point`` at ``pathFocalPx``. The correction's
    own camera must stand there (``ON_PATH_M``, ``ON_PATH_RAD``): a camera elsewhere is refused, never averaged.

    Returns ``{source, candidate, focalPx, R, centreM, offM, turnRad}``."""
    cam = doc["camera"]
    fr, f = cam.get("from"), cam.get("pathFocalPx")
    if fr is None or f is None:
        raise Refused("camera.pathFocalPx", "not a correction on a path (no from or pathFocalPx)")
    if "frame" not in doc:
        raise Refused("frame", "a path correction is on a survey photo's frame")
    source = doc["frame"]["frame"]
    found = None
    for c in cameras.get("cameras", []):
        ref = ((c.get("solution") or {}).get("solutionRef") or {})
        if c.get("source") == source and c.get("method") == "solve" and \
                ref.get("round") == fr["round"] and ref.get("solveVersion") == fr["solveVersion"]:
            found = c
    if found is None:
        raise Refused("camera.from", f"no solve of {source!r} with round {fr['round']!r} and solve version {fr['solveVersion']} in cameras.json")
    cand = next((k for k in found["solution"]["candidates"] if k.get("id") == fr["candidate"]), None)
    if cand is None:
        raise Refused("camera.from.candidate", f"the solve has no candidate {fr['candidate']!r}")
    try:
        at = path_point(cand, float(f))
    except ValueError as e:
        raise Refused("camera.pathFocalPx", str(e)) from e
    R = np.asarray(at["R"], float)
    off = float(np.linalg.norm(np.asarray(cam["viewPoint"], float) - np.asarray(at["centreM"], float)))
    d = np.asarray(cam["direction"], float)
    turn = float(math.atan2(float(np.linalg.norm(np.cross(d, R[:, 2]))), float(d @ R[:, 2])))   # exact near 0, as acos is not
    if off > ON_PATH_M or turn > ON_PATH_RAD:
        raise Refused("camera.viewPoint", f"the camera stands {off:.4f} m and {turn:.2e} rad from its path's place at {float(f):g} px")
    return {"source": source, "candidate": cand["id"], "focalPx": float(f), "R": at["R"], "centreM": at["centreM"],
            "offM": off, "turnRad": turn}


def read(path: str | Path) -> dict:
    """One correction file, checked."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise Refused("", f"cannot be read: {e}") from e
    return check(doc, path.name)


def _head(workdir: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(workdir), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def listing(workdir: str | Path = ".", *, every: bool = False) -> dict:
    """The corrections of a project: ``{"corrections": [...], "refused": [{file, at, reason}], "folder"}``.
    ``every``: also those already used. ``modelChanged``: the project's HEAD is no longer the commit the person
    looked at, or they looked at edits never committed (null when either is unknown)."""
    workdir = Path(workdir)
    folder = workdir / FOLDER
    head = _head(workdir)
    rows, refused = [], []
    for f in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        try:
            c = read(f)
        except Refused as e:
            refused.append({"file": f"{FOLDER}/{f.name}", "at": e.at, "reason": e.reason})
            continue
        if c["status"] == "used" and not every:
            continue
        on_photo = c["source"]["kind"] == "view"
        seen = folder / f"{c['id']}.png"
        commit = c["model"]["commit"]
        rows.append({
            "id": c["id"], "at": c["at"], "by": c["by"], "status": c["status"], **({"round": c["round"]} if "round" in c else {}),
            "on": ({"photo": c["frame"]["frame"], "layer": c["frame"]["layer"]} if on_photo
                   else {"screen": f"{FOLDER}/{c['screen']['file']}", "note": "a picture of the model, not of the building: never a trace"}),
            **({"slide": {"presentation": c["source"]["presentation"], "slide": c["source"]["slide"]}} if "slide" in c["source"] else {}),
            "asSeen": f"{FOLDER}/{seen.name}" if seen.is_file() else None,
            "comment": c.get("comment"),
            "points": [{"px": p["px"], "on": None if p["hit"] is None else (p["hit"]["name"] or p["hit"]["globalId"]),
                        "atMm": None if p["hit"] is None else p["hit"]["pointMm"],
                        **({"zoom": p["zoom"]} if "zoom" in p else {}),
                        "covPx": point_cov(p)} for p in c["points"]],
            "camera": {k: c["camera"][k] for k in ("kind", "viewToWorldScale", "projection", "from", "fieldOfViewFrom",
                                                   "frameFieldOfView", "pathFocalPx") if k in c["camera"]},
            **({"places": [{"atMm": q["pointMm"], "on": q["hit"]["name"] or q["hit"]["globalId"],
                            "note": "where the camera stood: a region on its centre (place_factors), never a pixel"}
                           for q in c["places"]]} if "places" in c else {}),
            "modelCommit": commit,
            "modelChanged": None if commit is None or head is None else bool(head != commit or c["model"]["dirty"]),
            "file": f"{FOLDER}/{f.name}"})
    return {"folder": FOLDER, "corrections": rows, "refused": refused}


_SKIP = {".git", "node_modules", ".venv", "venv", "__pycache__"}


def elsewhere(workdir: str | Path = ".", *, depth: int = 5) -> list[dict]:
    """Corrections kept in other projects under ``workdir``. Datum writes a correction into the project it has
    open, and that can be a deck repository inside the working folder (``handoff/L7/deck``), not the folder the
    agent stands in. Per such project: its folder (relative, posix), how many corrections are new and used, and
    the ``--workdir`` to read them with. Folders deeper than ``depth`` are not looked at."""
    root = Path(workdir)
    found = []

    def walk(folder: Path, left: int) -> None:
        try:
            subs = sorted(d for d in folder.iterdir() if d.is_dir() and d.name not in _SKIP)
        except OSError:
            return
        for d in subs:
            files = sorted((d / FOLDER).glob("*.json")) if (d / FOLDER).is_dir() else []
            if files:
                rows = listing(d, every=True)
                new = sum(1 for r in rows["corrections"] if r["status"] == "new")
                found.append({"workdir": d.relative_to(root).as_posix(), "new": new,
                              "used": len(rows["corrections"]) - new, "refused": len(rows["refused"])})
            if left > 1:
                walk(d, left - 1)

    walk(root, depth)
    return found


def _find(workdir: Path, cid: str) -> Path:
    if not _ID.match(cid):
        raise ValueError(f"not a correction's id: {cid}")
    path = workdir / FOLDER / f"{cid}.json"
    if not path.is_file():
        raise ValueError(f"no correction {cid} in {FOLDER}")
    return path


def as_trace(workdir: str | Path, cid: str, owner: str, kind: str) -> dict:
    """The correction's points as one part of a trace (``tools.survey.trace``), a person's line: for when you read
    them as the true edge of ``owner`` on that photo. Refused for a captured screen and for fewer than two points."""
    from .trace import KINDS
    c = read(_find(Path(workdir), cid))
    if c["source"]["kind"] != "view":
        raise ValueError("a captured screen is a picture of the model, not of the building: its points are no trace")
    if len(c["points"]) < 2:
        raise ValueError("a trace needs two points or more")
    if kind not in KINDS:
        raise ValueError(f"kind is one of {', '.join(KINDS)}")
    return {"photo": c["frame"]["frame"],
            "part": {"owner": owner, "closed": False,
                     "stretches": [{"kind": kind, "source": "person", "drawing": f"{FOLDER}/{c['id']}.json",
                                    "points": [p["px"] for p in c["points"]]}]}}


def use(workdir: str | Path, cid: str, round_no: int) -> dict:
    """Mark a correction answered by a round."""
    path = _find(Path(workdir), cid)
    c = read(path)
    if round_no < 1:
        raise ValueError("a round is 1 or more")
    c.update({"status": "used", "round": int(round_no)})
    check(c, path.name)
    path.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
    return {"id": cid, "status": "used", "round": int(round_no)}
