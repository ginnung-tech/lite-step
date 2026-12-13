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
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

FOLDER = "survey/corrections"
_ID = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[A-Za-z0-9][A-Za-z0-9_.-]{0,119}$")
_KEYS = {"schema", "id", "at", "by", "model", "source", "frame", "screen", "camera", "imageOpacity", "points",
         "comment", "status", "round"}
_CAMERA = {"kind", "viewPoint", "direction", "upVector", "fieldOfView", "imageW", "imageH", "principalPointPx",
           "distortion"}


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
    _need(isinstance(cam, dict), "camera", "not an object")
    _need(cam.get("kind") == "perspective", "camera.kind", "not a perspective camera")
    for k in cam:
        _need(k in _CAMERA, f"camera.{k}", "not a key of a camera")
    for k in ("viewPoint", "direction", "upVector"):
        _need(_xyz(cam.get(k)), f"camera.{k}", "not three numbers")
    _need(_num(cam.get("fieldOfView")) and 0 < cam["fieldOfView"] < 180, "camera.fieldOfView", "not between 0 and 180")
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
        _need(isinstance(p, dict) and set(p) <= {"px", "hit"}, at, "not px and hit")
        px = p.get("px")
        _need(isinstance(px, list) and len(px) == 2 and all(_num(v) for v in px), f"{at}.px", "not two numbers")
        for k, lim in enumerate((w, h)):
            _need(0 <= px[k] <= lim, f"{at}.px[{k}]", "outside the picture")
        _need("hit" in p, f"{at}.hit", "missing (null on sky or ground)")
        hit = p["hit"]
        if hit is not None:
            _need(isinstance(hit, dict) and set(hit) == {"globalId", "name", "pointMm"}, f"{at}.hit", "not globalId, name and pointMm")
            _need(_xyz(hit["pointMm"]), f"{at}.hit.pointMm", "not three numbers")
            for k in ("globalId", "name"):
                _need(hit[k] is None or (isinstance(hit[k], str) and hit[k]), f"{at}.hit.{k}", "not a name or null")
    if "comment" in doc:
        _need(isinstance(doc["comment"], str) and 0 < len(doc["comment"]) <= 500, "comment", "empty, or over 500 characters")
    _need(bool(pts) or "comment" in doc, "", "neither a point nor a comment")
    _need(doc["status"] in ("new", "used"), "status", "not new or used")
    if doc["status"] == "used":
        _need(isinstance(doc.get("round"), int) and not isinstance(doc.get("round"), bool) and doc["round"] >= 1, "round", "a used correction names its round")
    else:
        _need("round" not in doc, "round", "only a used correction has a round")
    return doc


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
                        "atMm": None if p["hit"] is None else p["hit"]["pointMm"]} for p in c["points"]],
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
