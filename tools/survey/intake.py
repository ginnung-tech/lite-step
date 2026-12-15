"""Taking a picture into a survey: store it, fit a camera to it, show the fit back, or ask.

Heimdal's duty is to fit every picture a person gives and show it back (the duck method:
its duckies show the fits). These are the deterministic steps
it calls; deciding what a picture is, and finding control points in a photo, stay Heimdal's own work (it
writes scripts on this library for that).

- `add_source`: copy the picture into `survey/sources/`, hash it, list it in `sources.json`. The same bytes
  twice are one source.
- `fit_viewer`: a screenshot from our viewer comes with its camera: render the model through it and measure
  how well it lies on the picture. Exact when the canvas and the camera agree; when they do not, the gate
  fails and a question is asked instead of a guess.
- `fit_points`: a photo or another tool's screenshot, from control points (pixel and world, at least four).
- Every fit is a new camera version in `cameras.json` with its evidence (`overlay`, `agreement`), passed or
  failed. A failed fit leaves an `align` question in `questions/`.
- `write_index`: `index.json`, Heimdal's files and their hashes, written last.

Shapes: the `survey` and `survey-question` contracts (version 1.2).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .camera import OrthoCamera, PerspectiveCamera
from .sensor import bounds, look
from .fit import FitError, fit_perspective
from .plan import REQUEST_SOURCE

VERSION = "1.2"
TOL_PX = 2.0
#: a viewer screenshot passes when this share of the model's pixels lies within TOL_PX of the picture's
VIEWER_GATE = 0.80
#: a control-point fit passes when the mean residual is at most this many pixels
POINTS_GATE_PX = 4.0
#: a photo's fit also needs this share of its outline (holes closed) on the model's: the m13 lesson
OUTLINE_GATE = 0.85
#: a control point disagrees with the others when, fitted without it, the camera puts it this far away
DISAGREE_PX = 20.0
#: a photo whose background is mostly clear sky is measured against the sky, not its corners
SKY_SHARE = 0.05
#: a fitted perspective pose fails its sky gate if more than this share of the model sits on clear sky
MODEL_IN_SKY_GATE = 0.08
#: or if the model apex protrudes more than this many pixels into clear sky above structure
APEX_SKY_GAP_PX = 12.0
#: C5 (factor test run 4, 2026-12-13): a camera passes the edge gate when the photo's own edge lies within this
#: many pixels of the compiled model's outline at the median. The structure mask counts the ground as building
#: (L3: the best camera, 30 mm off, failed it and the worst, 147 mm, passed); the model's own outline does not.
#: The median is taken per outline direction, the worst one gated. Run 4's cameras, against their own models: L3's
#: eight read 1.0 to 1.5 px; L7's read 1.0 to 1.5 px but for its two worst (4.97 m and 2.8 m off), 2.0 px.
EDGE_GATE_PX = 1.5
#: ... and the edge must be found along at least this many points of the outline (2 px apart): fewer is no test
EDGE_MIN_POINTS = 20
#: the median is taken per outline direction (normals in this many bins over 180 degrees), the worst one gated
EDGE_BINS = 4
#: which stretches of a trace lie on the model's outline (body is an inner edge, cast and unsure are not the body)
EDGE_KINDS = ("sky", "ground", "shadow", "contact")
#: how a camera is gated: the photo's edge snapped along the model's outline, a trace's points, or the old mask
EDGE_MODES = ("snapped", "traced", "mask")

#: a candidate camera farther from the model's bounding box than this many box diagonals is refused: at ten
#: diagonals the whole model spans about 6 degrees of view, too small for control points to have been marked on it
FAR_POSE_DIAGONALS = 10.0
#: ... and never less than this many metres, so a small model (a carport) keeps ordinary standoff distances
FAR_POSE_FLOOR_M = 30.0
#: a camera's reason and its align question start with this when every candidate pose was refused as too far
#: away: nothing plausible was found, which is not the same as nothing matching
NO_PLAUSIBLE_POSE = "no plausible pose"

logger = logging.getLogger(__name__)

PICTURE_KINDS = ("elevation", "plan", "section", "detail_plane", "perspective", "photo", "viewer_screenshot",
                 "screenshot", "sketch")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
SOURCES = "sources.json"
CAMERAS = "cameras.json"


class IntakeError(ValueError):
    """A picture that cannot be taken in as asked (unknown source, wrong kind, unreadable file)."""


def survey_dir(workdir: str | Path) -> Path:
    return Path(workdir).resolve() / "survey"


def confined(base: str | Path, rel: str | Path) -> Path:
    """`rel` under `base`, resolved; refused if it leaves `base` (a path read from a file or given on the
    command line never reaches outside the working directory)."""
    root = Path(base).resolve()
    p = (root / rel).resolve()
    if not p.is_relative_to(root):
        raise IntakeError(f"{rel} is outside {root.name}/")
    return p


def _check_id(source_id: str) -> str:
    if not _ID.match(source_id):
        raise IntakeError(f"source id {source_id!r} must match {_ID.pattern}")
    return source_id


def _read(path: Path, key: str) -> dict:
    if not path.exists():
        return {"version": VERSION, key: []}
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d.get(key), list):
        raise IntakeError(f"{path.name} has no '{key}' list")
    return d


def _write(path: Path, obj: Any) -> None:
    """Whole file or nothing: a reader never sees half a table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", Path(name).stem.lower()).strip("-_")[:56]
    return s if s and _ID.match(s) else "source"


def _read_image(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IntakeError(f"{path.name} is not a picture OpenCV can read")
    return img


# --- cameras from and to BCF ---------------------------------------------------------------------------


def camera_from_bcfv(xml_text: str, image_w: int, image_h: int) -> dict:
    """The perspective camera of a BCF 2.1/3.0 viewpoint (.bcfv), as the survey contract's shape.

    BCF's FieldOfView is vertical, in degrees (our viewer writes it so; the bcf-issue contract). An
    orthogonal viewpoint is refused: our viewer's screenshots are perspective, and a guess would be wrong.
    """
    root = ET.fromstring(xml_text)
    pc = root.find("PerspectiveCamera")
    if pc is None:
        raise IntakeError("the viewpoint has no PerspectiveCamera")

    def vec(tag: str) -> list[float]:
        el = pc.find(tag)
        if el is None:
            raise IntakeError(f"the viewpoint's camera has no {tag}")
        return [float(el.findtext(a)) for a in ("X", "Y", "Z")]

    fov = float(pc.findtext("FieldOfView") or "nan")
    if not 0 < fov < 180:
        raise IntakeError(f"the viewpoint's FieldOfView {fov} is not a vertical angle in degrees")
    return {"kind": "perspective", "viewPoint": vec("CameraViewPoint"), "direction": vec("CameraDirection"),
            "upVector": vec("CameraUpVector"), "fieldOfView": fov, "imageW": int(image_w), "imageH": int(image_h)}


def camera_to_bcf(cam: dict) -> dict:
    """A survey camera as a BCF-API perspective_camera, so an issue can look through it.

    An orthographic survey camera becomes BCF's orthogonal_camera with the view-to-world scale (the height of
    the picture in metres).
    """
    def xyz(v: Iterable[float]) -> dict:
        x, y, z = (float(a) for a in v)
        return {"x": x, "y": y, "z": z}

    if cam["kind"] == "perspective":
        return {"perspective_camera": {"camera_view_point": xyz(cam["viewPoint"]),
                                       "camera_direction": xyz(cam["direction"]),
                                       "camera_up_vector": xyz(cam["upVector"]),
                                       "field_of_view": float(cam["fieldOfView"]),
                                       "aspect_ratio": cam["imageW"] / cam["imageH"]}}
    oc = OrthoCamera.from_contract(cam)
    centre = oc.to_world([[cam["imageW"] / 2.0, cam["imageH"] / 2.0]], depth_m=0.0)[0]
    eye = np.asarray(centre) - 1000.0 * np.asarray(cam["direction"], dtype=np.float64)
    return {"orthogonal_camera": {"camera_view_point": xyz(eye), "camera_direction": xyz(cam["direction"]),
                                  "camera_up_vector": xyz(cam["up"]),
                                  "view_to_world_scale": cam["imageH"] / cam["pxPerM"],
                                  "aspect_ratio": cam["imageW"] / cam["imageH"]}}


# --- sources -------------------------------------------------------------------------------------------


def add_source(workdir: str | Path, picture: str | Path, *, kind: str, title: str, now: str,
               convention: str | None = None, origin: str | None = None, added_by: str = "heimdal",
               source_id: str | None = None, viewer_camera: dict | None = None,
               illustrative: bool = False) -> dict:
    """Copy `picture` into survey/sources/ and list it. Returns the source entry (the existing one if these
    bytes are already a source)."""
    pic = Path(picture)
    if not pic.is_file():
        raise IntakeError(f"{pic} is not a file")
    if kind not in PICTURE_KINDS and kind != "text":
        raise IntakeError(f"kind {kind!r} is not a survey source kind")
    if kind == "viewer_screenshot" and viewer_camera is None:
        raise IntakeError("a viewer screenshot needs the viewer's camera")
    s = survey_dir(workdir)
    table = _read(s / SOURCES, "sources")
    digest = sha256_of(pic)
    for e in table["sources"]:
        if e.get("sha256") == digest:
            return e
    if source_id == REQUEST_SOURCE:
        # survey 1.6 (lite-step#83): a plan's check cites `request` for the request itself, so no source may hold that
        # id; a source named so would turn a words-only survey's check into a refusal citing it
        raise IntakeError(f"source id {REQUEST_SOURCE!r} is reserved: a plan's check cites it for the request "
                          "itself; give the source another id")
    # the reserved id is taken from the start, so a file named request.txt becomes `request-2`
    taken = {e["id"] for e in table["sources"]} | {REQUEST_SOURCE}
    sid = _unique_id(taken, _check_id(source_id or _slug(pic.name)))
    dest = confined(s, f"sources/{sid}{pic.suffix.lower() or '.bin'}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(pic, dest)
    entry: dict[str, Any] = {
        "id": sid, "file": dest.relative_to(s).as_posix(), "sha256": digest, "kind": kind,
        "convention": "none" if kind == "text" else (convention or _default_convention(kind)),
        "title": (title or pic.name)[:300], "addedBy": added_by, "addedAt": now,
    }
    entry.update(_optional(origin, viewer_camera, illustrative))
    if kind in RELATABLE_KINDS and not illustrative:
        same = _same_as(s, table["sources"], dest, digest)
        if same is not None:
            entry["sameAs"] = same
    table["version"] = VERSION
    table["sources"].append(entry)
    _write(s / SOURCES, table)
    return entry


#: pictures of the building that may be copies of each other (survey 1.8 `sameAs`); drawings and text are not
RELATABLE_KINDS = ("photo", "screenshot", "perspective", "sketch")


def _same_as(survey: Path, sources: list[dict], dest: Path, digest: str) -> dict | None:
    """The earlier source this picture is a copy, crop or mirror of (the closest), or None."""
    from .relate import relate, thumbnail

    new = thumbnail(dest, digest)
    if new is None:
        return None
    found: list[tuple[int, float, dict, int]] = []
    rank = {"copy": 0, "mirror": 1, "crop": 2, "uncropped": 3}
    unread: list[int] = []
    for at, e in enumerate(sources):
        if e.get("kind") not in RELATABLE_KINDS or e.get("illustrative"):
            continue
        old = thumbnail(confined(survey, e["file"]), e["sha256"])
        if old is None:
            unread.append(at)
            continue
        r = relate(new, old)
        if r is not None:
            found.append((rank[r["how"]], float(r["diff"]), {"source": e["id"], **r, "by": "heimdal"}, at))
    # Logged by position in sources.json (0-based), never by a name read from it: what a file holds is not
    # written into the log (Sonar S5145).
    if unread:
        logger.warning("[survey.intake] %d earlier picture(s) could not be read to compare with the new one: "
                       "sources.json positions %s", len(unread), [int(i) for i in unread])
    if not found:
        return None
    found.sort(key=lambda t: (t[0], t[1]))
    same = found[0][2]
    logger.info("[survey.intake] the new picture is a %s of sources.json position %d (diff %.4f); %d other match(es)",
                ("copy", "mirror", "crop", "uncropped")[found[0][0]], int(found[0][3]), float(found[0][1]),
                len(found) - 1)
    return same


def _unique_id(taken: set[str], base: str) -> str:
    sid, n = base, 2
    while sid in taken:
        sid, n = f"{base[:60]}-{n}", n + 1
    return sid


def _optional(origin: str | None, viewer_camera: dict | None, illustrative: bool) -> dict:
    out: dict[str, Any] = {}
    if origin:
        out["origin"] = origin[:500]
    if viewer_camera is not None:
        out["viewerCamera"] = viewer_camera
    if illustrative:
        out["illustrative"] = True
    return out


def _default_convention(kind: str) -> str:
    return {"section": "section", "plan": "section", "detail_plane": "section", "photo": "shaded",
            "viewer_screenshot": "shaded", "screenshot": "shaded", "perspective": "shaded"}.get(kind, "front_slab")


def _source(workdir: Path, source_id: str) -> dict:
    for e in _read(survey_dir(workdir) / SOURCES, "sources")["sources"]:
        if e["id"] == source_id:
            return e
    raise IntakeError(f"no source {source_id!r} in sources.json")


# --- fits ----------------------------------------------------------------------------------------------


#: drawings are orthographic: an elevation, a section, a plan is fitted with an OrthoCamera, never PnP
DRAWING_KINDS = ("elevation", "section", "plan", "detail_plane")
#: a named view is the face it shows: the SOUTH elevation is the south face, seen by looking north (+Y)
VIEWS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "south": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), "north": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "east": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), "west": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "top": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
}


def parse_view(view: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """`south` (the south face, looking north), `north`, `east`, `west`, `top` (plan, north up), or a direction
    `dx,dy,dz` looking at the model with Z up."""
    if view in VIEWS:
        return VIEWS[view]
    try:
        d = tuple(float(v) for v in view.split(","))
    except ValueError:
        d = ()
    if len(d) != 3 or not any(d):
        raise IntakeError(f"view {view!r}: one of {', '.join(VIEWS)}, or a direction dx,dy,dz")
    return d, (0.0, 0.0, 1.0)  # type: ignore[return-value]


def crop_picture(workdir: str | Path, picture: Path, box: list[int]) -> Path:
    """One figure of a sheet that holds several (four elevations on one plate): the crop as a picture of its own,
    written beside the survey so `add_source` takes it in like any other. Pixels of the crop are its own."""
    import cv2

    img = _read_image(picture)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise IntakeError(f"crop {box} is not inside the {w}x{h} picture")
    out = confined(survey_dir(workdir), f"crops/{_slug(picture.name)}-{x0}-{y0}-{x1}-{y1}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), img[y0:y1, x0:x1]):
        raise IntakeError(f"could not write the crop of {picture.name}")
    return out


def fit_points_ortho(workdir: str | Path, source_id: str, points: list[dict], *, view: str, now: str, scene=None,
                     px_per_m: float | None = None, gate_px: float = POINTS_GATE_PX, topic: str | None = None) -> dict:
    """Fit an orthographic camera to a drawing from control points `[{"px", "world", "by"?, "note"?}]`.

    A drawing has no perspective: the view (which face it shows) is known, and the points give scale and offset.
    Three points at least, spread in both directions, so the residual means something; two with `px_per_m` (read
    off the drawing's scale bar), which pins the scale for both axes. A point the others put more than
    `DISAGREE_PX` away is named in the reason: its label is the likely error."""
    from .fit import fit_ortho

    wd = Path(workdir)
    src = _source(wd, source_id)
    if src["kind"] not in DRAWING_KINDS:
        raise IntakeError(f"{source_id} is a {src['kind']}: an orthographic fit is for {', '.join(DRAWING_KINDS)}")
    need = 2 if px_per_m else 3
    if len(points) < need:
        raise IntakeError(f"an orthographic fit needs {need} control points or more"
                          + ("" if px_per_m else " (or two and the drawing's scale, --px-per-m)"))
    img = _read_image(confined(survey_dir(wd), src["file"]))
    h, w = img.shape[:2]
    direction, up = parse_view(view)
    world = np.array([p["world"] for p in points], dtype=np.float64)
    px = np.array([p["px"] for p in points], dtype=np.float64)
    f = fit_ortho(world, px, direction, up, w, h, px_per_m=px_per_m, k=1.0 if px_per_m else None)
    cam = f.camera
    # Leave each point out in turn and fit the rest: the point whose removal leaves the others consistent, and that
    # their camera puts far from where it was clicked, is the doubt. Its error alone spreads over every point
    # while it is in, so the worst residual does not name it.
    worst, doubt = 0, False
    if len(points) >= (3 if px_per_m else 4):
        trials = []
        for i in range(len(points)):
            keep = [j for j in range(len(points)) if j != i]
            try:
                g = fit_ortho(world[keep], px[keep], direction, up, w, h, px_per_m=px_per_m,
                              k=1.0 if px_per_m else None)
            except FitError as exc:
                logger.warning("[survey.intake] %s: no orthographic camera without point %d, so that point is not "
                               "checked against the others: %s", source_id, i + 1, exc)
                continue
            err = float(np.hypot(*(g.camera.project(world[i:i + 1])[0] - px[i])))
            trials.append((g.residual_px, err, i))
        if trials:
            rest, err, worst = min(trials)
            doubt = rest <= gate_px and err > DISAGREE_PX and f.residual_px > gate_px
    hit = None
    if scene is not None:
        hit = look(scene, cam, label=source_id).hit
    cams = _read(survey_dir(wd) / CAMERAS, "cameras")
    version = _next_version(cams, source_id)
    passed = f.residual_px <= gate_px and not doubt
    if doubt:
        reason = (f"control point {worst + 1} disagrees with the others: fitted without it, the camera puts it "
                  f"{err:.0f} px away. Its label (which point on the model) is the likely error.")
    else:
        reason = (f"{len(points)} control points, orthographic ({view}); mean {f.residual_px:.1f} px, "
                  f"{cam.px_per_m:.2f} px/m" + (f", stretch k={cam.k:.3f}" if not px_per_m else ", scale pinned"))
        if not passed:
            reason += f"; over the {gate_px:g} px gate"  # a failure names the gate it missed
    entry: dict[str, Any] = {
        "source": source_id, "version": version, "camera": cam.to_contract(), "method": "control_points",
        "controlPoints": [{"px": [float(v) for v in p["px"]], "world": [float(v) for v in p["world"]],
                           "by": p.get("by", "heimdal"), **({"note": p["note"][:300]} if p.get("note") else {})}
                          for p in points],
        "residualMm": round(f.residual_px / cam.px_per_m * 1000.0, 1), "gate": "passed" if passed else "failed",
        "frozenAt": now, "reason": reason[:500],
        "overlay": _save_overlay(wd, source_id, version, img, hit, list(zip(px, cam.project(world)))),
    }
    _record(wd, entry)
    if not passed:
        ask_align(wd, source_id, now=now, points=2, topic=topic, question=(
            "I could not line this drawing up with the model. Please click two points on it whose height and "
            "position you know (a datum, a corner), then the same points on the model."))
    return _result(src, entry)


def _model_outline(hit: np.ndarray) -> np.ndarray:
    import cv2

    m = hit.astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)


def _save_overlay(workdir: Path, source_id: str, version: int, img: np.ndarray, hit: np.ndarray | None,
                  points: list[tuple[np.ndarray, np.ndarray]] | None = None, name: str | None = None) -> str:
    """The person's picture with the model's outline drawn on it (red), and control points: green where the
    picture says, a red ring where the camera puts them."""
    import cv2

    out = img.copy()
    if hit is not None:
        edge = _model_outline(hit)
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(bool)
        out[edge] = (40, 40, 220)
    for measured, projected in points or []:
        cv2.circle(out, tuple(int(round(v)) for v in measured), 5, (80, 170, 60), -1, cv2.LINE_AA)
        if np.all(np.isfinite(projected)):
            cv2.circle(out, tuple(int(round(v)) for v in projected), 9, (40, 40, 220), 2, cv2.LINE_AA)
    rel = f"sources/{_check_id(source_id)}.{name or f'fit-v{int(version)}'}.png"
    path = confined(survey_dir(workdir), rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), out):
        raise IntakeError(f"could not write {rel}")
    return rel


def _next_version(cams: dict, source_id: str) -> int:
    return 1 + max((c["version"] for c in cams["cameras"] if c["source"] == source_id), default=0)


def _record(workdir: Path, cam_entry: dict) -> None:
    s = survey_dir(workdir)
    cams = _read(s / CAMERAS, "cameras")
    cams["version"] = VERSION
    cams["cameras"].append(cam_entry)
    _write(s / CAMERAS, cams)


def _result(source: dict, cam_entry: dict) -> dict:
    """One source of the intake's answer (the host's SurveyIntakeResult)."""
    r: dict[str, Any] = {"id": source["id"], "sha256": source["sha256"],
                         "fit": "passed" if cam_entry["gate"] == "passed" else "failed",
                         "cameraVersion": cam_entry["version"], "residualMm": cam_entry["residualMm"],
                         "bcfCamera": camera_to_bcf(cam_entry["camera"])}
    if "overlay" in cam_entry:
        r["overlay"] = cam_entry["overlay"]
    if "agreement" in cam_entry:
        r["modelPxWithin2px"] = cam_entry["agreement"]["modelWithinPx"]
    return r


def structure_mask(img: np.ndarray) -> np.ndarray:
    """What is structure in a picture: everything that is not clear sky when the picture has sky (a photo),
    else everything that is not the flat background of its corners (a viewer screenshot)."""
    from .ink import sky_mask
    from .overlay import background_mask

    sky = sky_mask(img)
    return ~sky if sky.mean() >= SKY_SHARE else background_mask(img)


def sky_overlap(img: np.ndarray, model_hit: np.ndarray, half_band_px: int = 6) -> tuple[float, float]:
    """`(model_in_sky_share, apex_gap_px)` for a sky-containing photo.

    Returns `(0.0, 0.0)` when the photo has insufficient clear sky (`< SKY_SHARE`) or no hit pixels.
    `apex_gap_px` measures how many pixels above the highest non-sky pixel in the model apex column strip
    the topmost projected model pixel sits — catching uniformly-shifted floating poses like v19 v2.
    """
    from .ink import sky_mask

    if not model_hit.any():
        return 0.0, 0.0
    sky = sky_mask(img)
    if sky.mean() < SKY_SHARE:
        return 0.0, 0.0
    sky_share = float((sky & model_hit).sum() / model_hit.sum())
    ys, xs = np.nonzero(model_hit)
    top_y = int(ys.min())
    top_xs = np.sort(xs[ys == top_y])
    splits = np.nonzero(np.diff(top_xs) > 1)[0] + 1
    components = np.split(top_xs, splits)
    gaps = []
    for comp in components:
        cx = int(comp[len(comp) // 2])
        x0 = max(0, cx - half_band_px)
        x1 = min(img.shape[1], cx + half_band_px + 1)
        non_sky_ys = np.nonzero(~sky[:, x0:x1])[0]
        above = non_sky_ys[non_sky_ys >= top_y]
        gaps.append(float(int(above.min()) - top_y) if len(above) else float(img.shape[0] - top_y))
    apex_gap = max(gaps)
    return sky_share, apex_gap


_LAST_TRIALS: list[tuple[float, float, int]] = []  # (rest residual, left-out error, index) of the last check


def check_points(points: list[dict], image_w: int, image_h: int, gate_px: float = POINTS_GATE_PX) -> dict | None:
    """Do the control points agree with each other? Leave each out in turn and fit the rest: the point whose
    removal leaves the others consistent is the doubt, when the camera they agree on puts it far from where it
    was clicked. Returns {"index", "errPx", "px", "world"}; {"index": None, ...} when no single removal makes
    the rest consistent (more than one doubt); None when they agree. Five points at least, six check better
    (four points fit almost anything).

    The m13 photo's failures were labels, not pixels: a corner of a symmetric structure named as another."""
    if len(points) < 5:
        return None
    world = np.array([p["world"] for p in points], dtype=np.float64)
    px = np.array([p["px"] for p in points], dtype=np.float64)
    limit = max(DISAGREE_PX, 5 * gate_px)
    trials = []
    for i in range(len(points)):
        keep = [j for j in range(len(points)) if j != i]
        try:
            fit = fit_perspective(world[keep], px[keep], image_w, image_h)
        except FitError as exc:
            # the check runs on without this subset, so say which one it could not judge and why
            logger.warning("[survey.intake] check_points: no camera from the %d points without point %d, so that "
                           "point is not checked against the others: %s", len(keep), i + 1, exc)
            continue
        q = fit.camera.project(world[i:i + 1])[0]
        err = float(np.hypot(*(q - px[i]))) if np.all(np.isfinite(q)) else float("inf")
        trials.append((fit.residual_px, err, i))
    if not trials:
        logger.warning("[survey.intake] check_points: no leave-one-out subset of the %d points gave a camera; the "
                       "points were not checked against each other", len(points))
        return None
    _LAST_TRIALS[:] = sorted(trials)
    rest, err, i = min(trials)  # the removal that leaves the others most consistent
    if rest > limit:
        return {"index": None, "errPx": float(rest), "px": None, "world": None}
    if err > limit and err > 3 * max(rest, 1.0):
        return {"index": i, "errPx": err, "px": px[i].tolist(), "world": world[i].tolist()}
    return None


def fit_viewer(workdir: str | Path, source_id: str, scene, *, now: str, gate: float = VIEWER_GATE,
               topic: str | None = None) -> dict:
    """Fit a viewer screenshot by its own camera. The camera is never changed here: if the model does not lie
    on the picture, the gate fails and an `align` question is asked."""
    from .overlay import agreement, background_mask, outline_agreement

    wd = Path(workdir)
    src = _source(wd, source_id)
    if src["kind"] != "viewer_screenshot":
        raise IntakeError(f"{source_id} is a {src['kind']}, not a viewer screenshot")
    img = _read_image(confined(survey_dir(wd), src["file"]))
    h, w = img.shape[:2]
    camd = dict(src["viewerCamera"], imageW=w, imageH=h)  # the picture's pixels are the truth about its size
    cam = PerspectiveCamera.from_contract(camd)
    hit = look(scene, cam, label=source_id).hit
    a = agreement(background_mask(img), hit, tol_px=TOL_PX)
    cams = _read(survey_dir(wd) / CAMERAS, "cameras")
    version = _next_version(cams, source_id)
    passed = bool(hit.any()) and a.model_within_px >= gate
    if not hit.any():
        reason = "the viewer's own camera sees none of the model"
    else:
        reason = f"the viewer's own camera; {a.model_within_px:.0%} of model pixels within {TOL_PX:g} px"
        if not passed:
            reason += f", under the {gate:.0%} gate"  # a failure names the gate it missed
    entry = {"source": source_id, "version": version, "camera": camd, "method": "viewer", "residualMm": 0.0,
             "gate": "passed" if passed else "failed", "frozenAt": now, "reason": reason,
             "overlay": _save_overlay(wd, source_id, version, img, hit),
             "agreement": {"tolPx": TOL_PX, "modelWithinPx": round(a.model_within_px, 4),
                           "sourceWithinPx": round(a.source_within_px, 4),
                           "outlineWithinPx": round(outline_agreement(background_mask(img), hit, TOL_PX), 4)}}
    _record(wd, entry)
    if not passed:
        ask_align(wd, source_id, now=now, topic=topic)
    return _result(src, entry)


def fit_points(workdir: str | Path, source_id: str, points: list[dict], *, now: str, scene=None,
               gate_px: float = POINTS_GATE_PX, reason: str | None = None, topic: str | None = None) -> dict:
    """Fit a perspective camera to control points: `[{"px": [x, y], "world": [x, y, z], "by": ...}, ...]`,
    four at least, spread in depth where possible. With a `scene`, the overlay also draws the model and the fit
    must also put the picture's outline on the model's (`OUTLINE_GATE`).

    Five points or more are checked against each other first (`check_points`): when one disagrees, the fit
    is recorded as failed and the person is asked about THAT point, rather than searching on."""
    wd = Path(workdir)
    src = _source(wd, source_id)
    if src["kind"] == "text" or src.get("illustrative"):
        raise IntakeError(f"{source_id} is not a picture to fit")
    img = _read_image(confined(survey_dir(wd), src["file"]))
    h, w = img.shape[:2]
    world = np.array([p["world"] for p in points], dtype=np.float64)
    px = np.array([p["px"] for p in points], dtype=np.float64)
    _LAST_TRIALS.clear()
    doubt = check_points(points, w, h, gate_px)
    trials = list(_LAST_TRIALS)
    try:
        f = fit_perspective(world, px, w, h)
    except FitError as exc:
        # no camera, so nothing to record in cameras.json (a camera entry needs one): a refusal naming the picture
        raise IntakeError(f"{source_id}: no camera from its {len(points)} control points: {exc}") from exc
    cam = f.camera
    # a pixel's error in millimetres at the point's own distance
    dist = np.linalg.norm(world - np.asarray(cam.position), axis=1)
    residual_mm = float(np.mean(np.asarray(f.per_point_px) * dist / cam.focal_px) * 1000.0)
    projected = cam.project(world)
    hit = None
    agree = None
    sky_info = None
    sky_bad = False
    if scene is not None:
        from .ink import sky_mask
        from .overlay import agreement, outline_agreement

        hit = look(scene, cam, label=source_id).hit
        structure = structure_mask(img)
        a = agreement(structure, hit, tol_px=TOL_PX)
        agree = {"tolPx": TOL_PX, "modelWithinPx": round(a.model_within_px, 4),
                 "sourceWithinPx": round(a.source_within_px, 4),
                 "outlineWithinPx": round(outline_agreement(structure, hit, TOL_PX), 4)}
        if sky_mask(img).mean() >= SKY_SHARE:
            in_sky, apex_gap = sky_overlap(img, hit)
            sky_info = {"modelInSky": round(in_sky, 4), "apexGapPx": round(apex_gap, 1)}
            sky_bad = in_sky > MODEL_IN_SKY_GATE or apex_gap > APEX_SKY_GAP_PX
    cams = _read(survey_dir(wd) / CAMERAS, "cameras")
    version = _next_version(cams, source_id)
    passed = (f.residual_px <= gate_px and doubt is None
              and (agree is None or agree["outlineWithinPx"] >= OUTLINE_GATE)
              and not sky_bad)
    if doubt is not None and doubt["index"] is None:
        reason = ("the control points disagree with each other, and not one of them alone: more than one label "
                  "(which point on the model) is likely wrong")
    elif doubt is not None:
        reason = (f"control point {doubt['index'] + 1} disagrees with the others: fitted without it, the camera "
                  f"puts it {doubt['errPx']:.0f} px away. Its label (which point on the model) is the likely error.")
    elif agree is not None and agree["outlineWithinPx"] < OUTLINE_GATE:
        reason = (f"{len(points)} control points, PnP {f.residual_px:.1f} px, but only "
                  f"{agree['outlineWithinPx']:.0%} of the picture's outline lies on the model's")
        if sky_bad and sky_info is not None:
            reason += (f" (and {sky_info['modelInSky']:.0%} of the model lands in clear sky, "
                       f"apex gap {sky_info['apexGapPx']:.0f} px)")
    elif sky_bad and sky_info is not None:
        reason = (f"{len(points)} control points, PnP {f.residual_px:.1f} px, but "
                  f"{sky_info['modelInSky']:.0%} of the model lands in clear sky "
                  f"(apex gap {sky_info['apexGapPx']:.0f} px): check point heights or face labels")
    if not passed and f.residual_px > gate_px and doubt is None:
        # E6 runs 5 and 6 (2026-12-01): every photo's fit failed, and a fit failed on its mean alone was recorded
        # as "N control points, PnP; mean X px", which reads like a pass. A failure names the gate it missed.
        reason = (f"{len(points)} control points, PnP: the points miss the model by {f.residual_px:.1f} px on "
                  f"average, over the {gate_px:g} px gate; the model's sizes or the points' labels disagree with "
                  "the picture" + (f". Also: {reason}" if reason else ""))
    entry: dict[str, Any] = {
        "source": source_id, "version": version, "camera": cam.to_contract(), "method": "control_points",
        "controlPoints": [{"px": [float(v) for v in p["px"]], "world": [float(v) for v in p["world"]],
                           "by": p.get("by", "heimdal"), **({"note": p["note"][:300]} if p.get("note") else {})}
                          for p in points],
        "residualMm": round(residual_mm, 1), "gate": "passed" if passed else "failed", "frozenAt": now,
        "reason": (reason or f"{len(points)} control points, PnP; mean {f.residual_px:.1f} px")[:500],
        "overlay": _save_overlay(wd, source_id, version, img, hit, list(zip(px, projected))),
    }
    if agree is not None:
        entry["agreement"] = agree
    if sky_info is not None:
        entry["skyOverlap"] = sky_info
    options: list[dict] = []
    refused: list[dict] = []
    if not passed:
        options = candidate_poses(wd, source_id, img, points, trials, scene, camera_version=version + 1,
                                  refused=refused)
    nothing_plausible = not passed and not options and bool(refused)
    if nothing_plausible:
        # first in the reason, so the 500-character cut cannot drop it
        entry["reason"] = (f"{NO_PLAUSIBLE_POSE}: all {len(refused)} candidate camera poses stand farther than "
                           f"{refused[0]['marginM']:.0f} m from the model (the nearest at "
                           f"{min(r['distanceM'] for r in refused):.0f} m), so none was rendered or offered. "
                           f"{entry['reason']}")[:500]
    _record(wd, entry)
    if not passed:
        if nothing_plausible:
            doubt_words = ""
            if doubt is not None and doubt["index"] is not None:
                x, y = (int(round(v)) for v in doubt["px"])
                doubt_words = f" I am least sure of the point I marked at ({x}, {y})."
            n_points = 2 if doubt_words else 4
            ask_align(wd, source_id, now=now, points=n_points, topic=topic, question=(
                f"I found {NO_PLAUSIBLE_POSE} for your picture: every camera position my points allow stands far "
                f"outside the model.{doubt_words} Please click {n_points} points on the picture, then the same "
                "points on the model."))
        elif len(options) >= 2:
            doubt_words = ""
            if doubt is not None and doubt["index"] is not None:
                x, y = (int(round(v)) for v in doubt["px"])
                doubt_words = f" I am least sure of the point I marked at ({x}, {y})."
            ask_align(wd, source_id, now=now, points=2, topic=topic, options=options, question=(
                "I could not be sure how your picture lines up with the model. Which of these looks right?"
                + doubt_words + " If none does, click a point on the picture and the same point on the model."))
        elif doubt is not None and doubt["index"] is not None:
            x, y = (int(round(v)) for v in doubt["px"])
            ask_align(wd, source_id, now=now, points=2, topic=topic, question=(
                f"I am not sure which point on the model I marked at ({x}, {y}) in your picture. Please click that "
                "point on the picture, then the same point on the model."))
        else:
            ask_align(wd, source_id, now=now, topic=topic)
    return _result(src, entry)


MAX_CANDIDATES = 3
DISTINCT_EYE_M = 2.0  # two candidate poses are the same pose when their eyes are closer than this ...
DISTINCT_TURN_DEG = 3.0  # ... and their views turn less than this
_COMPASS = ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"]


def pose_warnings(camera: dict) -> list[str]:
    """Flag physically implausible camera poses (underground viewPoint or inverted upVector)."""
    warnings = []
    vp = camera.get("viewPoint", [0.0, 0.0, 0.0])
    up = camera.get("upVector", [0.0, 0.0, 1.0])
    if len(vp) >= 3 and float(vp[2]) < -5.0:
        warnings.append(f"camera below z = -5 m (Z = {float(vp[2]):.0f} m)")
    if len(up) >= 3 and float(up[2]) < 0.0:
        warnings.append("inverted up-vector")
    return warnings


def scene_box(scene) -> tuple[np.ndarray, np.ndarray] | None:
    """The model's axis-aligned bounding box (lo, hi), or None when it has no geometry (a `Scene` or a
    sensor, `sensor.bounds`)."""
    return bounds(scene)


def far_pose_margin(box: tuple[np.ndarray, np.ndarray]) -> float:
    """How far from the box a candidate camera may stand, in metres."""
    return max(FAR_POSE_DIAGONALS * float(np.linalg.norm(box[1] - box[0])), FAR_POSE_FLOOR_M)


def distance_to_box(position: Iterable[float], box: tuple[np.ndarray, np.ndarray]) -> float:
    """From a point to the box, in metres: 0 inside it. Not to its centre: a camera inside a long model is
    far from the centre and still in the scene."""
    p = np.asarray(list(position), dtype=np.float64)
    return float(np.linalg.norm(np.maximum(np.maximum(box[0] - p, p - box[1]), 0.0)))


def _refuse_far(cam, box: tuple[np.ndarray, np.ndarray] | None, refused: list[dict], what: str) -> bool:
    """True when the candidate stands beyond the margin: it is logged and listed in `refused`, once. Call it
    before rendering the candidate."""
    if box is None:
        return False
    d, margin = distance_to_box(cam.position, box), far_pose_margin(box)
    if d <= margin:
        return False
    logger.warning("[survey.intake] candidate pose refused (%s): %.1f m from the model's box, over the %.1f m "
                   "margin", what, d, margin)
    refused.append({"distanceM": d, "marginM": margin, "what": what})
    return True


def pose_label(camera: dict) -> str:
    """A candidate in words: where the camera stands, pitch, vFoV, and Z seen from the model's origin."""
    x, y, z = (float(v) for v in camera.get("viewPoint", [0.0, 0.0, 0.0]))
    dx, dy, dz = (float(v) for v in camera.get("direction", [0.0, 1.0, 0.0]))
    fov = float(camera.get("fieldOfView", 0.0))
    ang = (np.degrees(np.arctan2(y, x)) + 360.0 + 22.5) % 360.0
    pitch = float(np.degrees(np.arctan2(dz, max(float(np.hypot(dx, dy)), 1e-6))))
    warn = " (below ground)" if z < -5.0 else ""
    return (f"seen from the {_COMPASS[int(ang // 45)]}, {np.hypot(x, y):.0f} m from the centre, "
            f"Z {z:.0f} m, pitch {pitch:+.0f}deg, vFoV {fov:.0f}deg{warn}")


def _rotate_xy_world(world: np.ndarray, deg: int, center_xy: tuple[float, float] | None = None) -> np.ndarray:
    rad = np.radians(deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    cx, cy = center_xy if center_xy is not None else (float(world[:, 0].mean()), float(world[:, 1].mean()))
    dx, dy = world[:, 0] - cx, world[:, 1] - cy
    out = world.copy()
    out[:, 0] = cx + c * dx - s * dy
    out[:, 1] = cy + s * dx + c * dy
    return out


def check_face_rotations(world: np.ndarray, px: np.ndarray, image_w: int, image_h: int,
                         scene, img: np.ndarray, *, refused: list[dict] | None = None,
                         label: str = "survey") -> list[dict]:
    """Test 90/180/270 deg XY rotations around the model XY center to recover face-swapped fits. A rotation
    whose camera stands too far from the model (`far_pose_margin`) is not rendered; it is appended to `refused`.
    `scene` is a `Scene` or a sensor (`sensor.look`)."""
    from .overlay import outline_agreement

    structure = structure_mask(img)
    box = scene_box(scene)
    center_xy = (float((box[0][0] + box[1][0]) / 2.0), float((box[0][1] + box[1][1]) / 2.0)) if box else None
    out = []
    refused = [] if refused is None else refused
    for deg in (90, 180, 270):
        w_rot = _rotate_xy_world(world, deg, center_xy=center_xy)
        try:
            fit = fit_perspective(w_rot, px, image_w, image_h)
        except FitError as exc:
            logger.warning("[survey.intake] face rotation %d deg not tried: no camera from the rotated points: %s",
                           deg, exc)
            continue
        cam = fit.camera
        if _refuse_far(cam, box, refused, f"rotated {deg} deg"):
            continue
        hit = look(scene, cam, label=label).hit
        outline = outline_agreement(structure, hit, TOL_PX)
        in_sky, _ = sky_overlap(img, hit)
        fwd = np.asarray(cam.direction) / np.linalg.norm(cam.direction)
        out.append({"cam": cam, "fwd": fwd, "world": w_rot, "keep": list(range(len(world))),
                    "residual": fit.residual_px, "outline": outline, "sky": in_sky, "hit": hit,
                    "rotDeg": deg})
    return out


def candidate_poses(workdir: Path, source_id: str, img: np.ndarray, points: list[dict],
                    trials: list[tuple[float, float, int]], scene, *, camera_version: int,
                    refused: list[dict] | None = None) -> list[dict]:
    """The distinct poses the points allow: all of them, each leave-one-out fit, and (when a scene is
    supplied) face rotations around Z; ranked by outline agreement minus sky overlap, each with its overlay
    (`sources/{id}.cand-{k}.png`). These are what the person is shown to pick from.

    With a scene, a pose standing too far from the model (`far_pose_margin`) is neither rendered nor offered;
    each is appended to `refused` (`distanceM`, `marginM`). No options with a non-empty `refused` means
    nothing plausible was found, which the caller says as such."""
    refused = [] if refused is None else refused
    box = scene_box(scene) if scene is not None else None
    h, w = img.shape[:2]
    world = np.array([p["world"] for p in points], dtype=np.float64)
    px = np.array([p["px"] for p in points], dtype=np.float64)
    subsets = [list(range(len(points)))] + [[j for j in range(len(points)) if j != i] for _, _, i in trials]
    found: list[dict] = []

    def _is_dup(cam, fwd) -> bool:
        return any(np.linalg.norm(np.subtract(cam.position, c["cam"].position)) < DISTINCT_EYE_M
                   and np.degrees(np.arccos(np.clip(fwd @ c["fwd"], -1, 1))) < DISTINCT_TURN_DEG for c in found)

    for keep in subsets:
        if len(keep) < 4:
            continue
        try:
            fit = fit_perspective(world[keep], px[keep], w, h)
        except FitError as exc:
            left_out = sorted(set(range(len(points))) - set(keep))
            logger.warning("[survey.intake] candidate pose %s not offered: no camera from those %d points: %s",
                           f"without point {left_out[0] + 1}" if left_out else "from all points", len(keep), exc)
            continue
        cam = fit.camera
        fwd = np.asarray(cam.direction) / np.linalg.norm(cam.direction)
        if _is_dup(cam, fwd):
            continue
        left_out = sorted(set(range(len(points))) - set(keep))
        what = f"without point {left_out[0] + 1}" if left_out else "all points"
        if _refuse_far(cam, box, refused, what):
            continue
        outline = None
        sky = 0.0
        hit = None
        if scene is not None:
            from .overlay import outline_agreement

            hit = look(scene, cam, label=source_id).hit
            outline = outline_agreement(structure_mask(img), hit, TOL_PX)
            sky, _ = sky_overlap(img, hit)
        found.append({"cam": cam, "fwd": fwd, "world": world, "keep": keep, "residual": fit.residual_px,
                      "outline": outline, "sky": sky, "hit": hit, "rotDeg": 0})
    if scene is not None and len(points) >= 4:
        base_score = (found[0]["outline"] or 0.0) - 0.5 * found[0]["sky"] if found else -1.0
        for rc in check_face_rotations(world, px, w, h, scene, img, refused=refused, label=source_id):
            if rc["outline"] - 0.5 * rc["sky"] > base_score + 0.05 and not _is_dup(rc["cam"], rc["fwd"]):
                found.append(rc)
    found.sort(key=lambda c: (-((c["outline"] or 0.0) - 0.5 * c["sky"]), c["residual"]))
    options = []
    for k, c in enumerate(found[:MAX_CANDIDATES], start=1):
        w_use = c["world"]
        overlay = _save_overlay(workdir, source_id, camera_version, img, c["hit"],
                                list(zip(px[c["keep"]], c["cam"].project(w_use[c["keep"]]))), name=f"cand-{k}")
        camd = c["cam"].to_contract()
        pose: dict[str, Any] = {"camera": camd, "cameraVersion": camera_version,
                                "controlPoints": [{"px": [float(v) for v in px[j]],
                                                   "world": [float(v) for v in w_use[j]]}
                                                  for j in c["keep"]]}
        if c["outline"] is not None:
            pose["outlineWithinPx"] = round(float(c["outline"]), 4)
        rot_tag = f" [rotated {c['rotDeg']}deg]" if c["rotDeg"] else ""
        options.append({"id": f"pose-v{camera_version}-{k}", "label": pose_label(camd) + rot_tag,
                        "evidence": [overlay], "pose": pose})
    return options


def _residual_mm(pose: dict) -> float:
    """The chosen camera's control-point error in millimetres at each point's distance (as fit_points)."""
    from .camera import camera_from_contract

    cam = camera_from_contract(pose["camera"])
    world = np.array([cp["world"] for cp in pose["controlPoints"]], dtype=np.float64)
    px = np.array([cp["px"] for cp in pose["controlPoints"]], dtype=np.float64)
    err = np.hypot(*(cam.project(world) - px).T)
    if not isinstance(cam, PerspectiveCamera):
        return round(float(np.mean(err)) / cam.px_per_m * 1000.0, 1)
    dist = np.linalg.norm(world - np.asarray(cam.position), axis=1)
    return round(float(np.mean(err * dist / cam.focal_px)) * 1000.0, 1)


def answer_align(workdir: str | Path, question_id: str, choice: str, *, now: str, words: str | None = None) -> dict:
    """The person picked a candidate pose: freeze it as the source's next camera (method control_points, the
    points the pose was fitted on), mark the question answered, and return the answer for that picture."""
    wd = Path(workdir)
    qpath = confined(survey_dir(wd), f"questions/{_check_id(question_id)}.json")
    if not qpath.exists():
        raise IntakeError(f"no question {question_id}")
    q = json.loads(qpath.read_text(encoding="utf-8"))
    if q.get("kind") != "align" or q.get("status", "open") != "open":
        raise IntakeError(f"question {question_id} is not an open align question")
    option = next((o for o in q.get("options", []) if o.get("id") == choice), None)
    if option is None or "pose" not in option:
        raise IntakeError(f"{choice!r} is not one of question {question_id}'s candidate poses")
    src = _source(wd, q["source"])
    pose = option["pose"]
    cams = _read(survey_dir(wd) / CAMERAS, "cameras")
    marker = f"({question_id}, {choice})"
    done = [c for c in cams["cameras"] if c["source"] == src["id"] and c.get("reason", "").endswith(marker)]
    if done:  # a retry after the question could not be closed: the camera is already frozen
        entry = done[-1]
    else:
        version = _next_version(cams, src["id"])
        # the evidence is frozen with the camera: candidate overlays are rewritten by the next failed fit
        frozen = f"sources/{_check_id(src['id'])}.fit-v{int(version)}.png"
        shutil.copyfile(confined(survey_dir(wd), option["evidence"][0]), confined(survey_dir(wd), frozen))
        entry = {
            "source": src["id"], "version": version, "camera": pose["camera"], "method": "control_points",
            "controlPoints": [{"px": cp["px"], "world": cp["world"], "by": "heimdal"} for cp in pose["controlPoints"]],
            "residualMm": _residual_mm(pose), "gate": "passed", "frozenAt": now,
            "reason": f"chosen by the person from {len(q.get('options', []))} candidate poses {marker}",
            "overlay": frozen,
        }
        # No agreement block: only the outline share was measured for the candidate, and the camera's agreement
        # needs all its shares. The answer reports the outline share the person saw.
        _record(wd, entry)
    q["version"] = "1.2"
    q["status"] = "answered"
    q["answer"] = {"choice": choice, "words": (words or f"picked: {option['label']}")[:2000], "at": now}
    _write(qpath, q)
    out = _result(src, entry)
    if "outlineWithinPx" in pose:
        out["outlineWithin2px"] = pose["outlineWithinPx"]
    return out


def traced_edge(trace_doc: dict, kinds: Iterable[str] = EDGE_KINDS) -> np.ndarray:
    """The points (N, 2) of a trace's stretches that lie on the body's outline, in the trace's pixels (the
    top-left pixel's centre at (0, 0))."""
    from .trace import read as read_trace

    tr = read_trace(trace_doc)
    pts = [p for part in tr["parts"] for st in part["stretches"] if st["kind"] in tuple(kinds) for p in st["points"]]
    return np.asarray(pts, dtype=np.float64).reshape(-1, 2)


def _sample(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Bilinear samples of a 2D array at points (x, y) where pixel (i, j)'s centre is (j, i)."""
    h, w = img.shape
    x = np.clip(pts[:, 0], 0, w - 1)
    y = np.clip(pts[:, 1], 0, h - 1)
    x0, y0 = np.minimum(np.floor(x).astype(int), w - 2), np.minimum(np.floor(y).astype(int), h - 2)
    fx, fy = x - x0, y - y0
    return ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1] +
            (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])


def _worst_direction(d: np.ndarray, normals: np.ndarray) -> tuple[float | None, list[dict]]:
    """The median distance per outline direction (normals binned by ``EDGE_BINS``, a bin of ``EDGE_MIN_POINTS``
    // 2 or more points counts), and the largest of them. A camera off sideways moves the model's vertical edges,
    not its horizontal ones; a median over the whole outline would hide it when most of the outline is horizontal."""
    ang = np.degrees(np.arctan2(normals[:, 1], normals[:, 0])) % 180.0
    width = 180.0 / EDGE_BINS
    b = ((ang + width / 2) // width).astype(int) % EDGE_BINS
    rows = []
    for k in range(EDGE_BINS):
        sel = b == k
        if sel.sum() >= max(1, EDGE_MIN_POINTS // 2):
            rows.append({"normalDeg": round(k * width, 1), "points": int(sel.sum()),
                         "medianPx": round(float(np.median(d[sel])), 2)})
    return (max(r["medianPx"] for r in rows) if rows else None), rows


def edge_distance(img: np.ndarray, frame, cam, *, edges: str = "snapped", trace_doc: dict | None = None) -> dict:
    """How far the photo's edge lies from the compiled model's own outline as the camera draws it (C5).

    ``snapped``: the photo's edge found along the silhouette of every element the camera sees, as one smooth path
    (``outline.measure``, the ``outline`` command, points 2 px apart); a point's distance is its offset. The smooth
    path may jump where the outline turns, so a side moved whole reads its move (a pan of 8 px reads 8.5 px;
    lite-step#257); along one straight edge it still leans about 1.5 px toward the model. ``traced``: the
    trace's outline points (``EDGE_KINDS``); a point's distance is to the nearest boundary between the model's pixels
    and the rest. Returns ``{edges, points, medianPx, p90Px, worstDirectionPx, directions}``; the gate reads ``worstDirectionPx``; ``points`` 0 when nothing was measured."""
    import cv2

    from . import outline

    hit = np.asarray(frame.hit, dtype=bool)
    if edges == "snapped":
        targets = sorted({int(e) for e in np.unique(frame.element) if e >= 0})
        found = outline.measure(img, frame.element, frame.depth, cam, targets)["points"] if targets else []
        d = np.abs(np.asarray([r["offset"] for r in found], dtype=np.float64))
        nrm = np.asarray([r["normal"] for r in found], dtype=np.float64).reshape(-1, 2)
    elif edges == "traced":
        if trace_doc is None:
            raise IntakeError("a traced edge gate needs the photo's trace")
        pts = traced_edge(trace_doc)
        if not hit.any() or len(pts) == 0:
            d, nrm = np.zeros(0), np.zeros((0, 2))
        else:
            u8 = hit.astype(np.uint8)
            # Distance to the nearest model pixel outside it, to the nearest other pixel inside: the boundary lies
            # half a pixel short of either. Its gradient is the outline's normal there.
            field = np.where(hit, cv2.distanceTransform(u8, cv2.DIST_L2, 5),
                             cv2.distanceTransform(1 - u8, cv2.DIST_L2, 5)).astype(np.float64)
            d = np.maximum(_sample(field, pts) - 0.5, 0.0)
            signed = np.where(hit, -field, field)
            gy, gx = np.gradient(signed)
            nrm = np.stack([_sample(gx, pts), _sample(gy, pts)], axis=1)
    else:
        raise IntakeError(f"edges must be snapped or traced, not {edges!r}")
    if len(d) == 0:
        return {"edges": edges, "points": 0, "medianPx": None, "p90Px": None, "worstDirectionPx": None,
                "directions": []}
    worst, rows = _worst_direction(d, nrm)
    return {"edges": edges, "points": len(d), "medianPx": round(float(np.median(d)), 2),
            "p90Px": round(float(np.percentile(d, 90)), 2), "worstDirectionPx": worst, "directions": rows}


def gate_camera(workdir: str | Path, source_id: str, camd: dict, scene, *, method: str, now: str, reason: str,
                model_version: int | None = None, seed: dict | None = None, edges: str = "mask",
                trace_doc: dict | None = None) -> dict:
    """Freeze a camera that came with no control points (survey 1.8): the person's, set in Datum (`person`), or
    one Heimdal's own script solved (`registration`, from `seed`), through the same gate as any other camera.

    The gate is the picture's. ``edges="mask"`` (the default, the app's): a photo (it has sky) passes on its outline
    on the model's (`OUTLINE_GATE`) and the model not in clear sky; any other picture on the model's pixels on its
    structure (`VIEWER_GATE`). ``edges="snapped"`` or ``"traced"`` (C5, Heimdal's): the photo's edge, found along
    the compiled model's outline or traced (``trace_doc``), lies within `EDGE_GATE_PX` of that outline at the
    median (``edge_distance``), and a photo's model is not in clear sky; the structure mask is recorded, not
    gated on. The camera is recorded passed or failed, with the gate it missed in `reason`; returns the camera
    entry."""
    from .camera import camera_from_contract
    from .ink import sky_mask
    from .overlay import agreement, outline_agreement

    if edges not in EDGE_MODES:
        raise IntakeError(f"edges must be one of {EDGE_MODES}, not {edges!r}")
    if method not in ("person", "registration"):
        raise IntakeError(f"gate_camera freezes a person's or a solved camera, not {method!r}")
    if method == "registration" and (seed is None or model_version is None):
        raise IntakeError("a solved camera (registration) needs the camera it started from (seed) and the model version")
    wd = Path(workdir)
    src = _source(wd, source_id)
    if src["kind"] == "text" or src.get("illustrative"):
        raise IntakeError(f"{source_id} is not a picture to fit")
    img = _read_image(confined(survey_dir(wd), src["file"]))
    h, w = img.shape[:2]
    if int(camd.get("imageW", -1)) != w or int(camd.get("imageH", -1)) != h:
        raise IntakeError(f"{source_id}: the camera is {camd.get('imageW')}x{camd.get('imageH')}, the picture {w}x{h}")
    cam = camera_from_contract(camd)
    frame = look(scene, cam, label=source_id)
    hit = frame.hit
    structure = structure_mask(img)
    a = agreement(structure, hit, tol_px=TOL_PX)
    agree = {"tolPx": TOL_PX, "modelWithinPx": round(a.model_within_px, 4), "sourceWithinPx": round(a.source_within_px, 4),
             "outlineWithinPx": round(outline_agreement(structure, hit, TOL_PX), 4)}
    sky_info = None
    edge = None
    missed: list[str] = []
    if not hit.any():
        missed.append("the camera sees none of the model")
    else:
        if edges != "mask":
            edge = edge_distance(img, frame, cam, edges=edges, trace_doc=trace_doc)
            edge["tolPx"] = EDGE_GATE_PX
            if edge["points"] < EDGE_MIN_POINTS:
                missed.append(f"the photo's edge was {edges} at {edge['points']} points of the model's outline, under "
                              f"the {EDGE_MIN_POINTS} the edge gate needs")
            elif edge["worstDirectionPx"] is None or edge["worstDirectionPx"] > EDGE_GATE_PX:
                worst = "no direction" if edge["worstDirectionPx"] is None else f"{edge['worstDirectionPx']:.1f} px"
                missed.append(f"the photo's {edges} edge lies {worst} from the model's outline at the median in its "
                              f"worst direction, over the {EDGE_GATE_PX:.1f} px gate")
        elif agree["outlineWithinPx"] < OUTLINE_GATE:
            missed.append(f"{agree['outlineWithinPx']:.0%} of the picture's outline lies on the model's, under the "
                          f"{OUTLINE_GATE:.0%} gate")
        if sky_mask(img).mean() >= SKY_SHARE:
            in_sky, apex_gap = sky_overlap(img, hit)
            sky_info = {"modelInSky": round(in_sky, 4), "apexGapPx": round(apex_gap, 1)}
            if in_sky > MODEL_IN_SKY_GATE or apex_gap > APEX_SKY_GAP_PX:
                missed.append(f"{in_sky:.0%} of the model lands in clear sky (apex gap {apex_gap:.0f} px)")
        elif edges == "mask" and agree["modelWithinPx"] < VIEWER_GATE:
            missed.append(f"{agree['modelWithinPx']:.0%} of the model's pixels lie on the picture's structure, under "
                          f"the {VIEWER_GATE:.0%} gate")
    passed = not missed
    cams = _read(survey_dir(wd) / CAMERAS, "cameras")
    version = _next_version(cams, source_id)
    said = reason if passed else f"{'; '.join(missed)}. {reason}"
    entry: dict[str, Any] = {
        "source": source_id, "version": version, "camera": camd, "method": method, "residualMm": 0.0,
        "gate": "passed" if passed else "failed", "frozenAt": now, "reason": said[:500],
        "overlay": _save_overlay(wd, source_id, version, img, hit), "agreement": agree,
    }
    if sky_info is not None:
        entry["skyOverlap"] = sky_info
    if edge is not None:
        entry["edgeGate"] = edge
    if method == "registration":
        entry["modelVersion"] = int(model_version)
        entry["seed"] = seed
    _record(wd, entry)
    return entry


def answer_camera(workdir: str | Path, question_id: str, scene, *, now: str) -> dict:
    """The person set the camera in Datum (survey-question 1.6, `answer.camera`, `cameraFrom: "datum"`): freeze it
    as the source's next camera (method `person`) through the gate. A camera that fails is kept as failed, and the
    person is asked again, told why. Run again on the same answer, it reports the camera already frozen."""
    wd = Path(workdir)
    qpath = confined(survey_dir(wd), f"questions/{_check_id(question_id)}.json")
    if not qpath.exists():
        raise IntakeError(f"no question {question_id}")
    q = json.loads(qpath.read_text(encoding="utf-8"))
    ans = q.get("answer") or {}
    if q.get("kind") != "align" or not isinstance(ans.get("camera"), dict) or ans.get("cameraFrom") != "datum":
        raise IntakeError(f"question {question_id} has no camera set in Datum to freeze (answer.camera, cameraFrom datum)")
    src = _source(wd, q["source"])
    marker = f"({question_id}, datum {ans.get('at', '')})"
    cams = _read(survey_dir(wd) / CAMERAS, "cameras")
    done = [c for c in cams["cameras"] if c["source"] == src["id"] and c.get("reason", "").endswith(marker)]
    if done:
        entry = done[-1]
    else:
        words = " ".join(str(ans.get("words", "")).split())[:300]
        entry = gate_camera(wd, src["id"], ans["camera"], scene, method="person", now=now,
                            reason=f"set by the person in Datum: \"{words}\" {marker}")
        if entry["gate"] != "passed":
            cut = entry["reason"].rfind(". set by the person")
            why = entry["reason"][:cut] if cut > 0 else entry["reason"]
            ask_align(wd, src["id"], now=now, topic=q.get("bcfTopic"),
                      question=(f"The camera you set in Datum does not line the model up with this picture yet: {why}. "
                                "Could you try again, or click points on the picture and the model?"))
    out = _result(src, entry)
    out["question"] = question_id
    out["outlineWithin2px"] = entry["agreement"]["outlineWithinPx"]
    return out


def _latest_passed_camera_version(survey: Path, source_id: str) -> int:
    cams = _read(survey / CAMERAS, "cameras")["cameras"]
    passed = [int(c["version"]) for c in cams if c["source"] == source_id and c.get("gate") == "passed"]
    return max(passed) if passed else 1


def add_partials(workdir: str | Path, source_id: str, parts: list[dict], *, camera_version: int | None = None) -> list[dict]:
    """One shot per detail of a picture: `[{"name", "box": [x0, y0, x1, y1], "purpose"}]`. The shot is the crop
    (a perspective camera follows it: `PerspectiveCamera.crop`); ids are `{source}-{name}`; a partial with the
    same id is replaced. Defaults to the latest `gate == "passed"` camera version for `source_id`."""
    s = survey_dir(workdir)
    src = _source(Path(workdir), source_id)
    ver = int(camera_version) if camera_version is not None else _latest_passed_camera_version(s, src["id"])
    table = _read(s / "shots.json", "shots")
    new = []
    for p in parts:
        sid = _check_id(f"{src['id']}-{p['name']}"[:64])
        x0, y0, x1, y1 = (int(v) for v in p["box"])
        if not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise IntakeError(f"partial {sid}: box {p['box']} is empty or negative")
        new.append({"id": sid, "source": src["id"], "cameraVersion": ver, "cropPx": [x0, y0, x1, y1],
                    "purpose": str(p.get("purpose") or p["name"])[:300]})
    ids = {n["id"] for n in new}
    table["version"] = VERSION
    table["shots"] = [t for t in table["shots"] if t["id"] not in ids] + new
    _write(s / "shots.json", table)
    return new


def write_photo_ink(workdir: str | Path, source_id: str) -> str:
    """ink/{source}.png for a photo: structure (1), openings (5: sky seen through the structure), nothing
    else; the source's `excludePx` boxes are left out. Returns the path inside survey/."""
    import cv2

    from .ink import photo_ink, sky_mask

    wd = Path(workdir)
    src = _source(wd, source_id)
    img = _read_image(confined(survey_dir(wd), src["file"]))
    ink = photo_ink(img, sky_mask(img), exclude_px=src.get("excludePx"))
    rel = f"ink/{_check_id(source_id)}.png"
    out = confined(survey_dir(wd), rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), ink):
        raise IntakeError(f"could not write {rel}")
    return rel


def ask_align(workdir: str | Path, source_id: str, *, now: str, question: str | None = None,
              points: int = 4, topic: str | None = None, options: list[dict] | None = None) -> dict:
    """An `align` question for a picture that could not be fitted: the person clicks `points` points on the
    picture and the same points on the model (contract survey-question)."""
    q = {"version": "1.0", "id": f"q-align-{_check_id(source_id)}"[:64], "kind": "align", "blocking": False, "askedAt": now,
         "question": question or (f"I could not line the model up with this picture. Please click {points} points "
                                  "on it, then the same points on the model."),
         "source": source_id, "points": points}
    if options:  # contract survey-question 1.2: candidate poses to pick from
        q.update(version="1.2", status="open", options=options)
    if topic:
        q["bcfTopic"] = topic
    _write(confined(survey_dir(workdir), f"questions/{q['id']}.json"), q)
    return q


def no_fit(workdir: str | Path, source_id: str) -> dict:
    """The answer for a source that is not fitted: text, or an illustrative picture."""
    src = _source(Path(workdir), source_id)
    fit = "illustrative" if src.get("illustrative") else "not_a_picture"
    return {"id": src["id"], "sha256": src["sha256"], "fit": fit}


# --- the index -----------------------------------------------------------------------------------------


def write_index(workdir: str | Path, *, now: str) -> dict:
    """survey/index.json: every file of Heimdal's (not an old rounds/ folder), with its size and
    hash. Write it last, after the files are kept."""
    s = survey_dir(workdir)
    files = []
    for rel, p in sorted((q.relative_to(s).as_posix(), q) for q in s.rglob("*")):
        if not p.is_file() or rel == "index.json" or rel.startswith("rounds/") or rel.endswith(".tmp"):
            continue
        files.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_of(p)})
    idx = {"version": VERSION, "at": now, "files": files}
    _write(s / "index.json", idx)
    return idx


__all__ = ["FAR_POSE_DIAGONALS", "FAR_POSE_FLOOR_M", "NO_PLAUSIBLE_POSE", "IntakeError", "add_partials",
           "answer_align", "answer_camera", "gate_camera", "candidate_poses", "check_face_rotations", "distance_to_box", "far_pose_margin",
           "pose_label", "pose_warnings", "scene_box", "sky_overlap", "add_source", "ask_align", "camera_from_bcfv", "camera_to_bcf",
           "check_points", "fit_points", "fit_viewer", "no_fit", "structure_mask", "survey_dir", "write_index",
           "write_photo_ink"]
