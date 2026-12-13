"""The rubber ducky flow: an agent's visual and spatial reasoning, written as frames a person can step through.

Each step of a workflow (a camera aligned, a photo traced, a difference measured, a site located) becomes one
frame: the evidence the step used (a photo, a drawing, a point cloud) shown with the model through the camera
the step used, and the agent's notes pinned to the pixels and places it reasoned about. The frames are a
presentation of the project (``project/presentations/<name>.json``) that Ginnung Datum plays, so the person
and the agent look at the same thing and the person can redirect a step where it went wrong. The frames shown
as slides are called duckies.

    deck = Deck(repo, title="Empire State Building: how the model was fitted")
    photos = deck.layer("survey-photos", "The survey's photos")
    photos.frame("v19", "survey/sources/v19.jpg", camera)             # a survey camera, perspective or ortho
    deck.frame("v19-control-points", "Seven points tie the photo to the model",
               about="Each circle is a pixel Heimdal named; the label is the model point it stands for.",
               through=photos["v19"], opacity=1.0,
               notes=[note("NE corner of the 86th floor", px=(559, 605)), circle(px=(559, 605))])
    deck.write()

What it writes is checked by Datum when the project opens (contract ``repo-files``: views 1.4, presentations;
contract ``layers`` 1.6: ``frames`` 1.1, so a drawing with an orthographic camera stands at true size).
Coordinates are the survey's: IFC world metres, Z up. ``origin_offset`` is the model's (``project.open`` says
it); views and world notes are written less it, as Datum's view frame is.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
#: How far before the IFC origin's plane an orthographic view of a drawing stands (Datum's own distance).
DRAWING_EYE_M = 2000.0
#: A frame's picture, on its long side (frames 1.1 allows 4096; this keeps a deck's textures small).
PICTURE_PX = 1600
IDENTITY = {"scale": 1.0, "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "translation": [0, 0, 0], "to": "ifc", "units": "m"}


class DuckError(Exception):
    pass


def _name(value: str, what: str) -> str:
    if not NAME.fullmatch(value):
        raise DuckError(f"{what} {value!r}: a-z, 0-9 and -, at most 63 long")
    return value


def _unit(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(float(c) ** 2 for c in v))
    if n < 1e-12:
        raise DuckError("a direction must not be zero")
    return [float(c) / n for c in v]


def _cross(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _xyz(v: Sequence[float]) -> dict:
    return {"x": round(float(v[0]), 6), "y": round(float(v[1]), 6), "z": round(float(v[2]), 6)}


# --- notes -----------------------------------------------------------------------------------------------------

def _anchor(px=None, world=None, ref=None, point=None, screen=None) -> dict:
    given = [k for k, v in (("px", px), ("world", world), ("ref", ref), ("screen", screen)) if v is not None]
    if len(given) != 1:
        raise DuckError(f"a note stands at one of px, world, ref or screen; got {given or 'none'}")
    if px is not None:
        return {"px": [float(px[0]), float(px[1])]}          # the frame is filled in by Deck.frame
    if world is not None:
        return {"world": [float(c) for c in world]}           # less the origin offset, by Deck.frame
    if screen is not None:
        return {"screen": [float(screen[0]), float(screen[1])]}
    return {"ref": ref, **({"point": point} if point else {})}


def note(text: str, *, px=None, world=None, ref=None, point=None, screen=None, tone: str = "neutral") -> dict:
    """Words at a pixel of the frame's picture (``px``), a place of the model (``world``, ``ref``) or of the
    screen (``screen``, fractions from the top left)."""
    if not text or len(text) > 200:
        raise DuckError("a note is 1 to 200 characters")
    return {"kind": "callout", "at": _anchor(px, world, ref, point, screen), "text": text, "tone": tone}


def circle(*, px=None, world=None, ref=None, point=None, screen=None, tone: str = "neutral") -> dict:
    """A ring around a pixel, a place or a point of the screen: this is the thing meant."""
    return {"kind": "circle", "at": _anchor(px, world, ref, point, screen), "tone": tone}


def line(a: dict, b: dict, *, tone: str = "neutral") -> dict:
    """A line between two places, each ``at(px=…)``, ``at(world=…)`` or ``at(ref=…)``: an edge traced, a horizon."""
    return {"kind": "line", "from": a, "to": b, "tone": tone}


def at(*, px=None, world=None, ref=None, point=None, screen=None) -> dict:
    return _anchor(px, world, ref, point, screen)


def dimension(a: Sequence[float], b: Sequence[float], label: str = "{m} m", *, tone: str = "neutral") -> dict:
    """A measured length between two places of the model (never of a picture)."""
    return {"kind": "dimension", "from": _anchor(world=a), "to": _anchor(world=b), "label": label, "tone": tone}


def polyline(points: Iterable[Sequence[float]], *, tone: str = "neutral", closed: bool = False, every: int = 1) -> list[dict]:
    """An outline traced in the picture, as lines between its pixels (every ``every``-th point is kept)."""
    pts = [p for i, p in enumerate(points) if i % max(1, every) == 0]
    if closed and pts:
        pts.append(pts[0])
    return [line(at(px=pts[i]), at(px=pts[i + 1]), tone=tone) for i in range(len(pts) - 1)]


def labels(items: Sequence[tuple], *, x: float = 0.72, top: float = 0.08, bottom: float = 0.92, ring: bool = True) -> list[dict]:
    """Notes that would lie on top of each other where they point, set in a column instead: each ``(text, place)``
    or ``(text, place, tone)`` gets its words at ``x`` of the screen, one under the other in the order given, a
    ring at its place and a line between the two. ``place`` is ``at(px=…)``, ``at(world=…)`` or ``at(ref=…)``."""
    out: list[dict] = []
    n = len(items)
    for i, item in enumerate(items):
        text, place = item[0], item[1]
        tone = item[2] if len(item) > 2 else "neutral"
        y = (top + bottom) / 2 if n == 1 else top + (bottom - top) * i / (n - 1)
        if ring:
            out.append({"kind": "circle", "at": place, "tone": tone})
        out.append(line(place, at(screen=(max(0.0, x - 0.004), y)), tone=tone))
        out.append(note(text, screen=(x, y), tone=tone))
    return out


def column_x(camera: dict, frame_aspect: float = 16 / 9) -> float:
    """Where a column of labels stands beside a picture that is looked through: just right of the picture when
    the screen has room there, else over its right side."""
    edge = 0.5 + (float(camera["imageW"]) / float(camera["imageH"])) / frame_aspect / 2
    return round(edge + 0.012, 4) if edge <= 0.74 else 0.76


# --- measured evidence, drawn in 3D (native-control 0.47) -------------------------------------------------------
#
# A measured mark is a place of the world, never a pixel of a picture (after the L4 factor test, 2026-12-12:
# marks on pixels the agent chose said "about 1 px" while the model sat 10 to 15 px inside the photo's outline).
# Datum draws the model's outline itself (``outline``), a photo's outline lifted onto the model is a ``trace``, a
# measured point is ``circle(world=…)``. Only words and figures stand on the screen, with leaders to the places
# (``labels``).

def outline(refs: Sequence[str], *, tone: str = "result", width_px: float = 2.0, text: Optional[str] = None) -> dict:
    """The compiled model's own outline of these elements, drawn by Datum through the camera that looks: what the
    photo's edge is judged against. ``refs`` name elements (their names or GlobalIds)."""
    refs = [str(r) for r in refs]
    if not refs or len(refs) > 200 or len(set(refs)) != len(refs):
        raise DuckError("an outline names 1 to 200 different elements")
    if not 0.5 <= float(width_px) <= 32:
        raise DuckError("an outline is 0.5 to 32 px wide")
    out: dict[str, Any] = {"kind": "outline", "refs": refs, "tone": tone}
    if not math.isclose(float(width_px), 2.0):
        out["widthPx"] = float(width_px)
    if text:
        out["text"] = text
    return out


def trace(points: Iterable[Sequence[float]], *, values: Optional[Sequence[float]] = None,
          range: Sequence[float] = (1.0, 3.0), unit: str = "px", closed: bool = False, tone: str = "neutral",
          width_px: float = 2.0, text: Optional[str] = None) -> dict:
    """A measured outline as places of the world (IFC metres): a photo's edge lifted onto the model, each edge
    pixel's ray where it meets the model or the fitted surface. ``values`` (one per point, in ``unit``: how far the
    photo's edge lies from the model's) colour it: the tone at ``range[0]`` or below, ``warning`` from ``range[1]``.
    Where the model stands in front of it Datum draws it dashed."""
    pts = [[float(c) for c in p] for p in points]
    if not 2 <= len(pts) <= 20000 or any(len(p) != 3 for p in pts):
        raise DuckError(f"a trace is 2 to 20000 places [x, y, z]; got {len(pts)}")
    if not 0.5 <= float(width_px) <= 32:
        raise DuckError("a trace is 0.5 to 32 px wide")
    out: dict[str, Any] = {"kind": "trace", "points": pts, "tone": tone}
    if closed:
        out["closed"] = True
    if values is not None:
        vals = [float(v) for v in values]
        if len(vals) != len(pts):
            raise DuckError(f"a trace's values are one per point: {len(vals)} for {len(pts)} points")
        lo, hi = float(range[0]), float(range[1])
        if not hi > lo:
            raise DuckError("a trace's range is [lo, hi] with hi above lo")
        if unit not in ("px", "m"):
            raise DuckError("a trace's unit is px or m")
        out.update({"values": [round(v, 4) for v in vals], "range": [lo, hi], "unit": unit})
    if not math.isclose(float(width_px), 2.0):
        out["widthPx"] = float(width_px)
    if text:
        out["text"] = text
    return out


def path(points: Iterable[Sequence[float]], *, tone: str = "neutral") -> list[dict]:
    """A route through places of the model (a flight, a walk), as lines between them."""
    pts = [list(p) for p in points]
    return [line(at(world=pts[i]), at(world=pts[i + 1]), tone=tone) for i in range(len(pts) - 1)]


# --- layers ----------------------------------------------------------------------------------------------------

class FrameRef:
    """One frame of a layer: what ``Deck.frame(through=…)`` and px notes point at."""

    def __init__(self, layer: "Layer", frame_id: str, camera: dict):
        self.layer, self.id, self.camera = layer, frame_id, camera


class Layer:
    """A layer of pictures (photos through their cameras, drawings at true size), written as
    ``project/layers/<id>/`` with ``layer.json``, one ``frames-<n>.json`` per picture and the pictures."""

    def __init__(self, deck: "Deck", layer_id: str, title: str, kind: str, tool: str):
        self.deck, self.id, self.title, self.kind, self.tool = deck, _name(layer_id, "layer"), title, kind, tool
        self.items: list[dict] = []
        self.inputs: list[dict] = []
        self._refs: dict[str, FrameRef] = {}
        self.dir = deck.repo / deck.folder / "layers" / self.id

    def __getitem__(self, frame_id: str) -> FrameRef:
        if frame_id not in self._refs:
            raise DuckError(f"layer {self.id!r} has no frame {frame_id!r}")
        return self._refs[frame_id]

    def __contains__(self, frame_id: str) -> bool:
        return frame_id in self._refs

    def frame(self, frame_id: str, picture: Any, camera: dict, *, source: Optional[str] = None) -> FrameRef:
        """Add a picture with the survey camera it was registered with (``kind`` ``perspective`` or ``ortho``,
        IFC coordinates). The picture is a file, or a PIL image a step made (a mask drawn over its photo). It is
        copied in, made at most ``PICTURE_PX`` on its long side; one with transparency stays a PNG."""
        import io
        from PIL import Image

        if frame_id in self._refs:
            raise DuckError(f"layer {self.id!r} already has a frame {frame_id!r}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,119}", frame_id):
            raise DuckError(f"frame id {frame_id!r}: letters, digits, . _ -")
        if isinstance(picture, Image.Image):
            buf = io.BytesIO()
            picture.save(buf, "PNG")
            return self._add(frame_id, buf.getvalue(), f"{frame_id}.png", camera, source)
        path = _picture_path(Path(picture), self.deck.evidence_root, frame_id)
        return self._add(frame_id, path.read_bytes(), path.name, camera, source)

    def _add(self, frame_id: str, raw: bytes, name: str, camera: dict, source: Optional[str]) -> FrameRef:
        import io
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            alpha = im.mode in ("RGBA", "LA", "P") and "A" in im.convert("RGBA").getbands() and \
                im.convert("RGBA").getextrema()[3][0] < 255
            im = im.convert("RGBA" if alpha else "RGB")
            if max(im.size) > PICTURE_PX:
                s = PICTURE_PX / max(im.size)
                im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
            rel = f"frames/{frame_id}.{'png' if alpha else 'jpg'}"
            (self.dir / "frames").mkdir(parents=True, exist_ok=True)
            im.save(self.dir / rel, **({} if alpha else {"quality": 88}))
            w, h = im.size
        cam = survey_camera(camera)
        self.items.append({"id": frame_id, "image": rel, "w": w, "h": h,
                           "sha256": hashlib.sha256((self.dir / rel).read_bytes()).hexdigest(),
                           **({"source": source} if source else {}), "camera": cam})
        self.inputs.append({"name": name, "sha256": hashlib.sha256(raw).hexdigest()})
        self._refs[frame_id] = FrameRef(self, frame_id, cam)
        return self._refs[frame_id]

    def write(self) -> None:
        """``layer.json`` with one ``frames`` item per picture. Datum shows a whole item when a step looks through
        one of its frames; with every picture in one item the other cameras' frusta were drawn across the photo
        (L1, L3, 2026-12-13). Files a rewrite no longer names are removed."""
        if not self.items:
            raise DuckError(f"layer {self.id!r} has no frames")
        items, keep = [], {"layer.json"}
        for n, frame in enumerate(self.items, 1):
            drawing = frame["camera"]["kind"] == "ortho" or max(frame["w"], frame["h"]) > 1024
            _write_json(self.dir / f"frames-{n}.json", {"frames": "1.1" if drawing else "1.0", "items": [frame]})
            items.append({"id": f"f{n}", "kind": "frames", "file": f"frames-{n}.json"})
            keep |= {f"frames-{n}.json", frame["image"]}
        for old in sorted(self.dir.rglob("*")):
            rel = old.relative_to(self.dir).as_posix()
            if old.is_file() and rel not in keep and (rel.startswith("frames/") or re.fullmatch(r"frames(-\d+)?\.json", rel)):
                old.unlink()
        _write_json(self.dir / "layer.json", {
            "layers": "1.5", "id": self.id, "title": self.title,
            "source": {"kind": self.kind, "tool": self.tool, "by": self.deck.by, "created": self.deck.now, "inputs": self.inputs},
            "transform": IDENTITY,
            "alignment": {"method": "identity", "gate": {"passed": True, "rmsMm": 0, "limitMm": 100}, "points": []},
            "modelCommit": None, "items": items})


def survey_camera(camera: dict) -> dict:
    """A survey camera as a frame carries it: only the keys of its kind."""
    kind = camera.get("kind")
    if kind == "perspective":
        keep = ("kind", "viewPoint", "direction", "upVector", "fieldOfView", "imageW", "imageH")
    elif kind == "ortho":
        keep = ("kind", "direction", "up", "pxPerM", "k", "axPx", "cPx", "imageW", "imageH", "depthRangeM")
    else:
        raise DuckError(f"a frame's camera is perspective or ortho, not {kind!r}")
    optional = ("depthRangeM", "principalPointPx", "distortion")
    if kind == "perspective":
        keep += ("principalPointPx", "distortion")      # the calibration, when the survey has it
    missing = [k for k in keep if k not in camera and k not in optional]
    if missing:
        raise DuckError(f"the {kind} camera lacks {', '.join(missing)}")
    return {k: camera[k] for k in keep if k in camera}


def graph_camera(R, c, K, size: Sequence[int]) -> dict:
    """A factor graph camera (``R`` camera to project with OpenCV axes, centre ``c``, intrinsics ``K``, picture
    ``size = (w, h)``) as the survey camera a frame carries. A video frame's camera on the site is one of these.

    ``R`` is ``R_project_cam`` (a ``camera_pose`` node's R: its columns are the camera's x, y, z axes in the project
    frame), the transpose of a world-to-camera rotation such as a result.json's. ``K`` counts pixels as the factor
    graph does (the top-left pixel's centre at (0, 0)); a survey camera's principal point puts that centre at
    (0.5, 0.5), so half a pixel is added."""
    w, h = int(size[0]), int(size[1])
    fx, fy = float(K[0][0]), float(K[1][1])
    if abs(fx - fy) > 0.02 * fy:
        raise DuckError(f"the camera's pixels are not square (fx {fx:.1f}, fy {fy:.1f}): resize the picture first")
    return {"kind": "perspective", "viewPoint": [float(v) for v in c],
            "direction": [float(R[i][2]) for i in range(3)], "upVector": [-float(R[i][1]) for i in range(3)],
            "fieldOfView": math.degrees(2 * math.atan(h / 2 / fy)), "imageW": w, "imageH": h,
            "principalPointPx": [float(K[0][2]) + 0.5, float(K[1][2]) + 0.5]}


def view_camera(camera: dict, origin_offset: Sequence[float] = (0, 0, 0)) -> dict:
    """The view (a BCF camera, in Datum's view frame) that looks through a survey camera."""
    if camera["kind"] == "perspective":
        eye = [float(camera["viewPoint"][i]) - float(origin_offset[i]) for i in range(3)]
        return {"perspective_camera": {"camera_view_point": _xyz(eye), "camera_direction": _xyz(_unit(camera["direction"])),
                                       "camera_up_vector": _xyz(_unit(camera["upVector"])),
                                       "field_of_view": float(camera["fieldOfView"])}}
    d = _unit(camera["direction"])
    up = _unit([camera["up"][i] - d[i] * sum(camera["up"][j] * d[j] for j in range(3)) for i in range(3)])
    right = _cross(d, up)
    sx, sy = float(camera["k"]) * float(camera["pxPerM"]), float(camera["pxPerM"])
    u = (-float(camera["axPx"]) + float(camera["imageW"]) / 2) / sx
    v = (float(camera["cPx"]) - float(camera["imageH"]) / 2) / sy
    eye = [right[i] * u + up[i] * v - d[i] * DRAWING_EYE_M - float(origin_offset[i]) for i in range(3)]
    return {"orthogonal_camera": {"camera_view_point": _xyz(eye), "camera_direction": _xyz(d), "camera_up_vector": _xyz(up),
                                  "view_to_world_scale": round(float(camera["imageH"]) / sy, 6)}}


def look_at(eye: Sequence[float], target: Sequence[float], *, fov: float = 45.0,
            origin_offset: Sequence[float] = (0, 0, 0)) -> dict:
    """A free view: standing at ``eye`` looking at ``target`` (IFC coordinates), upright."""
    d = _unit([target[i] - eye[i] for i in range(3)])
    side = _cross(d, [0, 0, 1])
    up = [0.0, 1.0, 0.0] if math.sqrt(sum(c * c for c in side)) < 1e-9 else _unit(_cross(_unit(side), d))
    return {"perspective_camera": {"camera_view_point": _xyz([eye[i] - origin_offset[i] for i in range(3)]),
                                   "camera_direction": _xyz(d), "camera_up_vector": _xyz(up), "field_of_view": float(fov)}}


# --- the deck --------------------------------------------------------------------------------------------------

class Deck:
    """The frames of one workflow, written into a project repository as views and a presentation."""

    def __init__(self, repo: str | Path, *, name: str = "main", title: str, evidence_root: str | Path | None = None,
                 origin_offset: Sequence[float] = (0, 0, 0), by: str = "heimdal", now: Optional[str] = None,
                 prefix: str = ""):
        self.repo = Path(repo).resolve()
        self.folder = "project" if (self.repo / "project").is_dir() or not (self.repo / "model").is_dir() else "model"
        self.name, self.title = _name(name, "presentation"), title
        self.evidence_root = Path(evidence_root).resolve() if evidence_root else self.repo
        self.origin_offset = [float(c) for c in origin_offset]
        self.by, self.prefix = by, prefix
        if now is None:
            import datetime
            now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.now = now
        self.layers: dict[str, Layer] = {}
        self.slides: list[dict] = []
        self.views: dict[str, dict] = {}
        self.subject_refs: list[str] = []
        self.adopted: set[str] = set()

    def layer(self, layer_id: str, title: str, *, kind: str = "photos", tool: str = "lite-step duck") -> Layer:
        if layer_id in self.layers:
            raise DuckError(f"layer {layer_id!r} is already in the deck")
        self.layers[layer_id] = Layer(self, layer_id, title, kind, tool)
        return self.layers[layer_id]

    def frame(self, frame_id: str, title: str, *, about: str = "", through: Optional[FrameRef] = None, opacity: float = 0.6,
              camera: Optional[dict] = None, show: Optional[dict] = None, notes: Sequence[dict | list] = (),
              style: Optional[str] = None, ghost: Optional[dict] = None, hide_model: bool = False,
              color: Optional[dict] = None, fly_ms: Optional[int] = None, font: Optional[str] = None) -> str:
        """One step, as a view and a slide.

        ``through``: the picture the step looked at, shown over the model at ``opacity`` (1 shows the picture
        alone, 0 the model alone through the picture's camera). ``camera``: a view of its own (``look_at``),
        else the picture's camera. ``show``: other layers to show (``{"site-cloud": {"pointSizePx": 3}}``).
        ``notes``: what the agent saw or concluded, pinned where it is. ``hide_model``: the evidence alone.
        """
        view_id = _name(self.prefix + frame_id, "frame")
        if view_id in self.views:
            raise DuckError(f"frame {view_id!r} is already in the deck")
        if not title or len(title) > 120:
            raise DuckError(f"frame {view_id!r}: a title is 1 to 120 characters")
        if len(about) > 400:
            raise DuckError(f"frame {view_id!r}: about is at most 400 characters ({len(about)})")
        if camera is None:
            if through is None:
                raise DuckError(f"frame {view_id!r}: give a camera or a picture to look through")
            camera = view_camera(through.camera, self.origin_offset)
        view: dict[str, Any] = {"title": title, **({"about": about} if about else {}), **camera}
        g: dict[str, Any] = {"layers": dict(show or {}),
                             "lookThrough": {"layer": through.layer.id, "frame": through.id, "imageOpacity": float(opacity)} if through else None}
        flat = _flat(notes)
        if (self.subject_refs and through is not None and not hide_model and float(opacity) < 1.0
                and not any(n.get("kind") == "outline" for n in flat)):
            # the model over a picture: its own outline in a contrasting tone, so a pale model reads on a pale photo
            flat = [outline(self.subject_refs, tone="result", width_px=3.0), *flat]
        overlays = []
        for n in flat:
            ov = json.loads(json.dumps(n))
            for key in ("at", "from", "to"):
                a = ov.get(key)
                if a is None:
                    continue
                if "px" in a:
                    if through is None:
                        raise DuckError(f"frame {view_id!r}: a px note needs a picture (through=…)")
                    w, h = float(through.camera["imageW"]), float(through.camera["imageH"])
                    if not (0 <= a["px"][0] <= w and 0 <= a["px"][1] <= h):
                        raise DuckError(f"frame {view_id!r}: pixel {a['px']} is outside the {w:.0f} x {h:.0f} picture")
                    ov[key] = {"layer": through.layer.id, "frame": through.id, "px": a["px"]}
                elif "world" in a:
                    ov[key] = {"world": [round(a["world"][i] - self.origin_offset[i], 6) for i in range(3)]}
            if ov.get("kind") == "trace":
                ov["points"] = [[round(p[i] - self.origin_offset[i], 6) for i in range(3)] for p in ov["points"]]
            if ov.get("tone") == "neutral":
                ov.pop("tone")
            overlays.append({"id": f"n{len(overlays) + 1}", **ov})
        if len(overlays) > 200:
            raise DuckError(f"frame {view_id!r}: {len(overlays)} notes; a view holds at most 200")
        g["overlays"] = overlays
        if style:
            g["style"] = style
        if font:
            g["fonts"] = {"text": font}
        if ghost:
            g["ghost"] = ghost
        if color:
            g["colorBy"] = color
        view["ginnung"] = g
        if hide_model:
            view["components"] = {"visibility": {"default_visibility": False, "exceptions": []}}
        self.views[view_id] = view
        self.slides.append({"view": view_id, **({"transitionMs": int(fly_ms)} if fly_ms is not None else {})})
        return view_id

    def subject(self, refs: Sequence[str]) -> None:
        """Name the model's elements the deck is about (names or GlobalIds). From then on every step that shows
        the model over a picture draws their outline in the result tone, unless the step brings an outline of its
        own. A pale model over a pale photo is otherwise not to be seen."""
        refs = [str(r) for r in refs]
        outline(refs)                                   # the same limits
        self.subject_refs = refs

    def run_frames(self, layer: Layer, frames: Sequence[dict], *, title: str = "{id}", about: str = "",
                   opacity: float = 0.55, notes: Sequence[dict | list] = ()) -> list[str]:
        """One step per video frame, the model shown through that frame's camera on the site.

        ``frames``: ``[{"id", "picture": file, "R", "c", "K", "size": (w, h)}]``, the cameras as the factor graph
        solved them (``tools.factorgraph.runs``; choose the frames with ``runs.pick_frames``, by new direction).
        ``title`` and ``about`` may hold ``{id}``. Returns the frames' ids."""
        out = []
        for fr in frames:
            ref = layer.frame(str(fr["id"]), fr["picture"], graph_camera(fr["R"], fr["c"], fr["K"], fr["size"]),
                              source=str(fr.get("source") or fr["picture"]))
            out.append(self.frame(f"{layer.id}-{fr['id']}", title.format(id=fr["id"]), about=about.format(id=fr["id"]),
                                  through=ref, opacity=opacity, notes=notes))
        return out

    def adopt(self, layer_dir: str | Path) -> str:
        """Take a layer a tool already wrote (a folder with ``layer.json``: a point cloud, a mesh) into the
        project as it is. Returns its id, for ``show=``."""
        import shutil

        src = Path(layer_dir)
        doc = json.loads((src / "layer.json").read_text(encoding="utf-8"))
        layer_id = _name(doc["id"], "layer")
        dst = self.repo / self.folder / "layers" / layer_id
        if dst.resolve() != src.resolve():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        self.adopted.add(layer_id)
        return layer_id

    def write(self) -> dict:
        """Write the layers, the views and the presentation. Returns what was written, by count.

        Every element a note or an outline names is checked against the project's models first (Datum resolves
        a ref by its exact GlobalId or by a name only one element has; anything else draws nothing). What this
        deck wrote last time and no longer writes (a layer or a view renamed) is removed: the deck keeps the list
        in ``.duck/<name>.json`` beside the project folder."""
        self.check_refs()
        used = [layer for layer in self.layers.values() if layer.items]   # one asked for and never given a picture is not written
        for layer in used:
            layer.write()
        views_dir = self.repo / self.folder / "views"
        for view_id, view in self.views.items():
            _write_json(views_dir / f"{view_id}.json", view)
        _write_json(self.repo / self.folder / "presentations" / f"{self.name}.json",
                    {"presentation": "1.0", "title": self.title, "slides": self.slides})
        self._forget_stale({layer.id for layer in used} | self.adopted, set(self.views))
        return {"layers": len(used), "pictures": sum(len(l.items) for l in used),
                "frames": len(self.slides), "presentation": f"{self.folder}/presentations/{self.name}.json"}


    def _forget_stale(self, layers: set[str], views: set[str]) -> None:
        import shutil

        record = self.repo / ".duck" / f"{self.name}.json"
        before = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
        others = set()                      # what the project's other decks wrote stays
        for other in record.parent.glob("*.json") if record.parent.is_dir() else ():
            if other != record:
                doc = json.loads(other.read_text(encoding="utf-8"))
                others |= {("layers", x) for x in doc.get("layers", [])} | {("views", x) for x in doc.get("views", [])}
        for layer_id in set(before.get("layers", [])) - layers:
            gone = self.repo / self.folder / "layers" / _name(layer_id, "layer")
            if ("layers", layer_id) not in others and gone.is_dir() and (gone / "layer.json").is_file():
                shutil.rmtree(gone)
        for view_id in set(before.get("views", [])) - views:
            gone = self.repo / self.folder / "views" / f"{_name(view_id, 'frame')}.json"
            if ("views", view_id) not in others and gone.is_file():
                gone.unlink()
        _write_json(record, {"presentation": f"{self.folder}/presentations/{self.name}.json",
                             "layers": sorted(layers), "views": sorted(views)})

    def check_refs(self) -> None:
        """Refuse a note or an outline naming an element the project's models do not resolve, with the names
        that come closest. Nothing is checked when the project holds no IFC yet."""
        import difflib

        index = _model_refs(self.repo / self.folder / "models")
        if index is None:
            return
        gids, names = index
        bad: list[str] = []
        for view_id, view in self.views.items():
            for ov in view["ginnung"]["overlays"]:
                refs = list(ov.get("refs", []))
                refs += [ov[k]["ref"] for k in ("at", "from", "to") if isinstance(ov.get(k), dict) and "ref" in ov[k]]
                for ref in refs:
                    if ref in gids or names.get(ref) == 1:
                        continue
                    if names.get(ref, 0) > 1:
                        bad.append(f"{view_id}: {ref!r} names {names[ref]} elements; use a GlobalId")
                        continue
                    near = difflib.get_close_matches(ref, list(names), n=3, cutoff=0.5)
                    near += sorted(n for n in names if ref.lower() in n.lower() and n not in near)[:3]
                    bad.append(f"{view_id}: no element {ref!r}" + (f" (the model has {', '.join(map(repr, near))})" if near else ""))
        if bad:
            raise DuckError("Datum resolves a ref by its exact name or GlobalId: " + "; ".join(sorted(set(bad))[:12]))


#: An IfcRoot instance in a STEP file: its class, GlobalId and Name.
_IFC_ROOT = re.compile(r"^#\d+\s*=\s*(IFC\w+)\(\s*'([0-9A-Za-z_$]{22})'\s*,\s*(?:#\d+|\$|\*)\s*,\s*(?:'((?:[^']|'')*)'|\$)")


def _model_refs(models: Path) -> Optional[tuple[set[str], dict[str, int]]]:
    """Every GlobalId and every element name (with how many elements carry it) in the IFC files of a project's
    models, or None when it has none. Relationships, types and property sets are not elements."""
    files = sorted(models.glob("*/*.ifc")) if models.is_dir() else []
    if not files:
        return None
    gids: set[str] = set()
    names: dict[str, int] = {}
    for f in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                m = _IFC_ROOT.match(raw)
                if not m:
                    continue
                cls, gid, name = m.groups()
                gids.add(gid)
                if name is None or cls.startswith(("IFCREL", "IFCPROPERTY")) or cls.endswith("TYPE") or \
                        cls in ("IFCPROJECT", "IFCOWNERHISTORY", "IFCELEMENTQUANTITY"):
                    continue
                name = name.replace("''", "'")
                names[name] = names.get(name, 0) + 1
    return gids, names


def _picture_path(path: Path, evidence_root: Path, frame_id: str) -> Path:
    """A frame's picture: a path as given when absolute; a relative one under the evidence root, else from the
    working folder (a path already written from there, ``repo/survey/x.jpg``, is not joined to the repo again)."""
    if path.is_absolute():
        tried = [path]
    else:
        tried = [evidence_root / path, Path.cwd() / path]
    for p in tried:
        if p.is_file():
            return p.resolve()
    raise DuckError(f"frame {frame_id!r}: no picture at " + " nor at ".join(str(p) for p in dict.fromkeys(tried)))


def _flat(notes: Iterable) -> list[dict]:
    out: list[dict] = []
    for n in notes:
        out.extend(_flat(n) if isinstance(n, (list, tuple)) else [n])
    return out


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(doc, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    tmp.replace(path)


# --- a survey folder ---------------------------------------------------------------------------------------------

class Survey:
    """A project's ``survey/`` folder (contract ``survey``): its sources and every camera frozen for them."""

    def __init__(self, workdir: str | Path):
        self.dir = Path(workdir).resolve() / "survey"
        raw = json.loads((self.dir / "sources.json").read_text(encoding="utf-8"))
        self.sources = {s["id"]: s for s in (raw["sources"] if isinstance(raw, dict) else raw)}
        self.cameras: dict[str, list[dict]] = {}
        for c in json.loads((self.dir / "cameras.json").read_text(encoding="utf-8"))["cameras"]:
            self.cameras.setdefault(c["source"], []).append(c)
        for versions in self.cameras.values():
            versions.sort(key=lambda c: c["version"])

    def picture(self, source_id: str) -> Path:
        return self.dir / self.sources[source_id]["file"]

    def versions(self, source_id: str) -> list[dict]:
        """Every camera frozen for the source, oldest first: the alignment's history."""
        return self.cameras.get(source_id, [])

    def best(self, source_id: str) -> dict:
        """The camera to trust: the latest that passed its gate, else the latest."""
        versions = self.versions(source_id)
        if not versions:
            raise DuckError(f"source {source_id!r} has no camera")
        passed = [c for c in versions if c.get("gate") == "passed"]
        return (passed or versions)[-1]

    def overlay(self, entry: dict) -> Optional[Path]:
        """The fit overlay written when the camera was frozen (the model's outline on the picture)."""
        rel = entry.get("overlay")
        return self.dir / rel if rel and (self.dir / rel).is_file() else None
