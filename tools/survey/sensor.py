"""How the survey sees the model: one seam, two backends (INTERFACES.md E, step 3), and `look`, which every
gate, fit and search renders through (the end of this file).

    sensor = open_sensor(ifc, backend="datum" | "raycast" | "auto")
    frame = sensor.render(camera)            # Frame(element int32, -1 = nothing; depth float32, inf = nothing)
    frames = sensor.render_many(cameras)     # one call to Datum per 64 cameras
    sensor.scene                             # elements, parent, ancestors, group_of, bounds_of
    sensor.close()

Both give the same Frame for the same camera (the parity numbers in `parity.py` say how close), and the same
element table: an element's index points into `sensor.scene.elements` and means the same IFC product in both.

- **raycast**: the CPU ray caster over an ifcopenshell tessellation (`raycast.py`, `scene.py`). Needs no Datum;
  the first round of every model version pays the tessellation (88 to 252 s on the cabin).
- **datum**: Ginnung Datum's `sense` (native-control 0.26) through the Datum chosen with
  `lite-step datum setup` (a local source today). The IFC is bundled by Datum's own bundler (seconds), an
  engine of its own is started (a window: render mode needs one) over its standard input and output, no
  port (`tools/datum/stdio_engine.py`), and stopped by `close()`. The element table
  comes from the bundle (`meta.json`) and the IFC's aggregation, read without geometry; bounds come from
  Datum's per-element boxes (`element.query`). A camera with lens distortion is rendered as its pinhole
  picture, large enough to cover the distorted one, and remapped here (nearest pixel): the survey owns the lens.

`auto` takes Datum when one is chosen and usable here, else the ray caster, and says which in the log.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

import numpy as np

from tools.datum import stdio_engine

from .camera import OrthoCamera, PerspectiveCamera
from .raycast import Raycaster, Frame
from .scene import SKIPPED_CLASSES, Element, Scene, _aggregation_parent

logger = logging.getLogger(__name__)

BACKENDS = ("auto", "datum", "raycast")
#: the ray caster's name before 2026-12-06 ("drone" now means a camera flying in Datum, `live.py`); kept for one
#: release so a `--sensor drone` or $LITE_STEP_SENSOR=drone already written still works
_OLD_NAMES = {"drone": "raycast"}
SENSE_BATCH = 64  # native-control 0.26: at most 64 cameras per sense
MAX_SIDE = 8192
LENS_OVERSAMPLE = 2.0
Camera = OrthoCamera | PerspectiveCamera


class SensorError(RuntimeError):
    """The sensor cannot run here; the message says why and what to do."""


class ElementTable(Protocol):
    elements: list[Element]
    parent: list[int]

    def ancestors(self, index: int) -> list[int]: ...

    def group_of(self, index: int, depth: int) -> int: ...

    def bounds_of(self, element_indices: Iterable[int]) -> tuple[np.ndarray, np.ndarray]: ...


class Sensor(Protocol):
    backend: str
    scene: ElementTable

    def render(self, cam: Camera) -> Frame: ...

    def render_many(self, cams: Sequence[Camera]) -> list[Frame]: ...

    def close(self) -> None: ...


# --- raycast --------------------------------------------------------------------------------------------

class RaycastSensor:
    backend = "raycast"

    def __init__(self, scene: Scene):
        self.scene = scene
        self._caster = Raycaster(scene)

    @classmethod
    def from_ifc(cls, ifc: str | Path, cache_dir: str | Path | None = None) -> RaycastSensor:
        return cls(Scene.from_ifc(ifc, cache_dir=cache_dir))

    def render(self, cam: Camera) -> Frame:
        return self._caster.render(cam)

    def render_many(self, cams: Sequence[Camera]) -> list[Frame]:
        return [self._caster.render(c) for c in cams]

    def close(self) -> None:
        pass


# --- datum ----------------------------------------------------------------------------------------------

@dataclass
class DatumScene:
    """The element table of a Datum bundle: Datum's drawn elements in model order (index = Datum's index - 1),
    then every aggregation level above them (as Scene.attach_parents adds them). `bounds_of` reads Datum's
    boxes (IFC coordinates)."""
    elements: list[Element]
    parent: list[int]
    _boxes: dict[int, tuple[np.ndarray, np.ndarray] | None] = field(default_factory=dict, repr=False)
    _query: Any = field(default=None, repr=False)  # guid -> {"bbox": {min, max}} (wire frame)
    _offset: np.ndarray = field(default_factory=lambda: np.zeros(3), repr=False)
    drawn: int = 0  # elements [0, drawn) are Datum's own; the rest are aggregation levels

    ancestors = Scene.ancestors
    group_of = Scene.group_of

    def _children(self) -> dict[int, list[int]]:
        kids: dict[int, list[int]] = {}
        for i, p in enumerate(self.parent):
            if p >= 0:
                kids.setdefault(p, []).append(i)
        return kids

    def _box(self, i: int) -> tuple[np.ndarray, np.ndarray] | None:
        if i not in self._boxes:
            box = None
            if i < self.drawn and self._query is not None:
                got = self._query(self.elements[i].guid)
                if got is not None:
                    box = (np.asarray(got["min"], float) + self._offset, np.asarray(got["max"], float) + self._offset)
            self._boxes[i] = box
        return self._boxes[i]

    def bounds_of(self, element_indices: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
        want = {int(i) for i in element_indices}
        kids = self._children()
        todo, rows = list(want), set()
        while todo:
            i = todo.pop()
            if i in rows:
                continue
            rows.add(i)
            todo.extend(kids.get(i, []))
        boxes = [b for b in (self._box(i) for i in sorted(rows)) if b is not None]
        if not boxes:
            raise ValueError("no triangles for those elements")
        return np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_datum_client(source: Path):
    """Datum's own Python client (`<source>/tools/ginnung_native`, standard library only). Its folder goes on
    sys.path as `ginnung_native`: Lite-STEP's `tools` package and Datum's never meet."""
    tools = str(source / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import ginnung_native  # noqa: PLC0415
    from ginnung_native import launch  # noqa: PLC0415
    return ginnung_native, launch


class DatumSensor:
    backend = "datum"

    def __init__(self, ifc: str | Path, *, source: Path, godot: Path, cache_dir: str | Path | None = None,
                 renderer: str = "forward_plus"):
        self.ifc = Path(ifc).resolve()
        self.source = Path(source)
        os.environ.setdefault("GODOT_BIN", str(godot))  # read by Datum's launcher
        self._gn, self._launch = _import_datum_client(self.source)
        self._work = Path(tempfile.mkdtemp(prefix="survey-datum-"))
        cache = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "survey-scene-cache"
        self.glb = self._bundle(cache)
        meta = json.loads(self.glb.with_suffix(".meta.json").read_text(encoding="utf-8"))
        stale = stdio_engine.stale_source(self._gn, self.source)
        if stale:
            self.close()
            raise SensorError(stale)
        try:
            # Over the engine's standard input and output, not a port: sandboxes may refuse loopback sockets.
            # The client refuses an engine older than its own protocol.
            self._client = stdio_engine.start(self._gn, self._launch, out_dir=self._work / "out", log_dir=self._work,
                                              model=self.glb, renderer=renderer)
        except Exception:
            self.close()
            raise
        hello = self._client.hello
        offset = np.asarray((meta.get("origin") or {}).get("offset") or [0, 0, 0], float)
        self.scene = self._scene(meta, offset)
        logger.info("[survey.sensor] datum: %s, %d drawn elements (%d with aggregation), engine %s",
                    self.ifc.name, self.scene.drawn, len(self.scene.elements), hello.get("engine"))

    # -- set-up -------------------------------------------------------------------------------------------

    def _bundle(self, cache: Path) -> Path:
        """Datum's bundle of this IFC, cached by its bytes (a round's snapshot is a new path every time)."""
        sha = _file_sha(self.ifc)
        # Absolute: the bundler runs in the Datum source, so a relative cache (`survey/.cache` from the CLI) would
        # be written there and not found here (trial 4b, 2026-12-06: Datum fell back to the ray caster).
        glb = Path(cache).resolve() / f"datum-bundle-{sha[:24]}" / "model.glb"
        if glb.exists() and glb.with_suffix(".meta.json").exists():
            return glb
        glb.parent.mkdir(parents=True, exist_ok=True)
        made = subprocess.run([sys.executable, "-m", "tools.ifc_bundle", str(self.ifc), "-o", str(glb)], cwd=self.source,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        if made.returncode != 0:
            shutil.rmtree(glb.parent, ignore_errors=True)
            raise SensorError(f"Datum could not bundle {self.ifc.name}:\n{made.stdout[-3000:]}")
        return glb

    def _scene(self, meta: dict, offset: np.ndarray) -> DatumScene:
        els = [Element(i, e["globalId"] or f"#{i}", e.get("name"), e["ifcClass"]) for i, e in enumerate(meta["elements"])]
        drawn = len(els)
        parent = [-1] * drawn
        # Parents come from the IFC's aggregation, walked as the ray caster's Scene walks it, never from meta.groups:
        # a group there lists every descendant part, so a rebar of a wall inside a wall would be claimed by
        # whichever group came first (the villa: 517 parents differed).
        # Every aggregation level above, from the IFC without geometry (as Scene.attach_parents).
        import ifcopenshell  # noqa: PLC0415
        f = ifcopenshell.open(str(self.ifc))
        drawn_ids = {e.guid for e in els}
        products = [p for p in f.by_type("IfcProduct") if p.GlobalId in drawn_ids]
        table = DatumScene(els, parent, drawn=drawn)
        Scene.attach_parents(table, products, _aggregation_parent)  # type: ignore[arg-type]
        table._offset = offset

        def query(guid: str) -> dict | None:
            try:
                return self._client.call("element.query", ref=guid)["bbox"]
            except self._gn.CommandError as exc:
                logger.warning("[survey.sensor] datum has no box for %s: %s", guid, exc)
                return None
        table._query = query
        return table

    # -- sensing ------------------------------------------------------------------------------------------

    def render(self, cam: Camera) -> Frame:
        return self.render_many([cam])[0]

    def render_many(self, cams: Sequence[Camera]) -> list[Frame]:
        plans = [_pinhole_plan(c) for c in cams]
        out: list[Frame] = []
        for a in range(0, len(plans), SENSE_BATCH):
            batch = plans[a:a + SENSE_BATCH]
            reply = self._client.call("sense", cameras=[p.wire for p in batch], passes=["id", "depth"], timeout=600)
            for p, fr in zip(batch, reply["frames"]):
                out.append(p.finish(self._read(fr, reply["ids"])))
        return out

    def _read(self, fr: dict, ids: dict) -> Frame:
        w, h = int(fr["w"]), int(fr["h"])
        raw = np.fromfile(fr["files"]["id"], dtype="<u4").reshape(h, w)
        depth = np.fromfile(fr["files"]["depth"], dtype="<f4").reshape(h, w).astype(np.float32)
        for k in ("id", "depth"):
            Path(fr["files"][k]).unlink(missing_ok=True)  # read once; a round's buffers are not kept
        element = np.full((h, w), -1, dtype=np.int32)
        hit = raw > 0
        # Datum's index n is meta.elements[n - 1]; check it names what the table says it does.
        # `ids` names the elements of every frame of the call, this frame's among them.
        top = max([int(raw.max()) if raw.size else 0] + [int(n) for n in ids])
        lut = np.full(top + 1, -1, dtype=np.int32)
        for n, e in ids.items():
            i = int(n) - 1
            if i >= self.scene.drawn or self.scene.elements[i].guid != (e["globalId"] or f"#{i}"):
                raise SensorError(f"Datum's element {n} ({e['globalId']}) is not the bundle's element {i}: "
                                  "the engine and the bundle disagree")
            lut[int(n)] = i
        element[hit] = lut[raw[hit]]
        unnamed = hit & (element < 0)
        if unnamed.any():
            raise SensorError(f"Datum's frame shows element(s) {sorted(set(raw[unnamed].tolist()))[:5]} its reply "
                              "does not name")
        return Frame(element, depth)

    def close(self) -> None:
        client = getattr(self, "_client", None)
        if client is not None:
            try:
                stdio_engine.stop(client)
            except Exception as exc:  # noqa: BLE001 - closing must not hide what went wrong before it
                logger.warning("[survey.sensor] stopping the Datum engine failed: %s", exc)
            self._client = None
        shutil.rmtree(getattr(self, "_work", ""), ignore_errors=True)

    def __enter__(self) -> DatumSensor:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# --- lens: render the pinhole picture, remap into the distorted one --------------------------------------

@dataclass
class _Plan:
    wire: dict
    cam: Camera
    remap: tuple[np.ndarray, np.ndarray] | None = None  # (x, y) in the pinhole picture's pixels, NaN = outside

    def finish(self, f: Frame) -> Frame:
        """The element is the nearest pinhole pixel's. The depth is interpolated between the four pinhole
        pixels around the ray where all four see that element (inside a face the ray's depth is smooth;
        nearest alone is up to half a pixel's ray away: 3 % on a grazing face), else the nearest's."""
        if self.remap is None:
            return f
        x, y = self.remap
        h, w = f.element.shape
        inside = np.isfinite(x) & np.isfinite(y)
        xi, yi = np.where(inside, x, 0.0), np.where(inside, y, 0.0)
        r = np.clip(np.floor(yi).astype(np.int64), 0, h - 1)
        c = np.clip(np.floor(xi).astype(np.int64), 0, w - 1)
        element = np.where(inside, f.element[r, c], -1).astype(np.int32)
        depth = np.where(inside, f.depth[r, c], np.inf).astype(np.float32)
        # Bilinear between pixel centres (k + 0.5).
        gx, gy = xi - 0.5, yi - 0.5
        x0 = np.clip(np.floor(gx).astype(np.int64), 0, w - 2)
        y0 = np.clip(np.floor(gy).astype(np.int64), 0, h - 2)
        tx, ty = np.clip(gx - x0, 0, 1), np.clip(gy - y0, 0, 1)
        e = f.element
        same = inside & (element >= 0)
        for dy in (0, 1):
            for dx in (0, 1):
                same &= e[y0 + dy, x0 + dx] == element
        d = np.where(np.isfinite(f.depth), f.depth, 0.0).astype(np.float64)
        lerp = ((1 - ty) * ((1 - tx) * d[y0, x0] + tx * d[y0, x0 + 1])
                + ty * ((1 - tx) * d[y0 + 1, x0] + tx * d[y0 + 1, x0 + 1]))
        depth[same] = lerp[same].astype(np.float32)
        return Frame(element, depth)


def _pinhole_plan(cam: Camera) -> _Plan:
    if isinstance(cam, OrthoCamera) or not cam.distortion or not any(cam.distortion):
        wire = replace(cam, distortion=None).to_contract() if isinstance(cam, PerspectiveCamera) else cam.to_contract()
        return _Plan(wire, cam)
    # Each distorted pixel's ray, undistorted, lands at a pinhole pixel; the pinhole picture is made large
    # enough to hold them all (same focal length, principal point moved).
    w, h = cam.image_w, cam.image_h
    f = cam.focal_px
    cx, cy = cam.centre_px
    xs, ys = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xn, yn = cam._undistort((xs.ravel() - cx) / f, (ys.ravel() - cy) / f)
    px, py = cx + f * xn, cy + f * yn
    x0, y0 = math.floor(min(0.0, float(np.nanmin(px)))), math.floor(min(0.0, float(np.nanmin(py))))
    x1, y1 = math.ceil(max(w, float(np.nanmax(px)))), math.ceil(max(h, float(np.nanmax(py))))
    # Sampled at LENS_OVERSAMPLE x the picture's resolution (capped by Datum's MAX_SIDE): a distorted pixel's
    # nearest pinhole pixel is then a quarter of its pixel away, not half (the villa's edges: 97.5 % -> 98.x %).
    over = max(1.0, min(LENS_OVERSAMPLE, MAX_SIDE / (x1 - x0), MAX_SIDE / (y1 - y0)))
    pw, ph = min(MAX_SIDE, math.ceil(over * (x1 - x0))), min(MAX_SIDE, math.ceil(over * (y1 - y0)))
    fov = math.degrees(2 * math.atan((ph / 2) / (over * f)))
    pin = PerspectiveCamera(cam.position, cam.direction, cam.up, fov, pw, ph, (over * (cx - x0), over * (cy - y0)), None)
    qx, qy = over * (px - x0), over * (py - y0)
    bad = ~np.isfinite(qx) | ~np.isfinite(qy) | (qx < 0) | (qy < 0) | (qx >= pw) | (qy >= ph)
    qx[bad] = np.nan
    qy[bad] = np.nan
    return _Plan(pin.to_contract(), cam, (qx.reshape(h, w), qy.reshape(h, w)))


# --- what a frame shows -----------------------------------------------------------------------------

def elements_in_view(frame: Frame, scene: ElementTable, cam: Camera, max_elements: int = 100) -> dict:
    """The elements a frame shows, closest first, as Datum's `elements.inView` lists them for a viewer camera,
    from the frame's own pixels (so either sensor gives it): `{elements: [{name, globalId, ifcClass, label,
    depthM, visibleShare, screenBox}], elementsTotal, elementsTruncated, distanceFrom}`.

    `visibleShare` is the element's share of the picture's pixels; `screenBox` [x0, y0, x1, y1] the box of
    its pixels (x1, y1 exclusive); `depthM` its nearest pixel: along the ray from the eye (perspective) or
    from the plane through the IFC origin (ortho, negative in front of it). Only what is seen is listed: an
    element hidden behind another is not here (Datum's own `elements.inView` lists those too)."""
    el = frame.element
    hit = el >= 0
    total = el.size
    ids = el[hit]
    if ids.size == 0:
        return {"elements": [], "elementsTotal": 0, "elementsTruncated": False,
                "distanceFrom": "originPlane" if isinstance(cam, OrthoCamera) else "eye"}
    ys, xs = np.nonzero(hit)
    d = frame.depth[hit].astype(np.float64)
    order = np.argsort(ids, kind="stable")
    ids, ys, xs, d = ids[order], ys[order], xs[order], d[order]
    uniq, start, count = np.unique(ids, return_index=True, return_counts=True)
    rows = []
    for i, a, n in zip(uniq.tolist(), start.tolist(), count.tolist()):
        b = a + n
        e = scene.elements[i]
        rows.append({"name": e.name, "globalId": e.guid, "ifcClass": e.ifc_class, "label": e.label,
                     "depthM": round(float(d[a:b].min()), 3), "visibleShare": round(n / total, 5),
                     "screenBox": [int(xs[a:b].min()), int(ys[a:b].min()), int(xs[a:b].max()) + 1, int(ys[a:b].max()) + 1]})
    rows.sort(key=lambda r: (r["depthM"], -r["visibleShare"]))
    return {"elements": rows[:max_elements], "elementsTotal": len(rows), "elementsTruncated": len(rows) > max_elements,
            "distanceFrom": "originPlane" if isinstance(cam, OrthoCamera) else "eye"}


def write_elements_in_view(path: Path, frame: Frame, scene: ElementTable, cam: Camera, *, backend: str,
                           picture: str | None = None) -> dict:
    """`elements_in_view` as a file next to a report (`<report>.elements.json`), with the camera and the sensor."""
    out = {"picture": picture, "imageW": int(frame.element.shape[1]), "imageH": int(frame.element.shape[0]),
           "camera": cam.to_contract(), "sensor": backend, **elements_in_view(frame, scene, cam)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return out


# --- choosing -------------------------------------------------------------------------------------------

def datum_choice() -> tuple[Path, Path] | None:
    """The Datum chosen with `lite-step datum setup`, as (source, godot), when it can sense here; else None."""
    try:
        from tools.datum import locate  # noqa: PLC0415
        d = locate.read_config()
    except Exception as exc:  # noqa: BLE001 - a broken choice is said, then the ray caster senses
        logger.warning("[survey.sensor] the Datum choice cannot be read (%s); sensing with the ray caster", exc)
        return None
    if d is None or d.kind != "source" or d.path is None or d.godot is None:
        return None
    if not (Path(d.path) / "tools" / "ginnung_native").is_dir() or not Path(d.godot).is_file():
        logger.warning("[survey.sensor] the chosen Datum (%s) is not a usable source here; sensing with the ray caster", d.path)
        return None
    return Path(d.path), Path(d.godot)


def open_sensor(ifc: str | Path, backend: str = "auto", cache_dir: str | Path | None = None,
                scene: Scene | None = None) -> RaycastSensor | DatumSensor:
    """A sensor for this IFC. `backend` auto: Datum when one is chosen and usable, else the ray caster.
    $LITE_STEP_SENSOR overrides `auto` (datum or raycast). A ray caster's `scene` already built is reused."""
    backend = _OLD_NAMES.get(backend, backend)
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    if backend == "auto":
        backend = os.environ.get("LITE_STEP_SENSOR", "auto")
        backend = _OLD_NAMES.get(backend, backend)
        if backend not in BACKENDS:
            raise ValueError(f"$LITE_STEP_SENSOR must be datum or raycast, not {backend!r}")
    if backend in ("auto", "datum"):
        choice = datum_choice()
        if choice is not None:
            try:
                return DatumSensor(ifc, source=choice[0], godot=choice[1], cache_dir=cache_dir)
            except Exception as exc:
                if backend == "datum":
                    raise SensorError(f"Datum cannot sense {Path(ifc).name}: {exc}") from exc
                logger.warning("[survey.sensor] Datum cannot sense %s (%s); sensing with the ray caster", Path(ifc).name, exc)
        elif backend == "datum":
            raise SensorError("no Datum to sense with: choose a local Datum source with `lite-step datum setup`")
    logger.info("[survey.sensor] sensing %s with the ray caster", Path(ifc).name)
    return RaycastSensor(scene) if scene is not None else RaycastSensor.from_ifc(ifc, cache_dir=cache_dir)


# --- looking: how every gate, fit and search renders --------------------------------------------------------
#
#     hit = look(seeing, cam, label="ext-01").hit          # one camera
#     frames = look_many(seeing, cams, label="ext-01")      # many: one call to Datum per 64 cameras
#     lo, hi = bounds(seeing)                               # the model's box, or None
#
# `seeing` is a sensor (`open_sensor`) or a `Scene`, wrapped in a RaycastSensor once and kept with it. Only
# "which element is at this pixel, and how far" is asked of the engine; everything read off the photo (sky,
# structure, ink), the fits, the gates and the evidence stay in Python. Watchers (`watch`) hear every camera
# sensed, under its label (the survey source or the round): the live view (`live.py`) is one. A watcher that fails
# is logged and never stops sensing.

Watcher = Callable[[str, Sequence[Camera]], None]

_watchers: list[Watcher] = []


def as_sensor(seeing):
    """The sensor behind `seeing`: itself when it is one, else a raycast sensor over the Scene (made once)."""
    if hasattr(seeing, "render_many") and hasattr(seeing, "backend"):
        return seeing
    kept = getattr(seeing, "_eyes_sensor", None)
    if kept is not None:
        return kept
    s = RaycastSensor(seeing)
    try:
        object.__setattr__(seeing, "_eyes_sensor", s)  # kept with the scene: its BVH is built once
    except (AttributeError, TypeError):  # a scene with slots is wrapped again each time (still correct)
        pass
    return s


def table_of(seeing):
    """The element table: a Scene's own, or the sensor's (`elements`, `ancestors`, `group_of`, `bounds_of`)."""
    return seeing.scene if hasattr(seeing, "render_many") and hasattr(seeing, "backend") else seeing


def look(seeing, cam: Camera, *, label: str = "survey") -> Frame:
    return look_many(seeing, [cam], label=label)[0]


def look_many(seeing, cams: Sequence[Camera], *, label: str = "survey") -> list[Frame]:
    cams = list(cams)
    if not cams:
        return []
    frames = as_sensor(seeing).render_many(cams)
    tell(label, cams)
    return frames


def bounds(seeing) -> tuple[np.ndarray, np.ndarray] | None:
    """The model's axis-aligned box (lo, hi) in the model's frame, or None when it has no geometry.
    A `Scene` has its vertices; Datum's table has a box per element."""
    table = table_of(seeing)
    verts = getattr(table, "vertices", None)
    if verts is not None:
        if not len(verts):
            return None
        v = np.asarray(verts, dtype=np.float64)
        return v.min(axis=0), v.max(axis=0)
    elements = getattr(table, "elements", None)
    if elements is None or not len(elements):
        return None
    try:
        lo, hi = table.bounds_of(range(len(elements)))
    except (ValueError, KeyError) as exc:
        logger.warning("[survey.sensor] the model's box could not be read from %s: %s", type(table).__name__, exc)
        return None
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    return None if not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)) else (lo, hi)


def watch(fn: Watcher) -> None:
    if fn not in _watchers:
        _watchers.append(fn)


def unwatch(fn: Watcher) -> None:
    if fn in _watchers:
        _watchers.remove(fn)


def tell(label: str, cams: Sequence[Camera]) -> None:
    """Tell the watchers these cameras were sensed (also for renders made outside `look`, such as a ray caster
    round's worker processes)."""
    for fn in _watchers[:]:  # a watcher may unwatch itself
        try:
            fn(label, cams)
        except Exception:  # noqa: BLE001 - showing is never worth a failed measurement; said out loud
            logger.warning("[survey.sensor] a watcher failed on %d camera(s); sensing goes on", len(cams), exc_info=True)


__all__ = ["BACKENDS", "DatumScene", "DatumSensor", "RaycastSensor", "ElementTable", "Frame", "Sensor", "SensorError",
           "SKIPPED_CLASSES", "as_sensor", "bounds", "datum_choice", "elements_in_view", "look", "look_many", "open_sensor",
           "table_of", "tell", "unwatch", "watch", "write_elements_in_view"]
