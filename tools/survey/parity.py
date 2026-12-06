"""Raycast vs Datum: do the two sensors see the same thing? (INTERFACES.md E, step 3)

    python -m tools.survey parity --model M.ifc [--cameras cams.json] [--size 640x400] [--out report.json]

Renders the same cameras through both sensors and compares them per pixel, by GlobalId (the two element
tables number elements differently):

- **same element**: Datum's element is the ray caster's, or the ray caster's in a 1-pixel neighbourhood (the two
  rasterise an edge a pixel apart: a ray caster samples the pixel centre, a GPU covers it by its rule);
- **same group**: the same, one aggregation level up (a log of a wall, a proxy of a slab);
- **depth**: where both see the same element, |raycast - datum| <= 1 mm + 0.1 % of the depth;
- **hit**: both see something, or both see nothing.

Without --cameras, eight cameras are made around the model's bounds: four perspective corners, one with
lens distortion, a plan, a front elevation and a section with a depth range. Each must reach 98 % (the
`THRESHOLD`) on same element and on depth for the sensors to be interchangeable.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .camera import OrthoCamera, PerspectiveCamera, camera_from_contract
from .raycast import Frame

THRESHOLD = 0.98


@dataclass
class CameraParity:
    name: str
    pixels: int
    hit_agree: float
    same_element: float
    same_group: float
    depth_agree: float
    raycast_hit: float
    datum_hit: float

    @property
    def passes(self) -> bool:
        return self.same_element >= THRESHOLD and self.depth_agree >= THRESHOLD and self.hit_agree >= THRESHOLD


def _guids(frame: Frame, table, top: bool) -> np.ndarray:
    """(H, W) object array of GlobalIds ('' = nothing), the element or its group one level up."""
    lut = np.array([""] + [(table.elements[table.group_of(i, -2)] if top else e).guid
                           for i, e in enumerate(table.elements)], dtype=object)
    return lut[frame.element + 1]


def _near(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Where b equals a at the same pixel or one of its 8 neighbours."""
    h, w = a.shape
    pad = np.full((h + 2, w + 2), None, dtype=object)
    pad[1:-1, 1:-1] = a
    ok = np.zeros((h, w), dtype=bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            ok |= pad[dy:dy + h, dx:dx + w] == b
    return ok


def compare(name: str, raycast: Frame, raycast_table, datum: Frame, datum_table) -> CameraParity:
    a_el, b_el = _guids(raycast, raycast_table, False), _guids(datum, datum_table, False)
    a_gr, b_gr = _guids(raycast, raycast_table, True), _guids(datum, datum_table, True)
    hit_a, hit_b = raycast.hit, datum.hit
    both = hit_a | hit_b
    n = max(int(both.sum()), 1)
    same_el = _near(a_el, b_el) & both
    same_gr = _near(a_gr, b_gr) & both
    exact = (a_el == b_el) & hit_a & hit_b
    da, db = raycast.depth[exact].astype(np.float64), datum.depth[exact].astype(np.float64)
    depth_ok = np.abs(da - db) <= 1e-3 + 1e-3 * np.abs(da)
    total = hit_a.size
    return CameraParity(name, total, float((hit_a == hit_b).mean()), float(same_el.sum() / n), float(same_gr.sum() / n),
                        float(depth_ok.mean()) if depth_ok.size else 1.0, float(hit_a.mean()), float(hit_b.mean()))


def default_cameras(lo: np.ndarray, hi: np.ndarray, w: int, h: int) -> list[tuple[str, OrthoCamera | PerspectiveCamera]]:
    c = (lo + hi) / 2
    size = hi - lo
    r = float(np.linalg.norm(size)) * 0.9
    cams: list[tuple[str, OrthoCamera | PerspectiveCamera]] = []
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        eye = c + np.array([sx * r * 0.7, sy * r * 0.7, size[2] * 0.6 + r * 0.25])
        cams.append((f"corner{i}", PerspectiveCamera.look_at(eye, c, 50.0, w, h)))
    eye = c + np.array([r * 0.6, -r * 0.8, size[2] * 0.3])
    base = PerspectiveCamera.look_at(eye, c, 60.0, w, h)
    cams.append(("distorted", PerspectiveCamera(base.position, base.direction, base.up, base.fov_v_deg, w, h,
                                                (w / 2 + 7.3, h / 2 - 4.1), (-0.12, 0.03, 0.0005, -0.0003, 0.0))))
    px = min(w / max(size[0], 1e-3), h / max(size[1], 1e-3)) * 0.9

    def ortho(direction, up, scale, centre_world, depth=None):
        cam = OrthoCamera(direction, up, scale, 1.0, 0.0, 0.0, w, h, depth)
        u = cam.uv(centre_world)[0]  # put the model's centre in the picture's centre
        return OrthoCamera(direction, up, scale, 1.0, w / 2 - u[0] * scale, h / 2 + u[1] * scale, w, h, depth)

    cams.append(("plan", ortho((0, 0, -1), (0, 1, 0), px, c)))
    pe = min(w / max(size[0], 1e-3), h / max(size[2], 1e-3)) * 0.9
    cams.append(("front", ortho((0, 1, 0), (0, 0, 1), pe, c)))
    # The cut sits 37 mm off the centre: a face lying exactly ON the cut plane is seen by the ray caster (its rays
    # start there) and clipped by Datum's near plane, and model centres often are faces (a box's half).
    cut = float(c[1]) + 0.037
    cams.append(("section", ortho((0, 1, 0), (0, 0, 1), pe, c, (cut, cut + float(size[1])))))
    return cams


def run(ifc: str | Path, cameras: Sequence[tuple[str, OrthoCamera | PerspectiveCamera]] | None = None,
        size: tuple[int, int] = (640, 400), cache_dir: str | Path | None = None, source: Path | None = None,
        godot: Path | None = None) -> dict:
    from .sensor import DatumSensor, RaycastSensor, datum_choice

    t0 = time.perf_counter()
    caster = RaycastSensor.from_ifc(ifc, cache_dir=cache_dir)
    t_scene = time.perf_counter() - t0
    if cameras is None:
        lo, hi = caster.scene.vertices.min(axis=0), caster.scene.vertices.max(axis=0)
        cameras = default_cameras(lo.astype(float), hi.astype(float), *size)
    if source is None or godot is None:
        choice = datum_choice()
        if choice is None:
            raise SystemExit("no Datum source chosen: pass --datum SOURCE --godot GODOT or run `lite-step datum setup`")
        source, godot = choice
    t0 = time.perf_counter()
    datum = DatumSensor(ifc, source=source, godot=godot, cache_dir=cache_dir)
    t_open = time.perf_counter() - t0
    try:
        t0 = time.perf_counter()
        a = caster.render_many([c for _, c in cameras])
        t_raycast = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = datum.render_many([c for _, c in cameras])
        t_datum = time.perf_counter() - t0
        rows = [compare(n, fa, caster.scene, fb, datum.scene) for (n, _), fa, fb in zip(cameras, a, b)]
    finally:
        datum.close()
    return {"model": str(ifc), "threshold": THRESHOLD,
            "seconds": {"raycastScene": round(t_scene, 2), "datumOpen": round(t_open, 2),
                        "raycastRender": round(t_raycast, 2), "datumRender": round(t_datum, 2)},
            "elements": {"raycast": len(caster.scene.elements), "datum": len(datum.scene.elements)},
            "cameras": [{**asdict(r), "passes": r.passes} for r in rows],
            "passes": all(r.passes for r in rows)}


def load_cameras(path: str | Path) -> list[tuple[str, OrthoCamera | PerspectiveCamera]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.items() if isinstance(raw, dict) else ((f"cam{i}", c) for i, c in enumerate(raw))
    return [(n, camera_from_contract(c)) for n, c in items]
