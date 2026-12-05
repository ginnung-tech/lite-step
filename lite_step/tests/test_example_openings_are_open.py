"""Every door and window in the villa and the log cabin is open from sill to head.

Found by the native app's route planner on ``examples/08_murermestervilla.py``
(lite-step #153): the front door could not be passed. Its opening cut the brick
leaf and not the concrete core behind it, because one 12 mm bar course of the
core sat with its underside exactly on the door head, and IfcOpenShell drops
an opening's whole cut from a host whose body carves a bar that only touches
it. The compiler now names such a pair
(``test_opening_tangent_bar.py``); the villa keeps its bars ``REBAR_COVER``
clear of every head and sill.

What is pinned, on each example as compiled: for every ``IfcDoor`` and
``IfcWindow``, points through the clear opening (every 100 mm up, across its
width and through its whole depth) lie in no body of an ``IfcWall`` or its parts as
IfcOpenShell meshes it, openings subtracted. The cabin also has its one room.

The cabins' logs are meshes, and IfcOpenShell does not cut every opening out of
a mesh (lite-step #157: the outermost round log is tangent to the void a
body-less wall is given). The compiler cuts a hole through a mesh part itself,
so both cabins are open in the file as written.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")
import ifcopenshell.geom  # noqa: E402

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLES = {
    "villa": ("08_murermestervilla.py", ()),
    # A fixed seed: the cabin draws its logs at random on every compile.
    "cabin": ("05_log_cabin.py", (("RANDOM_SEED = int(time.time())", "RANDOM_SEED = 20261204"),)),
    # The same cabin with its logs in ONE wall: holes are voids, units sit on a facade per side.
    "notched_cabin": ("05b_log_cabin_log_carve.py",
                      (("RANDOM_SEED = int(time.time())", "RANDOM_SEED = 20261204"),)),
}


def _compiled(name: str, tmp_path_factory) -> "ifcopenshell.file":
    source_name, patches = _EXAMPLES[name]
    folder = tmp_path_factory.mktemp(name)
    source = (_REPO / "examples" / source_name).read_text(encoding="utf-8")
    for old, new in patches:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    model = folder / source_name
    model.write_text(source, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(model)], cwd=str(_REPO),
                          env={**os.environ, "PYTHONPATH": str(_REPO)}, capture_output=True,
                          text=True, timeout=900)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return ifcopenshell.open(str(folder / "output.ifc"))


@pytest.fixture(scope="module")
def villa(tmp_path_factory):
    return _compiled("villa", tmp_path_factory)


@pytest.fixture(scope="module")
def cabin(tmp_path_factory):
    return _compiled("cabin", tmp_path_factory)


@pytest.fixture(scope="module")
def notched_cabin(tmp_path_factory):
    return _compiled("notched_cabin", tmp_path_factory)


_SETTINGS = ifcopenshell.geom.settings()
_SETTINGS.set("use-world-coords", True)
#: A ray direction no wall face is parallel to.
_RAY = np.array([0.5773, 0.5774, 0.5772])


def _mesh(product):
    shape = ifcopenshell.geom.create_shape(_SETTINGS, product)
    verts = np.array(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
    return verts, np.array(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)


def _inside(verts, faces, point) -> bool:
    """Ray parity (Moller-Trumbore): is ``point`` inside the closed mesh?"""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    e1, e2 = b - a, c - a
    h = np.cross(_RAY, e2)
    det = (e1 * h).sum(1)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = point - a
    u = (s * h).sum(1) * inv
    q = np.cross(s, e1)
    v = (_RAY * q).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    return bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)).sum() % 2)


def _wall_bodies(model) -> list:
    """Every product with a body that is a wall or a part of one: a body-less assembly (the
    villa's walls, the cabin's log walls) carries its geometry on its parts. Bars are left out:
    they lie inside the concrete the sweep already looks at."""
    import ifcopenshell.util.element as element

    out, todo = [], list(model.by_type("IfcWall"))
    while todo:
        product = todo.pop()
        if product.Representation:
            out.append(product)
        todo += [p for p in element.get_parts(product) or []
                 if not any(p.is_a(c) for c in ("IfcWall", "IfcReinforcingElement", "IfcDoor", "IfcWindow"))]
    return out


def _blocked(model) -> list[str]:
    walls = [(w.Name, *_mesh(w)) for w in _wall_bodies(model)]
    assert walls, "no wall has a body: the sweep would look at nothing"
    fills = model.by_type("IfcDoor") + model.by_type("IfcWindow")
    assert fills, "no door or window: the sweep would look at nothing"
    blocked = []
    for fill in fills:
        for rel in fill.FillsVoids or []:
            ov, of = _mesh(rel.RelatingOpeningElement)
            lo, hi = ov.min(0), ov.max(0)
            wide = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1        # the axis along the wall
            points = []
            for z in np.arange(lo[2] + 0.05, hi[2] - 0.04, 0.1):
                for a in (0.1, 0.5, 0.9):                              # across the width
                    for b in np.linspace(0.02, 0.98, 9):               # through the depth
                        p = lo + (hi - lo) * (np.array([a, b, 0]) if wide == 0 else np.array([b, a, 0]))
                        p[2] = z
                        if _inside(ov, of, p):
                            points.append(p)
            assert len(points) > 20, f"{fill.Name}: too few points in its opening to judge"
            for name, verts, faces in walls:
                if (verts.min(0) > hi).any() or (verts.max(0) < lo).any():
                    continue
                solid = [p for p in points if _inside(verts, faces, p)]
                if solid:
                    zs = sorted({round(float(p[2]), 2) for p in solid})
                    blocked.append(f"{fill.Name}: {name} is solid at {len(solid)} points, "
                                   f"z {zs[0]}..{zs[-1]} m")
    return blocked


def test_every_door_and_window_of_the_villa_is_open(villa):
    assert len(villa.by_type("IfcDoor")) >= 7
    assert _blocked(villa) == []


def test_every_door_and_window_of_the_cabin_is_open(cabin):
    assert len(cabin.by_type("IfcDoor")) >= 1
    assert _blocked(cabin) == []


def test_every_door_and_window_of_the_notched_cabin_is_open(notched_cabin):
    """Its holes are voids on the one log wall; the units fill openings on the facades."""
    assert len(notched_cabin.by_type("IfcDoor")) >= 1
    assert len(notched_cabin.by_type("IfcWindow")) >= 3
    assert _blocked(notched_cabin) == []


def test_the_cabin_has_its_one_room(cabin):
    spaces = cabin.by_type("IfcSpace")
    assert [s.Name for s in spaces] == ["space:stue"]
    verts, _faces = _mesh(spaces[0])
    size = verts.max(0) - verts.min(0)
    # Inside the logs (about 5.6 x 3.6 m of the cabin's 6 x 4) and from the slab up.
    assert 5.3 < size[0] < 6.0 and 3.3 < size[1] < 4.0 and size[2] > 2.0, size
