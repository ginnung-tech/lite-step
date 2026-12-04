"""A mitred frame inside a Window keeps its miters in the IFC.

``miter()`` between the members of a door or window frame was derived (two
clips per member) and then dropped by the writer of an opening's path-form
sweep, so the four members ran to full length and overlapped in a square at
every corner: z-fighting in any viewer, and each frame's volume too large by
four corner squares. Checked by hand: a 1000 x 1200 opening with a member
120 mm wide in the frame's plane and 45 mm deep tiles a ring of
(1000*1200 - 760*960) * 45 mm3 = 21.168 dm3, and only does so if no two
members overlap.

The walls are the four quarter turns of one another, so the plane's move into
the window's frame is checked on every rotation.
"""
from __future__ import annotations

import pytest

from lite_step.compiler.executor import normalize_project_to_meters
from lite_step.models import Box, Material, Point, Project, Sweep, Wall, Window, miter

_W, _HGT, _FACE, _DEPTH = 1000, 1200, 120, 45
_RING_MM3 = (_W * _HGT - (_W - 2 * _FACE) * (_HGT - 2 * _FACE)) * _DEPTH

_LEAVES = {
    "south": ((-4500, -4500), (4200, -4200)),
    "east": ((4200, -4500), (4500, 4200)),
    "north": ((-4200, 4200), (4500, 4500)),
    "west": ((-4500, -4200), (-4200, 4500)),
}


def _frame():
    k = _FACE // 2
    mat = Material(key="Timber_C24", profile_mm=(_DEPTH, _FACE))
    y = 100
    sill = Sweep(name="frame_sill", material=mat, path=[Point(x=0, y=y, z=k), Point(x=_W, y=y, z=k)])
    head = Sweep(name="frame_head", material=mat, path=[Point(x=0, y=y, z=_HGT - k), Point(x=_W, y=y, z=_HGT - k)])
    left = Sweep(name="frame_left", material=mat, path=[Point(x=k, y=y, z=0), Point(x=k, y=y, z=_HGT)])
    right = Sweep(name="frame_right", material=mat, path=[Point(x=_W - k, y=y, z=0), Point(x=_W - k, y=y, z=_HGT)])
    miter(sill, left, at=Point(x=0, y=y, z=0), edge=(0, 1, 0))
    miter(sill, right, at=Point(x=_W, y=y, z=0), edge=(0, 1, 0))
    miter(head, left, at=Point(x=0, y=y, z=_HGT), edge=(0, 1, 0))
    miter(head, right, at=Point(x=_W, y=y, z=_HGT), edge=(0, 1, 0))
    return [sill, head, left, right]


@pytest.fixture(scope="module")
def model():
    ifcopenshell = pytest.importorskip("ifcopenshell")
    from lite_step.ifc.generator import generate_ifc

    proj = Project(name="mitred-frames")
    for name, (start, end) in _LEAVES.items():
        wall = Wall(name=name)
        wall.add(Box(name="body", type="wall", start=Point(x=start[0], y=start[1], z=0),
                     end=Point(x=end[0], y=end[1], z=2700)))
        win = Window(name=f"w_{name}", width=_W, height=_HGT)
        win.add(*_frame())
        wall.opening(win, along=1000, up=900)
        proj.add(wall)
    result = generate_ifc(normalize_project_to_meters(proj))
    assert result.success, result.error
    return ifcopenshell.file.from_string(result.ifc_content)


def _volumes(model) -> dict:
    import numpy as np
    import ifcopenshell.geom as geom

    s = geom.settings()
    s.set(s.USE_WORLD_COORDS, True)
    # The members' own solids. A window in a bodied wall is a part of the wall
    # today, and the kernel then cuts the wall's opening out of it as well;
    # that is a separate matter from the miters this file is about.
    s.set("disable-opening-subtractions", True)
    out: dict = {}
    for m in model.by_type("IfcMember"):
        name = m.Name or ""
        if "frame_" not in name:
            continue
        sh = geom.create_shape(s, m)
        v = np.array(sh.geometry.verts).reshape(-1, 3)
        f = np.array(sh.geometry.faces).reshape(-1, 3)
        vol = abs(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum()) / 6 * 1e9
        wall = next(w for w in _LEAVES if f"w_{w}" in name)
        part = name.split("frame_")[1].split(":")[0]
        out.setdefault(wall, {})[part] = vol
    return out


def test_every_frame_member_carries_its_two_miter_clips(model):
    members = [m for m in model.by_type("IfcMember") if "frame_" in (m.Name or "")]
    assert len(members) == 16
    for m in members:
        (item,) = m.Representation.Representations[0].Items
        clips = 0
        while item.is_a("IfcBooleanResult"):
            assert item.SecondOperand.is_a("IfcHalfSpaceSolid")
            clips += 1
            item = item.FirstOperand
        assert clips == 2, m.Name


@pytest.mark.parametrize("wall", list(_LEAVES))
def test_the_four_members_tile_the_ring_without_overlap(model, wall):
    parts = _volumes(model)[wall]
    assert set(parts) == {"sill", "head", "left", "right"}
    # Unmitred they sum to the ring plus four 120 x 120 corner squares.
    assert sum(parts.values()) == pytest.approx(_RING_MM3, rel=1e-5)  # the kernel's precision; an overlap is 12%


@pytest.mark.parametrize("wall", list(_LEAVES))
def test_each_member_keeps_its_own_half_of_each_corner(model, wall):
    # A 45 degree cut takes a 120 x 120 / 2 triangle off each end.
    parts = _volumes(model)[wall]
    tri = _FACE * _FACE / 2 * _DEPTH
    assert parts["sill"] == pytest.approx(_W * _FACE * _DEPTH - 2 * tri, rel=1e-3)
    assert parts["left"] == pytest.approx(_HGT * _FACE * _DEPTH - 2 * tri, rel=1e-3)
