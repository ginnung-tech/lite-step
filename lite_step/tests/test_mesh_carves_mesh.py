"""Two meshes that overlap inside an ``.add()`` tree carve like two solids do.

The later mesh carves the earlier one; ``carve="self"`` on the later one's
``.add()`` turns the pair round; ``carve="none"`` leaves both whole. The ground
counts as standing first, wherever the site sits in the walk.
"""
from __future__ import annotations

import numpy as np
import pytest

from lite_step.compiler.displacement import apply_displacement, carve_pairs
from lite_step.compiler.executor import normalize_project_to_meters
from lite_step.models import Element, Mesh, Point, Project, Site
from lite_step.models.project import Storey

_BOX_FACES = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
              (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]


def _block(name, x0, y0, z0, x1, y1, z1) -> Mesh:
    verts = [Point(x=x, y=y, z=z) for z in (z0, z1)
             for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return Mesh(name=name, vertices=verts, faces=list(_BOX_FACES), is_watertight=True)


def _volume_m3(mesh) -> float:
    v = np.array([[p.x, p.y, p.z] for p in mesh.vertices], dtype=np.float64)
    f = np.array(mesh.faces, dtype=np.int64)
    if len(f) == 0:
        return 0.0
    return float(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6.0)


def _compile(*adds, site=None):
    """``adds`` is ``(mesh, carve)`` in the order added. Returns ``{name: volume in m3}``."""
    proj = Project(name="meshes")
    storey = Storey(name="ground", elevation=0)
    holder = Element(ifc_class="IfcBuildingElementProxy", name="holder")
    for mesh, carve in adds:
        if carve is None:
            holder.add(mesh)
        else:
            holder.add(mesh, carve=carve)
    storey.add(holder)
    proj.add_storey(storey)
    if site is not None:
        proj.add(site)
    proj = normalize_project_to_meters(proj)
    apply_displacement(proj)

    found = {}

    def walk(e):
        if type(e).__name__ == "Mesh":
            found[e.name] = _volume_m3(e)
        for c in getattr(e, "_elements", None) or []:
            walk(c)

    for st in proj.storeys:
        for e in st.elements:
            walk(e)
    for s in getattr(proj, "sites", None) or []:
        walk(s)
    return proj, found


# Two bars that cross: 2.0 x 0.4 x 0.4 m and 0.4 x 2.0 x 0.4 m, the second 0.2 m higher.
# They share a 0.4 x 0.4 x 0.2 m block: 0.032 m3.
def _crossing():
    return (_block("lower", 0, 800, 0, 2000, 1200, 400),
            _block("upper", 800, 0, 200, 1200, 2000, 600))


WHOLE, SHARED = 0.32, 0.032


def test_the_later_mesh_carves_the_earlier_one():
    lower, upper = _crossing()
    proj, vol = _compile((lower, None), (upper, None))
    assert vol["lower"] == pytest.approx(WHOLE - SHARED, abs=1e-6)
    assert vol["upper"] == pytest.approx(WHOLE, abs=1e-6)
    assert [(l.split(":")[1], w.split(":")[1]) for l, w, _ in carve_pairs(proj)] == [("lower", "upper")]


def test_carve_self_makes_the_added_mesh_yield():
    lower, upper = _crossing()
    _, vol = _compile((lower, None), (upper, "self"))
    assert vol["lower"] == pytest.approx(WHOLE, abs=1e-6)
    assert vol["upper"] == pytest.approx(WHOLE - SHARED, abs=1e-6)


def test_carve_none_leaves_both_whole():
    lower, upper = _crossing()
    proj, vol = _compile((lower, None), (upper, "none"))
    assert vol["lower"] == pytest.approx(WHOLE, abs=1e-6)
    assert vol["upper"] == pytest.approx(WHOLE, abs=1e-6)
    assert carve_pairs(proj) == []


def test_meshes_that_only_touch_do_not_carve():
    a = _block("a", 0, 0, 0, 1000, 1000, 400)
    b = _block("b", 0, 0, 400, 1000, 1000, 800)
    _, vol = _compile((a, None), (b, None))
    assert vol["a"] == pytest.approx(0.4, abs=1e-6)
    assert vol["b"] == pytest.approx(0.4, abs=1e-6)


def test_a_stack_of_crossing_meshes_keeps_all_its_matter():
    """Three courses, each crossing the one below. Every cutter is read as it was
    authored, so no volume is lost twice and none is left shared."""
    c1 = _block("c1", 0, 800, 0, 2000, 1200, 400)
    c2 = _block("c2", 800, 0, 200, 1200, 2000, 600)
    c3 = _block("c3", 0, 800, 400, 2000, 1200, 800)
    _, vol = _compile((c1, None), (c2, None), (c3, None))
    assert vol["c1"] == pytest.approx(WHOLE - SHARED, abs=1e-6)
    assert vol["c2"] == pytest.approx(WHOLE - SHARED, abs=1e-6)
    assert vol["c3"] == pytest.approx(WHOLE, abs=1e-6)
    # the union of the three authored shapes: nothing vanished, nothing overlaps
    assert sum(vol.values()) == pytest.approx(3 * WHOLE - 2 * SHARED, abs=1e-6)


def test_a_mesh_sunk_into_the_ground_carves_the_ground():
    """The site is walked after the storeys, but the ground stands first: the
    footing keeps its matter and the terrain takes the pit."""
    site = Site(name="plot")
    terrain = Element(ifc_class="IfcGeographicElement", predefined_type="TERRAIN", name="terrain")
    terrain.add(_block("ground", -5000, -5000, -2000, 5000, 5000, 0))
    site.add(terrain)
    footing = _block("footing", 0, 0, -500, 1000, 1000, 500)
    _, vol = _compile((footing, None), site=site)
    assert vol["footing"] == pytest.approx(1.0, abs=1e-6)
    assert vol["ground"] == pytest.approx(200.0 - 0.5, abs=1e-4)


def test_a_cutter_that_was_itself_carved_away_still_cuts_as_authored():
    """``inner`` yields everything to ``big``, then ``late`` yields to both. ``late``
    is cut by ``inner`` as it was authored, not by the nothing that is left of it."""
    big = _block("big", 0, 0, 0, 1000, 1000, 1000)
    inner = _block("inner", 200, 200, 200, 800, 800, 800)
    late = _block("late", 500, 200, 200, 1500, 800, 800)
    _, vol = _compile((big, None), (inner, "self"), (late, "self"))
    assert vol["big"] == pytest.approx(1.0, abs=1e-6)
    assert vol["inner"] == pytest.approx(0.0, abs=1e-6)
    assert vol["late"] == pytest.approx(0.5 * 0.6 * 0.6, abs=1e-6)
