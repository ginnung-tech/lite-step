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
from lite_step.models import Box, Element, Mesh, Point, Project, Site, Wall, Window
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


# ── a hole through a mesh part is cut by the compiler ────────────────────────

def _host_with_two_leaves(host):
    """Two slabs of mesh 4 m apart, as two sides of a shell: 2.0 x 0.3 x 2.0 m each."""
    host.add(_block("near", 0, 0, 0, 2000, 300, 2000))
    host.add(_block("far", 0, 4000, 0, 2000, 4300, 2000))
    return host


def _volumes_of(host):
    proj = Project(name="holes")
    storey = Storey(name="ground", elevation=0)
    storey.add(host)
    proj.add_storey(storey)
    proj = normalize_project_to_meters(proj)
    apply_displacement(proj)
    found = {}

    def walk(e):
        if type(e).__name__ == "Mesh":
            found[e.name] = _volume_m3(e)
        for c in getattr(e, "_elements", None) or []:
            walk(c)

    for e in proj.storeys[0].elements:
        walk(e)
    return found


def test_a_void_on_a_container_is_cut_out_of_the_mesh_parts_it_crosses():
    shell = _host_with_two_leaves(Wall(name="shell"))
    # a 1.0 x 1.0 m hole through the near leaf only
    shell.void(Box(start=Point(x=500, y=-100, z=500), end=Point(x=1500, y=400, z=1500)))
    vol = _volumes_of(shell)
    assert vol["near"] == pytest.approx(1.2 - 0.3, abs=1e-6)
    assert vol["far"] == pytest.approx(1.2, abs=1e-6)


def test_an_opening_on_a_wall_of_mesh_parts_is_cut_out_of_them():
    wall = Wall(name="facade")
    wall.add(_block("leaf", 0, 0, 0, 2000, 300, 2000))
    wall.opening(Window(name="w", width=1000, height=1000), along=500, up=500)
    vol = _volumes_of(wall)
    assert vol["leaf"] == pytest.approx(1.2 - 0.3, abs=1e-6)


def test_a_mesh_part_added_with_carve_none_stands_in_the_hole():
    shell = Wall(name="shell")
    shell.add(_block("cut", 0, 0, 0, 2000, 300, 2000))
    shell.add(_block("kept", 0, 0, 2000, 2000, 300, 4000), carve="none")
    shell.void(Box(start=Point(x=500, y=-100, z=500), end=Point(x=1500, y=400, z=3500)))
    vol = _volumes_of(shell)
    assert vol["cut"] == pytest.approx(1.2 - 1.0 * 0.3 * 1.5, abs=1e-6)
    assert vol["kept"] == pytest.approx(1.2, abs=1e-6)


def _wrapped(*adds):
    """Each ``(mesh, carve)`` in an ``Element`` wrapper of its own, added to the storey in order (the L4 trial's
    arrangement, 2026-12-13). Returns ``{name: volume in m3}``."""
    proj = Project(name="meshes")
    storey = Storey(name="ground", elevation=0)
    for mesh, carve in adds:
        wrapper = Element(ifc_class="IfcBuildingElementProxy", name=f"w_{mesh.name}").add(mesh)
        storey.add(wrapper, **({} if carve is None else {"carve": carve}))
    proj.add_storey(storey)
    proj = normalize_project_to_meters(proj)
    apply_displacement(proj)
    return {m.name: _volume_m3(m) for w in proj.storeys[0].elements for m in w._elements}


def test_meshes_in_wrappers_of_their_own_carve_by_tree_order():
    """What agents/dsl-reference.md tells an agent to use to cut one mesh by another."""
    lower, upper = _crossing()
    vol = _wrapped((lower, None), (upper, None))
    assert vol["lower"] == pytest.approx(WHOLE - SHARED, abs=1e-6) and vol["upper"] == pytest.approx(WHOLE, abs=1e-6)
    lower, upper = _crossing()
    vol = _wrapped((lower, None), (upper, "self"))
    assert vol["lower"] == pytest.approx(WHOLE, abs=1e-6) and vol["upper"] == pytest.approx(WHOLE - SHARED, abs=1e-6)


def test_a_meshs_own_difference_cuts_it_whatever_its_carve_flag():
    """A boolean the author wrote is not the inferred carve: ``carve="none"`` exempts a mesh from being cut by
    OTHER meshes, never from its own ``.difference()``. It used to cut nothing there, and say nothing (the L4
    trial was told to sculpt with it, and both meshes stayed whole)."""
    for carve in (None, "none", "self"):
        lower, upper = _crossing()
        lower.difference(_block("cutter", 800, 0, 200, 1200, 2000, 600))
        vol = _wrapped((lower, carve), (upper, "none"))
        assert vol["lower"] == pytest.approx(WHOLE - SHARED, abs=1e-6), carve
        assert vol["upper"] == pytest.approx(WHOLE, abs=1e-6), "the cutter is consumed, the other mesh untouched"
    lower, upper = _crossing()
    lower.difference(_block("cutter", 800, 0, 200, 1200, 2000, 600))
    _, vol = _compile((lower, "none"))
    assert vol["lower"] == pytest.approx(WHOLE - SHARED, abs=1e-6), "bare under a storey too"
    from pathlib import Path
    doc = (Path(__file__).resolve().parents[2] / "agents" / "dsl-reference.md").read_text(encoding="utf-8")
    assert "`.difference()` on a mesh does not cut outside a `Site`" not in doc
    assert "A mesh's own `.difference()` always cuts it" in doc


def test_carve_none_still_keeps_a_mesh_whole_against_other_meshes():
    """The flag keeps its meaning for the inferred walk: a later overlapping mesh does not carve it."""
    lower, upper = _crossing()
    vol = _wrapped((lower, "none"), (upper, None))
    assert vol["lower"] == pytest.approx(WHOLE, abs=1e-6) and vol["upper"] == pytest.approx(WHOLE, abs=1e-6)
    lower, upper = _crossing()
    _, vol = _compile((lower, "none"), (upper, None))
    assert vol["lower"] == pytest.approx(WHOLE, abs=1e-6) and vol["upper"] == pytest.approx(WHOLE, abs=1e-6)


def test_a_placed_subtree_elsewhere_does_not_drop_a_world_meshs_own_difference():
    """The fold read the pairing walk's last frame only: one placed element anywhere in the model, and every
    world-frame mesh's own ``.difference()`` was dropped without a word."""
    from lite_step.models import Point, Transform
    lower, _ = _crossing()
    lower.difference(_block("cutter", 800, 0, 200, 1200, 2000, 600))
    proj = Project(name="meshes")
    storey = Storey(name="ground", elevation=0)
    holder = Element(ifc_class="IfcBuildingElementProxy", name="holder")
    holder.add(lower)
    placed = Element(ifc_class="IfcBuildingElementProxy", name="placed",
                     placement=Transform(origin=Point(x=9000, y=0, z=0)))
    placed.add(_block("elsewhere", 0, 0, 0, 400, 400, 400))
    storey.add(holder)
    storey.add(placed)
    proj.add_storey(storey)
    proj = normalize_project_to_meters(proj)
    apply_displacement(proj)
    vol = {e.name: _volume_m3(e) for top in proj.storeys[0].elements for e in top._elements}
    assert vol["lower"] == pytest.approx(WHOLE - SHARED, abs=1e-6)
    assert vol["elsewhere"] == pytest.approx(0.064, abs=1e-6)
