"""An end trim keeps the shoulders of a narrow joint and removes the stub."""
import numpy as np
import pytest

from lite_step import compile_main
from lite_step.compiler.displacement import DisplacementError, apply_displacement
from lite_step.compiler.executor import normalize_project_to_meters
from lite_step.models import Beam, Box, Material, Point, Project, Sweep


def box(name, a, b, y=-50, top=50):
    return Box(name=name, start=Point(x=a, y=y, z=-50), end=Point(x=b, y=top, z=50))


def joint(retain="start", reverse=False, narrow=False):
    project = Project(name="corner")
    target = Beam(name="beam").add(box("timber", *((1200, 0) if reverse else (0, 1200))))
    cutter = box("cross", 900, 1100, -25 if narrow else -200, 25 if narrow else 200)
    project.add(target)
    project.add(cutter, carve="cut", target=target, retain=retain)
    return project


@pytest.mark.parametrize("retain,reverse,length", [("start", False, 0.9), ("end", False, 0.1), ("start", True, 0.1)])
def test_ifc_removes_the_stub(tmp_path, retain, reverse, length):
    import ifcopenshell
    import ifcopenshell.geom

    path = tmp_path / "model.py"
    path.write_text("# test")
    compile_main(result=joint(retain, reverse), source_path=str(path))
    model = ifcopenshell.open(str(tmp_path / "output.ifc"))
    assert len(model.by_type("IfcHalfSpaceSolid")) == 1
    item = next(x for x in model.by_type("IfcProduct") if "timber" in (x.Name or ""))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    shape = ifcopenshell.geom.create_shape(settings, item)
    assert np.ptp(np.array(shape.geometry.verts).reshape(-1, 3)[:, 0]) == pytest.approx(length)


def test_partial_width_keeps_shoulders_and_clip_is_idempotent():
    project = normalize_project_to_meters(joint(narrow=True))
    apply_displacement(project)
    apply_displacement(project)
    body = project.storeys[0].elements[0]._elements[0]
    assert len(body._cuts) == len(body._clips) == 1
    assert body._clips[0].origin.x == pytest.approx(1.1)


def test_diagonal_cutter_and_unrelated_pair():
    p = Project(name="test")
    a = box("a", 0, 1200)
    other = box("other", 0, 1200, 100, 150)
    p.add(a, other)
    b = Sweep(name="diagonal", path=[Point(x=500, y=-500, z=0), Point(x=1500, y=500, z=0)],
              material=Material(key="Timber_C24", profile_mm=(45, 195)))
    p.add(b, carve="cut", target=a, retain="start")
    a, other, _ = apply_displacement(normalize_project_to_meters(p)).storeys[0].elements
    assert a._clips[0].normal == pytest.approx([2 ** -0.5, -(2 ** -0.5), 0])
    assert not other._clips and other._cuts


@pytest.mark.parametrize("start,end", [(1200, 1500), (1100, 1400), (-100, 100)])
def test_no_through_crossing(start, end):
    p = Project(name="test")
    a = box("a", 0, 1200)
    p.add(a)
    p.add(box("b", start, end), carve="cut", target=a, retain="start")
    with pytest.raises(DisplacementError, match="centreline"):
        apply_displacement(normalize_project_to_meters(p))


def test_explicit_target_and_end_required():
    p = Project(name="test")
    a = box("a", 0, 1200)
    p.add(a)
    with pytest.raises(ValueError, match="retain"):
        p.add(box("b", 900, 1100), carve="cut", target=a)
    with pytest.raises(ValueError, match="earlier"):
        p.add(box("b", 900, 1100), carve="cut", retain="end")


def test_disabled_pair_cannot_trim():
    p = Project(name="test")
    a = box("a", 0, 1200)
    p.add(a, carve="none")
    with pytest.raises((ValueError, DisplacementError)):
        p.add(box("b", 900, 1100), carve="cut", target=a, retain="start")
        apply_displacement(normalize_project_to_meters(p))


def point(x, y=0, z=0):
    return Point(x=x, y=y, z=z)


def mesh_box(name, x0, x1, width):
    from lite_step.compiler.displacement import _box_mesh
    from lite_step.models import Mesh

    v, f = _box_mesh(x0, -width, -width, x1, width, width)
    return Mesh(name=name, vertices=[point(*map(int, row)) for row in v],
                faces=f.tolist(), is_watertight=True)


def section(kind, target=False):
    from lite_step.models import Bar, Extrude, Pipe, Point2D, Revolve

    name = "timber" if target else "joint"
    x0, x1, r = (0, 1200, 40) if target else (900, 1100, 200)
    axis = [point(0), point(1200)] if target else [point(1000, -200), point(1000, 200)]
    if kind == "mesh":
        return mesh_box(name, x0, x1, r)
    if kind == "box":
        return box(name, x0, x1, -r, r)
    if kind == "extrude":
        return Extrude(name=name, thickness=2*r, contour=[point(x0,-r,-r), point(x1,-r,-r),
                                                           point(x1,r,-r), point(x0,r,-r)])
    radius = 30 if target else 100
    if kind == "pipe":
        return Pipe(name=name, path=axis, radius=radius)
    if kind == "bar":
        return Bar(name=name, path=axis, diameter=32)
    if kind == "revolve":
        return Revolve(name=name, path=axis, profile=[Point2D(x=a, y=b) for a,b in
                       [(0,0), (radius,0), (radius,1200 if target else 400), (0,1200 if target else 400)]])
    if kind == "sweep":
        return Sweep(name=name, path=axis, profile=[Point2D(x=a, y=b) for a,b in
                     [(-radius,-radius), (radius,-radius), (radius, radius), (-radius, radius)]])
    raise AssertionError(kind)


@pytest.mark.parametrize("host,tool", [(k, "box") for k in ("bar","pipe","mesh","extrude","revolve","sweep")]
                         + [("box", k) for k in ("bar","pipe","mesh","extrude","revolve","sweep")]
                         + [("mesh","mesh")])
def test_geometry_roundtrip(tmp_path, host, tool):
    import ifcopenshell
    import ifcopenshell.geom

    p = Project(name="joint")
    a = section(host, True)
    p.add(a)
    p.add(section(tool), carve="cut", target=a, retain="start", cut_axis=(point(0), point(1200)))
    path = tmp_path / "model.py"
    path.write_text("# test")
    compile_main(result=p, source_path=str(path))
    model = ifcopenshell.open(str(tmp_path / "output.ifc"))
    item = next(x for x in model.by_type("IfcProduct") if "timber" in (x.Name or ""))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    shape = ifcopenshell.geom.create_shape(settings, item)
    span = np.ptp(np.array(shape.geometry.verts).reshape(-1, 3)[:, 0])
    if tool in ("bar", "pipe", "revolve"):
        assert span == pytest.approx(1.016 if tool == "bar" else 1.1, abs=0.002)
    else:
        assert span == pytest.approx(0.9, abs=1e-4)


def test_compound_and_vertical_sweep_exit():
    p = Project(name="joint")
    a = section("pipe", True)
    p.add(a)
    tool = section("sweep")
    tool.path = [point(1000, 0, -250), point(1000, 0, 250)]
    p.add(Beam(name="cutter").add(box("near", 500, 600), tool),
          carve="cut", target=a, retain="start")
    body = apply_displacement(normalize_project_to_meters(p)).storeys[0].elements[0]
    assert body._clips[0].origin.x == pytest.approx(1.1)


def test_two_trims_and_clipped_tool():
    from lite_step.models import HalfSpace
    p = Project(name="joint")
    a = box("timber", 0, 2000)
    p.add(a)
    b = box("right", 1600, 1800)
    b._clips.append(HalfSpace(origin=point(1750), normal=(1, 0, 0), overrun=0))
    p.add(b, carve="cut", target=a, retain="start")
    p.add(box("left", 200, 300), carve="cut", target=a, retain="end")
    body = apply_displacement(normalize_project_to_meters(p)).storeys[0].elements[0]
    assert [clip.origin.x for clip in body._clips] == pytest.approx([1.75, 0.2])


def test_mesh_requires_axis_and_manifold():
    p = Project(name="joint")
    a = section("mesh", True)
    p.add(a)
    p.add(section("box"), carve="cut", target=a, retain="start")
    with pytest.raises(DisplacementError, match="cut_axis"):
        apply_displacement(normalize_project_to_meters(p))
    p = Project(name="joint")
    a = section("box", True)
    p.add(a)
    mesh = section("mesh")
    mesh.faces.pop()
    p.add(mesh, carve="cut", target=a, retain="start")
    with pytest.raises(DisplacementError, match="closed"):
        apply_displacement(normalize_project_to_meters(p))


@pytest.mark.parametrize("retain,expected", [("start", 0.9), ("end", 1.1)])
def test_reversed_sweep_uses_authored_path_order(retain, expected):
    project = Project(name="reversed")
    a = section("sweep", True)
    a.path.reverse()
    project.add(a)
    project.add(section("box"), carve="cut", target=a, retain=retain)
    body = apply_displacement(normalize_project_to_meters(project)).storeys[0].elements[0]
    assert body._clips[0].origin.x == pytest.approx(expected)


def test_off_axis_pipe_exit_uses_the_cylinder_tangent():
    p = Project(name="joint")
    a = section("box", True)
    p.add(a)
    p.add(section("pipe"), carve="cut", target=a, retain="start",
          cut_axis=(point(0, 0, 30), point(1200, 0, 30)))
    clip = apply_displacement(normalize_project_to_meters(p)).storeys[0].elements[0]._clips[0]
    assert clip.origin.x == pytest.approx(1 + np.sqrt(0.1**2 - 0.03**2))
    assert clip.normal == pytest.approx([np.sqrt(0.91), 0, 0.3])
