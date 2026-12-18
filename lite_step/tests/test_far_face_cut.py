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
    shape = ifcopenshell.geom.create_shape(ifcopenshell.geom.settings(), item)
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
