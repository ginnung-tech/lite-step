"""Every ``IfcBuildingStorey`` carries a Name, and naming it moves no GlobalId.

A named storey says ``storey:<leaf>``, its canonical name. The anonymous storey
(``Storey()`` with no name, or the one ``proj.add(...)`` creates) used to say
nothing, and a viewer's storey list showed a blank. It now says ``L1``, the label
its plan drawing already carried.

GlobalIds are made from names (``lite_step.ifc.stable_ids``), so the second half
is the one that matters to anything holding an id: the anonymous storey, and
every relationship that touches it, keep the ids they had before it was named.
"""
from __future__ import annotations

import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")

from lite_step.compiler.executor import normalize_project_to_meters  # noqa: E402
from lite_step.ifc.generator import generate_ifc  # noqa: E402
from lite_step.ifc.stable_ids import stabilise_global_ids  # noqa: E402
from lite_step.models import Box, Point, Project, Wall  # noqa: E402
from lite_step.models.project import Storey  # noqa: E402

P = Point


def _wall(name: str) -> Wall:
    wall = Wall(name=name)
    wall.add(Box(name="body", start=P(x=0, y=0, z=0), end=P(x=4000, y=200, z=2400)))
    return wall


def _anonymous() -> Project:
    proj = Project(name="house")
    proj.add(_wall("north"))
    return proj


def _two_named() -> Project:
    proj = Project(name="house")
    for leaf, elevation in (("ground", 0), ("first", 3000)):
        storey = Storey(name=leaf, elevation=elevation)
        storey.add(_wall("north"))
        proj.add_storey(storey)
    return proj


def _compile(proj: Project):
    res = generate_ifc(normalize_project_to_meters(proj), source_code="src")
    assert res.success, res.error
    return ifcopenshell.file.from_string(res.ifc_content)


def _storey_names(model) -> list:
    return sorted(s.Name for s in model.by_type("IfcBuildingStorey"))


def test_the_anonymous_storey_is_named_by_its_order():
    assert _storey_names(_compile(_anonymous())) == ["L1"]


def test_a_named_storey_keeps_its_canonical_name():
    assert _storey_names(_compile(_two_named())) == ["storey:first", "storey:ground"]


def test_the_storey_and_its_plan_drawing_share_the_name():
    model = _compile(_anonymous())
    plans = [a.Name for a in model.by_type("IfcAnnotation") if (a.Name or "").startswith("PLAN_")]
    if not plans:
        pytest.skip("this build emits no plan drawings")
    assert plans == ["PLAN_L1"]


def test_naming_the_anonymous_storey_moved_no_global_id():
    """Take the name away again and derive every id afresh: nothing changes.

    So each id in the file is the one a nameless storey gives, which is what
    the compiler wrote before the storey had a Name.
    """
    model = _compile(_anonymous())
    storey = model.by_type("IfcBuildingStorey")[0]
    storey.Name = None
    assert stabilise_global_ids(model) == {}


def test_the_check_above_can_fail():
    """Deriving ids WITH the name does move the storey's id: the guard is real."""
    model = _compile(_anonymous())
    storey = model.by_type("IfcBuildingStorey")[0]
    assert storey.GlobalId in stabilise_global_ids(model)
