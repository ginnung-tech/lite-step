"""A round bar that only TOUCHES an opening is named at compile.

Found on ``examples/08_murermestervilla.py``: the front door opened in the brick
leaf and not in the concrete core behind it. Every relation was right (one
``IfcOpeningElement`` per leaf, an ``IfcRelVoidsElement`` on the core), but one
12 mm bar course sat with its underside exactly on the door head. A cylinder
tangent to a cutting face is the contact OpenCASCADE cannot cut, and
IfcOpenShell then drops the whole opening from the host that carves the bar:
the core meshed solid from sill to head. Moving the bar 1 mm either way, or the
head 1 mm, cut it.

The compiler cannot move the author's bar or door, so it names the pair:
``frames.VoidPrism.tangent_faces`` finds the contact and the generator warns on
both opening paths (a body-less assembly's leaves, a wall with its own body).
"""
from __future__ import annotations

import logging

import pytest

from lite_step.compiler.executor import normalize_project_to_meters, validate_project_report
from lite_step.compiler.frames import VoidPrism
from lite_step.models import Bar, Box, Door, Point, Project, Wall

_RUN, _H, _DOOR_H = 4000, 2900, 2200
_R = 6                                   # a 12 mm bar


def _bar(z: int, name: str = "x_04") -> Bar:
    """A horizontal bar along the whole core at height ``z`` (centre)."""
    return Bar(path=[Point(x=50, y=-240, z=z), Point(x=_RUN - 50, y=-240, z=z)],
               diameter=12, name=name)


def _assembly(bar_z: int) -> Wall:
    """The villa's shape: a body-less wall over a concrete core with a bar in
    it and a brick leaf, one door through both."""
    core = Wall(name="core")
    core.add(Box(start=Point(x=0, y=-330, z=0), end=Point(x=_RUN, y=-150, z=_H)))
    core.add(_bar(bar_z))
    leaf = Wall(name="leaf")
    leaf.add(Box(start=Point(x=0, y=-150, z=0), end=Point(x=_RUN, y=0, z=_H)))
    wall = Wall(name="south")
    wall.add(core, leaf)
    wall.opening(Door(name="front", width=1100, height=_DOOR_H), along_center=2000, up=0)
    return wall


def _bodied(bar_z: int) -> Wall:
    wall = Wall(name="core")
    wall.add(Box(start=Point(x=0, y=-330, z=0), end=Point(x=_RUN, y=-150, z=_H)))
    wall.add(_bar(bar_z))
    wall.opening(Door(name="front", width=1100, height=_DOOR_H), along_center=2000, up=0)
    return wall


def _compile(element, caplog) -> list:
    from lite_step.ifc.generator import generate_ifc

    proj = Project(name="tangent-bar")
    proj.add(element)
    assert validate_project_report(proj).errors == []
    with caplog.at_level(logging.WARNING, logger="lite_step.ifc.generator"):
        result = generate_ifc(normalize_project_to_meters(proj) or proj)
    assert result.success, result.error
    return [r.getMessage() for r in caplog.records if "tangent" in r.getMessage()]


@pytest.mark.parametrize("build", [_assembly, _bodied], ids=["assembly", "bodied"])
def test_a_bar_on_the_door_head_is_named(build, caplog):
    warnings = _compile(build(_DOOR_H + _R), caplog)
    assert len(warnings) == 1, warnings
    assert "bar:x_04" in warnings[0] and "head" in warnings[0] and "front" in warnings[0]


@pytest.mark.parametrize("bar_z", [_DOOR_H + _R + 1, _DOOR_H + _R - 1, 1000, 2600])
def test_a_bar_that_crosses_or_clears_the_door_is_not(bar_z, caplog):
    assert _compile(_assembly(bar_z), caplog) == []


def test_tangent_faces_reads_every_face():
    # 1.0 wide (x), 0.5 deep (y), 2.0 high, from the origin.
    prism = VoidPrism(corners=((0, 0, 0), (1, 0, 0), (1, 0.5, 0), (0, 0.5, 0)), height=2.0)
    r = 0.006
    along_x = lambda y, z: [(-1, y, z), (2, y, z)]                     # noqa: E731
    assert prism.tangent_faces(along_x(0.25, 2.0 + r), r) == ["head"]
    assert prism.tangent_faces(along_x(0.25, -r), r) == ["sill"]
    assert prism.tangent_faces(along_x(0.5 + r, 1.0), r) == ["face"]
    assert prism.tangent_faces([(1 + r, 0.25, -1), (1 + r, 0.25, 3)], r) == ["jamb"]
    # crossing, clearing, or touching beside the face (not over it): no contact
    assert prism.tangent_faces(along_x(0.25, 2.0), r) == []
    assert prism.tangent_faces(along_x(0.25, 2.0 + 2 * r), r) == []
    assert prism.tangent_faces(along_x(0.9, 2.0 + r), r) == []
    # a bar crossing the head plane at an angle is not tangent
    assert prism.tangent_faces([(0.5, 0.25, 1.0), (0.5, 0.25 + 1, 3.0)], r) == []
