"""A door or window in a wall is contained in the wall's storey, not aggregated under the wall (2026-12-04).

Lite-STEP made each door and window of a ``Wall`` a part of the wall
(``IfcRelAggregates``). ifcopenshell's default kernel, like other IFC readers,
cuts the holes of an aggregate out of its parts, so the door lost its leaves
and frame to its own opening: the villa's five interior doors were twenty
parts with no triangles. IFC has a relation that says a door sits in a wall's
hole, ``IfcRelFillsElement``, and expects the door in the storey beside the
wall, as other authoring tools write it.

Pinned here, read back with ifcopenshell:

* the door is in no ``IfcRelAggregates`` and is contained in the wall's storey;
* it still fills the wall's opening;
* ifcopenshell's default iterator gives every part of the door its triangles
  (on ``main`` it gave 0 of 12 for each);
* importing the file back gives the door once, under its wall's opening.
"""
from __future__ import annotations

import multiprocessing

import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")
import ifcopenshell.geom  # noqa: E402,F811
import ifcopenshell.util.element  # noqa: E402,F811
import ifcopenshell.validate  # noqa: E402,F811

from lite_step.compiler.executor import normalize_project_to_meters  # noqa: E402
from lite_step.ifc.generator import generate_ifc  # noqa: E402
from lite_step.ifc.normalizer import normalize_ifc  # noqa: E402
from lite_step.transpiler.reconstructor import reconstruct_litestep  # noqa: E402
from lite_step.models import Box, Door, Material, Point, Project, Wall, Window  # noqa: E402
from lite_step.models.project import Storey  # noqa: E402

P = Point
WOOD = Material(key="Timber_C24")


def _house():
    proj = Project(name="fills")
    ground = Storey(name="ground")
    wall = Wall(name="partition")
    wall.add(Box(name="body", start=P(x=0, y=0, z=0), end=P(x=4000, y=100, z=2600)))
    door = Door(name="inner", width=900, height=2100, style="hinged")
    door.add(Box(name="jamb_left", start=P(x=0, y=0, z=0), end=P(x=40, y=100, z=2100), material=WOOD),
             Box(name="jamb_right", start=P(x=860, y=0, z=0), end=P(x=900, y=100, z=2100), material=WOOD),
             Box(name="head", start=P(x=0, y=0, z=2060), end=P(x=900, y=100, z=2100), material=WOOD),
             Box(name="leaf", start=P(x=43, y=30, z=0), end=P(x=857, y=70, z=2057), material=WOOD))
    wall.anchor(door, along=1500)
    wall.anchor(Window(name="hatch", width=600, height=600), along=300, up=1200)
    ground.add(wall)
    proj.add_storey(ground)
    return proj


@pytest.fixture(scope="module")
def house():
    res = generate_ifc(normalize_project_to_meters(_house()), source_code="x = 1")
    assert res.success, res.error
    return res.ifc_content


@pytest.fixture(scope="module")
def model(house):
    return ifcopenshell.file.from_string(house)


def _one(model, cls, leaf):
    (found,) = [e for e in model.by_type(cls) if (e.Name or "").startswith(f"{cls[3:].lower()}:{leaf}:")]
    return found


def test_a_door_is_contained_in_the_storey_and_fills_the_wall_s_hole(model):
    wall, door, window = _one(model, "IfcWall", "partition"), _one(model, "IfcDoor", "inner"), _one(model, "IfcWindow", "hatch")
    storey = model.by_type("IfcBuildingStorey")[0]
    for fill in (door, window):
        assert not fill.Decomposes, f"{fill.Name} is a part of nothing"
        assert [rel.RelatingStructure for rel in fill.ContainedInStructure] == [storey], "it stands in the storey"
        (fills,) = fill.FillsVoids
        assert fills.RelatingOpeningElement.VoidsElements[0].RelatingBuildingElement == wall, "and in the wall's hole"
    assert not wall.IsDecomposedBy, "the wall has no parts"
    parts = ifcopenshell.util.element.get_decomposition(door)
    assert len(parts) == 4, "the door keeps its own parts"
    (contained,) = storey.ContainsElements
    assert list(contained.RelatedElements)[-2:] == [door, window], "after the products, in the order the walk meets them"


def test_ifcopenshell_s_default_iterator_gives_every_part_of_the_door_its_triangles(model):
    """A box is 12 triangles. On ``main`` every part of the door was 0: the kernel cut the wall's openings,
    the door's own among them, out of what it took to be parts of the wall."""
    triangles = {}
    iterator = ifcopenshell.geom.iterator(ifcopenshell.geom.settings(), model, max(1, multiprocessing.cpu_count() - 2))
    assert iterator.initialize()
    while True:
        shape = iterator.get()
        triangles[shape.id] = len(shape.geometry.faces) // 3
        if not iterator.next():
            break
    door = _one(model, "IfcDoor", "inner")
    parts = [p for p in ifcopenshell.util.element.get_decomposition(door) if p.Representation]
    assert {p.Name.split(":")[1]: triangles.get(p.id(), 0) for p in parts} == {"jamb_left": 12, "jamb_right": 12, "head": 12, "leaf": 12}
    assert triangles[_one(model, "IfcWall", "partition").id()] > 12, "and the wall still has its holes"


def test_the_file_is_valid_and_reads_back_with_the_door_once(model, house):
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(model, logger, express_rules=True)
    assert [str(s.get("message", "")).splitlines()[0] for s in logger.statements] == []
    elements = normalize_ifc(house)
    (wall,) = [e for e in elements if e.ifc_type == "IfcWall"]
    under_the_wall = [fill.name for opening in wall.children if opening.ifc_type == "IfcOpeningElement" for fill in opening.children]
    assert sorted(under_the_wall) == sorted([_one(model, "IfcDoor", "inner").Name, _one(model, "IfcWindow", "hatch").Name])
    code, _coverage = reconstruct_litestep(elements)
    assert code.count('id="door_inner_') == 1 and code.count('id="window_hatch_') == 1, "each is written once, under its wall"
    assert "wall_partition_storey_ground.add(" in next(line for line in code.splitlines() if 'id="door_inner_' in line)
