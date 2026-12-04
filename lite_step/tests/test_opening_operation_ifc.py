"""A compiled door or window says its size and how it opens (found 2026-12-02).

Before, every ``IfcDoor`` / ``IfcWindow`` was written with ``OverallWidth``,
``OverallHeight``, ``OperationType`` / ``PartitioningType`` all ``$``: a reader
that wants to move a door (the native app infers its motion from the IFC) had
to guess the size from the parts and the hinge from nothing. All four are
OPTIONAL in IFC4X3_ADD2, so the schema validator passed the empty file; only an
assertion that the compiler SAID it can catch the omission.

What is pinned here, read back with ifcopenshell:

* the size, in the file's length unit (metres), from the DSL's width/height;
* a door's ``swing`` + ``style`` as ``IfcDoorTypeOperationEnum``;
* a window's ``style`` as ``USERDEFINED`` partitioning with the DSL's word
  (``IfcWindowTypePartitioningEnum`` has no word for an operation);
* "does not open" (``Window(style="fixed")``) reaching the file;
* nothing stated -> ``NOTDEFINED``, including through derivation-by-call and a
  Product occurrence, which used to mark every field as stated;
* the GlobalIds did not move.
"""
from __future__ import annotations

import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")
import ifcopenshell.util.element  # noqa: E402,F811
import ifcopenshell.util.unit  # noqa: E402,F811
import ifcopenshell.validate  # noqa: E402,F811

from lite_step.compiler.executor import normalize_project_to_meters  # noqa: E402
from lite_step.ifc.generator import generate_ifc  # noqa: E402
from lite_step.ifc.opening_operation import (  # noqa: E402
    DOOR_OPERATIONS, door_operation, window_panels, window_partitioning,
)
from lite_step.models import Box, Door, Point, Product, Project, Wall, Window  # noqa: E402
from lite_step.models.project import Storey  # noqa: E402

P = Point

#: The GlobalIds :func:`_house` compiled to on ``main`` before this change.
#: The new attributes are not part of any id's derivation; this pins that.
PINNED_IDS = {
    "wall:south:storey:ground": "0bTSm6L_vGiQiX0NR95PJ$",
    "door:front:wall:south:storey:ground": "32nmvvUf9KvRuDtTMBKsyi",
    "door:back:wall:south:storey:ground": "1NvtteBgLGCQvw1WJoFwwW",
    "window:living:wall:south:storey:ground": "1CC5yHNU5MC9p$bYR1_k0_",
    "window:stair:wall:south:storey:ground": "2jlONH_h1Gsu9$_mKZ1xAH",
    "window:plain:wall:south:storey:ground": "3IEHu1HCDP1xLZMm0kHJ5e",
    "door:front:wall:south:storey:ground_void": "3gcpr1SXLG5PCrVf03mR_i",
    "window:stair:wall:south:storey:ground_void": "23dGYQTF9T69pPxXHQPnHJ",
}


def _house():
    proj = Project(name="openings")
    ground = Storey(name="ground")
    wall = Wall(name="south")
    wall.add(Box(name="body", start=P(x=0, y=0, z=0), end=P(x=9000, y=300, z=2700)))
    wall.anchor(Door(name="front", width=1000, height=2100, swing="right", style="hinged"), along=500)
    wall.anchor(Door(name="back", width=900, height=2050), along=2000)
    wall.anchor(Window(name="living", width=1400, height=1600, style="casement"), along=3500, up=800)
    wall.anchor(Window(name="stair", width=600, height=1200, style="fixed"), along=5500, up=900)
    wall.anchor(Window(name="plain", width=800, height=1000), along=7000, up=900)
    ground.add(wall)
    proj.add_storey(ground)
    return proj


def _compile(proj):
    res = generate_ifc(normalize_project_to_meters(proj), source_code="x = 1")
    assert res.success, res.error
    return ifcopenshell.file.from_string(res.ifc_content)


@pytest.fixture(scope="module")
def house():
    return _compile(_house())


def _by_name(model, cls, leaf):
    hits = [e for e in model.by_type(cls) if (e.Name or "").startswith(f"{cls[3:].lower()}:{leaf}:")]
    assert len(hits) == 1, [e.Name for e in model.by_type(cls)]
    return hits[0]


# --------------------------------------------------------------------------
# The compiled file
# --------------------------------------------------------------------------


def test_a_door_with_a_swing_says_its_operation_and_size(house):
    door = _by_name(house, "IfcDoor", "front")
    assert door.OperationType == "SINGLE_SWING_RIGHT"
    assert door.UserDefinedOperationType is None
    assert ifcopenshell.util.unit.calculate_unit_scale(house) == pytest.approx(1.0), "the file is in metres"
    assert door.OverallWidth == pytest.approx(1.0)
    assert door.OverallHeight == pytest.approx(2.1)


def test_a_window_with_a_style_says_it_in_the_user_defined_partitioning(house):
    window = _by_name(house, "IfcWindow", "living")
    assert window.PartitioningType == "USERDEFINED"
    assert window.UserDefinedPartitioningType == "casement"
    assert window.OverallWidth == pytest.approx(1.4)
    assert window.OverallHeight == pytest.approx(1.6)


def test_a_window_that_does_not_open_says_fixed(house):
    """It says so twice: ``fixed`` as the user-defined partitioning and ``FIXEDCASEMENT`` as its sash's
    panel operation. Both live on the window's type (since 2026-12-04), which IFC requires of the
    panel properties; once the window has a type, the partitioning is said there too."""
    window = _by_name(house, "IfcWindow", "stair")
    window_type = ifcopenshell.util.element.get_type(window)
    assert (window_type.PartitioningType, window_type.UserDefinedPartitioningType) == ("USERDEFINED", "fixed")
    assert (window.PartitioningType, window.UserDefinedPartitioningType) == (None, None)
    assert [(p.OperationType, p.PanelPosition) for p in window_type.HasPropertySets] == [("FIXEDCASEMENT", "MIDDLE")]
    assert window.OverallWidth == pytest.approx(0.6)


def test_nothing_stated_is_notdefined_not_the_dsl_default(house):
    """``Window.style`` defaults to ``fixed`` and ``Door.swing`` to ``left``:
    writing those would tell a reader every plain window is fixed shut and
    every plain door is left-hinged, which nobody said."""
    door = _by_name(house, "IfcDoor", "back")
    window = _by_name(house, "IfcWindow", "plain")
    assert (door.OperationType, door.UserDefinedOperationType) == ("NOTDEFINED", None)
    assert (window.PartitioningType, window.UserDefinedPartitioningType) == ("NOTDEFINED", None)
    assert door.OverallWidth == pytest.approx(0.9), "the size is stated even when the operation is not"


def test_the_doors_and_windows_break_no_express_rule(house):
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(house, logger, express_rules=True)
    issues = [str(s.get("message", "")).splitlines()[0] for s in logger.statements]
    assert issues == []


def test_global_ids_are_stable_and_unchanged():
    first = {e.Name: e.GlobalId for e in _compile(_house()).by_type("IfcRoot") if e.Name}
    second = {e.Name: e.GlobalId for e in _compile(_house()).by_type("IfcRoot") if e.Name}
    assert first == second
    assert {name: first.get(name) for name in PINNED_IDS} == PINNED_IDS


# --------------------------------------------------------------------------
# What counts as stated
# --------------------------------------------------------------------------


def test_a_derived_copy_states_only_what_its_template_stated_and_the_overrides():
    template = Door(name="t", width=900, height=2100, style="sliding")
    copy = template(name="c")
    assert door_operation(copy) == ("USERDEFINED", "sliding"), "swing was not stated"
    assert door_operation(template(name="d", swing="left")) == ("SLIDING_TO_LEFT", None)
    assert window_partitioning(Window(width=600, height=600)(name="w")) == ("NOTDEFINED", None)


def test_a_product_occurrence_keeps_notdefined():
    """Occurrences are made by derivation-by-call, which used to mark every
    field stated: every catalog window would have compiled as ``fixed``."""
    proj = Project(name="catalog")
    ground = Storey(name="ground")
    wall = Wall(name="south")
    wall.add(Box(name="body", start=P(x=0, y=0, z=0), end=P(x=6000, y=300, z=2700)))
    unit = Product(Window(width=1000, height=1200), name="unit_1000x1200")
    wall.anchor(unit.occurrence(name="a"), along=500, up=900)
    wall.anchor(unit.occurrence(name="b"), along=3000, up=900)
    ground.add(wall)
    proj.add_storey(ground)
    model = _compile(proj)
    windows = model.by_type("IfcWindow")
    assert len(windows) == 2
    (window_type,) = model.by_type("IfcWindowType")
    assert (window_type.PartitioningType, window_type.UserDefinedPartitioningType) == ("NOTDEFINED", None)
    assert {(w.PartitioningType, w.UserDefinedPartitioningType) for w in windows} == {(None, None)}, "it is said on the type"
    assert {round(w.OverallWidth * 1000) for w in windows} == {1000}


def test_a_product_says_how_it_opens_on_its_type_not_its_occurrences():
    """IFC4X3_ADD2 on IfcDoor / IfcWindow: the occurrence's OperationType "shall only be used, if no type object
    is assigned". A Product has a type, so a catalog door's swing is said there, once, and its occurrences carry
    none (found in review, 2026-12-02: the type said NOTDEFINED while each occurrence said SINGLE_SWING_RIGHT)."""
    proj = Project(name="catalog")
    ground = Storey(name="ground")
    wall = Wall(name="south")
    wall.add(Box(name="body", start=P(x=0, y=0, z=0), end=P(x=6000, y=300, z=2700)))
    door = Product(Door(width=900, height=2100, swing="right", style="hinged"), name="door_900")
    pane = Product(Window(width=1000, height=1200, style="casement"), name="casement_1000")
    wall.anchor(door.occurrence(name="a"), along=500)
    wall.anchor(door.occurrence(name="b"), along=2000)
    wall.anchor(pane.occurrence(name="w"), along=4000, up=900)
    ground.add(wall)
    proj.add_storey(ground)
    model = _compile(proj)
    (door_type,) = model.by_type("IfcDoorType")
    (window_type,) = model.by_type("IfcWindowType")
    assert (door_type.OperationType, door_type.UserDefinedOperationType) == ("SINGLE_SWING_RIGHT", None)
    assert (window_type.PartitioningType, window_type.UserDefinedPartitioningType) == ("USERDEFINED", "casement")
    assert {(d.OperationType, d.UserDefinedOperationType) for d in model.by_type("IfcDoor")} == {(None, None)}
    assert {(w.PartitioningType, w.UserDefinedPartitioningType) for w in model.by_type("IfcWindow")} == {(None, None)}
    assert {round(d.OverallWidth * 1000) for d in model.by_type("IfcDoor")} == {900}, "the size stays on each occurrence"
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(model, logger, express_rules=True)
    assert not logger.statements, logger.statements[:3]


@pytest.mark.parametrize(("style", "swing"), sorted(DOOR_OPERATIONS))
def test_every_stated_door_operation_is_an_ifc_word(style, swing):
    enum = ifcopenshell.schema_by_name("IFC4X3_ADD2").declaration_by_name("IfcDoorTypeOperationEnum")
    word, user = door_operation(Door(width=900, height=2100, style=style, swing=swing))
    assert word in enum.enumeration_items()
    assert word not in ("USERDEFINED", "NOTDEFINED") and user is None


def test_a_door_word_ifc_does_not_have_is_userdefined():
    assert door_operation(Door(width=900, height=2100, style="revolving", swing="left")) == (
        "USERDEFINED", "revolving left")
    assert door_operation(Door(width=900, height=2100, swing="double")) == ("DOUBLE_DOOR_SINGLE_SWING", None)


# --------------------------------------------------------------------------
# How each sash moves, on the window's type (IfcWindowPanelProperties)
# --------------------------------------------------------------------------


def _casements():
    proj = Project(name="casements")
    ground = Storey(name="ground")
    wall = Wall(name="south")
    wall.add(Box(name="body", start=P(x=0, y=0, z=0), end=P(x=9000, y=300, z=2700)))
    wall.anchor(Window(name="left", width=600, height=1200, style="casement", swing="left"), along=300, up=900)
    wall.anchor(Window(name="right", width=600, height=1200, style="casement", swing="right"), along=1300, up=900)
    wall.anchor(Window(name="pair", width=1200, height=1200, style="casement", swing="double", panes=2), along=2300, up=900)
    wall.anchor(Window(name="unsaid", width=600, height=1200, style="casement"), along=4000, up=900)
    wall.anchor(Window(name="awning", width=600, height=600, style="awning"), along=5000, up=1500)
    wall.anchor(Window(name="band", width=1800, height=600, style="sliding", panes=3), along=6000, up=1500)
    ground.add(wall)
    proj.add_storey(ground)
    return proj


@pytest.fixture(scope="module")
def casements():
    return _compile(_casements())


def _panels(model, leaf):
    window = _by_name(model, "IfcWindow", leaf)
    window_type = ifcopenshell.util.element.get_type(window)
    if window_type is None:
        return None
    return [(p.OperationType, p.PanelPosition) for p in window_type.HasPropertySets if p.is_a("IfcWindowPanelProperties")]


def test_a_casement_s_stated_hand_is_its_sash_s_operation_on_its_type(casements):
    """The motion contract reads ``SIDEHUNGLEFTHAND`` as hinged at the sash's low-X edge, seen looking along
    local +Y (from outside): the low end of ``along``, which is where ``swing='left'`` puts the hinge."""
    assert _panels(casements, "left") == [("SIDEHUNGLEFTHAND", "MIDDLE")]
    assert _panels(casements, "right") == [("SIDEHUNGRIGHTHAND", "MIDDLE")]
    assert _panels(casements, "pair") == [("SIDEHUNGLEFTHAND", "LEFT"), ("SIDEHUNGRIGHTHAND", "RIGHT")], \
        "two sashes, each hinged at its outer edge"
    window = _by_name(casements, "IfcWindow", "left")
    window_type = ifcopenshell.util.element.get_type(window)
    assert window_type.Name == f"{window.Name}:type", "a window of its own gets a type of its own, named after it"
    assert (window_type.PredefinedType, window_type.PartitioningType, window_type.UserDefinedPartitioningType) == \
        ("WINDOW", "USERDEFINED", "casement")


def test_a_hand_nobody_stated_and_an_awning_are_left_unsaid(casements):
    """A casement without a stated ``swing`` has no hand that is a fact. An awning opens out, and IFC's
    ``TOPHUNG`` opens towards +Y, into the room: neither is written, and neither window gets a type."""
    assert _panels(casements, "unsaid") is None and _panels(casements, "awning") is None
    window = _by_name(casements, "IfcWindow", "unsaid")
    assert (window.PartitioningType, window.UserDefinedPartitioningType) == ("USERDEFINED", "casement"), "as before"


def test_every_sash_of_a_sliding_band_slides_and_the_file_is_valid(casements):
    assert _panels(casements, "band") == [("SLIDINGHORIZONTAL", "LEFT"), ("SLIDINGHORIZONTAL", "MIDDLE"), ("SLIDINGHORIZONTAL", "RIGHT")]
    enum = ifcopenshell.schema_by_name("IFC4X3_ADD2").declaration_by_name("IfcWindowPanelOperationEnum")
    assert {op for leaf in ("left", "right", "pair", "band") for op, _at in _panels(casements, leaf)} <= set(enum.enumeration_items())
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(casements, logger, express_rules=True)
    assert [str(s.get("message", "")).splitlines()[0] for s in logger.statements] == []


def test_a_product_s_windows_share_their_panels_on_the_one_type():
    proj = Project(name="catalog")
    ground = Storey(name="ground")
    wall = Wall(name="south")
    wall.add(Box(name="body", start=P(x=0, y=0, z=0), end=P(x=6000, y=300, z=2700)))
    unit = Product(Window(width=1000, height=1200, style="casement", swing="right"), name="casement_1000")
    wall.anchor(unit.occurrence(name="a"), along=500, up=900)
    wall.anchor(unit.occurrence(name="b"), along=3000, up=900)
    ground.add(wall)
    proj.add_storey(ground)
    model = _compile(proj)
    (window_type,) = model.by_type("IfcWindowType")
    assert window_type.Name == "casement_1000"
    assert [(p.OperationType, p.PanelPosition) for p in window_type.HasPropertySets
            if p.is_a("IfcWindowPanelProperties")] == [("SIDEHUNGRIGHTHAND", "MIDDLE")], "once, on the type both share"


def test_a_window_s_swing_is_checked_when_it_is_written():
    with pytest.raises(ValueError, match="hinged 'left', 'right' or 'double'"):
        Window(width=600, height=600, style="casement", swing="up")
    with pytest.raises(ValueError, match="give panes=2"):
        Window(width=600, height=600, style="casement", swing="double")
    assert window_panels(Window(width=600, height=600, style="casement", swing="right")) == [("SIDEHUNGRIGHTHAND", "MIDDLE")]
    assert window_panels(Window(width=600, height=600, swing="right")) == [], "a hand with no style says nothing a panel can"
