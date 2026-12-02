"""How a ``Door`` or ``Window`` opens, in IFC 4.3's own words.

IFC4X3_ADD2 puts the operation on the occurrence itself:

* ``IfcDoor.OperationType`` (``IfcDoorTypeOperationEnum``) with
  ``UserDefinedOperationType`` beside it;
* ``IfcWindow.PartitioningType`` (``IfcWindowTypePartitioningEnum``) with
  ``UserDefinedPartitioningType`` beside it.

Only what the author STATED is mapped. A field left at its DSL default says
nothing, so it writes ``NOTDEFINED``: a reader (the native app infers how a
door moves from these) must be able to tell a stated hinge from a guess. A
stated value IFC has no word for is ``USERDEFINED`` with the DSL's word in the
user-defined attribute.

The window enum describes how the window is DIVIDED into panels, not how a
panel moves, so none of the DSL's window styles (``fixed``, ``casement``,
``sliding``, ``awning``) has a member in it: every stated style is
``USERDEFINED`` with the style's word. IFC's word for an operation,
``IfcWindowPanelOperationEnum`` (``FIXEDCASEMENT`` for a window that does not
open), lives on ``IfcWindowPanelProperties``, which ADD2's ``ApplicableToType``
rule allows only on an ``IfcWindowType``, never on the occurrence.
"""

from __future__ import annotations

from typing import Optional, Tuple

NOTDEFINED = "NOTDEFINED"
USERDEFINED = "USERDEFINED"

#: ``(Door.style, Door.swing)`` -> ``IfcDoorTypeOperationEnum``. ``left`` and
#: ``right`` are the hand IFC names (the side the hinges or the slide go to);
#: ``double`` is two leaves. ADD2 spells the two-leaf members ``DOUBLE_DOOR_*``.
DOOR_OPERATIONS = {
    ("hinged", "left"): "SINGLE_SWING_LEFT",
    ("hinged", "right"): "SINGLE_SWING_RIGHT",
    ("hinged", "double"): "DOUBLE_DOOR_SINGLE_SWING",
    ("sliding", "left"): "SLIDING_TO_LEFT",
    ("sliding", "right"): "SLIDING_TO_RIGHT",
    ("sliding", "double"): "DOUBLE_DOOR_SLIDING",
    ("folding", "left"): "FOLDING_TO_LEFT",
    ("folding", "right"): "FOLDING_TO_RIGHT",
    ("folding", "double"): "DOUBLE_DOOR_FOLDING",
}


def _stated(element, field: str) -> bool:
    """Whether the author wrote ``field``, as opposed to taking its default."""
    return field in getattr(element, "model_fields_set", set())


def door_operation(door) -> Tuple[str, Optional[str]]:
    """``(OperationType, UserDefinedOperationType)`` for a ``Door``.

    The hand comes only from a stated ``swing``: the default ``left`` is a
    default, not a fact, so a door that states only its ``style`` keeps the
    style as a user-defined word rather than a guessed hand. A stated
    ``swing`` with no ``style`` is the DSL's default ``hinged``: a door that
    swings is hinged.
    """
    has_swing, has_style = _stated(door, "swing"), _stated(door, "style")
    if not (has_swing or has_style):
        return NOTDEFINED, None
    if not has_swing:
        return USERDEFINED, door.style
    word = DOOR_OPERATIONS.get((door.style, door.swing))
    if word is not None:
        return word, None
    return USERDEFINED, f"{door.style} {door.swing}"


def window_partitioning(window) -> Tuple[str, Optional[str]]:
    """``(PartitioningType, UserDefinedPartitioningType)`` for a ``Window``."""
    if not _stated(window, "style"):
        return NOTDEFINED, None
    return USERDEFINED, window.style
