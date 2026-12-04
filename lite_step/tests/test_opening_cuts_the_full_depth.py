"""A container's ``.opening()`` cuts through EVERY layer, the innermost included.

A body-less container's opening frame is built on the bounds of what it
aggregates, and the hole is cut to that frame's depth. Layers spelled as
contour ``Extrude``s carry only their contour: each one's far face lies
``thickness`` along its normal. Bounded by their points, a gable of three
inward-extruded triangles measured 328 mm of its 353, so every window cut
through it stopped 25 mm short. The drywall, and a sliver of every stud,
stood in the glass.

The fixture below is that gable, made square: three layers along a 6 m run.
Each contour sits on the layer's OUTER face, at y = 0, -100 and -300, and is
extruded inward (-y). The innermost layer, y[-400, -300], is the one that
bounding by points misses.
"""

from __future__ import annotations

import numpy as np
import pytest

from lite_step.compiler import frames
from lite_step.compiler.executor import normalize_project_to_meters, validate_project_report
from lite_step.models import Element, Extrude, Point, Project, Window

ifcopenshell = pytest.importorskip("ifcopenshell")

_RUN, _H = 6000, 2700
#: ``(name, outer face y, thickness)``: each contour on its outer face, extruded inward.
_LAYERS = (("outer", 0, 100), ("core", -100, 200), ("inner", -300, 100))
_W, _HT, _ALONG, _UP = 1200, 1400, 4200, 900


def _layer(name: str, y: int, thickness: int) -> Extrude:
    # Wound so the Newell normal is -y: the extrusion runs INTO the wall.
    return Extrude(name=name, type="wall", thickness=thickness, contour=[
        Point(x=0, y=y, z=0), Point(x=_RUN, y=y, z=0),
        Point(x=_RUN, y=y, z=_H), Point(x=0, y=y, z=_H)])


def _host(*, window: bool = True) -> Element:
    host = Element(ifc_class="IfcWall", name="gable")
    for name, y, t in _LAYERS:
        host.add(_layer(name, y, t))
    if window:
        host.opening(Window(width=_W, height=_HT, name="g0"), along=_ALONG, up=_UP)
    return host


def _compiled() -> "ifcopenshell.file":
    from lite_step.ifc.generator import generate_ifc

    proj = Project(name="full-depth")
    proj.add(_host())
    assert validate_project_report(proj).errors == []
    result = generate_ifc(normalize_project_to_meters(proj) or proj)
    assert result.success, result.error
    return ifcopenshell.file.from_string(result.ifc_content)


def _leaf(f, name: str):
    return next(p for p in f.by_type("IfcProduct") if (p.Name or "").startswith(f"extrude:{name}:"))


def _volume(f, product) -> float:
    import ifcopenshell.geom as geom

    settings = geom.settings()
    settings.set("use-world-coords", True)
    shape = geom.create_shape(settings, product)
    v = np.array(shape.geometry.verts).reshape(-1, 3)
    t = v[np.array(shape.geometry.faces).reshape(-1, 3)]
    return abs(float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0)


def test_the_opening_frame_spans_every_layer_to_its_far_face() -> None:
    """The bounds reach the innermost layer's far face (y = -400), not its contour (y = -300)."""
    (_x0, y0, _z0), (_x1, y1, _z1) = frames.opening_container_aabb(_host(window=False))
    assert (y0, y1) == (-400, 0)


def test_every_layer_gets_a_hole_the_innermost_included() -> None:
    """Three layers in the hole's way, three ``IfcOpeningElement``s: one per layer."""
    f = _compiled()
    holed = sorted((r.RelatingBuildingElement.Name or "").split(":")[1] for r in f.by_type("IfcRelVoidsElement"))
    assert holed == ["core", "inner", "outer"]
    assert len(f.by_type("IfcWindow")) == 1


def test_the_innermost_layer_loses_the_whole_hole() -> None:
    """The inner layer's solid is its full slab less the window's whole area, through its whole thickness."""
    f = _compiled()
    full = _RUN * _H * 100 / 1e9
    hole = _W * _HT * 100 / 1e9
    assert _volume(f, _leaf(f, "inner")) == pytest.approx(full - hole, rel=1e-6)
