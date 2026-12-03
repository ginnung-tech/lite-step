"""The parts of a column, beam, slab or roof are filed under Body / MODEL_VIEW (lite-step#13).

Their shape representations said ``RepresentationIdentifier='Body'`` but hung
from the ``Sketch`` / ``SKETCH_VIEW`` subcontext. A tool that reads the model
view's Body subcontext dropped them, and merging a compiled model into another
IFC file had to carry a Sketch subcontext along to keep them.
"""
from __future__ import annotations

import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")

from lite_step.compiler.executor import normalize_project_to_meters  # noqa: E402
from lite_step.ifc.generator import generate_ifc  # noqa: E402
from lite_step.models import Beam, Box, Column, Point, Project, Roof, Slab  # noqa: E402
from lite_step.models.project import Storey  # noqa: E402

P = Point

_CLASSES = {"IfcColumn": Column, "IfcBeam": Beam, "IfcSlab": Slab, "IfcRoof": Roof}


def _host(cls, offset: int):
    """One element of ``cls`` made of two parts, standing ``offset`` mm along X."""
    host = cls(name="host")
    host.add(Box(name="lower", start=P(x=offset, y=0, z=0), end=P(x=offset + 300, y=300, z=1000)))
    host.add(Box(name="upper", start=P(x=offset, y=0, z=1000), end=P(x=offset + 300, y=300, z=2000)))
    return host


@pytest.fixture(scope="module")
def model():
    proj = Project(name="carport")
    for index, (ifc_class, cls) in enumerate(_CLASSES.items()):
        storey = Storey(name=ifc_class.lower(), elevation=index * 3000)
        storey.add(_host(cls, 0))
        proj.add_storey(storey)
    res = generate_ifc(normalize_project_to_meters(proj), source_code="src")
    assert res.success, res.error
    return ifcopenshell.file.from_string(res.ifc_content)


def _bodies(model, ifc_class: str) -> list:
    """The shape representations of the element of ``ifc_class`` and of the parts aggregated under it."""
    host = model.by_type(ifc_class)[0]
    products = [host] + [part for rel in host.IsDecomposedBy for part in rel.RelatedObjects]
    return [rep for product in products if product.Representation is not None
            for rep in product.Representation.Representations]


@pytest.mark.parametrize("ifc_class", sorted(_CLASSES))
def test_the_parts_have_bodies_to_file(model, ifc_class):
    assert len(_bodies(model, ifc_class)) >= 2


@pytest.mark.parametrize("ifc_class", sorted(_CLASSES))
def test_every_body_is_in_the_body_subcontext(model, ifc_class):
    assert {rep.ContextOfItems.ContextIdentifier for rep in _bodies(model, ifc_class)} == {"Body"}


@pytest.mark.parametrize("ifc_class", sorted(_CLASSES))
def test_every_body_is_in_the_model_view(model, ifc_class):
    assert {rep.ContextOfItems.TargetView for rep in _bodies(model, ifc_class)} == {"MODEL_VIEW"}


def test_no_representation_of_the_model_is_left_in_the_sketch_subcontext(model):
    assert [rep.id() for rep in model.by_type("IfcShapeRepresentation")
            if rep.ContextOfItems.ContextIdentifier == "Sketch"] == []
