"""A model states its LOD: the ``Ginnung_Model`` property set on IfcProject (contract repo-files 1.5).

``Project(lod=…)`` writes ``LOD`` (IfcInteger) and, when the model's id is known, ``ModelId`` (IfcIdentifier).
The id is ``Project(model_id=…)``, or the folder of a script at ``project/models/<id>/output.py``. A project
without ``lod`` writes no property set at all.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ifcopenshell = pytest.importorskip("ifcopenshell")

from lite_step.compiler.executor import compile_main
from lite_step.models import Box, Point, Project, Storey
from lite_step.project_layout import model_id_of


def _project(**kw) -> Project:
    proj = Project(name="joint", **kw)
    storey = Storey(elevation=0)
    proj.add_storey(storey)
    storey.add(Box(id="blk", start=Point(x=0, y=0, z=0), end=Point(x=1000, y=1000, z=1000), type="sketch"))
    return proj


def _ginnung_model(ifc_path: Path) -> dict | None:
    f = ifcopenshell.open(str(ifc_path))
    (project,) = f.by_type("IfcProject")
    found = None
    for rel in project.IsDefinedBy or ():
        pset = rel.RelatingPropertyDefinition
        if pset.is_a("IfcPropertySet") and pset.Name == "Ginnung_Model":
            assert found is None, "two Ginnung_Model property sets"
            found = {p.Name: (p.NominalValue.is_a(), p.NominalValue.wrappedValue) for p in pset.HasProperties}
            found["_guid"] = pset.GlobalId
    return found


def _compile(proj: Project, script: Path) -> Path:
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("# placeholder: compile_main is given the project\n", encoding="utf-8")
    out = compile_main(result=proj, source_path=str(script))
    assert out is not None and out.is_file()
    return out


def test_lod_in_a_model_folder_writes_lod_and_the_folders_id(tmp_path):
    ifc = _compile(_project(lod=400), tmp_path / "project" / "models" / "joint" / "output.py")
    pset = _ginnung_model(ifc)
    assert pset is not None
    assert pset["LOD"] == ("IfcInteger", 400)
    assert pset["ModelId"] == ("IfcIdentifier", "joint")


def test_lod_outside_a_model_folder_writes_lod_alone(tmp_path):
    pset = _ginnung_model(_compile(_project(lod=300), tmp_path / "model" / "output.py"))
    assert pset is not None and pset["LOD"] == ("IfcInteger", 300)
    assert "ModelId" not in pset


def test_an_explicit_model_id_wins_over_the_folder(tmp_path):
    ifc = _compile(_project(lod=200, model_id="kitchen"), tmp_path / "project" / "models" / "joint" / "output.py")
    assert _ginnung_model(ifc)["ModelId"] == ("IfcIdentifier", "kitchen")


def test_no_lod_writes_no_property_set(tmp_path):
    ifc = _compile(_project(), tmp_path / "project" / "models" / "joint" / "output.py")
    assert _ginnung_model(ifc) is None


def test_the_property_sets_global_id_is_the_same_every_compile(tmp_path):
    a = _ginnung_model(_compile(_project(lod=400), tmp_path / "a" / "project" / "models" / "joint" / "output.py"))
    b = _ginnung_model(_compile(_project(lod=400), tmp_path / "b" / "project" / "models" / "joint" / "output.py"))
    assert a["_guid"] == b["_guid"]


@pytest.mark.parametrize("bad", [99, 501, 0, 300.5, True, "400"])
def test_lod_is_a_whole_number_from_100_to_500(bad):
    with pytest.raises(ValueError, match="lod must be a whole number from 100 to 500"):
        Project(name="x", lod=bad)


@pytest.mark.parametrize("ok", [100, 300, 350, 500])
def test_any_whole_lod_from_100_to_500_is_taken(ok):
    assert Project(name="x", lod=ok).lod == ok


@pytest.mark.parametrize("bad", ["Joint", "-joint", "joint/x", "", "a" * 64])
def test_model_id_is_a_folder_name(bad):
    with pytest.raises(ValueError, match="model_id must match"):
        Project(name="x", model_id=bad)


@pytest.mark.parametrize("path,want", [
    ("repo/project/models/joint/output.py", "joint"),
    ("project/models/site/output.py", "site"),
    ("repo/project/models/Joint/output.py", None),
    ("repo/project/models/joint/other.py", None),
    ("repo/model/output.py", None),
    ("repo/project/joint/output.py", None),
])
def test_model_id_of_a_script_path(path, want):
    assert model_id_of(Path(path)) == want
