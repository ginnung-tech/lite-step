"""Surfaces (contract ``surfaces`` 1.1): the mapping, the sidecar, the registry
facts, and what a compile writes beside the IFC.

The four files in ``fixtures/surfaces/`` are copies of the contract's fixtures;
``test_vendored_fixtures_match_the_contract`` holds them to the originals
wherever the contract folder is reachable.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from lite_step.materials.dk import (
    MATERIALS, Lay, MasonryModule, MassGeometry, MaterialDef, Render, Repeat, Surface, Vary,
)
from lite_step.models import (
    Box, Element, Extrude, LayerSet, Material, Mesh, Point, Point2D, Project, Roof, Site, Slab, Storey,
    Sweep, Wall, Window,
)
from lite_step.surfaces import mapping, sidecar
from lite_step.surfaces.bundled import BUNDLED, TEXTURES_DIR

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "surfaces"
REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_FILES = ("mapping.json", "sidecar-valid.json",
                 "sidecar-invalid.json")


def _json(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ the mapping

_MAPPING = _json("mapping.json")
_UV_ARGS = ("point", "normal", "size_mm", "grain", "frame", "path", "path_v", "offset", "flip")


@pytest.mark.parametrize("case", _MAPPING["cases"], ids=lambda c: c["name"])
def test_mapping_reproduces_the_golden_case(case):
    got = mapping.uv(**{k: case[k] for k in _UV_ARGS if k in case})
    assert got == pytest.approx(case["uv"], abs=1e-6)
    assert (got[0], 1.0 - got[1]) == pytest.approx(case["gltf_texcoord"], abs=1e-6)


def test_unit_offset_reproduces_the_golden_offset():
    golden = _MAPPING["unit_offset"]
    got = mapping.unit_offset(golden["globalId"], golden["material"])
    assert got == pytest.approx(golden["offset"], abs=1e-6)
    assert 0.0 <= got[0] < 1.0 and 0.0 <= got[1] < 1.0


@pytest.mark.parametrize("golden", _MAPPING["vary"], ids=lambda g: g["globalId"])
def test_vary_reproduces_the_golden_offset_and_mirror(golden):
    offset, flip = mapping.vary_transform(golden["globalId"], golden["material"], golden["vary"])
    assert offset == pytest.approx(golden["offset"], abs=1e-12)
    assert list(flip) == golden["flip"]


def test_vary_differs_per_element_and_is_stable_per_global_id():
    """Neighbouring logs never start the image at the same place, every mirror occurs,
    and one GlobalId gives the same answer however often it is asked."""
    vary = {"offset": "uv", "flip": "uv"}
    ids = [f"1hPoLog{i:015d}" for i in range(56)]          # as many as the cabin's logs
    got = [mapping.vary_transform(g, "Timber_Log_Pine", vary) for g in ids]
    offsets = [o for o, _ in got]
    assert len({(round(u, 6), round(v, 6)) for u, v in offsets}) == len(ids)
    for (u0, v0), (u1, v1) in zip(offsets, offsets[1:]):    # neighbours: apart on both axes
        assert abs(u0 - u1) > 1e-3 or abs(v0 - v1) > 1e-3
    assert {f for _, f in got} == {(False, False), (True, False), (False, True), (True, True)}
    assert all(0.0 <= u < 1.0 and 0.0 <= v < 1.0 for u, v in offsets)
    assert got == [mapping.vary_transform(g, "Timber_Log_Pine", vary) for g in ids]
    # the material is part of the seed: one element, two materials, two answers
    assert mapping.vary_transform(ids[0], "Brick_Red_DK", vary) != got[0]


def test_vary_keeps_to_the_axes_it_names():
    for g in (f"1hPoLog{i:015d}" for i in range(40)):
        (du, dv), (fu, fv) = mapping.vary_transform(g, "Brick_Red_DK", {"offset": "u", "flip": "u"})
        assert dv == 0.0 and fv is False
        (du, dv), (fu, fv) = mapping.vary_transform(g, "Brick_Red_DK", {"offset": "none", "flip": "v"})
        assert (du, dv) == (0.0, 0.0) and fu is False
    with pytest.raises(ValueError):
        mapping.vary_transform("1hPoLog000000000000000", "X", {"offset": "w", "flip": "none"})


def test_a_flipped_element_mirrors_its_uvs_and_an_unvaried_one_is_as_before():
    wall = {"origin": (0.0, 0.0, 0.0), "u": (1.0, 0.0, 0.0), "v": (0.0, 0.0, 1.0)}
    kw = dict(normal=(0.0, -1.0, 0.0), size_mm=(1000.0, 1000.0), grain="u", frame=wall)
    plain = mapping.uv((250.0, 0.0, 400.0), **kw)
    assert plain == mapping.uv((250.0, 0.0, 400.0), **kw, offset=(0.0, 0.0), flip=(False, False))
    assert mapping.uv((250.0, 0.0, 400.0), **kw, flip=(True, False)) == (-0.25, 0.4)
    assert mapping.uv((250.0, 0.0, 400.0), **kw, flip=(True, True), offset=(0.5, 0.5)) == pytest.approx((0.25, 0.1), abs=1e-12)


def test_element_arguments_apply_per_unit_and_vary_the_same_way_for_every_consumer():
    doc = _json("sidecar-valid.json")
    gid = "0jf0rYHfX3RAB3bSIRjmoa"
    kw = mapping.element_arguments(doc["materials"]["Glulam_GL28h"],
                                   doc["elements"][gid]["Glulam_GL28h"], gid, "Glulam_GL28h")
    offset, flip = mapping.vary_transform(gid, "Glulam_GL28h", {"offset": "uv", "flip": "u"})
    assert kw["offset"] == offset and kw["flip"] == flip and kw["path_v"] == (0.0, 1.0, 0.0)
    brick = mapping.element_arguments(doc["materials"]["Brick_Red_DK"], None, gid, "Brick_Red_DK")
    assert brick == {"size_mm": (1200, 600), "grain": "u"}          # no vary: as in 1.0
    per_unit = dict(doc["materials"]["Brick_Red_DK"], repeat={"kind": "per_unit"})
    assert mapping.element_arguments(per_unit, None, gid, "B")["offset"] == mapping.unit_offset(gid, "B")


def test_a_sidecar_is_written_at_the_lowest_version_that_holds_it():
    doc = _json("sidecar-valid.json")
    assert json.loads(sidecar.dumps(doc))["surfaces"] == "1.1"
    del doc["materials"]["Glulam_GL28h"]["vary"]
    assert json.loads(sidecar.dumps(doc))["surfaces"] == "1.0"     # a 1.0 reader still reads it
    doc["surfaces"] = "1.0"
    assert json.loads(sidecar.dumps(doc))["surfaces"] == "1.0"


def test_mesh_uvs_gives_one_uv_per_triangle_corner_and_splits_nothing():
    """A 2400 x 1200 wall face and its top edge strip share two vertices; each
    face maps them its own way, so the shared vertices come back with two UVs."""
    frame = {"origin": (0.0, 0.0, 0.0), "u": (1.0, 0.0, 0.0), "v": (0.0, 0.0, 1.0)}
    vertices = [(0, 0, 0), (2400, 0, 0), (2400, 0, 1200), (0, 0, 1200),     # face, y = 0
                (2400, 100, 1200), (0, 100, 1200)]                          # top, z = 1200
    triangles = [(0, 1, 2), (0, 2, 3), (3, 2, 4), (3, 4, 5)]
    uvs = mapping.mesh_uvs(vertices, triangles, size_mm=(1200, 600), grain="u", frame=frame)

    assert len(uvs) == len(triangles) and all(len(corners) == 3 for corners in uvs)
    face = [uv for corners in uvs[:2] for uv in corners]
    assert max(u for u, _ in face) - min(u for u, _ in face) == pytest.approx(2400 / 1200)
    assert max(v for _, v in face) - min(v for _, v in face) == pytest.approx(1200 / 600)
    # vertex 2 on the face, and the same vertex on the top
    assert uvs[0][2] == pytest.approx((2.0, 2.0))
    assert uvs[2][1] == pytest.approx((2.0, 0.0))
    for corners, (i0, i1, i2) in zip(uvs, triangles):
        normal = mapping.face_normal(vertices[i0], vertices[i1], vertices[i2])
        for uv, index in zip(corners, (i0, i1, i2)):
            assert uv == pytest.approx(mapping.uv(vertices[index], normal, size_mm=(1200, 600),
                                                  grain="u", frame=frame))


def test_mapping_module_stands_alone():
    """Consumers ship ``mapping.py`` by itself: it loads with nothing but the
    standard library."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('m', r'{Path(mapping.__file__)}')\n"
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
        "assert mod.uv((1200.0, 0.0, 600.0), (0.0, -1.0, 0.0), size_mm=(1200, 600)) == (1.0, 1.0)\n"
        "banned = {'pydantic', 'ifcopenshell', 'numpy', 'lite_step'} & set(sys.modules)\n"
        "assert not banned, banned\n"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# ------------------------------------------------------------------ the sidecar

def _set(doc: dict, dotted: str, value) -> None:
    *parents, last = dotted.split(".")
    for key in parents:
        doc = doc[key]
    doc[last] = value


def _delete(doc: dict, dotted: str) -> None:
    *parents, last = dotted.split(".")
    for key in parents:
        doc = doc[key]
    del doc[last]


def test_sidecar_reader_accepts_the_valid_fixture_and_writes_it_back(tmp_path):
    doc = sidecar.load(FIXTURES / "sidecar-valid.json")
    assert doc.materials["Brick_Red_DK"].size_mm == (1200, 600)
    assert doc.elements["0jf0rYHfX3RAB3bSIRjmoa"]["Glulam_GL28h"].path == [
        (0, 0, 2400), (4200, 0, 3100)]

    written = sidecar.dump(doc, tmp_path / "again.surfaces.json")
    assert b"\r" not in written.read_bytes()
    assert json.loads(written.read_text(encoding="utf-8")) == _json("sidecar-valid.json")


@pytest.mark.parametrize("case", _json("sidecar-invalid.json")["cases"], ids=lambda c: c["why"])
def test_sidecar_reader_refuses_and_names_the_field(case, tmp_path):
    doc = copy.deepcopy(_json("sidecar-valid.json"))
    for dotted, value in case.get("set", {}).items():
        _set(doc, dotted, value)
    for dotted in case.get("delete", []):
        _delete(doc, dotted)
    target = tmp_path / "broken.surfaces.json"
    target.write_text(json.dumps(doc), encoding="utf-8")

    with pytest.raises(sidecar.SidecarError) as refused:
        sidecar.load(target)
    assert refused.value.path == case["path"]
    assert case["path"] in str(refused.value)

    with pytest.raises(sidecar.SidecarError):          # and it is never written either
        sidecar.dumps(doc)


def test_vendored_fixtures_match_the_contract():
    candidates = []
    if os.environ.get("GINNUNG_CONTRACTS_DIR"):
        candidates.append(Path(os.environ["GINNUNG_CONTRACTS_DIR"]) / "surfaces" / "fixtures")
    candidates.append(REPO_ROOT.parent / "infrastructure" / "contracts" / "surfaces" / "fixtures")
    source = next((c for c in candidates if c.is_dir()), None)
    if source is None:
        pytest.skip("the surfaces contract fixtures are not on this machine "
                    "(set GINNUNG_CONTRACTS_DIR, or check the contracts out beside this repo)")
    for name in FIXTURE_FILES:
        ours = (FIXTURES / name).read_bytes().replace(b"\r\n", b"\n")
        theirs = (source / name).read_bytes().replace(b"\r\n", b"\n")
        assert ours == theirs, f"{name} differs from {source / name}"


# ----------------------------------------------------------------- the registry

def _brick(surface: Surface, **geometry) -> MaterialDef:
    return MaterialDef(psets={}, render=Render(rgb="#9E3B2B", alpha=1.0, finish="matt"),
                       geometry=MassGeometry(form="mass", **geometry), surface=surface)


def test_units_in_image_together_with_size_mm_is_refused():
    with pytest.raises(ValueError, match="size_mm and units_in_image"):
        Surface(asset="red_brick", size_mm=(1200, 600), units_in_image=(5, 9))


def test_units_in_image_takes_the_size_from_the_materials_module():
    brick = _brick(Surface(asset="red_brick", units_in_image=(5, 9), grain="u"),
                   module_length_mm=240,
                   masonry_module=MasonryModule(courses_per_module=3, module_height_mm=200))
    assert brick.surface_size_mm == (5 * 240, 9 * 200 // 3)


def test_units_in_image_without_the_module_facts_names_them():
    with pytest.raises(ValueError) as refused:
        _brick(Surface(asset="red_brick", units_in_image=(5, 9)))
    assert "module_length_mm" in str(refused.value)
    assert "masonry_module" in str(refused.value)


def test_a_bare_texture_still_gives_a_surface():
    old = MaterialDef(psets={}, render=Render(rgb="#9E3B2B", alpha=1.0, finish="matt"),
                      geometry=MassGeometry(form="mass"), texture="red_brick_diff_1k.jpg")
    assert old.surface == Surface(asset="red_brick")
    assert old.surface_size_mm is None
    assert MATERIALS["Brick_Red_DK"].texture == "red_brick_diff_1k.jpg"


def test_every_textured_registry_entry_has_a_size_and_a_bundled_file():
    textured = {key: m for key, m in MATERIALS.items() if m.surface is not None}
    assert len(textured) == 13
    for key, mdef in textured.items():
        assert mdef.surface_size_mm is not None, key
        assert mdef.surface.asset in BUNDLED, key
        assert (TEXTURES_DIR / mdef.texture).is_file(), key


def test_repeat_is_a_closed_list_and_only_row_offset_takes_a_fraction():
    assert Repeat(kind="row_offset", fraction=(1, 2)).fraction == (1, 2)
    for bad in (dict(kind="row_offset"), dict(kind="row_offset", fraction=(2, 2)),
                dict(kind="plain", fraction=(1, 2)), dict(kind="herringbone")):
        with pytest.raises(ValueError):
            Repeat(**bad)


def test_lay_override_is_integer_and_needs_a_surface():
    turned = Material(key="ClayTile_Black_Engobed", lay=Lay(turn_cdeg=4500, shift_mm=(0, 120)))
    assert turned.lay.turn_cdeg == 4500
    assert Material(key="Brick_Red_DK", lay="run").lay == "run"
    with pytest.raises(ValueError):
        Lay(turn_cdeg=45.0)
    with pytest.raises(ValueError):
        Lay(shift_mm=(0.5, 0))
    with pytest.raises(ValueError):
        Material(key="Brick_Red_DK", lay="diagonal")
    with pytest.raises(ValueError, match="no surface"):
        Material(key="Chipboard_P6", lay="run")


def test_bundled_provenance_matches_the_notice():
    notice = (TEXTURES_DIR / "NOTICE.md").read_text(encoding="utf-8")
    rows = {}
    for line in notice.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and re.fullmatch(r"`[a-z0-9_]+_diff_1k\.jpg`", cells[0]):
            file_name, slug = cells[0].strip("`"), cells[1].strip("`")
            assert file_name.split("_diff_")[0] == slug
            assert (TEXTURES_DIR / file_name).is_file()
            rows[slug] = (tuple(a.strip() for a in cells[3].split("&")), cells[2])
    assert rows == {slug: (p.authors, p.url) for slug, p in BUNDLED.items()}
    assert "CC0 1.0" in notice


# ------------------------------------------------------------------ the compile

ifcopenshell = pytest.importorskip("ifcopenshell")

from lite_step.compiler.executor import compile_main  # noqa: E402


class _Compiled:
    def __init__(self, folder: Path, err: str):
        self.folder = folder
        self.err = err
        self.ifc = folder / "output.ifc"
        self.sidecar_path = folder / "output.surfaces.json"
        self.doc = sidecar.load(self.sidecar_path) if self.sidecar_path.is_file() else None
        self.model = ifcopenshell.open(str(self.ifc))

    def lay(self, name: str, material: str):
        """The ``elements`` entry of the product called ``name``, or ``None``."""
        product = next(p for p in self.model.by_type("IfcProduct") if p.Name == name)
        return self.doc.elements.get(product.GlobalId, {}).get(material)

    def bounds_mm(self, name: str):
        import ifcopenshell.geom
        import numpy as np

        settings = ifcopenshell.geom.settings()
        settings.set("use-world-coords", True)
        product = next(p for p in self.model.by_type("IfcProduct") if p.Name == name)
        verts = np.array(ifcopenshell.geom.create_shape(settings, product).geometry.verts)
        verts = verts.reshape(-1, 3) * 1000.0
        return verts.min(axis=0), verts.max(axis=0)


@pytest.fixture
def build(tmp_path, capsys):
    def _build(*elements) -> _Compiled:
        proj = Project(name="surfaces")
        storey = Storey(name="ground", elevation=0)
        proj.add_storey(storey)
        for element in elements:
            storey.add(element)
        source = tmp_path / "output.py"
        source.write_text("# compiled by test_surfaces\n", encoding="utf-8")
        capsys.readouterr()
        compile_main(result=proj, source_path=str(source))
        return _Compiled(tmp_path, capsys.readouterr().err)
    return _build


def _wall(name="south", material="Brick_Red_DK", start=(1000, 2000, 0), end=(5800, 2108, 2400)):
    wall = Wall(name=name)
    wall.add(Box(start=Point(x=start[0], y=start[1], z=start[2]),
                 end=Point(x=end[0], y=end[1], z=end[2]), material=material))
    return wall


def _floor(name, material, y0=0):
    slab = Slab(name=name)
    slab.add(Extrude(name="finish", thickness=20, material=material,
                     contour=[Point(x=0, y=y0, z=0), Point(x=6000, y=y0, z=0),
                              Point(x=6000, y=y0 + 4000, z=0), Point(x=0, y=y0 + 4000, z=0)]))
    return slab


def test_straight_wall_lies_along_its_run(build):
    out = build(_wall())
    lay = out.lay("wall:south:storey:ground", "Brick_Red_DK")
    assert lay.lay == "run"
    assert lay.origin == (1000, 2000, 0)                # its start corner, at its base
    assert lay.u == pytest.approx((1.0, 0.0, 0.0))      # along the run
    assert lay.v == pytest.approx((0.0, 0.0, 1.0))      # up

    # the outer face through the shared mapping: 5600 x 2800 of a 1400 x 1400 brick image
    material = out.doc.materials["Brick_Red_DK"]
    assert material.size_mm == (1400, 1400)
    frame = {"origin": lay.origin, "u": lay.u, "v": lay.v}
    face = [(1000, 2000, 0), (6600, 2000, 0), (6600, 2000, 2800), (1000, 2000, 2800)]
    uvs = mapping.mesh_uvs(face, [(0, 1, 2), (0, 2, 3)], size_mm=material.size_mm,
                           grain=material.grain, frame=frame)
    flat = [uv for corners in uvs for uv in corners]
    assert min(flat) == pytest.approx((0.0, 0.0))
    assert max(flat) == pytest.approx((4.0, 2.0))


def test_wall_running_north_lies_along_its_own_run(build):
    out = build(_wall(name="east", start=(5000, 0, 0), end=(5108, 4000, 2400)))
    lay = out.lay("wall:east:storey:ground", "Brick_Red_DK")
    assert lay.lay == "run"
    assert lay.u == pytest.approx((0.0, 1.0, 0.0))
    assert lay.v == pytest.approx((0.0, 0.0, 1.0))


def test_layered_wall_lays_its_brick_leaf_along_the_run(build):
    wall = Wall(name="south", layers=LayerSet(outward=(0, -1, 0), layers=[
        Material(key="Brick_Red_DK", thickness_mm=108),
        Material(key="Cavity_Ventilated", thickness_mm=42),
        Material(key="MineralWool_Facade34", thickness_mm=150)]))
    wall.add(Box(start=Point(x=0, y=0, z=0), end=Point(x=4000, y=300, z=2400)))
    out = build(wall)
    assert set(out.doc.materials) == {"Brick_Red_DK"}   # the only layer with a surface
    lay = out.lay("wall:south:storey:ground", "Brick_Red_DK")
    assert lay.lay == "run"
    assert lay.origin == (0, 0, 0)
    assert lay.u == pytest.approx((1.0, 0.0, 0.0))


def test_rafter_lies_along_its_sweep_path(build):
    roof = Roof(name="roof")
    roof.add(Sweep(name="rafter", material=Material(key="Timber_C24", profile_mm=(45, 195)),
                   path=[Point(x=0, y=0, z=2400), Point(x=4200, y=0, z=3100)]))
    out = build(roof)
    lay = out.lay("sweep:rafter:roof:roof:storey:ground", "Timber_C24")
    assert lay.lay == "axis"
    assert lay.path == [(0, 0, 2400), (4200, 0, 3100)]
    assert lay.origin is None and lay.u is None
    assert lay.v == pytest.approx((0.0, 1.0, 0.0))      # level, across the rafter


def test_sloped_roof_plane_lies_along_the_eaves_and_up_the_slope(build):
    roof = Roof(name="roof")
    roof.add(Extrude(name="south_slope", thickness=50, material="ClayTile_Black_Engobed",
                     contour=[Point(x=0, y=0, z=2400), Point(x=6000, y=0, z=2400),
                              Point(x=6000, y=3000, z=4000), Point(x=0, y=3000, z=4000)]))
    out = build(roof)
    lay = out.lay("extrude:south_slope:roof:roof:storey:ground", "ClayTile_Black_Engobed")
    assert lay.lay == "fall"
    assert lay.origin == (0, 0, 2400)                   # the eaves corner
    assert lay.u == pytest.approx((1.0, 0.0, 0.0))      # level, along the eaves
    slope = math.hypot(3000, 1600)
    assert lay.v == pytest.approx((0.0, 3000 / slope, 1600 / slope), abs=1e-6)


def test_floor_lies_along_its_longest_edge(build):
    out = build(_floor("floor", "ClayTile_Black_Engobed"))
    lay = out.lay("extrude:finish:slab:floor:storey:ground", "ClayTile_Black_Engobed")
    assert lay.lay == "span"
    assert lay.origin == (0, 0, 0)
    assert lay.u == pytest.approx((1.0, 0.0, 0.0))      # the 6000 edge
    assert lay.v == pytest.approx((0.0, 1.0, 0.0))


def test_floor_turned_45_degrees(build):
    turned = Material(key="ClayTile_Black_Engobed", lay=Lay(turn_cdeg=4500))
    out = build(_floor("floor", turned))
    lay = out.lay("extrude:finish:slab:floor:storey:ground", "ClayTile_Black_Engobed")
    root = math.sqrt(0.5)
    assert lay.lay == "span"
    assert lay.origin == (0, 0, 0)
    assert lay.u == pytest.approx((root, root, 0.0), abs=1e-6)
    assert lay.v == pytest.approx((-root, root, 0.0), abs=1e-6)


def test_floor_shift_moves_the_pattern_origin(build):
    shifted = Material(key="ClayTile_Black_Engobed", lay=Lay(shift_mm=(0, 120)))
    out = build(_floor("floor", shifted))
    lay = out.lay("extrude:finish:slab:floor:storey:ground", "ClayTile_Black_Engobed")
    assert lay.origin == (0, 120, 0)
    assert lay.u == pytest.approx((1.0, 0.0, 0.0))


def test_isotropic_concrete_uses_the_world_frame(build):
    slab = Slab(name="deck")
    slab.add(Box(start=Point(x=0, y=0, z=-200), end=Point(x=6000, y=4000, z=0),
                 material="Concrete_C30-37"))
    out = build(slab)
    assert "Concrete_C30-37" in out.doc.materials       # textured, sized ...
    assert out.doc.materials["Concrete_C30-37"].grain == "none"
    assert out.doc.elements == {}                       # ... and laid by the world frame
    assert "warning: surfaces" not in out.err


def test_a_lay_word_on_the_selection_overrides_the_registry(build):
    out = build(_wall(material=Material(key="Brick_Red_DK", lay="world")))
    assert "Brick_Red_DK" in out.doc.materials
    assert out.doc.elements == {}


def test_unresolvable_lay_warns_names_the_element_and_falls_back_to_world(build):
    level = Material(key="ClayTile_Black_Engobed", lay="fall")          # a level floor has no fall
    scan = Mesh(name="carved_beam", material="Timber_C24",              # a mesh has no sweep path
                vertices=[Point(x=0, y=0, z=0), Point(x=1000, y=0, z=0),
                          Point(x=0, y=1000, z=0), Point(x=0, y=0, z=1000)],
                faces=[[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    out = build(_floor("floor", level), scan)

    warnings = [line for line in out.err.splitlines() if line.startswith("warning: surfaces")]
    assert len(warnings) == 2
    assert any("extrude:finish:slab:floor:storey:ground" in w and "'fall'" in w for w in warnings)
    assert any("mesh:carved_beam:storey:ground" in w and "'axis'" in w for w in warnings)
    assert all("world frame" in w for w in warnings)
    assert out.doc.elements == {}
    assert {"ClayTile_Black_Engobed", "Timber_C24"} <= set(out.doc.materials)


def test_an_auto_tile_lay_on_a_level_sweep_in_a_roof_follows_its_path(build):
    """A tile hook swept level along the eaves has no fall to read: ``auto`` lays it along its path."""
    roof = Roof(name="tiles")
    roof.add(Sweep(name="hook", material="ClayTile_Black_Engobed",
                   profile=[Point2D(x=-8, y=-9), Point2D(x=8, y=-9), Point2D(x=8, y=9), Point2D(x=-8, y=9)],
                   path=[Point(x=0, y=1000, z=2600), Point(x=3000, y=1000, z=2600)]))
    out = build(roof)
    lay = out.lay("sweep:hook:roof:tiles:storey:ground", "ClayTile_Black_Engobed")
    assert lay.lay == "axis"
    assert lay.path == [(0, 1000, 2600), (3000, 1000, 2600)]
    assert lay.v == pytest.approx((0.0, 1.0, 0.0))
    assert "cannot be resolved" not in out.err


def test_an_auto_timber_lay_on_a_square_box_lies_along_its_sides(build):
    """A square landing has no one longest side for an axis: ``auto`` lays it as a slab is laid."""
    landing = Element(ifc_class="IfcSlab", predefined_type="LANDING", name="repos")
    landing.add(Box(name="body", material="Timber_C24", start=Point(x=0, y=0, z=1400), end=Point(x=1000, y=1000, z=1600)))
    out = build(landing)
    lay = out.lay("box:body:slab:repos:storey:ground", "Timber_C24")
    assert lay.lay == "span"
    assert lay.origin == (0, 0, 1400)
    assert lay.u == pytest.approx((1.0, 0.0, 0.0))
    assert lay.v == pytest.approx((0.0, 1.0, 0.0))
    assert "cannot be resolved" not in out.err


def test_a_stated_fall_on_a_level_sweep_still_warns(build):
    """The next row is ``auto``'s only: a lay the author names is resolved as named, or warned about."""
    roof = Roof(name="tiles")
    roof.add(Sweep(name="hook", material=Material(key="ClayTile_Black_Engobed", lay="fall"),
                   profile=[Point2D(x=-8, y=-9), Point2D(x=8, y=-9), Point2D(x=8, y=9), Point2D(x=-8, y=9)],
                   path=[Point(x=0, y=1000, z=2600), Point(x=3000, y=1000, z=2600)]))
    out = build(roof)
    assert out.lay("sweep:hook:roof:tiles:storey:ground", "ClayTile_Black_Engobed") is None
    assert "sweep:hook:roof:tiles:storey:ground" in out.err and "its path is level" in out.err


def test_window_member_path_is_where_the_member_stands(build):
    """Inside a Window, coordinates are the opening's own; the sidecar's are the world's."""
    wall = _wall(name="east", start=(5000, 0, 0), end=(5200, 4000, 2400))
    window = Window(name="w", width=1000, height=1000)
    window.add(Sweep(name="post", material=Material(key="Timber_C24", profile_mm=(45, 45)),
                     path=[Point(x=250, y=0, z=100), Point(x=250, y=0, z=900)]))
    wall.opening(window, along_center=1500, up=900)
    out = build(wall)

    name = "sweep:post:window:w:wall:east:storey:ground"
    lay = out.lay(name, "Timber_C24")
    low, high = out.bounds_mm(name)
    assert lay.lay == "axis"
    assert sorted(p[2] for p in lay.path) == [1000, 1800]
    for point in lay.path:
        for axis in (0, 1):                             # inside the member as the IFC has it
            assert low[axis] - 1 <= point[axis] <= high[axis] + 1
        assert abs(point[1] - (low[1] + high[1]) / 2) <= 1      # and down its middle


def test_sidecar_names_the_copied_textures_with_their_hashes(build):
    out = build(_wall())
    assert set(out.doc.textures) == {"red_brick"}
    texture = out.doc.textures["red_brick"]
    file = texture.files["diff"]["1k"]
    assert file.path == "textures/red_brick/red_brick_diff_1k.jpg"
    copied = out.folder / file.path
    assert copied.read_bytes() == (TEXTURES_DIR / "red_brick_diff_1k.jpg").read_bytes()
    assert hashlib.sha256(copied.read_bytes()).hexdigest() == file.sha256
    assert (texture.licence, texture.authors, texture.url) == (
        "CC0-1.0", ["Rob Tuytel"], "https://polyhaven.com/a/red_brick")
    assert out.doc.materials["Brick_Red_DK"].roughness == pytest.approx(0.8)
    assert b"\r" not in out.sidecar_path.read_bytes()
    # nothing about textures goes into the IFC
    assert "TEXTURE" not in out.ifc.read_text(encoding="utf-8", errors="ignore").upper()


def test_model_without_a_surfaced_material_writes_no_sidecar(build):
    out = build(_wall(material="Chipboard_P6"),
                Box(name="sketch", start=Point(x=0, y=0, z=0), end=Point(x=500, y=500, z=500)))
    assert out.doc is None
    assert not out.sidecar_path.exists()
    assert not (out.folder / "textures").exists()
    assert "warning: surfaces" not in out.err


def test_recompiling_without_surfaces_removes_the_old_sidecar(build):
    assert build(_wall()).sidecar_path.is_file()
    assert not build(_wall(material="Chipboard_P6")).sidecar_path.exists()


# ------------------------------------------------- found in review (PR #87)

def test_layered_roof_slices_lie_up_the_slope(build):
    """A layer slice is a detached copy; it still lies as its container says."""
    roof = Roof(name="roof", layers=LayerSet(outward=(0, -8, 15), layers=[
        Material(key="ClayTile_Black_Engobed", thickness_mm=50),
        Material(key="Gypsum_Standard", thickness_mm=13)]))
    roof.add(Extrude(name="south_slope", thickness=63,
                     contour=[Point(x=0, y=0, z=2400), Point(x=6000, y=0, z=2400),
                              Point(x=6000, y=3000, z=4000), Point(x=0, y=3000, z=4000)]))
    out = build(roof)
    lays = [by["ClayTile_Black_Engobed"] for by in out.doc.elements.values()
            if "ClayTile_Black_Engobed" in by]
    assert len(lays) >= 2, "the container and its tile slice both carry the tile"
    assert {lay.lay for lay in lays} == {"fall"}        # the slice too, never the world frame
    slope = math.hypot(3000, 1600)
    for lay in lays:
        assert lay.u == pytest.approx((1.0, 0.0, 0.0))
        assert lay.v == pytest.approx((0.0, 3000 / slope, 1600 / slope), abs=1e-6)

def test_a_run_lay_inside_a_window_uses_the_walls_frame_once(build):
    """The wall's frame goes through the wall's placement, not the opening's as well."""
    wall = _wall(name="east", start=(5000, 0, 0), end=(5200, 4000, 2400))
    window = Window(name="w", width=1000, height=1000)
    window.add(Sweep(name="sill", material=Material(key="Timber_C24", profile_mm=(45, 45), lay="run"),
                     path=[Point(x=0, y=0, z=20), Point(x=1000, y=0, z=20)]))
    wall.opening(window, along_center=1500, up=900)
    out = build(wall)
    lay = out.lay("sweep:sill:window:w:wall:east:storey:ground", "Timber_C24")
    wall_lay = out.lay("wall:east:storey:ground", "Brick_Red_DK")
    assert lay.lay == "run"
    assert lay.origin == wall_lay.origin                # the wall's own start corner
    assert lay.u == pytest.approx(wall_lay.u)
    assert lay.v == pytest.approx((0.0, 0.0, 1.0))


def test_surfaced_terrain_under_the_site_is_resolved_after_its_class_changes(tmp_path, capsys):
    """Terrain products are replaced by root.reassign_class; the record follows the live one."""
    proj = Project(name="surfaces")
    storey = Storey(name="ground", elevation=0)
    proj.add_storey(storey)
    storey.add(_wall())
    site = Site(name="plot")
    site.add(Box(name="gravel_bed", start=Point(x=-2000, y=-2000, z=-300),
                 end=Point(x=8000, y=6000, z=0), material="Timber_C24"))
    proj.add(site)
    source = tmp_path / "output.py"
    source.write_text("# compiled by test_surfaces\n", encoding="utf-8")
    compile_main(result=proj, source_path=str(source))
    err = capsys.readouterr().err
    assert "could not be resolved" not in err
    out = _Compiled(tmp_path, err)
    assert "Timber_C24" in out.doc.materials
    terrain = [p for p in out.model.by_type("IfcGeographicElement")]
    assert terrain, "the box under the site did not become terrain"
    assert any("Timber_C24" in out.doc.elements.get(p.GlobalId, {}) for p in terrain)


def test_units_in_image_refuses_a_module_that_is_not_positive():
    geometry = MassGeometry(form="mass", module_length_mm=0,
                            masonry_module=MasonryModule(courses_per_module=3, module_height_mm=200))
    with pytest.raises(ValueError, match="module_length_mm"):
        Surface(asset="red_brick", units_in_image=(5, 9)).size_from(geometry)


@pytest.mark.parametrize("change, path", [
    ({"path": [[0, 0, 0], [0, 0, 0]]}, "path"),                  # a segment with no length
    ({"path": [[0, 0, 0], [1000, 0, 0]], "v": [1, 0, 0]}, "v"),  # v along the path, not across
])
def test_sidecar_refuses_an_axis_lay_the_mapping_cannot_use(change, path):
    doc = json.loads((FIXTURES / "sidecar-valid.json").read_text(encoding="utf-8"))
    gid, material = "0jf0rYHfX3RAB3bSIRjmoa", "Glulam_GL28h"
    doc["elements"][gid][material].update(change)
    with pytest.raises(sidecar.SidecarError) as refused:
        sidecar.loads(json.dumps(doc))
    assert refused.value.path == f"elements.{gid}.{material}.{path}"


def test_sidecar_refuses_an_identifier_with_a_trailing_newline():
    doc = json.loads((FIXTURES / "sidecar-valid.json").read_text(encoding="utf-8"))
    entry = doc["textures"]["red_brick"]["files"]["diff"]["1k"]
    entry["sha256"] += "\n"
    with pytest.raises(sidecar.SidecarError) as refused:
        sidecar.loads(json.dumps(doc))
    assert refused.value.path == "textures.red_brick.files.diff.1k.sha256"


def test_a_failed_write_leaves_no_stale_sidecar(build, monkeypatch):
    first = build(_wall())
    assert first.sidecar_path.is_file()

    def refuse(*_args, **_kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(sidecar, "dump", refuse)
    second = build(_wall())
    assert "surfaces sidecar not written" in second.err
    assert not second.sidecar_path.exists()


# ------------------------------------------------- an element that states its own axis

def _log_mesh(length=4000, half=120, lay=None):
    """A square 'log' as a Mesh along +Y at x = 1000, z = 300: freeform, so it has no sweep path."""
    x0, x1, z0, z1 = 1000 - half, 1000 + half, 300 - half, 300 + half
    vertices = [(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1),
                (x0, length, z0), (x1, length, z0), (x1, length, z1), (x0, length, z1)]
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1),
             (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    material = Material(key="Timber_C24", lay=lay) if lay is not None else "Timber_C24"
    return Mesh(name="log", vertices=[Point(x=x, y=y, z=z) for x, y, z in vertices], faces=faces,
                is_watertight=True, material=material)


def test_a_mesh_that_states_its_axis_lies_along_it(build):
    out = build(_log_mesh(lay=Lay(path_mm=((1000, 0, 300), (1000, 4000, 300)))))
    lay = out.lay("mesh:log:storey:ground", "Timber_C24")
    assert lay.lay == "axis"
    assert lay.path == [(1000, 0, 300), (1000, 4000, 300)]
    assert abs(sum(a * b for a, b in zip(lay.v, (0.0, 1.0, 0.0)))) < 1e-9      # across the log
    assert "cannot be resolved" not in out.err


def test_a_mesh_without_a_stated_axis_still_warns(build):
    out = build(_log_mesh())
    assert out.lay("mesh:log:storey:ground", "Timber_C24") is None
    assert "mesh:log:storey:ground" in out.err and "cannot be resolved" in out.err


def test_a_stated_path_is_checked_where_it_is_written():
    with pytest.raises(ValueError, match="two or more points"):
        Lay(path_mm=((0, 0, 0),))
    with pytest.raises(ValueError, match="the same"):
        Lay(path_mm=((0, 0, 0), (0, 0, 0)))
    with pytest.raises(ValueError, match="no turn_cdeg or shift_mm"):
        Lay(path_mm=((0, 0, 0), (0, 1000, 0)), turn_cdeg=4500)


# ------------------------------------------------- log grain: Timber_Log_Pine along a log's own axis

_HALF = 120          # half the side of the bent log's square section, mm
_Z0 = 300            # the bent log's centreline height, mm


def _bent_log(**mesh_kw) -> Mesh:
    """A square log of side 240 bent through 90 degrees: along +X from x = 0 to the
    corner at (1000, 0), then along +Y to (1000, 1000). Its centreline is 2000 mm
    long. Four rings of four corners: the start, a mitred corner (outer and inner
    corner of the bend), and the end."""
    h, z0, z1 = _HALF, _Z0 - _HALF, _Z0 + _HALF
    rings = [
        [(0, -h, z0), (0, h, z0), (0, h, z1), (0, -h, z1)],                       # start, x = 0
        [(1000 + h, -h, z0), (1000 - h, h, z0), (1000 - h, h, z1), (1000 + h, -h, z1)],   # the mitre
        [(1000 + h, 1000, z0), (1000 - h, 1000, z0), (1000 - h, 1000, z1), (1000 + h, 1000, z1)],  # end
    ]
    vertices = [p for ring in rings for p in ring]
    faces = [(0, 2, 1), (0, 3, 2), (8, 9, 10), (8, 10, 11)]          # the two end faces
    for r in range(2):
        a, b = 4 * r, 4 * (r + 1)
        for i in range(4):
            j = (i + 1) % 4
            faces += [(a + i, b + i, b + j), (a + i, b + j, a + j)]
    path = ((0, 0, _Z0), (1000, 0, _Z0), (1000, 1000, _Z0))
    return Mesh(name="bent_log", vertices=[Point(x=x, y=y, z=z) for x, y, z in vertices],
                faces=faces, is_watertight=True,
                material=Material(key="Timber_Log_Pine", lay=Lay(path_mm=path)), **mesh_kw)


def test_the_log_material_shows_grain_that_runs_up_its_image():
    log = MATERIALS["Timber_Log_Pine"]
    assert log.category == "timber" and log.geometry.form == "member"
    assert log.surface.asset == "wood_floor_worn" and "wood_floor_worn" in BUNDLED
    assert log.surface.size_mm == (2000, 2000)      # Poly Haven's real size of one repeat
    assert log.surface.grain == "u"                  # the picture's boards run along its U
    assert (TEXTURES_DIR / "wood_floor_worn_diff_1k.jpg").is_file()


def test_each_log_varies_is_sampled_stochastically_and_carries_its_normal_and_arm_maps():
    surface = MATERIALS["Timber_Log_Pine"].surface
    assert surface.vary == Vary(offset="uv", flip="uv")
    assert surface.repeat == Repeat(kind="stochastic")
    assert surface.maps == ("diff", "nor_gl", "arm")


def test_brick_runs_its_bond_on_by_half_an_image_and_varies_only_along_its_courses():
    surface = MATERIALS["Brick_Red_DK"].surface
    assert surface.repeat == Repeat(kind="row_offset", fraction=(1, 2))
    assert surface.vary == Vary(offset="u", flip="u")
    assert surface.maps == ("diff", "nor_gl", "arm")


def test_vary_must_vary_something_and_not_twice():
    with pytest.raises(ValueError, match="varies nothing"):
        Vary(offset="none", flip="none")
    with pytest.raises(ValueError, match="per_unit"):
        Surface(asset="red_brick", size_mm=(1400, 1400), repeat=Repeat(kind="per_unit"), vary=Vary())


def test_every_map_a_registry_surface_names_is_bundled_with_the_same_size_as_its_colour_map():
    from lite_step.surfaces.bundled import bundled_file

    for key, mdef in MATERIALS.items():
        if mdef.surface is None:
            continue
        for kind in mdef.surface.maps:
            assert bundled_file(mdef.surface.asset, kind) is not None, (key, kind)
    notice = (TEXTURES_DIR / "NOTICE.md").read_text(encoding="utf-8")
    from lite_step.surfaces.bundled import BUNDLED
    for slug in BUNDLED:
        kinds = ("nor_gl",) if slug == "gravel_concrete" else ("nor_gl", "arm")
        surfaces = [m.surface for m in MATERIALS.values() if m.surface and m.surface.asset == slug]
        assert surfaces and all(s.maps == ("diff", *kinds) for s in surfaces)
        for kind in kinds:
            path = TEXTURES_DIR / f"{slug}_{kind}_1k.jpg"
            assert f"| `{path.name}` | {path.stat().st_size} |" in notice


def test_the_compiled_cabin_log_varies_and_names_its_maps(build):
    out = build(_bent_log())
    entry = json.loads(out.sidecar_path.read_text(encoding="utf-8"))
    assert entry["surfaces"] == "1.1"
    assert entry["materials"]["Timber_Log_Pine"]["vary"] == {"offset": "uv", "flip": "uv"}
    files = entry["textures"]["wood_floor_worn"]["files"]
    assert set(files) == {"diff", "nor_gl", "arm"}
    for kind, by_res in files.items():
        data = (out.folder / by_res["1k"]["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == by_res["1k"]["sha256"]
    assert "warning: surfaces" not in out.err


def test_the_log_flat_colour_is_its_texture_mean():
    """A model shown without textures reads as the same wood: the flat colour is the
    picture's mean, averaged in linear light (by hand from the bundled file: #8A592F)."""
    log = MATERIALS["Timber_Log_Pine"]
    assert log.render.rgb == "#8A592F"
    assert log.texture == "wood_floor_worn_diff_1k.jpg"


def test_a_log_bent_through_90_degrees_carries_its_grain_round_the_bend(build):
    """By hand: the centreline is 1000 mm along +X, then 1000 mm along +Y. Along the
    log the picture's grain axis (U, ``grain="u"``) counts the arc length in 2000 mm
    repeats: 0 at the start, 0.25 halfway down the first leg, 0.5 at the bend, 0.75
    halfway up the second leg, 1 at the end. Across the log (V) it does not move as
    one walks along a face."""
    out = build(_bent_log())
    entry = out.lay("mesh:bent_log:storey:ground", "Timber_Log_Pine")
    assert entry is not None, out.err
    assert entry.lay == "axis"
    assert entry.path == [(0, 0, _Z0), (1000, 0, _Z0), (1000, 1000, _Z0)]
    assert entry.v == pytest.approx((0.0, 0.0, 1.0))     # across both legs: up
    material = out.doc.materials["Timber_Log_Pine"]
    assert material.size_mm == (2000, 2000) and material.grain == "u"
    r = 2000.0                                            # one repeat, mm

    def grain(point, normal):
        return mapping.uv(point, normal, size_mm=material.size_mm, grain=material.grain,
                          path=entry.path, path_v=entry.v)

    up = (0.0, 0.0, 1.0)                                  # the log's top face
    z = _Z0 + _HALF
    # along the first leg (the across coordinate v is its own and constant along it)
    first = [grain((x, 0.0, z), up) for x in (0.0, 500.0, 999.0)]
    assert [u for u, _ in first] == pytest.approx([0.0, 500 / r, 999 / r])
    assert len({round(v, 9) for _, v in first}) == 1
    # along the second leg: the arc length goes on from 1000 mm at the bend
    second = [grain((1000.0, y, z), up) for y in (1.0, 500.0, 1000.0)]
    assert [u for u, _ in second] == pytest.approx([1001 / r, 1500 / r, 2000 / r])
    assert len({round(v, 9) for _, v in second}) == 1
    # a side face of the second leg, the same: its grain runs up the leg
    side = [grain((1000.0 + _HALF, y, _Z0), (1.0, 0.0, 0.0)) for y in (250.0, 750.0)]
    assert [u for u, _ in side] == pytest.approx([1250 / r, 1750 / r])
    # the whole length is the arc length, not the 1414 mm chord from end to end
    assert max(u for u, _ in second) - min(u for u, _ in first) == pytest.approx(2000 / r)


def test_a_coloured_mesh_still_carries_its_registry_material(build):
    """``color=`` wins the appearance of a Mesh, as on a solid; it does not take away
    what the mesh is made of. On main a coloured mesh lost its IfcMaterial, its
    Psets and its surface lay, so the cabin's coloured logs could not be textured."""
    out = build(_bent_log(color="#825833"))
    product = next(p for p in out.model.by_type("IfcProduct") if p.Name == "mesh:bent_log:storey:ground")
    materials = [rel.RelatingMaterial.Name for rel in out.model.by_type("IfcRelAssociatesMaterial")
                 if product in rel.RelatedObjects]
    assert materials == ["Timber_Log_Pine"]
    assert out.lay("mesh:bent_log:storey:ground", "Timber_Log_Pine").lay == "axis"
    # and the appearance is still the mesh's own colour, not the registry render
    styles = {round(s.SurfaceColour.Red, 3) for s in out.model.by_type("IfcSurfaceStyleShading")}
    assert round(0x82 / 255, 3) in styles


# ------------------------------------------------- the project's own textures (lite-step textures add)

def _project_lock(folder: Path, maps=("diff", "nor_gl", "arm"), size=(1500, 1500)) -> dict:
    """A ``model/textures`` folder as ``lite-step textures add red_brick`` leaves it."""
    from lite_step.surfaces import lock as lockfile

    files = {}
    for kind in maps:
        data = f"project red_brick {kind}".encode()
        relative = f"red_brick/red_brick_{kind}_1k.jpg"
        (folder / "red_brick").mkdir(parents=True, exist_ok=True)
        (folder / relative).write_bytes(data)
        files[kind] = {"1k": {"path": relative, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}}
    doc = {"textures": "1.0", "assets": {"red_brick": {
        "source": "polyhaven", "sizeMm": list(size), "files": files, "licence": "CC0-1.0",
        "authors": ["Rob Tuytel"], "url": "https://polyhaven.com/a/red_brick", "added": "2026-12-04"}}}
    lockfile.dump(doc, folder / lockfile.FILE_NAME)
    return doc


def test_a_texture_in_the_projects_lock_brings_its_normal_and_arm_maps(build, tmp_path):
    _project_lock(tmp_path / "textures")
    out = build(_wall())
    texture = out.doc.textures["red_brick"]
    assert set(texture.files) == {"diff", "nor_gl", "arm"}
    for kind in ("diff", "nor_gl", "arm"):
        file = texture.files[kind]["1k"]
        assert file.path == f"textures/red_brick/red_brick_{kind}_1k.jpg"
        assert (out.folder / file.path).read_bytes() == f"project red_brick {kind}".encode()
        assert file.sha256 == hashlib.sha256((out.folder / file.path).read_bytes()).hexdigest()
    assert texture.authors == ["Rob Tuytel"] and texture.licence == "CC0-1.0"
    # the registry's size of one repeat still wins over the asset's
    assert out.doc.materials["Brick_Red_DK"].size_mm == (1400, 1400)
    assert "warning: surfaces" not in out.err


def test_a_changed_file_in_the_lock_is_left_out_by_name_and_a_changed_colour_map_renders_flat(build, tmp_path):
    folder = tmp_path / "textures"
    _project_lock(folder)
    (folder / "red_brick" / "red_brick_arm_1k.jpg").write_bytes(b"edited by hand")
    out = build(_wall())
    assert set(out.doc.textures["red_brick"].files) == {"diff", "nor_gl"}
    assert "red_brick/red_brick_arm_1k.jpg does not match its sha256" in out.err

    (folder / "red_brick" / "red_brick_diff_1k.jpg").write_bytes(b"edited by hand")
    out = build(_wall())
    assert out.doc is None, "the only surfaced material has no usable colour map"
    assert "'Brick_Red_DK'" in out.err and "renders flat" in out.err


def test_a_broken_lock_is_named_and_the_bundled_texture_is_used(build, tmp_path):
    folder = tmp_path / "textures"
    folder.mkdir()
    (folder / "textures.lock.json").write_text('{"textures": "1.0", "assets": {}, "extra": 1}', encoding="utf-8")
    out = build(_wall())
    assert "textures.lock.json is refused" in out.err and "extra" in out.err
    assert out.doc.textures["red_brick"].files["diff"]["1k"].sha256 == hashlib.sha256(
        (TEXTURES_DIR / "red_brick_diff_1k.jpg").read_bytes()).hexdigest()


def test_a_surface_with_no_size_of_its_own_takes_the_size_the_lock_recorded(tmp_path):
    from lite_step.surfaces import lock as lockfile
    from lite_step.surfaces.resolve import ProjectTextures, SurfacePlan, _material_entry

    _project_lock(tmp_path, maps=("diff",), size=(1400, 700))
    mdef = MATERIALS["Brick_Red_DK"].model_copy(update={"surface": Surface(asset="red_brick")})
    assert mdef.surface_size_mm is None
    plan = SurfacePlan()
    assert _material_entry("Brick_Red_DK", mdef, plan) is None and "no real size" in plan.warnings[0]
    plan = SurfacePlan()
    textures = ProjectTextures(tmp_path, lockfile.load(tmp_path / "textures.lock.json"))
    entry = _material_entry("Brick_Red_DK", mdef, plan, textures)
    assert entry["sizeMm"] == [1400, 700] and plan.warnings == []
