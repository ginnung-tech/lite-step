"""tools/blender/surfaces.py: the surfaces sidecar applied in Blender (contract ``surfaces`` 1.0).

Everything that needs no Blender is tested here. The last test runs a real background Blender with
Bonsai when ``BLENDER_BIN`` names one, and is skipped otherwise: it never touches a running Blender
or its settings.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE = REPO_ROOT / "tools" / "blender" / "surfaces.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "surfaces"


def _load():
    spec = importlib.util.spec_from_file_location("blender_surfaces_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S = _load()


@pytest.fixture
def sidecar(tmp_path):
    """The contract's valid sidecar with real files behind its two colour maps."""
    doc = json.loads((FIXTURES / "sidecar-valid.json").read_text(encoding="utf-8"))
    for slug, texture in doc["textures"].items():
        texture["files"] = {"diff": texture["files"]["diff"]}
        entry = texture["files"]["diff"]["1k"]
        target = tmp_path / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"picture of {slug}".encode())
        entry["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    path = tmp_path / "output.surfaces.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path, doc


def test_the_sidecar_lies_beside_the_ifc():
    assert S.sidecar_for(os.path.join("work", "output.ifc")) == os.path.join("work", "output.surfaces.json")


def test_a_valid_sidecar_is_read_and_its_pictures_found(sidecar):
    path, doc = sidecar
    read = S.read_sidecar(str(path))
    files, refused = S.texture_files(read, str(path))
    assert refused == {}
    assert set(files) == set(doc["textures"])
    assert all(os.path.isfile(p) for p in files.values())


@pytest.mark.parametrize("change, word", [
    ({"surfaces": "2.0"}, "surfaces"), ({"frame": "y-up"}, "frame"), ({"units": "m"}, "units"), ({"extra": 1}, "extra"),
])
def test_a_sidecar_of_another_shape_is_refused(sidecar, change, word):
    path, doc = sidecar
    path.write_text(json.dumps(dict(doc, **change)), encoding="utf-8")
    with pytest.raises(S.SurfacesError, match=word):
        S.read_sidecar(str(path))


def test_a_picture_that_is_missing_changed_or_outside_the_folder_is_refused(sidecar):
    path, doc = sidecar
    brick = path.parent / doc["textures"]["red_brick"]["files"]["diff"]["1k"]["path"]
    brick.write_bytes(b"something else")
    files, refused = S.texture_files(doc, str(path))
    assert "sha256" in refused["red_brick"] and "red_brick" not in files
    brick.unlink()
    assert "missing file" in S.texture_files(doc, str(path))[1]["red_brick"]
    doc["textures"]["red_brick"]["files"]["diff"]["1k"]["path"] = "../elsewhere.jpg"
    assert "leaves the sidecar's folder" in S.texture_files(doc, str(path))[1]["red_brick"]
    assert "coated_pine_02" in S.texture_files(doc, str(path))[0], "the other texture is still found"


def test_the_normal_and_arm_maps_are_found_beside_the_colour_map_and_a_bad_one_is_left_out_by_name(sidecar):
    path, doc = sidecar
    folder = path.parent / "textures" / "red_brick"
    for kind in ("nor_gl", "arm"):
        (folder / f"red_brick_{kind}_1k.jpg").write_bytes(f"{kind} of red_brick".encode())
        doc["textures"]["red_brick"]["files"][kind] = {"1k": {
            "path": f"textures/red_brick/red_brick_{kind}_1k.jpg",
            "sha256": hashlib.sha256(f"{kind} of red_brick".encode()).hexdigest()}}
    found, left_out = S.extra_map_files(doc, str(path))
    assert set(found) == {"red_brick"} and set(found["red_brick"]) == {"nor_gl", "arm"}
    assert left_out == []
    (folder / "red_brick_arm_1k.jpg").write_bytes(b"edited")
    found, left_out = S.extra_map_files(doc, str(path))
    assert set(found["red_brick"]) == {"nor_gl"}
    assert left_out == [("red_brick", "arm", "textures/red_brick/red_brick_arm_1k.jpg does not match its sha256")]
    assert S.texture_files(doc, str(path))[1] == {}, "the colour map still applies"


def test_lay_arguments_give_the_shared_mapping_what_the_sidecar_says(sidecar):
    _path, doc = sidecar
    mapping = S._mapping()
    wall = S.lay_arguments(doc, mapping, "2O2Fr$t4X7Zf8NOew3FLOH", "Brick_Red_DK")
    assert wall["frame"] == {"origin": (1000, 2000, 0), "u": (1, 0, 0), "v": (0, 0, 1)} and wall["size_mm"] == (1200, 600)
    # the contract's own golden case for this wall face
    assert mapping.uv((2200.0, 2000.0, 600.0), (0.0, -1.0, 0.0), **wall) == pytest.approx((1.0, 1.0))
    beam = S.lay_arguments(doc, mapping, "0jf0rYHfX3RAB3bSIRjmoa", "Glulam_GL28h")
    assert beam["path"] == [(0, 0, 2400), (4200, 0, 3100)] and beam["path_v"] == (0, 1, 0) and "frame" not in beam
    plain = S.lay_arguments(doc, mapping, "0000000000000000000000", "Brick_Red_DK")
    assert "frame" not in plain and "path" not in plain, "an element with no entry uses the world frame"


def test_the_mapping_blender_uses_is_the_one_in_lite_step():
    from lite_step.surfaces import mapping as ours

    theirs = S._mapping()
    golden = json.loads((FIXTURES / "mapping.json").read_text(encoding="utf-8"))["cases"][0]
    kw = {k: golden[k] for k in ("size_mm", "grain")}
    kw["frame"] = golden["frame"]
    assert theirs.uv(golden["point"], golden["normal"], **kw) == ours.uv(golden["point"], golden["normal"], **kw)


def test_the_built_extension_carries_the_mapping(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    try:
        import build
    finally:
        sys.path.pop(0)
    monkeypatch.setattr(build, "TOOLS_DIR", str(tmp_path))
    build.build_blender()
    with zipfile.ZipFile(tmp_path / "blender-litestep.zip") as zf:
        names = set(zf.namelist())
        assert {"surfaces.py", "surfaces_mapping.py", "__init__.py"} <= names
        assert zf.read("surfaces_mapping.py") == (REPO_ROOT / "lite_step" / "surfaces" / "mapping.py").read_bytes()


IN_BLENDER = r'''
import importlib.util, json, sys
import bpy
ifc_path, module_path = sys.argv[sys.argv.index("--") + 1:][:2]
spec = importlib.util.spec_from_file_location("ls_surfaces", module_path)
surfaces = importlib.util.module_from_spec(spec); spec.loader.exec_module(surfaces)
bpy.ops.bim.load_project(filepath=ifc_path)
import bonsai.tool as tool
report = surfaces.apply(surfaces.sidecar_for(ifc_path))
out = {"report": report, "again": surfaces.apply(surfaces.sidecar_for(ifc_path))["textured"], "objects": {}}
for obj in bpy.data.objects:
    entity = tool.Ifc.get_entity(obj) if obj.type == "MESH" else None
    if entity is None or not entity.Name:
        continue
    layer = obj.data.uv_layers.get(surfaces.UV_LAYER)
    out["objects"][entity.Name] = {
        "uv": None if layer is None else [min(d.uv[0] for d in layer.data), max(d.uv[0] for d in layer.data),
                                          min(d.uv[1] for d in layer.data), max(d.uv[1] for d in layer.data)],
        "materials": [m.name for m in obj.data.materials if m]}
print("RESULT " + json.dumps(out))
'''

MODEL = '''
from lite_step import compile_main
from lite_step.models import Project, Storey, Point, Wall, Roof, Slab, Box, Extrude, Sweep, Material

def generate_project():
    proj = Project(name="surfaces")
    storey = Storey(name="ground", elevation=0)
    proj.add_storey(storey)
    wall = Wall(name="south")
    wall.add(Box(start=Point(x=1000, y=2000, z=0), end=Point(x=5800, y=2108, z=2400), material="Brick_Red_DK"))
    storey.add(wall)
    roof = Roof(name="roof")
    roof.add(Sweep(name="rafter", material=Material(key="Timber_C24", profile_mm=(45, 195)),
                   path=[Point(x=0, y=0, z=2400), Point(x=4200, y=0, z=3100)]))
    storey.add(roof)
    slab = Slab(name="floor")
    slab.add(Extrude(name="boards", thickness=22, material="Chipboard_P6",
                     contour=[Point(x=7000, y=0, z=0), Point(x=9000, y=0, z=0), Point(x=9000, y=4000, z=0), Point(x=7000, y=4000, z=0)]))
    storey.add(slab)
    return proj

result = generate_project()

if __name__ == "__main__":
    compile_main()
'''


@pytest.mark.skipif(not os.environ.get("BLENDER_BIN"), reason="set BLENDER_BIN to a Blender with Bonsai to run this")
def test_in_a_real_blender_the_wall_and_the_rafter_are_textured_along_their_lay(tmp_path):
    (tmp_path / "output.py").write_text(MODEL, encoding="utf-8")
    compiled = subprocess.run([sys.executable, "-m", "lite_step", "output.py", "-o", "output.ifc"], cwd=tmp_path,
                              env=dict(os.environ, PYTHONPATH=str(REPO_ROOT)), capture_output=True, text=True, timeout=600)
    assert compiled.returncode == 0 and (tmp_path / "output.surfaces.json").is_file(), compiled.stderr[-600:]
    script = tmp_path / "in_blender.py"
    script.write_text(IN_BLENDER, encoding="utf-8")
    # --background, and no --factory-startup: Bonsai is the person's own install, and nothing is reset.
    ran = subprocess.run([os.environ["BLENDER_BIN"], "--background", "--python", str(script), "--",
                          str(tmp_path / "output.ifc"), str(MODULE)], capture_output=True, text=True, timeout=900)
    line = next((row for row in ran.stdout.splitlines() if row.startswith("RESULT ")), None)
    assert line is not None, ran.stdout[-1500:] + ran.stderr[-1500:]
    out = json.loads(line[len("RESULT "):])
    assert out["report"]["textured"] == 2 and out["report"]["flat"] == [] and out["again"] == 2
    wall = out["objects"]["wall:south:storey:ground"]
    assert wall["materials"] == ["LiteStep Brick_Red_DK"]
    assert wall["uv"][1] == pytest.approx(4.0, abs=1e-4) and wall["uv"][3] == pytest.approx(4.0, abs=1e-4)   # 4.8 m / 1.2 m, 2.4 m / 0.6 m
    rafter = out["objects"]["sweep:rafter:roof:roof:storey:ground"]
    assert rafter["materials"] == ["LiteStep Timber_C24"]
    assert rafter["uv"][1] == pytest.approx((4200 ** 2 + 700 ** 2) ** 0.5 / 2000.0, abs=1e-3)               # grain along its length
    floor = out["objects"]["extrude:boards:slab:floor:storey:ground"]
    assert floor["uv"] is None and not any(m.startswith("LiteStep ") for m in floor["materials"])


# ------------------------------------------------- the Surfaces box after a push

def _pushed(tmp_path):
    """What a push leaves: the compile's folder with output.ifc and its sidecar, and the IFC
    written again as model.ifc beside the presentation shell."""
    compile_dir, shell_dir = tmp_path / "project" / "model", tmp_path / "shell"
    compile_dir.mkdir(parents=True)
    shell_dir.mkdir()
    sidecar = compile_dir / "output.surfaces.json"
    sidecar.write_text("{}", encoding="utf-8")
    loaded = shell_dir / "model.ifc"
    loaded.write_text("ISO-10303-21;", encoding="utf-8")
    return str(loaded), str(sidecar)


def test_the_sidecar_a_push_applied_is_found_for_the_ifc_it_was_applied_to(tmp_path):
    loaded, sidecar = _pushed(tmp_path)
    scene: dict = {}
    assert S.current_sidecar(scene, loaded) is None, "model.ifc has no model.surfaces.json beside it"
    S.remember(scene, loaded, sidecar)
    assert S.current_sidecar(scene, loaded) == os.path.abspath(sidecar)
    other = tmp_path / "shell" / "other.ifc"
    assert S.current_sidecar(scene, str(other)) is None, "another IFC does not inherit the record"
    beside = tmp_path / "shell" / "other.surfaces.json"
    beside.write_text("{}", encoding="utf-8")
    assert S.current_sidecar(scene, str(other)) == str(beside)
    os.remove(sidecar)
    assert S.current_sidecar(scene, loaded) is None, "a record whose file is gone is not offered"
    assert S.current_sidecar(scene, None) is None


def test_the_bridge_records_the_sidecar_a_push_named_so_the_panel_offers_it(tmp_path, monkeypatch):
    """The panel said "No .surfaces.json" after a push that applied one: it looked for
    model.surfaces.json beside the shell's model.ifc, not for the file the push named."""
    import types

    loaded, sidecar = _pushed(tmp_path)
    scene: dict = {}
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.context = types.SimpleNamespace(scene=scene)
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)
    package = "litestep_blender_bridge_under_test"
    pkg = types.ModuleType(package)
    pkg.__path__ = [str(MODULE.parent)]
    monkeypatch.setitem(sys.modules, package, pkg)
    modules = {}
    for name in ("surfaces", "bridge"):
        spec = importlib.util.spec_from_file_location(f"{package}.{name}", MODULE.parent / f"{name}.py")
        modules[name] = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, f"{package}.{name}", modules[name])
        spec.loader.exec_module(modules[name])
    applied = []
    monkeypatch.setattr(modules["surfaces"], "apply", lambda path: applied.append(path) or {})

    modules["bridge"]._apply_surfaces(loaded, sidecar)
    assert applied == [sidecar]
    assert modules["surfaces"].current_sidecar(scene, loaded) == os.path.abspath(sidecar)
    assert not hasattr(modules["bridge"], "_remap_materials_to_pbr"), "no master materials to rebind to"


class _FakeNode:
    def __init__(self, kind):
        self.kind, self.operation, self.location = kind, None, None
        self.inputs = _FakeSockets(self, "in")
        self.outputs = _FakeSockets(self, "out")


class _FakeSocket:
    def __init__(self, node, name):
        self.node, self.name, self.default_value = node, name, None


class _FakeSockets:
    def __init__(self, node, side):
        self.node, self.side, self.made = node, side, {}

    def __getitem__(self, key):
        return self.made.setdefault(key, _FakeSocket(self.node, key))


class _FakeTree:
    def __init__(self):
        self.nodes, self.links = self, self
        self.made, self.linked = [], []

    def new(self, kind_or_from, to=None):
        if to is not None:                       # links.new(from, to)
            self.linked.append((kind_or_from, to))
            return None
        node = _FakeNode(kind_or_from)
        self.made.append(node)
        return node


def _evaluate(tree, socket, uv):
    """Follow the fake node graph back from ``socket`` with the baked ``uv``."""
    node = socket.node
    if node.kind == "ShaderNodeUVMap":
        return uv
    feeding = {to.name: frm for frm, to in tree.linked if to.node is node}
    value = lambda name: _evaluate(tree, feeding[name], uv) if name in feeding else node.inputs[name].default_value
    if node.kind == "ShaderNodeSeparateXYZ":
        u, v = value("Vector")
        return u if socket.name == "X" else v
    if node.kind == "ShaderNodeMath" and node.operation == "FLOOR":
        import math
        return math.floor(value(0))
    if node.kind == "ShaderNodeMath" and node.operation == "MULTIPLY_ADD":
        return value(0) * value(1) + value(2)
    if node.kind == "ShaderNodeCombineXYZ":
        return (value("X"), value("Y"))
    raise AssertionError(node.kind)


def test_row_offset_moves_every_other_row_by_the_fraction_in_blender_too():
    tree = _FakeTree()
    uv_map = tree.nodes.new("ShaderNodeUVMap")
    out = S._row_offset(tree, uv_map, {"kind": "row_offset", "fraction": [1, 2]})
    socket = out.outputs["UV"]
    assert _evaluate(tree, socket, (0.25, 0.5)) == (0.25, 0.5)        # row 0: as baked
    assert _evaluate(tree, socket, (0.25, 1.5)) == (0.75, 1.5)        # row 1: half an image on
    assert _evaluate(tree, socket, (0.25, 2.5)) == (1.25, 2.5)        # row 2: a whole image on
    assert _evaluate(tree, socket, (0.25, -0.5)) == (-0.25, -0.5)     # below the origin too
    assert S._row_offset(tree, uv_map, {"kind": "plain"}) is uv_map
    assert S._row_offset(tree, uv_map, {"kind": "stochastic"}) is uv_map
