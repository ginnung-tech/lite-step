"""tools/survey/layers.py: prepared point tiles, layers and evidence scenes (contract ``layers`` 1.0).

The fixtures under ``fixtures/layers`` are the contract's own (the native engine reads the same
files): what this tool writes must pass the checks that refuse them, and what it reads must decode
to the points the contract names.
"""
from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from tools.factorgraph import staged
from tools.survey import layers as L
from tools.survey.__main__ import main as survey_main

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "layers"
REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKS = {"layer.json": L.check_layer, "points.json": L.check_points, "frames.json": L.check_frames,
          "scene.json": L.check_scene, "standing.json": staged.check_standing}
COMMIT = "3f9c0a1b2c3d4e5f60718293a4b5c6d7e8f90123"


def _load(rel: str) -> dict:
    return json.loads((FIXTURES / rel).read_text(encoding="utf-8"))


def _tokens(path: str) -> list:
    out: list = []
    for part in path.split("."):
        indices = [int(i) for i in re.findall(r"\[(\d+)\]", part)]
        out.append(re.sub(r"\[\d+\]", "", part))
        out.extend(indices)
    return out


def _change(doc: dict, path: str, value=None, delete: bool = False) -> None:
    *head, last = _tokens(path)
    node = doc
    for key in head:
        node = node[key]
    if delete:
        del node[last]
    else:
        node[last] = value


# ------------------------------------------------------------------ the contract

@pytest.mark.parametrize("rel", ["box-layer/layer.json", "box-layer/cloud/points.json", "box-layer/frames.json",
                                 "box-evidence/scene.json", "box-evidence/cloud/points.json", "box-evidence/frames.json",
                                 "round-evidence/survey/rounds/3/evidence/r3-box-top/scene.json"])
def test_the_contracts_records_are_accepted(rel):
    assert CHECKS[Path(rel).name](_load(rel)) is None


LATER_LAYERS = ("1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7")


def _not_read_here(case: dict) -> str | None:
    """Lite-STEP writes and reads layer records 1.0 (and evidence scenes 1.0 and 1.1): a case about a later layer
    record (its base is not vendored, or it sets a later `layers`) is the engine's to check, not this reader's."""
    if not (FIXTURES / case["base"]).is_file():
        return f"{case['base']} is a later layer record (not vendored here)"
    version = case.get("set", {}).get("layers")
    if version in LATER_LAYERS:  # an unknown version (2.0) is still this reader's to refuse
        return f"a layers {version} record"
    return None


@pytest.mark.parametrize("case", _load("invalid.json")["cases"], ids=lambda c: c["why"])
def test_each_refusal_names_its_field(case):
    why_not = _not_read_here(case)
    if why_not:
        pytest.skip(why_not)
    doc = _load(case["base"])
    for key, value in case.get("set", {}).items():
        _change(doc, key, value)
    for key in case.get("delete", []):
        _change(doc, key, delete=True)
    refused = CHECKS[Path(case["base"]).name](doc)
    assert refused is not None, case["why"]
    assert refused["path"] == case["path"]


def test_an_evidence_cloud_is_small_by_rule():
    assert L.check_scene_cloud(_load("box-evidence/cloud/points.json")) is None
    assert L.check_scene_cloud(_load("box-layer/cloud/points.json"))["path"] == "cloud"     # it has levels


def test_the_contracts_cloud_decodes_to_the_points_it_names():
    expected = _load("expected.json")
    layer = _load("box-layer/layer.json")
    cloud = L.read_tiles(FIXTURES / "box-layer" / "cloud" / "points.json")
    assert len(cloud.xyz) == expected["box-layer"]["count"]
    world = L.world_of(cloud.xyz, layer["transform"])
    for point in expected["points"]:
        nearest = np.linalg.norm(world - np.array(point["world"]), axis=1).min()
        assert nearest < 1e-4, point["name"]
    top = np.isclose(cloud.xyz[:, 2], 1.0, atol=1e-4)
    assert int(top.sum()) == expected["box-layer"]["topPoints"]
    assert set(cloud.deviation_mm[top]) == {float(expected["box-layer"]["topDeviationMm"])}
    assert np.isnan(cloud.deviation_mm[np.isclose(cloud.xyz[:, 2], 0.0, atol=1e-4)]).all()   # not measured


@pytest.mark.parametrize("entry", _load("expected.json")["arrays"], ids=lambda e: e["file"])
def test_arrays_are_read_or_refused(entry):
    path = FIXTURES / "arrays" / entry["file"]
    if entry["ok"]:
        array = L.read_npy(path)
        assert list(array.shape) == entry["shape"]
        assert array.dtype == np.dtype(entry["descr"])
    else:
        with pytest.raises(L.LayerError):
            L.read_npy(path)


def test_vendored_fixtures_match_the_contract():
    here = os.environ.get("GINNUNG_CONTRACTS_DIR")
    source = Path(here) / "layers" / "fixtures" if here else REPO_ROOT.parent / "infrastructure" / "contracts" / "layers" / "fixtures"
    if not source.is_dir():
        pytest.skip("the layers contract fixtures are not on this machine (set GINNUNG_CONTRACTS_DIR)")
    for vendored in sorted(p for p in FIXTURES.rglob("*") if p.is_file()):
        theirs = source / vendored.relative_to(FIXTURES)
        assert theirs.is_file(), f"{vendored.relative_to(FIXTURES)} is not in the contract"
        ours_bytes, theirs_bytes = vendored.read_bytes(), theirs.read_bytes()
        if vendored.suffix in (".json",):
            ours_bytes, theirs_bytes = ours_bytes.replace(b"\r\n", b"\n"), theirs_bytes.replace(b"\r\n", b"\n")
        assert ours_bytes == theirs_bytes, vendored.relative_to(FIXTURES)


# ------------------------------------------------------------------------- tiles

def _cloud(n=180_000, seed=7) -> L.Cloud:
    rng = np.random.default_rng(seed)
    xyz = rng.uniform((-3.0, 0.0, 0.0), (9.0, 6.0, 4.0), size=(n, 3))
    rgb = rng.integers(0, 256, size=(n, 3), dtype=np.uint8)
    dev = rng.normal(0.0, 40.0, size=n)
    dev[::50] = np.nan
    return L.Cloud(xyz, rgb, dev)


def test_tiles_keep_every_point_once_within_the_stated_precision(tmp_path):
    cloud = _cloud()
    report = L.write_tiles(cloud, tmp_path)
    index = report["index"]
    assert L.check_points(index) is None
    assert index["count"] + report["dropped"] == len(cloud.xyz)
    assert report["dropped"] == 0
    assert max(t["points"] for t in index["tiles"]) <= L.TILE_MAX_POINTS
    assert [lvl["level"] for lvl in index["levels"]] == list(range(len(index["levels"])))
    assert len(index["levels"]) >= 2, "a cloud this dense needs more than one level"
    back = L.read_tiles(tmp_path / "points.json")
    order_a = np.lexsort(np.round(cloud.xyz, 2).T)
    order_b = np.lexsort(np.round(back.xyz, 2).T)
    # 16 bits across a tile no wider than the cloud (12 m): well under a millimetre.
    assert np.abs(np.sort(cloud.xyz, axis=0) - np.sort(back.xyz, axis=0)).max() < 0.0005
    assert sorted(map(tuple, cloud.rgb[order_a][:50].tolist())) == sorted(map(tuple, back.rgb[order_b][:50].tolist()))
    assert int(np.isnan(back.deviation_mm).sum()) == int(np.isnan(cloud.deviation_mm).sum())


def test_each_level_is_evenly_spaced_and_coarser_levels_come_first(tmp_path):
    index = L.write_tiles(_cloud(), tmp_path)["index"]
    spacings = [lvl["spacingM"] for lvl in index["levels"]]
    assert all(a == pytest.approx(2 * b) for a, b in zip(spacings, spacings[1:]))
    assert index["levels"][0]["tiles"] == 1
    # level 0 alone is a thinned picture of the whole cloud: its box is nearly the cloud's
    level0 = index["tiles"][0]
    assert np.allclose(level0["box"]["min"], index["bounds"]["min"], atol=spacings[0])
    assert np.allclose(level0["box"]["max"], index["bounds"]["max"], atol=spacings[0])


def test_building_is_deterministic(tmp_path):
    a = L.write_tiles(_cloud(20_000), tmp_path / "a")["index"]
    b = L.write_tiles(_cloud(20_000), tmp_path / "b")["index"]
    assert a == b
    for tile in a["tiles"]:
        assert (tmp_path / "a" / f"{tile['id']}.pos.npy.gz").read_bytes() == (tmp_path / "b" / f"{tile['id']}.pos.npy.gz").read_bytes()


def test_a_cloud_with_bad_numbers_is_refused():
    with pytest.raises(L.LayerError, match="not finite"):
        L.Cloud(np.array([[0.0, 0.0, np.nan]]))
    with pytest.raises(L.LayerError, match="at least one point"):
        L.Cloud(np.zeros((0, 3)))


# -------------------------------------------------------------------- the commands

def _write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, dev: np.ndarray | None = None) -> None:
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}",
              "property float x", "property float y", "property float z",
              "property uchar red", "property uchar green", "property uchar blue"]
    if dev is not None:
        header.append("property float deviation_mm")
    header.append("end_header")
    rows = b""
    for i in range(len(xyz)):
        rows += struct.pack("<3f3B", *xyz[i], *rgb[i]) + (struct.pack("<f", dev[i]) if dev is not None else b"")
    path.write_bytes(("\n".join(header) + "\n").encode("ascii") + rows)


# The model's frame: a 2 m box at (10..8, 20..22, 0..2); the reconstruction's own frame is the unit
# cube, half the size and a quarter turn away (the contract fixture's transform).
PAIRS = [([0, 0, 0], [10, 20, 0]), ([1, 0, 0], [10, 22, 0]), ([0, 1, 0], [8, 20, 0]), ([0, 0, 1], [10, 20, 2]),
         ([1, 1, 1], [8, 22, 2])]


@pytest.fixture
def workdir(tmp_path):
    rng = np.random.default_rng(3)
    xyz = rng.uniform(0.0, 1.0, size=(4000, 3))
    xyz[:, 2] = np.where(rng.random(4000) < 0.5, 1.0, xyz[:, 2])          # a dense top face
    rgb = rng.integers(0, 256, size=(4000, 3), dtype=np.uint8)
    dev = np.where(xyz[:, 2] == 1.0, 12.0, 0.0)
    (tmp_path / "recon").mkdir()
    _write_ply(tmp_path / "recon" / "cloud.ply", xyz, rgb, dev)
    (tmp_path / "align.json").write_text(json.dumps({"points": [{"recon": r, "world": w} for r, w in PAIRS]}), encoding="utf-8")
    return tmp_path


def _run(argv, capsys) -> tuple[int, dict]:
    capsys.readouterr()
    code = survey_main(argv)
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_layer_command_writes_a_layer_the_contract_accepts(workdir, capsys):
    code, out = _run(["layer", "--workdir", str(workdir), "--id", "site", "--title", "Site scan", "--points", "recon/cloud.ply",
                      "--align", "align.json", "--source-kind", "lidar", "--model-commit", COMMIT], capsys)
    assert code == 0, out
    assert out["points"] == 4000 and out["dropped"] == 0 and out["gate"]["passed"] is True
    root = workdir / "model" / "layers" / "site"
    layer = json.loads((root / "layer.json").read_text(encoding="utf-8"))
    assert L.check_layer(layer) is None
    assert layer["modelCommit"] == COMMIT and layer["source"]["kind"] == "lidar"
    assert layer["transform"]["scale"] == pytest.approx(2.0)
    assert [p["residualMm"] for p in layer["alignment"]["points"]] == [0.0] * len(PAIRS)
    # the tiles stay in the reconstruction's own frame; the transform puts them in the model's
    cloud = L.read_tiles(root / "cloud" / "points.json")
    assert cloud.xyz.min() >= -1e-6 and cloud.xyz.max() <= 1.0 + 1e-6
    world = L.world_of(cloud.xyz, layer["transform"])
    assert np.allclose(world.min(axis=0), [8, 20, 0], atol=0.01) and np.allclose(world.max(axis=0), [10, 22, 2], atol=0.01)


def test_a_cloud_without_an_alignment_is_refused(workdir, capsys):
    code, out = _run(["layer", "--workdir", str(workdir), "--id", "site", "--points", "recon/cloud.ply"], capsys)
    assert code == 2 and "--align" in out["error"]
    assert not (workdir / "model" / "layers" / "site" / "layer.json").exists()


def test_an_alignment_whose_points_disagree_is_written_with_a_failed_gate(workdir, capsys):
    pairs = [{"recon": r, "world": w} for r, w in PAIRS]
    pairs[1]["world"] = [10, 25, 0]                                     # one wrong pair, three metres off
    (workdir / "align.json").write_text(json.dumps({"points": pairs}), encoding="utf-8")
    code, out = _run(["layer", "--workdir", str(workdir), "--id", "site", "--points", "recon/cloud.ply", "--align", "align.json",
                      "--model-commit", COMMIT], capsys)
    assert code == 0 and out["gate"]["passed"] is False
    layer = json.loads((workdir / "model" / "layers" / "site" / "layer.json").read_text(encoding="utf-8"))
    assert L.check_layer(layer) is None                                  # a failed gate is still a valid record
    assert max(p["residualMm"] for p in layer["alignment"]["points"]) > 500


def _scene_spec(box=None) -> dict:
    return {"title": "The box's top against the scan", "sourceKind": "lidar", "layer": "site",
            "claim": {"text": "box:top lies 12 mm below the measured surface", "refs": ["box:top"], "valueMm": 12,
                      "toleranceMm": 10, "method": "every top point carries +12 mm",
                      "from": {"tool": "manual", "round": None, "finding": None}},
            "box": box or {"min": [7.5, 19.5, 1.5], "max": [10.5, 22.5, 2.5]},
            "measurements": [{"id": "height", "from": [9, 21, 0], "to": [9, 21, 2], "evidenceMm": 2012, "modelMm": 2000,
                              "label": "scan 2,012 mm · model 2,000 mm · +12 mm"}]}


def test_scene_command_crops_the_cloud_to_the_box_and_keeps_the_numbers_as_given(workdir, capsys):
    (workdir / "spec.json").write_text(json.dumps(_scene_spec()), encoding="utf-8")
    code, out = _run(["scene", "--workdir", str(workdir), "--id", "box-top", "--spec", "spec.json", "--points", "recon/cloud.ply",
                      "--align", "align.json", "--model-commit", COMMIT], capsys)
    assert code == 0, out
    root = workdir / "model" / "evidence" / "box-top"
    scene = json.loads((root / "scene.json").read_text(encoding="utf-8"))
    assert L.check_scene(scene) is None
    index = json.loads((root / "cloud" / "points.json").read_text(encoding="utf-8"))
    assert L.check_scene_cloud(index) is None
    world = L.world_of(L.read_tiles(root / "cloud" / "points.json").xyz, scene["transform"])
    assert 0 < out["points"] < 4000 and len(world) == out["points"]
    assert world[:, 2].min() >= 1.5 - 1e-3, "only the points inside the box are kept"
    m = scene["measurements"][0]
    assert (m["evidenceMm"], m["modelMm"], m["differenceMm"]) == (2012, 2000, 12)
    assert m["label"] == "scan 2,012 mm · model 2,000 mm · +12 mm"
    assert scene["view"]["perspective_camera"]["field_of_view"] == 50.0     # a view that frames the box


def test_a_scene_over_the_point_limit_is_refused_with_the_count(workdir, capsys, monkeypatch):
    monkeypatch.setattr(L, "SCENE_MAX_POINTS", 500)
    (workdir / "spec.json").write_text(json.dumps(_scene_spec()), encoding="utf-8")
    code, out = _run(["scene", "--workdir", str(workdir), "--id", "box-top", "--spec", "spec.json", "--points", "recon/cloud.ply",
                      "--align", "align.json", "--model-commit", COMMIT], capsys)
    assert code == 2
    assert "at most 500" in out["error"] and "tighten the box" in out["error"]
    assert not (workdir / "model" / "evidence" / "box-top" / "scene.json").exists()


def test_a_scene_whose_numbers_do_not_add_up_is_refused(workdir, capsys):
    spec = _scene_spec()
    spec["measurements"][0]["differenceMm"] = 99
    (workdir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    code, out = _run(["scene", "--workdir", str(workdir), "--id", "box-top", "--spec", "spec.json", "--model-commit", COMMIT], capsys)
    assert code == 2 and "measurements[0].differenceMm" in out["error"]


def test_frames_come_from_the_surveys_passed_perspective_cameras(workdir, capsys):
    cv2 = pytest.importorskip("cv2")
    survey = workdir / "survey"
    (survey / "sources").mkdir(parents=True)
    picture = np.zeros((900, 1600, 3), dtype=np.uint8)
    picture[:, :, 1] = 120
    cv2.imwrite(str(survey / "sources" / "f1.png"), picture)
    cv2.imwrite(str(survey / "sources" / "plan.png"), picture)
    cv2.imwrite(str(survey / "sources" / "f2.png"), picture)
    camera = {"kind": "perspective", "viewPoint": [9, 13, 1.7], "direction": [0, 1, 0], "upVector": [0, 0, 1],
              "fieldOfView": 60, "imageW": 1600, "imageH": 900}
    (survey / "sources.json").write_text(json.dumps({"version": "1.1", "sources": [
        {"id": "f1", "file": "sources/f1.png"}, {"id": "plan", "file": "sources/plan.png"},
        {"id": "f2", "file": "sources/f2.png"}]}), encoding="utf-8")
    (survey / "cameras.json").write_text(json.dumps({"version": "1.2", "cameras": [
        {"source": "f1", "version": 1, "gate": "failed", "camera": dict(camera, fieldOfView=20)},
        {"source": "f1", "version": 2, "gate": "passed", "camera": camera},
        {"source": "plan", "version": 1, "gate": "passed", "camera": {"kind": "ortho"}},
        {"source": "f2", "version": 1, "gate": "passed", "camera": dict(camera, viewPoint=[2, 13, 1.7])}]}),
        encoding="utf-8")
    (workdir / "model" / "layers" / "photos").mkdir(parents=True)
    (workdir / "model" / "layers" / "photos" / "frames.json").write_text("{}", encoding="utf-8")  # an older layer's
    code, out = _run(["layer", "--workdir", str(workdir), "--id", "photos", "--frames", "all", "--source-kind", "photos",
                      "--model-commit", COMMIT], capsys)
    assert code == 0, out
    root = workdir / "model" / "layers" / "photos"
    # one frames item per picture: Datum shows a whole item through one of its frames, so a shared item drew the
    # other cameras across the photo
    docs = [json.loads((root / f"frames-{n}.json").read_text(encoding="utf-8")) for n in (1, 2)]
    assert all(L.check_frames(d) is None for d in docs)
    assert [[f["id"] for f in d["items"]] for d in docs] == [["f1"], ["f2"]], "a drawing's ortho camera is not a frame"
    assert not (root / "frames.json").exists(), "no item names it any more"
    frame = docs[0]["items"][0]
    assert frame["camera"]["fieldOfView"] == 60, "the latest PASSED camera"
    assert (frame["w"], frame["h"]) == (1024, 576), "a thumbnail, at most 1024 px on the long side"
    assert (root / frame["image"]).is_file()
    layer = json.loads((root / "layer.json").read_text(encoding="utf-8"))
    assert [(i["kind"], i["file"]) for i in layer["items"]] == [("frames", "frames-1.json"), ("frames", "frames-2.json")]
    assert L.check_layer(layer) is None and layer["transform"]["scale"] == 1.0


def test_a_path_outside_the_working_directory_is_refused(workdir, capsys):
    outside = workdir.parent / "elsewhere.ply"
    outside.write_bytes((workdir / "recon" / "cloud.ply").read_bytes())
    good = {"--points": "recon/cloud.ply", "--align": "align.json"}
    for flag, value in (("--points", "../elsewhere.ply"), ("--align", "../align.json"), ("--out", "../out")):
        options = dict(good, **{flag: value})
        argv = ["layer", "--workdir", str(workdir), "--id", "site", "--model-commit", COMMIT]
        for name, given in options.items():
            argv += [name, given]
        code, out = _run(argv, capsys)
        assert code == 2 and "outside" in out["error"], (flag, out)
    assert not (workdir.parent / "out").exists()


def test_an_array_that_unpacks_past_the_limit_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "MAX_ARRAY_BYTES", 1000)
    big = tmp_path / "big.npy.gz"
    big.write_bytes(L._gz(L.npy_bytes(np.zeros(5000, dtype=np.uint8), "|u1")))
    with pytest.raises(L.LayerError, match="more than 1000 bytes"):
        L.read_npy(big)
    (tmp_path / "junk.npy.gz").write_bytes(b"not gzip at all")
    with pytest.raises(L.LayerError, match="not a gzip file"):
        L.read_npy(tmp_path / "junk.npy.gz")
