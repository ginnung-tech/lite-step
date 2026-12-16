"""Contracts factor-graph 1.0 and camera-evidence 1.0 (infrastructure ``contracts/``): their fixtures, the graph as a
document and back, every registered type listed, a freed level found by a solve, camera evidence as factors, the
lens rules."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from tools.factorgraph import cameras, document, lenses, levels
from tools.factorgraph import graph as G

FIX = Path(__file__).resolve().parent / "fixtures"
REPO = Path(__file__).resolve().parents[2]
LIVE = REPO / "tools" / "factorgraph" / "contracts"


def _docs(contract: str, sub: str = ""):
    d = FIX / contract / sub
    for name in json.loads((d / "index.json").read_text(encoding="utf-8")):
        yield name, json.loads((d / name).read_text(encoding="utf-8"))


VALIDATORS = {"factor-graph": document.validate, "camera-evidence": cameras.validate}
#: fixtures of contract cameras, read by the 1.1 tests (their copy is checked in test_tools_cameras.py)


@pytest.mark.parametrize("contract", list(VALIDATORS))
def test_every_valid_fixture_is_taken(contract):
    for name, doc in _docs(contract):
        assert VALIDATORS[contract](doc) == [], name


@pytest.mark.parametrize("contract", list(VALIDATORS))
def test_every_invalid_fixture_is_refused(contract):
    names = list(_docs(contract, "invalid"))
    assert len(names) >= 8
    for name, doc in names:
        assert VALIDATORS[contract](doc) != [], name


def _contracts_checkout() -> Path | None:
    given = os.environ.get("GINNUNG_CONTRACTS_DIR")
    for base in ([Path(given)] if given else [REPO.parent / "infrastructure" / "contracts",
                                              REPO.parent.parent / "infrastructure" / "contracts"]):
        if (base / "factor-graph" / "schema.json").is_file():
            return base
    return None


@pytest.mark.parametrize("contract", list(VALIDATORS))
def test_the_copies_match_the_contract(contract):
    base = _contracts_checkout()
    if base is None:
        pytest.skip("no infrastructure checkout beside this repo")
    src = base / contract
    pairs = [(src / "schema.json", LIVE / contract / "schema.json")]
    if (src / "types.json").exists():
        pairs.append((src / "types.json", LIVE / contract / "types.json"))
    pairs += [(p, FIX / contract / p.relative_to(src / "fixtures")) for p in (src / "fixtures").rglob("*.json")]
    drift = [str(b) for a, b in pairs if not b.exists() or json.loads(a.read_text(encoding="utf-8"))
             != json.loads(b.read_text(encoding="utf-8"))]
    assert drift == [], f"copy these again from infrastructure/contracts/{contract}"


def test_every_registered_type_is_in_the_contract():
    assert document.unlisted_types() == {"nodes": [], "factors": []}


def test_a_type_not_in_the_contract_is_refused_on_the_way_out(monkeypatch):
    # the registry is global: monkeypatch puts it back as the other tests expect it
    monkeypatch.setattr(G, "_FACTOR_REG", dict(G._FACTOR_REG))
    monkeypatch.setattr(G, "FACTOR_TYPES", G.FACTOR_TYPES)
    G.register_factor_type("test_unlisted_wish", lambda f: None, 1)
    g = document.from_document(next(_docs("factor-graph"))[1])
    g.add_factor(G.Factor("wish", "test_unlisted_wish", ["heading"], 1.0, 1.0, "a test"))
    with pytest.raises(ValueError, match="factor-graph 1.0"):
        document.to_document(g)


@pytest.mark.parametrize("name", ["graph_tower.json", "graph_parts.json"])
def test_a_document_round_trips_with_the_same_evidence(name):
    pytest.importorskip("cv2")
    doc = json.loads((FIX / "factor-graph" / name).read_text(encoding="utf-8"))
    g = document.from_document(doc)
    again = document.to_document(g, about=doc.get("about"))
    assert again == doc
    assert document.from_document(again).evidence_hash() == g.evidence_hash()


def test_a_node_of_the_wrong_type_in_a_factor_is_refused():
    doc = json.loads((FIX / "factor-graph" / "graph_tower.json").read_text(encoding="utf-8"))
    rep = next(f for f in doc["factors"] if f["type"] == "reprojection")
    rep["nodes"] = list(reversed(rep["nodes"]))                       # point first, camera second
    errs = document.validate(doc)
    assert any("the type wants a camera_pose" in e for e in errs)


def _look(R, c, K, p):
    q = R.T @ (np.asarray(p) - c)
    return [K[0][0] * q[0] / q[2] + K[0][2], K[1][1] * q[1] / q[2] + K[1][2]]


def test_a_freed_level_is_found_where_the_photos_put_it():
    """Two cameras see a level's four corners 2 m above the model's height: the offset comes out near 2 m."""
    K = np.array([[1500.0, 0, 800], [0, 1500.0, 600], [0, 0, 1]])
    model = {f"c{i}": np.array([x, y, 100.0]) for i, (x, y) in enumerate([(-10, -8), (10, -8), (10, 8), (-10, 8)])}
    true = {k: v + [0, 0, 2.0] for k, v in model.items()}
    g = G.Graph()
    levels.free(g, "100", 10.0, "a test model")
    for k, p in model.items():
        g.add_node(G.Node(k, "tie_point", ["model"], {"p": p.tolist()}))
        levels.corner(g, k, "100", p, 0.05, "a test model")
    for j, c in enumerate([np.array([-60.0, -120.0, 30.0]), np.array([70.0, -110.0, 40.0])]):
        fwd = np.array([0, 0, 100.0]) - c
        z = fwd / np.linalg.norm(fwd)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1)
        g.add_node(G.Node(f"cam{j}", "camera_pose", ["test"], {"R": R.tolist(), "c": (c + 3.0).tolist()}))
        g.add_factor(G.Factor(f"h{j}", "camera_height", [f"cam{j}"], float(c[2]), 0.5, "a test height"))
        g.add_factor(G.Factor(f"s{j}", "station", [f"cam{j}"], c.tolist(), 1.0, "a test station"))
        for k, p in true.items():
            g.add_factor(G.Factor(f"r{j}{k}", "reprojection", [f"cam{j}", k], _look(R, c, K, p), 0.5, "a test pixel",
                                  K=K.tolist()))
    sol = G.solve(g, max_iterations=100, marquardt=True)
    dz = float(np.asarray(sol.estimates["level/100"]["v"]).ravel()[0])
    assert abs(dz - 2.0) < 0.2
    assert document.validate(document.to_document(g)) == []


def test_camera_evidence_becomes_factors_and_says_what_it_left_out():
    doc = json.loads((FIX / "camera-evidence" / "cameras_tower.json").read_text(encoding="utf-8"))
    g = G.Graph()
    g.add_node(G.Node("heading", "heading", ["test"], {"v": [28.9]}))
    g.add_node(G.Node("geo", "geo", ["test"], {"v": [40.748441, -73.985664]}))
    for sid in ("v01", "v03", "v12"):
        K = cameras.intrinsics(doc, sid)
        g.add_node(G.Node(f"cam/{sid}", "camera_pose", ["test"], {"R": np.eye(3).tolist(), "c": [0.0, 0.0, 0.0]}))
        out = cameras.add(g, doc, sid, camera=f"cam/{sid}")
        if sid == "v01":
            assert out["positions"] == ["station/v01"]
            assert out["height"] == "height/v01"
            assert out["unused"][0]["why"].startswith("the pin is on the building")
        if sid == "v12":
            assert K[0][0] == pytest.approx(2422.0)
            assert K[0][2] == pytest.approx(534.0)
    kinds = {f.id: f.kind for f in g.factors}
    assert kinds["pin/v03"] == "uncalibrated"
    assert kinds["height/v12"] == "prior"
    assert cameras.intrinsics(doc, "v19") is None
    assert document.validate(document.to_document(g)) == []


def test_the_lens_rules():
    # a Canon body by its spec sheet, not its EXIF resolution
    canon = lenses.lens({"Model": "Canon EOS 600D", "FocalLength": "41/1", "FocalPlaneXResolution": "5184000/905",
                         "FocalPlaneResolutionUnit": 2}, [3456, 5184], [1067, 1600])
    assert canon["rule"] == "spec-sheet"
    assert canon["frame"] == "full"
    assert canon["focalPx"] == pytest.approx(41 * 5184 / 22.3 * 1067 / 3456, abs=0.1)
    # one shrink factor: crop or resize, both focals given, read as a crop
    d600 = lenses.lens({"Model": "NIKON D600", "FocalLength": "500/10", "FocalPlaneXResolution": "54886891/32768",
                        "FocalPlaneResolutionUnit": 3}, [3693, 5532], [1068, 1600])
    assert d600["frame"] == "crop-or-resize"
    assert d600["read"] == "crop"
    assert d600["ifResizedFocalPx"] == pytest.approx(d600["focalPx"] * 3693 / 4016, abs=0.2)
    # a crop by a body with a spec sheet goes by rule 1, not the 35 mm equivalent over a cropped diagonal
    d750 = lenses.lens({"Model": "NIKON D750", "FocalLength": "600/10", "FocalLengthIn35mmFilm": 60},
                       [3924, 3344], [1000, 852])
    assert d750["rule"] == "spec-sheet"
    assert d750["frame"] == "crop"
    assert lenses.lens({"Model": "x"}, [100, 100], [100, 100]) is None
    for entry in (canon, d600, d750):
        doc = {"version": "1.0", "photos": {"p": {"image": {"file": "p.jpg", "size": [10, 10]}, "lens": entry}}}
        assert cameras.validate(doc) == []


# ---- factor-graph 1.1: pixels and camera models ---------------------------------------------------------------

def test_every_schema_gap_is_refused_by_the_reader():
    names = list(_docs("factor-graph", "schema-gaps"))
    assert names
    for name, doc in names:
        errs = document.validate(doc)
        assert errs, name                     # each gap's own reason: test_tools_factorgraph_staged.py
        if name.startswith("K_"):
            assert any("K rule" in e for e in errs), name


def test_a_camera_model_gives_the_factor_its_effective_K():
    doc = json.loads((FIX / "factor-graph" / "graph_camera_model.json").read_text(encoding="utf-8"))
    g = document.from_document(doc)
    golden = json.loads((FIX / "cameras" / "golden_crop-centred.json").read_text(encoding="utf-8"))
    for f in g.factors:
        assert np.abs(np.asarray(f.K) - np.asarray(golden["effectivePinhole"]["K"])).max() < 1e-9
        assert f.camera == {"calibration": "cal/d750", "imageGeometry": "geo/v12"}
    # the golden points reproject to their pixels through it: residual zero
    from tools.factorgraph import se3
    cam = g.nodes["cam/v12"].value
    for f in g.factors:
        uv, _ = se3.project_points(f.K, cam["R"], cam["c"], [g.nodes[f.nodes[1]].value["p"]])
        assert np.abs(uv[0] - f.measurement).max() < 1e-6
    back = document.to_document(g, about=doc["about"])
    assert back["version"] == "1.1" and back["pixels"] == "corner"
    assert {n["id"] for n in back["nodes"]} == {n["id"] for n in doc["nodes"]}
    assert all("K" not in f for f in back["factors"])          # derived, never typed into the document


def test_a_camera_model_no_K_holds_is_solved_through_the_model_and_a_typed_K_for_it_is_refused():
    doc = json.loads((FIX / "factor-graph" / "graph_camera_model.json").read_text(encoding="utf-8"))
    cal = next(n for n in doc["nodes"] if n["type"] == "camera_calibration")
    cal["value"]["distortion"] = {"model": "brown-conrady", "coeffs": [0.1, 0, 0, 0, 0]}
    assert document.validate(doc) == []
    assert all(f.K is None for f in document.from_document(doc).factors)
    doc["factors"][0]["K"] = [[1000.0, 0, 800.0], [0, 1000.0, 600.0], [0, 0, 1]]
    errs = document.validate(doc)
    assert errs and all("no K holds" in e for e in errs)


@pytest.mark.parametrize("golden", sorted(p.name for p in (FIX / "cameras").glob("golden_*.json")))
def test_every_golden_camera_reprojects_its_points_through_the_solve(golden):
    """Each golden camera (every projection, distortion, a crop, a resize, a turn, a mirror, a warp, a mask, other
    frames) as calibration and image geometry nodes: its points reproject to their pixels, residual zero, through
    the factor the solve uses."""
    gd = json.loads((FIX / "cameras" / golden).read_text(encoding="utf-8"))
    cam = gd["camera"]
    g = G.Graph()
    g.camera_models["cal"] = ("camera_calibration", ["golden"], cam["calibration"])
    g.camera_models["geo"] = ("image_geometry", ["golden"], cam["imageGeometry"])
    g.add_node(G.Node("cam", "camera_pose", ["golden"], {"R": cam["pose"]["R"], "c": cam["pose"]["centreM"]}))
    n = 0
    for i, pt in enumerate(gd["points"]):
        if not pt["inPicture"]:
            continue
        g.add_node(G.Node(f"p{i}", "control_point", ["golden"], {"p": pt["worldM"]}))
        g.add_factor(G.Factor(f"r{i}", "reprojection", ["cam", f"p{i}"], pt["pixel"], 0.5, "golden",
                              K=gd["effectivePinhole"]["K"] if "effectivePinhole" in gd else None,
                              camera={"calibration": "cal", "imageGeometry": "geo"}))
        n += 1
    assert n >= 4
    values = {nid: G.node_value(node) for nid, node in g.nodes.items()}
    for r in G.residual_rows(g, values):
        assert max(abs(x) for x in r["whitened"]) < 1e-5, (golden, r["id"], r["whitened"])


def test_a_1_0_document_is_written_back_as_1_0_never_relabelled():
    doc = json.loads((FIX / "factor-graph" / "graph_tower.json").read_text(encoding="utf-8"))
    assert doc["version"] == "1.0"
    g = document.from_document(doc)
    assert g.pixels == "opencv"
    out = document.to_document(g)
    assert out["version"] == "1.0" and "pixels" not in out


def test_camera_evidence_is_found_under_its_new_name_and_the_old_one_with_a_warning(tmp_path):
    ev = next(_docs("camera-evidence"))[1]
    (tmp_path / "camera-evidence.json").write_text(json.dumps(ev), encoding="utf-8")
    assert cameras.find(tmp_path).name == "camera-evidence.json"
    assert cameras.load(tmp_path) == ev
    old = tmp_path / "old"
    old.mkdir()
    (old / "cameras.json").write_text(json.dumps(ev), encoding="utf-8")
    with pytest.warns(FutureWarning, match="old name"):
        assert cameras.find(old).name == "cameras.json"
    published = tmp_path / "published"
    published.mkdir()
    (published / "cameras.json").write_text(json.dumps({"version": "1.8", "cameras": []}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="published cameras"):
        cameras.find(published)
