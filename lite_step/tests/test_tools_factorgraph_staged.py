"""The staged alignment's evidence (contracts ``factor-graph`` 1.1, ``cameras`` 1.1, ``camera-evidence`` 1.1,
``layers`` 1.7; spec "Camera models and staged alignment"): the contracts' fixtures, each new factor solved on a
scene whose truth is known, a free focal length, and solves under a hypothesis."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from tools.cameras import solution as SOL
from tools.factorgraph import cameras as CE
from tools.factorgraph import document as DOC
from tools.factorgraph import graph as G
from tools.factorgraph import lm, runs, staged

FIX = Path(__file__).resolve().parent / "fixtures"
FG = FIX / "factor-graph"
CAM = FIX / "cameras"
STANDING = FIX / "layers" / "box-standing" / "standing.json"


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _look(heading_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """A level camera's R (camera to frame, OpenCV axes) looking at ``heading`` clockwise from +y, tilted up."""
    h, p = np.radians(heading_deg), np.radians(pitch_deg)
    z = np.array([np.sin(h) * np.cos(p), np.cos(h) * np.cos(p), np.sin(p)])
    x = np.array([np.cos(h), -np.sin(h), 0.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


# -- the contracts' fixtures ---------------------------------------------------------------------------------------

def test_the_staged_graph_reads_and_writes_back_unchanged():
    doc = _load(FG / "graph_staged.json")
    g = DOC.from_document(doc)
    assert list(g.choices) == ["choice/place-v12"] and "cal/d750" in g.camera_models
    again = DOC.from_document(DOC.to_document(g))
    assert again.evidence_hash() == g.evidence_hash()
    assert {f.id: f.when for f in again.factors if f.when} == {
        "deck-upper@cam/v12": {"choice/place-v12": "deck-upper"},
        "deck-lower@cam/v12": {"choice/place-v12": "deck-lower"}}


@pytest.mark.parametrize("name, words", [
    ("choice_priors_not_one.json", "priors sum to 1.4"),
    ("when_unknown_value.json", "which it does not have"),
    ("rotation_prior_sigma_count.json", "1 sigmas for 2 angles"),
    ("place_region_geo_without_heading.json", "in frame geo has 3"),
    ("staged_types_in_v10.json", "needs factor-graph 1.1"),
])
def test_what_the_factor_graph_schema_cannot_see_is_refused(name, words):
    errs = DOC.validate(_load(FG / "schema-gaps" / name))
    assert any(words in e for e in errs), errs


def test_the_contracts_solutions_and_hypotheses_are_taken_and_their_gaps_refused():
    idx = _load(CAM / "index.json")
    for name, target in idx.items():
        if target in ("solution", "hypotheses"):
            assert SOL.validate(_load(CAM / name), target) == [], name
    for folder in ("invalid", "schema-gaps"):
        for name, target in _load(CAM / folder / "index.json").items():
            if target in ("solution", "hypotheses"):
                assert SOL.validate(_load(CAM / folder / name), target), f"{folder}/{name} was taken"


def test_hypothesis_ids_are_stable_and_the_file_only_grows(tmp_path):
    a = SOL.hypothesis_id({"place/v12": "deck-upper", "projection/cal": "pinhole"}, ["f2", "f1"])
    b = SOL.hypothesis_id({"projection/cal": "pinhole", "place/v12": "deck-upper"}, ["f1", "f2", "f1"])
    assert a == b and a != SOL.hypothesis_id({"place/v12": "deck-lower", "projection/cal": "pinhole"}, ["f1", "f2"])
    recs = _load(CAM / "hypotheses.json")["records"]
    path = tmp_path / "survey" / "hypotheses.json"
    SOL.append_hypotheses(path, recs[:2])
    SOL.append_hypotheses(path, recs[2:])
    back = _load(path)["records"]
    assert back == recs
    assert SOL.current(back)["h-c40d18"]["status"] == "dormant"
    with pytest.raises(ValueError, match="into"):
        SOL.append_hypotheses(path, [dict(recs[0], into="h-nowhere")])
    assert _load(path)["records"] == recs                     # a refused append leaves the file as it was


# -- place_region ----------------------------------------------------------------------------------------------

@pytest.fixture()
def box_standing():
    return staged.load_standing(STANDING, name="layers/standing.json")


def test_each_region_shape_measures_its_distance(box_standing):
    d = staged.region_distance
    assert d({"shape": "sphere", "centre": [0, 0, 0], "radius": 5.0, "provenance": "p"}, [0, 3, 4]) == 0.0
    assert d({"shape": "sphere", "centre": [0, 0, 0], "radius": 5.0, "provenance": "p"}, [0, 6, 8]) == pytest.approx(5.0)
    # two numbers: a horizontal distance, whatever the height
    assert d({"shape": "sphere", "centre": [0, 0], "radius": 1.0, "provenance": "p"}, [0, 3, 500]) == pytest.approx(2.0)
    assert d({"shape": "z_band", "z": [1.2, 1.9], "provenance": "p"}, [7, 7, 2.4]) == pytest.approx(0.5)
    deck = {"shape": "polygon", "outline": [[0, 0], [4, 0], [4, 4], [0, 4]], "z": [10, 12], "provenance": "p"}
    assert d(deck, [2, 2, 11]) == 0.0
    assert d(deck, [7, 2, 15]) == pytest.approx(np.hypot(3, 3))
    walk = {"shape": "surface", "layer": "layers/standing.json", "surfaces": ["roof/deck"], "band": [1.2, 1.9],
            "provenance": "standing:site"}
    assert d(walk, [10, 20, 3.6]) == 0.0                    # a person on the box's roof (its top at 2 m)
    assert d(walk, [10, 20, 2.2]) == pytest.approx(1.0)      # too low for a standing person's eye
    solid = {"shape": "excluded", "layer": "layers/standing.json", "solids": ["building/box", "below-terrain"],
             "provenance": "standing:site"}
    assert d(solid, [10, 20, 1.0]) == pytest.approx(1.0 - 0.05)   # 1 m from every face, less its accuracy
    assert d(solid, [0, 0, -3.0]) == pytest.approx(3.0 - 0.2)     # under the terrain
    assert d(solid, [0, 0, 1.0]) == 0.0


def test_a_region_pulls_a_camera_and_a_wrong_pin_weighs_little():
    """A camera held only by its rotation and two regions: inside a deck's polygon, 1.6 m above it; a GPS pin
    200 m away with a robust kernel moves it less than its sigma's worth."""
    g = G.Graph()
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": _look(0.0).tolist(), "c": [30.0, 30.0, 40.0]}))
    g.add_factor(G.Factor("dir", "rotation_prior", ["cam"], {"heading": 0.0, "pitch": 0.0, "roll": 0.0},
                          [0.5, 0.5, 0.5], "test", kind="prior"))
    g.add_factor(G.Factor("deck", "place_region", ["cam"], {"shape": "polygon", "provenance": "caption",
                          "outline": [[0, 0], [4, 0], [4, 4], [0, 4]], "z": [11.2, 11.9]}, 0.2, "test"))
    sol = G.solve(g, marquardt=True)
    c = sol.estimates["cam"]["c"]
    assert staged.outside_polygon(c, [[0, 0], [4, 0], [4, 4], [0, 4]]) < 0.05 and 11.15 < c[2] < 11.95
    g.add_factor(G.Factor("gps", "place_region", ["cam"], {"shape": "sphere", "provenance": "exif-gps",
                          "centre": [200.0, 0.0], "radius": 10.0}, 5.0, "test", kernel="huber"))
    c2 = G.solve(g, marquardt=True).estimates["cam"]["c"]
    assert np.linalg.norm(np.asarray(c2) - c) < 5.0


def test_a_geo_region_reads_its_latitude_through_heading_and_place():
    from tools.factorgraph import place
    geo, psi = [40.7484, -73.9857], 28.9
    want = place.to_project(40.7590, -73.9790, 0.0, np.array(geo), psi)
    m = {"shape": "sphere", "centre": [40.7590, -73.9790], "radius": 0.0, "provenance": "gps"}
    f = G.Factor("gps", "place_region", ["cam", "heading", "geo"], m, 5.0, "test", frame="geo")
    fn = G.factor_fn(f)
    e, _ = fn([(np.eye(3), np.array([want[0] + 3.0, want[1] - 4.0, 50.0])), np.array([psi]), np.array(geo)], False)
    assert e[0] == pytest.approx(5.0, abs=1e-6)


# -- line_of_sight ------------------------------------------------------------------------------------------------

def test_line_of_sight_cuts_through_verified_geometry_and_shades_through_the_rest(box_standing):
    on = staged._date("2026-06-01", "date")
    # from the south through the box to a point north of it: the box (verified, opaque, standing) cuts
    depth = staged.sight_depths(box_standing, [10.0, 10.0, 1.0], [[10.0, 30.0, 1.0]], on)[0]
    assert depth == pytest.approx(1.0 - 0.05, abs=0.02)
    # a photo from before the box stood: it only shades (a tenth)
    early = staged.sight_depths(box_standing, [10.0, 10.0, 1.0], [[10.0, 30.0, 1.0]], staged._date("2025-06-01", "d"))[0]
    assert early == pytest.approx(depth / staged.SHADE_SIGMA_FACTOR, rel=0.05)
    # through the unchecked map building (not complete, not verified): shades only
    west = staged.sight_depths(box_standing, [-40.0, 5.0, 5.0], [[-10.0, 5.0, 5.0]], on)[0]
    assert 0 < west <= 5.0 / staged.SHADE_SIGMA_FACTOR + 1e-9
    # a clear line
    assert staged.sight_depths(box_standing, [0.0, 0.0, 1.0], [[0.0, 10.0, 1.0]], on)[0] == 0.0


def test_shading_never_weighs_more_than_one_sigma_and_a_camera_inside_a_block_is_cut(box_standing):
    on = staged._date("2026-06-01", "date")
    west = staged.sight_depths(box_standing, [-40.0, 5.0, 5.0], [[-10.0, 5.0, 5.0]], on)[0]
    assert west > 0.05                                   # uncapped: the map building's depth over ten
    f = G.Factor("sight", "line_of_sight", ["cam", "t"], {"layer": "layers/standing.json", "date": "2026-06-01"},
                 0.05, "test")
    e, _ = G.factor_fn(f)([(_look(90.0), np.array([-40.0, 5.0, 5.0])), np.array([-10.0, 5.0, 5.0])], False)
    assert e[0] == pytest.approx(0.05)                   # the factor's row: one sigma at most
    # a camera standing 1.5 m inside the verified box, looking 500 m away: its line starts inside and is cut
    inside = staged.sight_depths(box_standing, [10.0, 19.5, 1.0], [[10.0, 519.5, 1.0]], on)[0]
    assert inside > 0.3


def test_depths_for_many_points_equal_the_depth_of_each(box_standing):
    rng = np.random.default_rng(5)
    for it in (i for i in box_standing.items.values() if i.kind == "solid"):
        lo, hi = staged._box(it, box_standing)
        lo = np.where(np.isfinite(lo), lo, hi - 20.0)
        X = rng.uniform(lo - 3.0, hi + 3.0, (400, 3))
        many = staged.depths_in(it, X, box_standing)
        assert many == pytest.approx([staged.depth_in(it, x, box_standing) for x in X], abs=1e-9)
        assert (many > 0).any()


def test_line_of_sight_jacobians_row_by_row_equal_the_full_numeric_ones(box_standing):
    """The factor steps each point through its own row only; the answer is the full central difference's."""
    on = staged._date("2026-06-01", "date")
    f = G.Factor("sight", "line_of_sight", ["cam", "a", "b", "c"], {"layer": "layers/standing.json",
                 "date": "2026-06-01"}, 0.05, "test")
    vals = [(_look(3.0), np.array([10.3, 9.6, 1.2])), np.array([10.4, 30.2, 1.1]), np.array([-10.0, 5.2, 5.0]),
            np.array([0.5, 10.0, 1.0])]
    e, Js = G.factor_fn(f)(vals, True)
    full = G.numeric_factor(lambda v: staged.sight_depths(box_standing, v[0][1], np.array(v[1:]), on),
                            ("camera_pose", "vec", "vec", "vec"))
    e0, J0 = full(vals, True)
    assert e == pytest.approx(e0) and e[0] > 0 and e[2] == 0.0
    for a, b in zip(Js, J0):
        assert a == pytest.approx(b, abs=1e-6)
    assert np.abs(Js[0][:, 3:]).max() > 0.1          # the centre's moves count, the camera's turn does not


# -- rotation_prior ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("heading, pitch", [(0.0, 0.0), (90.0, 10.0), (-135.0, -20.0)])
def test_view_angles_read_a_camera_as_gpano_does(heading, pitch):
    a = staged.view_angles(_look(heading, pitch))
    assert a["heading"] == pytest.approx(heading) and a["pitch"] == pytest.approx(pitch) and a["roll"] == pytest.approx(0.0, abs=1e-9)
    # turn the camera clockwise about its view axis (as seen from behind): GPano's roll grows
    turn = lm.so3_exp(np.radians(5.0) * _look(heading, pitch)[:, 2])
    assert staged.view_angles(turn @ _look(heading, pitch))["roll"] == pytest.approx(5.0, abs=1e-6)


def test_a_compass_heading_from_true_north_goes_through_the_heading_node():
    g = G.Graph()
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": _look(10.0).tolist(), "c": [0.0, 0.0, 1.6]}))
    g.add_node(G.Node("heading", "heading", ["place.json"], {"v": [30.0]}))
    g.add_factor(G.Factor("north", "heading_prior", ["heading"], 30.0, 0.01, "test"))
    g.add_factor(G.Factor("at", "station", ["cam"], [0.0, 0.0, 1.6], 0.01, "test"))
    g.add_factor(G.Factor("compass", "rotation_prior", ["cam", "heading"], {"heading": 205.0, "pitch": 0.0, "roll": 0.0},
                          [1.0, 1.0, 1.0], "test", frame="geo"))
    sol = G.solve(g)
    assert staged.view_angles(sol.estimates["cam"]["R"])["heading"] == pytest.approx(175.0, abs=1e-3)


# -- stated_pose and source_frame --------------------------------------------------------------------------------

def test_a_viewers_frame_is_solved_from_its_stated_cameras():
    """Two screenshots' saved cameras, in a viewer whose origin is 12 m east, 5 m north, turned 30 degrees and in
    millimetres: with the cameras held by their pictures, the source frame comes out as the truth."""
    R_tie = lm.so3_exp(np.radians([0.0, 0.0, 30.0]))
    tie_true = runs.tie_value(R_tie, [12.0, 5.0, 0.0], 0.001)
    g = G.Graph()
    g.add_node(G.Node("frame/viewer", "source_frame", ["viewer origin"], {"v": [0, 0, 0.3, 10.0, 3.0, 0.0, np.log(0.0012)]}))
    K = [[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1]]
    pts = np.array([[0, 0, 0], [6, 0, 0], [6, 4, 0], [0, 4, 0], [0, 0, 5], [6, 4, 5], [3, 2, 9]], float)
    for i, p in enumerate(pts):
        g.add_node(G.Node(f"p{i}", "control_point", ["model"], {"p": p.tolist()}))
        g.add_factor(G.Factor(f"cp{i}", "control_prior", [f"p{i}"], p.tolist(), 1e-4, "test"))
    for k, (c, h) in enumerate([([3.0, -25.0, 4.0], 0.0), ([30.0, 2.0, 6.0], -90.0)]):
        R, c = _look(h), np.array(c)
        g.add_node(G.Node(f"cam{k}", "camera_pose", ["start"], {"R": R.tolist(), "c": (c + 0.3).tolist()}))
        for i, p in enumerate(pts):
            uv, _ = G.project(K, R, c, p)
            g.add_factor(G.Factor(f"r{k}{i}", "reprojection", [f"cam{k}", f"p{i}"], uv.tolist(), 0.5, "test", K=K))
        Rt, t, s = runs.tie_parts(tie_true)
        Rs, cs = Rt.T @ R, Rt.T @ (c - t) / s                  # the camera as the viewer stated it
        g.add_factor(G.Factor(f"saved{k}", "stated_pose", [f"cam{k}", "frame/viewer"], {"R": Rs.tolist(), "c": cs.tolist()},
                              [0.002, 0.05], "viewer saved camera", kind="measurement"))
    sol = G.solve(g, marquardt=True, max_iterations=200)
    v = np.asarray(sol.estimates["frame/viewer"]["v"])
    assert np.allclose(v, tie_true, atol=2e-3), (v, tie_true)
    stated = [r for r in sol.residuals if r["type"] == "stated_pose"]
    assert all(len(r["whitened"]) == 6 for r in stated)    # two sigmas in the file, six rows in the solve


# -- focal_prior and a free focal length --------------------------------------------------------------------------

def _deep_scene(f_true: float, f_stated: float, *, prior_sigma: float | None):
    """One camera on a deep scene: its points' reprojections at the true focal, a calibration stating another."""
    rng = np.random.default_rng(3)
    pts = rng.uniform([-5, 20, -3], [5, 60, 6], (40, 3))
    R, c = _look(0.0), np.zeros(3)
    g = G.Graph()
    cal = {"id": "lens", "projection": "pinhole", "sensorPx": [1600, 1200], "principalPx": [800.0, 600.0],
           "distortion": {"model": "none", "coeffs": []}, "focalPx": [f_stated, f_stated]}
    g.camera_models["cal/lens"] = ("camera_calibration", ["EXIF"], cal)
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [1600, 1200]})
    K_true = [[f_true, 0, 800.0], [0, f_true, 600.0], [0, 0, 1]]
    K_stated = [[f_stated, 0, 800.0], [0, f_stated, 600.0], [0, 0, 1]]
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": R.tolist(), "c": [0.2, -0.5, 0.1]}))
    for i, p in enumerate(pts):
        g.add_node(G.Node(f"p{i}", "control_point", ["model"], {"p": p.tolist()}))
        g.add_factor(G.Factor(f"cp{i}", "control_prior", [f"p{i}"], p.tolist(), 1e-3, "test"))
        uv, _ = G.project(K_true, R, c, p)
        g.add_factor(G.Factor(f"r{i}", "reprojection", ["cam", f"p{i}"], uv.tolist(), 0.5, "test", K=K_stated,
                              camera={"calibration": "cal/lens", "imageGeometry": "geo/v1"}))
    if prior_sigma:
        g.add_factor(G.Factor("lens", "focal_prior", ["cal/lens"], f_stated, prior_sigma, "EXIF through the lens rule"))
    return g


def test_a_free_focal_length_finds_the_minimum_of_a_deep_scene():
    """Test 1's core: EXIF 8 % off, a deep scene: the solved focal length is within its sigma of the truth."""
    g = _deep_scene(1000.0, 1080.0, prior_sigma=100.0)
    sol = G.solve(g, marquardt=True, max_iterations=200)
    f = float(sol.estimates["cal/lens"]["focalPx"][0])
    sigma = float(np.sqrt(sol.covariance["cal/lens"][0, 0]))
    assert abs(f - 1000.0) < max(3 * sigma, 1.0), (f, sigma)
    assert sol.settings["intrinsics"] == {"free": ["cal/lens"]}
    fixed = G.solve(_deep_scene(1000.0, 1080.0, prior_sigma=None), marquardt=True, max_iterations=200)
    assert fixed.settings["intrinsics"] == "fixed" and fixed.cost > 100 * sol.cost


def test_the_free_focal_length_survives_the_document():
    g = _deep_scene(1000.0, 1080.0, prior_sigma=100.0)
    doc = DOC.to_document(g)
    assert all("K" not in f for f in doc["factors"] if "camera" in f)     # a camera model's K is never written
    back = DOC.from_document(doc)
    assert back.evidence_hash() == g.evidence_hash()
    sol = G.solve(back, marquardt=True, max_iterations=200)
    assert float(sol.estimates["cal/lens"]["focalPx"][0]) == pytest.approx(1000.0, abs=5.0)


def test_only_reprojections_follow_a_free_focal_length_yet():
    g = _deep_scene(1000.0, 1080.0, prior_sigma=100.0)
    odd = dataclasses.replace(g.factors[1], id="odd")
    odd.type = "horizon_line"          # any other type through the free calibration (its own fn is never built)
    g.factors[1] = odd
    with pytest.raises(ValueError, match="only reprojections follow a free focal length"):
        G.solve(g)


# -- hypotheses: a solve is under one assignment -------------------------------------------------------------------

def _two_decks():
    g = G.Graph()
    g.choices["choice/place"] = (["caption names two decks"], {"kind": "place", "per": "cam", "values": [
        {"id": "upper", "prior": 0.45}, {"id": "lower", "prior": 0.45}, {"id": "elsewhere", "prior": 0.1}]})
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": _look(0.0).tolist(), "c": [50.0, 50.0, 50.0]}))
    g.add_factor(G.Factor("dir", "rotation_prior", ["cam"], {"heading": 0.0, "pitch": 0.0, "roll": 0.0},
                          [0.5, 0.5, 0.5], "test", kind="prior"))
    for name, xy, z in (("upper", [0, 0], [259.0, 261.0]), ("lower", [100, 0], [200.0, 202.0])):
        g.add_factor(G.Factor(f"deck-{name}", "place_region", ["cam"], {
            "shape": "polygon", "provenance": "caption", "z": z,
            "outline": [[xy[0], xy[1]], [xy[0] + 10, xy[1]], [xy[0] + 10, xy[1] + 10], [xy[0], xy[1] + 10]]},
            0.5, "test", kernel="huber", when={"choice/place": name}))
    g.add_factor(G.Factor("elsewhere", "place_region", ["cam"], {"shape": "z_band", "provenance": "carrier", "z": [0.0, 400.0]},
                          50.0, "test", when={"choice/place": "elsewhere"}))
    return g


def test_a_graph_with_choices_is_solved_under_one_assignment():
    g = _two_decks()
    with pytest.raises(ValueError, match="assignment"):
        G.solve(g)
    with pytest.raises(ValueError, match="no value 'middle'"):
        G.solve(g, assignment={"choice/place": "middle"})
    up = G.solve(g, assignment={"choice/place": "upper"}, marquardt=True)
    low = G.solve(g, assignment={"choice/place": "lower"}, marquardt=True)
    assert 258.9 < up.estimates["cam"]["c"][2] < 261.1 and 199.9 < low.estimates["cam"]["c"][2] < 202.1
    assert up.settings["assignment"] == {"choice/place": "upper"}
    off = {r["id"]: r for r in up.residuals}
    assert off["deck-lower"]["enabled"] is False and off["deck-lower"]["when"] == {"choice/place": "lower"}
    assert up.version != low.version


def test_choices_and_when_survive_the_document():
    g = _two_decks()
    back = DOC.from_document(DOC.to_document(g))
    assert back.choices == g.choices
    assert back.evidence_hash() == g.evidence_hash()


# -- camera-evidence 1.1 -----------------------------------------------------------------------------------------

def test_camera_evidence_1_1_adds_its_direction_as_a_rotation_prior():
    doc = CE.load(FIX / "camera-evidence" / "camera_evidence_tower_1_1.json")
    g = G.Graph()
    g.add_node(G.Node("cam/v01", "camera_pose", ["start"], {"R": np.eye(3).tolist(), "c": [0.0, 0.0, 0.0]}))
    g.add_node(G.Node("heading", "heading", ["x"], {"v": [28.9]}))
    g.add_node(G.Node("geo", "geo", ["x"], {"v": [40.748441, -73.985664]}))
    out = CE.add(g, doc, "v01", camera="cam/v01")
    f = next(f for f in g.factors if f.id == out["direction"])
    assert f.type == "rotation_prior" and f.frame == "geo" and f.nodes == ["cam/v01", "heading"]
    assert f.measurement == {"heading": 205.0} and f.sigma == [15.0]
    magnetic = copy.deepcopy(doc)
    magnetic["photos"]["v01"]["direction"].update(reference="magnetic-north", pitchDeg=3.0, sigmaDeg=[15.0, 2.0])
    g2 = G.Graph()
    for n in g.nodes.values():
        g2.add_node(n)
    out2 = CE.add(g2, magnetic, "v01", camera="cam/v01")
    f2 = next(f for f in g2.factors if f.id == out2["direction"])
    assert f2.measurement == {"pitch": 3.0} and f2.sigma == [2.0] and f2.frame is None
    assert out2["skipped"] and "declination" in out2["skipped"][0]["why"]


def test_every_registered_type_is_in_the_contract():
    assert DOC.unlisted_types() == {"nodes": [], "factors": []}


# -- combining placing evidence by its provenance -----------------------------------------------------------------

def _caption_and_map(provenance_map: str):
    """Test 7: a caption naming a deck (a z band of the deck's storey) and the deck's map polygon."""
    g = G.Graph()
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": _look(0.0).tolist(), "c": [3.0, 3.0, 255.0]}))
    g.add_factor(G.Factor("dir", "rotation_prior", ["cam"], {"heading": 0.0, "pitch": 0.0, "roll": 0.0},
                          [0.5, 0.5, 0.5], "test", kind="prior"))
    g.add_factor(G.Factor("caption", "place_region", ["cam"], {"shape": "z_band", "provenance": "caption: Top of the Rock",
                          "z": [250.0, 262.0]}, 2.0, "the caption"))
    g.add_factor(G.Factor("deck", "place_region", ["cam"], {"shape": "polygon", "provenance": provenance_map,
                          "z": [258.0, 262.0], "outline": [[0, 0], [6, 0], [6, 6], [0, 6]]}, 2.0, "the deck's map polygon"))
    return g


def test_regions_from_one_source_count_once_the_most_specific_kept():
    """Test 7: the caption and the deck it names are one piece of evidence: only the polygon holds, and the solve's
    rows say what it was combined into. From independent sources both hold."""
    one = _caption_and_map("caption: Top of the Rock")
    assert [f.id for f in G.active_factors(one) if f.type == "place_region"] == ["deck"]
    sol = G.solve(one, marquardt=True)
    rows = {r["id"]: r for r in sol.residuals}
    assert rows["caption"]["enabled"] is False and rows["caption"]["combinedInto"] == "deck"
    two = _caption_and_map("map: OpenStreetMap way 123")
    assert sorted(f.id for f in G.active_factors(two) if f.type == "place_region") == ["caption", "deck"]
    assert staged.combine_regions([f for f in two.factors if f.type == "place_region"]) == {}
