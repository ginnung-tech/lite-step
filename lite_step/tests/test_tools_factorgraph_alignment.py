"""The staged alignment's stage 1 and its answer (``tools/factorgraph/alignment.py``): paths over the focal length,
candidates, hypotheses and the four outcomes, on scenes whose truth is known (spec "Camera models and staged
alignment", tests 1-6, 20, 23, 25, 27 (inconsistent, converged-set, non-converged), 29, 31)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from tools.cameras import solution as SOL
from tools.factorgraph import alignment as A
from tools.factorgraph import document as DOC
from tools.factorgraph import graph as G
from tools.factorgraph import staged

DOC.register_all()

STANDING = Path(__file__).resolve().parent / "fixtures" / "layers" / "box-standing" / "standing.json"


def _look(heading_deg: float, pitch_deg: float = 0.0) -> np.ndarray:
    """A level camera's R (camera to frame, OpenCV axes) looking at ``heading`` clockwise from +y, tilted up."""
    h, p = np.radians(heading_deg), np.radians(pitch_deg)
    z = np.array([np.sin(h) * np.cos(p), np.cos(h) * np.cos(p), np.sin(p)])
    x = np.array([np.cos(h), -np.sin(h), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def _scene(pts, *, f_true=1000.0, f_stated=1080.0, prior_sigma=100.0, c_true=(0.0, 0.0, 0.0), start=(0.2, -0.5, 0.1),
           px_sigma=0.5, extra=(), noise=0.0):
    """One camera looking along +y at ``pts`` (control points), reprojected at the true focal length, through a
    calibration that states another; ``noise``: pixel noise (px, a fixed seed), as a measurement has."""
    rng = np.random.default_rng(17)
    R, c = _look(0.0), np.asarray(c_true, float)
    g = G.Graph()
    cal = {"id": "lens", "projection": "pinhole", "sensorPx": [1600, 1200], "principalPx": [800.0, 600.0],
           "distortion": {"model": "none", "coeffs": []}, "focalPx": [f_stated, f_stated]}
    g.camera_models["cal/lens"] = ("camera_calibration", ["EXIF"], cal)
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [1600, 1200]})
    K_true = [[f_true, 0, 800.0], [0, f_true, 600.0], [0, 0, 1]]
    K_stated = [[f_stated, 0, 800.0], [0, f_stated, 600.0], [0, 0, 1]]
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": R.tolist(), "c": list(start)}))
    for i, p in enumerate(pts):
        g.add_node(G.Node(f"p{i}", "control_point", ["model"], {"p": list(map(float, p))}))
        g.add_factor(G.Factor(f"cp{i}", "control_prior", [f"p{i}"], list(map(float, p)), 1e-3, "test"))
        uv, _ = G.project(K_true, R, c, np.asarray(p, float))
        uv = uv + rng.normal(0.0, noise, 2) if noise else uv
        g.add_factor(G.Factor(f"r{i}", "reprojection", ["cam", f"p{i}"], uv.tolist(), px_sigma, "test", K=K_stated,
                              camera={"calibration": "cal/lens", "imageGeometry": "geo/v1"}))
    if prior_sigma:
        g.add_factor(G.Factor("lens", "focal_prior", ["cal/lens"], f_stated, prior_sigma, "EXIF through the lens rule"))
    for f in extra:
        g.add_factor(f)
    return g


def _deep():
    return np.random.default_rng(3).uniform([-5, 20, -3], [5, 60, 6], (40, 3))


def _facade(y=40.0, n=6):
    """An exactly planar facade, seen head on."""
    xs, zs = np.meshgrid(np.linspace(-8, 8, n), np.linspace(-4, 6, n))
    return np.column_stack([xs.ravel(), np.full(xs.size, y), zs.ravel()])


# -- stage 1: the path ---------------------------------------------------------------------------------------------

def test_a_deep_scene_gives_the_path_a_clear_minimum_and_the_camera_a_point():
    """Test 1: EXIF 8 % off in a deep scene. The minimum is at the truth, the candidate is a point, the lens prior's
    sensitivity is small."""
    g = _scene(_deep())
    path = A.focal_path(g, "cam")
    assert path.bounded and path.samples[path.best]["focalPx"] == pytest.approx(1000.0, rel=0.011)
    assert path.interval[0] < 1000.0 * 1.011 and path.interval[1] > 1000.0 / 1.011
    out = A.align(g, round="r1", solve_version=1)
    sol = out.solutions["cam"]
    assert SOL.validate(sol) == []
    assert sol["status"] == "converged-point" and not sol["set"]
    (cand,) = sol["candidates"]
    assert cand["representation"] == "point" and cand["free"] == [] and cand["weight"] == 1.0
    assert cand["parameters"][-1] == "logFocal"
    f = sol["camera"]["calibration"]["focalPx"][0]
    sigma_logf = math.sqrt(cand["covariance"][6][6])
    assert abs(math.log(f / 1000.0)) < 3 * sigma_logf + 1e-4
    assert np.linalg.norm(np.array(cand["pose"]["centreM"])) < 3 * math.sqrt(cand["covariance"][4][4]) + 1e-3
    (lens,) = [s for s in cand["priorSensitivity"] if s["prior"] == "lens"]
    assert lens["outcome"] == "small"


def test_a_flat_far_scene_is_a_path_holding_the_truth_and_the_lens_prior_decides_its_point():
    """Test 2: a flat, far scene. A path containing the truth; nothing claims a point; the lens prior decided."""
    pts = np.random.default_rng(5).uniform([-20, 400, -8], [20, 400.5, 12], (30, 3))
    g = _scene(pts, start=(0.5, 2.0, 0.3), px_sigma=2.0)
    sol = A.align(g, round="r1", solve_version=1).solutions["cam"]
    assert sol["status"] in ("converged-set", "non-converged") and sol["set"]
    (cand,) = sol["candidates"]
    assert cand["representation"] == "path"
    fs = [s["focalPx"] for s in cand["path"]["samples"]]
    assert min(fs) < 1000.0 < max(fs)
    near = min(cand["path"]["samples"], key=lambda s: abs(math.log(s["focalPx"] / 1000.0)))
    assert np.linalg.norm(np.array(near["centreM"])) < 5.0          # the path runs through the true camera
    assert cand["path"]["likely"][0]["from"] == "EXIF through the lens rule"
    (lens,) = [s for s in cand["priorSensitivity"] if s["prior"] == "lens"]
    assert lens["outcome"] in ("changed", "unbounded")


def test_an_exactly_planar_facade_head_on_is_unbounded_with_an_orthographic_asymptote():
    """Test 20: the path's long end is infinite (its asymptote an orthographic camera) and the search ends."""
    g = _scene(_facade(), start=(0.1, -0.3, 0.1))
    path = A.focal_path(g, "cam")
    assert path.ends[1] == {"kind": "infinite", "focalPx": None, "asymptote": "orthographic"}
    assert path.ends[0]["kind"] in ("evidence", "computational")
    far = path.samples[-1]
    assert far["focalPx"] > 2 * 1080.0          # it walked a doubling of f past where it started
    sol = A.align(g, round="r1", solve_version=1).solutions["cam"]
    assert sol["candidates"][0]["representation"] == "path"
    assert sol["candidates"][0]["path"]["ends"][1]["kind"] == "infinite"


# -- the four outcomes ---------------------------------------------------------------------------------------------

def test_a_surveyed_position_far_from_where_the_points_put_the_camera_is_inconsistent():
    """Test 27: a station 200 m off, with a tight sigma: inconsistent, the station named among the conflicts."""
    station = G.Factor("station", "place_region", ["cam"], {"shape": "sphere", "centre": [200.0, 0.0, 0.0],
                       "radius": 0.0, "provenance": "survey"}, 0.5, "a surveyed camera position", kernel="huber")
    g = _scene(_deep(), extra=[station])
    sol = A.align(g, round="r1", solve_version=1, path=False).solutions["cam"]
    assert sol["status"] == "inconsistent"
    assert sol["chi2"]["value"] > sol["chi2"]["quantile999"]
    named = [c["factor"] for c in sol["conflicts"]]
    assert "station" in named


def test_a_scene_with_some_depth_and_loose_pixels_is_a_converged_set_ended_by_evidence_both_ways():
    """Test 27, the converged-set outcome: points 100 to 160 m off measured to 4 px. Depth enough that the evidence
    ends the path on both sides (a wider or a longer lens stops fitting), too little to make it a point. The set
    holds the truth. Can fail: deeper (60 to 200 m at 3 px) it is a point, flat and far (test 2) its short side does
    not end."""
    pts = np.random.default_rng(5).uniform([-20, 100, -8], [20, 160, 12], (30, 3))
    g = _scene(pts, start=(0.5, 2.0, 0.3), px_sigma=4.0)
    sol = A.align(g, round="r1", solve_version=1).solutions["cam"]
    assert SOL.validate(sol) == []
    assert sol["status"] == "converged-set" and sol["set"]
    (cand,) = sol["candidates"]
    assert cand["representation"] == "path"
    assert [e["kind"] for e in cand["path"]["ends"]] == ["evidence", "evidence"]
    fs = [s["focalPx"] for s in cand["path"]["samples"]]
    assert min(fs) < 1000.0 < max(fs)
    near = min(cand["path"]["samples"], key=lambda s: abs(math.log(s["focalPx"] / 1000.0)))
    assert np.linalg.norm(np.array(near["centreM"])) < 5.0


def test_a_solve_stopped_by_its_iteration_cap_is_non_converged_and_names_the_cap():
    g = _scene(_deep(), start=(3.0, -8.0, 2.0))
    sol = A.align(g, round="r1", solve_version=1, path=False, max_iterations=1).solutions["cam"]
    assert sol["status"] == "non-converged" and sol["limit"]["kind"] == "iterations"
    assert "1 of 1" in sol["limit"]["about"]


# -- hypotheses ----------------------------------------------------------------------------------------------------

def _decks(layer: str | None):
    """A camera on one of two decks over the box-standing site, looking north at a point behind the box."""
    g = G.Graph()
    g.choices["choice/place"] = (["caption names two decks"], {"kind": "place", "per": "cam", "values": [
        {"id": "upper", "prior": 0.5}, {"id": "lower", "prior": 0.5}]})
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": _look(0.0).tolist(), "c": [10.0, 14.5, 5.0]}))
    g.add_node(G.Node("target", "control_point", ["model"], {"p": [10.0, 30.0, 1.0]}))
    g.add_factor(G.Factor("target/at", "control_prior", ["target"], [10.0, 30.0, 1.0], 1e-3, "test"))
    g.add_factor(G.Factor("dir", "rotation_prior", ["cam"], {"heading": 0.0, "pitch": 0.0, "roll": 0.0},
                          [0.5, 0.5, 0.5], "test", kind="prior"))
    sq = [[9.5, 14.0], [10.5, 14.0], [10.5, 15.0], [9.5, 15.0]]
    for name, z in (("upper", [9.9, 10.1]), ("lower", [0.9, 1.1])):
        g.add_factor(G.Factor(f"deck-{name}", "place_region", ["cam"], {
            "shape": "polygon", "provenance": "caption", "z": z, "outline": sq}, 0.05, "test",
            when={"choice/place": name}))
    if layer:
        g.add_factor(G.Factor("sight", "line_of_sight", ["cam", "target"], {"layer": layer, "date": "2026-06-01"},
                              0.05, "the photo sees the target"))
    return g


@pytest.fixture
def standing_layers():
    doc = json.loads(STANDING.read_text(encoding="utf-8"))
    staged.use_standing("site", staged.parse_standing(doc, "site"))
    for s in doc["solids"]:
        if s["id"] == "building/box":
            s["complete"] = False
    staged.use_standing("site-box-incomplete", staged.parse_standing(doc, "site-box-incomplete"))
    return "site", "site-box-incomplete"


def test_a_dormant_hypothesis_comes_back_with_its_id_and_its_history(standing_layers, tmp_path):
    """Test 29: line of sight through the box turns the lower deck away; marked incomplete, the box only shades,
    and the lower deck's hypothesis is active again under its old id, its dormant record kept."""
    out1 = A.align(_decks("site"), round="r1", solve_version=1)
    by = {h.assignment["choice/place"]: h for h in out1.hypotheses}
    assert by["upper"].status == "active" and by["lower"].status == "dormant"
    assert "below 1/1000" in by["lower"].reason
    f = tmp_path / "hypotheses.json"
    SOL.append_hypotheses(f, out1.records)
    out2 = A.align(_decks("site-box-incomplete"), round="r2", solve_version=2,
                   previous=json.loads(f.read_text())["records"])
    SOL.append_hypotheses(f, out2.records)
    recs = json.loads(f.read_text())["records"]
    lower = [r for r in recs if r["assignments"] == {"choice/place": "lower"}]
    assert [r["status"] for r in lower] == ["dormant", "active"] and len({r["id"] for r in lower}) == 1
    assert lower[0]["reason"] and lower[1]["reason"] is None
    assert SOL.current(recs)[lower[0]["id"]]["solveVersion"] == 2


@pytest.fixture
def city():
    """A city block 20 m deep and 600 m wide south of the street, 40 m high: verified, and the same block marked
    incomplete."""
    doc = json.loads(STANDING.read_text(encoding="utf-8"))
    block = {"id": "block/south", "geometry": {"prism": {"outline": [[-300, -90], [300, -90], [300, -70],
                                                                    [-300, -70]], "z": [0, 40]}},
             "source": "the city model", "accuracyM": 0.5, "complete": True, "from": "2000-01-01", "to": None,
             "sight": "opaque", "verified": True}
    doc["solids"] = [block]
    staged.use_standing("city", staged.parse_standing(doc, "city"))
    doc["solids"] = [{**block, "complete": False}]
    staged.use_standing("city-incomplete", staged.parse_standing(doc, "city-incomplete"))
    return "city", "city-incomplete"


def _street(layer: str | None, decks=()):
    """Test 2's flat far scene from a street (a person's height), seeing two points of it past the block; and the
    decks a caption may name, each a choice's value."""
    pts = np.random.default_rng(5).uniform([-20, 400, 2], [20, 400.5, 30], (30, 3))
    g = _scene(pts, start=(0.5, 2.0, 1.7), c_true=(0.0, 0.0, 1.7), px_sigma=2.0)
    g.add_factor(G.Factor("street", "place_region", ["cam"], {"shape": "z_band", "z": [1.5, 1.9],
                          "provenance": "a person on the street"}, 0.05, "test"))
    if layer:
        g.add_factor(G.Factor("sight", "line_of_sight", ["cam", "p0", "p1"], {"layer": layer, "date": "2026-06-01"},
                              0.05, "the photo sees the facade"))
    if decks:
        g.choices["choice/deck"] = (["the caption"], {"kind": "place", "per": "cam", "values": [
            {"id": name, "prior": 1.0 / len(decks)} for name, _ in decks]})
        for name, y in decks:
            g.add_factor(G.Factor(f"deck-{name}", "place_region", ["cam"], {
                "shape": "polygon", "provenance": f"deck {name}", "z": [1.6, 1.8],
                "outline": [[-1.0, y - 1.0], [1.0, y - 1.0], [1.0, y + 1.0], [-1.0, y + 1.0]]}, 0.05, "test",
                when={"choice/deck": name}))
    return g


def test_line_of_sight_cuts_the_path_behind_a_block_and_decks_on_it_stay_apart(city):
    """Test 3: the flat far scene's path runs back past the block; line of sight cuts it at the block. A deck on
    the path makes a point, a second deck on the same line a second candidate, never averaged; a deck behind the
    block is turned away, and comes back when the block is marked incomplete (it only shades)."""
    def held(path):          # the path's 95 % set: the samples within PROFILE_95 of its best
        best = path.samples[path.best]["cost"]
        return [s_["centreM"] for s_ in path.samples if s_["cost"] - best <= A.PROFILE_95]

    free = held(A.focal_path(_street(None), "cam", step=0.05))
    cut = A.focal_path(_street("city"), "cam", step=0.05)
    assert min(c_[1] for c_ in free) < -150.0                       # unseen, the path runs far back past the block
    assert min(c_[1] for c_ in held(cut)) > -71.0                   # cut at the block's front
    assert cut.ends[1]["kind"] == "evidence"
    decks = (("near", 0.0), ("mid", -40.0), ("behind", -120.0))
    out = A.align(_street("city", decks), round="r1", solve_version=1, path=False)
    by = {h.assignment["choice/deck"]: h for h in out.hypotheses}
    assert by["near"].status == "active" and by["mid"].status == "active" and by["behind"].status == "dormant"
    sol = out.solutions["cam"]
    assert sol["status"] == "converged-set" and len(sol["candidates"]) == 2
    ys = sorted(c["pose"]["centreM"][1] for c in sol["candidates"])
    assert ys[0] == pytest.approx(-40.0, abs=1.2) and ys[1] == pytest.approx(0.0, abs=1.2)
    assert all(c["representation"] == "point" for c in sol["candidates"])
    out2 = A.align(_street("city-incomplete", decks), round="r2", solve_version=2, path=False)
    assert {h.assignment["choice/deck"]: h.status for h in out2.hypotheses}["behind"] == "active"


def test_a_camera_standing_inside_verified_geometry_is_excluded_not_dormant(standing_layers):
    """Only a verified impossibility excludes: a caption naming a third deck that lies inside the verified box puts
    the camera inside it. That hypothesis is excluded with the solid named, out of the weighing; the line cut by the
    box (the lower deck) stays dormant."""
    g = _decks("site")
    g.choices["choice/place"][1]["values"].append({"id": "inside", "prior": 0.5})
    g.add_factor(G.Factor("deck-inside", "place_region", ["cam"], {
        "shape": "polygon", "provenance": "caption", "z": [0.9, 1.1],
        "outline": [[9.6, 19.6], [10.4, 19.6], [10.4, 20.4], [9.6, 20.4]]}, 0.05, "test",
        when={"choice/place": "inside"}))
    hs = {h.assignment["choice/place"]: h for h in A.solve_hypotheses(g)}
    assert hs["inside"].status == "excluded" and "inside building/box" in hs["inside"].reason
    assert hs["inside"].weight is None
    assert hs["upper"].status == "active" and hs["lower"].status == "dormant"
    out = A.align(g, round="r1", solve_version=1)
    assert SOL.validate({"version": "1.1", "records": out.records}, "hypotheses") == []
    assert {r["status"] for r in out.records} == {"active", "dormant", "excluded"}


def test_new_evidence_supersedes_a_hypothesis_by_its_child(standing_layers, tmp_path):
    """A railing height read later for the upper deck is new evidence under its value: the upper deck's hypothesis
    gets a new id, the old record is superseded into it and the new one names it as its parent. The lower deck's
    evidence did not change: its id and history hold."""
    f = tmp_path / "hypotheses.json"
    out1 = A.align(_decks("site"), round="r1", solve_version=1)
    SOL.append_hypotheses(f, out1.records)
    g = _decks("site")
    g.add_factor(G.Factor("railing", "place_region", ["cam"], {"shape": "z_band", "z": [9.95, 10.05],
                          "provenance": "a railing in the photo"}, 0.05, "test", when={"choice/place": "upper"}))
    out2 = A.align(g, round="r2", solve_version=2, previous=json.loads(f.read_text())["records"])
    SOL.append_hypotheses(f, out2.records)
    recs = json.loads(f.read_text())["records"]
    old = next(r for r in out1.records if r["assignments"] == {"choice/place": "upper"})
    new = next(r for r in out2.records if r["assignments"] == {"choice/place": "upper"} and r["id"] != old["id"])
    gone = next(r for r in out2.records if r["id"] == old["id"])
    assert gone["status"] == "superseded" and gone["into"] == new["id"] and "railing" in gone["reason"]
    assert new["parents"] == [old["id"]] and new["status"] == "active"
    lower = [r for r in recs if r["assignments"] == {"choice/place": "lower"}]
    assert len({r["id"] for r in lower}) == 1 and [r["status"] for r in lower] == ["dormant", "dormant"]
    assert SOL.current(recs)[old["id"]]["status"] == "superseded"


def _pair():
    """Two cameras sharing tie points, each with two places; only the combinations their shared points allow fit."""
    rng = np.random.default_rng(11)
    pts = rng.uniform([-6, 25, -2], [16, 45, 8], (24, 3))
    K = [[1000.0, 0, 800.0], [0, 1000.0, 600.0], [0, 0, 1]]
    g = G.Graph()
    cams = {"a": np.array([0.0, 0.0, 1.5]), "b": np.array([10.0, 0.0, 1.5])}
    g.choices["choice/a"] = (["caption"], {"kind": "place", "per": "a", "values": [{"id": "west", "prior": 0.5},
                                                                                {"id": "east", "prior": 0.5}]})
    g.choices["choice/b"] = (["caption"], {"kind": "place", "per": "b", "values": [{"id": "west", "prior": 0.5},
                                                                                {"id": "east", "prior": 0.5}]})
    for n, c in cams.items():
        g.add_node(G.Node(n, "camera_pose", ["start"], {"R": _look(0.0).tolist(), "c": (c + [0.3, -0.2, 0.1]).tolist()}))
        g.add_factor(G.Factor(f"{n}/dir", "rotation_prior", [n], {"heading": 0.0, "pitch": 0.0, "roll": 0.0},
                              [0.2, 0.2, 0.2], "test", kind="prior"))
    for i, p in enumerate(pts):
        g.add_node(G.Node(f"t{i}", "tie_point", ["start"], {"p": (p + 0.2).tolist()}))
        for n, c in cams.items():
            uv, _ = G.project(K, _look(0.0), c, p)
            g.add_factor(G.Factor(f"{n}/r{i}", "reprojection", [n, f"t{i}"], uv.tolist(), 0.5, "test", K=K))
    g.add_factor(G.Factor("scale", "length", ["t0", "t1"], float(np.linalg.norm(pts[0] - pts[1])), 0.01, "tape"))
    # a's places: x 0 (west, true) or x 100; b's: x 10 (west, true) or x 110. The shared points fix b - a = 10 m.
    for n, xs in (("a", (0.0, 100.0)), ("b", (10.0, 110.0))):
        for v, x in zip(("west", "east"), xs):
            g.add_factor(G.Factor(f"{n}/{v}", "place_region", [n], {"shape": "sphere", "centre": [x, 0.0, 1.5],
                                  "radius": 0.5, "provenance": "caption"}, 0.5, "test", when={f"choice/{n}": v}))
    return g


def test_two_cameras_with_coupled_places_give_two_joint_hypotheses_not_four():
    """Test 23: the shared points allow (west, west) and (east, east); the crossed ones fall dormant."""
    hs = A.solve_hypotheses(_pair())
    active = sorted(tuple(h.assignment.values()) for h in hs if h.status == "active")
    assert active == [("east", "east"), ("west", "west")]
    assert all(h.status == "dormant" for h in hs if len(set(h.assignment.values())) == 2)
    out = A.align(_pair(), round="r1", solve_version=1, path=False)
    for cam in ("a", "b"):
        sol = out.solutions[cam]
        assert sol["status"] == "converged-set" and len(sol["candidates"]) == 2
        assert {tuple(c["hypotheses"]) for c in sol["candidates"]} == {(h.id,) for h in hs if h.status == "active"}
        assert sum(c["weight"] for c in sol["candidates"]) == pytest.approx(1.0, abs=1e-6)


def test_two_readings_that_predict_the_same_camera_are_merged():
    """Test 31: a centred crop read as a crop and as a longer lens gives one effective K: one hypothesis, the other
    merged into it, with both weights."""
    g = _scene(_deep(), prior_sigma=None)
    g.choices["choice/reading"] = (["EXIF"], {"kind": "interpretation", "per": "v1", "values": [
        {"id": "cropped", "prior": 0.5}, {"id": "longer-lens", "prior": 0.5}]})
    reps = [f for f in g.factors if f.type == "reprojection"]
    for f in reps:
        f.when = {"choice/reading": "cropped"}
        twin = G.Factor(f.id + "/lens", f.type, list(f.nodes), list(f.measurement), f.sigma, "test", K=f.K,
                        camera=dict(f.camera), when={"choice/reading": "longer-lens"})
        g.factors.append(twin)
    hs = A.solve_hypotheses(g)
    status = sorted(h.status for h in hs)
    assert status == ["active", "merged"]
    act = next(h for h in hs if h.status == "active")
    merged = next(h for h in hs if h.status == "merged")
    assert merged.into == act.id and act.weight == pytest.approx(1.0)
    out = A.align(g, round="r1", solve_version=1, path=False)
    rec = {r["id"]: r for r in out.records}
    assert rec[merged.id]["into"] == act.id and SOL.validate({"version": "1.1", "records": out.records},
                                                             "hypotheses") == []


def _crop_and_sibling():
    """One lens (truth 1000 px, EXIF 1080) shared by a full-frame picture v0 and a picture v1 that is its centred
    crop to half the size, taken from elsewhere. v1 is read two ways: a crop through the shared lens, or a picture of
    its own through a longer lens (its EXIF read as 2000 px, with the 35mm-equivalent rule's width)."""
    pts = _deep()
    g = G.Graph()
    body = {"id": "body", "projection": "pinhole", "sensorPx": [1600, 1200], "principalPx": [800.0, 600.0],
            "distortion": {"model": "none", "coeffs": []}, "focalPx": [1080.0, 1080.0]}
    long = {"id": "long", "projection": "pinhole", "sensorPx": [800, 600], "principalPx": [400.0, 300.0],
            "distortion": {"model": "none", "coeffs": []}, "focalPx": [2000.0, 2000.0]}
    g.camera_models["cal/body"] = ("camera_calibration", ["EXIF"], body)
    g.camera_models["cal/long"] = ("camera_calibration", ["EXIF read as a longer lens"], long)
    g.camera_models["geo/full"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [1600, 1200]})
    g.camera_models["geo/crop"] = ("image_geometry", ["centred crop"], {
        "ops": [{"op": "crop", "originPx": [400, 300], "sizePx": [800, 600]}], "sizePx": [800, 600]})
    g.camera_models["geo/own"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [800, 600]})
    g.choices["choice/reading"] = (["EXIF"], {"kind": "interpretation", "per": "v1", "values": [
        {"id": "cropped", "prior": 0.5}, {"id": "longer-lens", "prior": 0.5}]})
    truth = {"v0": (_look(0.0), np.array([0.0, 0.0, 0.0])), "v1": (_look(4.0), np.array([3.0, -2.0, 0.5]))}
    K_true = {"v0": [[1000.0, 0, 800.0], [0, 1000.0, 600.0], [0, 0, 1]],
              "v1": [[1000.0, 0, 400.0], [0, 1000.0, 300.0], [0, 0, 1]]}
    for cam, (R, c) in truth.items():
        g.add_node(G.Node(cam, "camera_pose", ["start"], {"R": R.tolist(), "c": (c + [0.2, -0.3, 0.1]).tolist()}))
    for i, p in enumerate(pts):
        g.add_node(G.Node(f"p{i}", "control_point", ["model"], {"p": p.tolist()}))
        g.add_factor(G.Factor(f"cp{i}", "control_prior", [f"p{i}"], p.tolist(), 1e-3, "test"))
        for cam, (R, c) in truth.items():
            uv, _ = G.project(K_true[cam], R, c, p)
            if cam == "v0":
                g.add_factor(G.Factor(f"r{i}/v0", "reprojection", ["v0", f"p{i}"], uv.tolist(), 0.5, "test",
                                      K=[[1080.0, 0, 800.0], [0, 1080.0, 600.0], [0, 0, 1]],
                                      camera={"calibration": "cal/body", "imageGeometry": "geo/full"}))
                continue
            if not (0 < uv[0] < 800 and 0 < uv[1] < 600):
                continue
            g.add_factor(G.Factor(f"r{i}/v1", "reprojection", ["v1", f"p{i}"], uv.tolist(), 0.5, "test",
                                  K=[[1080.0, 0, 400.0], [0, 1080.0, 300.0], [0, 0, 1]],
                                  camera={"calibration": "cal/body", "imageGeometry": "geo/crop"},
                                  when={"choice/reading": "cropped"}))
            g.add_factor(G.Factor(f"r{i}/v1-long", "reprojection", ["v1", f"p{i}"], uv.tolist(), 0.5, "test",
                                  K=[[2000.0, 0, 400.0], [0, 2000.0, 300.0], [0, 0, 1]],
                                  camera={"calibration": "cal/long", "imageGeometry": "geo/own"},
                                  when={"choice/reading": "longer-lens"}))
    g.add_factor(G.Factor("lens/body", "focal_prior", ["cal/body"], 1080.0, 100.0, "EXIF, the spec-sheet rule"))
    g.add_factor(G.Factor("lens/long", "focal_prior", ["cal/long"], 2000.0, 1000.0, "EXIF, the 35mm-equivalent rule",
                          when={"choice/reading": "longer-lens"}))
    return g


def test_a_centred_crop_read_two_ways_gives_one_focal_length_and_leaves_its_siblings_lens_alone():
    """Test 5: the crop through the shared lens and the longer lens give v1 the same effective focal length (and
    come out as one hypothesis); the longer-lens reading leaves the shared lens where the sibling alone puts it."""
    g = _crop_and_sibling()
    hs = A.solve_hypotheses(g)
    by = {h.assignment["choice/reading"]: h for h in hs}
    f_crop = float(by["cropped"].solution.estimates["cal/body"]["v"][0])
    f_long = float(by["longer-lens"].solution.estimates["cal/long"]["v"][0])
    assert f_crop == pytest.approx(1000.0, rel=2e-3) and f_long == pytest.approx(f_crop, rel=2e-3)
    assert sorted(h.status for h in hs) == ["active", "merged"]
    # the sibling's lens, under the longer-lens reading, is where v0 alone puts it
    alone = copy.deepcopy(g)
    alone.factors = [f for f in alone.factors if "v1" not in f.nodes and f.id != "lens/long"]
    alone.choices = {}
    f_alone = float(G.solve(alone).estimates["cal/body"]["v"][0])
    assert float(by["longer-lens"].solution.estimates["cal/body"]["v"][0]) == pytest.approx(f_alone, rel=1e-6)
    # and the two readings put v1 at one place
    c = [by[k].solution.estimates["v1"]["c"] for k in ("cropped", "longer-lens")]
    assert np.linalg.norm(c[0] - c[1]) < 0.05 and np.linalg.norm(c[0] - [3.0, -2.0, 0.5]) < 0.1


def test_a_symmetric_building_keeps_both_poses_as_candidates_each_with_its_own_evidence():
    """Test 6: a box with a half-turn symmetry about its vertical axis, seen from the south. Its corners read the
    other way round (each corner as the one opposite it) fit as well, from the north, at the same focal length: two
    candidates of equal weight, neither merged nor turned away, each naming its own reprojections."""
    centre = np.array([0.0, 40.0, 0.0])
    box = np.array([[x, y, z] for x in (-6.0, 6.0) for y in (-4.0, 4.0) for z in (0.0, 9.0)]
                   + [[x, y, 4.5] for x in (-6.0, 6.0) for y in (-1.5, 1.5)])
    turn = lambda q: centre + np.array([-q[0], -q[1], q[2]])          # noqa: E731  the half turn about the axis
    pts = centre + box
    partner = [int(np.argmin(np.linalg.norm(pts - turn(q - centre), axis=1))) for q in pts]
    R, c = _look(0.0, 8.0), np.array([2.0, 0.0, 1.6])
    K = [[1000.0, 0, 800.0], [0, 1000.0, 600.0], [0, 0, 1]]
    g = G.Graph()
    g.camera_models["cal/lens"] = ("camera_calibration", ["EXIF"], {
        "id": "lens", "projection": "pinhole", "sensorPx": [1600, 1200], "principalPx": [800.0, 600.0],
        "distortion": {"model": "none", "coeffs": []}, "focalPx": [1000.0, 1000.0]})
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [1600, 1200]})
    g.choices["choice/which-way"] = (["the corners' labels"], {"kind": "correspondence", "per": "cam", "values": [
        {"id": "as-labelled", "prior": 0.5}, {"id": "turned", "prior": 0.5}]})
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": R.tolist(), "c": (c + [0.5, 1.0, 0.2]).tolist()}))
    for i, q in enumerate(pts):
        g.add_node(G.Node(f"p{i}", "control_point", ["model"], {"p": q.tolist()}))
        g.add_factor(G.Factor(f"cp{i}", "control_prior", [f"p{i}"], q.tolist(), 1e-3, "test"))
    for i, q in enumerate(pts):
        uv, _ = G.project(K, R, c, q)
        for way, j in (("as-labelled", i), ("turned", partner[i])):
            g.add_factor(G.Factor(f"r{i}/{way}", "reprojection", ["cam", f"p{j}"], uv.tolist(), 0.5, "test", K=K,
                                  camera={"calibration": "cal/lens", "imageGeometry": "geo/v1"},
                                  when={"choice/which-way": way}))
    # one start, south of the box: the turned reading's solve walks round to the north by itself
    hs = A.solve_hypotheses(g)
    by = {h.assignment["choice/which-way"]: h for h in hs}
    assert by["as-labelled"].solution.estimates["cam"]["c"] == pytest.approx(c.tolist(), abs=1e-3)
    turned = by["turned"].solution.estimates["cam"]
    assert turned["c"] == pytest.approx(turn(c - centre).tolist(), abs=1e-3)
    assert by["turned"].solution.cost == pytest.approx(by["as-labelled"].solution.cost, abs=1e-6)
    out = A.align(g, round="r1", solve_version=1, path=False)
    sol = out.solutions["cam"]
    assert SOL.validate(sol) == [] and sol["status"] == "converged-set"
    assert [c_["weight"] for c_ in sol["candidates"]] == pytest.approx([0.5, 0.5], abs=1e-6)
    kept = [set(c_["evidence"]["kept"]) for c_ in sol["candidates"]]
    assert kept[0].isdisjoint(kept[1]) and all(len(k) >= len(pts) for k in kept)
    centres = sorted(tuple(np.round(c_["pose"]["centreM"], 2)) for c_ in sol["candidates"])
    assert centres == sorted([tuple(np.round(c, 2)), tuple(np.round(turn(c - centre), 2))])


def test_hypothesis_ids_hold_across_recomputation_and_reordering():
    g = _pair()
    ids1 = sorted(h.id for h in A.solve_hypotheses(g))
    g2 = _pair()
    g2.factors.reverse()
    ids2 = sorted(h.id for h in A.solve_hypotheses(g2))
    assert ids1 == ids2 and len(set(ids1)) == 4


# -- the result and the scorer -------------------------------------------------------------------------------------

FIX = Path(__file__).resolve().parent / "fixtures"


def _fixture(*parts):
    return json.loads(FIX.joinpath(*parts).read_text(encoding="utf-8"))


def test_an_alignment_raises_a_1_1_result_to_1_2_with_its_status_hypotheses_and_solutions():
    from tools.factortest import score as S
    out = A.align(_scene(_deep(), noise=0.5), round="r1", solve_version=1)
    res = _fixture("factortest-result", "result_spheres_1_1.json")
    with pytest.raises(ValueError, match=r"every camera; the alignment gives none for \['photo-02'\]"):
        A.add_to_result(res, out, names={"cam": "photo-01"})
    del res["cameras"]["photo-02"]
    doc = A.add_to_result(res, out, names={"cam": "photo-01"})
    assert doc["version"] == "1.2" and doc["status"] == "converged-point" and "statusWhy" not in doc
    assert doc["cameras"]["photo-01"]["solution"]["picture"] == "photo-01"
    assert S.validate(doc) == [] and res["version"] == "1.1"          # the given result is not changed
    with pytest.raises(ValueError, match="no camera"):
        A.add_to_result(res, out, names={"cam": "photo-99"})


def test_a_result_whose_pixels_are_its_own_reprojection_is_refused():
    """Pixels reprojected from the solve's own answer fit to nothing: the result check refuses them, naming the
    family; the same scene measured (half a pixel of noise) is taken."""
    from tools.factortest import score as S
    res = _fixture("factortest-result", "result_spheres_1_1.json")
    del res["cameras"]["photo-02"]
    out = A.align(_scene(_deep()), round="r1", solve_version=1, path=False)
    with pytest.raises(S.ResultError, match="self-predicted: reprojection: 80 rows fit to"):
        A.add_to_result(res, out, names={"cam": "photo-01"})
    out = A.align(_scene(_deep(), noise=0.5), round="r1", solve_version=1, path=False)
    assert A.add_to_result(res, out, names={"cam": "photo-01"})["version"] == "1.2"


def test_a_stopped_alignment_says_why_in_the_result():
    station = G.Factor("station", "place_region", ["cam"], {"shape": "sphere", "centre": [200.0, 0.0, 0.0],
                       "radius": 0.0, "provenance": "survey"}, 0.5, "a surveyed camera position", kernel="huber")
    out = A.align(_scene(_deep(), extra=[station]), round="r1", solve_version=1, path=False)
    f = A.result_fields(out, {"cam": "photo-01"})
    assert f["status"] == "inconsistent" and f["statusWhy"].startswith("photo-01: chi-square")
    assert "station" in f["statusWhy"]


def test_the_scorer_asks_whether_the_truth_is_inside_the_set():
    """Spec "Scoring": a path holds a truth on its line; a point holds one within its covariance, not one beside it."""
    from tools.factortest import score as S
    al = S._Align(1.0, np.eye(3), np.zeros(3))
    path = _fixture("cameras", "solution_path.json")["candidates"][0]
    on = S.candidate_holds(path, np.array([-12.0, -250.0, 1.6]), al)
    assert on["inside"] and on["unbounded"] and on["pathLengthM"] == pytest.approx(340.0)
    assert not S.candidate_holds(path, np.array([30.0, -250.0, 1.6]), al)["inside"]
    point = _fixture("cameras", "solution_point.json")["candidates"][0]
    assert S.candidate_holds(point, np.array([-12.3, -30.2, 1.65]), al)["inside"]
    beside = S.candidate_holds(point, np.array([-10.0, -30.0, 1.6]), al)          # 5 sigma in x
    assert not beside["inside"] and beside["distanceM"] == pytest.approx(2.0)
    res = _fixture("factortest-result", "result_spheres_1_2.json")
    truth = {"cameras": [{"centre": [-12.0, -30.0, 1.6]}, {"centre": [0.0, 0.0, 0.0]}]}
    sets = S.score_sets(res, truth, {"expectedStatus": "converged-set"}, al)
    assert sets["status"] == "converged-point" and sets["statusRight"] is False
    assert sets["perPhoto"][0]["truthInside"] and sets["activeHypotheses"] == 1
    assert S.score_sets(_fixture("factortest-result", "result_spheres_1_1.json"), truth, {}, al) is None


# -- the report page's camera section ------------------------------------------------------------------------------

def test_the_report_page_draws_each_cameras_set_and_its_path(tmp_path):
    """The camera section: status, candidates, what decided them, and the path as distance and fit against f."""
    from tools.factorgraph import report
    pts = np.random.default_rng(5).uniform([-20, 400, -8], [20, 400.5, 12], (30, 3))
    g = _scene(pts, start=(0.5, 2.0, 0.3), px_sigma=2.0)
    src = tmp_path / "graph.json"
    src.write_text(json.dumps(DOC.to_document(g)), encoding="utf-8")
    sols = A.align(DOC.read(src), round="r1", solve_version=1).solutions
    page, data = report.write(src, tmp_path / "graph.html", solutions=sols)
    assert data["usable"]
    (cam,) = data["cameras"]
    assert cam["camera"] == "cam" and cam["status"] == sols["cam"]["status"]
    (cand,) = cam["candidates"]
    assert cand["representation"] == "path" and len(cand["path"]["samples"]) > 10
    ds = [s["d"] for s in cand["path"]["samples"]]
    assert ds == sorted(ds)                         # farther as the focal length grows: the dolly line
    assert [p["prior"] for p in cand["priorSensitivity"]] == ["lens"]
    html = page.read_text(encoding="utf-8")
    assert 'id="cameras"' in html and "drawCameras" in html
    _, bad = report.write(src, tmp_path / "x.html", solutions={"nobody": sols["cam"]})
    assert not bad["usable"] and "no node of the graph" in bad["problems"][0]


def test_a_report_without_solutions_has_no_camera_section(tmp_path):
    from tools.factorgraph import report
    src = tmp_path / "graph.json"
    src.write_text(json.dumps(DOC.to_document(_scene(_deep()))), encoding="utf-8")
    _, data = report.write(src, tmp_path / "graph.html")
    assert data["usable"] and data["cameras"] is None


def test_the_report_takes_solutions_only_from_its_own_folders(tmp_path, monkeypatch):
    from tools.factorgraph import report
    src = tmp_path / "graph.json"
    src.write_text(json.dumps(DOC.to_document(_scene(_deep()))), encoding="utf-8")
    sols = tmp_path / "solutions.json"
    sols.write_text(json.dumps(A.align(DOC.read(src), round="r1", solve_version=1, path=False).solutions), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert report.main([str(src), "--out", str(tmp_path / "p.html"), "--solutions", str(sols)]) == 0
    other = tmp_path.parent / f"{tmp_path.name}-elsewhere.json"
    other.write_text("{}", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    monkeypatch.chdir(sub)
    assert report.main([str(src), "--out", str(tmp_path / "q.html"), "--solutions", str(other)]) == 2
    other.unlink()


def _stretch(path) -> tuple[float, float, list]:
    """The set a path leaves: the samples within the profile's 95 % of its best, as their centres' spread along the
    view (m), and how far the nearest of them is from the true camera (at the origin)."""
    best = path.samples[path.best]["cost"]
    near = [s for s in path.samples if s["cost"] - best <= A.PROFILE_95]
    y = [s["centreM"][1] for s in near]
    miss = min(float(np.linalg.norm(s["centreM"])) for s in near)
    return max(y) - min(y), miss, near


def test_evidence_added_one_piece_at_a_time_never_grows_the_set_and_keeps_the_truth():
    """Test 28: the flat far scene, then the lens rule, a street stretch, and "I stood here": the set never grows and
    the truth stays inside it."""
    pts = np.random.default_rng(5).uniform([-20, 400, -8], [20, 400.5, 12], (30, 3))
    street = G.Factor("street", "place_region", ["cam"], {"shape": "polygon", "provenance": "caption: on 5th Avenue",
                      "z": [-1.0, 3.0], "outline": [[-6, -40], [6, -40], [6, 40], [-6, 40]]}, 1.0, "the caption")
    stood = G.Factor("stood", "place_region", ["cam"], {"shape": "sphere", "centre": [0.5, 1.0, 0.0], "radius": 2.0,
                     "provenance": "the person in Datum"}, 0.5, "I stood here")
    steps = [[], [], [street], [street, stood]]
    sizes = []
    for k, extra in enumerate(steps):
        g = _scene(pts, start=(0.5, 2.0, 0.3), px_sigma=2.0, prior_sigma=None if k == 0 else 30.0, extra=extra)
        size, miss, near = _stretch(A.focal_path(g, "cam", size=40.0))
        assert miss < 2.0, (k, miss)                  # the truth stays inside
        sizes.append(size)
    assert all(b <= a + 1e-6 for a, b in zip(sizes, sizes[1:])), sizes
    assert sizes[2] < sizes[1] / 4 and sizes[3] < 6.0, sizes


# -- the scale of a relative frame (test 25, and test 4's relative frame) -------------------------------------------

def _relative(*, length: bool, centres=((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), (8.0, 1.0, 0.0)), start_scale=1.3):
    """Photos with no project: tie points seen by three cameras, the first camera's pose fixed by a gauge, and at
    most one stated length. Every start is the truth scaled by ``start_scale`` (a relative start is in no unit)."""
    rng = np.random.default_rng(7)
    pts = rng.uniform([-6, 25, -3], [14, 45, 6], (24, 3))
    K = [[1000.0, 0, 800.0], [0, 1000.0, 600.0], [0, 0, 1]]
    g = G.Graph()
    for i, c in enumerate(centres):
        R, c = _look(0.0), np.asarray(c, float)
        g.add_node(G.Node(f"v{i}", "camera_pose", ["start"], {"R": R.tolist(), "c": (start_scale * c).tolist()}))
        for j, p in enumerate(pts):
            if i == 0:
                g.add_node(G.Node(f"t{j}", "tie_point", ["start"], {"p": (start_scale * p).tolist()}))
            uv, _ = G.project(K, R, c, p)
            g.add_factor(G.Factor(f"r{i}-{j}", "reprojection", [f"v{i}", f"t{j}"], uv.tolist(), 0.5, "test", K=K))
    g.add_factor(G.Factor("gauge/v0", "gauge_prior", ["v0"], {"R": _look(0.0).tolist(), "c": [0.0, 0.0, 0.0]}, 1e-6,
                          "gauge: the first photo's pose"))
    if length:
        g.add_factor(G.Factor("tape", "length", ["t0", "t1"], float(np.linalg.norm(pts[0] - pts[1])), 1e-3,
                              "a tape between two marks"))
    return g, np.asarray(centres, float)


def test_a_stated_length_puts_a_relative_frame_in_metres():
    g, truth = _relative(length=True)
    out = A.align(g, round="r1", solve_version=1, path=False)
    sol = out.solutions["v2"]
    assert SOL.validate(sol) == [] and sol["version"] == "1.2"
    assert sol["scale"] == {"kind": "metres"} and sol["camera"]["pose"]["frame"] == {"kind": "relative"}
    assert sol["camera"]["pose"]["centreM"] == pytest.approx(truth[2].tolist(), abs=1e-3)


def test_removing_the_only_length_makes_the_scale_unobservable_and_publishes_no_metres():
    """Test 25: the same photos without their one stated length. The scale says unobservable and names the baseline
    that is the unit; the cameras are where the truth is in those units, not in metres."""
    g, truth = _relative(length=False)
    out = A.align(g, round="r1", solve_version=1, path=False)
    unit = float(np.linalg.norm(truth[1] - truth[0]))
    for cam, i in (("v1", 1), ("v2", 2)):
        sol = out.solutions[cam]
        assert SOL.validate(sol) == []
        assert sol["scale"]["kind"] == "unobservable" and sol["scale"]["baseline"] == ["v0", "v1"]
        assert "length" in sol["scale"]["why"]
        assert {sol["camera"]["pose"]["frame"]["kind"]} | {c["pose"]["frame"]["kind"] for c in sol["candidates"]} \
            == {"relative"}
        assert sol["camera"]["pose"]["centreM"] == pytest.approx((truth[i] / unit).tolist(), abs=1e-4)
        assert sol["status"] == "converged-point"       # in baseline units nothing is free
    assert not any(f.type == "scale_gauge" for f in g.factors)     # the caller's graph is not changed
    # the same solution claiming metres for an unobservable scale is refused by the reader
    bad = copy.deepcopy(out.solutions["v2"])
    for pose in (bad["camera"]["pose"], *(c["pose"] for c in bad["candidates"])):
        pose["frame"] = {"kind": "project"}
    assert any("relative frame" in e for e in SOL.validate(bad))


def test_photos_with_no_project_are_placed_in_one_later_through_one_similarity_from_marked_corners():
    """Test 4: solved with no project and no length, the photos are in the relative frame with the scale free. A
    project made later, with 4 model corners marked, places the same solve through one similarity: the cameras land
    where they are in the project, in metres, and no evidence changes. Without the marks it is unsolved."""
    g, truth = _relative(length=False)
    before = g.evidence_hash()
    out = A.align(g, round="r1", solve_version=1, path=False)
    assert out.solutions["v2"]["scale"]["kind"] == "unobservable"
    pts = {n: np.asarray(node.value["p"], float) / 1.3 for n, node in g.nodes.items() if node.type == "tie_point"}
    a = math.radians(30.0)
    Rp = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    tp = np.array([100.0, 200.0, 5.0])
    to_project = lambda q: Rp @ q + tp                                   # noqa: E731  the level's model frame
    marks = {n: to_project(pts[n]).tolist() for n in ("t0", "t5", "t11", "t17")}
    reg = A.register(out, marks)
    assert reg.why is None and reg.similarity["rmsM"] < 1e-3
    assert reg.similarity["scale"] == pytest.approx(np.linalg.norm(truth[1] - truth[0]), rel=1e-4)
    for cam, i in (("v0", 0), ("v1", 1), ("v2", 2)):
        sol = reg.solutions[cam]
        assert sol["scale"] == {"kind": "metres"} and sol["camera"]["pose"]["frame"] == {"kind": "project"}
        assert sol["camera"]["pose"]["centreM"] == pytest.approx(to_project(truth[i]).tolist(), abs=1e-3)
        assert np.asarray(sol["camera"]["pose"]["R"]) == pytest.approx(Rp @ _look(0.0), abs=1e-6)
    assert g.evidence_hash() == before                                   # no evidence changed
    assert out.solutions["v2"]["scale"]["kind"] == "unobservable"        # nor the relative solve itself
    none = A.register(out, {})
    assert none.similarity is None and "mark at least 3" in none.why and none.solutions == {}
    two = A.register(out, {n: marks[n] for n in ("t0", "t5")})
    assert two.similarity is None and "3 not in a line" in two.why


def test_photos_from_one_place_have_no_clear_baseline_and_say_the_depths_are_unobservable():
    g, _ = _relative(length=False, centres=((0.0, 0.0, 0.0), (0.001, 0.0, 0.0), (0.0, 0.002, 0.0)))
    graph, scale, frame = A.relative_scale(g)
    assert frame == "relative" and graph is g
    assert scale["kind"] == "unobservable" and scale["baseline"] is None and "depths" in scale["why"]


def test_a_project_frame_keeps_metres_and_writes_its_scale():
    sol = A.align(_scene(_deep()), round="r1", solve_version=1, path=False).solutions["cam"]
    assert sol["scale"] == {"kind": "metres"} and sol["camera"]["pose"]["frame"] == {"kind": "project"}
