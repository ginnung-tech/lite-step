"""Cameras other than a plain pinhole in the solve (spec "Camera models and staged alignment", step 5): a
reprojection through the camera model itself, a fisheye's path over its own domain, an equirectangular picture
with no path, and a choice of projection shared by one lens (tests 11, 12 and 30)."""

from __future__ import annotations

import numpy as np
import pytest

from tools.cameras import model as CM
from tools.cameras import solution as SOL
from tools.factorgraph import alignment as A
from tools.factorgraph import document as DOC
from tools.factorgraph import graph as G

DOC.register_all()


def _look(heading_deg: float) -> np.ndarray:
    h = np.radians(heading_deg)
    z = np.array([np.sin(h), np.cos(h), 0.0])
    x = np.array([np.cos(h), -np.sin(h), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def _cal(projection: str, f: float, size=(2000, 2000)) -> dict:
    return {"id": projection, "projection": projection, "sensorPx": list(size),
            "principalPx": [size[0] / 2, size[1] / 2], "distortion": {"model": "none", "coeffs": []},
            "focalPx": [f, f]}


def _add_picture(g, cam, cal, geo, *, heading, centre, n, rng, spread, noise=0.3, stated=None, start=(0.4, -0.3, 0.2),
                 when=None):
    """``n`` control points around a camera at ``centre`` looking at ``heading``, seen through ``cal`` (pixels made
    with the true calibration ``g.camera_models[cal]`` unless ``stated`` replaces it after)."""
    calib = g.camera_models[cal][2]
    geom = g.camera_models[geo][2]
    R = _look(heading)
    model = CM.Camera({"calibration": calib, "imageGeometry": geom}, np.eye(3), tuple(geom["sizePx"]), R,
                      np.asarray(centre, float))
    g.add_node(G.Node(cam, "camera_pose", ["start"], {"R": R.tolist(), "c": (np.asarray(centre) + start).tolist()}))
    k = 0
    while k < n:
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        if np.degrees(np.arccos(np.clip(d @ R[:, 2], -1, 1))) > spread:
            continue
        p = np.asarray(centre) + d * rng.uniform(8.0, 40.0)
        uv, seen = model.project(p)
        if not (seen[0] and model.in_picture(uv)[0]):
            continue
        pid = f"{cam}/p{k}"
        g.add_node(G.Node(pid, "control_point", ["model"], {"p": p.tolist()}))
        g.add_factor(G.Factor(f"{pid}/at", "control_prior", [pid], p.tolist(), 1e-3, "test"))
        g.add_factor(G.Factor(f"{pid}/px", "reprojection", [cam, pid], (uv[0] + rng.normal(0, noise, 2)).tolist(),
                              0.5, "test", camera={"calibration": cal, "imageGeometry": geo}, when=when))
        k += 1


def test_a_fisheye_render_is_solved_through_its_projection_and_walks_its_own_domain():
    """Test 11: an equidistant fisheye of 200 degrees, its EXIF focal length 10 % long. The solve reprojects through
    the fisheye, the path runs over fisheye focal lengths (a pinhole search would start at 100 degrees at most), and
    the focal length and the camera come out at the truth."""
    rng = np.random.default_rng(2)
    f_true = 1000.0 / np.radians(100.0)
    g = G.Graph()
    g.camera_models["cal/fish"] = ("camera_calibration", ["EXIF"], _cal("fisheye-equidistant", f_true))
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [2000, 2000]})
    _add_picture(g, "cam", "cal/fish", "geo/v1", heading=30.0, centre=[0, 0, 1.6], n=40, rng=rng, spread=99.0)
    g.camera_models["cal/fish"][2]["focalPx"] = [1.1 * f_true, 1.1 * f_true]
    g.add_factor(G.Factor("lens", "focal_prior", ["cal/fish"], 1.1 * f_true, 0.3 * f_true, "EXIF"))
    out = A.align(g, round="r1", solve_version=1)
    sol = out.solutions["cam"]
    assert SOL.validate(sol) == []
    assert sol["status"] == "converged-point"
    assert sol["camera"]["calibration"]["projection"] == "fisheye-equidistant"
    assert sol["camera"]["calibration"]["focalPx"][0] == pytest.approx(f_true, rel=5e-3)
    assert np.linalg.norm(np.array(sol["camera"]["pose"]["centreM"]) - [0, 0, 1.6]) < 0.05
    fs = [s["focalPx"] for s in out.paths["cam"].samples]
    assert min(fs) < f_true < max(fs)
    assert A._fov_focal(2000.0, 220.0, "fisheye-equidistant") < f_true < A._fov_focal(2000.0, 100.0,
                                                                                         "fisheye-equidistant")


def test_an_equirectangular_picture_has_no_path_and_its_pose_comes_out_within_sigma():
    """Test 12: a 360 picture. No path is walked (its focal length is its width over 2 pi); the pose is a point."""
    rng = np.random.default_rng(5)
    g = G.Graph()
    cal = _cal("equirectangular", 4000 / (2 * np.pi), size=(4000, 2000))
    g.camera_models["cal/360"] = ("camera_calibration", ["GPano"], cal)
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [4000, 2000]})
    _add_picture(g, "cam", "cal/360", "geo/v1", heading=0.0, centre=[3.0, -2.0, 1.7], n=30, rng=rng, spread=180.0)
    out = A.align(g, round="r1", solve_version=1)
    sol = out.solutions["cam"]
    assert SOL.validate(sol) == []
    assert out.paths["cam"] is None
    (cand,) = sol["candidates"]
    assert cand["representation"] == "point" and sol["status"] == "converged-point"
    err = np.array(cand["pose"]["centreM"]) - [3.0, -2.0, 1.7]
    sig = np.sqrt(np.diag(np.array(cand["covariance"]))[3:6])
    assert np.all(np.abs(err) < 4 * sig + 1e-4)


def test_one_lens_ambiguous_in_one_picture_is_decided_by_the_other():
    """Test 30: two pictures through one lens, the projection a choice of the calibration (pinhole or fisheye). The
    narrow picture fits either; the wide one only the fisheye. No hypothesis gives the two pictures different
    projections, and the wide picture decides both."""
    rng = np.random.default_rng(8)
    f = 1000.0 / np.radians(90.0)
    g = G.Graph()
    g.camera_models["cal/fisheye"] = ("camera_calibration", ["EXIF"], _cal("fisheye-equisolid", f))
    g.camera_models["cal/pinhole"] = ("camera_calibration", ["EXIF"], _cal("pinhole", f))
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [2000, 2000]})
    g.choices["choice/projection"] = (["the lens is sold as both"], {"kind": "model", "per": "cal/lens", "values": [
        {"id": "pinhole", "prior": 0.5}, {"id": "fisheye", "prior": 0.5}]})
    # the pixels are made through the fisheye; each picture's rows are written once per reading of the lens
    truth = {"wide": dict(heading=0.0, centre=[0, 0, 1.6], n=40, spread=85.0),
             "narrow": dict(heading=90.0, centre=[5, 0, 1.6], n=25, spread=12.0)}
    for cam, kw in truth.items():
        sub = G.Graph(camera_models=dict(g.camera_models))
        _add_picture(sub, cam, "cal/fisheye", "geo/v1", rng=rng, **kw)
        if cam not in g.nodes:
            g.add_node(sub.nodes[cam])
        for nid, node in sub.nodes.items():
            if nid != cam:
                g.add_node(node)
        for fct in sub.factors:
            if fct.type != "reprojection":
                g.add_factor(fct)
                continue
            for value, cal in (("fisheye", "cal/fisheye"), ("pinhole", "cal/pinhole")):
                g.add_factor(G.Factor(f"{fct.id}/{value}", "reprojection", fct.nodes, fct.measurement, fct.sigma,
                                      fct.source, camera={"calibration": cal, "imageGeometry": "geo/v1"},
                                      when={"choice/projection": value}))
    out = A.align(g, round="r1", solve_version=1, path=False)
    status = {h.assignment["choice/projection"]: h.status for h in out.hypotheses}
    assert status["fisheye"] == "active" and status["pinhole"] != "active"
    assert len(out.hypotheses) == 2          # one choice for the lens: never one projection per picture
    for cam in truth:
        assert out.solutions[cam]["camera"]["calibration"]["projection"] == "fisheye-equisolid"


def test_a_rotated_masked_crop_refuses_points_outside_its_mask_and_its_outline_moves_no_principal_point():
    """Test 13: the golden rotated, masked crop (a quarter turn, the corners cut). A pixel outside the mask is
    refused when it is added, and the pixels inside solve the camera. The mask is the picture's area only: nothing
    reads its outline as evidence of the principal point, and stage 3 leaves a turned picture's calibration as
    stated, even with its focal length free."""
    import json
    from pathlib import Path

    from tools.factorgraph import stage3 as S3

    gd = json.loads((Path(__file__).resolve().parent / "fixtures" / "cameras" / "golden_masked.json").read_text(
        encoding="utf-8"))
    cam = gd["camera"]
    g = G.Graph()
    g.camera_models["cal"] = ("camera_calibration", ["golden"], cam["calibration"])
    g.camera_models["geo"] = ("image_geometry", ["golden"], cam["imageGeometry"])
    c = np.asarray(cam["pose"]["centreM"], float)
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": cam["pose"]["R"], "c": (c + [0.05, -0.05, 0.02]).tolist()}))
    refused = 0
    for i, pt in enumerate(gd["points"]):
        g.add_node(G.Node(f"p{i}", "control_point", ["golden"], {"p": pt["worldM"]}))
        g.add_factor(G.Factor(f"p{i}/at", "control_prior", [f"p{i}"], pt["worldM"], 1e-3, "golden"))
        f = G.Factor(f"r{i}", "reprojection", ["cam", f"p{i}"], pt["pixel"], 0.5, "golden",
                     camera={"calibration": "cal", "imageGeometry": "geo"})
        if pt["inPicture"]:
            g.add_factor(f)
        else:
            with pytest.raises(ValueError, match="outside the picture"):
                g.add_factor(f)
            refused += 1
    assert refused == 3
    sol = G.solve(g, max_iterations=200, marquardt=True)
    assert np.linalg.norm(sol.estimates["cam"]["c"] - c) < 1e-3
    g.free_focal = {"cal"}
    assert S3.run(g, force=True)[1] == {}
    sol = G.solve(g, max_iterations=200, marquardt=True)
    assert float(sol.estimates["cal"]["v"][0]) == pytest.approx(cam["calibration"]["focalPx"][0], rel=1e-4)


def test_a_fisheye_compared_under_two_projections_gives_one_verdict_in_angles_and_in_pixels():
    """Test 24: an equisolid fisheye's points solved as equisolid and as equidistant (and as a pinhole): the order
    of the fits is the same whether the residuals are read as pixels or as angles."""
    from tools.factorgraph import stage3 as S3

    rng = np.random.default_rng(13)
    f = 1000.0 / (2 * np.sin(np.radians(170.0) / 4))
    g = G.Graph()
    g.camera_models["cal/fish"] = ("camera_calibration", ["EXIF"], _cal("fisheye-equisolid", f))
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [2000, 2000]})
    _add_picture(g, "cam", "cal/fish", "geo/v1", heading=10.0, centre=[0, 0, 1.6], n=40, rng=rng, spread=80.0)
    ranked = S3.compare_projections(g, "cal/fish", ["fisheye-equidistant", "fisheye-equisolid", "pinhole"])
    assert ranked[0]["projection"] == "fisheye-equisolid"
    assert [r["projection"] for r in ranked] == [r["projection"] for r in sorted(ranked, key=lambda r: r["angleCost"])]
    assert ranked[0]["pixelCost"] < 0.5 * ranked[1]["pixelCost"]


def test_screenshots_of_a_model_with_no_geo_are_placed_in_project_coordinates():
    """Test 10: three cropped renders from a viewer whose origin is 12 m east and 5 m north of the project's and
    turned 30 degrees, one of them a plan view. The two perspective screenshots, through their crops, put the viewer's
    frame (``source_frame``) where it is; the plan comes out orthographic with its scale, its position along its
    view free with no range. No geo node is made."""
    from tools.factorgraph import lm, runs

    rng = np.random.default_rng(21)
    tie_true = runs.tie_value(lm.so3_exp(np.radians([0.0, 0.0, 30.0])), [12.0, 5.0, 0.0], 1.0)
    pts = rng.uniform([-10, -10, 0], [10, 10, 12], (24, 3))
    g = G.Graph()
    g.add_node(G.Node("frame/viewer", "source_frame", ["viewer origin"], {"v": [0, 0, 0.3, 10.0, 3.0, 0.0, 0.0]}))
    for i, p in enumerate(pts):
        g.add_node(G.Node(f"p{i}", "control_point", ["model"], {"p": p.tolist()}))
        g.add_factor(G.Factor(f"p{i}/at", "control_prior", [f"p{i}"], p.tolist(), 1e-3, "model"))
    persp = _cal("pinhole", 900.0, size=(1600, 1200))
    g.camera_models["cal/view"] = ("camera_calibration", ["viewer"], persp)
    g.camera_models["geo/crop"] = ("image_geometry", ["screenshot"], {
        "ops": [{"op": "crop", "originPx": [200, 100], "sizePx": [1200, 1000]}], "sizePx": [1200, 1000]})
    plan = {"id": "plan", "projection": "orthographic", "sensorPx": [1600, 1200], "principalPx": [800.0, 600.0],
            "distortion": {"model": "none", "coeffs": []}, "pixelsPerMetre": [40.0, 40.0]}
    g.camera_models["cal/plan"] = ("camera_calibration", ["viewer"], dict(plan, pixelsPerMetre=[44.0, 44.0]))
    g.camera_models["geo/plan"] = ("image_geometry", ["screenshot"], {"ops": [], "sizePx": [1600, 1200]})
    down = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    views = {"shot0": (persp, "cal/view", "geo/crop", _look(20.0), np.array([-6.0, -30.0, 5.0])),
             "shot1": (persp, "cal/view", "geo/crop", _look(-70.0), np.array([32.0, -4.0, 7.0])),
             "plan": (plan, "cal/plan", "geo/plan", down, np.array([0.0, 0.0, 60.0]))}
    for cam, (calib, cal, geo, R, c) in views.items():
        geom = g.camera_models[geo][2]
        Amap, size, _ = G._sensor_to_working(g, cal, geo)
        model = CM.Camera({"calibration": calib, "imageGeometry": geom}, Amap, size, R, c)
        g.add_node(G.Node(cam, "camera_pose", ["start"], {"R": R.tolist(), "c": (c + [0.5, -0.4, 0.3]).tolist()}))
        for i, p in enumerate(pts):
            uv, seen = model.project(p)
            if seen[0] and model.in_picture(uv)[0]:
                g.add_factor(G.Factor(f"{cam}/r{i}", "reprojection", [cam, f"p{i}"],
                                      (uv[0] + rng.normal(0, 0.3, 2)).tolist(), 0.5, "screenshot",
                                      camera={"calibration": cal, "imageGeometry": geo}))
        if cam != "plan":
            Rt, t, s = runs.tie_parts(tie_true)
            g.add_factor(G.Factor(f"{cam}/saved", "stated_pose", [cam, "frame/viewer"],
                                  {"R": (Rt.T @ R).tolist(), "c": (Rt.T @ (c - t) / s).tolist()}, [0.002, 0.05],
                                  "viewer saved camera", kind="measurement"))
    g.free_focal = {"cal/plan"}
    out = A.align(g, round="r1", solve_version=1, path=False)
    v = np.asarray(out.hypotheses[0].solution.estimates["frame/viewer"]["v"])
    assert np.allclose(v[3:6], [12.0, 5.0, 0.0], atol=0.05) and np.allclose(v[:3], tie_true[:3], atol=2e-3)
    assert not any(n.type == "geo" for n in g.nodes.values())
    sol = out.solutions["plan"]
    assert SOL.validate(sol) == []
    assert sol["camera"]["calibration"]["pixelsPerMetre"][0] == pytest.approx(40.0, rel=2e-3)
    (along,) = sol["candidates"][0]["free"]
    assert along["range"] is None and abs(along["vector"][5]) > 0.99      # the centre's z: along its view
    for cam in ("shot0", "shot1"):
        assert np.linalg.norm(np.array(out.solutions[cam]["camera"]["pose"]["centreM"]) - views[cam][4]) < 0.05


def test_a_cubemap_picture_has_no_path_and_its_pose_comes_out_within_sigma():
    """P3: a cubemap (cameras 1.3), a 6 x 1 strip of 90 degree faces, with points all round. No path is walked (each
    face's focal length is half its side); the pose is a point, within its sigma."""
    rng = np.random.default_rng(9)
    g = G.Graph()
    cal = _cal("cubemap", 500.0, size=(6000, 1000))
    cal["principalPx"] = [500.0, 500.0]
    g.camera_models["cal/cube"] = ("camera_calibration", ["stated"], cal)
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [6000, 1000]})
    _add_picture(g, "cam", "cal/cube", "geo/v1", heading=20.0, centre=[3.0, -2.0, 1.7], n=36, rng=rng, spread=180.0)
    faces = {int(f.measurement[0] // 1000) for f in g.factors if f.type == "reprojection"}
    assert len(faces) >= 5, faces
    out = A.align(g, round="r1", solve_version=1)
    sol = out.solutions["cam"]
    assert SOL.validate(sol) == []
    assert out.paths["cam"] is None
    (cand,) = sol["candidates"]
    assert cand["representation"] == "point" and sol["status"] == "converged-point"
    err = np.array(cand["pose"]["centreM"]) - [3.0, -2.0, 1.7]
    sig = np.sqrt(np.diag(np.array(cand["covariance"]))[3:6])
    assert np.all(np.abs(err) < 4 * sig + 1e-4)


def test_a_cubemap_pixel_near_a_face_edge_is_measured_on_its_own_face():
    """A point seen just inside the front face's right edge, the camera turned 2 degrees so the projection puts it on
    the right face: the error is taken on the face it was seen on (a few tens of pixels), not across the strip (a
    whole face, 1000 px). Can fail: through the plain projection the error is the face's width."""
    g = G.Graph()
    cal = _cal("cubemap", 500.0, size=(6000, 1000))
    cal["principalPx"] = [500.0, 500.0]
    g.camera_models["cal/cube"] = ("camera_calibration", ["stated"], cal)
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [6000, 1000]})
    p = np.array([0.98, 0.1, 1.0]) * 10.0                    # camera frame = world frame at the origin
    seen = CM.Camera({"calibration": cal, "imageGeometry": g.camera_models["geo/v1"][2]}, np.eye(3), (6000, 1000),
                     np.eye(3), np.zeros(3))
    uv = seen.project(p)[0][0]
    assert uv[0] < 1000.0                                    # the front face, near its right edge
    a = np.radians(2.0)
    turn = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])   # 2 degrees to the left
    moved = CM.Camera({"calibration": cal, "imageGeometry": g.camera_models["geo/v1"][2]}, np.eye(3), (6000, 1000),
                      turn, np.zeros(3))
    assert moved.project(p)[0][0][0] > 1000.0                # the plain projection lands on the right face
    fn = G._reprojection_model_fn(g, "cal/cube", "geo/v1", uv, False)
    e, _ = fn([(turn, np.zeros(3)), p], False)
    assert 5.0 < np.linalg.norm(e) < 60.0


def test_a_rig_places_its_back_lens_from_the_front_lens():
    """P3 rigs (factor-graph ``rig_offset``): a dual-fisheye camera, the back lens turned half round and 30 mm
    behind the front. The front sees 30 points; the back sees 2, too few to place it alone. Tied by the rig, the back
    comes out where the rig puts it. Can fail: with the offset's centre 0.5 m wrong, the back lens follows the wrong
    offset, not the truth."""
    rng = np.random.default_rng(4)
    f = 1000.0 / np.radians(95.0)

    def rig_graph(offset_c):
        g = G.Graph()
        g.camera_models["cal/front"] = ("camera_calibration", ["stated"], _cal("fisheye-equidistant", f))
        g.camera_models["cal/back"] = ("camera_calibration", ["stated"], _cal("fisheye-equidistant", f))
        g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [2000, 2000]})
        _add_picture(g, "front", "cal/front", "geo/v1", heading=0.0, centre=[0.0, 0.0, 1.6], n=30,
                     rng=np.random.default_rng(4), spread=85.0)
        Rf, Rb = _look(0.0), _look(180.0)
        cb = np.array([0.0, 0.0, 1.6]) + Rf @ np.array([0.0, 0.0, -0.03])
        _add_picture(g, "back", "cal/back", "geo/v1", heading=180.0, centre=cb.tolist(), n=2,
                     rng=np.random.default_rng(5), spread=85.0)
        g.add_factor(G.Factor("rig", "rig_offset", ["front", "back"], {"R": (Rf.T @ Rb).tolist(), "c": offset_c},
                              [0.002, 0.001], "the rig's own calibration", kind="measurement"))
        return g, Rb, cb

    g, Rb, cb = rig_graph([0.0, 0.0, -0.03])
    est = G.solve(g).estimates["back"]
    assert np.linalg.norm(np.asarray(est["c"]) - cb) < 0.01, est["c"]
    assert np.degrees(np.arccos(np.clip((np.trace(np.asarray(est["R"]).T @ Rb) - 1) / 2, -1, 1))) < 0.2
    wrong, _, _ = rig_graph([0.0, 0.0, -0.53])
    moved = np.asarray(G.solve(wrong).estimates["back"]["c"])
    assert np.linalg.norm(moved - cb) > 0.3, "the back lens follows the rig's offset"
