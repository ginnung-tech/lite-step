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
