"""Stage 3 of the staged alignment (``tools/factorgraph/stage3.py``): an unknown beyond the focal length is kept only
when the residuals ask for it, by BIC and by held-out picture regions (spec "Camera models and staged alignment",
stage 3, test 8)."""

from __future__ import annotations

import numpy as np
import pytest

from tools.factorgraph import document as DOC
from tools.factorgraph import graph as G
from tools.factorgraph import stage3 as S3

DOC.register_all()


def _look(heading_deg: float) -> np.ndarray:
    h = np.radians(heading_deg)
    z = np.array([np.sin(h), np.cos(h), 0.0])
    x = np.array([np.cos(h), -np.sin(h), 0.0])
    return np.column_stack([x, np.cross(z, x), z])


def _scene(*, shift=(0.0, 0.0), k1=0.0, noise=0.3, warp=None):
    """One camera at the origin looking along +y at 80 control points in depth, its pixels made through a principal
    point moved by ``shift`` and radial distortion ``k1``, read through a calibration stating a centred principal
    point, no distortion and a focal length 8 % long."""
    rng = np.random.default_rng(11)
    pts = rng.uniform([-12, 15, -8], [12, 60, 9], (80, 3))
    R, c = _look(0.0), np.zeros(3)
    g = G.Graph()
    g.camera_models["cal/lens"] = ("camera_calibration", ["EXIF"], {
        "id": "lens", "projection": "pinhole", "sensorPx": [1600, 1200], "principalPx": [800.0, 600.0],
        "distortion": {"model": "none", "coeffs": []}, "focalPx": [1080.0, 1080.0]})
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": [], "sizePx": [1600, 1200]})
    K = [[1080.0, 0, 800.0], [0, 1080.0, 600.0], [0, 0, 1]]
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": R.tolist(), "c": [0.2, -0.4, 0.1]}))
    for i, p in enumerate(pts):
        q = R.T @ (p - c)
        x, y = q[0] / q[2], q[1] / q[2]
        if warp is not None:
            w = np.asarray(warp, float) @ np.array([x, y, 1.0])
            x, y = w[0] / w[2], w[1] / w[2]
        d = 1.0 + k1 * (x * x + y * y)
        uv = np.array([1000.0 * x * d + 800.0 + shift[0], 1000.0 * y * d + 600.0 + shift[1]]) + rng.normal(0, noise, 2)
        g.add_node(G.Node(f"p{i}", "control_point", ["model"], {"p": p.tolist()}))
        g.add_factor(G.Factor(f"cp{i}", "control_prior", [f"p{i}"], p.tolist(), 1e-3, "test"))
        g.add_factor(G.Factor(f"r{i}", "reprojection", ["cam", f"p{i}"], uv.tolist(), 0.5, "test", K=K,
                              camera={"calibration": "cal/lens", "imageGeometry": "geo/v1"}))
    g.free_focal = {"cal/lens"}
    return g


def _corrected(pitch_deg=20.0, seed=4, crop=(0.0, 0.0)):
    """Test 8's photo: tilted up 20 degrees at a facade, its verticals straightened (a level camera whose principal
    point sits f tan(20) below the picture's centre), stood on the lower of two decks a caption names."""
    rng = np.random.default_rng(seed)
    c, R = np.array([0.0, 0.0, 1.5]), _look(0.0)
    cy = 600.0 + 1000.0 * np.tan(np.radians(pitch_deg))
    g = G.Graph()
    g.camera_models["cal/lens"] = ("camera_calibration", ["EXIF"], {
        "id": "lens", "projection": "pinhole", "sensorPx": [1600, 1200], "principalPx": [800.0, 600.0],
        "distortion": {"model": "none", "coeffs": []}, "focalPx": [1050.0, 1050.0]})
    ox, oy = crop
    size = [int(1600 - 2 * ox), int(1200 - oy)]
    ops = [{"op": "crop", "originPx": [ox, oy], "sizePx": size}] if ox or oy else []
    g.camera_models["geo/v1"] = ("image_geometry", ["none"], {"ops": ops, "sizePx": size})
    g.choices["choice/place"] = (["caption names two decks"], {"kind": "place", "per": "cam", "values": [
        {"id": "upper", "prior": 0.5}, {"id": "lower", "prior": 0.5}]})
    K = [[1050.0, 0, 800.0 - ox], [0, 1050.0, 600.0 - oy], [0, 0, 1]]
    g.add_node(G.Node("cam", "camera_pose", ["start"], {"R": R.tolist(), "c": [0.5, 0.5, 4.0]}))
    i = 0
    while i < 30:           # 30 points of the facade the picture holds
        p = rng.uniform([-10, 25, 0], [10, 40, 40])
        q = R.T @ (p - c)
        uv = np.array([1000.0 * q[0] / q[2] + 800.0 - ox, 1000.0 * q[1] / q[2] + cy - oy]) + rng.normal(0, 0.5, 2)
        if not (0.0 <= uv[0] <= size[0] and 0.0 <= uv[1] <= size[1]):
            continue            # out of the picture: not seen in it
        g.add_node(G.Node(f"p{i}", "control_point", ["model"], {"p": p.tolist()}))
        g.add_factor(G.Factor(f"cp{i}", "control_prior", [f"p{i}"], p.tolist(), 0.02, "test"))
        g.add_factor(G.Factor(f"r{i}", "reprojection", ["cam", f"p{i}"], uv.tolist(), 1.0, "test", K=K,
                              camera={"calibration": "cal/lens", "imageGeometry": "geo/v1"}))
        i += 1
    g.add_factor(G.Factor("lens", "focal_prior", ["cal/lens"], 1050.0, 100.0, "EXIF"))
    sq = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
    for name, z in (("upper", [5.9, 6.1]), ("lower", [1.4, 1.6])):
        g.add_factor(G.Factor(f"deck-{name}", "place_region", ["cam"], {
            "shape": "polygon", "provenance": "caption", "z": z, "outline": sq}, 0.05, "test",
            when={"choice/place": name}))
    return g


def test_a_perspective_corrected_photo_keeps_the_principal_point_and_gets_its_deck_back():
    """Test 8: without stage 3 the straightened photo's pose bends to the upper deck and the lower, true one is
    turned away; stage 3 (on the evidence both decks share) keeps the principal point and turns distortion away,
    and stages 1 and 2 run again bring the lower deck back as the one point."""
    from tools.factorgraph import alignment as A

    before = A.align(_corrected(), round="r1", solve_version=1, stage3_tests=False)
    status = {h.assignment["choice/place"]: h.status for h in before.hypotheses}
    assert status == {"upper": "active", "lower": "dormant"} and before.solutions["cam"]["status"] == "inconsistent"
    out = A.align(_corrected(), round="r1", solve_version=1)
    status = {h.assignment["choice/place"]: h.status for h in out.hypotheses}
    assert status == {"upper": "dormant", "lower": "active"}
    sol = out.solutions["cam"]
    assert sol["status"] == "converged-point"
    model = sol["candidates"][0]["cameraModel"]
    assert model["kept"] == ["principalPoint"]
    assert {t["unknown"]: t["kept"] for t in model["tested"]} == {"principalPoint": True, "aspect": False,
                                                                  "distortion": False}
    assert np.linalg.norm(np.array(sol["camera"]["pose"]["centreM"]) - [0.0, 0.0, 1.5]) < 0.3
    assert sol["camera"]["calibration"]["principalPx"][1] == pytest.approx(600.0 + 1000.0 * np.tan(np.radians(20)),
                                                                           rel=0.02)


def test_a_cropped_corrected_photo_misfit_under_every_reading_still_gets_its_deck_back():
    """Test 21: the corrected photo also cropped (the top 150 px and 200 px a side). Without stage 3 no deck fits
    (the camera is inconsistent under its best one); stage 3 runs on what both decks share, not on any one
    candidate, so it still keeps the principal point, and the stages run again recover the true deck."""
    from tools.factorgraph import alignment as A

    before = A.align(_corrected(crop=(200.0, 150.0)), round="r1", solve_version=1, stage3_tests=False)
    assert before.solutions["cam"]["status"] == "inconsistent"
    out = A.align(_corrected(crop=(200.0, 150.0)), round="r1", solve_version=1)
    assert {h.assignment["choice/place"]: h.status for h in out.hypotheses} == {"upper": "dormant", "lower": "active"}
    sol = out.solutions["cam"]
    assert sol["status"] == "converged-point" and sol["candidates"][0]["cameraModel"]["kept"] == ["principalPoint"]
    assert np.linalg.norm(np.array(sol["camera"]["pose"]["centreM"]) - [0.0, 0.0, 1.5]) < 0.3


def test_a_clean_picture_keeps_no_unknown_beyond_the_focal_length():
    kept, tested, _ = S3.test_unknowns(_scene(), "cal/lens")
    assert kept == []
    assert [t["unknown"] for t in tested] == list(S3.ORDER)
    assert all(not t["kept"] and t["deltaBic"] > S3.BIC_PAYS for t in tested)


def test_a_shifted_principal_point_is_kept_and_found():
    """Test 8: a perspective-corrected picture (its principal point moved 40 px right, 30 px up) keeps the principal
    point, by BIC and held-out regions, and finds the shift; the aspect and distortion are tested and turned away."""
    g = _scene(shift=(40.0, -30.0))
    kept, tested, g3 = S3.test_unknowns(g, "cal/lens")
    assert kept == ["principalPoint"]
    pp = tested[0]
    assert pp["kept"] and pp["test"] == "held-out" and pp["deltaBic"] < -100 and pp["heldOutCost"] >= 0
    assert [t["kept"] for t in tested[1:]] == [False, False]
    sol = G.solve(g3, max_iterations=200, marquardt=True)
    cal = S3.calibration(g3, "cal/lens", sol)
    assert cal["principalPx"] == pytest.approx([840.0, 570.0], abs=2.0)
    assert cal["focalPx"][0] == pytest.approx(1000.0, rel=5e-3)
    assert cal["distortion"] == {"model": "none", "coeffs": []}


def test_radial_distortion_is_kept_and_written_as_brown_conrady():
    g = _scene(k1=-0.08)
    kept, tested, g3 = S3.test_unknowns(g, "cal/lens")
    assert "distortion" in kept and "principalPoint" not in kept
    sol = G.solve(g3, max_iterations=200, marquardt=True)
    cal = S3.calibration(g3, "cal/lens", sol)
    assert cal["distortion"]["model"] == "brown-conrady"
    assert cal["distortion"]["coeffs"][0] == pytest.approx(-0.08, abs=0.01)


def test_a_calibration_no_pixel_reads_is_refused():
    g = _scene()
    g.camera_models["cal/other"] = g.camera_models["cal/lens"]
    with pytest.raises(ValueError, match="no pixel"):
        S3.test_unknowns(g, "cal/other")
    with pytest.raises(ValueError, match="no calibration"):
        S3.test_unknowns(g, "cal/none")


def test_align_runs_stage3_where_the_residuals_ask_and_writes_what_it_kept():
    from tools.cameras import solution as SOL
    from tools.factorgraph import alignment as A

    sol = A.align(_scene(shift=(40.0, -30.0)), round="r1", solve_version=1).solutions["cam"]
    assert SOL.validate(sol) == []
    model = sol["candidates"][0]["cameraModel"]
    assert model["kept"] == ["principalPoint"] and [t["unknown"] for t in model["tested"]] == list(S3.ORDER)
    assert sol["camera"]["calibration"]["principalPx"] == pytest.approx([840.0, 570.0], abs=2.0)
    assert np.linalg.norm(np.array(sol["camera"]["pose"]["centreM"])) < 0.05
    # a picture that fits as its sigmas say is not asked: nothing tested
    clean = A.align(_scene(), round="r1", solve_version=1).solutions["cam"]["candidates"][0]["cameraModel"]
    assert clean["kept"] == [] and clean["tested"] == []
    forced = A.align(_scene(), round="r1", solve_version=1, stage3_tests=True).solutions["cam"]
    assert [t["kept"] for t in forced["candidates"][0]["cameraModel"]["tested"]] == [False, False, False]


def test_a_general_warp_is_an_effective_projective_camera_whose_split_is_free():
    """Tests 9 and 22: a homography that is no named edit, in a deep scene. The camera is solved as an effective
    projective camera that reprojects the points to their noise; its centre is a point, and its rotation and focal
    length (which trade with the warp) are free directions with no range, never one chosen value."""
    from tools.cameras import solution as SOL
    from tools.factorgraph import alignment as A

    warp = [[1.02, 0.03, 0.01], [0.01, 0.97, -0.02], [0.06, -0.05, 1.0]]
    g = _scene(warp=warp)
    out = A.align(g, round="r1", solve_version=1)
    sol = out.solutions["cam"]
    assert SOL.validate(sol) == []
    (cand,) = sol["candidates"]
    model = cand["cameraModel"]
    assert model["kept"] == ["projective"]
    assert [t["unknown"] for t in model["tested"] if t["kept"]] == ["projective"]
    assert model["imageGeometry"]["ops"][-1]["op"] == "warp"
    rows = [x for r in out.hypotheses[0].solution.residuals if r.get("type") == "reprojection" for x in r["whitened"]]
    assert 0.5 * np.sqrt(np.mean(np.square(rows))) < 0.4          # the 0.3 px noise, not the warp
    assert cand["representation"] == "region" and len(cand["free"]) == 4
    assert all(d["range"] is None and max(abs(v) for v in d["vector"][3:6]) < 1e-6 for d in cand["free"])
    assert np.linalg.norm(np.array(sol["camera"]["pose"]["centreM"])) < 0.05


def test_reopening_runs_stage3_again_under_the_best_hypothesis_and_records_each_pass():
    """Spec "Reopening": after the hypotheses are weighed, stage 3 runs again under the best active one, with its own
    placing evidence; the stages settle when a pass keeps no new unknown (test 21's photo: settled after one)."""
    from tools.factorgraph import alignment as A

    out = A.align(_corrected(crop=(200.0, 150.0)), round="r1", solve_version=1)
    assert out.passes[0]["pass"] == 0 and out.passes[0]["kept"] == {"cal/lens": ["principalPoint"]}
    assert [p["active"] for p in out.passes][-1] == [h.id for h in out.hypotheses if h.status == "active"]
    assert out.solutions["cam"]["status"] == "converged-point"


def test_a_camera_that_has_not_settled_after_three_reopenings_is_non_converged(monkeypatch):
    """Spec "Reopening": a camera that has not settled after 3 reopenings is non-converged, each pass's unknowns and
    candidates listed. A stage 3 that keeps another unknown on every pass never settles. Can fail: with no cap the
    loop would run on, and with no check the camera would keep its converged status."""
    from tools.factorgraph import alignment as A

    real = S3.run
    calls = []

    def growing(graph, **kw):
        g, tests = real(graph, **kw)
        if kw.get("assignment"):
            calls.append(1)
            flip = ["principalPoint", "aspect"] if len(calls) % 2 else ["principalPoint", "distortion"]
            tests = {"cal/lens": {"kept": flip, "tested": [], "asked": 0.0}}
        return g, tests

    monkeypatch.setattr(S3, "run", growing)
    out = A.align(_corrected(crop=(200.0, 150.0)), round="r1", solve_version=1)
    assert len(calls) == A.REOPEN_CAP
    assert len(out.passes) == A.REOPEN_CAP + 1
    sol = out.solutions["cam"]
    assert sol["status"] == "non-converged"
    assert sol["stoppedAt"]["stage"] == 3 and "3 reopenings without settling" in sol["stoppedAt"]["why"]
    assert sol["limit"]["kind"] == "reopenings"
    assert "pass 3 kept" in sol["stoppedAt"]["why"]
