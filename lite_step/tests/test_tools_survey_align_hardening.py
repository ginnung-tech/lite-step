"""Regression tests for perspective alignment hardening in tools.survey."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
cv2 = pytest.importorskip("cv2")
# the ray caster needs no extra package: without embreex or Open3D it casts rays with NumPy

from tools.survey import PerspectiveCamera, check_vertical_scale, refine_perspective_silhouette  # noqa: E402
from tools.survey.raycast import Raycaster  # noqa: E402
from tools.survey.intake import (  # noqa: E402
    add_partials,
    add_source,
    check_points,
    fit_points,
    pose_label,
    pose_warnings,
    sky_overlap,
)
from tools.survey.scene import Scene  # noqa: E402

NOW = "2026-11-28T19:00:00Z"


def _box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float32)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]
    return v, np.array(f, dtype=np.int32)


def _tower_scene() -> Scene:
    return Scene.from_meshes([
        ("G-BASE", "member:base", "IfcWall", *_box(-4.0, -2.0, 0.0, 4.0, 2.0, 12.0)),
        ("G-TOP", "member:top", "IfcWall", *_box(-2.0, -1.5, 12.0, 2.0, 1.5, 22.0)),
        ("G-SPIRE", "member:spire", "IfcMember", *_box(-0.4, -0.4, 22.0, 0.4, 0.4, 28.0)),
    ])


def test_uniform_vertical_shift_into_sky_fails_sky_gate(tmp_path):
    cam = PerspectiveCamera.look_at((-45.0, 0.0, 8.0), (0.0, 0.0, 14.0), 50.0, 300, 500)
    sc = _tower_scene()
    hit = Raycaster(sc).render(cam).hit
    img = np.zeros((500, 300, 3), np.uint8)
    img[...] = (230, 160, 90)  # clear blue sky (BGR)
    img[hit] = (140, 150, 160)
    pic = tmp_path / "tower.png"
    cv2.imwrite(str(pic), img)
    src = add_source(tmp_path, pic, kind="photo", title="Tower", now=NOW)

    world = [
        [-4.0, 2.0, 12.0], [-4.0, -2.0, 12.0], [4.0, 2.0, 12.0],
        [-2.0, 1.5, 22.0], [-2.0, -1.5, 22.0], [0.4, 0.4, 28.0],
    ]
    good_px = cam.project(world)
    # Shift ALL clicks uniformly upward by 35 px (matches v19 bug: check_points sees 0 disagreement)
    shifted_pts = [{"px": [float(x), float(y - 35.0)], "world": w} for (x, y), w in zip(good_px, world)]
    assert check_points(shifted_pts, 300, 500) is None

    res = fit_points(tmp_path, src["id"], shifted_pts, now=NOW, scene=sc)
    assert res["fit"] == "failed"
    cam_entry = json.loads((tmp_path / "survey/cameras.json").read_text())["cameras"][-1]
    assert cam_entry["skyOverlap"]["apexGapPx"] > 12.0
    assert cam_entry["skyOverlap"]["modelInSky"] > 0.08

    # Corrected points clear both outline and skyOverlap gates cleanly
    ok_pts = [{"px": [float(x), float(y)], "world": w} for (x, y), w in zip(good_px, world)]
    res_ok = fit_points(tmp_path, src["id"], ok_pts, now=NOW, scene=sc)
    assert res_ok["fit"] == "passed"
    in_sky, gap = sky_overlap(img, hit)
    assert in_sky == 0.0 and gap == 0.0


def test_pose_label_and_warnings_surface_z_pitch_fov():
    cam = PerspectiveCamera.look_at((-200.0, 30.0, -40.0), (0.0, 0.0, 100.0), 65.0, 800, 1200).to_contract()
    lbl = pose_label(cam)
    assert lbl.startswith("seen from the west, ")
    assert "Z -40 m" in lbl and "vFoV 65deg" in lbl and "below ground" in lbl
    warns = pose_warnings(cam)
    assert any("below z = -5 m" in w for w in warns)


def test_add_partials_defaults_to_latest_passed_camera_version(tmp_path):
    pic = tmp_path / "p.png"
    cv2.imwrite(str(pic), np.full((200, 200, 3), 200, np.uint8))
    add_source(tmp_path, pic, kind="photo", title="P", now=NOW, source_id="v99")
    s = tmp_path / "survey"
    (s / "cameras.json").write_text(json.dumps({
        "version": "1.2",
        "cameras": [
            {"source": "v99", "version": 1, "gate": "failed", "camera": {}},
            {"source": "v99", "version": 2, "gate": "passed", "camera": {}},
            {"source": "v99", "version": 3, "gate": "failed", "camera": {}},
            {"source": "v99", "version": 4, "gate": "passed", "camera": {}},
        ],
    }))
    shots = add_partials(tmp_path, "v99", [{"name": "full", "box": [10, 10, 180, 180], "purpose": "full"}])
    assert shots[0]["cameraVersion"] == 4


def test_check_vertical_scale_catches_non_monotonic_tier_jump():
    # Clean realistic perspective shrinks or stays steady going up
    w_ok = [[0, 0, 100], [0, 0, 200], [0, 0, 300]]
    p_ok = [[100, 900], [100, 600], [100, 320]]
    assert check_vertical_scale(w_ok, p_ok) is None
    # Mislabeled upper crown jumping 2x in px/m triggers diagnostic
    p_bad = [[100, 900], [100, 750], [100, 400]]
    res = check_vertical_scale(w_ok, p_bad)
    assert res is not None and res["ratio"] > 1.8


def test_check_face_rotations_recovers_swapped_rectangular_faces():
    from tools.survey.intake import check_face_rotations

    sc = _tower_scene()  # wide along X (-4..4), narrow along Y (-2..2)
    cam = PerspectiveCamera.look_at((-45.0, 0.0, 8.0), (0.0, 0.0, 14.0), 50.0, 300, 500)
    hit = Raycaster(sc).render(cam).hit
    img = np.zeros((500, 300, 3), np.uint8)
    img[...] = (230, 160, 90)
    img[hit] = (140, 150, 160)
    world_true = np.array([
        [-4.0, 2.0, 12.0], [-4.0, -2.0, 12.0], [4.0, 2.0, 12.0],
        [-2.0, 1.5, 22.0], [-2.0, -1.5, 22.0], [0.4, 0.4, 28.0],
    ])
    px = cam.project(world_true)
    # Swap world corners by -90 deg (simulating misidentifying West face as South face)
    swapped = np.column_stack([world_true[:, 1], -world_true[:, 0], world_true[:, 2]])
    rots = check_face_rotations(swapped, px, 300, 500, sc, img)
    best = max(rots, key=lambda r: r["outline"] - 0.5 * r["sky"])
    assert best["rotDeg"] in (90, 270) and best["outline"] > 0.90


def test_refine_perspective_silhouette_preserves_principal_point():
    sc = _tower_scene()
    cam_base = PerspectiveCamera.look_at((-45.0, 0.0, 8.0), (0.0, 0.0, 14.0), 50.0, 300, 500)
    pp = (148.0, 252.0)
    cam_true = PerspectiveCamera(cam_base.position, cam_base.direction, cam_base.up,
                                 50.0, 300, 500, principal_point=pp)
    hit = Raycaster(sc).render(cam_true).hit
    outline = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    cam_off = PerspectiveCamera(cam_true.position, cam_true.direction, cam_true.up,
                                53.0, 300, 500, principal_point=pp)
    refined = refine_perspective_silhouette(cam_off, outline, sc, rounds=3)
    assert refined.principal_point == pp
    assert abs(refined.fov_v_deg - 50.0) < abs(cam_off.fov_v_deg - 50.0)


def test_sky_overlap_handles_separated_equal_height_towers():
    sc = Scene.from_meshes([
        ("G-T1", "member:t1", "IfcWall", *_box(-12.0, -2.0, 0.0, -8.0, 2.0, 24.0)),
        ("G-T2", "member:t2", "IfcWall", *_box(8.0, -2.0, 0.0, 12.0, 2.0, 24.0)),
    ])
    cam = PerspectiveCamera.look_at((0.0, -45.0, 12.0), (0.0, 0.0, 12.0), 50.0, 400, 300)
    hit = Raycaster(sc).render(cam).hit
    img = np.zeros((300, 400, 3), np.uint8)
    img[...] = (230, 160, 90)
    img[hit] = (140, 150, 160)
    in_sky, gap = sky_overlap(img, hit)
    assert in_sky == 0.0 and gap == 0.0

    # Shifted uniformly up by 20 px still catches the sky gap
    shifted = np.zeros_like(hit)
    shifted[:-20, :] = hit[20:, :]
    _, gap_shifted = sky_overlap(img, shifted)
    assert gap_shifted > 12.0


def test_check_vertical_scale_normalizes_downward_viewing_geometry():
    cam = PerspectiveCamera.look_at((0.0, -10.0, 30.0), (0.0, 0.0, 10.0), 60.0, 400, 600)
    world = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0], [0.0, 0.0, 20.0]])
    px = cam.project(world)
    # Without camera context, upper-to-lower span growth exceeds 1.18 purely due to downward geometry
    raw = check_vertical_scale(world, px)
    assert raw is not None and raw["ratio"] > 2.0
    # Normalized against the camera projection, exact points pass cleanly
    assert check_vertical_scale(world, px, camera=cam) is None
    # A genuine label/click error still fails even when normalized
    px_bad = px.copy()
    px_bad[2, 1] -= 45.0
    flagged = check_vertical_scale(world, px_bad, camera=cam)
    assert flagged is not None and flagged["normalizedRatio"] > 1.18

