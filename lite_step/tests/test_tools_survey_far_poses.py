"""A candidate camera far outside the scene is refused before it is rendered (tools.survey.intake).

The margin is measured from the model's bounding box: ten box diagonals, and never less than 30 m. When every
candidate is refused, the camera's reason and the align question say that no plausible pose was found.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
cv2 = pytest.importorskip("cv2")
# the ray caster needs no extra package: without embreex or Open3D it casts rays with NumPy

import tools.survey.raycast as raycast_module  # noqa: E402
from tools.survey import PerspectiveCamera  # noqa: E402
from tools.survey.intake import (  # noqa: E402
    add_source,
    candidate_poses,
    distance_to_box,
    far_pose_margin,
    fit_points,
    scene_box,
)
from tools.survey.scene import Scene  # noqa: E402

NOW = "2026-12-03T12:00:00Z"
W, H = 400, 300


def _box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float32)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]
    return v, np.array(f, dtype=np.int32)


def _scene(size) -> Scene:
    """One box centred on the origin in plan, standing on z = 0."""
    sx, sy, sz = size
    return Scene.from_meshes([("G-BOX", "member:box", "IfcWall", *_box(-sx / 2, -sy / 2, 0.0, sx / 2, sy / 2, sz))])


def _world(size) -> np.ndarray:
    """Six points on the box, spread in depth."""
    sx, sy, sz = size
    return np.array([[-sx / 2, -sy / 2, 0], [sx / 2, -sy / 2, 0], [sx / 2, sy / 2, sz], [-sx / 2, sy / 2, sz],
                     [sx / 2, -sy / 2, sz], [-sx / 2, -sy / 2, sz / 2]], dtype=float)


def _points(world, cam):
    return [{"px": q.tolist(), "world": X.tolist(), "by": "heimdal"} for X, q in zip(world, cam.project(world))]


def _camera_off_the_east_face(size, standoff_m: float) -> PerspectiveCamera:
    """Looking back at the box from `standoff_m` beyond its +X face, level with its middle: the eye's distance to
    the box is the standoff exactly."""
    sx, _, sz = size
    return PerspectiveCamera.look_at((sx / 2 + standoff_m, 0.0, sz / 2), (0.0, 0.0, sz / 2), 12.0, W, H)


@pytest.fixture
def renders(monkeypatch):
    """The real renderer, counting what it is asked to render: every render goes through `sensor.look`, which tells
    its watchers each camera sensed."""
    from tools.survey import sensor

    seen: list[PerspectiveCamera] = []

    def count(_label, cams):
        seen.extend(cams)

    sensor.watch(count)
    yield seen
    sensor.unwatch(count)


def _candidates(tmp_path, size, cam, name):
    pic = tmp_path / f"{name}.png"
    img = np.full((H, W, 3), 200, np.uint8)
    cv2.imwrite(str(pic), img)
    src = add_source(tmp_path, pic, kind="photo", title=name, now=NOW)
    refused: list[dict] = []
    options = candidate_poses(tmp_path, src["id"], img, _points(_world(size), cam), [], _scene(size),
                              camera_version=2, refused=refused)
    return options, refused


LARGE = (40.0, 20.0, 10.0)  # diagonal 45.8 m: the margin is ten diagonals, 458 m
SMALL = (1.0, 1.0, 2.0)  # diagonal 2.4 m: ten diagonals are 24 m, so the 30 m floor is the margin


@pytest.mark.parametrize("size, margin_m", [(LARGE, 458.26), (SMALL, 30.0)], ids=["ten-diagonals", "30m-floor"])
def test_a_candidate_just_inside_the_margin_is_kept_and_one_just_outside_is_refused(tmp_path, renders, caplog, size,
                                                                                    margin_m):
    assert far_pose_margin(scene_box(_scene(size))) == pytest.approx(margin_m, abs=0.01)

    inside, refused_inside = _candidates(tmp_path, size, _camera_off_the_east_face(size, 0.9 * margin_m),
                                         "inside")
    assert refused_inside == [] and len(inside) >= 1 and len(renders) >= 1
    eye = inside[0]["pose"]["camera"]["viewPoint"]
    assert distance_to_box(eye, scene_box(_scene(size))) == pytest.approx(0.9 * margin_m, rel=0.02)

    renders.clear()
    with caplog.at_level(logging.WARNING, logger="tools.survey.intake"):
        outside, refused_outside = _candidates(tmp_path, size, _camera_off_the_east_face(size, 1.1 * margin_m),
                                               "outside")
    assert outside == [] and renders == []  # refused before rendering
    assert len(refused_outside) >= 1
    assert all(r["distanceM"] > r["marginM"] == pytest.approx(margin_m, abs=0.01) for r in refused_outside)
    said = [r.getMessage() for r in caplog.records if "candidate pose refused" in r.getMessage()]
    assert len(said) == len(refused_outside)  # each refusal logged once
    assert f"{refused_outside[0]['distanceM']:.1f} m" in said[0] and f"{margin_m:.1f} m margin" in said[0]


def test_the_distance_is_from_the_box_not_from_its_centre(tmp_path, renders):
    long_model = (400.0, 6.0, 6.0)  # a long terrace: its far end is 200 m from its centre
    box = scene_box(_scene(long_model))
    margin = far_pose_margin(box)
    assert distance_to_box((195.0, 2.0, 3.0), box) == 0.0  # inside the model, at its far end
    assert distance_to_box((203.0, 0.0, 3.0), box) == pytest.approx(3.0)
    assert distance_to_box((203.0, 7.0, 3.0), box) == pytest.approx(5.0)  # 3 m and 4 m off two faces

    # off the model's south-east corner: within the margin of the box, and beyond it from the centre. Kept.
    standoff = 0.98 * margin
    eye = (200.0 + standoff * np.sqrt(0.5), -3.0 - standoff * np.sqrt(0.5), 3.0)
    assert distance_to_box(eye, box) == pytest.approx(standoff)
    assert np.linalg.norm(np.subtract(eye, (0.0, 0.0, 3.0))) > margin
    cam = PerspectiveCamera.look_at(eye, (0.0, 0.0, 3.0), 12.0, W, H)
    options, refused = _candidates(tmp_path, long_model, cam, "off-the-end")
    assert refused == [] and len(options) >= 1 and len(renders) >= 1


def test_when_every_candidate_is_refused_the_reason_and_the_question_say_no_plausible_pose(tmp_path, renders):
    size = LARGE
    scene = _scene(size)
    # the picture: the model seen from nearby
    near = PerspectiveCamera.look_at((60.0, -45.0, 18.0), (0.0, 0.0, 5.0), 50.0, W, H)
    img = np.zeros((H, W, 3), np.uint8)
    img[...] = (230, 160, 90)
    img[raycast_module.Raycaster(scene).render(near).hit] = (60, 75, 94)
    renders.clear()
    pic = tmp_path / "photo.png"
    cv2.imwrite(str(pic), img)
    src = add_source(tmp_path, pic, kind="photo", title="Photo", now=NOW)
    # the points: marked as if the camera stood 600 m off, beyond the 458 m margin. They agree with each other.
    far = _camera_off_the_east_face(size, 600.0)

    r = fit_points(tmp_path, src["id"], _points(_world(size), far), now=NOW, scene=scene)

    assert r["fit"] == "failed"
    cam = json.loads((tmp_path / "survey/cameras.json").read_text(encoding="utf-8"))["cameras"][-1]
    assert cam["gate"] == "failed" and cam["reason"].startswith("no plausible pose") and len(cam["reason"]) <= 500
    assert "458 m" in cam["reason"]
    q = json.loads((tmp_path / "survey/questions/q-align-photo.json").read_text(encoding="utf-8"))
    assert "no plausible pose" in q["question"] and "options" not in q and q["kind"] == "align"
    # only the fit's own camera was rendered (its overlay is the evidence of the failure): no candidate was
    assert len(renders) == 1
    assert np.allclose(renders[0].position, cam["camera"]["viewPoint"])
    assert not list((tmp_path / "survey/sources").glob("*cand-*"))


def test_a_failed_fit_with_plausible_candidates_does_not_say_no_plausible_pose(tmp_path, renders):
    size = LARGE
    scene = _scene(size)
    near = PerspectiveCamera.look_at((60.0, -45.0, 18.0), (0.0, 0.0, 5.0), 50.0, W, H)
    img = np.zeros((H, W, 3), np.uint8)
    img[...] = (230, 160, 90)
    img[raycast_module.Raycaster(scene).render(near).hit] = (60, 75, 94)
    pic = tmp_path / "photo.png"
    cv2.imwrite(str(pic), img)
    src = add_source(tmp_path, pic, kind="photo", title="Photo", now=NOW)
    world = _world(size)
    bad = _points(world, near)
    bad[3]["world"] = world[4].tolist()  # one corner named as another: the fit fails, near the model

    r = fit_points(tmp_path, src["id"], bad, now=NOW, scene=scene)

    assert r["fit"] == "failed"
    cam = json.loads((tmp_path / "survey/cameras.json").read_text(encoding="utf-8"))["cameras"][-1]
    q = json.loads((tmp_path / "survey/questions/q-align-photo.json").read_text(encoding="utf-8"))
    assert "no plausible pose" not in cam["reason"] and "no plausible pose" not in q["question"]
