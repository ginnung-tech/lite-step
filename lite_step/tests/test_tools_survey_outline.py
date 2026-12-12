"""tools/survey/outline.py: the model's own outline (as the model is drawn through the photo's camera) against the
photo's edge. What is checked is what the person relies on: how far apart the two are and on which side, that an
edge belonging to something in front is not counted as the model's, and that the photo's edge comes back as places
of the world that stand on the photo's pixels."""
from __future__ import annotations

import json

import numpy as np
import pytest

import tools.survey  # noqa: F401  (the package, before tests/tools shadows the name)
from tools.survey import outline
from tools.survey.__main__ import main as survey_main
from tools.survey.camera import PerspectiveCamera

W, H = 240, 200
CX, CY = 120.0, 100.0
MODEL_R = 40.0


def _camera() -> PerspectiveCamera:
    return PerspectiveCamera.look_at((0.0, -30.0, 0.0), (0.0, 0.0, 0.0), 40.0, W, H)


def _disc(r: float) -> np.ndarray:
    ys, xs = np.mgrid[0:H, 0:W]
    return (xs + 0.5 - CX) ** 2 + (ys + 0.5 - CY) ** 2 <= r * r


def _sensed(extra: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The model as Datum would draw it: element 0 a disc of MODEL_R px at 30 m; `extra` adds {element: (mask, depth)}."""
    element = np.full((H, W), -1, dtype=np.int32)
    depth = np.full((H, W), np.inf, dtype=np.float32)
    element[_disc(MODEL_R)] = 0
    depth[_disc(MODEL_R)] = 30.0
    for e, (mask, d) in (extra or {}).items():
        element[mask] = e
        depth[mask] = d
    return element, depth


def _photo(r: float, seed: int = 0) -> np.ndarray:
    """A photo of the real thing: a lit disc of radius r on darker ground, both with grain."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 0.25, dtype=np.float32)
    img[_disc(r)] = (0.7, 0.62, 0.55)
    return np.clip(img + rng.normal(0.0, 0.02, img.shape).astype(np.float32), 0.0, 1.0)


def test_a_photo_edge_outside_the_model_is_measured_as_that_many_pixels_outward():
    element, depth = _sensed()
    res = outline.measure(_photo(MODEL_R + 3.0), element, depth, _camera(), [0], labels={0: "worm:body"})
    (el,) = res["elements"]
    assert el["label"] == "worm:body" and el["points"] > 100, "the whole rim is searched"
    assert abs(el["meanOffsetPx"] - 3.0) < 0.6, f"the photo's edge is 3 px outside the model: {el}"
    assert el["side"] == "the photo's edge lies outside the model"
    assert el["within1_5px"] < 0.2, "and the model is not called a fit"
    fit = outline.measure(_photo(MODEL_R), element, depth, _camera(), [0])["elements"][0]
    assert fit["within1_5px"] > 0.9 and fit["side"] == "on the model's outline", f"a true fit reads as one: {fit}"


def test_an_edge_that_belongs_to_something_in_front_is_not_counted_and_one_over_something_behind_is():
    ys, xs = np.mgrid[0:H, 0:W]
    near = (xs > CX + 38) & (xs < CX + 70) & (np.abs(ys + 0.5 - CY) < 12) & ~_disc(MODEL_R)   # in front, to the right
    far = (xs < CX - 38) & (xs > CX - 70) & (np.abs(ys + 0.5 - CY) < 12) & ~_disc(MODEL_R)    # behind, to the left
    element, depth = _sensed({1: (near, 10.0), 2: (far, 60.0)})
    res = outline.measure(_photo(MODEL_R), element, depth, _camera(), [0])
    px = np.asarray([r["px"] for r in res["points"]])
    right = (px[:, 0] > CX + 30) & (np.abs(px[:, 1] - CY) < 8)
    left = (px[:, 0] < CX - 30) & (np.abs(px[:, 1] - CY) < 8)
    assert not right.any(), "beside a nearer element the edge is that element's, not the model's"
    assert left.sum() >= 4, "beside a farther element the edge is the model's own"
    assert res["stretches"] == 1, "the rim is one stretch, broken where the nearer element stands"


def test_the_photos_edge_comes_back_as_world_places_on_its_pixels_at_the_rims_depth():
    element, depth = _sensed()
    cam = _camera()
    res = outline.measure(_photo(MODEL_R + 2.0), element, depth, cam, [0])
    found = np.asarray([r["found"] for r in res["points"]])
    world = np.asarray(res["trace"]["points"])
    assert np.allclose(cam.project(world), found, atol=0.02), "each place stands on its found pixel"
    origin, _ = cam.ray(found[:1])
    assert np.allclose(np.linalg.norm(world - origin, axis=1), 30.0, atol=1e-3), "at the rim's depth along the ray"
    assert res["trace"]["unit"] == "px" and len(res["trace"]["values"]) == len(world)
    assert res["trace"]["values"] == [abs(r["offset"]) for r in res["points"]], "coloured by how far apart"


def test_the_command_refuses_a_photo_that_is_not_the_cameras_size(tmp_path, capsys):
    import cv2

    cam = tmp_path / "cam.json"
    cam.write_text(json.dumps({"camera": _camera().to_contract()}), encoding="utf-8")
    photo = tmp_path / "p.png"
    cv2.imwrite(str(photo), np.zeros((H // 2, W // 2, 3), np.uint8))
    code = survey_main(["outline", "--ifc", str(tmp_path / "m.ifc"), "--camera", str(cam), "--photo", str(photo),
                        "--refs", "worm:body", "--out", str(tmp_path / "o")])
    assert code == 2
    assert "the camera is 240 x 200" in json.loads(capsys.readouterr().out.strip().splitlines()[-1])["error"]


def test_a_ref_that_names_nothing_is_refused_by_name():
    class _E:
        def __init__(self, i, name):
            self.index, self.name, self.guid, self.ifc_class, self.label = i, name, f"g{i}", "IfcBuildingElementProxy", name

    class _Scene:
        elements = [_E(0, "worm:body"), _E(1, "worm:head")]

    assert outline.resolve(_Scene(), ["worm:head", "IfcBuildingElementProxy"]) == ([1, 0], {0: "worm:body", 1: "worm:head"})
    with pytest.raises(KeyError, match="worm:tail"):
        outline.resolve(_Scene(), ["worm:tail"])


def test_where_two_named_elements_meet_the_nearer_ones_edge_is_measured():
    """L4: the ball stood in front of the dome; both were named, and the ball's rim against the dome was the edge
    the model had wrong. Outlining them as one silhouette left that rim out."""
    ys, xs = np.mgrid[0:H, 0:W]
    dome = ((xs + 0.5 - CX) ** 2 + (ys + 0.5 - (CY + 60)) ** 2 <= 90 ** 2) & ~_disc(MODEL_R)
    element, depth = _sensed({1: (dome, 60.0)})
    photo = _photo(MODEL_R + 3.0)
    res = outline.measure(photo, element, depth, _camera(), [0, 1], labels={0: "ball", 1: "dome"})
    ball = next(e for e in res["elements"] if e["label"] == "ball")
    assert ball["points"] > 100, f"the ball's whole rim, over the dome behind it too: {ball['points']} points"
    assert abs(ball["meanOffsetPx"] - 3.0) < 0.6 and ball["side"] == "the photo's edge lies outside the model"
    out = np.asarray([np.asarray(r["px"]) + outline.LOOK_OUT_PX * np.asarray(r["normal"]) for r in res["points"] if r["element"] == 1])
    assert len(out) > 50, "the dome's own edge against the sky is measured"
    assert not (np.hypot(out[:, 0] - CX, out[:, 1] - CY) < MODEL_R).any(), \
        "no dome point looks out onto the ball: that edge is the ball's, in front of it"
