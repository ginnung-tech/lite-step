"""Stage 0 (``tools/cameras/stage0.py``): the straight-edge test on rays picks the projection that made the
picture; the picture area is found from a border of one colour (spec "Camera models and staged alignment", stage 0,
and its test 11's pinhole half)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tools.cameras import stage0
from tools.cameras.model import Camera
from tools.factorgraph import cameras as CAM

FIX = Path(__file__).resolve().parent / "fixtures"


def _golden(name: str) -> dict:
    return json.loads((FIX / "cameras" / f"golden_{name}.json").read_text(encoding="utf-8"))["camera"]


def _edges(doc: dict, n: int = 6, samples: int = 9, seed: int = 4) -> list[np.ndarray]:
    """Straight 3D segments in front of the camera, each seen whole, as the camera's pixels."""
    cam = Camera.from_doc(doc)
    w, h = cam.size
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        uv = rng.uniform([0.05 * w, 0.05 * h], [0.95 * w, 0.95 * h], (2, 2))
        o, d = cam.rays(uv)
        a, b = o[0] + d[0] * rng.uniform(8, 30), o[1] + d[1] * rng.uniform(8, 30)
        P = a + np.linspace(0, 1, samples)[:, None] * (b - a)
        px, seen = cam.project(P)
        if seen.all() and cam.in_picture(px).all():
            out.append(px)
    return out


def _as(doc: dict, projection: str, focal: float) -> dict:
    """The same picture read through another projection (its sensor kept)."""
    d = copy.deepcopy(doc)
    d["calibration"]["projection"] = projection
    d["calibration"]["focalPx"] = [focal, focal]
    d["calibration"]["distortion"] = {"model": "none", "coeffs": []}
    return d


def test_a_pinhole_pictures_edges_stay_in_their_planes_and_a_fisheye_reading_bends_them():
    pin = _golden("pinhole")
    edges = _edges(pin)
    out = stage0.projections([(pin, "EXIF: a 35 mm lens"), (_as(pin, "fisheye-equidistant", 2000.0), "a guess")],
                             edges, sigma_px=1.0)
    assert [e["projection"] for e in out] == ["pinhole", "fisheye-equidistant"]
    assert out[0]["kept"] and out[0]["misfit"]["cost"] < 1e-6 and out[0]["misfit"]["edges"] == 6
    assert not out[1]["kept"] and "its edges bend" in out[1]["why"]


def test_a_fisheye_pictures_edges_bend_under_a_pinhole_reading():
    fish = _golden("fisheye-equidistant")
    edges = _edges(fish, seed=7)
    out = stage0.projections([(_as(fish, "pinhole", 860.0), "EXIF names no fisheye"), (fish, "LensModel: fisheye")],
                             edges, sigma_px=1.0)
    assert out[0]["projection"] == "fisheye-equidistant" and out[0]["kept"]
    pin = next(e for e in out if e["projection"] == "pinhole")
    assert not pin["kept"] and pin["misfit"]["cost"] > 100


def test_an_edge_given_by_its_two_ends_says_nothing_and_is_refused():
    with pytest.raises(stage0.EdgeError, match="at least 3"):
        stage0.ray_plane_misfit(Camera.from_doc(_golden("pinhole")), [[[10, 10], [500, 400]]])


def test_an_orthographic_picture_is_tested_on_its_pixels():
    plan = _golden("orthographic")
    straight = [np.c_[np.linspace(100, 900, 7), np.linspace(200, 600, 7)]]
    bent = [np.c_[np.linspace(100, 900, 7), 200 + 40 * np.sin(np.linspace(0, np.pi, 7))]]
    assert stage0.line_misfit(straight)["cost"] < 1e-9
    out = stage0.projections([(plan, "a plan view")], bent)
    assert not out[0]["kept"] and out[0]["projection"] == "orthographic"
    with pytest.raises(ValueError, match="parallel"):
        stage0.ray_plane_misfit(Camera.from_doc(plan), straight)


def test_the_picture_area_is_inside_a_border_of_one_colour():
    img = np.zeros((300, 400, 3))
    img[40:260, 60:340] = 128 + 60 * np.random.default_rng(1).random((220, 280, 3))
    area = stage0.picture_area(img)
    xs, ys = np.array(area["polygonPx"]).T
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (60, 340, 40, 260)
    assert len(area["polygonPx"]) == 4 and "border of one colour" in area["source"]
    # a rotated crop: its corners are not the frame's
    yy, xx = np.mgrid[0:300, 0:400]
    c, s = np.cos(np.radians(12)), np.sin(np.radians(12))
    u, v = (xx - 200) * c + (yy - 150) * s, -(xx - 200) * s + (yy - 150) * c
    rot = np.where(((np.abs(u) < 150) & (np.abs(v) < 100))[..., None], 200.0, 0.0) * np.ones(3)
    poly = np.array(stage0.picture_area(rot)["polygonPx"])
    assert 4 <= len(poly) <= 8 and poly[:, 0].min() > 20 and poly[:, 0].max() < 380
    # a picture that runs to its frame
    full = stage0.picture_area(np.random.default_rng(2).random((50, 60)) * 255)
    assert full["polygonPx"] == [[0.0, 0.0], [60.0, 0.0], [60.0, 50.0], [0.0, 50.0]]


def test_the_outputs_hold_to_camera_evidence_1_1():
    pin = _golden("pinhole")
    ev = json.loads((FIX / "camera-evidence" / "camera_evidence_tower_1_1.json").read_text(encoding="utf-8"))
    photo = next(iter(ev["photos"].values()))
    photo["projections"] = stage0.projections([(pin, "EXIF: a 35 mm lens")], _edges(pin))
    img = np.zeros((100, 120))
    img[10:90, 15:105] = 200
    photo["pictureArea"] = stage0.picture_area(img)
    assert CAM.validate(ev) == []
