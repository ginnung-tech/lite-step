"""The edge-match naming aid (tools/survey/edgematch.py): the photo's sky, the costs, the model's creases, cameras as
orbits, and the searches, sensed by the ray caster (no Datum)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from tools.survey import edgematch as E
from tools.survey.scene import Scene

SKY = (235, 170, 90)  # BGR: a clear blue
BODY = (150, 150, 150)


def _box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return v, np.array(f)


def _tower() -> Scene:
    """A stepped tower: a base, a set-back shaft and a mast, so the outline has ledges a camera is found from."""
    return Scene.from_meshes([("base", "base", "IfcWall", *_box(-15, -10, 0, 15, 10, 30)),
                              ("shaft", "shaft", "IfcWall", *_box(-8, -5, 30, 8, 5, 70)),
                              ("mast", "mast", "IfcColumn", *_box(-1, -1, 70, 1, 1, 90))])


def _sky_photo(h=240, w=320, body=True) -> np.ndarray:
    """A sky that pales towards the horizon, a grey body below row 160 (or right of ``x_edge``), and a blue window
    inside the body that touches no border."""
    img = np.zeros((h, w, 3), np.uint8)
    for r in range(h):
        k = r / h
        img[r] = (int(235 - 20 * k), int(170 + 15 * k), int(90 + 30 * k))
    if body:
        img[160:] = BODY
        img[190:210, 40:70] = SKY
    return img


# --- the photo's sky ----------------------------------------------------------------------------------------------

def test_the_sky_is_the_blue_that_touches_the_frame_even_where_it_pales():
    sky = E.sky_mask(_sky_photo())
    assert sky[:155].mean() > 0.98  # down to the body, paler rows included
    assert not sky[165:].any()  # the body, and the blue window inside it, are not sky


def test_a_photo_without_a_blue_top_is_refused():
    grey = np.full((120, 160, 3), 128, np.uint8)
    with pytest.raises(ValueError, match="not a blue sky"):
        E.sky_mask(grey)


def test_sky_cost_is_the_outlines_offset_in_pixels():
    sky = np.zeros((100, 200), bool)
    sky[:, :100] = True
    assert E.sky_cost(~sky, sky) == 0.0
    drawn = np.ones((100, 200), bool)
    drawn[:, :95] = False  # the model drawn 5 px into the sky
    assert E.sky_cost(drawn, sky) == pytest.approx(5.0)
    care = np.zeros_like(sky)
    care[:50] = True  # only the top half counts: the same offset
    assert E.sky_cost(drawn, sky, care) == pytest.approx(5.0)
    drawn[:50, :100] = True  # the top half drawn over the whole sky width: far worse there
    assert E.sky_cost(drawn, sky, care) > 50


# --- the model's creases ------------------------------------------------------------------------------------------

def test_a_box_has_twelve_creases_and_no_diagonals():
    V, T = _box(0, 0, 0, 4, 2, 1)
    cr = E.creases(V, T, step_m=0.5)
    # 4 edges each of 4, 2 and 1 m: 28 m at 0.5 m steps; the faces' diagonals are flat and not creases
    assert len(cr.points) == 56
    assert np.allclose(np.abs(cr.dirs).max(axis=1), 1.0)  # every sample runs along an axis


def test_large_only_drops_the_small_elements():
    Va, Ta = _box(0, 0, 0, 10, 1, 3)
    Vb, Tb = _box(20, 0, 0, 21, 1, 1)
    V = np.vstack([Va, Vb])
    T = np.vstack([Ta, Tb + len(Va)])
    owner = np.r_[np.zeros(len(Ta), int), np.ones(len(Tb), int)]
    kept = E.large_only(V, T, owner, 6.0)
    assert len(kept) == len(Ta) and kept.max() < len(Va)


# --- the crease cost ----------------------------------------------------------------------------------------------

def _line_photo(h=120, w=160, col=80) -> E.PhotoEdges:
    img = np.zeros((h, w, 3), np.uint8)
    img[:, col:] = 255
    return E.photo_edges(img)


def test_the_cost_is_low_on_the_photos_edge_and_capped_off_it():
    photo = _line_photo()
    col = int(np.flatnonzero(photo.mask[60])[0])
    rows = np.arange(10, 110)
    on = np.stack([rows, np.full_like(rows, col)], 1)
    vertical = np.zeros(len(rows))  # a vertical edge's normal is horizontal: angle 0
    assert E.cost(on, vertical, photo, tau_px=8, beta=0.5) < 0.05
    off = np.stack([rows, np.full_like(rows, col + 30)], 1)
    assert E.cost(off, vertical, photo, tau_px=8, beta=0.5) == pytest.approx(1.5)
    across = np.full(len(rows), math.pi / 2)  # on the edge but square to it
    assert E.cost(on, across, photo, tau_px=8, beta=0.5) == pytest.approx(0.5, abs=0.05)
    few = on[: E.MIN_EDGE_PX - 1]
    assert E.cost(few, vertical[: len(few)], photo, tau_px=8, beta=0.5) == pytest.approx(1.5)


# --- cameras as orbits --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("x", [[120, -30, math.log(250), 4, -3, 2, math.log(1.1)],
                               [-60, 20, math.log(900), -2, 6, -1, 0.0],
                               [10, 75, math.log(80), 0, 0, 0, math.log(0.8)]])
def test_orbit_of_gives_back_the_orbit(x):
    target = [3.0, -2.0, 40.0]
    R, c = E.pose(target, x)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    back = E.orbit_of(target, R, c, math.exp(x[6]))
    assert np.allclose(back, x, atol=1e-6)
    R2, c2 = E.pose(target, back)
    assert np.allclose(R2, R, atol=1e-9) and np.allclose(c2, c, atol=1e-6)


def test_the_verdict_calls_two_far_starts_with_near_costs_ambiguous():
    near = [{"start": 0, "cost": 0.40, "x": [0, 0, 5]}, {"start": 1, "cost": 0.41, "x": [90, 0, 5]}]
    assert E.verdict(near)["ambiguous"] is True
    clear = [{"start": 0, "cost": 0.40, "x": [0, 0, 5]}, {"start": 1, "cost": 0.60, "x": [90, 0, 5]}]
    assert E.verdict(clear) == {"ambiguous": False, "runnerUp": {"start": 1, "cost": 0.60}}
    same_place = [{"start": 0, "cost": 0.40, "x": [0, 0, 5]}, {"start": 1, "cost": 0.40, "x": [2, 1, 5.05]}]
    assert E.verdict(same_place) == {"ambiguous": False, "runnerUp": None}


# --- the searches, sensed by the ray caster -----------------------------------------------------------------------

TRUTH = [35.0, 12.0, math.log(160.0), 0.0, 0.0, 0.0, 0.0]
TARGET = [0.0, 0.0, 45.0]
LENS = E.Lens(300.0, (160.0, 120.0), (320, 240))


def _rendered_photo(scene: Scene, x) -> np.ndarray:
    """The tower drawn through the orbit ``x`` as a photo: a pale-to-horizon sky, each element its own grey."""
    from tools.survey import sensor as S
    R, c = E.pose(TARGET, x)
    fr = S.look(scene, E.camera(R, c, LENS, math.exp(x[6])))
    img = _sky_photo(240, 320, body=False)  # all sky but for the model
    greys = np.array([[110, 110, 110], [150, 150, 150], [190, 190, 190]], np.uint8)
    img[fr.hit] = greys[fr.element[fr.hit] % 3]
    return img


def _search(**kw) -> E.Search:
    start = [TRUTH[0] + 12, TRUTH[1] - 6, TRUTH[2] + 0.15, 0, 0, 0, 0]
    base = {"target": TARGET, "lens": LENS, "starts": [start], "spread": [15, 8, 0.25, 2, 2, 1, 0.0],
            "generations": 8, "width": 160, "tau_px": 8, "beta": 0.5, "gamma": 0.5, "seed": 1}
    return E.Search(**{**base, **kw})


def test_the_sky_search_finds_the_camera_that_drew_the_photo():
    scene = _tower()
    photo = _rendered_photo(scene, TRUTH)
    search = _search(mode="sky")
    truth_cost = E.run_sky_search(scene, photo, _search(mode="sky", starts=[TRUTH], generations=1,
                                                         spread=[0] * 7))["results"][0]["cost"]
    start_cost = E.run_sky_search(scene, photo, _search(mode="sky", generations=1, spread=[0] * 7))["results"][0]["cost"]
    best = E.run_sky_search(scene, photo, search)["results"][0]
    assert truth_cost < 1.0 and start_cost > 2.0  # at the search size: under a pixel at the truth, over two at the start
    assert best["cost"] < truth_cost + 0.25
    # the outline fixes the bearing and the distance; a few degrees of elevation trade against the tilt in an
    # outline of upright faces, so the elevation is left out
    assert abs(best["x"][0] - TRUTH[0]) < 3
    assert abs(math.exp(best["x"][2]) / 160.0 - 1) < 0.05


def test_the_crease_search_lowers_the_cost_towards_the_true_camera():
    scene = _tower()
    photo = _rendered_photo(scene, TRUTH)
    cr = E.creases(np.asarray(scene.vertices, float), np.asarray(scene.triangles))
    found = E.run_search(scene, cr, photo, _search(mode="creases", gamma=0.0))
    best = found["results"][0]
    first = best["history"][0]
    assert best["cost"] < first
    _, c0 = E.pose(TARGET, TRUTH)
    _, c1 = E.pose(TARGET, best["x"])
    _, start_c = E.pose(TARGET, _search().starts[0])
    assert np.linalg.norm(c1 - c0) < np.linalg.norm(start_c - c0)  # nearer the truth than it began


def test_named_points_say_whether_the_model_shows_them():
    from tools.survey import sensor as S
    scene = _tower()
    R, c = E.pose(TARGET, TRUTH)
    fr = S.look(scene, E.camera(R, c, LENS))
    az = math.radians(TRUTH[0])
    toward = np.array([math.sin(az), math.cos(az)])  # the face the camera looks at, and the face behind
    front = [*(np.sign(toward) * [15, 10]), 30.0]
    back = [*(-np.sign(toward) * [15, 10]), 0.0]
    named = E.name_points({"front": front, "back": back, "behind": (c + 50 * (c - TARGET)).tolist()},
                          R, c, LENS, 1.0, fr)
    assert named["front"]["seen"] is True
    assert named["back"]["seen"] is False and named["back"]["why"] == "the model hides it"
    assert named["behind"] == {"px": None, "seen": False, "why": "behind the camera"}


def test_the_search_file_reads_with_its_defaults(tmp_path):
    p = tmp_path / "search.json"
    p.write_text(json.dumps({"target": [1, 2, 3], "focalPx": 500, "imageSize": [640, 480],
                             "starts": [{"azimuthDeg": 90, "elevationDeg": 10, "distanceM": 200}],
                             "mode": "sky", "careTopShare": 0.8, "zRangeM": [-2, 10]}), encoding="utf-8")
    s = E.read_search(p)
    assert s.lens == E.Lens(500.0, (320.0, 240.0), (640, 480))
    assert s.starts == [[90.0, 10.0, math.log(200.0), 0.0, 0.0, 0.0, 0.0]]
    assert s.spread == [20, 10, 0.3, 5, 5, 3, 0.0] and s.mode == "sky" and s.care_top == 0.8
    assert s.z_range == (-2, 10) and s.box_px is None
