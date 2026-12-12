"""A photo's skyline, its clarity and a camera found from it (tools/survey/skyline.py)."""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("scipy")

from tools.survey import skyline as S  # noqa: E402
from tools.survey import trace  # noqa: E402


def _photo(body=(40, 40, 40), sky=(235, 170, 90), w=640, h=400):
    """A hump and a tower on flat ground under a plain sky; returns the picture and the true skyline per column."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = sky
    x = np.arange(w)
    top = 300 - 120 * np.exp(-((x - 250) / 90.0) ** 2)
    top[420:470] = 110
    for c in range(w):
        img[int(top[c]):, c] = body
    img[330:] = (90, 110, 100)
    return img, top


def test_a_dark_body_on_a_bright_sky_is_found_and_called_clear():
    img, top = _photo()
    sk = S.skyline(img)
    assert sk["separable"]
    got = sk["v"]
    ok = np.isfinite(got)
    assert ok.mean() > 0.95
    assert np.median(np.abs(got[ok] - top[np.linspace(0, 639, len(got)).round().astype(int)][ok])) < 2.0
    assert sk["shares"]["clear"] > 0.9


def test_the_definition_words_are_the_traces_own():
    img, _ = _photo()
    assert set(S.skyline(img)["shares"]) == set(trace.HEURISTIC_SIGMA["definition"])


def test_a_sky_that_fades_into_pale_ground_is_reported_as_leaked():
    """Haze over pale ground: nothing stops the sky, the skyline lands at the picture's foot, and it says so."""
    w = 640
    ramp = np.linspace(120, 215, 300)[:, None, None] * np.ones((1, w, 3))
    img = np.concatenate([ramp, np.full((100, w, 3), 215.0)]).astype(np.uint8)
    img[250:300, 300:340] = 30                                       # a small dark thing on the horizon
    sk = S.skyline(img)
    assert sk["leaked"]
    assert not sk["separable"]


def test_a_sky_gradient_does_not_stop_the_sky():
    img, top = _photo()
    grad = np.linspace(0, 70, 400)[:, None, None]
    sky = (img == np.array((235, 170, 90))).all(axis=2)
    img = np.where(sky[..., None], np.clip(img.astype(float) - grad, 0, 255), img).astype(np.uint8)
    sk = S.skyline(img)
    ok = np.isfinite(sk["v"])
    assert sk["separable"]
    assert ok.mean() > 0.95
    assert np.median(np.abs(sk["v"][ok] - top[np.linspace(0, 639, len(sk["v"])).round().astype(int)][ok])) < 2.0


def test_a_photo_with_no_sky_at_the_top_is_not_separable():
    img = np.random.default_rng(0).integers(0, 255, (300, 480, 3), dtype=np.uint8)
    assert not S.skyline(img)["separable"]


def _body_points():
    """Points on a body no turn of which looks like another: a long hump with a tower off one end."""
    rng = np.random.default_rng(1)
    u, v = rng.random(60000) * 80 - 40, rng.random(60000) * 30 - 15
    z = 22 * np.exp(-(u / 25.0) ** 2) * np.clip(1 - (v / 15.0) ** 2, 0, 1)
    hump = np.stack([u, v, z], axis=1)
    t = rng.random((20000, 3)) * [6, 6, 45] + [28, 6, 0]
    return np.concatenate([hump, t])


@pytest.mark.parametrize("true", [(215.0, 1.7, 130.0, 6.0, 0.15, 1.1), (75.0, 2.2, 90.0, -8.0, 0.1, 0.8)])
def test_a_known_level_camera_comes_back(true):
    P = _body_points()
    size = (S.FIT_W, 200)
    centre = (P.min(0) + P.max(0)) / 2
    photo = S.point_skyline(P[P[:, 2] > 0.5], true, centre, size)
    got = S.search(P, photo, size)
    assert abs((got["pose"][0] - true[0] + 180) % 360 - 180) < 3.0
    assert got["medianPx"] < 1.5
    assert got["matchedShare"] > 0.9
    cam = S.as_camera(got["pose"], got["centre"], size, (1280, 800))
    R = np.asarray(cam["R"])
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert abs(R[2, 2]) < 1e-9                                    # level: the viewing direction is horizontal
    assert cam["K"][0][0] == pytest.approx(got["pose"][5] * 1280)


def test_run_writes_the_skyline_and_its_check_picture(tmp_path):
    img, _ = _photo()
    cv2.imwrite(str(tmp_path / "p.png"), img)
    res = S.run(tmp_path / "p.png", tmp_path / "out")
    assert res["separable"]
    assert res["kind"] == "uncalibrated"
    assert (tmp_path / "out" / "skyline-check.png").is_file()
    saved = json.loads((tmp_path / "out" / "skyline.json").read_text(encoding="utf-8"))
    assert len(saved["points"]) > 500
    assert saved["points"][0][2] in ("clear", "soft", "camouflaged")
