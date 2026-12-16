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


def test_a_known_tilted_camera_comes_back_tilted():
    """A phone held up and turned: pitched 14 degrees, rolled 5, no lens shift. The level search alone cannot fit
    the rolled skyline; the tilted stage finds the roll and the pitch. Can fail: a level camera's best cost stays
    well above the tilted one's (``levelCost``)."""
    P = _body_points()
    size = (S.FIT_W, 200)
    centre = (P.min(0) + P.max(0)) / 2
    true = (215.0, 1.7, 130.0, 6.0, 0.0, 1.1, 14.0, 5.0)
    photo = S.point_skyline(P[P[:, 2] > 0.5], true, centre, size)
    got = S.search(P, photo, size)
    assert got["model"] == "tilted", got
    assert abs((got["pose"][0] - true[0] + 180) % 360 - 180) < 3.0
    assert abs(got["pose"][7] - true[7]) < 1.0
    assert abs(got["pose"][6] - true[6]) < 3.0
    assert got["medianPx"] < 1.5
    assert got["cost"] < 0.5 * got["levelCost"]
    R = np.asarray(S.as_camera(got["pose"], got["centre"], size, (1280, 800))["R"])
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.degrees(np.arcsin(R[2, 2])) == pytest.approx(true[6], abs=3.0)   # the view's rise above level


def test_the_tilt_and_roll_signs():
    """Pitch + looks up (a point ahead at eye height lands below the middle); roll + turns the camera's top to its
    right, so a level wall's top rises to the picture's right."""
    centre, size = np.zeros(3), (320, 200)
    ahead = np.array([[0.0, 0.0, 1.7]])                                # the camera at bearing 0 looks at the centre
    v = S.point_skyline(ahead, (0.0, 1.7, 100.0, 0.0, 0.0, 1.0, 10.0, 0.0), centre, size)
    assert np.nanmax(v) == pytest.approx(100 + 320 * np.tan(np.radians(10)), abs=1.0)
    y = np.linspace(-60, 60, 400)
    wall = np.stack([np.full_like(y, -50.0), y, np.full_like(y, 1.7)], axis=1)
    v = S.point_skyline(wall, (0.0, 1.7, 100.0, 0.0, 0.0, 1.0, 0.0, 10.0), centre, size)
    seen = np.where(np.isfinite(v))[0]
    assert v[seen[-1]] < 100 < v[seen[0]]                              # higher on the right, lower on the left


def _pale_block(img, x0=120, x1=380, y0=60, amp=6):
    """A body the sky's own colour standing on the hump, with faint window bands every other row: too faint for
    the sky's growth to stop at, rough where the open sky is smooth."""
    out = img.copy()
    sky = out[0, 0].astype(int)
    for y in range(y0, out.shape[0]):
        for x in range(x0, x1):
            if (out[y, x] == sky).all():
                out[y, x] = np.clip(sky + (amp if y % 2 else -amp), 0, 255)
    return out


def test_a_pale_body_over_the_skyline_is_flagged_and_not_separable():
    """The growth passes through the pale block and stops on the hump below it, reading the hump as the skyline.
    The columns under the block are flagged and the photo is not separable. Can fail: the plain photo flags none."""
    img, _ = _photo()
    plain = S.skyline(img)
    assert plain["paleShare"] == 0.0 and plain["separable"]
    sk = S.skyline(_pale_block(img))
    cols = (np.arange(len(sk["v"])) + 0.5) * img.shape[1] / len(sk["v"])
    under = (cols > 140) & (cols < 360)
    assert sk["paleAbove"][under].mean() > 0.8
    assert not sk["paleAbove"][(cols < 80) | (cols > 560)].any()
    assert set(sk["definition"][sk["paleAbove"]]) == {"camouflaged"}
    assert not sk["separable"] and sk["paleShare"] > S.PALE_MAX
