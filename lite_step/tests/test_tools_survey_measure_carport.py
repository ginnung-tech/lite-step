"""tools/survey measure on a synthetic carport: why its sizes spread, and the loop to the 4 px camera gate.

Heimdal's camera fit rarely passed its gate on a first build because the sizes `measure` gave were loose (a
carport, 2026-12-04: bays 61-97 mm one sigma). Measured on this carport (2 x 1 bays, six posts, phone-like
pictures, the same labels Heimdal gave: one vertical edge per post, foot and top, eight points a picture):

- labels on one edge of each post leave the post's own size unseen and the bay across 57 mm off with two
  pictures (35 mm one sigma); more points of the same kind do not help, the posts' other edges do (1-7 mm), and
  so does a third picture (9 mm); labelling once the corners `pinBy` names gives 8-11 mm;
- holding a size no labelled point depends on (the post, with one edge labelled) gives the pictures no scale at
  all: bays 430-550 mm off and cameras 140 px off, with verdict ok;
- labels read 4 px apart failed the line check on a third of correctly labelled pictures.

The compile is replaced by the carport's exact corners (a model of boxes moves linearly, so the sensitivity is
exact); everything else is `measure_many` as Heimdal runs it. A small, fixed-seed version of the bench in the
run notes, so it cannot regress.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import tools.survey.measure as M  # noqa: E402
from tools.survey import PerspectiveCamera  # noqa: E402
from tools.survey.fit import FitError, fit_perspective  # noqa: E402

KEYS = ["POST", "H", "ALONG", "ACROSS"]
TRUE = {"POST": 190.0, "H": 2554.0, "ALONG": 3519.0, "ACROSS": 3855.0}
GUESS = {"POST": 190.0, "H": 2400.0, "ALONG": 3000.0, "ACROSS": 3000.0}
W, H = 4032, 3024


def _script(sizes: dict) -> str:
    return "".join(f"{k} = {v}\n" for k, v in sizes.items())


def _point(s: dict, feature: str) -> np.ndarray:
    el, feat = feature.split(":")
    _, i, j = el.split("_")
    xs, ys, zs = feat.split(",")
    p = s["POST"] / 1000
    return np.array([int(i) * s["ALONG"] / 1000 + (p / 2 if xs == "xmax" else -p / 2),
                     int(j) * s["ACROSS"] / 1000 + (p / 2 if ys == "ymax" else -p / 2),
                     s["H"] / 1000 if zs == "zmax" else 0.0])


def _corners() -> list[str]:
    return [f"post_{i}_{j}:{x},{y},{z}" for i in range(3) for j in range(2) for x in ("xmin", "xmax")
            for y in ("ymin", "ymax") for z in ("zmin", "zmax")]


@pytest.fixture
def carport(monkeypatch):
    """`measure_many` with the compile replaced by the carport's exact corners."""
    def sensitivity(source, dims, keys, features, root, step_frac=0.05):
        cur = {d.key: d.value for d in dims}
        base = np.array([_point(cur, f) for f in features])
        jac = np.zeros((len(features), 3, len(keys)))
        for d, k in enumerate(keys):
            jac[:, :, d] = np.array([_point(dict(cur, **{k: cur[k] + 1.0}), f) for f in features]) - base
        return M.Sensitivity(list(keys), base, jac)

    monkeypatch.setattr(M, "sensitivity", sensitivity)
    return M


def _camera(rng) -> PerspectiveCamera:
    ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(7.0, 14.0)
    centre = np.array([3.519, 1.93, 1.2])
    eye = centre + [dist * np.cos(ang), dist * np.sin(ang), rng.uniform(0.3, 0.6)]
    return PerspectiveCamera.look_at(eye, centre + rng.normal(0, 0.4, 3), rng.uniform(45.0, 65.0), W, H,
                                     roll_deg=rng.normal(0, 1.5))


def _facing(cam: PerspectiveCamera, edges: int) -> list[str]:
    """Per post, its `edges` vertical edges nearest the camera, foot and top: 1 is how Heimdal labelled, 3 is
    every edge the picture shows."""
    eye = np.array(cam.position)
    out = []
    for i in range(3):
        for j in range(2):
            cs = [f for f in _corners() if f.startswith(f"post_{i}_{j}:") and f.endswith("zmin")]
            near = sorted(cs, key=lambda f: np.linalg.norm(_point(TRUE, f)[:2] - eye[:2]))[:edges]
            out += [f.rsplit(",", 1)[0] + z for f in near for z in (",zmin", ",zmax")]
    return out


def _picture(rng, edges: int, sigma: float, n: int | None = None, mislabel: bool = False):
    for _ in range(50):
        cam = _camera(rng)
        labels = _facing(cam, edges)
        rng.shuffle(labels)
        labels = labels[:n] if n else labels
        px = cam.project(np.array([_point(TRUE, f) for f in labels]))
        if np.all((px > 0) & (px < [W, H])) and len(labels) >= 6:
            break
    px = px + rng.normal(0, sigma, px.shape)
    if mislabel:  # the same corner of the next post along the row: one column off
        el, feat = labels[0].split(":")
        _, i, j = el.split("_")
        labels[0] = f"post_{(int(i) + 1) % 3}_{j}:{feat}"
    return cam, {"name": "", "w": W, "h": H, "points": [{"px": p.tolist(), "feature": f} for p, f in zip(px, labels)]}


def _measure(m, shots, fixed="H"):
    return m.measure_many(_script(dict(GUESS, **{fixed: TRUE[fixed]})), [p for _, p in shots], [fixed], ".")


def _written(res) -> dict:
    """The sizes the edited script holds: a size not measured well enough keeps its old value."""
    return {r["key"]: r["now"] if r["trust"] in ("measured", "loose", "held") else r["was"]
            for r in res["dimensions"]}


def _gate(sizes, cam, pic):
    """Heimdal's `add` on a model at `sizes`: the mean pixel error and how far the camera is from the truth."""
    world = np.array([_point(sizes, p["feature"]) for p in pic["points"]])
    fit = fit_perspective(world, np.array([p["px"] for p in pic["points"]]), W, H)
    allc = np.array([_point(TRUE, f) for f in _corners()])
    return fit.residual_px, float(np.mean(np.linalg.norm(fit.camera.project(allc) - cam.project(allc), axis=1)))


def test_a_held_size_that_gives_no_scale_is_refused_and_a_weak_one_writes_nothing(carport):
    # every label on the same edge of each post (the front-left one, say): the post's size moves every labelled
    # point alike, so holding it pins no scale; before, it measured bays 430 mm off and said ok
    rng = np.random.default_rng(3)
    shots = []
    for _ in range(2):
        cam, pic = _picture(rng, edges=3, sigma=1.5)
        pic["points"] = [p for p in pic["points"] if ":xmin,ymin," in p["feature"]]
        shots.append((cam, pic))
    with pytest.raises(M.MeasureError, match="no scale"):
        _measure(carport, shots, fixed="POST")
    # the edge nearest the camera on each post: the post's size moves them a little, so it pins a scale, a weak
    # one: every bay comes out uncertain and none is written
    shots = [_picture(rng, edges=1, sigma=1.5, n=8) for _ in range(2)]
    res = _measure(carport, shots, fixed="POST")
    rows = {r["key"]: r for r in res["dimensions"]}
    assert all(rows[k]["trust"] == "uncertain" for k in ("H", "ALONG", "ACROSS")), rows
    assert _written(res) == dict(GUESS, POST=TRUE["POST"])
    # with every edge of the posts labelled, the same held size gives scale
    shots = [_picture(rng, edges=3, sigma=1.5) for _ in range(2)]
    res = _measure(carport, shots, fixed="POST")
    assert all(abs(_written(res)[k] - TRUE[k]) < 60 for k in ("H", "ALONG", "ACROSS")), _written(res)


def test_a_loose_size_names_the_corners_that_pin_it_and_labelling_them_tightens_it(carport):
    rng = np.random.default_rng(5)
    errs_before, errs_after, loose_before, loose_after = [], [], 0, 0
    for _ in range(5):
        shots = [_picture(rng, edges=1, sigma=1.5, n=8) for _ in range(2)]
        res = _measure(carport, shots)
        rows = {r["key"]: r for r in res["dimensions"]}
        assert rows["H"]["trust"] == "held"
        loose = [r for r in res["dimensions"] if r["trust"] in ("loose", "uncertain")]
        loose_before += len(loose)
        errs_before.append(_written(res)["ACROSS"] - TRUE["ACROSS"])
        # Heimdal labels the corners `pinBy` names, where its picture shows them, and measures again
        for r in loose:
            assert r["pinBy"], r
            assert all(s["sigma"] < r["sigma"] for s in r["pinBy"])  # each would narrow it
            for s in r["pinBy"]:
                k = int(s["picture"].split()[-1]) - 1
                cam, pic = shots[k]
                if s["feature"] in _facing(cam, 3) and s["feature"] not in [p["feature"] for p in pic["points"]]:
                    px = cam.project(_point(TRUE, s["feature"])[None])[0] + rng.normal(0, 1.5, 2)
                    pic["points"].append({"px": px.tolist(), "feature": s["feature"]})
        res = _measure(carport, shots)
        loose_after += sum(r["trust"] in ("loose", "uncertain") for r in res["dimensions"])
        errs_after.append(_written(res)["ACROSS"] - TRUE["ACROSS"])
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))  # noqa: E731
    assert loose_before >= 4 and loose_after == 0, (loose_before, loose_after)
    assert rms(errs_after) < 20.0 < rms(errs_before), (rms(errs_before), rms(errs_after))


def test_three_pictures_with_every_edge_labelled_put_a_new_pictures_camera_within_the_gate(carport):
    # the bench's regression guard: sizes measured from three pictures, then `add` on a fourth picture of the
    # same carport (eight points, as Heimdal labels) against a model at those sizes
    rng = np.random.default_rng(11)
    errs, poses, passed = [], [], 0
    for _ in range(5):
        shots = [_picture(rng, edges=3, sigma=1.5) for _ in range(3)]
        cam, held = _picture(rng, edges=1, sigma=1.5, n=8)
        res = _measure(carport, shots)
        assert res["verdict"] == "ok", [p["verdict"] for p in res["pictures"]]
        assert all(r["trust"] in ("measured", "held") for r in res["dimensions"]), res["dimensions"]
        sizes = _written(res)
        errs += [sizes[k] - TRUE[k] for k in ("ALONG", "ACROSS")]
        mean_px, pose_px = _gate(sizes, cam, held)
        poses.append(pose_px)
        passed += mean_px <= 4.0
    assert float(np.sqrt(np.mean(np.square(errs)))) < 10.0, errs
    assert passed >= 4 and float(np.median(poses)) < 3.0, (passed, poses)


def test_labels_read_a_few_pixels_apart_are_not_a_wrong_label_but_one_column_off_is(carport):
    rng = np.random.default_rng(5)
    noisy = 0
    for _ in range(8):
        res = _measure(carport, [_picture(rng, edges=3, sigma=4.0) for _ in range(2)])
        for p in res["pictures"]:
            noisy += any(c["withinNoise"] for c in p["labelChecks"])
            assert p["verdict"] == "ok", (p["verdict"], p["labelChecks"][:2])
    assert noisy, "no line check came within the noise: the test no longer exercises it"
    res = _measure(carport, [_picture(rng, edges=1, sigma=1.5, n=8, mislabel=True),
                             _picture(rng, edges=1, sigma=1.5, n=8)])
    assert res["pictures"][0]["verdict"] in ("labels_suspect", "too_many_dropped"), res["pictures"][0]["verdict"]
    assert res["verdict"] == "untrusted"
    assert not any(c["withinNoise"] for c in res["pictures"][0]["labelChecks"] if not c["explained"])


def test_a_picture_whose_points_scatter_more_than_the_gate_says_so(carport):
    rng = np.random.default_rng(2)
    res = _measure(carport, [_picture(rng, edges=3, sigma=8.0) for _ in range(2)])
    assert all(not p["gateReachable"] and p["meanPx"] > 4.0 for p in res["pictures"]), res["pictures"]
    res = _measure(carport, [_picture(rng, edges=3, sigma=1.0) for _ in range(2)])
    assert all(p["gateReachable"] and p["meanPx"] <= 4.0 for p in res["pictures"])
