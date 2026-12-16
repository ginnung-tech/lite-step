"""Contract cameras 1.0 (infrastructure ``contracts/cameras``): every golden camera projects, casts rays and folds
into an effective pinhole as the contract's own generator says; COLMAP's convention is ours (no half-pixel shift);
COLMAP round trips; the vendored copies match the contract."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tools.cameras import colmap
from tools.cameras.model import Camera, validate

FIX = Path(__file__).resolve().parent / "fixtures" / "cameras"
REPO = Path(__file__).resolve().parents[2]
INDEX = json.loads((FIX / "index.json").read_text(encoding="utf-8"))
GOLDEN = sorted(n for n, t in INDEX.items() if t == "golden")


def _load(name: str, sub: str = "") -> dict:
    return json.loads((FIX / sub / name).read_text(encoding="utf-8"))


def test_every_fixture_is_taken_and_every_invalid_one_refused():
    for name, target in INDEX.items():
        assert validate(_load(name), "camera" if target == "#" else target) == [], name
    bad = json.loads((FIX / "invalid" / "index.json").read_text(encoding="utf-8"))
    assert len(bad) >= 8
    for name, target in bad.items():
        assert validate(_load(name, "invalid"), "camera" if target == "#" else target) != [], name


@pytest.mark.parametrize("name", GOLDEN)
def test_golden_projection(name):
    g = _load(name)
    cam = Camera.from_doc(g["camera"])
    P = np.array([p["worldM"] for p in g["points"]])
    uv, seen = cam.project(P)
    assert seen.all()
    assert np.abs(uv - np.array([p["pixel"] for p in g["points"]])).max() < 1e-6
    assert (cam.in_picture(uv) == np.array([p["inPicture"] for p in g["points"]])).all()


@pytest.mark.parametrize("name", GOLDEN)
def test_golden_rays(name):
    g = _load(name)
    cam = Camera.from_doc(g["camera"])
    o, d = cam.rays([p["pixel"] for p in g["points"]])
    want_d = np.array([p["ray"]["direction"] for p in g["points"]])
    assert np.abs(d - want_d).max() < 1e-9
    # origins may differ along the ray (orthographic): compare the line, not the point
    want_o = np.array([p["ray"]["originM"] for p in g["points"]])
    off = want_o - o
    assert np.abs(off - (off * d).sum(1, keepdims=True) * d).max() < 1e-9
    # and the ray goes through its world point
    X = np.array([p["worldM"] for p in g["points"]]) - o
    assert np.abs(np.cross(X, d)).max() < 1e-9 * max(1.0, np.abs(X).max())


@pytest.mark.parametrize("name", GOLDEN)
def test_golden_effective_pinhole(name):
    g = _load(name)
    eff = Camera.from_doc(g["camera"]).effective_pinhole()
    if "effectivePinholeMissing" in g:
        assert isinstance(eff, str)
        return
    K, R, c = eff
    want = g["effectivePinhole"]
    assert np.abs(K - np.array(want["K"])).max() < 1e-9
    assert np.abs(R - np.array(want["R"])).max() < 1e-12
    # the plain pinhole draws the same pixels
    P = np.array([p["worldM"] for p in g["points"]])
    xc = (P - c) @ R
    uv = (xc / xc[:, 2:3]) @ K.T
    assert np.abs(uv[:, :2] - np.array([p["pixel"] for p in g["points"]])).max() < 1e-6


def test_colmap_keypoint_at_the_top_left_pixel_centre_has_no_half_pixel_shift():
    g = _load("golden_colmap.json")
    t = g["colmapText"]
    model = colmap.read_text(t["cameras"], t["images"], t["points3D"])
    img = model["images"]["golden.jpg"]
    cam = Camera.from_doc(img["camera"])
    for u, v, pid in img["keypoints"]:
        uv, _ = cam.project(model["points"][pid])
        assert np.abs(uv[0] - [u, v]).max() < 1e-6, (u, v, uv)
    u0, v0, pid0 = img["keypoints"][0]
    assert (u0, v0) == (0.5, 0.5)
    want = Camera.from_doc(g["camera"])
    assert np.abs(cam.R - want.R).max() < 1e-12 and np.abs(cam.centre - want.centre).max() < 1e-9


@pytest.mark.parametrize("name", GOLDEN)
def test_colmap_round_trip_or_refusal(name):
    g = _load(name)
    cam = Camera.from_doc(g["camera"])
    pts = {i + 1: p["worldM"] for i, p in enumerate(g["points"])}
    kps = {"x.jpg": [(*p["pixel"], i + 1) for i, p in enumerate(g["points"])]}
    try:
        texts = colmap.write_text({"x.jpg": g["camera"]}, kps, pts)
    except ValueError as e:
        # only the cameras COLMAP cannot hold are refused, each with a reason
        assert cam.projection not in ("pinhole",) or "warp" in str(e) or "mirror" in str(e), (name, e)
        return
    back = colmap.read_text(texts["cameras"], texts["images"], texts["points3D"])["images"]["x.jpg"]
    cam2 = Camera.from_doc(back["camera"])
    uv, _ = cam2.project([p["worldM"] for p in g["points"]])
    assert np.abs(uv - np.array([p["pixel"] for p in g["points"]])).max() < 1e-6
    assert np.abs(cam2.centre - cam.centre).max() < 1e-9
    d1 = cam.rays([cam.size[0] / 2, cam.size[1] / 2])[1]
    d2 = cam2.rays([cam.size[0] / 2, cam.size[1] / 2])[1]
    assert np.abs(d1 - d2).max() < 1e-9
    assert ("x.jpg" in texts["lost"]) == ("maskPx" in g["camera"]["imageGeometry"])


def test_a_size_that_disagrees_with_the_operations_is_refused():
    doc = _load("golden_crop-centred.json")["camera"]
    doc["imageGeometry"]["sizePx"] = [3924, 2621]
    with pytest.raises(ValueError, match="disagrees"):
        Camera.from_doc(doc)


def test_opencv_pixels_convert_at_the_edge():
    from tools.cameras.model import from_opencv_pixels, to_opencv_pixels
    assert from_opencv_pixels([0, 0]).tolist() == [0.5, 0.5]
    assert to_opencv_pixels(from_opencv_pixels([3.25, 7])).tolist() == [3.25, 7.0]


def _contracts_checkout() -> Path | None:
    given = os.environ.get("GINNUNG_CONTRACTS_DIR")
    for base in ([Path(given)] if given else [REPO.parent / "infrastructure" / "contracts",
                                              REPO.parent.parent / "infrastructure" / "contracts"]):
        if (base / "cameras" / "schema.json").is_file():
            return base
    return None


def test_the_copies_match_the_contract():
    base = _contracts_checkout()
    if base is None:
        pytest.skip("no infrastructure checkout beside this repo")
    src = base / "cameras"
    pairs = [(src / "schema.json", REPO / "tools" / "cameras" / "contracts" / "cameras" / "schema.json")]
    pairs += [(p, FIX / p.relative_to(src / "fixtures")) for p in (src / "fixtures").rglob("*.json")]
    drift = [str(b) for a, b in pairs if not b.exists() or json.loads(a.read_text(encoding="utf-8"))
             != json.loads(b.read_text(encoding="utf-8"))]
    assert drift == [], "copy these again from infrastructure/contracts/cameras"


def test_a_cubemap_that_is_not_six_faces_wide_is_refused():
    """cameras 1.3: a cubemap is a 6 x 1 strip of square faces; the schema cannot say so, the reader does."""
    doc = _load("golden_cubemap.json")["camera"]
    Camera.from_doc(doc)
    bad = {**doc, "calibration": {**doc["calibration"], "sensorPx": [4096, 1024]},
           "imageGeometry": {**doc["imageGeometry"], "sizePx": [4096, 1024]}}
    with pytest.raises(ValueError, match="6 x 1 strip"):
        Camera.from_doc(bad)
