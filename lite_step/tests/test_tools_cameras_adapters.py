"""The EXIF and BCF adapters of contract cameras 1.0: EXIF gives every reading of a picture that may be cropped or
resized, with the lens rules' focal lengths; BCF round trips what it can hold, lists what it loses, and knows its
own exports when they come back."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.cameras import bcf, exif
from tools.cameras.model import Camera
from tools.factorgraph import lenses

FIX = Path(__file__).resolve().parent / "fixtures" / "cameras"


def _golden(name: str) -> dict:
    return json.loads((FIX / f"golden_{name}.json").read_text(encoding="utf-8"))


def _eff_f(reading: dict) -> float:
    doc = {"version": "1.0", "calibration": reading["calibration"], "imageGeometry": reading["imageGeometry"],
           "pose": {"frame": {"kind": "project"}, "R": np.eye(3).tolist(), "centreM": [0, 0, 0]}}
    K, _, _ = Camera.from_doc(doc).effective_pinhole()
    return K[0, 0]                          # lenses scales by width; a rounded resize is not square


def test_esb_d750_crop_or_resize_gives_both_readings_with_the_lens_rules_focals():
    ex = {"Model": "NIKON D750", "FocalLength": "35"}
    orig, work = (3924, 2620), (1600, 1068)
    rs = exif.readings(ex, orig, work)
    assert [r["reading"] for r in rs] == ["crop", "resize"]
    want = lenses.lens(ex, orig, work)
    assert abs(_eff_f(rs[0]) - want["focalPx"]) < 0.06            # lenses rounds to 0.1 px
    assert abs(_eff_f(rs[1]) - want["ifResizedFocalPx"]) < 0.06
    # a crop reading keeps the pixel pitch: its focal is 1/r longer than the resize reading's
    assert _eff_f(rs[0]) / _eff_f(rs[1]) == pytest.approx(6016 / 3924, rel=1e-9)


def test_orientation_six_turns_the_picture_upright():
    ex = {"Model": "NIKON D750", "FocalLength": "50", "Orientation": 6}
    rs = exif.readings(ex, (6016, 4016), (4016, 6016))
    assert rs[0]["reading"] == "full"
    doc = {"version": "1.0", "calibration": rs[0]["calibration"], "imageGeometry": rs[0]["imageGeometry"],
           "pose": {"frame": {"kind": "project"}, "R": np.eye(3).tolist(), "centreM": [0, 0, 0]}}
    K, R, _ = Camera.from_doc(doc).effective_pinhole()
    assert K[0, 2] == pytest.approx(2008) and K[1, 2] == pytest.approx(3008)
    assert not np.allclose(R, np.eye(3))                      # the quarter turn is folded into the pose


def test_35mm_equivalent_says_it_assumes_the_whole_frame_and_no_focal_gives_nothing():
    rs = exif.readings({"Model": "Pixel 7", "FocalLengthIn35mmFilm": 24}, (4080, 3072), (4080, 3072))
    assert rs[0]["reading"] == "whole-frame" and "whole frame" in rs[0]["assumed"][0]
    assert exif.readings({"Model": "Pixel 7"}, (4080, 3072), (4080, 3072)) == []


@pytest.mark.parametrize("name", ["pinhole", "viewer-frame", "orthographic"])
def test_bcf_round_trip_of_a_camera_it_holds(name):
    g = _golden(name)
    out = bcf.write(g["camera"], solution_ref="round-1/solve-1/c-1")
    assert not any("principal" in x or "square" in x for x in out["lost"])
    back = Camera.from_doc(bcf.read(out["viewpoint"], g["camera"]["imageGeometry"]["sizePx"],
                                    frame=g["camera"]["pose"]["frame"]))
    uv, _ = back.project([p["worldM"] for p in g["points"]])
    assert np.abs(uv - np.array([p["pixel"] for p in g["points"]])).max() < 1e-6


def test_bcf_lists_an_off_centre_principal_point_and_refuses_a_fisheye():
    assert "an off-centre principal point" in bcf.write(_golden("crop-offcentre")["camera"])["lost"]
    with pytest.raises(ValueError, match="pinhole or an orthographic"):
        bcf.write(_golden("fisheye-equisolid")["camera"])
    with pytest.raises(ValueError, match="pinhole or an orthographic"):
        bcf.write(_golden("mirror")["camera"])


def test_a_bcf_viewpoint_we_exported_is_recognised_when_it_comes_back():
    ref = "round-3/solve-7/c-1a2b"
    vp = bcf.write(_golden("pinhole")["camera"], solution_ref=ref)["viewpoint"]
    assert bcf.is_our_export(vp, [ref])
    moved = {**vp, "guid": "0c8e6b9e-1b9a-4f53-9d2e-3b1f00000000"}   # a person moved it: a new viewpoint
    assert not bcf.is_our_export(moved, [ref])
    assert any("solution reference" in x for x in bcf.write(_golden("pinhole")["camera"])["lost"])


def test_bcf_aspect_ratio_that_disagrees_with_the_picture_is_refused():
    vp = bcf.write(_golden("pinhole")["camera"])["viewpoint"]
    with pytest.raises(ValueError, match="aspect ratio"):
        bcf.read(vp, (1000, 1000))
