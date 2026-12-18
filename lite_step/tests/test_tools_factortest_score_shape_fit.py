"""The scorer's shape judged apart from the cameras and the scale (tools/factortest/score.py: ``shapeFit``,
``scaleVerdict``, the sizes' pairing), a result with no scale (``reference: none``) through the contract, and both
in a suite's summary and ratchet."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from lite_step.tests.test_tools_factortest_score import (
    BOXES,
    SPHERES,
    Frame,
    _box_shape,
    _result,
    _truth,
    _write,
)
from tools.factorgraph import se3
from tools.factortest import scene as S
from tools.factortest import score as SC
from tools.results import contract

CONTRACT = Path(__file__).resolve().parent / "fixtures" / "factortest-result"
TAPE = {"between": ["hallc0", "hallc1"], "sigma": 0.01, "what": "a tape along one wall, for these tests"}
GAUGE = {"reference": "none", "gauge": "the distance from photo-01's camera to photo-02's is 1 unit"}


def _with_tape(truth: Path) -> Path:
    """The truth set with a tape in its handoff (``_truth`` makes one with no scale unless it has the figure)."""
    scene = json.loads((truth / "scene.json").read_text(encoding="utf-8"))
    scene["spec"]["tape"] = TAPE
    (truth / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    return truth


def _cameras_elsewhere(doc: dict, truth: Path, R: np.ndarray, b, k: float = 1.0) -> dict:
    """The result with its cameras in another frame than its shape: ``x_run = k R x_true + b``."""
    cams = json.loads((truth / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    for i, c in enumerate(cams):
        cam = doc["cameras"][f"photo-{i + 1:02d}"]
        cam["R"] = (np.asarray(c["R_project_cam"]).T @ R.T).tolist()
        cam["centre"] = (k * R @ np.asarray(c["centre"]) + np.asarray(b, float)).tolist()
    return doc


def _score(tmp: Path, truth: Path, doc: dict) -> dict:
    (tmp / "result.json").unlink(missing_ok=True)
    return SC.score(truth, _write(tmp, doc))


def _boxes(fr: Frame, *, numbering=None, order=None, sizes_as=None, replace=None) -> dict:
    """A box result from the true blocks. ``numbering``: per block, the block axis each bit of a corner's number
    runs along (the contract's own-axes numbering, any of them); ``order``: the 8 corners listed in this order
    instead; ``sizes_as``: per block, the block axis each size is along (default: the numbering's);
    ``replace``: per block, another box in the truth's frame in its place."""
    shape = {}
    for b in BOXES:
        box = (replace or {}).get(b["id"], b)
        lo, hi = np.asarray(box["min"], float), np.asarray(box["max"], float)
        axes = (numbering or {}).get(b["id"], (0, 1, 2))
        Q = np.array([[(hi if k >> axes.index(a) & 1 else lo)[a] for a in range(3)] for k in range(8)])
        Q = Q[list((order or {}).get(b["id"], range(8)))]
        size = (hi - lo)[list((sizes_as or {}).get(b["id"], axes))] * fr.k
        shape[f"{b['id']}.corners"] = {"value": fr.p(Q).tolist(), "covariance": (np.eye(24) * 1e-4).tolist()}
        shape[f"{b['id']}.size"] = {"value": size.tolist(), "covariance": (np.eye(3) * 1e-4).tolist()}
    return shape


def _size_errors(r: dict, part: str) -> dict:
    sizes = r["shape"]["boxes"][part]["sizes"]
    assert sorted(s["trueAxis"] for s in sizes) == ["x", "y", "z"], "each true axis once: the pairing is one to one"
    return {s["trueAxis"]: s["errorScaledM"] for s in sizes}


# --- the shape alone -----------------------------------------------------------------------------------------

def test_a_right_building_with_wrong_cameras_is_still_a_right_building(tmp_path):
    truth = _with_tape(_truth(tmp_path, boxes=BOXES))
    fr = Frame()
    doc = _result(truth, fr, _box_shape(fr))
    turned = se3.so3_exp([0.0, 0.0, math.radians(37.0 + 120.0)])
    r = _score(tmp_path, truth, _cameras_elsewhere(doc, truth, turned, fr.b + [15.0, 0.0, 0.0]))
    # by the cameras the building lies somewhere else
    assert r["cameras"]["positionMaxM"] < 1e-6
    assert min(b["cornerErrorMedianM"] for b in r["shape"]["boxes"].values()) > 1.0
    # by its own shape it is the true one, and the cameras are what is off
    fit = r["shapeFit"]
    assert fit["kind"] == "boxes" and fit["rmsM"] < 1e-9 and fit["maxM"] < 1e-9 and fit["rmsOverSize"] < 1e-9
    assert fit["scale"] == pytest.approx(1.0, abs=1e-9) and fit["sizeM"] == pytest.approx(12.0)
    assert {p: v["trueBlock"] for p, v in fit["parts"].items()} == {"hall": "hall", "tower": "tower"}
    assert fit["cameras"]["matched"] == 5
    assert fit["cameras"]["rotationMeanDeg"] == pytest.approx(120.0, abs=1e-6)
    assert fit["cameras"]["positionRmseM"] > 10.0
    for part in ("hall", "tower"):
        assert _size_errors(r, part) == pytest.approx({"x": 0.0, "y": 0.0, "z": 0.0}, abs=1e-9)
        assert r["shape"]["boxes"][part]["sizesAgainst"]["trueBlock"] == part


def test_the_shapes_fit_does_not_see_the_runs_unit(tmp_path):
    truth = _with_tape(_truth(tmp_path, boxes=BOXES))
    full, small = Frame(), Frame(k=0.8)
    a = _score(tmp_path, truth, _result(truth, full, _box_shape(full, shift=[0.3, 0.1, 0.0])))
    b = _score(tmp_path, truth, _result(truth, small, _box_shape(small, shift=[0.3, 0.1, 0.0])))
    assert a["shapeFit"]["rmsOverSize"] > 1e-3, "a corner 0.3 m off shows"
    assert b["shapeFit"]["rmsOverSize"] == pytest.approx(a["shapeFit"]["rmsOverSize"], rel=1e-9)
    assert b["shapeFit"]["rmsM"] == pytest.approx(a["shapeFit"]["rmsM"], rel=1e-9)
    assert b["shapeFit"]["scale"] == pytest.approx(1.25 * a["shapeFit"]["scale"], rel=1e-9)
    exact = _score(tmp_path, truth, _result(truth, small, _box_shape(small)))
    assert exact["shapeFit"]["scale"] == pytest.approx(1.25, rel=1e-9) and exact["shapeFit"]["rmsM"] < 1e-9
    # the sizes: 20 % short in the run's own metres, right at the fit's scale
    x = next(s for s in exact["shape"]["boxes"]["hall"]["sizes"] if s["trueAxis"] == "x")
    assert x["errorM"] == pytest.approx(-1.6, rel=1e-9) and x["givenScaledM"] == pytest.approx(8.0, rel=1e-9)
    assert x["errorScaledM"] == pytest.approx(0.0, abs=1e-9)
    assert exact["scaleVerdict"]["scaleError"] == pytest.approx(-0.2, rel=1e-9)


@pytest.mark.parametrize("numbering", [(2, 0, 1), (1, 0, 2), (2, 1, 0)])
def test_a_box_numbered_by_other_axes_of_its_own_has_each_size_on_its_own_true_axis(tmp_path, numbering):
    truth = _with_tape(_truth(tmp_path, boxes=BOXES))
    fr = Frame()
    doc = _result(truth, fr, _boxes(fr, numbering={"hall": numbering, "tower": numbering}))
    # cameras tilted against the shape: by them two of a box's edges lie nearest one true axis
    tilted = se3.so3_exp([0.5, -0.4, 0.9])
    r = _score(tmp_path, truth, _cameras_elsewhere(doc, truth, tilted, [4.0, 1.0, 2.0]))
    assert r["shapeFit"]["rmsM"] < 1e-9
    for part in ("hall", "tower"):
        assert _size_errors(r, part) == pytest.approx({"x": 0.0, "y": 0.0, "z": 0.0}, abs=1e-9)
    hall = {s["axis"]: s["trueAxis"] for s in r["shape"]["boxes"]["hall"]["sizes"]}
    assert hall == {i: "xyz"[a] for i, a in enumerate(numbering)}


def test_corners_listed_round_each_floor_and_sizes_in_another_order_are_still_the_right_box(tmp_path):
    """As two real L1 runs wrote them: the corners round the ground then round the roof; the sizes along the
    frame's x, y, z while the corners are numbered z first."""
    truth = _with_tape(_truth(tmp_path, boxes=BOXES))
    fr = Frame()
    ring = [0, 1, 3, 2, 4, 5, 7, 6]
    shape = _boxes(fr, order={"hall": ring, "tower": ring}, sizes_as={"hall": (0, 1, 2), "tower": (0, 1, 2)})
    r = _score(tmp_path, truth, _result(truth, fr, shape))
    assert r["shapeFit"]["rmsM"] < 1e-9
    assert _size_errors(r, "hall") == pytest.approx({"x": 0.0, "y": 0.0, "z": 0.0}, abs=1e-9)
    shape = _boxes(fr, numbering={"hall": (2, 1, 0), "tower": (2, 1, 0)},
                   sizes_as={"hall": (0, 1, 2), "tower": (0, 1, 2)})
    r = _score(tmp_path, truth, _result(truth, fr, shape))
    assert r["shapeFit"]["rmsM"] < 1e-9
    for part in ("hall", "tower"):
        assert _size_errors(r, part) == pytest.approx({"x": 0.0, "y": 0.0, "z": 0.0}, abs=1e-9)
    assert r["shape"]["boxes"]["tower"]["sizesAgainst"]["pairedBy"] == "the length of the box's own edges"


def test_a_tower_typed_3_by_3_by_7_is_not_the_true_tower(tmp_path):
    truth = _with_tape(_truth(tmp_path, boxes=BOXES))
    fr = Frame()
    typed = {"tower": {"min": [8.0, 0.0, 0.0], "max": [11.0, 3.0, 7.0]}}
    r = _score(tmp_path, truth, _result(truth, fr, _boxes(fr, replace=typed)))
    fit = r["shapeFit"]
    assert fit["rmsM"] > 0.3 and fit["rmsOverSize"] > 0.025 and fit["maxM"] > fit["rmsM"]
    assert fit["parts"]["tower"]["trueBlock"] == "tower" and fit["parts"]["tower"]["medianM"] > 0.3
    sizes = {s["trueAxis"]: s for s in r["shape"]["boxes"]["tower"]["sizes"]}
    assert {a: s["errorM"] for a, s in sizes.items()} == pytest.approx({"x": -1.0, "y": -1.0, "z": -1.0})
    assert all(s["errOverSigma"] > 50 for s in sizes.values())


def test_a_mirrored_building_is_not_fitted_by_a_reflection(tmp_path):
    truth = _with_tape(_truth(tmp_path, boxes=BOXES))
    fr = Frame()
    mirrored = {b["id"]: {"min": [b["min"][0], -b["max"][1], 0.0], "max": [b["max"][0], -b["min"][1], b["max"][2]]}
                for b in BOXES}
    r = _score(tmp_path, truth, _result(truth, fr, _boxes(fr, replace=mirrored)))
    assert r["shapeFit"]["rmsM"] > 0.5, "the tower stands on the other side: no turn lays it on the truth"
    assert all(s["errorM"] == pytest.approx(0.0, abs=1e-9) for s in r["shape"]["boxes"]["tower"]["sizes"])


def test_a_part_with_no_true_block_and_a_block_with_no_part_are_named(tmp_path):
    truth = _with_tape(_truth(tmp_path, boxes=BOXES))
    fr = Frame()
    shape = {k: v for k, v in _box_shape(fr).items() if k.startswith("hall.")}
    r = _score(tmp_path, truth, _result(truth, fr, shape))
    # the hall alone (8 x 4 x 4) is the tower's box as well: one of the two true blocks stays without a part
    left = r["shapeFit"]["blocksWithoutAPart"]
    assert r["shapeFit"]["matchedRmsM"] < 1e-9 and len(left) == 1 and left[0] in ("hall", "tower")
    assert f"no part for the true {left[0]}" in r["shapeFit"]["note"]
    assert r["shapeFit"]["points"] == 16
    assert r["shapeFit"]["penaltyPoints"] == 8
    assert r["shapeFit"]["rmsOverSize"] == pytest.approx(0.5 ** 0.5)


def test_tape_override_preserves_truth_and_does_not_trust_run(tmp_path):
    truth = _with_tape(_truth(tmp_path, boxes=BOXES))
    doc = _result(truth, Frame(), _box_shape(Frame())) | {"scale": GAUGE}
    path = _write(tmp_path, doc)
    a = SC.score(truth, path, without_tape=True)
    b = SC.score(truth, path)
    assert a["scaleVerdict"]["tapeWithheld"] and a["scaleVerdict"]["agree"]
    assert b["scaleVerdict"]["handoffHeld"] == ["tape"] and not b["scaleVerdict"]["agree"]
    assert a["shapeFit"] == b["shapeFit"]


def test_spheres_fit_by_their_centres_when_three_are_not_on_one_line(tmp_path):
    three = [*SPHERES, {"id": "knob", "centre": [1.0, 6.0, 0.8], "radius": 1.0, "visibleFraction": 0.9}]
    truth = _truth(tmp_path, spheres=three, middle=(2.0, 2.0))
    fr = Frame(k=0.5)

    def shape(which):
        out = {}
        for s in which:
            out[f"{s['id']}.centre"] = {"value": fr.p(s["centre"]).tolist(), "covariance": (np.eye(3) * 1e-4).tolist()}
            out[f"{s['id']}.radius"] = {"value": s["radius"] * fr.k, "covariance": [[1e-4]]}
        return out
    doc = _result(truth, fr, shape(three)) | {"scale": GAUGE}
    r = _score(tmp_path, truth, _cameras_elsewhere(copy.deepcopy(doc), truth, se3.so3_exp([0.0, 0.0, 2.0]),
                                                   [9.0, 0.0, 0.0], 0.5))
    fit = r["shapeFit"]
    assert fit["kind"] == "spheres" and fit["rmsM"] < 1e-9 and fit["scale"] == pytest.approx(2.0, rel=1e-9)
    assert {p: v["trueSphere"] for p, v in fit["parts"].items()} == {s["id"]: s["id"] for s in three}
    assert fit["cameras"]["rotationMeanDeg"] > 60
    # no metres claimed: the radius is judged at the fit's scale
    r = _score(tmp_path, truth, doc)
    assert r["shape"]["spheres"]["ball"]["radius"]["error"][0] == pytest.approx(0.0, abs=1e-6)
    assert r["shape"]["spheres"]["betweenCentres"][0]["error"][0] == pytest.approx(0.0, abs=1e-6)
    two = _score(tmp_path, truth, _result(truth, fr, shape(SPHERES)) | {"scale": GAUGE})
    assert two["shapeFit"]["kind"] is None and two["shapeFit"]["rmsM"] is None
    assert "needs 3" in two["shapeFit"]["note"]
    assert two["scaleVerdict"]["runUnitFrom"] == "cameras"
    assert two["scaleVerdict"]["runUnitM"] == pytest.approx(2.0, rel=1e-9)


def test_a_tube_fits_by_its_centreline_and_a_straight_one_gives_no_fit(tmp_path):
    s = np.linspace(0, 60, 121)
    line = np.c_[s, 5 * np.sin(s / 10), np.full_like(s, 4.0)]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    tube = {"centreline": line.tolist(), "radius": [3.0] * len(s), "arcM": arc.tolist()}
    truth = _truth(tmp_path, tube=tube, figure={"at": [0.0, -20.0], "height": 1.0, "sigma": 0.002}, middle=(30.0, 0.0))
    fr = Frame(k=0.5)
    pick = line[::12]                              # end to end, as the fit takes the two lines

    def shape(points):
        n = len(points)
        return {"tube.centreline": {"value": fr.p(points).tolist(), "covariance": (np.eye(3 * n) * 0.01).tolist()},
                "tube.radius": {"value": [1.5] * n, "covariance": (np.eye(n) * 0.01).tolist()}}
    doc = _result(truth, fr, shape(pick)) | {"scale": {"reference": "figure", "residual": 0.0, "unit": "m"}}
    r = _score(tmp_path, truth, _cameras_elsewhere(doc, truth, se3.so3_exp([0.0, 0.0, 1.0]), [0.0, 30.0, 0.0], 0.5))
    fit = r["shapeFit"]
    assert fit["kind"] == "tube" and fit["rmsOverSize"] < 2e-3, "the true line at half its size"
    assert fit["scale"] == pytest.approx(2.0, rel=0.01)
    assert fit["cameras"]["rotationMeanDeg"] > 20
    bent = pick.copy()
    bent[5] += [0.0, 0.0, 3.0]
    worse = _score(tmp_path, truth, _result(truth, fr, shape(bent)))
    assert worse["shapeFit"]["rmsM"] > 20 * max(fit["rmsM"], 1e-3)
    straight = np.c_[np.linspace(0, 60, 9), np.zeros(9), np.full(9, 4.0)]
    flat = _score(tmp_path, truth, _result(truth, fr, shape(straight)))
    assert flat["shapeFit"]["kind"] is None and "straight" in flat["shapeFit"]["note"]


# --- the scale, judged apart ---------------------------------------------------------------------------------

def test_a_result_with_no_scale_is_taken_and_its_unit_is_no_error(tmp_path):
    truth = _truth(tmp_path, boxes=BOXES)                         # no tape, no figure
    fr = Frame(k=0.5)
    doc = _result(truth, fr, _box_shape(fr)) | {"scale": GAUGE}
    assert contract.check(doc) == []
    r = _score(tmp_path, truth, doc)
    v = r["scaleVerdict"]
    assert v["handoffHeld"] == [] and v["resultSays"] == "none" and v["agree"] and v["flag"] is None
    assert v["claimsMetres"] is False and v["scaleError"] is None
    assert v["runUnitM"] == pytest.approx(2.0, rel=1e-9) and v["runUnitFrom"] == "shapeFit"
    assert r["shapeFit"]["rmsM"] < 1e-9
    # its sizes are half the true ones in its own unit and right at the fit's scale: no error, no dishonesty
    hall = r["shape"]["boxes"]["hall"]
    assert {s["trueAxis"]: s["errorM"] for s in hall["sizes"]} == pytest.approx({"x": 0.0, "y": 0.0, "z": 0.0}, abs=1e-9)
    assert r["honesty"]["parameters"]["rms"] < 1e-5
    # the same numbers called metres are a scale error of a half, and sizes 8 sigmas and more off
    r = _score(tmp_path, _with_tape(truth), _result(truth, fr, _box_shape(fr)))
    assert r["scaleVerdict"]["scaleError"] == pytest.approx(-0.5, rel=1e-9) and r["scaleVerdict"]["flag"] is None
    assert r["honesty"]["parameters"]["rms"] > 8


def test_a_scale_the_handoff_did_not_hold_and_a_scale_denied_are_flagged(tmp_path):
    truth = _truth(tmp_path, boxes=BOXES)
    fr = Frame()
    claimed = _score(tmp_path, truth, _result(truth, fr, _box_shape(fr)))          # says tape; none was handed over
    v = claimed["scaleVerdict"]
    assert v["handoffHeld"] == [] and v["resultSays"] == "tape" and not v["agree"]
    assert "tape" in v["flag"] and "held no scale" in v["flag"]
    _with_tape(truth)
    assert _score(tmp_path, truth, _result(truth, fr, _box_shape(fr)))["scaleVerdict"]["flag"] is None
    denied = _score(tmp_path, truth, _result(truth, fr, _box_shape(fr)) | {"scale": GAUGE})["scaleVerdict"]
    assert denied["handoffHeld"] == ["tape"] and not denied["agree"] and "held the tape" in denied["flag"]
    other = _result(truth, fr, _box_shape(fr)) | {"scale": {"reference": "figure", "residual": 0.0, "unit": "m"}}
    assert "no figure" in _score(tmp_path, truth, other)["scaleVerdict"]["flag"]


def test_the_contract_takes_no_scale_with_its_gauge_and_refuses_it_with_metres():
    doc = json.loads((CONTRACT / "result_boxes_no_scale.json").read_text(encoding="utf-8"))
    assert doc["scale"]["reference"] == "none" and contract.validate(doc) == [] and contract.check(doc) == []
    want = {"scale_none_with_residual.json": ["scale.residual: not with reference none"],
            "scale_none_without_gauge.json": ["scale.gauge: required"],
            "scale_none_in_metres.json": ["scale.unit: not with reference none", "scale.gauge: required"]}
    for name, reasons in want.items():
        errs = contract.check(json.loads((CONTRACT / "invalid" / name).read_text(encoding="utf-8")))
        for reason in reasons:
            assert any(reason in e for e in errs), (name, errs)
    short = copy.deepcopy(doc)
    short["scale"]["gauge"] = "a unit"
    assert any("scale.gauge" in e for e in contract.validate(short))
    tape = copy.deepcopy(doc)
    tape["scale"] = {"reference": "tape", "residual": 0.001, "unit": "m", "gauge": "x" * 12}
    assert any("scale.gauge: not a field" in e for e in contract.validate(tape))
    assert any("scale.reference" in e for e in contract.validate(doc | {"scale": {"reference": "ruler", "residual": 0.0,
                                                                                 "unit": "m"}}))


# --- the suite's summary and its ratchet ---------------------------------------------------------------------

def _run_score(tmp: Path, truth: Path, doc: dict) -> dict:
    """A run's ``score`` as ``agent/run.py`` records it, from a blind copy that holds only the result."""
    from tools.factortest.agent import run as RUN
    rd = tmp / f"run-{len(list(tmp.glob('run-*')))}"
    handoff = rd / "work" / "handoff" / "L1"
    handoff.mkdir(parents=True)
    (handoff / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    return RUN.score_run(rd, "L1", truth)


def test_a_suite_counts_the_shape_alone_and_no_scale_error_for_a_run_without_a_scale(tmp_path, monkeypatch):
    from tools.factortest.agent import compare as C
    from tools.factortest.agent import run as RUN
    from tools.factortest.agent import suite as SU
    monkeypatch.setattr(RUN, "find_ifc", lambda work, level: None)
    truth = _truth(tmp_path, boxes=BOXES)
    fr = Frame(k=0.5)
    free = _run_score(tmp_path, truth, _result(truth, fr, _box_shape(fr)) | {"scale": GAUGE})
    assert free["scored"] and free["scaleErrorOfTheRun"] is None and free["shapeFitScaleError"] is None
    assert free["scaleReference"] == "none" and free["runUnitM"] == pytest.approx(2.0, rel=1e-9)
    assert free["shapeFitRmsOverSize"] < 1e-9 and free["shapeFitCameraPositionRmseM"] < 1e-6
    turned = _cameras_elsewhere(_result(truth, fr, _box_shape(fr, shift=[0.3, 0.0, 0.0])), truth,
                                se3.so3_exp([0.0, 0.0, 2.0]), [15.0, 0.0, 0.0], 0.5)
    taped = _run_score(tmp_path, truth, turned)
    assert taped["scaleErrorOfTheRun"] == pytest.approx(-0.5, rel=1e-6) and "tape" in taped["scaleFlag"]
    assert taped["shapeFitScaleError"] == pytest.approx(-0.5, abs=0.02)
    assert 1e-3 < taped["shapeFitRmsOverSize"] < 0.02 and taped["cornerErrorMedianM"] > 1.0
    assert taped["shapeFitCameraRotationMeanDeg"] > 60 and taped["cameraRotationMeanDeg"] < 1e-6

    man = {"suite": "L1-new", "level": "L1", "commit": "c" * 40, "models": ["m"], "seeds": [4], "runsPerSeed": 2,
           "budget": {"runUsd": 1, "runMinutes": 45, "suiteUsd": 10}}
    recs = [{"runId": f"r{i}", "model": "m", "seed": 4, "stopReason": "finished", "wallS": 60, "costUsd": 0.1,
             "score": sc} for i, sc in enumerate((free, taped))]
    # an earlier suite: a tighter shape, and a scale error that only runs claiming metres are held against
    old = {"suite": "L1-old", "level": "L1", "commit": "b" * 40,
           "runs": [{"model": "m", "seed": 4, "scored": True, "cameraPositionRmseM": 0.1, "scaleErrorOfTheRun": 0.001,
                     "shapeFitRmsOverSize": 1e-6, "scaleReference": "tape", "metricVersion": taped["metricVersion"]}]}
    (tmp_path / "L1-old").mkdir()
    (tmp_path / "L1-old" / "summary.json").write_text(json.dumps(old), encoding="utf-8")
    s = SU.summarize(man, recs, [], history=tmp_path)
    pm = s["perModel"]["m"]
    assert pm["scaleErrorOfTheRun"]["n"] == 1, "the run with no scale has no scale error to count"
    assert pm["shapeFitRmsOverSize"]["n"] == 2 and pm["shapeFitCameraRotationMeanDeg"]["max"] > 60
    md = SU.summary_md(s, man)
    assert "no scale (unit 2.0000 m)" in md and "shape alone: RMS over the building's size" in md
    assert "r1: the result names the tape as its scale" in md
    assert "shapeFitRmsOverSize" in s["ratchet"]["m"]["metrics"]
    # a row that still carries a number for a run with no scale is not read as a scale error
    rows = [{"model": "m", "seed": 4, "scored": True, "scaleErrorOfTheRun": -0.5, "scaleReference": "none"}]
    assert C._by_seed(rows, "m", "scaleErrorOfTheRun", "size") == {}
    assert C._by_seed([rows[0] | {"scaleReference": "tape"}], "m", "scaleErrorOfTheRun", "size") == {4: [0.5]}
    only_free = SU.summarize(man, recs[:1], [], history=tmp_path)
    assert "scaleErrorOfTheRun" not in only_free["ratchet"]["m"]["failed"]
    assert only_free["ratchet"]["m"]["metrics"]["scaleErrorOfTheRun"]["verdict"] == "unresolved"


# --- the scene's words ---------------------------------------------------------------------------------------

def test_the_l1_tape_says_which_wall_it_lies_along():
    spec = S.load("L1", "church")
    assert spec["tape"]["what"] == "along the foot of the low block's long wall, from corner to corner"
    hall = next(b for b in spec["boxes"] if b["id"] == "hall")
    truth = S.scene_truth(spec, 1.0, 0)
    a, b = (truth[k] for k in spec["tape"]["between"])
    assert np.linalg.norm(a - b) == pytest.approx(hall["max"][0] - hall["min"][0]) == 8.0
