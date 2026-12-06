"""A round's items: earlier rounds go, each finding becomes an evidence scene (layers 1.5, survey 1.7)."""
from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from tools.survey import layers as L
from tools.survey import round_items as R

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def _report(element: str, lo, hi) -> dict:
    return {"groups": [{"element": element, "worldMin": list(lo), "worldMax": list(hi)}]}


def _shift(element: str, d_mm, sources=("f1",), consensus="agreed", unknown=None) -> dict:
    return {"element": element, "displacementMm": list(d_mm), "consensus": consensus, "sources": list(sources),
            "seenBy": list(sources), "measured": 2, "residualMm": 3.5, "unknownAxes": unknown or []}


def test_earlier_rounds_go_and_the_rest_stays(tmp_path):
    rounds = tmp_path / "survey" / "rounds"
    for name in ("1", "2", "3", "4", "03", "notes"):
        (rounds / name / "shots").mkdir(parents=True)
        (rounds / name / "shots" / "a.json").write_text("{}", encoding="utf-8")
    assert R.forget_earlier_rounds(rounds, 3) == [1, 2]
    assert sorted(p.name for p in rounds.iterdir()) == ["03", "3", "4", "notes"], \
        "only whole-number folders below n go; a later round and anything else stay"
    assert R.forget_earlier_rounds(rounds, 3) == [], "running it again deletes nothing"
    assert R.forget_earlier_rounds(tmp_path / "none", 5) == [], "no rounds folder is no work"


def test_scene_ids_are_slugs_unique_and_short():
    taken: set[str] = set()
    assert R.scene_id(3, "Wall_North 02", taken) == "r3-wall-north-02"
    assert R.scene_id(3, "wall north 02", taken) == "r3-wall-north-02-2", "a clash gets a number"
    assert R.scene_id(3, "wall-north-02", taken) == "r3-wall-north-02-3"
    assert R.scene_id(1, "___", taken) == "r1-element", "nothing left of the name still makes an id"
    long = R.scene_id(12, "x" * 200, taken)
    assert len(long) <= 63 and long.startswith("r12-")
    again = R.scene_id(12, "x" * 200, taken)
    assert len(again) <= 63 and again != long and again.endswith("-2")


def test_a_finding_becomes_a_round_evidence_scene_that_reads_back(tmp_path):
    out = tmp_path / "survey" / "rounds" / "2"
    found = {"shifts": [_shift("Beam B1", (120.0, -40.0, 0.0), unknown=["z"])]}
    reports = [_report("Beam B1", (0, 0, 2.5), (4, 0.2, 2.8)), _report("Beam B1", (-1, 0, 2.5), (3, 0.3, 2.8))]
    ids = R.finding_scenes(tmp_path, out, 2, found, reports, tol_m=0.02, model_commit=COMMIT)
    assert ids == ["r2-beam-b1"]
    doc = json.loads((out / "evidence" / "r2-beam-b1" / "scene.json").read_text(encoding="utf-8"))
    assert L.check_scene(doc) is None, L.check_scene(doc)
    assert doc["evidence"] == L.ROUND_EVIDENCE and doc["round"] == 2 and doc["source"]["kind"] == "survey"
    m = doc["measurements"][0]
    size = float(np.hypot(120.0, 40.0))
    assert m["evidenceMm"] == pytest.approx(size, abs=0.1) and m["modelMm"] == 0.0
    centre = np.array([1.5, 0.15, 2.65])  # the union of both shots' boxes
    assert np.allclose(m["from"], centre) and np.allclose(m["to"], centre + [0.12, -0.04, 0.0])
    assert "unknown" in doc["claim"]["text"], "an axis no picture sees is said"
    assert doc["claim"]["toleranceMm"] == 20.0 and doc["claim"]["from"]["round"] == 2
    lo, hi = np.array(doc["box"]["min"]), np.array(doc["box"]["max"])
    assert (lo <= [-1, -0.04, 2.5]).all() and (hi >= [4, 0.3, 2.8]).all(), "the box holds the element and the shift"


def test_frames_come_only_from_perspective_sources(tmp_path):
    cv2 = pytest.importorskip("cv2")
    survey = tmp_path / "survey"
    (survey / "sources").mkdir(parents=True)
    cv2.imwrite(str(survey / "sources" / "f1.png"), np.full((300, 400, 3), 90, dtype=np.uint8))
    cv2.imwrite(str(survey / "sources" / "plan.png"), np.full((300, 400, 3), 90, dtype=np.uint8))
    (survey / "sources.json").write_text(json.dumps({"version": "1.1", "sources": [
        {"id": "f1", "file": "sources/f1.png"}, {"id": "plan", "file": "sources/plan.png"}]}), encoding="utf-8")
    camera = {"kind": "perspective", "viewPoint": [2, -6, 1.7], "direction": [0, 1, 0], "upVector": [0, 0, 1],
              "fieldOfView": 60, "imageW": 400, "imageH": 300}
    (survey / "cameras.json").write_text(json.dumps({"version": "1.2", "cameras": [
        {"source": "f1", "version": 1, "gate": "passed", "camera": camera},
        {"source": "plan", "version": 1, "gate": "passed", "camera": {"kind": "ortho"}}]}), encoding="utf-8")
    out = survey / "rounds" / "1"
    found = {"shifts": [_shift("Slab", (0.0, 0.0, 30.0), sources=("f1", "plan"))]}
    ids = R.finding_scenes(tmp_path, out, 1, found, [_report("Slab", (0, 0, 0), (5, 5, 0.2))], tol_m=0.01,
                           model_commit=COMMIT)
    root = out / "evidence" / ids[0]
    frames = json.loads((root / "frames.json").read_text(encoding="utf-8"))
    assert [f["id"] for f in frames["items"]] == ["f1"], "a drawing's ortho camera is not a frame"
    assert L.check_scene(json.loads((root / "scene.json").read_text(encoding="utf-8"))) is None


def test_no_commit_means_no_scene_and_says_why(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    found = {"shifts": [_shift("Wall", (50.0, 0.0, 0.0))]}
    with caplog.at_level(logging.WARNING, logger="tools.survey.round_items"):
        ids = R.finding_scenes(tmp_path, tmp_path / "out", 4, found, [_report("Wall", (0, 0, 0), (1, 1, 1))],
                               tol_m=0.02)
    assert ids == [] and not (tmp_path / "out").exists()
    assert "without an evidence scene" in caplog.text and "git commit" in caplog.text


def test_a_finding_no_shot_measured_is_skipped_loudly(tmp_path, caplog):
    found = {"shifts": [_shift("Ghost", (10.0, 0.0, 0.0)), _shift("Wall", (10.0, 0.0, 0.0))]}
    with caplog.at_level(logging.WARNING, logger="tools.survey.round_items"):
        ids = R.finding_scenes(tmp_path, tmp_path / "out", 1, found, [_report("Wall", (0, 0, 0), (1, 1, 1))],
                               tol_m=0.02, model_commit=COMMIT)
    assert ids == ["r1-wall"] and "no box for Ghost" in caplog.text


def test_round_scenes_are_written_where_their_round_is(tmp_path):
    out = tmp_path / "survey" / "rounds" / "7"
    R.finding_scenes(tmp_path, out, 7, {"shifts": [_shift("Wall", (10.0, 0.0, 0.0))]},
                     [_report("Wall", (0, 0, 0), (1, 1, 1))], tol_m=0.02, model_commit=COMMIT)
    scene = out / "evidence" / "r7-wall" / "scene.json"
    assert json.loads(scene.read_text(encoding="utf-8"))["round"] == 7
    assert R.forget_earlier_rounds(out.parent, 8) == [7] and not scene.exists(), "the next round takes it away"
