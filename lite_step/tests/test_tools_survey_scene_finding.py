"""tools/survey scene --finding: a `depth` or `shape` finding drawn as an evidence scene (the layers contract).

A finding is a sentence and a number in a report; a person needs to see it: the element, the measured surface
beside it, the frame it was measured on. Here the scene's claim, box, measurement line and frame come from the
finding, and every number is the report's. The models are known boxes and the evidence is rendered from a known
change (a balcony built 0.5 m too deep, a head 0.5 m too narrow on the east), so every right answer is known.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
cv2 = pytest.importorskip("cv2")

from tools.survey import PerspectiveCamera  # noqa: E402
from tools.survey import layers as L  # noqa: E402
from tools.survey.__main__ import main as survey_main  # noqa: E402
from tools.survey.camera import basis  # noqa: E402
from tools.survey.depth import run_depth  # noqa: E402
from tools.survey.drone import Drone, rays  # noqa: E402
from tools.survey.intake import _record, add_source  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402
from tools.survey.shape import compare  # noqa: E402

NOW = "2026-12-04T12:00:00Z"
COMMIT = "3f9c0a1b2c3d4e5f60718293a4b5c6d7e8f90123"
W, H = 320, 240
S = 37.0  # metres per reconstruction unit


def box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float32)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4],
         [1, 5, 7], [1, 7, 3]]
    return v, np.array(f, dtype=np.int32)


def facade(balcony_y=-1.5):
    return Scene.from_meshes([("G-F", "wall:facade", "IfcWall", *box(-6, 0, 0, 6, 0.4, 9)),
                              ("G-B", "slab:balcony", "IfcSlab", *box(-2, balcony_y, 3, 2, 0, 3.4))])


def figure(head_east=1.0):
    return Scene.from_meshes([("G-R", "covering:robe", "IfcCovering", *box(-1, -1, 0, 1, 1, 6)),
                              ("G-H", "covering:head", "IfcCovering", *box(-1, -1, 6, head_east, 1, 10))])


CAM = PerspectiveCamera.look_at((0.0, -20.0, 6.0), (0.0, 0.0, 3.5), 50.0, W, H)
SOUTH = PerspectiveCamera.look_at((0.0, -30.0, 5.0), (0.0, 0.0, 5.0), 30.0, W, H)


@pytest.fixture
def model_is(monkeypatch):
    def use(scene):
        monkeypatch.setattr(Scene, "from_ifc", classmethod(lambda cls, *a, **k: scene))
        return scene
    return use


def _frame(tmp_path, cam, kind="photo") -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    pic = tmp_path / "frame.png"
    cv2.imwrite(str(pic), np.full((H, W, 3), 200, np.uint8))
    src = add_source(tmp_path, pic, kind=kind, title="frame", now=NOW)
    _record(tmp_path, {"source": src["id"], "version": 1, "camera": cam.to_contract(), "method": "reconstruction",
                       "residualMm": 0.0, "gate": "passed", "frozenAt": NOW, "reason": "test",
                       "alignment": {"method": "points", "scale": S}})
    return src["id"]


def _depth_report(tmp_path, model_is) -> tuple[str, dict]:
    """The balcony built 2.0 m deep, the reconstruction measured it 1.5 m deep."""
    model_is(facade(balcony_y=-2.0))
    sid = _frame(tmp_path, CAM)
    f = Drone(facade(balcony_y=-1.5)).render(CAM)
    _, _, fwd = basis(CAM.direction, CAM.up)
    z = f.depth * (rays(CAM)[..., 3:].astype(np.float64) @ fwd)
    np.save(tmp_path / "depth.npy", (np.where(np.isfinite(z), z, 0.0) / S).astype(np.float32))
    return sid, run_depth(tmp_path, sid, "depth.npy")


def _shape_report(tmp_path, model_is, kind="photo") -> str:
    """The head built 1.0 m east of the axis; the photo shows it reaching 1.5 m."""
    model = model_is(figure(head_east=1.0))
    sid = _frame(tmp_path, SOUTH, kind=kind)
    picture = Drone(figure(head_east=1.5)).render(SOUTH).element >= 0
    frame = Drone(model).render(SOUTH)
    r = compare(picture, frame.element, frame.depth, SOUTH, [e.label for e in model.elements])
    report = {"version": "1.0", "source": sid, "cameraVersion": 1, "model": "output.ifc", "elements": [],
              "overlay": f"shape/{sid}-v1.png", **r}
    out = tmp_path / "survey" / "shape" / f"{sid}-v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report), encoding="utf-8")
    return sid


def _run(argv, capsys) -> tuple[int, dict]:
    capsys.readouterr()
    code = survey_main(argv)
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_a_depth_finding_becomes_a_scene_with_its_numbers_line_and_frame(tmp_path, model_is, capsys):
    sid, report = _depth_report(tmp_path, model_is)
    assert report["findings"][0]["element"] == "slab:balcony"
    code, out = _run(["scene", "--workdir", str(tmp_path), "--id", "balcony-depth", "--model-commit", COMMIT,
                      "--finding", f"survey/depth/{sid}-v1.json", "--round", "3"], capsys)
    assert code == 0, out
    scene = json.loads((tmp_path / "model" / "evidence" / "balcony-depth" / "scene.json").read_text(encoding="utf-8"))
    assert L.check_scene(scene) is None
    f = report["findings"][0]
    claim = scene["claim"]
    assert claim["refs"] == ["slab:balcony"] and claim["text"] == f["text"]
    assert claim["valueMm"] == f["medianMm"] == pytest.approx(-500, abs=30)
    assert claim["from"] == {"tool": "survey depth", "round": 3, "finding": f"survey/depth/{sid}-v1.json#0"}
    m = scene["measurements"][0]
    # the reconstruction's surface is half a metre farther from the camera than the model's: the line spans it
    assert m["differenceMm"] == m["evidenceMm"] - m["modelMm"] == pytest.approx(500, abs=30)
    _, _, fwd = basis(CAM.direction, CAM.up)
    assert float((np.array(m["to"]) - np.array(m["from"])) @ fwd) == pytest.approx(0.5, abs=0.03)
    lo, hi = np.array(scene["box"]["min"]), np.array(scene["box"]["max"])
    assert np.all(lo <= [-2, -2, 3]) and np.all(hi >= [2, 0, 3.4]), "the box holds the balcony"
    assert np.all(hi - lo < [6, 4, 3]), "and not the whole facade"
    assert scene["frames"] == "frames.json" and out["frames"] == [sid]
    assert scene["source"]["kind"] == "video"
    # for the topic the finding answers: the scene's camera, its element selected by GlobalId
    assert out["viewpoint"]["components"] == {"selection": [{"ifc_guid": "G-B"}]}
    assert out["viewpoint"]["perspective_camera"] == scene["view"]["perspective_camera"]


def test_a_shape_finding_on_a_photo_draws_the_shortfall_across_its_side(tmp_path, model_is, capsys):
    sid = _shape_report(tmp_path, model_is)
    report = json.loads((tmp_path / "survey" / "shape" / f"{sid}-v1.json").read_text(encoding="utf-8"))
    f = report["findings"][0]
    assert f["kind"] == "falls_short" and f["elements"][0] == "covering:head"
    code, out = _run(["scene", "--workdir", str(tmp_path), "--id", "head-east", "--model-commit", COMMIT,
                      "--finding", f"survey/shape/{sid}-v1.json"], capsys)
    assert code == 0, out
    scene = json.loads((tmp_path / "model" / "evidence" / "head-east" / "scene.json").read_text(encoding="utf-8"))
    assert L.check_scene(scene) is None
    assert scene["claim"]["refs"] == f["elements"] and scene["claim"]["valueMm"] == f["meanMm"]
    assert scene["source"]["kind"] == "photos"
    m = scene["measurements"][0]
    # the picture's edge lies 0.5 m east of the model's, at the head's height
    assert m["differenceMm"] == pytest.approx(500, abs=60)
    a, b = np.array(m["from"]), np.array(m["to"])
    assert a[0] == pytest.approx(1.0, abs=0.08) and b[0] == pytest.approx(1.5, abs=0.08)
    assert 6.0 <= a[2] <= 10.0 and abs(a[2] - b[2]) < 1e-6


def test_what_a_scene_cannot_show_is_refused_with_the_reason(tmp_path, model_is, capsys):
    sid = _shape_report(tmp_path / "drawing", model_is, kind="elevation")
    code, out = _run(["scene", "--workdir", str(tmp_path / "drawing"), "--id", "head", "--model-commit", COMMIT,
                      "--finding", f"survey/shape/{sid}-v1.json"], capsys)
    assert code == 2 and "elevation" in out["error"] and "video, lidar or photos" in out["error"]
    sid, _ = _depth_report(tmp_path / "depth", model_is)
    rel = f"survey/depth/{sid}-v1.json"
    code, out = _run(["scene", "--workdir", str(tmp_path / "depth"), "--id", "x", "--model-commit", COMMIT,
                      "--finding", rel, "--index", "9"], capsys)
    assert code == 2 and "--index 9" in out["error"]
    code, out = _run(["scene", "--workdir", str(tmp_path / "depth"), "--id", "x", "--model-commit", COMMIT,
                      "--finding", rel, "--spec", rel], capsys)
    assert code == 2 and "--spec" in out["error"] and "--finding" in out["error"]
    assert not (tmp_path / "depth" / "model" / "evidence" / "x").exists()
