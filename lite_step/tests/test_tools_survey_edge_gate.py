"""The camera gate on the model's own outline (spec C5, `intake.gate_camera(edges=...)`, `python -m tools.survey
camera --edges`).

A synthetic photo with a known camera: a box on a textured ground under a pale sky, drawn 4x finer and averaged
down so its edges fall between pixels as a photo's do. The structure mask counts the ground as building, so the
old gate can fail the true camera; the photo's edge found along the model's outline (snapped) or traced lies on
it. A camera turned by a few pixels must fail, so the gate can fail,
and a pan, which moves only the sides, fails in its worst direction though the whole outline's median passes."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
cv2 = pytest.importorskip("cv2")

from tools.survey import intake
from tools.survey.camera import PerspectiveCamera
from tools.survey.intake import IntakeError, add_source, gate_camera
from tools.survey.raycast import Raycaster
from tools.survey.scene import Scene

W, H, FINE = 320, 240, 4
NOW = "2026-12-13T12:00:00Z"


def _box(x0, y0, z0, x1, y1, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return v, np.array(f)


SCENE = Scene.from_meshes([("A", "hall", "IfcBuildingElementProxy", *_box(-2, -1.5, 0, 2, 1.5, 3))])
#: eye at 1.6 m: the horizon crosses the box, so its lower outline lies against the ground
EYE, AT = (9.0, -11.0, 1.6), (0.0, 0.0, 1.2)
CAM = PerspectiveCamera.look_at(EYE, AT, 40.0, W, H)


def _turned(cam: PerspectiveCamera, px: float) -> PerspectiveCamera:
    """The camera panned sideways so the model moves ``px`` pixels in the picture."""
    deg = math.degrees(math.atan(px / cam.focal_px))
    eye = np.asarray(cam.position)
    d = np.asarray(cam.direction)
    a = math.radians(deg)
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return PerspectiveCamera.look_at(tuple(eye), tuple(eye + turn @ d), cam.fov_v_deg, cam.image_w, cam.image_h)


def _photo(cam: PerspectiveCamera) -> np.ndarray:
    """The photo the camera takes, drawn FINE times finer and averaged down."""
    fine = PerspectiveCamera(cam.position, cam.direction, cam.up, cam.fov_v_deg, W * FINE, H * FINE)
    hit = Raycaster(SCENE).render(fine).hit
    xs, ys = np.meshgrid(np.arange(W * FINE) + 0.5, np.arange(H * FINE) + 0.5)
    _, dirs = fine.ray(np.stack([xs.ravel(), ys.ravel()], axis=1))
    up = dirs[:, 2].reshape(H * FINE, W * FINE)
    rng = np.random.default_rng(3)
    img = np.empty((H * FINE, W * FINE, 3), np.float64)
    img[:] = (235, 215, 190)                                            # sky, BGR
    ground = up < 0
    tex = cv2.resize(rng.uniform(40, 130, (H // 2, W // 2)), (W * FINE, H * FINE), interpolation=cv2.INTER_NEAREST)
    img[ground] = np.stack([tex * 0.8, tex, tex * 0.7], axis=-1)[ground]   # a mottled field
    img[hit] = (70, 75, 80)                                             # the hall
    small = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    return np.clip(small + rng.normal(0, 2.0, small.shape), 0, 255).astype(np.uint8)


def _survey(tmp_path: Path) -> Path:
    path = tmp_path / "in" / "photo-01.png"
    path.parent.mkdir()
    cv2.imwrite(str(path), _photo(CAM))
    add_source(tmp_path, path, kind="photo", title="Photo", now=NOW, source_id="photo-01")
    return tmp_path


def _gate(wd: Path, cam: PerspectiveCamera, **kw) -> dict:
    return gate_camera(wd, "photo-01", cam.to_contract(), SCENE, method="person", now=NOW, reason="test", **kw)


def _trace(points: np.ndarray, kind: str = "sky") -> dict:
    return {"version": "2.1", "photo": "photo-01", "image": "photos/photo-01.png",
            "parts": [{"owner": "hall", "stretches": [{"id": "s1", "kind": kind, "source": "person",
                                                        "points": [[round(float(u), 2), round(float(v), 2)] for u, v in points]}]}]}


def _true_outline() -> np.ndarray:
    """The hall's outline as the true camera draws it, in the trace's pixels (top-left pixel's centre at 0, 0):
    every 3rd boundary pixel of the hit mask, moved half a pixel onto the boundary."""
    hit = Raycaster(SCENE).render(CAM).hit.astype(np.uint8)
    c, _ = cv2.findContours(hit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return c[0][::3, 0, :].astype(np.float64)


def test_the_true_camera_passes_on_the_snapped_edge_where_the_mask_gate_fails_it(tmp_path):
    wd = _survey(tmp_path)
    old = _gate(wd, CAM)                     # the mask: the field below the horizon counts as building
    new = _gate(wd, CAM, edges="snapped")
    assert new["gate"] == "passed", new["reason"]
    e = new["edgeGate"]
    assert e["edges"] == "snapped" and e["tolPx"] == intake.EDGE_GATE_PX
    assert e["points"] >= intake.EDGE_MIN_POINTS and e["worstDirectionPx"] <= 1.0, e
    assert old["agreement"]["outlineWithinPx"] < intake.OUTLINE_GATE and old["gate"] == "failed", old["agreement"]
    assert "edgeGate" not in old


def test_a_camera_turned_by_four_pixels_fails_the_snapped_edge(tmp_path):
    wd = _survey(tmp_path)
    off = _gate(wd, _turned(CAM, 4.0), edges="snapped")
    assert off["gate"] == "failed"
    e = off["edgeGate"]
    assert e["worstDirectionPx"] > intake.EDGE_GATE_PX and "in its worst direction" in off["reason"]
    # the pan moves the hall's sides, not its top and foot: over the whole outline the median would pass it
    assert e["medianPx"] <= intake.EDGE_GATE_PX, e
    near = _gate(wd, _turned(CAM, 0.5), edges="snapped")
    assert near["gate"] == "passed", near["reason"]


@pytest.mark.xfail(strict=True, reason="lite-step#257: the snapped outline under-reads a far edge (8 px reads 1.5)")
def test_a_camera_turned_by_eight_pixels_fails_the_snapped_edge(tmp_path):
    far = _gate(_survey(tmp_path), _turned(CAM, 8.0), edges="snapped")
    assert far["gate"] == "failed", far["edgeGate"]


def test_a_trace_on_the_outline_passes_and_one_four_pixels_off_fails(tmp_path):
    wd = _survey(tmp_path)
    pts = _true_outline()
    on = _gate(wd, CAM, edges="traced", trace_doc=_trace(pts))
    assert on["gate"] == "passed", on["reason"]
    assert on["edgeGate"]["worstDirectionPx"] <= 0.5 and on["edgeGate"]["points"] == len(pts)
    off = _gate(wd, CAM, edges="traced", trace_doc=_trace(pts + [4.0, 0.0]))
    assert off["gate"] == "failed" and off["edgeGate"]["worstDirectionPx"] >= 3.0, off["edgeGate"]
    # an inner edge or a cast shadow is not the outline: a trace of only those gives the gate nothing to measure
    none = _gate(wd, CAM, edges="traced", trace_doc=_trace(pts + [4.0, 0.0], kind="body"))
    assert none["gate"] == "failed" and none["edgeGate"]["points"] == 0 and "under the" in none["reason"]


def test_the_gate_refuses_an_unknown_mode_and_a_traced_gate_without_its_trace(tmp_path):
    wd = _survey(tmp_path)
    with pytest.raises(IntakeError, match="edges must be one of"):
        _gate(wd, CAM, edges="outline")
    with pytest.raises(IntakeError, match="needs the photo's trace"):
        _gate(wd, CAM, edges="traced")


def test_the_cli_gates_a_solved_camera_on_the_snapped_edge_by_default(tmp_path, monkeypatch, capsys):
    from tools.survey import __main__ as cli

    wd = _survey(tmp_path)
    (wd / "cam.json").write_text(json.dumps(_turned(CAM, 4.0).to_contract()), encoding="utf-8")
    (wd / "seed.json").write_text(json.dumps(CAM.to_contract()), encoding="utf-8")
    monkeypatch.setattr(cli, "_eyes", lambda args: _Eyes())
    code = cli.main(["camera", "--workdir", str(wd), "--source", "photo-01", "--camera", "cam.json", "--seed",
                     "seed.json", "--model-version", "1", "--reason", "a test"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 1 and out["fit"] == "failed" and out["edgeGate"]["edges"] == "snapped"


class _Eyes:
    def __enter__(self):
        return SCENE

    def __exit__(self, *exc):
        return False


# -- the C5 table, on run 4's own files where they are (the workspace's, not the repo's: the photos are not shipped) --

RUN4 = Path(__file__).resolve().parents[4] / "infrastructure" / "factortest-runs" / "2026-12-13-run4"
BLIND = Path(__file__).resolve().parents[3]
#: (level, photo, metres off truth, passes): L3's best and worst, L7's best and its two worst
C5 = [("L3", "photo-05", 0.030, True), ("L3", "photo-07", 0.147, True), ("L7", "photo-01", 0.28, True),
      ("L7", "photo-10", 0.62, True), ("L7", "photo-06", 4.97, False), ("L7", "photo-09", 2.80, False)]


@pytest.mark.skipif(not (RUN4 / "L7" / "result.json").exists() or not (BLIND / "lite-step-run4-l7").exists(),
                    reason="run 4's results and blind worktrees are not here")
@pytest.mark.parametrize("level,photo,off_m,passes", C5)
def test_run_4_cameras_through_the_edge_gate(level, photo, off_m, passes):
    """L3's worst camera (147 mm) passes: its error is shared with the model fitted to it (1.2 of its sigma), and
    no test of one photo against that model can see it. L7's two worst read 2.0 px and fail."""
    from tools.survey.camera import camera_from_contract
    from tools.survey.sensor import look, open_sensor

    res = json.loads((RUN4 / level / "result.json").read_text(encoding="utf-8"))
    cams = res["cameras"] if isinstance(res["cameras"], dict) else {c["id"]: c for c in res["cameras"]}
    blind = BLIND / f"lite-step-run4-{level.lower()}"
    if level == "L3":
        img = cv2.imread(str(blind / "handoff" / "L3" / "photos" / f"{photo}.png"))
        K = cams[photo]["K"]
    else:
        img = cv2.imread(str(RUN4 / "L7" / "photos" / f"{photo}.jpg"))
        K = json.loads((blind / "handoff" / "L7" / "evidence.json").read_text(encoding="utf-8"))["photos"][0]["K"]
    R = np.asarray(cams[photo]["R"]).T            # result.json: world to camera; a camera_pose: camera to project
    h, w = img.shape[:2]
    cam = camera_from_contract({"kind": "perspective", "viewPoint": cams[photo]["centre"], "direction": R[:, 2].tolist(),
                                "upVector": (-R[:, 1]).tolist(), "fieldOfView": math.degrees(2 * math.atan(h / 2 / K[1][1])),
                                "imageW": w, "imageH": h, "principalPointPx": [K[0][2] + 0.5, K[1][2] + 0.5]})
    s = open_sensor(blind / "output.ifc", backend="raycast")
    try:
        e = intake.edge_distance(img, look(s, cam), cam)
    finally:
        s.close()
    assert (e["worstDirectionPx"] <= intake.EDGE_GATE_PX) == passes, (off_m, e)
