"""tools/survey/edges: false colours, edge maps and an outline searched as one smooth path.

Every picture here is drawn from a known boundary, so the right answer is known. The hard case is the one an L4
agent missed: two surfaces of the same brightness that differ only in their pattern.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
cv2 = pytest.importorskip("cv2")

from tools.survey import edges as E  # noqa: E402
from tools.survey.__main__ import main  # noqa: E402

H, W = 160, 240


def _two_patterns(edge_x: float, seed: int = 3) -> np.ndarray:
    """Left of ``edge_x`` a fine pattern, right of it a coarse one, both mean grey 0.5 with the same spread, so
    no brightness step marks the boundary: only the pattern does."""
    rng = np.random.default_rng(seed)
    fine = cv2.resize(rng.random((H // 2, W // 2)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    coarse = cv2.resize(rng.random((H // 12, W // 12)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    fine = (fine - fine.mean()) / fine.std() * 0.15 + 0.5
    coarse = (coarse - coarse.mean()) / coarse.std() * 0.15 + 0.5
    x = np.arange(W)[None, :] + 0.5
    a = np.clip(x - edge_x + 0.5, 0, 1)  # area-weighted step, so the boundary is exact to a sub-pixel
    grey = (1 - a) * fine + a * coarse
    return (np.repeat(np.clip(grey, 0, 1)[..., None], 3, axis=2) * 255).astype(np.uint8)


def _vertical_prediction(x: float, y0: int = 20, y1: int = H - 20):
    pts = [[x, float(y)] for y in range(y0, y1, 2)]
    return pts, [[1.0, 0.0]] * len(pts)


def test_a_boundary_marked_only_by_its_pattern_is_found_as_one_smooth_path():
    img = _two_patterns(120.3)
    pts, nrm = _vertical_prediction(126.0)  # the model's outline 5.7 px off
    ts, scores = E.evidence_profiles(img, pts, nrm, band=12)
    off = E.smooth_outline(ts, scores)
    found = np.array([p[0] for p in pts]) + off
    assert np.median(np.abs(found - 120.3)) <= 1.5, found
    assert (np.abs(found - 120.3) <= 3).mean() >= 0.9


def test_the_path_follows_the_picture_not_the_model():
    """The twin: the same prediction over a picture whose boundary lies 10 px further left. What is found moves
    with the picture; a search that leant on the prediction would find the same place twice. It once found 118.75
    for 120.3 (lite-step#257): not a lean on the prediction (a prediction at 113 gave the same) but a path cheap
    enough to chase the fine pattern's own gradients; the evidence is now averaged along the outline first."""
    pts, nrm = _vertical_prediction(116.0)
    found = {}
    for edge in (120.3, 110.3):
        ts, scores = E.evidence_profiles(_two_patterns(edge), pts, nrm, band=12)
        found[edge] = np.median(np.array([p[0] for p in pts]) + E.smooth_outline(ts, scores))
    assert abs(found[120.3] - 120.3) <= 1.5 and abs(found[110.3] - 110.3) <= 1.5, found


def test_a_smooth_path_is_not_pulled_off_by_one_point_s_stronger_edge():
    offsets = np.arange(-10, 10.5, 0.5)
    scores = np.zeros((40, len(offsets)))
    scores[:, np.searchsorted(offsets, 2.0)] = 1.0  # the outline: 2 px out, all along
    scores[20, np.searchsorted(offsets, -8.0)] = 5.0  # a strong pattern edge inside, at one point
    path = E.smooth_outline(offsets, scores)
    assert np.all(path == 2.0)
    assert offsets[np.argmax(scores[20])] == -8.0  # the point's own strongest edge was the wrong one


def test_false_colours_and_edge_maps_are_whole_pictures_from_zero_to_one():
    img = _two_patterns(120.3)
    fc, em = E.false_colours(img), E.edge_maps(img)
    assert list(fc) == list(E.PANELS) and list(em) == list(E.MAPS)
    for m in list(fc.values()) + list(em.values()):
        assert m.shape == (H, W) and m.dtype == np.float32
        assert float(m.min()) >= 0.0 and float(m.max()) <= 1.0
    col = em["texture"].mean(axis=0)  # texture rises at the boundary, well above the plain fine pattern (where it
    assert col[117:125].max() > 1.8 * col[30:60].mean()  # lies exactly is the search's job, tested above)


def test_the_command_writes_its_pictures_and_where_the_outline_lies(tmp_path, capsys):
    pic = tmp_path / "two.png"
    cv2.imwrite(str(pic), _two_patterns(120.3))
    pts, nrm = _vertical_prediction(126.0)
    pred = tmp_path / "outline.json"
    pred.write_text(json.dumps({"points": pts, "normals": nrm}), encoding="utf-8")
    assert main(["edges", "--image", str(pic), "--out", str(tmp_path / "out"), "--predict", str(pred), "--band", "12"]) == 0
    summary = json.loads(capsys.readouterr().out)
    for f in ("false-colours.png", "edges.png", "edge-texture.png", "found.json"):
        assert (tmp_path / "out" / f).exists(), f
    found = json.loads((tmp_path / "out" / "found.json").read_text(encoding="utf-8"))
    xs = np.array([p["found"][0] for p in found["points"]])
    assert np.median(np.abs(xs - 120.3)) <= 1.5
    assert summary["found"]["points"] == len(pts)


def test_a_prediction_without_its_normals_is_refused(tmp_path, capsys):
    pic = tmp_path / "two.png"
    cv2.imwrite(str(pic), _two_patterns(120.3))
    pred = tmp_path / "outline.json"
    pred.write_text(json.dumps({"points": [[1, 2], [3, 4]], "normals": [[1, 0]]}), encoding="utf-8")
    assert main(["edges", "--image", str(pic), "--out", str(tmp_path / "o"), "--predict", str(pred)]) == 2
    assert "normals" in json.loads(capsys.readouterr().out)["error"]


def test_the_path_is_not_drawn_into_a_fine_pattern_from_any_prediction():
    """The same boundary from predictions on both sides and on three patterns: the path lands on it each time. Can
    fail: with each point's own evidence (``along=0``) seed 3 from 113 lands 1.55 px into the fine side."""
    for seed in (3, 4, 5):
        img = _two_patterns(120.3, seed)
        for pred in (113.0, 116.0, 126.0):
            pts, nrm = _vertical_prediction(pred)
            ts, scores = E.evidence_profiles(img, pts, nrm, band=12)
            found = np.median(np.array([p[0] for p in pts]) + E.smooth_outline(ts, scores))
            assert abs(found - 120.3) <= 0.75, (seed, pred, found)
    pts, nrm = _vertical_prediction(113.0)
    ts, scores = E.evidence_profiles(_two_patterns(120.3, 3), pts, nrm, band=12)
    assert abs(np.median(np.array([p[0] for p in pts]) + E.smooth_outline(ts, scores, along=0)) - 120.3) > 1.0
