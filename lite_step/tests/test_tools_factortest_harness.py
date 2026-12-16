"""The harness's scenes and handoff (spec C1): L1's one scale is the tape, the noise the evidence states is applied
and recorded, blind runs take seeds 3 and up and never the same one twice, and the handoff keeps the truth."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")

from tools.factortest import cli as CLI
from tools.factortest import scene as S


def test_l1_has_no_figure_its_one_scale_is_the_tape():
    spec = S.load("L1")
    assert "scaleFigure" not in spec
    assert not any(k.startswith("one") for k in S.scene_truth(spec, 1.0, 4))
    assert S.figure_boxes(spec, 4) == []
    assert spec["tape"]["between"] == ["hallc0", "hallc1"]
    assert "figureSizeErrorM" not in S.stated_noise(spec, 4)


def test_the_figure_is_built_within_its_stated_tolerance_and_recorded_per_seed():
    spec = S.load("L4", "textured")
    sd = spec["scaleFigure"]["sigma"]
    drawn = {b["id"]: b for b in S.figure_boxes(spec)}
    errs = []
    for seed in range(3, 40):
        noise = S.stated_noise(spec, seed)
        assert noise["figureSigmaM"] == sd
        for b in S.figure_boxes(spec, seed):
            d = drawn[b["id"]]
            assert b["min"] == d["min"], "the near corner stays where the drawing has it"
            got = np.subtract(b["max"], d["max"])
            np.testing.assert_allclose(got, noise["figureSizeErrorM"][b["id"][3:]], atol=1e-12)
            errs.extend(got)
    errs = np.asarray(errs)
    assert 0.6 * sd < errs.std() < 1.4 * sd, "drawn with the stated tolerance"
    assert np.abs(errs).max() > 0.0
    assert S.stated_noise(spec, 4) == S.stated_noise(spec, 4)
    assert S.stated_noise(spec, 4) != S.stated_noise(spec, 5)
    # the truth's figure corners are the built figure's
    t = S.scene_truth(spec, 1.0, 4)
    stem = next(b for b in S.figure_boxes(spec, 4) if b["id"] == "onestem")
    np.testing.assert_allclose(t["onestemc7"], stem["max"])


def test_the_clock_is_off_by_a_draw_of_its_stated_sigma_and_the_sun_follows_the_true_time():
    from tools.factorgraph import sun as SUN
    spec = S.load("L3", "textured")
    offs = np.array([S.stated_noise(spec, s)["clockOffsetS"] for s in range(3, 200)])
    assert 45 < offs.std() < 75 and abs(offs.mean()) < 15
    off = S.stated_noise(spec, 4)["clockOffsetS"]
    light = S.sun_light(spec, off)
    az, el = SUN.position(spec["geo"]["latitude"], spec["geo"]["longitude"], spec["sun"]["time"], off)
    assert light["azimuthDeg"] == pytest.approx(az) and light["elevationDeg"] == pytest.approx(el)
    assert light["clockOffsetS"] == off
    assert abs(light["azimuthDeg"] - S.sun_light(spec)["azimuthDeg"]) > 1e-4


def _kept(root: Path, level: str, seed: int, name: str):
    (root / name).mkdir(parents=True)
    (root / name / "scene.json").write_text(json.dumps({"spec": {"level": level}, "seed": seed}), encoding="utf-8")


def _root(tmp: Path) -> Path:
    root = tmp / "factortest-truth"
    root.mkdir()
    (root / "README.md").write_text("# truth\n\n| Trial | Scene | Variant | Capture | Seed | Lite-STEP commit | "
                                    "Renderer |\n| --- | --- | --- | --- | --- | --- | --- |\n"
                                    "| L1, two blocks | `L1.json` | church | C1 | 0 | `8d42427` | Godot |\n\nAfter.\n",
                                    encoding="utf-8")
    return root


def test_blind_seeds_are_3_and_up_and_rotate(tmp_path):
    root = _root(tmp_path)
    spec = S.load("L3", "textured")
    with pytest.raises(SystemExit, match="kept for calibration"):
        CLI.resolve_seed(spec, "1", root, calibration=False)
    with pytest.raises(SystemExit, match="kept for calibration"):
        CLI.resolve_seed(spec, "4", root, calibration=True)
    assert CLI.resolve_seed(spec, "2", root, calibration=True) == 2
    assert CLI.resolve_seed(spec, "next", root, calibration=False) == 3
    _kept(root, "L3", 3, "L3-textured-C1-s3")
    _kept(root, "L3", 0, "L3")
    _kept(root, "L1", 4, "L1-church-C1-s4")
    assert CLI.resolve_seed(spec, "next", root, calibration=False) == 4
    with pytest.raises(SystemExit, match="handed over before"):
        CLI.resolve_seed(spec, "3", root, calibration=False)
    with pytest.raises(ValueError, match="every blind seed"):
        S.next_blind_seed({**spec, "seeds": [0, 1, 2, 3]}, root)


def test_the_handoff_keeps_the_truth_and_adds_its_row(tmp_path, monkeypatch):
    root = _root(tmp_path)
    d = tmp_path / "cache" / "set"
    d.mkdir(parents=True)
    cams = [{"id": f"C1-s4-{i:02d}", "image": f"C1-s4-{i:02d}.png"} for i in range(2)]
    (d / "cameras.json").write_text(json.dumps({"cameras": cams}), encoding="utf-8")
    for f in ("cameras.godot.json", "scene.json", "job.json"):
        (d / f).write_text("{}", encoding="utf-8")
    for c in cams:
        (d / c["image"]).write_bytes(b"png")
    (d / "tube.glb").write_bytes(b"glb")
    (d / "noise").mkdir()
    monkeypatch.setattr(CLI.RUN, "code_version", lambda: {"commit": "abcdef0123", "dirty": False})
    monkeypatch.delenv("LITE_STEP_DATUM_PORT", raising=False)
    spec = S.load("L5")
    kept = CLI.keep_truth(spec, "C1", 4, d, root, handoff=tmp_path / "handoff", tier="T1")
    assert kept == root / "L5-C1-s4"
    assert sorted(p.name for p in (kept / "renders").iterdir()) == ["C1-s4-00.png", "C1-s4-01.png"]
    assert {p.name for p in kept.iterdir()} == {"renders", "cameras.json", "cameras.godot.json", "scene.json",
                                                "job.json", "tube.glb", "noise.json"}
    assert json.loads((kept / "noise.json").read_text(encoding="utf-8"))["tier"] == "T1"
    lines = (root / "README.md").read_text(encoding="utf-8").splitlines()
    i = lines.index("| L5-C1-s4 | `L5.json` | (none) | C1 | 4 | `abcdef0` | Datum, `stage.render` on 8765; noise T1 |")
    assert lines[i - 1].startswith("| L1, two blocks") and lines[-1] == "After."
    with pytest.raises(SystemExit, match="never overwritten"):
        CLI.keep_truth(spec, "C1", 4, d, root, handoff=tmp_path / "handoff")


def test_the_shadow_check_measures_from_the_true_time(tmp_path, monkeypatch):
    """A set whose clock was off by 40 s: the check reads that from scene.json and compares the shadow with the
    sun at the true time, so a right render scores 0 s however far the stated clock was off."""
    from tools.factortest import shadow_check as SC
    spec = S.load("L3", "textured")
    (tmp_path / "scene.json").write_text(json.dumps({"spec": spec, "seed": 4, "statedNoise": {"clockOffsetS": 40.0}}),
                                         encoding="utf-8")
    seen = []
    real = SC.SUN.position

    def spy(lat, lon, when, seconds=0.0):
        seen.append(seconds)
        return real(lat, lon, when, seconds)
    monkeypatch.setattr(SC.SUN, "position", spy)
    import cv2
    cv2.imwrite(str(tmp_path / "a.png"), np.full((10, 10), 100, np.uint8))
    rng = np.random.default_rng(0)
    g = np.c_[rng.uniform(-8, 8, (100, 2)), np.zeros(100)]
    vs, us = np.divmod(np.arange(100), 10)
    monkeypatch.setattr(SC.R, "load_set", lambda d: {"cameras": [{"image": "a.png"}]})
    monkeypatch.setattr(SC, "_unshadowed", lambda d: d)
    monkeypatch.setattr(SC, "_ground_rays", lambda cam, w, h, step: (
        us, vs, g, np.ones(100, bool), np.tile([0.0, 0.0, -1.0], (100, 1)), np.array([1e4, 1e4, 10.0])))
    r = SC.check(None, tmp_path)
    assert seen and seen[0] == 40.0, "the first comparison is at the true time: stated + 40 s"
    assert r["appliedClockOffsetS"] == 40.0
    assert math.isfinite(r["bestClockS"])


REPO = Path(__file__).resolve().parents[2]


def test_the_readme_says_slides_start_an_engine_of_their_own():
    """L1, L3: the README said `datum slides` captures in the Datum on 8765; it starts its own (no port), and only
    `--shared` uses the window on 8765."""
    text = " ".join((REPO / "tools/factortest/README.md").read_text(encoding="utf-8").split())
    assert "captures each slide in the Datum on port 8765" not in text
    assert "starts a Datum engine of its own" in text and "`--shared` captures in the Datum window on port 8765" in text


def test_the_seed_output_py_passes_ruff_as_shipped():
    """L1, L3: ruff flagged the seed's import order, its unused suppressions and `int(round(x))`."""
    import subprocess
    import sys
    ruff = subprocess.run([sys.executable, "-m", "ruff", "--version"], capture_output=True, text=True, check=False)
    if ruff.returncode != 0:
        pytest.skip("ruff is not installed")
    for extra in ([], ["--select", "E4,E7,E9,F,I,RUF"]):
        run = subprocess.run([sys.executable, "-m", "ruff", "check", "--isolated", "--no-cache", *extra, "output.py"],
                             cwd=REPO, capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stdout + run.stderr
def test_the_snap_calibration_gives_each_kind_its_line_spread_and_correlation_length():
    """sources reads sigmaLinePx and correlationPx per kind from snap_calibration.json; calibrate_snap measures them
    from its stretches, one line each."""
    from tools.factortest import calibrate_snap as CS
    from tools.survey import sources as SRC
    rng = np.random.default_rng(3)
    lines = []
    for offset in rng.normal(0, 0.8, 30):                      # each line sits off by its own offset
        q = np.stack([np.arange(120.0), np.full(120, 50.0)], 1)
        slow = np.convolve(rng.normal(0, 0.5, 160), np.ones(40) / np.sqrt(40), "valid")[:120]  # moves over ~40 px
        lines.append((q, offset + slow))
    kinds = CS.summarise({"sky": lines, "ground": [lines[0]], "shadow": [(np.zeros((0, 2)), np.zeros(0))]})
    st = SRC.line_statistics(lines)
    assert kinds["sky"]["sigmaLinePx"] == st["sigmaLinePx"] and 0.5 < st["sigmaLinePx"] < 1.2
    assert kinds["sky"]["correlationPx"] == st["correlationPx"] and 20 < st["correlationPx"] < 120
    assert kinds["sky"]["points"] == 30 * 120
    assert "sigmaLinePx" not in kinds["ground"], "one line has no spread: sources keeps its own figure"
    assert kinds["shadow"]["points"] == 0 and not kinds["shadow"]["inGraph"]
    filled = SRC._snap_kinds({"sigmaLinePx": 9.0, "correlationPx": 99.0}, {"kinds": kinds})
    assert filled["sky"]["sigmaLinePx"] == st["sigmaLinePx"] and filled["sky"]["correlationPx"] == st["correlationPx"]


def _l0_detections(monkeypatch, seed: int, px_sigma: float = 0.3):
    """L0's planned photos as the front-end would see them: each marker's true corners projected, plus pixel noise
    (detections, not pictures: the photos themselves come from Datum)."""
    import json

    import numpy as np

    from tools.factorgraph import graph as G
    from tools.factorgraph import model as M
    from tools.factortest import capture as C
    from tools.factortest import scene as S

    spec = json.loads((Path(__file__).resolve().parents[2] / "tools/factortest/scenes/L0.json").read_text("utf-8"))
    K = C.intrinsics(spec["image"])
    cams = C.plan(spec, "C1", seed)
    corners = S.marker_corners(spec["board"], S.print_scale(spec, seed))
    rng = np.random.default_rng(seed)
    dets = {}
    for c in cams:
        dets[c["id"]] = {m: np.array([G.project(K, c["R"], c["c"], p)[0] for p in cs]) + rng.normal(0, px_sigma, (4, 2))
                         for m, cs in corners.items()}
    monkeypatch.setattr(M.frontend, "detect", lambda path, *a, **k: dets[Path(path).stem])
    cameras = [{"id": c["id"], "centre": c["c"]} for c in cams]
    b = spec["board"]
    ev = {"photos": [{"id": c["id"], "image": f"{c['id']}.png", "K": K.tolist(), "distortion": None} for c in cams],
          "markers": {"dictionary": b["dictionary"], "size": b["markerSize"], "sizeSigma": b["sizeSigma"]}}
    return spec, ev, cameras, corners


def test_e2_gnss_fixes_put_the_board_where_it_stands(monkeypatch, tmp_path):
    """E2: RTK fixes of the camera centres give the project frame. The board's corners come out where they stand
    (to a few centimetres, from 2 cm fixes), with no control point; moving every fix a metre east moves the board a
    metre east, so the fixes, not a gauge, hold the frame."""
    import numpy as np

    from tools.factorgraph import graph as G
    from tools.factorgraph import model as M
    from tools.factortest import scene as S

    spec, ev, cameras, corners = _l0_detections(monkeypatch, seed=0)
    ev["gnss"] = S.gnss_fixes(spec, cameras, seed=0)

    def solve(e):
        g, rep = M.build(e, tmp_path, log=lambda *_: None)
        sol = G.solve(g)
        err = np.array([sol.estimates[S.point_id(m, k)]["p"] - p for m, cs in corners.items() for k, p in enumerate(cs)])
        return rep, sol, err

    rep, sol, err = solve(ev)
    assert rep["frame"] == "project (GNSS fixes)"
    assert "gaugePhoto" not in rep
    assert np.linalg.norm(err, axis=1).max() < 0.05, err
    from tools.factorgraph import place
    shifted = {**ev["gnss"], "fixes": []}
    for f in ev["gnss"]["fixes"]:
        p = place.to_project(f["lat"], f["lon"], f["h"], ev["gnss"]["origin"], ev["gnss"]["heading"]) + [1.0, 0, 0]
        lat, lon, h = place.from_project(p, ev["gnss"]["origin"], ev["gnss"]["heading"])
        shifted["fixes"].append({**f, "lat": lat, "lon": lon, "h": h})
    _, _, moved = solve({**ev, "gnss": shifted})
    assert np.allclose((moved - err).mean(axis=0), [1.0, 0.0, 0.0], atol=0.02), (moved - err).mean(axis=0)


def test_e2_fixes_are_drawn_from_the_seed_at_the_scenes_sigma():
    import json

    import numpy as np

    from tools.factorgraph import place
    from tools.factortest import scene as S

    spec = json.loads((Path(__file__).resolve().parents[2] / "tools/factortest/scenes/L0.json").read_text("utf-8"))
    cams = [{"id": f"c{i}", "centre": np.array([np.cos(i), np.sin(i), 1.6]) * 3} for i in range(400)]
    a, b = S.gnss_fixes(spec, cams, 1), S.gnss_fixes(spec, cams, 1)
    assert a == b
    assert a != S.gnss_fixes(spec, cams, 2)
    off = np.array([place.to_project(f["lat"], f["lon"], f["h"], a["origin"], a["heading"]) - c["centre"]
                    for f, c in zip(a["fixes"], cams)])
    assert np.allclose(off.std(axis=0), spec["gnss"]["sigma"], rtol=0.15), off.std(axis=0)


def test_e4_a_sketch_gives_the_scale_a_print_of_unknown_size_does_not(monkeypatch, tmp_path):
    """E4: with the print's stated size 3 % wrong and held loosely (sigma a metre), the precise sketch's six
    dimensions set the board's scale to within a centimetre over its width (the wrong size alone is 4 cm off)."""
    from tools.factorgraph import graph as G
    from tools.factorgraph import model as M
    from tools.factortest import scene as S

    seed = 1
    spec, ev, _, corners = _l0_detections(monkeypatch, seed=seed)
    ev["markers"]["sizeSigma"] = 1.0
    ev["markers"]["size"] *= 1.03
    ev["sketch"] = S.sketch_dimensions(spec, seed)
    assert len(ev["sketch"]) == 6
    g, rep = M.build(ev, tmp_path, log=lambda *_: None)
    assert rep["sketchDimensions"] == 6
    sol = G.solve(g)
    for d in ev["sketch"]:
        a, b = (np.asarray(sol.estimates[k]["p"]) for k in (d["a"], d["b"]))
        true = np.linalg.norm(S.truth_points(spec["board"], S.print_scale(spec, seed))[d["a"]]
                              - S.truth_points(spec["board"], S.print_scale(spec, seed))[d["b"]])
        assert abs(np.linalg.norm(a - b) - true) < 0.01, (d, np.linalg.norm(a - b), true)


def test_t4_draws_a_phones_shared_bias_and_a_hand_drawn_sketch():
    """T4: every phone fix shares one bias of the stated size (the evidence states only per-fix sigma), and the
    hand-drawn sketch is 5-15 % off with two dimensions missing; below T4 neither happens."""
    from tools.factorgraph import place
    from tools.factortest import scene as S

    spec = json.loads((Path(__file__).resolve().parents[2] / "tools/factortest/scenes/L0.json").read_text("utf-8"))
    cams = [{"id": f"c{i}", "centre": np.array([np.cos(i), np.sin(i), 1.6]) * 3} for i in range(300)]

    def offsets(tier, seed):
        a = S.gnss_fixes(spec, cams, seed, tier)
        return a, np.array([place.to_project(f["lat"], f["lon"], f["h"], a["origin"], a["heading"]) - c["centre"]
                            for f, c in zip(a["fixes"], cams)])

    biases = []
    for seed in range(8):
        a, off = offsets("T4", seed)
        assert a["fixes"][0]["sigma"] == spec["gnss"]["phone"]["sigma"]
        assert np.allclose(off.std(axis=0), spec["gnss"]["phone"]["white"], rtol=0.2)
        biases.append(off.mean(axis=0))
    assert np.abs(np.array(biases)).max() > 1.0        # a bias, not white noise averaging away
    _, off = offsets("T1", 0)
    assert np.abs(off.mean(axis=0)).max() < 0.01
    true = {(d["a"], d["b"]): d["length"] for d in S.sketch_dimensions(spec, 0, "T1")}
    hand = S.sketch_dimensions(spec, 0, "T4")
    assert len(hand) == 4
    for d in hand:
        rel = abs(d["length"] / true[(d["a"], d["b"])] - 1.0)
        assert 0.04 < rel < 0.16, rel


def test_a_render_is_kept_across_noise_and_evidence_changes_not_across_the_board():
    from tools.factortest import scene as S

    spec = json.loads((Path(__file__).resolve().parents[2] / "tools/factortest/scenes/L0.json").read_text("utf-8"))
    h = S.spec_hash(spec)
    assert S.spec_hash({**spec, "noise": ["T0"], "gnss": {}, "sketch": {}, "t2": {"k1": 0.0}}) == h
    assert S.spec_hash({**spec, "board": {**spec["board"], "markerSize": 0.3}}) != h
    assert S.spec_hash({**spec, "image": {**spec["image"], "fovY": 60.0}}) != h


def test_e3_a_scan_gives_the_scale_and_its_corners(monkeypatch, tmp_path):
    """E3: one static scan of the board's corners (5 mm). With the print's stated size 3 % wrong and held loosely,
    the scan alone sets the board's diagonal to within a centimetre (the wrong size alone is 3.4 cm off, as in E4's
    test)."""
    from tools.factorgraph import graph as G
    from tools.factorgraph import model as M
    from tools.factortest import scene as S

    seed = 2
    spec, ev, _, corners = _l0_detections(monkeypatch, seed=seed)
    ev["markers"]["sizeSigma"] = 1.0
    ev["markers"]["size"] *= 1.03
    sc = S.scan_points(spec, seed)
    ev["scans"] = [{"id": sc["id"], "points": sc["points"], "sigma": sc["sigma"]}]
    g, rep = M.build(ev, tmp_path, log=lambda *_: None)
    assert rep["scans"] == [{"id": "scan/s1", "points": 4 * len(corners)}]
    sol = G.solve(g)
    true = S.truth_points(spec["board"], S.print_scale(spec, seed))
    a, b = "m0c0", "m11c2"
    got = np.linalg.norm(np.asarray(sol.estimates[a]["p"]) - np.asarray(sol.estimates[b]["p"]))
    assert abs(got - np.linalg.norm(true[a] - true[b])) < 0.01, got


def test_a_scan_points_jacobian_is_its_derivative():
    from tools.factorgraph import graph as G
    from tools.factorgraph import lm

    rng = np.random.default_rng(3)
    R = lm.so3_exp(rng.normal(0, 1, 3))
    c, p = rng.normal(0, 2, 3), rng.normal(0, 2, 3)
    fn = G._scan_point_fn([0.1, -0.2, 3.0])
    e, (Jp, Jq) = fn([(R, c), p], True)
    num = np.zeros((3, 6))
    for k in range(6):
        d = np.zeros(6)
        d[k] = 1e-6
        num[:, k] = (fn([lm.retract("pose", (R, c), d), p], False)[0]
                     - fn([lm.retract("pose", (R, c), -d), p], False)[0]) / 2e-6
    assert np.allclose(Jp, num, atol=1e-6)
    numq = np.column_stack([(fn([(R, c), p + d], False)[0] - fn([(R, c), p - d], False)[0]) / 2e-6
                            for d in np.eye(3) * 1e-6])
    assert np.allclose(Jq, numq, atol=1e-6)
