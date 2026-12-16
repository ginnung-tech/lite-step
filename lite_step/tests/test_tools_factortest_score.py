"""The scorer for every level (tools/factortest/score.py): the factortest-result 1.0 contract, error over sigma
for boxes, spheres, the tube, the figure and the cameras, and the count of lines kept against the snap."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("scipy")

from tools.factorgraph import se3
from tools.factortest import score as SC

CONTRACT = Path(__file__).resolve().parent / "fixtures" / "factortest-result"
REPO = Path(__file__).resolve().parents[2]


def _contracts_checkout() -> Path | None:
    given = os.environ.get("GINNUNG_CONTRACTS_DIR")
    for base in ([Path(given)] if given else [REPO.parent / "infrastructure" / "contracts",
                                              REPO.parent.parent / "infrastructure" / "contracts"]):
        if (base / "factortest-result" / "schema.json").is_file():
            return base / "factortest-result"
    return None


# --- the contract --------------------------------------------------------------------------------------------

def test_every_valid_fixture_is_taken():
    for name in json.loads((CONTRACT / "index.json").read_text(encoding="utf-8")):
        doc = json.loads((CONTRACT / name).read_text(encoding="utf-8"))
        assert SC.validate(doc) == [], name


def test_every_invalid_fixture_is_refused_with_its_reason():
    want = {"cameras_as_list.json": "cameras:", "family_without_rows_before.json": "rowsBefore: required (spec C3",
            "camera_c_not_centre.json": "centre: required", "unknown_shape_suffix.json": "sphere.diameter",
            "parameter_without_covariance.json": "covariance: required",
            "covariance_other_order.json": "covariance.order", "no_unused.json": "unused: required",
            "agent_sigma_without_reason.json": "carries its reason", "v1_1_without_sigmas.json": "sigmas: required",
            "v1_2_without_status.json": "status: required in 1.2",
            "v1_2_camera_without_solution.json": "solution: required",
            "inconsistent_without_why.json": "statusWhy: required", "status_unsolved.json": "not 'unsolved'",
            "scale_none_with_residual.json": "scale.residual: not with reference none",
            "scale_none_without_gauge.json": "scale.gauge: required",
            "scale_none_in_metres.json": "scale.unit: not with reference none"}
    names = json.loads((CONTRACT / "invalid" / "index.json").read_text(encoding="utf-8"))
    assert sorted(names) == sorted(want)
    for name in names:
        errs = SC.validate(json.loads((CONTRACT / "invalid" / name).read_text(encoding="utf-8")))
        assert any(want[name] in e for e in errs), (name, errs)


def test_a_1_0_result_is_still_taken_and_sigmas_belong_to_1_1_only():
    doc = json.loads((CONTRACT / "result_spheres_1_1.json").read_text(encoding="utf-8"))
    assert doc["version"] == "1.1" and SC.validate(doc) == []
    old = {k: v for k, v in doc.items() if k != "sigmas"} | {"version": "1.0"}
    old["families"] = [{k: v for k, v in f.items() if k != "sigmaFrom"} for f in old["families"]]
    assert SC.validate(old) == []
    assert any("a field of 1.1" in e for e in SC.validate(old | {"sigmas": doc["sigmas"]}))
    bad = copy.deepcopy(doc)
    bad["families"][0]["sigmaFrom"] = "guessed"
    assert any("sigmaFrom" in e for e in SC.validate(bad))
    bad = copy.deepcopy(doc)
    bad["sigmas"][0]["source"] = "camera"
    assert any("sigmas[0].source" in e for e in SC.validate(bad))


def test_a_1_2_result_carries_its_status_hypotheses_and_solutions():
    doc = json.loads((CONTRACT / "result_spheres_1_2.json").read_text(encoding="utf-8"))
    assert doc["version"] == "1.2" and SC.validate(doc) == []
    v11 = {k: v for k, v in doc.items() if k not in ("status", "hypotheses")} | {"version": "1.1"}
    v11["cameras"] = {k: {kk: vv for kk, vv in c.items() if kk != "solution"} for k, c in doc["cameras"].items()}
    assert SC.validate(v11) == []
    assert any("a field of 1.2" in e for e in SC.validate(v11 | {"status": "converged-set"}))
    bad = copy.deepcopy(doc)
    first = next(iter(bad["cameras"].values()))
    first["solution"]["candidates"][0]["covariance"] = [[1.0]]          # the cameras contract's gap
    assert any("solution: candidates[0]: its covariance" in e for e in SC.validate(bad))
    bad = copy.deepcopy(doc)
    bad["hypotheses"][0]["status"] = "lost"
    assert any(e.startswith("hypotheses:") for e in SC.validate(bad))


def test_a_covariance_of_the_wrong_side_and_a_boolean_for_a_number_are_refused():
    doc = json.loads((CONTRACT / "result_spheres.json").read_text(encoding="utf-8"))
    bad = copy.deepcopy(doc)
    bad["shape"]["sphere.centre"]["covariance"] = [[1.0]]
    assert any("3 x 3" in e for e in SC.validate(bad))
    bad = copy.deepcopy(doc)
    bad["shape"]["sphere.radius"]["value"] = True
    assert any("sphere.radius.value" in e for e in SC.validate(bad))
    bad = copy.deepcopy(doc)
    bad["solve"]["iterations"] = 2.5
    assert any("iterations" in e for e in SC.validate(bad))


def test_the_vendored_contract_is_the_infrastructures():
    live = _contracts_checkout()
    if live is None:
        pytest.skip("no infrastructure checkout here: the vendored copy is what is tested")
    pairs = [(CONTRACT / "schema.json", live / "schema.json")]
    pairs += [(p, live / "fixtures" / p.relative_to(CONTRACT)) for p in CONTRACT.rglob("*.json") if p.name != "schema.json"]
    drift = [str(a.relative_to(CONTRACT)) for a, b in pairs
             if not b.is_file() or a.read_bytes().replace(b"\r\n", b"\n") != b.read_bytes().replace(b"\r\n", b"\n")]
    assert drift == [], "copy these again from infrastructure/contracts/factortest-result"


# --- a synthetic truth ---------------------------------------------------------------------------------------

BOXES = [{"id": "hall", "min": [0.0, -2.0, 0.0], "max": [8.0, 2.0, 4.0]},
         {"id": "tower", "min": [8.0, 0.0, 0.0], "max": [12.0, 4.0, 8.0]}]
SPHERES = [{"id": "dome", "centre": [0.0, 0.0, -1.0], "radius": 3.0, "visibleFraction": 1 / 3},
           {"id": "ball", "centre": [5.0, 1.0, 0.5], "radius": 1.5, "visibleFraction": 2 / 3}]
K = [[800.0, 0.0, 640.0], [0.0, 800.0, 480.0], [0.0, 0.0, 1.0]]


def _truth(tmp: Path, *, boxes=(), spheres=(), tube=None, figure=None, clock=0.0, n=5, middle=(6.0, 1.0)) -> Path:
    d = tmp / "truth"
    d.mkdir()
    cams = []
    for i in range(n):
        a = 2 * math.pi * i / n + 0.3
        c = np.array([middle[0] + 22 * math.cos(a), middle[1] + 22 * math.sin(a), 1.6 + 0.4 * i])
        R = se3.look_at(c, np.array([middle[0], middle[1], 3.0]))
        cams.append({"id": f"C1-s4-{i:02d}", "image": f"C1-s4-{i:02d}.png", "size": [1280, 960], "K": K,
                     "R_project_cam": R.tolist(), "centre": c.tolist()})
    spec = {"boxes": list(boxes), **({"scaleFigure": figure} if figure else {})}
    scene = {"spec": spec, "seed": 4, "geo": {"headingDeg": 20.0}, "spheres": list(spheres), "tube": tube,
             "statedNoise": {"clockOffsetS": clock}}
    (d / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
    (d / "cameras.json").write_text(json.dumps({"cameras": cams}), encoding="utf-8")
    return d


class Frame:
    """The run's frame: x_run = M x_true + b (M a rotation times ``k``; k = 1 is a right scale)."""

    def __init__(self, yaw_deg=37.0, b=(3.0, -2.0, 0.0), k=1.0):
        self.Rz = se3.so3_exp([0.0, 0.0, math.radians(yaw_deg)])
        self.k, self.b = k, np.asarray(b, float)

    def p(self, x):
        return self.k * np.asarray(x, float) @ self.Rz.T + self.b

    def v(self, x):            # a direction or a covariance's frame, no translation
        return np.asarray(x, float) @ self.Rz.T


def _result(truth: Path, fr: Frame, shape: dict, *, sigma_cam=(1e-4, 1e-3), heading=None, clock=None,
            families=None) -> dict:
    cams = json.loads((truth / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    out = {}
    for i, c in enumerate(cams):
        Rw = np.asarray(c["R_project_cam"]).T @ fr.Rz.T          # world (the run's) to camera
        cov = np.diag([sigma_cam[0] ** 2] * 3 + [sigma_cam[1] ** 2] * 3)
        out[f"photo-{i + 1:02d}"] = {"R": Rw.tolist(), "centre": fr.p(c["centre"]).tolist(),
                                     "covariance": {"order": SC.CAMERA_ORDER, "matrix": cov.tolist()}}
    doc = {"version": "1.0", "level": "L1", "frame": "a synthetic frame for the scorer's tests, Z up, metres",
           "cameras": out, "shape": shape, "scale": {"reference": "tape", "residual": 0.001, "unit": "m"},
           "solve": {"cost": 10.0, "iterations": 7, "converged": True},
           "families": families or [{"name": "outline_line", "kind": "measurement", "rowsBefore": 100,
                                     "rowsAfter": 20, "groups": 4}],
           "unused": [{"photo": "photo-01", "ref": "s9", "why": "far from every part", "distancePx": 40.0}]}
    if heading is not None:
        doc["heading"] = heading
    if clock is not None:
        doc["clock"] = clock
    return doc


def _write(tmp: Path, doc: dict) -> Path:
    p = tmp / "result.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


def _box_shape(fr: Frame, sigma=0.01, shift=None, sizes=None):
    from tools.factortest import scene as S
    shape = {}
    for b in BOXES:
        Q = fr.p(S.box_corners(b))
        if shift is not None and b["id"] == "hall":
            Q[3] += fr.v(shift) * fr.k
        size = np.asarray(b["max"]) - np.asarray(b["min"])
        shape[f"{b['id']}.corners"] = {"value": Q.tolist(), "covariance": (np.eye(24) * sigma ** 2).tolist()}
        shape[f"{b['id']}.size"] = {"value": (sizes if sizes is not None and b["id"] == "hall" else
                                              size * fr.k).tolist(),
                                    "covariance": (np.eye(3) * sigma ** 2).tolist()}
    return shape


# --- boxes, cameras ------------------------------------------------------------------------------------------

def test_a_box_result_true_to_the_truth_scores_zero_and_a_shifted_corner_scores_its_sigmas(tmp_path):
    truth = _truth(tmp_path, boxes=BOXES)
    fr = Frame()
    r = SC.score(truth, _write(tmp_path, _result(truth, fr, _box_shape(fr))))
    assert r["alignment"]["scale"] == pytest.approx(1.0, abs=1e-9)
    assert r["cameras"]["positionMaxM"] < 1e-9 and r["cameras"]["rotationMaxDeg"] < 1e-6
    hall = r["shape"]["boxes"]["hall"]
    assert hall["trueBlock"] == "hall" and hall["cornerErrorMaxM"] < 1e-9
    assert {s["trueAxis"]: s["errorM"] for s in hall["sizes"]} == pytest.approx({"x": 0.0, "y": 0.0, "z": 0.0}, abs=1e-9)
    assert r["honesty"]["all"]["rms"] < 1e-5

    (tmp_path / "result.json").unlink()
    r = SC.score(truth, _write(tmp_path, _result(truth, fr, _box_shape(fr, shift=[0.03, 0.0, 0.0]))))
    c3 = next(i for i in r["items"] if i["name"] == "hall corner 3")
    assert c3["chi2"] == pytest.approx(9.0, rel=1e-6)                     # 3 sigma along one axis
    assert c3["errOverSigma"] == pytest.approx(math.sqrt(3.0), rel=1e-6)
    assert r["honesty"]["parameters"]["worst"] == "hall corner 3"


def test_a_wrong_scale_shows_in_the_sizes_and_the_alignment_not_in_the_corners(tmp_path):
    truth = _truth(tmp_path, boxes=BOXES)
    fr = Frame(k=1.01)
    r = SC.score(truth, _write(tmp_path, _result(truth, fr, _box_shape(fr))))
    assert r["alignment"]["scaleErrorOfTheRun"] == pytest.approx(0.01, rel=1e-6)
    hall = r["shape"]["boxes"]["hall"]
    assert hall["cornerErrorMaxM"] < 1e-9
    x = next(s for s in hall["sizes"] if s["trueAxis"] == "x")
    assert x["errorM"] == pytest.approx(0.08, rel=1e-6) and x["errOverSigma"] == pytest.approx(8.0, rel=1e-6)


def test_a_cameras_error_is_whitened_by_its_own_covariance(tmp_path):
    truth = _truth(tmp_path, boxes=BOXES, n=6)
    fr = Frame()
    doc = _result(truth, fr, _box_shape(fr))
    # move one camera's centre by 2 sigma (1 mm each) along the run's x; the similarity takes a little of it up
    doc["cameras"]["photo-02"]["centre"][0] += 0.002
    r = SC.score(truth, _write(tmp_path, doc))
    cam = next(i for i in r["items"] if i["name"] == "camera photo-02")
    assert 1.2 < cam["chi2"] < 4.0
    assert r["cameras"]["honesty"]["worst"] == "camera photo-02"


def test_a_result_whose_family_lacks_its_rows_is_refused(tmp_path):
    truth = _truth(tmp_path, boxes=BOXES)
    fr = Frame()
    doc = _result(truth, fr, _box_shape(fr), families=[{"name": "outline_line", "kind": "measurement",
                                                         "rowsAfter": 20}])
    with pytest.raises(SC.ResultError) as e:
        SC.score(truth, _write(tmp_path, doc))
    assert any("rowsBefore: required (spec C3" in m for m in e.value.reasons)


# --- spheres, figure, heading, clock -------------------------------------------------------------------------

def test_spheres_score_centre_radius_crown_share_and_the_distance_between_them(tmp_path):
    figure = {"at": [-3.0, -4.0], "height": 1.0, "sigma": 0.002}
    truth = _truth(tmp_path, spheres=SPHERES, figure=figure, clock=42.0, middle=(2.0, 0.0))
    fr = Frame(b=(0.0, 0.0, 0.0))
    shape = {}
    for s in SPHERES:
        shape[f"{s['id']}.centre"] = {"value": fr.p(s["centre"]).tolist(), "covariance": (np.eye(3) * 1e-4).tolist()}
        shape[f"{s['id']}.radius"] = {"value": s["radius"] + (0.02 if s["id"] == "ball" else 0.0),
                                      "covariance": [[1e-4]]}
    from tools.factortest import scene as S
    foot = next(b for b in S.figure_boxes({"scaleFigure": figure}) if b["id"] == "onefoot")
    at = [(foot["min"][0] + foot["max"][0]) / 2, (foot["min"][1] + foot["max"][1]) / 2, 0.0]
    shape["figure.at"] = {"value": fr.p(at).tolist(), "covariance": (np.eye(3) * 1e-4).tolist()}
    y = fr.v([0.0, 1.0, 0.0])                     # the run's +Y is the truth's +Y turned by -37 deg about Z
    bearing = (20.0 + math.degrees(math.atan2(*(fr.Rz.T @ [0.0, 1.0, 0.0])[:2]))) % 360
    assert np.linalg.norm(y) == pytest.approx(1.0)
    doc = _result(truth, fr, shape, heading={"bearingDeg": bearing + 0.5, "sigmaDeg": 0.25},
                  clock={"offsetS": 42.0 + 30.0, "sigmaS": 60.0})
    r = SC.score(truth, _write(tmp_path, doc))
    ball = r["shape"]["spheres"]["ball"]
    assert ball["trueSphere"] == "ball" and ball["centreErrorM"] < 1e-9
    assert ball["radius"]["errOverSigma"] == pytest.approx(2.0, rel=1e-6)
    assert ball["crown"]["error"][0] == pytest.approx(0.02, rel=1e-6)
    share = (0.5 + 1.52) / (2 * 1.52)
    assert ball["shareAboveGround"]["error"][0] == pytest.approx(share - 2 / 3, abs=1e-6)
    between = r["shape"]["spheres"]["betweenCentres"][0]
    assert between["error"][0] == pytest.approx(0.0, abs=1e-9)
    assert r["shape"]["figure"]["errorM"] < 1e-9
    assert r["heading"]["error"][0] == pytest.approx(0.5, abs=1e-6)
    assert r["heading"]["errOverSigma"] == pytest.approx(2.0, rel=1e-4)
    assert r["clock"]["trueS"] == 42.0 and r["clock"]["error"][0] == pytest.approx(30.0)


# --- the tube ------------------------------------------------------------------------------------------------

def test_the_tubes_centreline_is_scored_across_the_line_never_along_it(tmp_path):
    s = np.linspace(0, 60, 121)
    line = np.c_[s, 5 * np.sin(s / 10), np.full_like(s, 4.0)]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    tube = {"centreline": line.tolist(), "radius": [3.0] * len(s), "arcM": arc.tolist()}
    truth = _truth(tmp_path, tube=tube, middle=(30.0, 0.0))
    fr = Frame()
    pick = line[10:110:10].copy()
    tangent = np.c_[np.ones(10), 0.5 * np.cos(pick[:, 0] / 10), np.zeros(10)]
    pick += 0.7 * tangent / np.linalg.norm(tangent, axis=1)[:, None]      # slid 0.7 m along the line
    pick[3] += [0.0, 0.0, 0.2]                      # one point 2 sigma up, across the line
    shape = {"tube.centreline": {"value": fr.p(pick).tolist(), "covariance": (np.eye(30) * 0.01).tolist()},
             "tube.radius": {"value": [3.0] * 10, "covariance": (np.eye(10) * 0.01).tolist()}}
    r = SC.score(truth, _write(tmp_path, _result(truth, fr, shape)))
    p3 = next(i for i in r["items"] if i["name"] == "tube centreline 3")
    assert p3["dof"] == 2 and p3["chi2"] == pytest.approx(4.0, rel=0.05)
    others = [i["chi2"] for i in r["items"] if i["name"].startswith("tube centreline") and i["name"] != "tube centreline 3"]
    assert max(others) < 0.3, others             # sliding along the line costs nearly nothing


# --- lines kept against the snap (A3) ------------------------------------------------------------------------

def test_a_line_kept_against_the_snap_is_counted_as_nearer_or_not(tmp_path):
    import cv2
    truth = _truth(tmp_path, boxes=BOXES)
    cam = json.loads((truth / "cameras.json").read_text(encoding="utf-8"))["cameras"][0]
    # the photo: the true blocks dark on a bright sky, so the snap finds the true outline
    tris = SC.truth_triangles(json.loads((truth / "scene.json").read_text(encoding="utf-8")))
    k = SC.SUPERSAMPLE
    mask = np.zeros((960 * k, 1280 * k), np.uint8)
    R, c = np.asarray(cam["R_project_cam"]).T, np.asarray(cam["centre"])
    for t in tris:
        X = (t - c) @ R.T
        uv = np.c_[800 * X[:, 0] / X[:, 2] + 640.0, 800 * X[:, 1] / X[:, 2] + 480.0]
        cv2.fillPoly(mask, [np.round(uv * k - 0.5).astype(np.int32)], 255)
    img = np.where(cv2.resize(mask, (1280, 960), interpolation=cv2.INTER_AREA)[..., None] > 127, 60, 220)
    img = img.astype(np.uint8)
    # per column, the first row of the blocks (the true edge is that row's top: its index, corner convention)
    dark = img[..., 0] < 127
    tops = {int(x): int(np.argmax(dark[:, x])) for x in np.nonzero(dark.any(0))[0]}

    def along(a, b):
        return np.asarray([[x + 0.5, float(tops[x])] for x in range(a, b) if x in tops], float)

    on, wrong = along(668, 719), along(565, 625)
    assert len(on) >= 45 and len(wrong) >= 55
    # where `wrong` runs, a wire crosses the sky 4 to 7 px above the blocks and the body there is nearly the sky's
    # colour: the snap follows the wire, a person's eye (the line) the body
    for x in range(560, 630):
        img[tops[x] - 7:tops[x] - 4, x] = 0
        img[tops[x]:tops[x] + 12, x] = 200
    run = tmp_path / "run"
    (run / "photos").mkdir(parents=True)
    (run / "traces").mkdir()
    cv2.imwrite(str(run / "photos" / "photo-01.png"), np.repeat(img[..., :1], 3, axis=2))

    def kept_line(sid, pts, why):
        return {"id": sid, "kind": "sky", "source": "agent", "measure": "line", "reason": why,
                "points": pts[::5].tolist()}

    trace = {"version": "2.0", "photo": "photo-01", "image": "photos/photo-01.png",
             "parts": [{"owner": "tower", "stretches": [
                 kept_line("s1", on - [0.0, 8.0], "test: the line 8 px off a clear edge"),
                 kept_line("s2", on, "test: the line on a clear edge"),
                 kept_line("s3", wrong, "test: the line on the body, a wire beside it"),
                 {"id": "s4", "kind": "sky", "source": "agent", "points": on[::5].tolist()}]}]}
    (run / "traces" / "photo-01.json").write_text(json.dumps(trace), encoding="utf-8")
    fr = Frame()
    r = SC.score(truth, _write(run, _result(truth, fr, _box_shape(fr))))
    kept = {s["stretch"]: s for s in r["keptLines"]["stretches"]}
    assert set(kept) == {"s1", "s2", "s3"}                                 # s4 was never kept as a line
    assert kept["s1"]["nearer"] == "snap" and kept["s1"]["lineMedianPx"] > 4.0 and kept["s1"]["snapMedianPx"] < 1.0
    assert kept["s2"]["nearer"] == "tie" and kept["s2"]["lineMedianPx"] < 1.0 and kept["s2"]["snapMedianPx"] < 1.0
    assert kept["s3"]["nearer"] == "line" and kept["s3"]["snapMedianPx"] > 4.0 and kept["s3"]["lineMedianPx"] < 1.0
    assert (r["keptLines"]["snapNearer"], r["keptLines"]["tie"], r["keptLines"]["lineNearer"]) == (1, 1, 1)
