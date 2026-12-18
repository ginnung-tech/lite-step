"""L0 diagnostics must separate raw corner errors from the estimator."""
import numpy as np
import pytest

from tools.factorgraph.graph import Factor
from tools.factortest.evaluate import corner_diagnostics
from tools.factortest.run import summarize


def observation(point, xy, enabled=True):
    return Factor(point, "reprojection", ["cam", point], xy, 0.5, "test", enabled=enabled,
                  K=[[100, 0, 40], [0, 100, 30], [0, 0, 1]])


def test_common_translation_and_local_scatter():
    truth = {"cameras": {"cam": {"R": np.eye(3), "c": [1, 0, 0]}},
             "markerByPoint": {"m1c0": 1, "other": 1, "m2c0": 2},
             "points": {"m1c0": [1, 0, 10], "other": [2, 0, 10], "m2c0": [2, 1, 10]}}
    out = corner_diagnostics([observation("m1c0", [41, 29]), observation("other", [51, 31]),
                              observation("m2c0", [50, 40])], truth)
    a, b = out["byPhotoMarker"]
    assert a["meanOffsetPx"] == [1, 0] and b["meanOffsetPx"] == [0, 0]
    assert a["withinMarkerRmsPx"] == pytest.approx(0.5 ** 0.5)
    assert out["rmsPerAxisOverSigma"] == pytest.approx((16 / 6) ** 0.5)


def test_no_observations_cannot_look_perfect():
    out = corner_diagnostics([observation("unknown", [1, 2]), observation("disabled", [1, 2], False)],
                             {"cameras": {}, "points": {}})
    assert out["unmatchedFactors"] == ["unknown"]
    assert out["corners"] == 0 and out["rmsPerAxisOverSigma"] is None


@pytest.mark.parametrize("mix", ["E2", "E5"])
@pytest.mark.parametrize("marginal", [None, {"values": [3.0]}])
def test_absolute_run_needs_joint_and_marginal_covariance(mix, marginal):
    run = {"capture": "C1", "noise": "T1", "runId": "r", "projectionCheck": {"pass": True},
           "metrics": {"nees": marginal}, "evidence": mix}
    report = summarize({"level": "L0"}, [run], None)
    assert not report["pass"]
    assert report["failures"][0]["what"] == ("no joint covariance" if marginal else "no covariance")
    assert summarize({"level": "L0"}, [dict(run, evidence="E1")], None)["pass"]


def test_common_fix_error_does_not_inflate_within_run_scatter():
    from tools.factorgraph import place
    from tools.factortest.evaluate import fix_diagnostics

    gnss = {"origin": [55.0, 12.0], "heading": 30.0, "fixes": []}
    truth = {"cameras": {"a": {"c": [0, 0, 0]}, "b": {"c": [2, 1, 0]}}}
    for key, cam in truth["cameras"].items():
        lat, lon, h = place.from_project(np.array(cam["c"]) + [1, -2, 3], gnss["origin"], gnss["heading"])
        gnss["fixes"].append({"photo": key, "lat": lat, "lon": lon, "h": h})
    result = fix_diagnostics(gnss, truth)
    assert result["meanOffsetM"] == pytest.approx([1, -2, 3], abs=1e-6)
    assert result["stdM"] == pytest.approx([0, 0, 0], abs=1e-6)


def test_rigid_diagnostic_leaves_scale_and_shape_error_visible():
    from tools.factortest.evaluate import rigid_diagnostics

    truth = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], dtype=float)
    moved = truth @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]) + [1, 2, 3]
    cov = np.eye(9) * 0.01
    r = rigid_diagnostics(moved, truth, cov)
    assert r["angleDeg"] == pytest.approx(90)
    assert r["centroidShiftM"] > 2
    assert r["alignedRmsM"] < 1e-12
    assert r["alignedQuadraticPerCoordinate"] < 1e-20
    assert rigid_diagnostics(2 * moved, truth, cov)["alignedRmsM"] > 0.5
    assert rigid_diagnostics(moved[:2], truth[:2], cov[:6, :6]) is None


def white_corner_control(case, seed):
    """Run one C1 solve using known white corner noise and the normal initializer."""
    from pathlib import Path

    from lite_step.tests.test_tools_factortest_harness import _l0_detections
    from tools.factorgraph import graph, model
    from tools.factortest import capture, evaluate, scene

    with pytest.MonkeyPatch.context() as mp:
        spec, ev, cams, _ = _l0_detections(mp, seed, px_sigma=0.07)
        if case == "E5":
            ev["control"] = [{"point": p["node"], "p": p["surveyed"].tolist(), "sigma": p["sigma"]}
                             for p in scene.control_points(spec, seed)[0]]
        else:
            if case == "T4_no_bias":
                spec["gnss"]["phone"]["bias"] = [0, 0, 0]
            ev["gnss"] = scene.gnss_fixes(spec, cams, seed, "T4" if case.startswith("T4") else "T0")
        g, _ = model.build(ev, Path("."), log=lambda *_: None)
        sol = graph.solve(g)
        truth = {"cameras": {c["id"]: c for c in capture.plan(spec, "C1", seed)},
                 "points": scene.truth_points(spec["board"], scene.print_scale(spec, seed))}
        return sol.converged, evaluate.evaluate(sol, truth, absolute=True)


if __name__ == "__main__":
    from tools.factortest.evaluate import pooled_nees

    for condition in ("E5", "E2", "T4", "T4_no_bias"):
        runs = [white_corner_control(condition, i) for i in range(10)]
        metrics = [m for _, m in runs]
        print(condition, "unconverged seeds", [i for i, (ok, _) in enumerate(runs) if not ok])
        print("joint per dof", pooled_nees(metrics)["jointPerDof"],
              "median error (m)", np.median([m["pointErrorMedianM"] for m in metrics]),
              "mean aligned quadratic per coordinate",
              np.mean([m["rigidDiagnostics"]["alignedQuadraticPerCoordinate"] for m in metrics]))


def test_unknown_fix_is_recorded():
    from tools.factortest.evaluate import fix_diagnostics
    out = fix_diagnostics({"fixes": [{"photo": "missing"}]}, {"cameras": {}})
    assert out["unmatchedPhotos"] == ["missing"] and out["fixes"] == 0
