"""Metrics of one run against the harness's ground truth (README "Metrics and pass criteria").

Uncertainty honesty is the headline: an accurate solve that is overconfident fails. NEES and ellipsoid coverage
are computed only where the solve is absolute (GNSS, E2 or control points, E5): without an absolute reference the estimates and their
covariances are defined up to the gauge, and the evaluator only aligns (Sim3) before comparing positions.
"""

from __future__ import annotations

import numpy as np

from tools.factorgraph import se3

CHI2_95_3 = 7.815


def _chi2_bounds(dof: int, n: int, p: float = 0.95) -> tuple[float, float]:
    """Two-sided bounds of the mean NEES of ``n`` independent ``dof``-dimensional errors."""
    from scipy.stats import chi2
    a = (1.0 - p) / 2.0
    return float(chi2.ppf(a, dof * n) / n), float(chi2.ppf(1.0 - a, dof * n) / n)


def rigid_diagnostics(estimated, true, covariance) -> dict | None:
    """A sensitivity check only. Fit truth to the estimate in its own frame,
    keeping scale fixed. Reuse its covariance without claiming chi-square
    bounds for a residual from which we have fitted six parameters.
    """
    src, dst = np.asarray(true), np.asarray(estimated)
    if len(src) < 3 or any(np.linalg.matrix_rank(p - p.mean(axis=0)) < 2 for p in (src, dst)):
        return None
    _, rotation, translation = se3.umeyama(src, dst, with_scale=False)
    delta = dst - (src @ rotation.T + translation)
    weighted = delta.ravel() @ np.linalg.solve(covariance, delta.ravel())
    return {"angleDeg": float(se3.rotation_angle_deg(rotation, np.eye(3))),
            "centroidShiftM": float(np.linalg.norm(dst.mean(axis=0) - src.mean(axis=0))),
            "alignedRmsM": float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))),
            "alignedQuadraticPerCoordinate": float(weighted / delta.size)}


def fix_diagnostics(gnss: dict, truth: dict) -> dict:
    """Separate the fixes' mean shift from their spread in project coordinates."""
    from tools.factorgraph import place

    offsets, unknown = [], []
    for f in gnss["fixes"]:
        if f["photo"] not in truth["cameras"]:
            unknown.append(f["photo"])
            continue
        p = place.to_project(f["lat"], f["lon"], f["h"], gnss["origin"], gnss["heading"])
        offsets.append(p - truth["cameras"][f["photo"]]["c"])
    return {"fixes": len(offsets), "unmatchedPhotos": unknown, "meanOffsetM": np.mean(offsets, axis=0).tolist() if offsets else None,
            "stdM": np.std(offsets, axis=0).tolist() if offsets else None}


def corner_diagnostics(factors, truth: dict) -> dict:
    """Compare L0 observations with true pinhole pixels, independent of the fit.

    A translation shared by a marker's four corners can move its inferred
    pose while leaving a small post-fit residual. Report both the group
    translation and the remaining scatter in pixel units.
    """
    groups = {}
    unknown = []
    for f in factors:
        if f.type != "reprojection" or not f.enabled:
            continue
        photo, point = f.nodes
        cam = truth["cameras"].get(photo)
        if cam is None or point not in truth["points"]:
            unknown.append(f.id)
            continue
        uv, depth = se3.project_points(f.K, cam["R"], cam["c"], [truth["points"][point]])
        if depth[0] <= 0:
            unknown.append(f.id)
            continue
        error = np.asarray(f.measurement) - uv[0]
        marker = truth.get("markerByPoint", {}).get(point)
        if marker is None:
            unknown.append(f.id)
            continue
        groups.setdefault((photo, marker), []).append((error, error / f.sigma))

    rows, normalized = [], []
    for (photo, marker), values in sorted(groups.items()):
        errors, z = map(np.asarray, zip(*values))
        normalized.extend(z)
        mean = errors.mean(axis=0)
        rows.append({"photo": photo, "marker": marker, "corners": len(values),
                     "meanOffsetPx": mean.tolist(),
                     "withinMarkerRmsPx": float(np.sqrt(np.mean((errors - mean) ** 2))),
                     "maxDistancePx": float(np.linalg.norm(errors, axis=1).max())})
    return {"corners": len(normalized), "unmatchedFactors": unknown,
            "rmsPerAxisOverSigma": float(np.sqrt(np.mean(np.square(normalized)))) if normalized else None,
            "byPhotoMarker": rows}


def evaluate(solution, truth: dict, *, absolute: bool, checkpoint: dict | None = None,
             plates: dict | None = None) -> dict:
    """``truth``: {"cameras": {node id: {"R","c"}}, "points": {node id: xyz}}. ``checkpoint``: {"node", "p"}, a
    control point held out of the solve. ``plates``: the resulting model's plates (tools/factorgraph/plates.py),
    compared corner by corner with the true markers. Returns the metrics, each with its value (None when it does not apply,
    with the reason)."""
    est = solution.estimates
    cams = [c for c in truth["cameras"] if c in est]
    pts = [p for p in truth["points"] if p in est]
    src = [est[c]["c"] for c in cams] + [est[p]["p"] for p in pts]
    dst = [truth["cameras"][c]["c"] for c in cams] + [truth["points"][p] for p in pts]
    if absolute:
        s, R, t = 1.0, np.eye(3), np.zeros(3)
    else:
        s, R, t = se3.umeyama(src, dst, with_scale=True)

    def to_truth(p):
        return s * R @ np.asarray(p) + t

    cam_pos = [float(np.linalg.norm(to_truth(est[c]["c"]) - truth["cameras"][c]["c"])) for c in cams]
    cam_rot = [se3.rotation_angle_deg(R @ est[c]["R"], truth["cameras"][c]["R"]) for c in cams]
    pt_err = np.array([to_truth(est[p]["p"]) - np.asarray(truth["points"][p]) for p in pts])
    pt_norm = np.linalg.norm(pt_err, axis=1) if len(pts) else np.zeros(0)
    out = {
        "alignment": "absolute (control points)" if absolute else "Sim3 (photos only: up to scale and pose)",
        "simScale": s,
        "cameraPositionRmseM": float(np.sqrt(np.mean(np.square(cam_pos)))) if cams else None,
        "cameraRotationMeanDeg": float(np.mean(cam_rot)) if cams else None,
        "cameraRotationMaxDeg": float(np.max(cam_rot)) if cams else None,
        "pointErrorMedianM": float(np.median(pt_norm)) if len(pts) else None,
        "pointErrorP95M": float(np.percentile(pt_norm, 95)) if len(pts) else None,
        "completeness": len(pts) / max(1, len(truth["points"])),
        "camerasSolved": len(cams) / max(1, len(truth["cameras"])),
    }
    if plates:
        errs = [float(np.linalg.norm(to_truth(pl["corners"][k]) - truth["points"][f"m{m}c{k}"]))
                for m, pl in plates.items() for k in range(4) if f"m{m}c{k}" in truth["points"]]
        out["plateCornerErrorMedianM"] = float(np.median(errs)) if errs else None
        out["plateCornerErrorP95M"] = float(np.percentile(errs, 95)) if errs else None
        out["plates"] = len(plates)
    else:
        out["plateCornerErrorMedianM"] = out["plateCornerErrorP95M"] = None
        out["plates"] = 0
    inl = [r for r in solution.residuals if r.get("enabled")]
    out["inlierShare"] = sum(1 for r in inl if r["inlier"]) / max(1, len(inl))
    if checkpoint is not None and checkpoint["node"] in est:
        out["checkpointErrorM"] = float(np.linalg.norm(to_truth(est[checkpoint["node"]]["p"])
                                                       - np.asarray(checkpoint["p"])))
    else:
        out["checkpointErrorM"] = None
    have_cov = all(p in solution.covariance for p in pts)
    if absolute and len(pts) and have_cov:
        nees = []
        for p, e in zip(pts, pt_err):
            cov = np.asarray(solution.covariance[p])
            nees.append(float(e @ np.linalg.solve(cov, e)))
        nees = np.array(nees)
        lo, hi = _chi2_bounds(3, len(nees))
        out["nees"] = {"mean": float(nees.mean()), "bounds95": [lo, hi], "n": int(len(nees)),
                       "values": [float(v) for v in nees]}
        out["ellipsoidCoverage95"] = float(np.mean(nees <= CHI2_95_3))
        # The run's joint NEES: all points at once with their joint covariance. Points of one run share the
        # frame and scale error, so per-point values are not independent; the joint value is one chi-squared
        # draw with 3N degrees of freedom, and runs are independent of each other.
        if solution.point_joint is not None:
            idx = {p: i for i, p in enumerate(solution.point_ids)}
            sel = np.concatenate([np.arange(3 * idx[p], 3 * idx[p] + 3) for p in pts])
            C = solution.point_joint[np.ix_(sel, sel)]
            e = pt_err.ravel()
            out["jointNees"] = {"value": float(e @ np.linalg.solve(C, e)), "dof": int(len(e))}
            out["rigidDiagnostics"] = rigid_diagnostics([est[p]["p"] for p in pts],
                                                       [truth["points"][p] for p in pts], C)
    else:
        out["nees"] = None
        out["jointNees"] = None
        out["ellipsoidCoverage95"] = None
        out["neesWhyNot"] = ("no absolute reference: estimates and covariances are defined up to the gauge"
                             if not absolute else "no points" if not len(pts)
                             else f"the solve has no covariance: {solution.settings.get('covarianceWhyNot', '')[:200]}")
    out["gaugeFixed"] = bool(solution.settings.get("gaugeFixed"))
    return out


def pooled_nees(runs: list[dict]) -> dict | None:
    """The level's uncertainty-honesty verdict over several runs.

    - ``mean``: the spec's NEES, per point and averaged (near 3 for 3D positions); reported.
    - The verdict uses each run's joint NEES (one chi-squared draw with 3N degrees of freedom per run; runs are
      independent): the sum over runs, normalised per degree of freedom, must lie inside the two-sided 95%
      chi-squared bounds. Per-point values of one run are correlated, so bounds over points would be too tight.
    - Ellipsoid coverage (share of points inside their 95% ellipsoid) is reported; its bounds use the number of
      runs, not of points, for the same reason.
    """
    vals = [v for r in runs if r.get("nees") for v in r["nees"]["values"]]
    joint = [r["jointNees"] for r in runs if r.get("jointNees")]
    if not vals or not joint:
        return None
    from scipy.stats import chi2
    v = np.array(vals)
    total = float(sum(j["value"] for j in joint))
    dof = int(sum(j["dof"] for j in joint))
    lo, hi = float(chi2.ppf(0.025, dof) / dof), float(chi2.ppf(0.975, dof) / dof)
    norm = total / dof
    cov = float(np.mean(v <= CHI2_95_3))
    se = float(np.sqrt(0.95 * 0.05 / len(joint)))
    return {"mean": float(v.mean()), "points": int(len(v)), "runs": len(joint),
            "jointPerDof": norm, "jointBounds95": [lo, hi], "neesOk": lo <= norm <= hi,
            "coverage95": cov, "coverageBounds": [max(0.0, 0.95 - 3 * se), min(1.0, 0.95 + 3 * se)],
            "coverageOk": 0.95 - 3 * se <= cov <= 0.95 + 3 * se}
