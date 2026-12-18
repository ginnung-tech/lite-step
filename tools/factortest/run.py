"""Runs of the factor test harness (README "A run").

A run is one combination of test scene, capture, evidence mix, noise tier and seed. The harness hands the factor
graph an evidence file (what a person would have: photos, intrinsics, the marker print spec, surveyed control
points for E5), lets it model the scene, and measures the result against the scene's ground truth.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import model as M
from tools.factorgraph import plates as PL
from tools.factortest import evaluate as EV
from tools.factortest import noise as N
from tools.factortest import projection as PC
from tools.factortest import render as R
from tools.factortest import scene as S

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUNS = HERE / "runs"
BASELINES = HERE / "baselines"
EVIDENCE_MIXES = ("E1", "E2", "E3", "E4", "E5")

#: lower is better; the ratchet compares each group's median over seeds with the baseline's
RATCHET_LOWER = ("cameraPositionRmseM", "cameraRotationMeanDeg", "pointErrorMedianM", "pointErrorP95M",
                 "checkpointErrorM", "plateCornerErrorMedianM", "plateCornerErrorP95M")
#: higher is better
RATCHET_HIGHER = ("completeness", "camerasSolved")
TOLERANCE = 0.10      # relative slack over the baseline
ABS_SLACK = {"cameraPositionRmseM": 1e-4, "cameraRotationMeanDeg": 1e-3, "pointErrorMedianM": 1e-4,
             "pointErrorP95M": 1e-4, "checkpointErrorM": 1e-4, "plateCornerErrorMedianM": 1e-4,
             "plateCornerErrorP95M": 1e-4, "completeness": 1e-9, "camerasSolved": 1e-9}


def code_version() -> dict:
    def git(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "tools"))}


def projection_check(spec: dict, set_dir: Path) -> dict:
    """The set's projection check, cached beside the renders (keyed by the check's code and every file it uses:
    the front-end it measures with, the frames, the scene)."""
    h = hashlib.sha256()
    for f in (HERE / "projection.py", HERE / "scene.py", HERE.parent / "factorgraph" / "frontend.py",
              HERE.parent / "factorgraph" / "se3.py"):
        h.update(f.read_bytes())
    key = h.hexdigest()[:12]
    path = set_dir / f"projection-{key}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    rs = R.load_set(set_dir)
    out = PC.check(set_dir, rs, S.truth_points(spec["board"], rs["printScale"]), spec["board"]["dictionary"])
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def evidence_for(spec: dict, set_dir: Path, rs: dict, mix: str, tier: str, seed: int, out: Path) -> tuple[dict, list]:
    """The evidence file of a run, and the control points held out as checkpoints."""
    photos = N.apply(tier, spec, set_dir, [c["image"] for c in rs["cameras"]], seed,
                     set_dir / "noise" / f"{tier}-s{seed}-{N.version(spec)}")
    b = spec["board"]
    ev = {"photos": [{"id": c["id"], "image": str(photos[c["image"]]), "K": np.asarray(c["K"]).tolist(),
                      "distortion": N.distortion(tier, spec)} for c in rs["cameras"]],
          "markers": {"dictionary": b["dictionary"], "size": b["markerSize"], "sizeSigma": b["sizeSigma"]}}
    held = []
    if mix == "E5":
        used, held = S.control_points(spec, seed)
        ev["control"] = [{"point": p["node"], "p": p["surveyed"].tolist(), "sigma": p["sigma"]} for p in used]
    elif mix == "E2":
        ev["gnss"] = S.gnss_fixes(spec, rs["cameras"], seed, tier)
    elif mix == "E3":
        sc = S.scan_points(spec, seed, tier)
        ev["scans"] = [{"id": sc["id"], "points": sc["points"], "sigma": sc["sigma"]}]
    elif mix == "E4":
        ev["sketch"] = S.sketch_dimensions(spec, seed, tier)
    elif mix != "E1":
        raise ValueError(f"evidence mix {mix} is not built yet (built: {', '.join(EVIDENCE_MIXES)})")
    out.mkdir(parents=True, exist_ok=True)
    (out / "evidence.json").write_text(json.dumps(ev, indent=1), encoding="utf-8")
    return ev, held


def run_one(spec: dict, capture: str, mix: str, tier: str, seed: int, root: Path, *, log=print,
            compile_models: bool = True) -> dict:
    run_id = f"{spec['level']}.{capture}.{mix}.{tier}.s{seed}"
    out = root / run_id
    set_dir = R.render(spec, capture, seed, log=log)
    rs = R.load_set(set_dir)
    pc = projection_check(spec, set_dir)
    _, held = evidence_for(spec, set_dir, rs, mix, tier, seed, out)
    t0 = time.perf_counter()
    try:
        evidence = M.load_evidence(out / "evidence.json")
        graph, report = M.build(evidence, out, log=lambda m: None)
        sol = G.solve(graph)
        error = None
    except Exception as e:  # a run that fails is a result: recorded, not raised
        sol, report, error = None, None, f"{type(e).__name__}: {e}"
    seconds = time.perf_counter() - t0
    rec = {"runId": run_id, "level": spec["level"], "capture": capture, "evidence": mix, "noise": tier,
           "seed": seed, "code": code_version(), "renderSet": set_dir.name, "projectionCheck": {
               k: pc[k] for k in ("pass", "conventionsMaxPx", "renderedMaxPx", "renderedMedianPx", "cornersMeasured")},
           "seconds": round(seconds, 3)}
    if error:
        rec["error"] = error
        log(f"{run_id}: FAILED {error}")
    else:
        truth = {"cameras": {c["id"]: {"R": c["R_project_cam"], "c": c["centre"]} for c in rs["cameras"]},
                 "points": S.truth_points(spec["board"], rs["printScale"]),
                 "markerByPoint": {S.point_id(m, k): m for m, corners in S.marker_corners(spec["board"]).items()
                                   for k in range(len(corners))}}
        rec["cornerDiagnostics"] = EV.corner_diagnostics(graph.factors, truth)
        if mix == "E2":
            rec["fixDiagnostics"] = EV.fix_diagnostics(evidence["gnss"], truth)
        cp = {"node": held[0]["node"], "p": held[0]["true"]} if held else None
        plates = PL.fit_plates(sol.estimates, spec["board"]["markerSize"])
        script = PL.write_model(plates, out / "model" / "model.py", name=f"{run_id}: the resulting model")
        model_ifc = PL.compile_model(script, REPO) if compile_models else None
        metrics = EV.evaluate(sol, truth, absolute=(mix in ("E2", "E5")), checkpoint=cp, plates=plates)
        if mix == "E2":
            metrics["alignment"] = "absolute (GNSS)"
        rec["resultingModel"] = {"script": str(script.relative_to(out)),
                                 "ifc": str(model_ifc.relative_to(out)) if model_ifc else None,
                                 "plates": len(plates)}
        rec.update({"evidenceHash": sol.evidence_hash, "solveVersion": sol.version, "frontEnd": report,
                    "solve": {"message": sol.message, "iterations": sol.iterations, "converged": sol.converged,
                              "settings": sol.settings}, "metrics": metrics})
        (out / "solution.json").write_text(json.dumps(sol.to_json()), encoding="utf-8")
        log(f"{run_id}: cam {metrics['cameraPositionRmseM'] * 1000:.2f} mm, point p50 "
            f"{metrics['pointErrorMedianM'] * 1000:.2f} mm"
            + (f", NEES {metrics['nees']['mean']:.2f}" if metrics.get("nees") else ""))
    (out / "run.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def _group(r: dict) -> str:
    return f"{r['capture']}/{r['evidence']}/{r['noise']}"


def summarize(spec: dict, runs: list[dict], baseline: dict | None) -> dict:
    groups: dict[str, list] = {}
    for r in runs:
        groups.setdefault(_group(r), []).append(r)
    out = {"level": spec["level"], "groups": {}, "failures": []}
    for g, rs in sorted(groups.items()):
        ok = [r for r in rs if "metrics" in r]
        row = {"runs": len(rs), "failed": [r["runId"] for r in rs if "error" in r], "metrics": {}}
        for k in RATCHET_LOWER + RATCHET_HIGHER:
            vals = [r["metrics"][k] for r in ok if r["metrics"].get(k) is not None]
            if vals:
                row["metrics"][k] = {"median": float(np.median(vals)), "max": float(np.max(vals)),
                                     "min": float(np.min(vals))}
        pooled = EV.pooled_nees([r["metrics"] for r in ok])
        row["nees"] = pooled
        out["groups"][g] = row
        for r in rs:
            if "error" in r:
                out["failures"].append({"group": g, "what": "run failed", "run": r["runId"], "detail": r["error"]})
            if "metrics" in r and r["evidence"] in ("E2", "E5") and r["metrics"].get("nees") is None:
                out["failures"].append({"group": g, "what": "no covariance", "run": r["runId"],
                                        "detail": r["metrics"].get("neesWhyNot")})
            elif "metrics" in r and r["evidence"] in ("E2", "E5") and not r["metrics"].get("jointNees"):
                out["failures"].append({"group": g, "what": "no joint covariance", "run": r["runId"]})
            if not r["projectionCheck"]["pass"]:
                out["failures"].append({"group": g, "what": "projection check", "run": r["runId"],
                                        "detail": r["projectionCheck"]})
        if pooled is not None:
            if not pooled["neesOk"]:
                out["failures"].append({"group": g, "what": "NEES outside chi-squared bounds",
                                        "detail": {"jointPerDof": pooled["jointPerDof"],
                                                   "bounds95": pooled["jointBounds95"],
                                                   "perPointMean": pooled["mean"]}})
            if not pooled["coverageOk"]:
                out["failures"].append({"group": g, "what": "ellipsoid coverage",
                                        "detail": {"coverage95": pooled["coverage95"],
                                                   "bounds": pooled["coverageBounds"]}})
        base = (baseline or {}).get("groups", {}).get(g)
        if baseline is not None and base is None:
            out["failures"].append({"group": g, "what": "no baseline for this group"})
        for k, v in row["metrics"].items():
            if not base or k not in base["metrics"]:
                continue
            b = base["metrics"][k]["median"]
            if k in RATCHET_LOWER and v["median"] > b * (1 + TOLERANCE) + ABS_SLACK[k]:
                out["failures"].append({"group": g, "what": f"{k} worse than baseline",
                                        "detail": {"median": v["median"], "baseline": b}})
            if k in RATCHET_HIGHER and v["median"] < b * (1 - TOLERANCE) - ABS_SLACK[k]:
                out["failures"].append({"group": g, "what": f"{k} worse than baseline",
                                        "detail": {"median": v["median"], "baseline": b}})
    out["pass"] = not out["failures"]
    return out


def write_baseline(spec: dict, summary: dict) -> Path:
    BASELINES.mkdir(parents=True, exist_ok=True)
    path = BASELINES / f"{spec['level']}.json"
    # A narrowed suite (one capture, some seeds) updates its own groups and keeps the others.
    groups = load_baseline(spec["level"])["groups"] if path.is_file() else {}
    groups.update({g: {"metrics": row["metrics"]} for g, row in summary["groups"].items()})
    data = {"level": spec["level"], "code": code_version(), "written": time.strftime("%Y-%m-%d"),
            "tolerance": TOLERANCE, "groups": dict(sorted(groups.items()))}
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


def load_baseline(level: str) -> dict | None:
    path = BASELINES / f"{level}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
