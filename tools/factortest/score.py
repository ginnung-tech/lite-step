"""A run's result against the truth, for every level (README "Scoring a result").

The result is a ``factortest-result`` 1.0, 1.1 or 1.2 file (1.1: the run's ``sigmas``, each with a reason where the agent set it; 1.2: the solve's status, its hypotheses and each camera's solution) (``infrastructure/contracts/factortest-result/``; the schema and its
fixtures are copied in ``lite_step/tests/fixtures/factortest-result/``). It is checked first and refused, with every
reason, when it does not hold to the contract; that includes a family of factors that does not state both
``rowsBefore`` and ``rowsAfter`` (spec C3) and a covariance whose side is not the number of numbers in its value.

The run works in its own frame. Its cameras (``photo-NN`` is the NN-th true camera) are aligned to the true ones by
a similarity (Umeyama: scale, rotation, translation), and every place it gives is moved by that alignment.
Lengths that are the run's own scale (a box's sizes, a sphere's radius and crown, the distance between centres)
are compared in the run's own metres, so a wrong scale shows there and in ``alignment.scale``.

Every parameter and every camera gets its **error over sigma**: ``sqrt(chi2 / dof)`` of its error whitened by its
own covariance (moved into the truth's frame where the error is). The RMS over all of them is the score of
honesty: near 1 is honest, well above 1 overconfident, well below 1 underconfident. The solve's own variance factor
is not the judge. The contract carries no covariance between two parameters, so a figure derived from two (the
crown, the distance between centres) treats them as independent, and says so.

- **Cameras**: centre (3) and rotation (3) as one 6-dof error, the rotation as ``R' = exp([r]x) R``.
- **Boxes** (``<block>.corners``, ``<block>.size``): each corner against the nearest true corner of the nearest
  true block, after the alignment; each size against the true size along the true axis its own axis lies on.
- **Spheres** (``<sphere>.centre``, ``<sphere>.radius``): the centre after the alignment; the radius, the crown
  (``centre z + radius``, from the run's own z = 0, which its frame puts on the ground) and the share above the
  ground in the run's metres; the distance between every two centres.
- **The tube** (``<tube>.centreline``, ``<tube>.radius``): each centreline point's distance across the true
  centreline (2 dof: along the line is no error) and the radius there; with ``ifc`` also the surface both ways,
  as the L5 scorer did.
- **The figure** (``figure.at``): its foot's centre on the ground, after the alignment.
- **Heading** and **clock**: against the truth's (the clock offset the render applied, 0 for older sets).
- **Lines kept against the snap** (spec A3): every stretch a trace marks ``"measure": "line"`` (the traces in
  ``traces/`` beside the result, ``survey-trace`` 2.0) is snapped with the fixed method, and the line and the snap
  are each measured against the true outline: which was nearer is counted.

    python tools/factortest/cli.py score --truth <render set> --result <result.json> [--ifc <model.ifc>]
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from tools.factorgraph import se3

VERSION = "1.2"
#: the versions the scorer takes: 1.1 adds the run's ``sigmas`` table (required) and a family's ``sigmaFrom``; 1.2
#: the solve's ``status``, its ``hypotheses`` and each camera's ``solution`` (contract ``cameras`` 1.1)
VERSIONS = ("1.0", "1.1", "1.2")
STATUSES = ("converged-point", "converged-set", "inconsistent", "non-converged")
SIGMA_FROM_FAMILY = ("calibration", "agent", "evidence")
SUFFIXES = ("corners", "size", "centre", "radius", "centreline", "at")
FAMILY_KINDS = ("measurement", "uncalibrated", "prior")
UNUSED_WHY = ("far from every part", "kind unsure", "disagrees", "awaiting look", "no tool measures it")
CAMERA_ORDER = ["rx", "ry", "rz", "cx", "cy", "cz"]
SHAPE_NAME = re.compile(r"^[A-Za-z0-9_-]+\.(corners|size|centre|radius|centreline|at)$")
PHOTO = re.compile(r"^photo-(\d+)$")
#: kinds of edge whose true place is the outer outline of the true geometry (the A3 count measures only these)
OUTER_KINDS = ("sky", "ground", "contact")
SUPERSAMPLE = 4


class ResultError(ValueError):
    """A result the scorer refuses: ``reasons`` holds every one, each with its place in the file."""

    def __init__(self, reasons: list[str]):
        self.reasons = reasons
        super().__init__("the result does not hold to factortest-result:\n  " + "\n  ".join(reasons))


# --- the contract --------------------------------------------------------------------------------------------

def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_int(v) -> bool:
    return _is_num(v) and float(v).is_integer()


def _numbers(v, where: str, errs: list[str]) -> list[float]:
    """The numbers of a value (a number, or arrays of them, nested), in row-major order."""
    if _is_num(v):
        return [float(v)]
    if isinstance(v, list) and v:
        out: list[float] = []
        for i, x in enumerate(v):
            out.extend(_numbers(x, f"{where}[{i}]", errs))
        return out
    errs.append(f"{where}: a number, or a non-empty array of numbers")
    return []


def _matrix(v, where: str, errs: list[str], side: int | None = None) -> np.ndarray | None:
    if not (isinstance(v, list) and v and all(isinstance(r, list) and r for r in v)
            and all(_is_num(x) for r in v for x in r)):
        errs.append(f"{where}: a non-empty array of non-empty arrays of numbers")
        return None
    if len({len(r) for r in v}) != 1 or len(v[0]) != len(v):
        errs.append(f"{where}: a square matrix")
        return None
    if side is not None and len(v) != side:
        errs.append(f"{where}: {side} x {side} (one row per number of the value), not {len(v)} x {len(v)}")
        return None
    return np.asarray(v, float)


def _keys(d: dict, where: str, required: tuple, allowed: tuple, errs: list[str]) -> None:
    for k in required:
        if k not in d:
            errs.append(f"{where}.{k}: required")
    for k in d:
        if k not in allowed:
            errs.append(f"{where}.{k}: not a field of the contract")


def _v12_errors(doc: dict, v12: bool) -> list[str]:
    """1.2's fields: required there, refused before it. The hypotheses are checked against contract ``cameras``."""
    errs = []
    fields = ("status", "hypotheses")
    if not v12:
        return [f"{k}: a field of 1.2, not of {doc.get('version')}" for k in (*fields, "statusWhy") if k in doc]
    errs += [f"{k}: required in 1.2 (staged alignment spec, Convergence)" for k in fields if k not in doc]
    if "status" in doc:
        if doc["status"] not in STATUSES:
            errs.append(f"status: one of {', '.join(STATUSES)}, not {doc['status']!r}")
        elif doc["status"] in ("inconsistent", "non-converged") and not doc.get("statusWhy"):
            errs.append(f"statusWhy: required when the status is {doc['status']}")
    if "hypotheses" in doc:
        from tools.cameras import solution as SOL
        hyp = doc["hypotheses"]
        if not isinstance(hyp, list) or not hyp:
            errs.append("hypotheses: a list of hypothesis records, at least one")
        else:
            errs += [f"hypotheses: {e}" for e in SOL.validate({"version": "1.1", "records": hyp}, "hypotheses")]
    return errs


def validate(doc: Any) -> list[str]:
    """Every way ``doc`` breaks factortest-result 1.0, 1.1 or 1.2 (the schema, and what the schema cannot check: a
    covariance's side, its symmetry). An empty list is a result the scorer takes."""
    errs: list[str] = []
    if not isinstance(doc, dict):
        return ["the result: a JSON object"]
    _keys(doc, "result", ("version", "level", "frame", "cameras", "shape", "scale", "solve", "families", "unused"),
          ("version", "level", "frame", "cameras", "shape", "heading", "clock", "scale", "solve", "families",
           "unused", "sigmas", "status", "statusWhy", "hypotheses"), errs)
    if "version" in doc and doc["version"] not in VERSIONS:
        errs.append(f"version: one of {', '.join(VERSIONS)}, not {doc['version']!r}")
    v11 = doc.get("version") in ("1.1", "1.2")
    v12 = doc.get("version") == "1.2"
    if v11 and "sigmas" not in doc:
        errs.append("sigmas: required in 1.1 (spec D4: every sigma the run used, with a reason for each the agent set)")
    if "sigmas" in doc and not v11:
        errs.append("sigmas: a field of 1.1, not of 1.0")
    errs += _v12_errors(doc, v12)
    if "sigmas" in doc:
        from tools.survey import sources as S
        rows = doc["sigmas"]
        if not isinstance(rows, list) or not rows:
            errs.append("sigmas: a list, at least one")
        else:
            for i, r in enumerate(rows):
                try:
                    S.check_sigmas([r])
                except ValueError as e:
                    errs.append(str(e).replace("sigmas[0]", f"sigmas[{i}]"))
    if "level" in doc and not (isinstance(doc["level"], str) and re.fullmatch(r"L[0-9]+", doc["level"])):
        errs.append("level: L and a number")
    if "frame" in doc and not (isinstance(doc["frame"], str) and len(doc["frame"]) >= 10):
        errs.append("frame: in words, where the origin is and where +X points")
    cams = doc.get("cameras")
    if "cameras" in doc:
        if not isinstance(cams, dict) or not cams:
            errs.append("cameras: an object keyed by photo id (not a list), at least one")
        else:
            for pid, c in cams.items():
                w = f"cameras.{pid}"
                if not isinstance(c, dict):
                    errs.append(f"{w}: an object")
                    continue
                _keys(c, w, ("R", "centre", "covariance") + (("solution",) if v12 else ()),
                      ("R", "centre", "covariance", "solution"), errs)
                if "solution" in c:
                    from tools.cameras import solution as SOL
                    errs += [f"{w}.solution: {e}" for e in SOL.validate(c["solution"])]
                if "R" in c and not (isinstance(c["R"], list) and len(c["R"]) == 3 and all(
                        isinstance(r, list) and len(r) == 3 and all(_is_num(x) for x in r) for r in c["R"])):
                    errs.append(f"{w}.R: 3 x 3 numbers")
                if "centre" in c and not (isinstance(c["centre"], list) and len(c["centre"]) == 3
                                          and all(_is_num(x) for x in c["centre"])):
                    errs.append(f"{w}.centre: 3 numbers")
                cov = c.get("covariance")
                if "covariance" in c:
                    if not isinstance(cov, dict):
                        errs.append(f"{w}.covariance: an object with order and matrix")
                    else:
                        _keys(cov, f"{w}.covariance", ("order", "matrix"), ("order", "matrix"), errs)
                        if "order" in cov and cov["order"] != CAMERA_ORDER:
                            errs.append(f"{w}.covariance.order: {' '.join(CAMERA_ORDER)}, not {cov['order']}")
                        if "matrix" in cov:
                            m = _matrix(cov["matrix"], f"{w}.covariance.matrix", errs, 6)
                            if m is not None and not np.allclose(m, m.T, rtol=1e-6, atol=1e-12):
                                errs.append(f"{w}.covariance.matrix: symmetric")
    shape = doc.get("shape")
    if "shape" in doc:
        if not isinstance(shape, dict) or not shape:
            errs.append("shape: an object of parameters, at least one")
        else:
            for name, p in shape.items():
                w = f"shape.{name}"
                if not SHAPE_NAME.fullmatch(name):
                    errs.append(f"{w}: a name <part>.<{'|'.join(SUFFIXES)}>")
                if not isinstance(p, dict):
                    errs.append(f"{w}: an object with value and covariance")
                    continue
                _keys(p, w, ("value", "covariance"), ("value", "covariance"), errs)
                n = len(_numbers(p["value"], f"{w}.value", errs)) if "value" in p else None
                if "covariance" in p:
                    m = _matrix(p["covariance"], f"{w}.covariance", errs, n or None)
                    if m is not None and not np.allclose(m, m.T, rtol=1e-6, atol=1e-12):
                        errs.append(f"{w}.covariance: symmetric")
    for key, fields in (("heading", ("bearingDeg", "sigmaDeg")), ("clock", ("offsetS", "sigmaS"))):
        if key in doc:
            v = doc[key]
            if not isinstance(v, dict):
                errs.append(f"{key}: an object")
                continue
            _keys(v, key, fields, fields, errs)
            if fields[0] in v and not _is_num(v[fields[0]]):
                errs.append(f"{key}.{fields[0]}: a number")
            if fields[1] in v and not (_is_num(v[fields[1]]) and v[fields[1]] > 0):
                errs.append(f"{key}.{fields[1]}: a number above 0")
    if "scale" in doc:
        v = doc["scale"]
        if not isinstance(v, dict):
            errs.append("scale: an object")
        else:
            _keys(v, "scale", ("reference", "residual", "unit"), ("reference", "residual", "unit"), errs)
            if "reference" in v and v["reference"] not in ("tape", "figure"):
                errs.append("scale.reference: tape or figure")
            if "residual" in v and not _is_num(v["residual"]):
                errs.append("scale.residual: a number")
            if "unit" in v and v["unit"] != "m":
                errs.append("scale.unit: m")
    if "solve" in doc:
        v = doc["solve"]
        if not isinstance(v, dict):
            errs.append("solve: an object")
        else:
            _keys(v, "solve", ("cost", "iterations", "converged"), ("cost", "iterations", "converged"), errs)
            if "cost" in v and not (_is_num(v["cost"]) and v["cost"] >= 0):
                errs.append("solve.cost: a number, 0 or more")
            if "iterations" in v and not (_is_int(v["iterations"]) and v["iterations"] >= 0):
                errs.append("solve.iterations: a whole number, 0 or more")
            if "converged" in v and not isinstance(v["converged"], bool):
                errs.append("solve.converged: true or false")
    if "families" in doc:
        fams = doc["families"]
        if not isinstance(fams, list) or not fams:
            errs.append("families: every family of factors, at least one")
        else:
            for i, f in enumerate(fams):
                w = f"families[{i}]"
                if not isinstance(f, dict):
                    errs.append(f"{w}: an object")
                    continue
                for k in ("rowsBefore", "rowsAfter"):
                    if k not in f:
                        errs.append(f"{w}.{k}: required (spec C3: a family states its rows before and after "
                                    "thinning, both)")
                _keys(f, w, ("name", "kind"), ("name", "kind", "rowsBefore", "rowsAfter", "groups")
                      + (("sigmaFrom",) if v11 else ()), errs)
                if "sigmaFrom" in f and f["sigmaFrom"] not in SIGMA_FROM_FAMILY:
                    errs.append(f"{w}.sigmaFrom: one of {', '.join(SIGMA_FROM_FAMILY)}")
                if "name" in f and not (isinstance(f["name"], str) and f["name"]):
                    errs.append(f"{w}.name: a name")
                if "kind" in f and f["kind"] not in FAMILY_KINDS:
                    errs.append(f"{w}.kind: one of {', '.join(FAMILY_KINDS)}")
                for k in ("rowsBefore", "rowsAfter", "groups"):
                    if k in f and not (_is_int(f[k]) and f[k] >= 0):
                        errs.append(f"{w}.{k}: a whole number, 0 or more")
    if "unused" in doc:
        un = doc["unused"]
        if not isinstance(un, list):
            errs.append("unused: a list (empty when every line was used)")
        else:
            for i, u in enumerate(un):
                w = f"unused[{i}]"
                if not isinstance(u, dict):
                    errs.append(f"{w}: an object")
                    continue
                _keys(u, w, ("photo", "ref", "why"), ("photo", "ref", "why", "distancePx"), errs)
                for k in ("photo", "ref"):
                    if k in u and not (isinstance(u[k], str) and u[k]):
                        errs.append(f"{w}.{k}: a name")
                if "why" in u and u["why"] not in UNUSED_WHY:
                    errs.append(f"{w}.why: one of {', '.join(UNUSED_WHY)}")
                if "distancePx" in u and not (_is_num(u["distancePx"]) and u["distancePx"] >= 0):
                    errs.append(f"{w}.distancePx: a number, 0 or more")
    return errs


def load_result(path: Path) -> dict:
    """The result at ``path``, refused (ResultError, every reason) unless it holds to the contract."""
    p = _file(path, ".json")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ResultError([f"{p}: not JSON ({e})"]) from None
    errs = validate(doc)
    if errs:
        raise ResultError(errs)
    return doc


# --- helpers -------------------------------------------------------------------------------------------------

def _file(path: Path, suffix: str) -> Path:
    """``path`` resolved, refused unless it is an existing file with ``suffix``."""
    p = Path(path).resolve()
    if p.suffix.lower() != suffix or not p.is_file():
        raise SystemExit(f"not a {suffix} file: {p}")
    return p


def out_file(path: Path) -> Path:
    """Where the score is written: a ``.json`` file whose folder exists, resolved."""
    p = Path(path).resolve()
    if p.suffix.lower() != ".json" or not p.parent.is_dir() or p.is_dir():
        raise SystemExit(f"the score goes to a .json file in an existing folder: {p}")
    return p


def _sample(vertices: np.ndarray, triangles: np.ndarray, spacing: float, rng) -> np.ndarray:
    """Points on the triangles, about one per ``spacing`` squared metres (at least one per triangle)."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.round(area / spacing ** 2)).astype(int)
    idx = np.repeat(np.arange(len(triangles)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])


def _stats(d: np.ndarray) -> dict:
    a = np.abs(d)
    return {"n": len(d), "medianM": float(np.median(a)), "p95M": float(np.percentile(a, 95)),
            "maxM": float(a.max()), "meanSignedM": float(np.mean(d))}


def whitened(name: str, error, cov, unit: str = "m") -> dict:
    """One scored item: its error, its sigma per component, ``chi2`` (the error whitened by ``cov``), its dof and
    ``errOverSigma`` = sqrt(chi2 / dof). A covariance that is not positive definite gives no chi2, and says so."""
    e = np.atleast_1d(np.asarray(error, float))
    C = np.atleast_2d(np.asarray(cov, float))
    C = (C + C.T) / 2
    out: dict[str, Any] = {"name": name, "error": [round(float(x), 6) for x in e],
                           "sigma": [round(float(math.sqrt(max(x, 0.0))), 6) for x in np.diag(C)], "unit": unit}
    w, V = np.linalg.eigh(C)
    if not (w > 1e-300).all():
        out.update({"chi2": None, "dof": len(e), "errOverSigma": None,
                    "note": "its covariance is not positive definite: no error over sigma"})
        return out
    chi2 = float(((V.T @ e) ** 2 / w).sum())
    out.update({"chi2": chi2, "dof": len(e), "errOverSigma": math.sqrt(chi2 / len(e))})
    return out


def _rms(items: list[dict]) -> dict | None:
    ok = [i for i in items if i.get("chi2") is not None]
    if not ok:
        return None
    chi2, dof = sum(i["chi2"] for i in ok), sum(i["dof"] for i in ok)
    return {"rms": math.sqrt(chi2 / dof), "items": len(ok), "dof": dof,
            "worst": max(ok, key=lambda i: i["errOverSigma"])["name"],
            **({"withoutCovariance": [i["name"] for i in items if i.get("chi2") is None]}
               if len(ok) < len(items) else {})}


def _block(C: np.ndarray, i: int, n: int = 3) -> np.ndarray:
    return C[i * n:(i + 1) * n, i * n:(i + 1) * n]


# --- the truth -----------------------------------------------------------------------------------------------

def load_truth(truth_dir: Path) -> dict:
    """A render set's truth (``scene.json``, ``cameras.json``): what the scorer measures against."""
    d = Path(truth_dir).resolve()
    scene = json.loads(_file(d / "scene.json", ".json").read_text(encoding="utf-8"))
    cams = json.loads(_file(d / "cameras.json", ".json").read_text(encoding="utf-8"))["cameras"]
    return {"dir": d, "scene": scene, "cameras": cams}


def truth_figure(scene: dict) -> list[dict]:
    """The figure "1" as it was built: the render's record (``figure``) or, for a set rendered before the noise
    was applied, the drawing itself."""
    if scene.get("figure"):
        return scene["figure"]
    from tools.factortest import scene as S
    return S.figure_boxes(scene["spec"]) if scene["spec"].get("scaleFigure") else []


def truth_spheres(scene: dict) -> list[dict]:
    return [{**s, "centre": np.asarray(s["centre"], float)} for s in scene.get("spheres") or []]


def truth_tube(scene: dict) -> dict | None:
    t = scene.get("tube")
    if not t:
        return None
    out = {k: np.asarray(v, float) if isinstance(v, list) else v for k, v in t.items()}
    return out


def clock_offset(scene: dict) -> float:
    """The offset of the true time from the stated one that the render applied (0 for a set rendered before)."""
    return float((scene.get("statedNoise") or {}).get("clockOffsetS", 0.0))


# --- scoring -------------------------------------------------------------------------------------------------

def _parts(shape: dict) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for name, p in shape.items():
        part, suffix = name.rsplit(".", 1)
        out.setdefault(part, {})[suffix] = {"value": np.asarray(p["value"], float),
                                            "cov": np.asarray(p["covariance"], float)}
    return out


class _Align:
    def __init__(self, s: float, R: np.ndarray, t: np.ndarray):
        self.s, self.R, self.t = s, R, t

    def point(self, p) -> np.ndarray:
        return self.s * np.asarray(p, float) @ self.R.T + self.t

    def cov(self, C) -> np.ndarray:
        """A place's covariance moved into the truth's frame."""
        return self.s ** 2 * self.R @ np.asarray(C, float) @ self.R.T


def score_cameras(res: dict, truth: dict) -> tuple[_Align, dict, list[dict]]:
    cams = truth["cameras"]
    pairs, unknown = [], []
    for pid, c in sorted(res["cameras"].items()):
        m = PHOTO.fullmatch(pid)
        k = int(m.group(1)) - 1 if m else -1
        if not 0 <= k < len(cams):
            unknown.append(pid)
            continue
        t = cams[k]
        pairs.append((pid, np.asarray(c["R"], float), np.asarray(c["centre"], float),
                      np.asarray(c["covariance"]["matrix"], float),
                      np.asarray(t["R_project_cam"], float).T, np.asarray(t["centre"], float)))
    if len(pairs) < 3:
        raise SystemExit(f"{len(pairs)} of the result's cameras are photos of the truth (photo-01 .. "
                         f"photo-{len(cams):02d}); the alignment needs 3")
    s, Ra, t = se3.umeyama([p[2] for p in pairs], [p[5] for p in pairs], with_scale=True)
    al = _Align(s, Ra, t)
    items, per = [], []
    T = np.zeros((6, 6))
    T[:3, :3] = np.eye(3)
    T[3:, 3:] = s * Ra
    for pid, R, c, C, Rt, ct in pairs:
        de = al.point(c) - ct
        r = se3.so3_log(R @ Ra.T @ Rt.T)
        item = whitened(f"camera {pid}", np.r_[r, de], T @ C @ T.T, unit="rad, m")
        items.append(item)
        per.append({"photo": pid, "positionM": float(np.linalg.norm(de)),
                    "rotationDeg": float(np.degrees(np.linalg.norm(r))), "errOverSigma": item["errOverSigma"]})
    pos = np.array([p["positionM"] for p in per])
    rot = np.array([p["rotationDeg"] for p in per])
    out = {"matched": len(pairs), "notInTruth": unknown, "positionRmseM": float(np.sqrt(np.mean(pos ** 2))),
           "positionMaxM": float(pos.max()), "rotationMeanDeg": float(rot.mean()), "rotationMaxDeg": float(rot.max()),
           "perPhoto": per, "honesty": _rms(items)}
    return al, out, items


#: a point's covariance holds the truth when its squared Mahalanobis distance is within this (chi-square, 3 dof, 99 %)
INSIDE_CHI2_3 = 11.344866730144373
#: a path or a region holds the truth within this many of its largest observed centre sigma
INSIDE_SIGMAS = 3.0
STATUS_RANK = {s: i for i, s in enumerate(STATUSES)}


def _centre_sigma(cand: dict) -> float:
    """The largest sigma an observed direction gives the centre (its centre components), at least 1 mm."""
    params = cand["parameters"]
    idx = [params.index(k) for k in ("centre.x", "centre.y", "centre.z")]
    best = 1e-3
    for d in cand["observable"]:
        if "sigma" in d:
            best = max(best, d["sigma"] * float(np.linalg.norm([d["vector"][i] for i in idx])))
    return best


def _polyline_distance(line: np.ndarray, p: np.ndarray) -> float:
    best = float("inf")
    for a, b in zip(line[:-1], line[1:]):
        ab = b - a
        u = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0))
        best = min(best, float(np.linalg.norm(a + u * ab - p)))
    return best


def candidate_holds(cand: dict, truth_centre: np.ndarray, al: _Align) -> dict:
    """Whether one candidate holds the true camera centre, and how large it is (spec "Scoring")."""
    rep = cand["representation"]
    c = al.point(cand["pose"]["centreM"])
    out: dict[str, Any] = {"candidate": cand["id"], "representation": rep, "weight": cand["weight"]}
    if rep == "path":
        line = np.array([al.point(s["centreM"]) for s in cand["path"]["samples"]])
        d = _polyline_distance(line, truth_centre)
        tol = INSIDE_SIGMAS * al.s * _centre_sigma(cand)
        f = [s["focalPx"] for s in cand["path"]["samples"]]
        out.update(inside=d <= tol, distanceM=d, toleranceM=tol,
                   pathLengthM=float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()),
                   focalPx=[min(f), max(f)], unbounded=any(e["kind"] != "evidence" for e in cand["path"]["ends"]))
        return out
    if "covariance" in cand:
        params = cand["parameters"]
        idx = [params.index(k) for k in ("centre.x", "centre.y", "centre.z")]
        C = al.cov(np.asarray(cand["covariance"], float)[np.ix_(idx, idx)])
        e = c - truth_centre
        m2 = float(e @ np.linalg.pinv(C) @ e)
        out.update(inside=m2 <= INSIDE_CHI2_3, mahalanobis2=m2, distanceM=float(np.linalg.norm(e)))
    else:
        d = float(np.linalg.norm(c - truth_centre))
        tol = INSIDE_SIGMAS * al.s * _centre_sigma(cand)
        out.update(inside=d <= tol, distanceM=d, toleranceM=tol)
    if cand["free"]:
        out["freeRanges"] = [d["range"] for d in cand["free"]]
    return out


def score_sets(res: dict, truth: dict, scene: dict, al: _Align) -> dict | None:
    """A 1.2 result's sets: per photo, is the truth inside a candidate, how large is the set, is the status right?
    A set holding the truth scores better than a point beside it. None for results before 1.2."""
    if res.get("version") != "1.2":
        return None
    cams = truth["cameras"]
    per = []
    for pid, c in sorted(res["cameras"].items()):
        m = PHOTO.fullmatch(pid)
        k = int(m.group(1)) - 1 if m else -1
        if "solution" not in c or not 0 <= k < len(cams):
            continue
        sol = c["solution"]
        tc = np.asarray(cams[k]["centre"], float)
        held = [candidate_holds(x, tc, al) for x in sol["candidates"]]
        per.append({"photo": pid, "status": sol["status"], "candidates": len(held),
                    "truthInside": any(h["inside"] for h in held),
                    "inside": next((h["candidate"] for h in held if h["inside"]), None), "sets": held})
    expected = scene.get("expectedStatus")
    actives = [h for h in res["hypotheses"] if h["status"] == "active"]
    return {"status": res["status"], "statusWhy": res.get("statusWhy"), "expectedStatus": expected,
            "statusRight": None if expected is None else res["status"] == expected,
            "activeHypotheses": len(actives),
            "truthInsideShare": (sum(p["truthInside"] for p in per) / len(per)) if per else None,
            "perPhoto": per}


def score_boxes(parts: dict, scene: dict, al: _Align) -> tuple[dict, list[dict]]:
    from tools.factortest import scene as S
    boxes = list(scene["spec"].get("boxes") or [])
    if not boxes:
        return {}, []
    true = {b["id"]: S.box_corners(b) for b in boxes}
    out, items = {}, []
    for part, p in parts.items():
        if "corners" not in p:
            if "size" in p:
                out[part] = {"note": "a size without its corners is not scored: the corners say which block and "
                                     "which axis it is"}
            continue
        V = p["corners"]["value"]
        if V.shape != (8, 3):
            raise ResultError([f"shape.{part}.corners: 8 x 3, not {' x '.join(map(str, V.shape))}"])
        C = p["corners"]["cov"]
        P = al.point(V)
        bid = min(true, key=lambda b: float(np.linalg.norm(true[b].mean(0) - P.mean(0))))
        Q = true[bid]
        rows, seen = [], set()
        for k in range(8):
            j = int(np.argmin(np.linalg.norm(Q - P[k], axis=1)))
            it = whitened(f"{part} corner {k}", P[k] - Q[j], al.cov(_block(C, k)))
            items.append(it)
            rows.append({"corner": k, "trueCorner": f"{bid}c{j}", "errorM": float(np.linalg.norm(P[k] - Q[j])),
                         "errOverSigma": it["errOverSigma"]})
            seen.add(j)
        rec: dict[str, Any] = {"trueBlock": bid, "corners": rows,
                               "cornerErrorMedianM": float(np.median([r["errorM"] for r in rows])),
                               "cornerErrorMaxM": float(max(r["errorM"] for r in rows))}
        if len(seen) < 8:
            rec["note"] = f"{8 - len(seen)} true corner(s) matched by none: two of the run's corners went to one"
        if "size" in p:
            sv, sc = p["size"]["value"].ravel(), p["size"]["cov"]
            if sv.shape != (3,):
                raise ResultError([f"shape.{part}.size: 3 numbers"])
            lo, hi = Q.min(0), Q.max(0)
            sizes = []
            for i in range(3):
                d = P[1 << i] - P[0]
                ax = int(np.argmax(np.abs(d)))
                tsize = float(hi[ax] - lo[ax])
                it = whitened(f"{part} size {i}", sv[i] - tsize, [[sc[i, i]]])
                items.append(it)
                sizes.append({"axis": i, "trueAxis": "xyz"[ax], "givenM": float(sv[i]), "trueM": tsize,
                              "errorM": float(sv[i] - tsize), "sigmaM": it["sigma"][0],
                              "errOverSigma": it["errOverSigma"]})
            rec["sizes"] = sizes
            rec["sizesNote"] = "in the run's own metres: the scale's error shows here"
        out[part] = rec
    return out, items


def score_spheres(parts: dict, scene: dict, al: _Align) -> tuple[dict, list[dict]]:
    truths = truth_spheres(scene)
    found = {part: p for part, p in parts.items() if "centre" in p and "centreline" not in p}
    if not truths or not found:
        return {}, []
    out, items, given = {}, [], []
    for part, p in found.items():
        c, Cc = p["centre"]["value"].ravel(), p["centre"]["cov"]
        if c.shape != (3,) or "radius" not in p or p["radius"]["value"].size != 1:
            raise ResultError([f"shape.{part}: a sphere is <sphere>.centre (3) and <sphere>.radius (1)"])
        r, vr = float(p["radius"]["value"].ravel()[0]), float(p["radius"]["cov"][0, 0])
        tc = al.point(c)
        tr = min(truths, key=lambda t: float(np.linalg.norm(t["centre"] - tc)))
        it_c = whitened(f"{part} centre", tc - tr["centre"], al.cov(Cc))
        it_r = whitened(f"{part} radius", r - tr["radius"], [[vr]])
        crown, tcrown = c[2] + r, float(tr["centre"][2] + tr["radius"])
        it_k = whitened(f"{part} crown", crown - tcrown, [[Cc[2, 2] + vr]])
        f = (c[2] + r) / (2 * r)
        J = np.array([1 / (2 * r), -c[2] / (2 * r * r)])
        it_f = whitened(f"{part} share above ground", f - tr["visibleFraction"],
                        [[float(J @ np.diag([Cc[2, 2], vr]) @ J)]], unit="")
        items += [it_c, it_r, it_k, it_f]
        given.append((part, c, Cc, tr))
        out[part] = {"trueSphere": tr["id"], "centreErrorM": float(np.linalg.norm(tc - tr["centre"])),
                     "centre": it_c, "radius": it_r, "crown": it_k, "shareAboveGround": it_f,
                     "note": "radius, crown and share in the run's own metres, from its z = 0; crown and share take "
                             "the centre and radius as independent (the contract carries no covariance between them)"}
    between = []
    for i in range(len(given)):
        for j in range(i + 1, len(given)):
            (pa, ca, Ca, ta), (pb, cb, Cb, tb) = given[i], given[j]
            d = float(np.linalg.norm(ca - cb))
            u = (ca - cb) / max(d, 1e-12)
            it = whitened(f"{pa} to {pb}", d - float(np.linalg.norm(ta["centre"] - tb["centre"])),
                          [[float(u @ (Ca + Cb) @ u)]])
            items.append(it)
            between.append({**it, "givenM": d})
    if between:
        out["betweenCentres"] = between
    return out, items


def score_figure(parts: dict, scene: dict, al: _Align) -> tuple[dict, list[dict]]:
    p = parts.get("figure", {}).get("at")
    if p is None:
        return {}, []
    fig = truth_figure(scene)
    foot = next((b for b in fig if b["id"] == "onefoot"), None)
    if foot is None:
        return {"note": "the truth has no figure"}, []
    true = np.array([(foot["min"][0] + foot["max"][0]) / 2, (foot["min"][1] + foot["max"][1]) / 2, 0.0])
    v = p["value"].ravel()
    if v.shape != (3,):
        raise ResultError(["shape.figure.at: 3 numbers"])
    it = whitened("figure at", al.point(v) - true, al.cov(p["cov"]))
    return {"errorM": float(np.linalg.norm(al.point(v) - true)), **it}, [it]


def _nearest_on_line(line: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, float]:
    """The point of polyline ``line`` nearest ``p``, the line's direction there, its segment and the share along it."""
    A, B = line[:-1], line[1:]
    E = B - A
    t = np.clip(((p - A) * E).sum(1) / np.maximum((E * E).sum(1), 1e-18), 0, 1)
    Q = A + t[:, None] * E
    k = int(np.argmin(np.linalg.norm(Q - p, axis=1)))
    return Q[k], E[k] / max(np.linalg.norm(E[k]), 1e-18), k, float(t[k])


def score_tube(parts: dict, scene: dict, al: _Align, ifc: Path | None, spacing: float = 0.25) -> tuple[dict, list[dict]]:
    truth = truth_tube(scene)
    found = {part: p for part, p in parts.items() if "centreline" in p}
    out, items = {}, []
    if truth is not None and found:
        line, rad = truth["centreline"], truth["radius"]
        for part, p in found.items():
            L, CL = p["centreline"]["value"], p["centreline"]["cov"]
            if L.ndim != 2 or L.shape[1] != 3 or "radius" not in p or p["radius"]["value"].size != len(L):
                raise ResultError([f"shape.{part}: a tube is <tube>.centreline (n x 3) and <tube>.radius (n)"])
            rv, Cr = p["radius"]["value"].ravel(), p["radius"]["cov"]
            across, rerr, z_line, z_rad = [], [], [], []
            for i, q in enumerate(al.point(L)):
                near, tan, k, u = _nearest_on_line(line, q)
                Bm = np.linalg.svd(np.eye(3) - np.outer(tan, tan))[0][:, :2]       # the plane across the line
                it = whitened(f"{part} centreline {i}", Bm.T @ (q - near), Bm.T @ al.cov(_block(CL, i)) @ Bm)
                r_true = float(rad[k] + u * (rad[k + 1] - rad[k]))
                it_r = whitened(f"{part} radius {i}", al.s * rv[i] - r_true, [[al.s ** 2 * Cr[i, i]]])
                items += [it, it_r]
                across.append(float(np.linalg.norm(q - near)))
                rerr.append(float(al.s * rv[i] - r_true))
                z_line.append(it)
                z_rad.append(it_r)
            out[part] = {"centrelineAcrossM": _stats(np.asarray(across)), "radiusM": _stats(np.asarray(rerr)),
                         "centrelineHonesty": _rms(z_line), "radiusHonesty": _rms(z_rad),
                         "note": "after the alignment: the radius is scaled by it, so the scale's error is not here"}
    if ifc is not None and truth is not None:
        out["surface"] = _tube_surface(scene, truth, al, ifc, spacing=spacing)
    return out, items


def _tube_surface(scene: dict, truth: dict, al: _Align, ifc: Path, *, spacing: float = 0.25,
                  figure_m: float = 6.0) -> dict:
    """The model's surface both ways against the true skin (the L5 scorer's measure)."""
    from scipy.spatial import cKDTree

    from tools.factortest import tube as W
    from tools.survey.scene import Scene
    sc = Scene.from_ifc(_file(ifc, ".ifc"))
    V0 = np.asarray(sc.vertices, dtype=float)
    V = al.point(V0)
    T = np.asarray(sc.triangles)
    fig = np.asarray(scene["spec"]["scaleFigure"]["at"], float) if scene["spec"].get("scaleFigure") else None
    keep = []
    for k in range(len(sc.elements)):
        tri = T[np.asarray(sc.tri_element) == k]
        if not len(tri):
            continue
        if fig is None or np.linalg.norm(V[np.unique(tri)].mean(0)[:2] - fig) > figure_m:
            keep.append(tri)
    if not keep:
        raise SystemExit(f"{ifc}: no element apart from the figure")
    rng = np.random.default_rng(0)
    # the model's flat cut at its own ground is not a surface it claims: drop it in its own frame, before the
    # alignment (which can lift that cut a few centimetres above the true ground and into the true body)
    model = _sample(V0, np.concatenate(keep), spacing, rng)
    model = al.point(model[model[:, 2] > 0.05])
    m2t = W.surface_distance(model, truth)
    mesh = W.surface({"centreline": truth["centreline"], "radius": truth["radius"], "arcM": truth["arcM"]})
    skin = _sample(mesh["positions"], mesh["indices"], spacing, rng)
    skin = skin[skin[:, 2] > 0.05]
    t2m, _ = cKDTree(model).query(skin)
    return {"modelToTruth": _stats(m2t),
            "truthToModel": {**_stats(t2m), **{f"within{w}m": float(np.mean(t2m <= w)) for w in (0.25, 0.5, 1.0)}}}


def score_heading(res: dict, scene: dict, al: _Align) -> dict | None:
    h = res.get("heading")
    if h is None:
        return None
    y_true = al.R @ np.array([0.0, 1.0, 0.0])              # the run's +Y in the true frame
    true_brg = (scene["geo"]["headingDeg"] + math.degrees(math.atan2(y_true[0], y_true[1]))) % 360
    err = (h["bearingDeg"] - true_brg + 180) % 360 - 180
    return {"givenDeg": h["bearingDeg"], "trueDeg": float(true_brg),
            **whitened("heading", err, [[h["sigmaDeg"] ** 2]], unit="deg")}


def score_clock(res: dict, scene: dict) -> dict | None:
    c = res.get("clock")
    if c is None:
        return None
    true = clock_offset(scene)
    return {"givenS": c["offsetS"], "trueS": true, **whitened("clock", c["offsetS"] - true, [[c["sigmaS"] ** 2]],
                                                             unit="s")}


# --- lines kept against the snap (spec A3) -------------------------------------------------------------------

def _clip_ground(poly: np.ndarray) -> np.ndarray:
    """A polygon cut to what lies on or above the ground (z >= 0): Sutherland-Hodgman against one plane."""
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        if a[2] >= 0:
            out.append(a)
        if (a[2] >= 0) != (b[2] >= 0):
            out.append(a + (b - a) * (a[2] / (a[2] - b[2])))
    return np.asarray(out)


def truth_triangles(scene: dict) -> np.ndarray:
    """The true geometry as triangles (n x 3 x 3, the project frame): the blocks, the figure, the spheres and the
    tube, as the render drew them."""
    from tools.factortest import scene as S
    tris = []
    for b in list(scene["spec"].get("boxes") or []) + truth_figure(scene):
        Q = S.box_corners(b)
        for f in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
            tris += [Q[[f[0], f[1], f[2]]], Q[[f[0], f[2], f[3]]]]
    for s in truth_spheres(scene):
        th, ph = np.meshgrid(np.linspace(0, np.pi, 97), np.linspace(0, 2 * np.pi, 193), indexing="ij")
        P = s["centre"] + s["radius"] * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
        a, b, c, d = P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]
        tris += list(np.stack([a, b, c], -2).reshape(-1, 3, 3)) + list(np.stack([a, c, d], -2).reshape(-1, 3, 3))
    t = truth_tube(scene)
    if t is not None:
        from tools.factortest import tube as W
        m = W.surface({"centreline": t["centreline"], "radius": t["radius"], "arcM": t["arcM"]})
        tris += list(m["positions"][m["indices"].astype(int)])
    return np.asarray(tris, float).reshape(-1, 3, 3)


def outline_distance(tris: np.ndarray, cam: dict) -> np.ndarray:
    """Per pixel of the photo (at ``SUPERSAMPLE`` times its size), the distance in photo pixels to the outline of
    the true geometry above the ground seen through the true camera."""
    import cv2

    w, h = cam["size"]
    K, R, c = np.asarray(cam["K"], float), np.asarray(cam["R_project_cam"], float).T, np.asarray(cam["centre"], float)
    k = SUPERSAMPLE
    mask = np.zeros((h * k, w * k), np.uint8)

    def proj(P):
        X = (P - c) @ R.T
        return np.c_[K[0, 0] * X[:, 0] / X[:, 2] + K[0, 2], K[1, 1] * X[:, 1] / X[:, 2] + K[1, 2]], X[:, 2]

    above = (tris[:, :, 2] >= 0).all(1)
    polys = [t for t in tris[above]]
    polys += [q for q in (_clip_ground(t) for t in tris[~above & (tris[:, :, 2] >= 0).any(1)]) if len(q) >= 3]
    batch = []
    for P in polys:
        uv, z = proj(P)
        if (z > 0.01).all():
            batch.append(np.round(uv * k - 0.5).astype(np.int32))
        if len(batch) >= 5000:
            cv2.fillPoly(mask, batch, 255)
            batch = []
    if batch:
        cv2.fillPoly(mask, batch, 255)
    edge = mask ^ cv2.erode(mask, np.ones((3, 3), np.uint8))
    return cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 5) / k


def _at(dist: np.ndarray, pts: np.ndarray) -> np.ndarray:
    k = SUPERSAMPLE
    q = np.round(np.asarray(pts, float) * k - 0.5).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < dist.shape[1]) & (q[:, 1] < dist.shape[0])
    out = np.full(len(q), np.nan)
    out[ok] = dist[q[ok, 1], q[ok, 0]]
    return out


def _dense(points: np.ndarray, step: float = 2.0) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    at = np.unique(np.r_[np.arange(0, s[-1], step), s[-1]])
    return np.stack([np.interp(at, s, points[:, 0]), np.interp(at, s, points[:, 1])], 1)


def score_kept_lines(res_dir: Path, truth: dict, traces_dir: Path | None = None) -> dict:
    """Every stretch kept as the agent's line (``measure: line``): was the line or the snap nearer the truth?"""
    folder = Path(traces_dir) if traces_dir else res_dir / "traces"
    files = sorted(folder.glob("*.json")) if folder.is_dir() else []
    rows, skipped = [], []
    tris = None
    dists: dict[str, np.ndarray] = {}
    for f in files:
        doc = json.loads(f.read_text(encoding="utf-8"))
        kept = [(part["owner"], st) for part in doc.get("parts", []) for st in part.get("stretches", [])
                if st.get("measure") == "line"]
        if not kept:
            continue
        m = PHOTO.fullmatch(str(doc.get("photo", "")))
        k = int(m.group(1)) - 1 if m else -1
        if not 0 <= k < len(truth["cameras"]):
            skipped += [{"trace": f.name, "stretch": st.get("id"), "why": "the photo is not one of the truth's"}
                        for _, st in kept]
            continue
        image = (res_dir / doc["image"]) if doc.get("image") else None
        if image is None or not image.is_file():
            skipped += [{"trace": f.name, "stretch": st.get("id"), "why": f"no photo at {image}"} for _, st in kept]
            continue
        if tris is None:
            tris = truth_triangles(truth["scene"])
        if doc["photo"] not in dists:
            dists[doc["photo"]] = outline_distance(tris, truth["cameras"][k])
        dist = dists[doc["photo"]]
        from tools.survey import edges, trace
        img = edges._read(image)
        maps, feats = edges.edge_maps(img), edges.feature_stack(img)
        for owner, st in kept:
            if st["kind"] not in OUTER_KINDS:
                skipped.append({"trace": f.name, "stretch": st.get("id"), "why": f"kind {st['kind']}: its true "
                                "place is not on the outer outline, which is all this measures"})
                continue
            pts = np.asarray(st["points"], float)
            snapped = trace.snap_points(maps, feats, img, pts)
            ok = np.isfinite(snapped["offset"])
            d_line = _at(dist, _dense(pts))
            d_snap = _at(dist, snapped["found"][ok]) if ok.any() else np.array([np.nan])
            ml, ms = float(np.nanmedian(d_line)), (float(np.nanmedian(d_snap)) if np.isfinite(d_snap).any()
                                                   else None)
            nearer = "line" if ms is None or ml < ms - 0.05 else ("snap" if ms < ml - 0.05 else "tie")
            rows.append({"photo": doc["photo"], "owner": owner, "stretch": st.get("id"), "kind": st["kind"],
                         "reason": st.get("reason"), "lineMedianPx": round(ml, 3),
                         "snapMedianPx": None if ms is None else round(ms, 3), "nearer": nearer})
    return {"traces": len(files), "kept": len(rows),
            "lineNearer": sum(r["nearer"] == "line" for r in rows),
            "snapNearer": sum(r["nearer"] == "snap" for r in rows),
            "tie": sum(r["nearer"] == "tie" for r in rows), "stretches": rows, "notMeasured": skipped}


# --- the whole -----------------------------------------------------------------------------------------------

def score(truth_dir: Path, result: Path, ifc: Path | None = None, *, traces: Path | None = None,
          spacing: float = 0.25) -> dict:
    """The result at ``result`` against the render set at ``truth_dir`` (module docstring)."""
    res = load_result(result)
    res_dir = Path(result).resolve().parent
    truth = load_truth(truth_dir)
    scene = truth["scene"]
    parts = _parts(res["shape"])
    for part, p in parts.items():
        for suffix, v in p.items():
            if v["cov"].shape[0] != v["value"].size:
                raise ResultError([f"shape.{part}.{suffix}.covariance: side {v['value'].size}"])
    al, cams, items = score_cameras(res, truth)
    shape: dict[str, Any] = {}
    for fn in (score_boxes, score_spheres, score_figure):
        got, its = fn(parts, scene, al)
        if got:
            shape[fn.__name__[6:]] = got
        items += its
    got, its = score_tube(parts, scene, al, ifc, spacing)
    if got:
        shape["tube"] = got
    items += its
    heading, clock = score_heading(res, scene, al), score_clock(res, scene)
    items += [x for x in (heading, clock) if x is not None]
    params = [i for i in items if not i["name"].startswith("camera ")]
    unused: dict[str, int] = {}
    for u in res["unused"]:
        unused[u["why"]] = unused.get(u["why"], 0) + 1
    return {
        "level": res["level"], "result": str(Path(result).resolve()), "truth": str(truth["dir"]),
        "truthSeed": scene.get("seed"), "frame": res["frame"],
        "alignment": {"scale": al.s, "scaleErrorOfTheRun": 1.0 / al.s - 1.0, "cameras": cams["matched"]},
        "honesty": {"all": _rms(items), "parameters": _rms(params), "cameras": cams["honesty"],
                    "note": "RMS of error over sigma: near 1 is honest"},
        "cameras": cams, "sets": score_sets(res, truth, scene, al), "shape": shape, "heading": heading,
        "clock": clock,
        "scale": res["scale"], "solve": res["solve"],
        "families": [{**f, "rowsKept": (f["rowsAfter"] / f["rowsBefore"]) if f["rowsBefore"] else None}
                     for f in res["families"]],
        "unused": {"total": len(res["unused"]), "byWhy": unused},
        "keptLines": score_kept_lines(res_dir, truth, traces),
        "items": items,
    }
