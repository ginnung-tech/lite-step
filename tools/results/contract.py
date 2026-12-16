"""The ``factortest-result`` contract (1.0, 1.1, 1.2): every way a result file breaks it, as the scorer refuses it.

No truth here, only the contract (``infrastructure/contracts/factortest-result/``; the schema and its fixtures are
copied in ``lite_step/tests/fixtures/factortest-result/``). It lives outside ``tools/factortest`` so that a blind
copy, which has no scorer, can still check its own result before handing it over:

    python -m tools.results check handoff/L1/result.json

prints every problem with its place in the file and exits 1, or prints "ok" and exits 0 when the scorer would take
the file. ``tools/factortest/score.py`` reads results through this module.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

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
#: the scale references a handoff can hold; ``NO_SCALE`` is what a result says when it held none
SCALE_REFERENCES = ("tape", "figure")
NO_SCALE = "none"
SHAPE_NAME = re.compile(r"^[A-Za-z0-9_-]+\.(corners|size|centre|radius|centreline|at)$")
PHOTO = re.compile(r"^photo-(\d+)$")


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
        elif v.get("reference") == NO_SCALE:
            # the handoff held no scale: the unit is the run's own, fixed by its gauge, and is never called metres
            for k in ("residual", "unit"):
                if k in v:
                    errs.append(f"scale.{k}: not with reference none (no scale was handed over: there is no "
                                "residual, and the model's unit is the gauge's, not metres)")
            _keys({k: x for k, x in v.items() if k not in ("residual", "unit")}, "scale", ("reference", "gauge"),
                  ("reference", "gauge"), errs)
            if "gauge" in v and not (isinstance(v["gauge"], str) and len(v["gauge"]) >= 10):
                errs.append("scale.gauge: in words, what fixes the model's unit")
        else:
            _keys(v, "scale", ("reference", "residual", "unit"), ("reference", "residual", "unit"), errs)
            if "reference" in v and v["reference"] not in SCALE_REFERENCES:
                errs.append(f"scale.reference: {' or '.join(SCALE_REFERENCES)}, or {NO_SCALE} with its gauge when "
                            "the handoff held no scale")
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


def _file(path: Path, suffix: str) -> Path:
    """``path`` resolved, refused unless it is an existing file with ``suffix``."""
    p = Path(path).resolve()
    if p.suffix.lower() != suffix or not p.is_file():
        raise SystemExit(f"not a {suffix} file: {p}")
    return p


#: numbers each part's value holds, by suffix (None: a multiple of 3, at least 2 points)
SIZES = {"corners": 24, "size": 3, "centre": 3, "radius": 1, "centreline": None}
WHAT = {"corners": "one box's 8 corners, 8 x 3 (a single point is not a box)", "size": "3 numbers",
        "centre": "3 numbers", "radius": "1 number (a sphere's; a tube's is one per centreline point)",
        "centreline": "N x 3 points, N at least 2"}


def _count(v) -> int:
    return sum(_count(x) for x in v) if isinstance(v, list) else 1


def _rows_of_three(v) -> bool:
    return isinstance(v, list) and all(isinstance(r, list) and len(r) == 3 for r in v)


def check(doc: Any) -> list[str]:
    """``validate`` and the value shapes the scorer then asks of each part (a box's 8 corners, a tube's radius
    one number per centreline point): every problem, or an empty list when the scorer takes the file."""
    errs = list(validate(doc))
    shape = doc.get("shape") if isinstance(doc, dict) else None
    for name, p in (shape.items() if isinstance(shape, dict) else []):
        suffix = name.rsplit(".", 1)[-1]
        if suffix not in SIZES or not isinstance(p, dict) or "value" not in p:
            continue
        n, want = _count(p["value"]), SIZES[suffix]
        if suffix in ("corners", "centreline") and not _rows_of_three(p["value"]):
            errs.append(f"shape.{name}.value: {WHAT[suffix]}: a list of [x, y, z] rows, not a flat list of numbers")
            continue
        line = shape.get(name.rsplit(".", 1)[0] + ".centreline") if suffix == "radius" else None
        if isinstance(line, dict) and "value" in line:
            pts = _count(line["value"]) // 3
            if n != pts:
                errs.append(f"shape.{name}.value: a tube's radius is one number per centreline point ({pts}), "
                            f"not {n}")
            continue
        if (want is None and (n % 3 or n < 6)) or (want is not None and n != want):
            errs.append(f"shape.{name}.value: {WHAT[suffix]}, not {n} number(s)")
    return errs


def main(argv: list[str]) -> int:
    """``check <result.json>``: every problem and exit 1, or "ok" and exit 0."""
    if len(argv) != 2 or argv[0] != "check":
        print("usage: python -m tools.results check <result.json>")
        return 2
    path = Path(argv[1])
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"{argv[1]}: {e}")
        return 1
    errs = check(doc)
    for e in errs:
        print(e)
    print("ok" if not errs else f"{len(errs)} problem(s): the scorer refuses this file")
    return 1 if errs else 0
