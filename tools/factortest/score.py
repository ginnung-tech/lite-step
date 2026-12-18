"""A run's result against the truth, for every level (README "Scoring a result").

The result is a ``factortest-result`` 1.0, 1.1 or 1.2 file (1.1: the run's ``sigmas``, each with a reason where the agent set it; 1.2: the solve's status, its hypotheses and each camera's solution) (``infrastructure/contracts/factortest-result/``; the schema and its
fixtures are copied in ``lite_step/tests/fixtures/factortest-result/``). It is checked first and refused, with every
reason, when it does not hold to the contract; that includes a family of factors that does not state both
``rowsBefore`` and ``rowsAfter`` (spec C3) and a covariance whose side is not the number of numbers in its value.

The run works in its own frame. Its cameras (``photo-NN`` is the NN-th true camera) are aligned to the true ones by
a similarity (Umeyama: scale, rotation, translation), and every place it gives is moved by that alignment.
Lengths that are the run's own scale (a box's sizes, a sphere's radius and crown, the distance between centres)
are compared in the run's own metres, so a wrong scale shows there and in ``alignment.scale``.

**The shape alone** (``shapeFit``): the run's shape is also fitted to the true one by a similarity found from the
shape only, no camera in it, so a right building with wrong cameras is still a right building. Boxes: every part
is given one true block and its 8 corners the block's 8, one to one, over every way of numbering a box by its own
axes; the lowest residual wins, and the fit is never a reflection. Spheres: their centres, where at least 3 are
not on one line. The tube: its centreline, end to end. ``shapeFit`` holds the fit's ``scale`` (truth metres per
unit of the run), the RMS after it (``rmsM``, and ``rmsOverSize``: over the true shape's largest extent, the same
whatever the run's unit), and the cameras' errors after it. Each size is also given at that scale
(``givenScaledM``).

**The scale is judged apart** (``scaleVerdict``): what the handoff held (the truth's ``spec``: a tape, the figure,
or neither), what the result says its reference was, whether the two agree, and the run's unit against the metre.
A result whose reference is ``none`` claims no metres: its unit is a fact, never an error, and its own lengths
(sizes, radii) are judged at the fit's scale.

Every parameter and every camera gets its **error over sigma**: ``sqrt(chi2 / dof)`` of its error whitened by its
own covariance (moved into the truth's frame where the error is). The RMS over all of them is the score of
honesty: near 1 is honest, well above 1 overconfident, well below 1 underconfident. The solve's own variance factor
is not the judge. The contract carries no covariance between two parameters, so a figure derived from two (the
crown, the distance between centres) treats them as independent, and says so.

- **Cameras**: centre (3) and rotation (3) as one 6-dof error, the rotation as ``R' = exp([r]x) R``.
- **Boxes** (``<block>.corners``, ``<block>.size``): each corner against the nearest true corner of the nearest
  true block, after the alignment; each size against the true size along one true axis, the three paired one to
  one (a size goes with the edge of the run's own box that has its length).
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

import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from tools.factorgraph import se3

# the contract (no truth) lives in tools/results/contract.py, so a blind copy can check a result too
from tools.results.contract import (  # noqa: F401  (re-exported: score.validate, score.ResultError, ...)
    CAMERA_ORDER,
    FAMILY_KINDS,
    NO_SCALE,
    PHOTO,
    SHAPE_NAME,
    SIGMA_FROM_FAMILY,
    STATUSES,
    SUFFIXES,
    UNUSED_WHY,
    VERSION,
    VERSIONS,
    ResultError,
    _file,
    _is_int,
    _is_num,
    _keys,
    _matrix,
    _numbers,
    _v12_errors,
    load_result,
    validate,
)

#: kinds of edge whose true place is the outer outline of the true geometry (the A3 count measures only these)
OUTER_KINDS = ("sky", "ground", "contact")
SUPERSAMPLE = 4


# --- helpers -------------------------------------------------------------------------------------------------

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


def _camera_pairs(res: dict, truth: dict) -> tuple[list[tuple], list[str]]:
    """The result's cameras that are photos of the truth, each ``(photo, R, centre, covariance, true R, true
    centre)`` with both rotations world to camera; and the ids that are none of the truth's."""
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
    return pairs, unknown


def score_cameras(res: dict, truth: dict) -> tuple[_Align, dict, list[dict]]:
    cams = truth["cameras"]
    pairs, unknown = _camera_pairs(res, truth)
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


# --- the shape alone -----------------------------------------------------------------------------------------

def _box_numberings() -> np.ndarray:
    rows = []
    for perm in itertools.permutations(range(3)):
        for flip in range(8):
            rows.append([sum(((k >> perm[i] & 1) ^ (flip >> i & 1)) << i for i in range(3)) for k in range(8)])
    return np.asarray(rows)


#: the 48 ways one box's corners are numbered by its own three axes (corner k: bits 0, 1, 2, low or high along them):
#: each row takes a corner's number in one numbering to its number in another. Half of them swap the hand of the
#: axes; that renames corners and mirrors nothing
BOX_NUMBERINGS = _box_numberings()
_PERM4 = np.asarray(list(itertools.permutations(range(4))))
#: below this share of a point set's largest spread, its second spread counts as none: the points are on one line
ON_ONE_LINE = 1e-3
#: mappings of parts to true parts tried one by one; above it no fit is searched
FIT_MAPPINGS = 720


def own_order(V: np.ndarray) -> np.ndarray:
    """The order in which a box's 8 corners are numbered by three of its own edges (corner k: bits 0, 1, 2 along
    them), whatever order the run listed them in: the numbering under which they lie nearest a parallelepiped. The
    first listed corner stays corner 0."""
    best, order = math.inf, np.arange(8)
    for a, b, c in itertools.combinations(range(1, 8), 3):
        e = V[[a, b, c]] - V[0]
        rest = [i for i in range(1, 8) if i not in (a, b, c)]
        pred = V[0] + np.array([e[0] + e[1], e[0] + e[2], e[1] + e[2], e.sum(0)])
        cost = ((pred[:, None, :] - V[rest][None, :, :]) ** 2).sum(-1)[np.arange(4), _PERM4].sum(1)
        k = int(np.argmin(cost))
        if cost[k] < best:
            best = float(cost[k])
            r = [rest[i] for i in _PERM4[k]]
            order = np.array([0, a, b, r[0], c, r[1], r[2], r[3]])
    return order


def _number_box(P: np.ndarray, Q: np.ndarray) -> int:
    """The row of ``BOX_NUMBERINGS`` under which corners ``P`` (numbered by their own axes) lie nearest ``Q``."""
    D = ((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1)
    return int(np.argmin(D[np.arange(8), BOX_NUMBERINGS].sum(1)))


def _spread(P: np.ndarray) -> bool:
    """Whether the points hold at least 3 that are not on one line (what a similarity needs)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if len(P) < 3:
        return False
    w = np.linalg.svd(P - P.mean(0), compute_uv=False)
    return bool(w[0] > 0 and w[1] > ON_ONE_LINE * w[0])


def _similarity(src: np.ndarray, dst: np.ndarray) -> _Align | None:
    """``dst ~ s R src + t`` (Umeyama: a rotation, never a reflection); None where the points give none."""
    if not _spread(src):
        return None
    s, R, t = se3.umeyama(src, dst, with_scale=True)
    return _Align(s, R, t) if math.isfinite(s) and s > 0 else None


def fit_boxes(run: list[tuple[str, np.ndarray]], true: list[tuple[str, np.ndarray]]):
    """The similarity that lays the run's boxes on the true ones, from their corners alone: ``(alignment, [(part,
    true block, pairing)])``, ``pairing[k]`` the true corner of the run's corner k; None when there is none.

    Every way of giving each part its own true block is tried, and for each, every numbering of one part against
    its block starts a fit: under the fit so far each part takes the numbering that lays its corners nearest its
    block's (always one to one), the similarity is refitted to all corners, until the numberings stay. The lowest
    sum of squares wins; of equals, the first found."""
    run = [(part, V) for part, V in run if _spread(V)]
    n = min(len(run), len(true))
    if n == 0 or math.comb(len(run), n) * math.perm(len(true), n) > FIT_MAPPINGS:
        return None
    orders = [own_order(V) for _, V in run]
    own = [V[o] for (_, V), o in zip(run, orders)]
    size2 = float(sum(np.ptp(Q, axis=0).max() ** 2 for _, Q in true))
    best, seen = None, set()
    for rs in itertools.combinations(range(len(run)), n):
        src = np.concatenate([own[r] for r in rs])
        for ts in itertools.permutations(range(len(true)), n):
            for anchor in range(n):
                for start in BOX_NUMBERINGS:
                    al = _similarity(own[rs[anchor]], true[ts[anchor]][1][start])
                    while al is not None:
                        nums = tuple(_number_box(al.point(own[r]), true[t][1]) for r, t in zip(rs, ts))
                        if (rs, ts, nums) in seen:
                            break
                        seen.add((rs, ts, nums))
                        dst = np.concatenate([true[t][1][BOX_NUMBERINGS[k]] for t, k in zip(ts, nums)])
                        al = _similarity(src, dst)
                        if al is None:
                            break
                        ss = float(((al.point(src) - dst) ** 2).sum())
                        if best is None or ss < best[0] - 1e-12 * size2:
                            best = (ss, al, rs, ts, nums)
    if best is None:
        return None
    _, al, rs, ts, nums = best
    matches = []
    for r, t, k in zip(rs, ts, nums):
        pairing = np.empty(8, int)
        pairing[orders[r]] = BOX_NUMBERINGS[k]
        matches.append((run[r][0], true[t][0], pairing))
    return al, matches


def fit_points(run: np.ndarray, true: np.ndarray):
    """The similarity that lays the run's points on the true ones, each run point given its own true point, over
    every such mapping: ``(alignment, [true index of each fitted run point], [the run points fitted])``; None when
    fewer than 3 can be paired, they are on one line, or the mappings are too many to try."""
    n = min(len(run), len(true))
    if n < 3 or math.comb(len(run), n) * math.perm(len(true), n) > FIT_MAPPINGS:
        return None
    best = None
    for rs in itertools.combinations(range(len(run)), n):
        src = run[list(rs)]
        for ts in itertools.permutations(range(len(true)), n):
            dst = true[list(ts)]
            al = _similarity(src, dst) if _spread(dst) else None
            if al is None:
                continue
            ss = float(((al.point(src) - dst) ** 2).sum())
            if best is None or ss < best[0] - 1e-12 * float(np.ptp(true, axis=0).max() ** 2):
                best = (ss, al, list(ts), list(rs))
    return None if best is None else best[1:]


def _along(line: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The points of a polyline at these shares of its length (0: its start, 1: its end)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.stack([np.interp(share * s[-1], s, line[:, k]) for k in range(3)], 1)


def fit_line(run: np.ndarray, true: np.ndarray):
    """The similarity that lays the run's centreline on the true one, from the two lines alone: ``(alignment,
    distance of each of the run's points across the true line)``; None for a straight line (a turn about it is
    free).

    The two lines are taken end to end: each of the run's points goes with the true line's point at the same
    share of the length, either way round, and the nearer fit wins. A stretch of a curve fits other stretches of
    it at other scales, so a part of the line has no place of its own: a run that models part of the length
    shows what it left out as error here."""
    if not (_spread(run) and _spread(true)):
        return None
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))]
    best = None
    for way in (true, true[::-1]):
        al = _similarity(run, _along(way, s / s[-1]))
        if al is None:
            continue
        across = np.array([float(np.linalg.norm(q - _nearest_on_line(true, q)[0])) for q in al.point(run)])
        if best is None or float((across ** 2).sum()) < float((best[1] ** 2).sum()) - 1e-18:
            best = (al, across)
    return best


def cameras_after(al: _Align, pairs: list[tuple]) -> dict:
    """Each camera's place and rotation against the truth after the alignment ``al`` (no covariance here)."""
    per = [{"photo": pid, "positionM": float(np.linalg.norm(al.point(c) - ct)),
            "rotationDeg": float(np.degrees(np.linalg.norm(se3.so3_log(R @ al.R.T @ Rt.T))))}
           for pid, R, c, _, Rt, ct in pairs]
    if not per:
        return {"matched": 0, "perPhoto": []}
    pos, rot = np.array([p["positionM"] for p in per]), np.array([p["rotationDeg"] for p in per])
    return {"matched": len(per), "positionRmseM": float(np.sqrt(np.mean(pos ** 2))), "positionMaxM": float(pos.max()),
            "rotationMeanDeg": float(rot.mean()), "rotationMaxDeg": float(rot.max()), "perPhoto": per}


def shape_fit(parts: dict, scene: dict) -> tuple[dict, _Align | None, dict]:
    """The run's shape fitted to the true shape from the shape alone (module docstring): the ``shapeFit`` section
    without its cameras, the fit (None when the level's shape gives none; the section's ``note`` says why), and
    for boxes each fitted part's ``(true block, pairing)``."""
    from tools.factortest import scene as S
    none = {"kind": None, "scale": None, "rmsM": None, "maxM": None, "rmsOverSize": None}
    boxes = list(scene["spec"].get("boxes") or [])
    run_boxes = [(part, p["corners"]["value"]) for part, p in parts.items()
                 if "corners" in p and p["corners"]["value"].shape == (8, 3)]
    spheres = truth_spheres(scene)
    run_spheres = [(part, p["centre"]["value"].ravel()) for part, p in parts.items()
                   if "centre" in p and "centreline" not in p and p["centre"]["value"].size == 3]
    tube = truth_tube(scene)
    run_tubes = [(part, p["centreline"]["value"]) for part, p in parts.items()
                 if "centreline" in p and p["centreline"]["value"].ndim == 2 and p["centreline"]["value"].shape[1] == 3]

    def section(kind: str, al: _Align, errors: dict[str, np.ndarray], extent: np.ndarray, per: dict) -> dict:
        e = np.concatenate(list(errors.values()))
        size = float(np.ptp(extent, axis=0).max())
        rms = float(np.sqrt(np.mean(e ** 2)))
        return {"kind": kind, "scale": al.s, "rmsM": rms, "maxM": float(e.max()), "rmsOverSize": rms / size,
                "sizeM": size, "points": len(e),
                "parts": {part: {**per.get(part, {}), "medianM": float(np.median(d)), "maxM": float(d.max())}
                          for part, d in errors.items()}}

    if boxes and run_boxes:
        true = [(b["id"], S.box_corners(b)) for b in boxes]
        got = fit_boxes(run_boxes, true)
        if got is None:
            return {**none, "note": "the run's boxes give no similarity (corners all in one place or on one line, "
                                    "or too many blocks to pair): the cameras' alignment is all there is"}, None, {}
        al, matches = got
        by_part, corners = dict(run_boxes), dict(true)
        errors, per = {}, {}
        for part, bid, pairing in matches:
            d = np.linalg.norm(al.point(by_part[part]) - corners[bid][pairing], axis=1)
            errors[part] = d
            per[part] = {"trueBlock": bid, "corners": [{"corner": k, "trueCorner": f"{bid}c{int(pairing[k])}",
                                                        "errorM": float(d[k])} for k in range(8)]}
        out = section("boxes", al, errors, np.concatenate([Q for _, Q in true]), per)
        fitted, used = {m[0] for m in matches}, {m[1] for m in matches}
        left = [part for part, _ in run_boxes if part not in fitted]
        missing = [bid for bid, _ in true if bid not in used]
        if left:
            out["partsWithoutABlock"] = left
        if missing:
            out["blocksWithoutAPart"] = missing
        if left or missing:
            # Keep the similarity and the real corner errors independent of
            # coverage. Charge one truth span for each unpaired corner.
            count = 8 * (len(left) + len(missing))
            n, span = out["points"], out["sizeM"]
            out.update(matchedRmsM=out["rmsM"], matchedMaxM=out["maxM"], penaltyPoints=count,
                       penaltyPerPointM=span)
            rms = ((n * out["rmsM"] ** 2 + count * span ** 2) / (n + count)) ** 0.5
            out.update(rmsM=rms, rmsOverSize=rms / span, maxM=max(span, out["maxM"]), points=n + count)
            out["note"] = "RMS includes one scene span per unpaired corner: " + "; ".join(
                x for x in (f"no true block for {', '.join(left)}" if left else "",
                            f"no part for the true {', '.join(missing)}" if missing else "") if x)
        return out, al, {part: (bid, pairing) for part, bid, pairing in matches}
    if tube is not None and run_tubes:
        part, L = run_tubes[0]
        got = fit_line(L, tube["centreline"])
        if got is None:
            return {**none, "note": "a straight centreline gives no similarity from the shape alone (a turn about "
                                    "it is free): the cameras' alignment is all there is"}, None, {}
        al, across = got
        out = section("tube", al, {part: across}, tube["centreline"], {})
        out["note"] = ("the two centrelines end to end, each of the run's points across the true line; a run that "
                       "models part of the length shows the rest as error; the radius is not in the fit"
                       + (f"; only {part} of {len(run_tubes)} tubes is fitted" if len(run_tubes) > 1 else ""))
        return out, al, {}
    if spheres and run_spheres:
        got = fit_points(np.array([c for _, c in run_spheres]), np.array([t["centre"] for t in spheres]))
        if got is None:
            return {**none, "note": f"{min(len(run_spheres), len(spheres))} sphere centre(s) to pair: a similarity "
                                    "from the shape alone needs 3 that are not on one line (and few enough to try "
                                    "every pairing): the cameras' alignment is all there is"}, None, {}
        al, ts, rs = got
        errors, per = {}, {}
        for r, t in zip(rs, ts):
            part, c = run_spheres[r]
            errors[part] = np.array([float(np.linalg.norm(al.point(c) - spheres[t]["centre"]))])
            per[part] = {"trueSphere": spheres[t]["id"]}
        extent = np.concatenate([np.stack([t["centre"] - t["radius"], t["centre"] + t["radius"]]) for t in spheres])
        out = section("spheres", al, errors, extent, per)
        out["note"] = "the centres only: the radii are not in the fit"
        return out, al, {}
    return {**none, "note": "the result holds no part of a kind the truth has: no shape to fit"}, None, {}


def pair_sizes(V: np.ndarray, pairing: np.ndarray, sizes: np.ndarray) -> tuple[tuple[int, ...], list[float], str]:
    """Each of a box's three sizes with one true axis, one to one: ``(true axis of each size, the run's own edge
    along each true axis, how it was paired)``.

    The run's corners (``pairing``: the true corner of each) say how long its own box is along each true axis. A
    size goes with the edge of that box that has its length; the contract's order (size i along the axis bit i of
    the corner numbers runs on) is kept where it fits as well."""
    inv = np.argsort(pairing)
    own = [float(np.mean([np.linalg.norm(V[inv[j]] - V[inv[j | 1 << a]]) for j in range(8) if not j >> a & 1]))
           for a in range(3)]
    bits = [int(pairing[1 << i]) ^ int(pairing[0]) for i in range(3)]
    stated = tuple(b.bit_length() - 1 for b in bits) if sorted(bits) == [1, 2, 4] else None
    perms = ([stated] if stated else []) + [p for p in itertools.permutations(range(3)) if p != stated]

    def cost(p) -> float:
        return float(sum(abs(float(sizes[i]) - own[p[i]]) for i in range(3)))
    best = perms[0]
    for p in perms[1:]:
        if cost(p) < cost(best) - 1e-9 * max(own):
            best = p
    return best, own, "the corner numbers" if best == stated else "the length of the box's own edges"


def scale_verdict(res: dict, scene: dict, al: _Align, fit: _Align | None) -> dict:
    """The scale, judged apart from the shape: what the handoff held, what the result says, whether they agree
    (``flag`` says how they do not), and the run's unit against the metre (the shape's fit, else the cameras')."""
    spec = scene["spec"]
    held = [name for name, key in (("tape", "tape"), ("figure", "scaleFigure")) if spec.get(key)]
    says = res["scale"]["reference"]
    metres = says != NO_SCALE
    s, source = (fit.s, "shapeFit") if fit is not None else (al.s, "cameras")
    the = " and ".join(f"the {h}" for h in held)
    flag = None
    if metres and not held:
        flag = (f"the result names the {says} as its scale, and the handoff held no scale: its lengths are in a unit "
                "nothing measured, called metres")
    elif metres and says not in held:
        flag = f"the result names the {says} as its scale, and the handoff held {the}, no {says}"
    elif not metres and held:
        flag = f"the result says the handoff held no scale, and it held {the}"
    words = (f"one metre of the run is {s:.4f} m: its lengths are {100 * (1 / s - 1):+.2f} % off" if metres else
             f"the result claims no metres: one unit of the run is {s:.4f} m, a fact and not an error")
    return {"handoffHeld": held, "resultSays": says, "agree": flag is None, "flag": flag, "claimsMetres": metres,
            "runUnitM": s, "runUnitFrom": source, "scaleError": (1.0 / s - 1.0) if metres else None,
            "words": words}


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


def score_boxes(parts: dict, scene: dict, al: _Align, fit: _Align | None = None, fitted: dict | None = None, *,
                metres: bool = True) -> tuple[dict, list[dict]]:
    """``fit`` and ``fitted``: the shape's own fit and each part's ``(true block, pairing)`` under it
    (``shape_fit``); without them the cameras' alignment pairs the sizes. ``metres`` False (a result that claims
    no metres): a size's error and its error over sigma are taken at the fit's scale."""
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
            if fit is not None and part in (fitted or {}):
                (block, pairing), scale, source = fitted[part], fit.s, "shapeFit"
            else:
                order = own_order(P)
                pairing = np.empty(8, int)
                pairing[order] = BOX_NUMBERINGS[_number_box(P[order], Q)]
                block, scale, source = bid, al.s, "cameras"
            lo, hi = true[block].min(0), true[block].max(0)
            axes, own, how = pair_sizes(V, pairing, sv)
            sizes = []
            for i in range(3):
                ax = axes[i]
                tsize = float(hi[ax] - lo[ax])
                scaled = scale * float(sv[i]) - tsize
                it = (whitened(f"{part} size {i}", sv[i] - tsize, [[sc[i, i]]]) if metres else
                      whitened(f"{part} size {i}", scaled, [[scale ** 2 * sc[i, i]]]))
                items.append(it)
                sizes.append({"axis": i, "trueAxis": "xyz"[ax], "givenM": float(sv[i]), "trueM": tsize,
                              "errorM": float(sv[i] - tsize) if metres else scaled, "sigmaM": it["sigma"][0],
                              "errOverSigma": it["errOverSigma"], "givenScaledM": scale * float(sv[i]),
                              "errorScaledM": scaled, "ownEdge": own[ax]})
            rec["sizes"] = sizes
            rec["sizesAgainst"] = {"trueBlock": block, "scale": scale, "scaleFrom": source, "pairedBy": how}
            rec["sizesNote"] = (
                ("givenM and errorM in the run's own metres: the scale's error shows there. " if metres else
                 "the result claims no metres: givenM is in the run's unit, errorM and its sigma at the fit's scale. ")
                + "givenScaledM and errorScaledM at the scale of " + ("the shape's own fit" if source == "shapeFit"
                                                                      else "the cameras' alignment")
                + "; the three sizes are paired with the true axes one to one (ownEdge: the run's own box along "
                  "that axis, from its corners, in its unit)")
        out[part] = rec
    return out, items


def score_spheres(parts: dict, scene: dict, al: _Align, unit: float = 1.0) -> tuple[dict, list[dict]]:
    """``unit``: metres per unit of the run's own lengths (radius, crown, distance between centres): 1 for a result
    in metres, the fit's scale for one that claims none."""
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
        it_r = whitened(f"{part} radius", unit * r - tr["radius"], [[unit ** 2 * vr]])
        crown, tcrown = unit * (c[2] + r), float(tr["centre"][2] + tr["radius"])
        it_k = whitened(f"{part} crown", crown - tcrown, [[unit ** 2 * (Cc[2, 2] + vr)]])
        f = (c[2] + r) / (2 * r)
        J = np.array([1 / (2 * r), -c[2] / (2 * r * r)])
        it_f = whitened(f"{part} share above ground", f - tr["visibleFraction"],
                        [[float(J @ np.diag([Cc[2, 2], vr]) @ J)]], unit="")
        items += [it_c, it_r, it_k, it_f]
        given.append((part, c, Cc, tr))
        out[part] = {"trueSphere": tr["id"], "centreErrorM": float(np.linalg.norm(tc - tr["centre"])),
                     "centre": it_c, "radius": it_r, "crown": it_k, "shareAboveGround": it_f,
                     "note": ("radius, crown and share in the run's own metres, from its z = 0" if unit == 1.0 else
                              f"the result claims no metres: radius and crown at {unit:.6g} m per unit of the run, "
                              "from its z = 0") + "; crown and share take the centre and radius as independent "
                             "(the contract carries no covariance between them)"}
    between = []
    for i in range(len(given)):
        for j in range(i + 1, len(given)):
            (pa, ca, Ca, ta), (pb, cb, Cb, tb) = given[i], given[j]
            d = float(np.linalg.norm(ca - cb))
            u = (ca - cb) / max(d, 1e-12)
            it = whitened(f"{pa} to {pb}", unit * d - float(np.linalg.norm(ta["centre"] - tb["centre"])),
                          [[unit ** 2 * float(u @ (Ca + Cb) @ u)]])
            items.append(it)
            between.append({**it, "givenM": unit * d})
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

# v2 charges unmatched boxes eight scene-span errors. Unversioned scores
# predate that penalty and cannot establish a v2 baseline.
METRIC_VERSION = 2


def score(truth_dir: Path, result: Path, ifc: Path | None = None, *, traces: Path | None = None,
          spacing: float = 0.25, without_tape: bool = False) -> dict:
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
    fit_doc, fit, fitted = shape_fit(parts, scene)
    if fit is not None:
        fit_doc["cameras"] = cameras_after(fit, _camera_pairs(res, truth)[0])
    handoff = scene
    if without_tape:
        handoff = {**scene, "spec": {**scene["spec"], "tape": None}}
    verdict = scale_verdict(res, handoff, al, fit)
    if without_tape:
        verdict["tapeWithheld"] = True
    metres = verdict["claimsMetres"]
    shape: dict[str, Any] = {}
    for name, (got, its) in (("boxes", score_boxes(parts, scene, al, fit, fitted, metres=metres)),
                             ("spheres", score_spheres(parts, scene, al, 1.0 if metres else verdict["runUnitM"])),
                             ("figure", score_figure(parts, scene, al))):
        if got:
            shape[name] = got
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
        "metricVersion": METRIC_VERSION,
        "level": res["level"], "result": str(Path(result).resolve()), "truth": str(truth["dir"]),
        "truthSeed": scene.get("seed"), "frame": res["frame"],
        "alignment": {"scale": al.s, "scaleErrorOfTheRun": 1.0 / al.s - 1.0, "cameras": cams["matched"],
                      "note": "from the cameras alone" + ("" if metres else "; the result claims no metres, so "
                                                          "scaleErrorOfTheRun is its unit, not an error")},
        "shapeFit": fit_doc, "scaleVerdict": verdict,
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
