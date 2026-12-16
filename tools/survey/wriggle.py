"""Wriggle a tube until its own outline lies on the traced edges in every photo: the fit of a curved body.

The unknowns are the tube's control points and radii (``tools.survey.tube``) and, when asked, the cameras' poses.
The measurements are the snapped trace points of the calibrated kinds (``tools.survey.trace``: ``inGraph``), one
factor each, frozen for the whole run (so costs compare across every change of the model):

    residual = ((found - q) . n - bias_kind) / sigma_kind     (Huber, k = 1.345)

``q`` is where the measured point's normal line meets the model's own outline in that photo (the visible rim, or
the visible ground contact for a ``contact`` stretch), ``n`` the model outline's outward normal there: + means the
photo's edge lies outside the model. A point is matched only to its own part's span of the tube (``spans``: which
part of the length each traced owner is), so where two parts meet in a photo, each part's edge is compared with
that part (after the L5 factor test: a one-number-per-direction factor pulled a part's end toward its
neighbour's edge). The spans stretch with the tube (``Problem.span_length``): fixed in the seed's metres they
went stale as the fit lengthened the body, and L5 seed 4's truth, 214 m against the seed's 185, matched 49% of
its points on them and 86% on spans stretched to its own length. A shape error therefore stays in the residual: the sigma is the snap's, measured, never
chosen to make the fit look consistent.

Priors, all stated: the control points' second differences (``SMOOTH_M``), their spacing kept even (``SPACING_M``:
a control point can slide along the curve without changing it, which would leave a direction free), the radii's
second differences (``RADIUS_SMOOTH_M``) and, with ``refine_cameras``, each camera's pose prior (its solved pose,
its sigma). Jacobians are numerical over the shape (forward differences) and over each pose.

**The cameras are held** by default (``refine_cameras`` False). A smooth body's outline cannot place a camera: at
200 m a camera moved 2 m sideways shifts the outline almost as one turned 0.6 deg does, and fitting the cameras
with the shape moved them further off (L5 factor test, 2026-12-12: with the true shape held, a camera fitted to
the outline alone ended up to 3.4 m off). The cameras come from the camera step (markers, the figure, the ground).
The shape fit is then as good as they are (L5 seed 4, one solve, 2026-12-16): 0.19 m median with the true cameras,
0.64 m with cameras 0.2 deg / 1 m off, 0.84 m at 0.3 deg / 1.5 m (``tools/factortest/README.md``, L6). It once
"could not move at all" at 0.3 deg: that was the seed, not the fit. Contacts lifted at a grazing angle put the
hull's box hundreds of metres out; ``hull.contacts`` now leaves out the ones its camera cannot place. A photo whose chi-squared per point stays far above the others' is
flagged (``suspectCamera``, more than ``SUSPECT_RATIO`` times the photos' median): send its camera back to the
camera step; do not bend the shape to it.

**The stop rule** (``wriggle``): one LM solve per model; then the model is changed where the residual says it is
worst (a control point inserted in the stretch of the length with the most cost per metre, or the radius knots
doubled). A change is kept when the measurement chi-squared falls by more than ``2 x`` the parameters it added
(Akaike: any added freedom lowers the cost by about one per parameter by chance alone). A change that lowers its
own part's cost but not the total is kept on trial for ``TRIAL_ROUNDS`` rounds, and dropped if the total never
recovers. The run stops after ``PATIENCE`` rounds with no kept change, or at ``max_rounds`` / ``budget_s``, and
says which. "The shape cannot express it" is never a reason to stop: it is what the next round changes. Every
round is logged (``rounds``: per part cost, per photo RMS, parameters, accepted or not, and why).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from tools.factorgraph import lm

from .tube import Tube

SMOOTH_M = 4.0
SPACING_M = 2.0
RADIUS_SMOOTH_M = 0.5
HUBER_K = 1.345
MATCH_PX = 40.0
FD_M = 1e-3
TRIAL_ROUNDS = 2
PATIENCE = 2
SUSPECT_RATIO = 3.0       # a photo's chi-squared per point over the photos' median: its camera is suspect


@dataclass
class Photo:
    id: str
    K: np.ndarray
    R: np.ndarray            # world to camera (OpenCV)
    C: np.ndarray
    size: tuple[int, int]
    found: np.ndarray        # (M, 2) measured edge pixels
    kind: np.ndarray         # (M,) str
    owner: np.ndarray        # (M,) str
    sigma: np.ndarray        # (M,) px
    bias: np.ndarray         # (M,) px, + outward
    sigma_rot_deg: float = 0.2
    sigma_pos_m: float = 1.0


@dataclass
class Problem:
    photos: list[Photo]
    spans: dict[str, list[float]]
    #: the tube length (m) the spans were measured on (the seed's); a span stretches with the tube, so a part keeps
    #: its share of the length when the fit lengthens or shortens it. None: the first solved tube's.
    span_length: float | None = None
    caps: tuple[str, str] = ("round", "round")
    refine_cameras: bool = False
    step: float = 1.0
    _cache: dict = field(default_factory=dict, repr=False)

    def measurement_count(self) -> int:
        return int(sum(len(p.found) for p in self.photos))


def photos_from(cams: dict, snapped: list[dict], cal: dict | None = None, *, sigma_rot_deg: float = 0.2,
                sigma_pos_m: float = 1.0) -> list[Photo]:
    """The frozen measurement set: every ``inGraph`` point of every snapped trace, with its kind's sigma and bias
    (a point a person's line measures: the person's sigma, ``person.person_sigma`` over all the traces, no bias; a
    point an agent's line measures: the agent's sigma the trace gave it, no bias)."""
    from .person import person_sigma
    ps = person_sigma(snapped)["sigmaPx"]
    out = []
    for sn in snapped:
        kinds_cal = (cal or {}).get("kinds") or sn.get("calibration", {})
        rows = [r for r in sn["points"] if r.get("inGraph")]
        K, R, C = cams[sn["photo"]]
        out.append(Photo(sn["photo"], np.asarray(K, float), np.asarray(R, float), np.asarray(C, float),
                         tuple(sn["size"]),
                         np.asarray([r["found"] for r in rows], float).reshape(-1, 2),
                         np.asarray([r["kind"] for r in rows], dtype=object),
                         np.asarray([r["owner"] for r in rows], dtype=object),
                         np.asarray([ps if r.get("measuredBy") == "person"
                                     else r["sigmaPx"] if r.get("measuredBy") == "agent"
                                     else kinds_cal[r["kind"]]["sigmaPx"] for r in rows], float),
                         np.asarray([0.0 if r.get("measuredBy") in ("person", "agent")
                                     else kinds_cal[r["kind"]].get("biasPx", 0.0) for r in rows], float),
                         sigma_rot_deg, sigma_pos_m))
    return out


def _branches(sil: dict, contact: bool, step: float) -> list[np.ndarray]:
    """Index runs of visible outline points, in order along each branch (a rim side, a cap, a contact side)."""
    runs = []
    sel = (sil["contact"] == contact) & sil["visible"]
    for br in np.unique(sil["branch"][sel]):
        idx = np.nonzero(sel & (sil["branch"] == br))[0]
        if br not in (2, 3):
            idx = idx[np.argsort(sil["s"][idx])]
        cur = [idx[0]] if len(idx) else []
        for a, b in zip(idx[:-1], idx[1:]):
            far = np.linalg.norm(sil["px"][b] - sil["px"][a]) > 25.0 or (br not in (2, 3) and sil["s"][b] - sil["s"][a] > 2.5 * step)
            if far:
                if len(cur) >= 2:
                    runs.append(np.asarray(cur))
                cur = []
            cur.append(b)
        if len(cur) >= 2:
            runs.append(np.asarray(cur))
    return runs


def residuals(tube: Tube, photo: Photo, spans: dict, R=None, C=None, depth: bool = False,
              span_length: float | None = None):
    """Per measured point: the signed distance (px, + the photo's edge outside the model) along the model's normal
    from its own outline to the found pixel, and whether a match was found (else the point's residual is
    ``MATCH_PX``, the Huber loss keeps it bounded). With ``depth``, also the model outline's depth (m along the
    camera's axis) where each point matched (NaN where none): where a found pixel's ray meets the model.
    ``span_length``: the length the spans were measured on; each span is stretched by this tube's length over it."""
    R = photo.R if R is None else R
    C = photo.C if C is None else C
    sil = tube.silhouette(photo.K, R, C, image_size=photo.size)
    L = tube.length()
    s_of = np.where(sil["s"] < 0, 0.0, np.where(sil["s"] > L, L, sil["s"]))
    out = np.full(len(photo.found), MATCH_PX)
    hit = np.zeros(len(photo.found), bool)
    dep = np.full(len(photo.found), np.nan)
    for contact in (False, True):
        runs = _branches(sil, contact, tube.step)
        if not runs:
            continue
        A = np.vstack([sil["px"][r[:-1]] for r in runs])
        B = np.vstack([sil["px"][r[1:]] for r in runs])
        NA = np.vstack([sil["normal"][r[:-1]] for r in runs])
        SA = np.concatenate([s_of[r[:-1]] for r in runs])
        DA = np.concatenate([sil["depth"][r[:-1]] for r in runs])
        mine = np.nonzero((photo.kind == "contact") == contact)[0]
        for owner in np.unique(photo.owner[mine]):
            pts = mine[photo.owner[mine] == owner]
            lo, hi = spans.get(owner, (0.0, L))
            if span_length and owner in spans:
                lo, hi = lo * L / span_length, hi * L / span_length
            seg = (SA >= lo) & (SA <= hi)
            if not seg.any():
                continue
            a, b, n = A[seg], B[seg], NA[seg]
            E = b - a
            F = photo.found[pts]
            # f + t n_seg meets a + u E, with the segment's own (the model's) normal; all points x segments at once
            det = n[None, :, 0] * (-E[None, :, 1]) + n[None, :, 1] * E[None, :, 0]
            ok = np.abs(det) > 1e-9
            rx = a[None, :, 0] - F[:, None, 0]
            ry = a[None, :, 1] - F[:, None, 1]
            dd = np.where(ok, det, 1.0)
            t = (rx * (-E[None, :, 1]) + ry * E[None, :, 0]) / dd
            u = (n[None, :, 0] * ry - n[None, :, 1] * rx) / dd
            good = ok & (u >= -0.05) & (u <= 1.05) & (np.abs(t) < MATCH_PX)
            tt = np.where(good, np.abs(t), np.inf)
            j = np.argmin(tt, axis=1)
            got = np.isfinite(tt[np.arange(len(pts)), j])
            out[pts[got]] = -t[np.arange(len(pts)), j][got]      # f = q - t n  ->  (f - q) . n = -t
            hit[pts[got]] = True
            dep[pts[got]] = DA[seg][j][got]
    if depth:
        return out - photo.bias * hit, hit, dep
    return out - photo.bias * hit, hit


def _shape_priors(n_ctrl: int, n_rad: int):
    def smooth(vals, with_jac):
        v = vals[0]
        P = v[: 3 * n_ctrl].reshape(-1, 3)
        r = v[3 * n_ctrl:]
        res = [((P[:-2] - 2 * P[1:-1] + P[2:]) / SMOOTH_M).ravel()]
        d = np.linalg.norm(np.diff(P, axis=0), axis=1)
        res.append((d[1:] - d[:-1]) / SPACING_M)
        res.append((r[:-2] - 2 * r[1:-1] + r[2:]) / RADIUS_SMOOTH_M if n_rad > 2 else np.zeros(0))
        e = np.concatenate(res)
        if not with_jac:
            return e, None
        J = np.zeros((len(e), len(v)))
        for k in range(len(v)):
            dv = v.copy()
            dv[k] += FD_M
            e2, _ = smooth([dv], False)
            J[:, k] = (e2 - e) / FD_M
        return e, [J]
    return smooth


class _Model:
    """Each photo's residuals and Jacobians, cached per (shape, its pose); the perturbed tubes of a shape are
    built once and shared by every photo. The factors read their own rows."""

    def __init__(self, prob: Problem, template: Tube):
        self.prob, self.template = prob, template
        self.shape_key = None
        self.tubes: list[Tube] = []
        self.cache: dict[int, tuple] = {}

    def tube(self, v) -> Tube:
        t = self.template.with_vector(v)
        t.step = self.prob.step
        return t

    def _tubes(self, v, with_jac: bool):
        key = (v.tobytes(), with_jac)
        if self.shape_key != key and not (self.shape_key and self.shape_key[0] == key[0] and self.shape_key[1]):
            self.tubes = [self.tube(v)]
            if with_jac:
                for k in range(len(v)):
                    dv = v.copy()
                    dv[k] += FD_M
                    self.tubes.append(self.tube(dv))
            self.shape_key = key
            self.cache = {}
        return self.tubes

    def photo(self, i: int, v, pose, with_jac: bool):
        """(residuals, shape Jacobian or None, pose Jacobian or None) of photo ``i``."""
        p = self.prob.photos[i]
        Rwc, C = pose if pose is not None else (p.R.T, p.C)
        tubes = self._tubes(v, with_jac)
        key = (np.asarray(Rwc).tobytes() + np.asarray(C).tobytes(), with_jac)
        hit = self.cache.get(i)
        if hit is not None and (hit[0] == key or (not with_jac and hit[0][0] == key[0])):
            return hit[1]
        r0, _ = residuals(tubes[0], p, self.prob.spans, Rwc.T, C, span_length=self.prob.span_length)
        Js = Jp = None
        if with_jac:
            Js = np.zeros((len(r0), len(v)))
            for k, t in enumerate(tubes[1:]):
                Js[:, k] = (residuals(t, p, self.prob.spans, Rwc.T, C, span_length=self.prob.span_length)[0] - r0) / FD_M
            if pose is not None:
                Jp = np.zeros((len(r0), 6))
                for k in range(6):
                    d = np.zeros(6)
                    d[k] = 1e-5 if k < 3 else FD_M
                    R2, C2 = lm.retract("pose", (Rwc, C), d)
                    Jp[:, k] = (residuals(tubes[0], p, self.prob.spans, R2.T, C2, span_length=self.prob.span_length)[0] - r0) / d[k]
        self.cache[i] = (key, (r0, Js, Jp))
        return r0, Js, Jp


def _factors(prob: Problem, tube: Tube):
    model = _Model(prob, tube)
    factors = []
    for i, p in enumerate(prob.photos):
        for j in range(len(p.found)):
            def fn(vals, with_jac, i=i, j=j):
                r, Js, Jp = model.photo(i, vals[0], vals[1] if prob.refine_cameras else None, with_jac)
                e = np.array([r[j]])
                if not with_jac:
                    return e, None
                return e, ([Js[j:j + 1]] + ([Jp[j:j + 1]] if prob.refine_cameras else []))
            vars_ = [0, 1 + i] if prob.refine_cameras else [0]
            factors.append(lm.Factor(vars_, fn, float(p.sigma[j]), HUBER_K))
    n_meas = len(factors)
    factors.append(lm.Factor([0], _shape_priors(len(tube.control), len(tube.radii)), 1.0))
    if prob.refine_cameras:
        for i, p in enumerate(prob.photos):
            R0, C0 = p.R.T, p.C.copy()
            sr, sp = np.radians(p.sigma_rot_deg), p.sigma_pos_m

            def prior(vals, with_jac, R0=R0, C0=C0, sr=sr, sp=sp):
                Rwc, C = vals[0]
                e = np.concatenate([lm.so3_log(R0.T @ Rwc) / sr, R0.T @ (C - C0) / sp])
                if not with_jac:
                    return e, None
                J = np.zeros((6, 6))
                for k in range(6):
                    d = np.zeros(6)
                    d[k] = 1e-6
                    R2, C2 = lm.retract("pose", (Rwc, C), d)
                    e2 = np.concatenate([lm.so3_log(R0.T @ R2) / sr, R0.T @ (C2 - C0) / sp])
                    J[:, k] = (e2 - e) / 1e-6
                return e, [J]
            factors.append(lm.Factor([1 + i], prior, 1.0))
    return factors, n_meas, model


def solve(prob: Problem, tube: Tube, *, max_iterations: int = 30, poses=None) -> dict:
    """One LM solve of the shape (and the cameras, from ``poses`` when given: a previous solve's, else the photos'
    own; their priors stay on the photos' own). Returns the tube, the poses, the costs and the per-point
    residuals."""
    if prob.span_length is None:
        prob.span_length = tube.length()
    factors, n_meas, model = _factors(prob, tube)
    kinds = ["vector"] + (["pose"] * len(prob.photos) if prob.refine_cameras else [])
    start = poses if poses is not None else [(p.R.T, p.C) for p in prob.photos]
    values = [tube.vector()] + ([(np.array(R), np.array(C)) for R, C in start] if prob.refine_cameras else [])
    res = lm.optimize(kinds, values, factors, max_iterations=max_iterations, rel_tol=1e-6, marquardt=True)
    out_tube = model.tube(res.values[0])
    poses = res.values[1:] if prob.refine_cameras else [(p.R.T, p.C) for p in prob.photos]
    meas = [lm._whitened(f, res.values, False) for f in factors[:n_meas]]
    meas_cost = float(sum(m[2] for m in meas))
    per_photo, k = [], 0
    for i, p in enumerate(prob.photos):
        r, hit = residuals(out_tube, p, prob.spans, poses[i][0].T, poses[i][1], span_length=prob.span_length)
        per_photo.append({"photo": p.id, "residualPx": r, "matched": hit})
        k += len(p.found)
    return {"tube": out_tube, "poses": poses, "cost": res.cost, "measurementCost": meas_cost,
            "iterations": res.iterations, "converged": res.converged, "perPhoto": per_photo,
            "factors": factors, "values": res.values, "kinds": kinds}


def part_costs(prob: Problem, sol: dict) -> dict:
    """Each owner's measurement cost (Huber); each photo's RMS of matched residuals (px), its chi-squared per
    point and whether its camera is suspect (see the module's docstring)."""
    owners: dict[str, float] = {}
    photos = {}
    for p, pp in zip(prob.photos, sol["perPhoto"]):
        z = pp["residualPx"] / p.sigma
        a = np.abs(z)
        loss = np.where(a <= HUBER_K, 0.5 * a * a, HUBER_K * a - 0.5 * HUBER_K ** 2)
        for o in np.unique(p.owner):
            owners[str(o)] = owners.get(str(o), 0.0) + float(loss[p.owner == o].sum())
        m = pp["matched"]
        photos[p.id] = {"rmsPx": float(np.sqrt(np.mean(pp["residualPx"][m] ** 2))) if m.any() else None,
                        "medianAbsPx": float(np.median(np.abs(pp["residualPx"][m]))) if m.any() else None,
                        "matched": float(m.mean()) if len(m) else 0.0,
                        "chi2PerPoint": float(2 * loss.sum() / len(loss)) if len(loss) else None}
    per = [v["chi2PerPoint"] for v in photos.values() if v["chi2PerPoint"] is not None]
    mid = float(np.median(per)) if per else 0.0
    for v in photos.values():
        v["suspectCamera"] = bool(v["chi2PerPoint"] is not None and len(per) >= 3
                                  and v["chi2PerPoint"] > SUSPECT_RATIO * max(mid, 1.0))
    return {"owners": owners, "photos": photos}


def _arc_costs(prob: Problem, sol: dict, bins: int = 40) -> np.ndarray:
    """Cost per stretch of the length (``bins`` equal stretches): where the model is worst."""
    tube = sol["tube"]
    L = tube.length()
    acc = np.zeros(bins)
    for p, pp, (Rwc, C) in zip(prob.photos, sol["perPhoto"], sol["poses"]):
        sil = tube.silhouette(p.K, Rwc.T, C, image_size=p.size)
        vis = sil["visible"]
        if not vis.any():
            continue
        px, s = sil["px"][vis], np.clip(sil["s"][vis], 0, L)
        z = pp["residualPx"] / p.sigma
        for f, zz in zip(p.found, z):
            j = np.argmin(np.linalg.norm(px - f, axis=1))
            acc[min(bins - 1, int(s[j] / L * bins))] += min(zz * zz, HUBER_K * 6)
    return acc


def _insert_control(tube: Tube, at_s: float) -> Tube:
    sm = tube.sample()
    # control points' own arc positions (nearest centreline sample)
    cs = np.array([sm["s"][np.argmin(np.linalg.norm(sm["c"] - P, axis=1))] for P in tube.control])
    k = int(np.searchsorted(cs, at_s))
    k = min(max(k, 1), len(tube.control) - 1)
    mid_s = (cs[k - 1] + cs[k]) / 2
    q = np.array([np.interp(mid_s, sm["s"], sm["c"][:, i]) for i in range(3)])
    return Tube(np.insert(tube.control, k, q, axis=0), tube.radii, tube.caps, tube.step)


def _double_radii(tube: Tube) -> Tube:
    sm = tube.sample()
    n = 2 * len(tube.radii) - 1
    u = np.linspace(0, 1, n)
    return Tube(tube.control, np.interp(u * sm["length"], sm["s"], sm["r"]), tube.caps, tube.step)


def _n_params(tube: Tube) -> int:
    return tube.control.size + tube.radii.size


def wriggle(prob: Problem, tube: Tube, *, max_rounds: int = 8, budget_s: float = 1800.0,
            max_iterations: int = 30, log=print) -> dict:
    """The fit with its stop rule (see the module's docstring). Returns the best solution, every round's record
    and why it stopped."""
    t0 = time.time()
    best = solve(prob, tube, max_iterations=max_iterations)
    rounds = [_record(prob, best, 0, "first fit", True)]
    log(f"round 0: measurement chi2 {2 * best['measurementCost']:.1f}, {_n_params(best['tube'])} parameters")
    idle, trial, why = 0, None, None
    for rnd in range(1, max_rounds + 1):
        if time.time() - t0 > budget_s:
            why = f"time budget ({budget_s:.0f} s)"
            break
        base = trial["sol"] if trial else best
        arc = _arc_costs(prob, base)
        L = base["tube"].length()
        worst = (int(np.argmax(arc)) + 0.5) / len(arc) * L
        tried = []
        for name, change in (("control point at %.0f m" % worst, lambda t: _insert_control(t, worst)),
                             ("radius knots doubled", _double_radii)):
            cand_t = change(base["tube"])
            cand = solve(prob, cand_t, max_iterations=max_iterations, poses=base["poses"])
            d_chi2 = 2 * (best["measurementCost"] - cand["measurementCost"])
            d_par = _n_params(cand["tube"]) - _n_params(best["tube"])
            ok = d_chi2 > 2 * d_par
            parts_now = part_costs(prob, cand)["owners"]
            parts_best = part_costs(prob, best)["owners"]
            local = any(parts_now[o] < 0.97 * parts_best.get(o, np.inf) for o in parts_now)
            tried.append((name, cand, ok, local, d_chi2, d_par))
            if ok:
                break
        name, cand, ok, local, d_chi2, d_par = max(tried, key=lambda x: (x[2], x[4] - 2 * x[5]))
        if ok:
            best, trial, idle = cand, None, 0
            rounds.append(_record(prob, cand, rnd, f"{name}: chi2 -{d_chi2:.1f} for {d_par} parameters", True))
        elif local and (trial is None or trial["age"] < TRIAL_ROUNDS):
            trial = {"sol": cand, "age": (trial["age"] + 1) if trial else 1}
            rounds.append(_record(prob, cand, rnd, f"{name}: a part improved, the total not yet (trial)", False))
        else:
            trial = None
            idle += 1
            rounds.append(_record(prob, cand, rnd, f"{name}: no part improved enough (chi2 -{d_chi2:.1f} for {d_par})", False))
        log(f"round {rnd}: {rounds[-1]['why']}")
        if idle >= PATIENCE:
            why = f"{PATIENCE} rounds without a kept change"
            break
    else:
        why = why or f"max rounds ({max_rounds})"
    return {"solution": best, "rounds": rounds, "stopped": why, "seconds": round(time.time() - t0, 1)}


def _record(prob, sol, rnd, why, kept) -> dict:
    pc = part_costs(prob, sol)
    return {"round": rnd, "why": why, "kept": kept, "measurementChi2": round(2 * sol["measurementCost"], 2),
            "parameters": _n_params(sol["tube"]), "controlPoints": len(sol["tube"].control),
            "radiusKnots": len(sol["tube"].radii), "iterations": sol["iterations"],
            "parts": {k: round(v, 2) for k, v in pc["owners"].items()},
            "photos": {k: {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()} for k, v in pc["photos"].items()}}


def covariance(prob: Problem, sol: dict) -> np.ndarray | None:
    """The marginal covariance of the shape vector (control points then radii), or None where a direction is
    free."""
    H, offs = lm.information(sol["kinds"], sol["values"], sol["factors"])
    try:
        cov = lm.covariance(H)
    except lm.Singular:
        return None
    return cov[offs[0]:offs[1], offs[0]:offs[1]]
