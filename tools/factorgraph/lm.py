"""Batch Levenberg-Marquardt over a factor graph, in NumPy and SciPy alone (pip installs it everywhere; GTSAM has
no Windows wheel). It solves what GTSAM solved for us, the same way, so the answers match
(``lite_step/tests/test_tools_factorgraph.py`` ``AgainstGtsam`` solves the same graphs with both):

- a camera pose is perturbed on the right, as GTSAM's Pose3: ``R' = R Exp(w)``, ``t' = t + R v``, tangent
  ``[w, v]`` in the camera's frame (the same to first order as GTSAM's Expmap retraction, so the same optimum and
  the same covariance); a point or a vector adds;
- each factor's error is whitened by its sigma; a Huber factor is reweighted by its whitened norm (GTSAM's
  ``Robust`` noise model: weight 1 inside ``k`` sigmas, ``k / |e|`` outside) and costs its Huber loss;
- the step solves ``(H + lambda I) dx = -g``; lambda starts at 1e-5, divides by 10 on a step that lowers the cost,
  multiplies by 10 on one that does not, and the solve gives up past 1e5 (GTSAM's defaults);
- it stops when a step lowers the cost by less than 1e-10 relative or 1e-12 absolute;
- one that gives up at a kink after its cost had settled (``KINK_SETTLED``) is at its minimum, and converged;
- the marginal covariance is the inverse of the information ``J^T W J`` at the solution; a singular one (the
  gauge is free) raises ``Singular``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

LAMBDA_INITIAL, LAMBDA_FACTOR, LAMBDA_UPPER = 1e-5, 10.0, 1e5
#: a solve that stops at a kink (no step lowers the error, the damping at its limit) after its error had settled to
#: this share per step is at its minimum: converged. One that stops on its first step, or while still falling, is not
KINK_SETTLED = 1e-6
#: With ``marquardt``, a variable's damping is at least this share of the best-measured variable's: one the evidence
#: says nothing about at the current point (a camera's height inside a region's height band, where the region's error
#: is flat) is then still damped, instead of taking an unbounded step that no damping can bring back.
MARQUARDT_FLOOR = 1e-6
DENSE_MAX = 3000  # unknowns up to which the normal equations are solved dense


class Singular(RuntimeError):
    """The information matrix is singular: some direction is free (the gauge is not fixed)."""


def skew(w) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def so3_exp(w) -> np.ndarray:
    w = np.asarray(w, float)
    th = float(np.linalg.norm(w))
    W = skew(w)
    if th < 1e-10:
        return np.eye(3) + W + 0.5 * W @ W
    return np.eye(3) + np.sin(th) / th * W + (1 - np.cos(th)) / th ** 2 * W @ W


def so3_log(R) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = float(np.arccos(c))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-8:
        return 0.5 * v
    if np.pi - th < 1e-6:  # near pi: from the symmetric part
        B = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(B)))
        a = B[:, i] / np.sqrt(B[i, i])
        return th * a / np.linalg.norm(a)
    return th / (2 * np.sin(th)) * v


def pose_log(R, t) -> np.ndarray:
    """SE(3) log as GTSAM's Pose3::Logmap: ``[w, V(w)^-1 t]``."""
    w = so3_log(R)
    th = float(np.linalg.norm(w))
    W = skew(w)
    if th < 1e-3:  # the closed form cancels: its series
        k = 1.0 / 12.0 + th * th / 720.0
    else:
        k = (1 - th * np.sin(th) / (2 * (1 - np.cos(th)))) / th ** 2
    Vinv = np.eye(3) - 0.5 * W + k * W @ W
    return np.concatenate([w, Vinv @ np.asarray(t, float)])


def retract(kind: str, value, d: np.ndarray):
    if kind == "pose":
        R, t = value
        return (R @ so3_exp(d[:3]), t + R @ d[3:])
    return value + d


def dim(kind: str, value) -> int:
    return 6 if kind == "pose" else len(value)


@dataclass
class Factor:
    vars: list[int]
    #: values (one per var) -> (error, [Jacobian per var] or None when asked without)
    fn: Callable
    #: one sigma for every row, or one per row
    sigma: float | np.ndarray
    huber_k: float | None = None
    #: a block factor: each row's group (ints, one per row). The Huber weight is then per group (the norm of the
    #: group's whitened rows), not over the whole factor, so one bad row neither down-weights the block nor hides
    #: in it. None: the whole factor is one group (a pixel's two rows, a point's three).
    groups: np.ndarray | None = None


@dataclass
class Result:
    values: list
    cost0: float
    cost: float
    iterations: int
    converged: bool
    message: str


def _whitened(f: Factor, vals, with_jac: bool):
    r, Js = f.fn([vals[i] for i in f.vars], with_jac)
    r = np.atleast_1d(np.asarray(r, float)) / f.sigma
    if f.groups is not None:
        return _whitened_groups(f, r, Js, with_jac)
    e = float(np.linalg.norm(r))
    if f.huber_k is not None and e > f.huber_k:
        loss, sw = f.huber_k * e - 0.5 * f.huber_k ** 2, np.sqrt(f.huber_k / e)
    else:
        loss, sw = 0.5 * e * e, 1.0
    if with_jac:
        sig = f.sigma if np.isscalar(f.sigma) else np.asarray(f.sigma, float)[:, None]    # a sigma per row
        Js = [np.atleast_2d(np.asarray(J, float)) / sig * sw for J in Js]
    return r * sw, Js, loss


def group_norms(groups: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(each group's norm of its whitened rows, each row's group as an index into those norms)."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    return np.sqrt(np.bincount(inv, weights=r * r)), inv


def _whitened_groups(f: Factor, r: np.ndarray, Js, with_jac: bool):
    """A block factor's rows, each group reweighted by its own Huber weight."""
    e, inv = group_norms(f.groups, r)
    if len(inv) != len(r):
        raise ValueError(f"a block factor has {len(r)} rows and {len(inv)} group labels")
    if f.huber_k is not None:
        out = e > f.huber_k
        loss = float(np.where(out, f.huber_k * e - 0.5 * f.huber_k ** 2, 0.5 * e * e).sum())
        sw = np.where(out, np.sqrt(f.huber_k / np.maximum(e, 1e-300)), 1.0)[inv]
    else:
        loss, sw = float(0.5 * (e * e).sum()), np.ones(len(r))
    if with_jac:
        sig = np.broadcast_to(np.asarray(f.sigma, float), r.shape)
        Js = [np.atleast_2d(np.asarray(J, float)) * (sw / sig)[:, None] for J in Js]
    return r * sw, Js, loss


def cost(factors: list[Factor], vals) -> float:
    return float(sum(_whitened(f, vals, False)[2] for f in factors))


def linearize(kinds, vals, factors):
    """The whitened, reweighted Jacobian (sparse) and error at ``vals``, and each var's column offset."""
    offs = np.cumsum([0] + [dim(k, v) for k, v in zip(kinds, vals)])
    rows, cols, data, b, row = [], [], [], [], 0
    for f in factors:
        r, Js, _ = _whitened(f, vals, True)
        m = len(r)
        for i, J in zip(f.vars, Js):
            if J.shape != (m, offs[i + 1] - offs[i]):
                raise ValueError(f"a factor's Jacobian is {J.shape}, it must be {(m, offs[i + 1] - offs[i])}")
            rr, cc = np.nonzero(np.ones_like(J, bool))
            rows.append(rr + row)
            cols.append(cc + offs[i])
            data.append(J.ravel())
        b.append(r)
        row += m
    J = sp.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(row, offs[-1]))
    return J, np.concatenate(b), offs


def _solve_spd(H, g):
    if H.shape[0] <= DENSE_MAX:
        return sla.cho_solve(sla.cho_factor(H.toarray(), lower=True, check_finite=False), g, check_finite=False)
    return spla.splu(H.tocsc()).solve(g)


def optimize(kinds: list[str], values: list, factors: list[Factor], *, max_iterations: int = 100,
             rel_tol: float = 1e-10, abs_tol: float = 1e-12, marquardt: bool = False) -> Result:
    """Levenberg-Marquardt. The damping is lambda times the identity, or with ``marquardt`` lambda times the
    information's own diagonal: then it scales with each variable, so a variable measured by thousands of
    pixels (a camera's rotation, ~1e10 per rad^2) is damped as much as a weakly measured one. Needed where the
    error is not smooth (an outline matched to the nearest model segment): undamped steps there overshoot, and
    lambda * identity never grows large enough to matter."""
    vals = list(values)
    c0 = c = cost(factors, vals)
    lam, it, gave_up, last = LAMBDA_INITIAL, 0, False, np.inf
    while it < max_iterations:
        J, r, offs = linearize(kinds, vals, factors)
        H, g = (J.T @ J).tocsr(), J.T @ r
        if marquardt:
            d = H.diagonal()
            D = sp.diags(np.maximum(d, max(MARQUARDT_FLOOR * float(d.max(initial=0.0)), 1e-12)), format="csr")
        else:
            D = sp.identity(H.shape[0], format="csr")
        while True:
            try:
                dx = -_solve_spd(H + lam * D, g)
                trial = [retract(k, v, dx[offs[i]:offs[i + 1]]) for i, (k, v) in enumerate(zip(kinds, vals))]
                ct = cost(factors, trial)
            except (np.linalg.LinAlgError, RuntimeError, ValueError):
                ct = np.inf
            if ct <= c:
                lam /= LAMBDA_FACTOR
                break
            lam *= LAMBDA_FACTOR
            if lam >= LAMBDA_UPPER:
                gave_up = True
                break
        if gave_up:
            break
        vals, prev, c = trial, c, ct
        it += 1
        last = (prev - c) / prev if prev > 0 else 0.0
        if prev - c < abs_tol or (prev > 0 and (prev - c) / prev < rel_tol):
            break
    settled = gave_up and it > 0 and last < KINK_SETTLED
    return Result(values=vals, cost0=c0, cost=c, iterations=it,
                  converged=it < max_iterations and (not gave_up or settled),
                  message=f"error {c0:.6g} -> {c:.6g} in {it} iterations"
                          + ("; stopped at a kink with the error settled: its minimum" if settled else
                             "; stopped: no step lowers the error, the damping is at its limit (at a kink of an "
                             "error that is not smooth this is the minimum; look at the residuals)" if gave_up else ""))


def information(kinds, vals, factors):
    J, _, offs = linearize(kinds, vals, factors)
    return (J.T @ J).tocsr(), offs


def covariance(H) -> np.ndarray:
    """The inverse of the information, or ``Singular`` when a direction is free (a Cholesky pivot below 1e-10
    after scaling the diagonal to one)."""
    Hd = H.toarray() if sp.issparse(H) else np.asarray(H)
    d = np.diag(Hd)
    if (d <= 0).any():
        raise Singular("a variable has no information at all")
    s = 1.0 / np.sqrt(d)
    Hs = Hd * s[:, None] * s[None, :]
    try:
        L = np.linalg.cholesky(Hs)
    except np.linalg.LinAlgError as e:
        raise Singular(str(e)) from e
    if float(np.min(np.diag(L))) ** 2 < 1e-10:
        raise Singular(f"smallest pivot {float(np.min(np.diag(L))) ** 2:.3g}")
    Linv = sla.solve_triangular(L, np.eye(len(d)), lower=True, check_finite=False)
    return (Linv.T @ Linv) * s[:, None] * s[None, :]
