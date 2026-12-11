"""The evidence factor graph: unknowns are nodes, evidence is factors (tools/factortest/README.md "A run").

GTSAM holds the graph and solves it (batch Levenberg-Marquardt with robust kernels; marginal covariances from
``gtsam.Marginals``). This module keeps the evidence as plain records, so a graph can be hashed, stored and
compared, and builds the GTSAM graph from them at every solve. A solve yields, per factor, the whitened residual,
its chi-squared value and an inlier flag (99%), and per node the marginal covariance.
Every solve is a version: a hash of the evidence set and the settings, so a past state can be reproduced and
compared.

Built so far (L0): camera pose (SE(3), the camera centre and a rotation perturbation in the tangent space), tie /
marker / control point (R^3); reprojection, control prior, gauge prior and marker size factors. Intrinsics are
known (fixed) at L0 and say so in the output.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np


NODE_TYPES = ("camera_pose", "tie_point", "marker_point", "control_point")
FACTOR_TYPES = ("reprojection", "control_prior", "gauge_prior", "marker_size")
DOF = {"camera_pose": 6, "tie_point": 3, "marker_point": 3, "control_point": 3}
CHI2_99 = {1: 6.635, 2: 9.210, 3: 11.345, 6: 16.812}
HUBER_K = 1.345  # in sigmas: 95% efficiency on Gaussian residuals


@dataclass
class Node:
    id: str
    type: str
    evidence: list[str]
    #: camera_pose: {"R": 3x3 R_project_cam, "c": centre}; points: {"p": xyz}
    value: dict

    def __post_init__(self):
        if self.type not in NODE_TYPES:
            raise ValueError(f"node {self.id}: unknown type {self.type!r}")


@dataclass
class Factor:
    id: str
    type: str
    nodes: list[str]
    #: reprojection: pixel [u, v]; control_prior: xyz; gauge_prior: {"R", "c"}; marker_size: metres
    measurement: object
    sigma: float
    source: str
    timestamp: str | None = None
    kernel: str = "none"  # "huber" or "none"
    switchable: bool = False
    enabled: bool = True
    #: camera intrinsics for a reprojection factor (fixed at L0)
    K: list | None = None

    def __post_init__(self):
        if self.type not in FACTOR_TYPES:
            raise ValueError(f"factor {self.id}: unknown type {self.type!r}")
        if not self.sigma > 0:
            raise ValueError(f"factor {self.id}: sigma must be positive")


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    factors: list[Factor] = field(default_factory=list)

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            raise ValueError(f"node {node.id} twice")
        self.nodes[node.id] = node

    def add_factor(self, f: Factor) -> None:
        missing = [n for n in f.nodes if n not in self.nodes]
        if missing:
            raise ValueError(f"factor {f.id} names unknown nodes {missing}")
        self.factors.append(f)

    def evidence_hash(self) -> str:
        """A hash of every factor as given (not of the estimates): the evidence set."""
        rows = sorted(json.dumps({"id": f.id, "type": f.type, "nodes": f.nodes, "m": _plain(f.measurement),
                                  "sigma": f.sigma, "source": f.source, "enabled": f.enabled, "K": f.K,
                                  "kernel": f.kernel},
                                 sort_keys=True) for f in self.factors)
        return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16]


def _plain(v):
    if isinstance(v, np.ndarray):
        return [round(float(x), 9) for x in v.ravel()]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, float):
        return round(v, 9)
    return v


# -- the solve (GTSAM) ----------------------------------------------------------------------------------------

def _marker_size_factor(gtsam, noise, ka, kb, length):
    """|a - b| = length between two points: a custom factor (GTSAM has no point-to-point range factor in its
    Python wrapper)."""
    def error(this, values, jacobians):
        a, b = values.atPoint3(this.keys()[0]), values.atPoint3(this.keys()[1])
        d = np.asarray(a) - np.asarray(b)
        n = float(np.linalg.norm(d))
        if jacobians is not None:
            g = (d / max(n, 1e-12)).reshape(1, 3)
            jacobians[0] = g
            jacobians[1] = -g
        return np.array([n - length])
    return gtsam.CustomFactor(noise, [ka, kb], error)


def _build(graph: Graph):
    import gtsam

    keys, initial = {}, gtsam.Values()
    for i, (nid, node) in enumerate(graph.nodes.items()):
        if node.type == "camera_pose":
            k = gtsam.symbol("x", i)
            initial.insert(k, gtsam.Pose3(gtsam.Rot3(np.asarray(node.value["R"], dtype=np.float64)),
                                          np.asarray(node.value["c"], dtype=np.float64)))
        else:
            k = gtsam.symbol("p", i)
            initial.insert(k, np.asarray(node.value["p"], dtype=np.float64))
        keys[nid] = k
    fg = gtsam.NonlinearFactorGraph()
    built = []  # (Factor, the gtsam factor) for the enabled ones, in graph order
    for f in graph.factors:
        if not f.enabled:
            continue
        noise = gtsam.noiseModel.Isotropic.Sigma(_dim(f), f.sigma)
        if f.kernel == "huber":
            noise = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(HUBER_K), noise)
        elif f.kernel != "none":
            raise ValueError(f"factor {f.id}: unknown kernel {f.kernel!r}")
        if f.type == "reprojection":
            K = f.K
            cal = gtsam.Cal3_S2(K[0][0], K[1][1], 0.0, K[0][2], K[1][2])
            g = gtsam.GenericProjectionFactorCal3_S2(np.asarray(f.measurement, dtype=np.float64), noise,
                                                     keys[f.nodes[0]], keys[f.nodes[1]], cal)
        elif f.type == "control_prior":
            g = gtsam.PriorFactorPoint3(keys[f.nodes[0]], np.asarray(f.measurement, dtype=np.float64), noise)
        elif f.type == "gauge_prior":
            m = f.measurement
            g = gtsam.PriorFactorPose3(keys[f.nodes[0]], gtsam.Pose3(gtsam.Rot3(np.asarray(m["R"], dtype=float)),
                                                                     np.asarray(m["c"], dtype=float)), noise)
        elif f.type == "marker_size":
            g = _marker_size_factor(gtsam, noise, keys[f.nodes[0]], keys[f.nodes[1]], float(f.measurement))
        else:
            raise ValueError(f.type)
        fg.add(g)
        built.append((f, g))
    return fg, initial, keys, built


def _dim(f: Factor) -> int:
    return {"reprojection": 2, "control_prior": 3, "gauge_prior": 6, "marker_size": 1}[f.type]


@dataclass
class Solution:
    version: str
    evidence_hash: str
    settings: dict
    estimates: dict           # node id -> {"R","c"} or {"p"}
    #: node id -> marginal covariance in the project frame: points 3x3; cameras 6x6 as [rotation(3), centre(3)],
    #: both perturbations expressed in the project frame. Empty when the gauge is not fixed (see settings).
    covariance: dict
    #: per factor: {"id","type","nodes","measurement","sigma","source","whitened","chi2","dof","inlier"}
    residuals: list
    cost: float
    iterations: int
    converged: bool
    message: str
    #: the joint marginal covariance of every point node (3N x 3N, in ``point_ids`` order): points that share
    #: evidence (one frame, one scale) have correlated errors, which per-node covariances do not show
    point_ids: list = field(default_factory=list)
    point_joint: np.ndarray | None = None

    def to_json(self) -> dict:
        est = {}
        for k, v in self.estimates.items():
            est[k] = {"R": np.asarray(v["R"]).tolist(), "c": np.asarray(v["c"]).tolist()} if "R" in v \
                else {"p": np.asarray(v["p"]).tolist()}
        cov = {k: np.asarray(v).tolist() for k, v in self.covariance.items()}
        return {"version": self.version, "evidenceHash": self.evidence_hash, "settings": self.settings,
                "estimates": est, "covariance": cov, "residuals": self.residuals, "cost": self.cost,
                "iterations": self.iterations, "converged": self.converged, "message": self.message}


def solve(graph: Graph, *, max_iterations: int = 100) -> Solution:
    """Batch Levenberg-Marquardt over the whole graph, the authoritative solve (spec "Solving")."""
    import gtsam

    if not any(f.enabled for f in graph.factors):
        raise ValueError("the graph has no enabled factor")
    fg, initial, keys, built = _build(graph)
    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(max_iterations)
    params.setRelativeErrorTol(1e-10)
    params.setAbsoluteErrorTol(1e-12)
    opt = gtsam.LevenbergMarquardtOptimizer(fg, initial, params)
    result = opt.optimize()
    iterations = int(opt.iterations())
    settings = {"solver": f"gtsam {getattr(gtsam, '__version__', '?')} LevenbergMarquardt",
                "kernel": "huber" if any(f.kernel == "huber" for f, _ in built) else "none", "huberK": HUBER_K,
                "maxIterations": max_iterations, "intrinsics": "fixed"}
    estimates = {}
    for nid, node in graph.nodes.items():
        if node.type == "camera_pose":
            P = result.atPose3(keys[nid])
            estimates[nid] = {"R": np.asarray(P.rotation().matrix()), "c": np.asarray(P.translation())}
        else:
            estimates[nid] = {"p": np.asarray(result.atPoint3(keys[nid]))}
    covariance = {}
    pids, point_joint = [], None
    try:
        marg = gtsam.Marginals(fg, result)
        for nid, node in graph.nodes.items():
            C = np.asarray(marg.marginalCovariance(keys[nid]))
            if node.type == "camera_pose":
                # GTSAM's Pose3 tangent is [rotation, translation] in the body (camera) frame; turn both into
                # the project frame so a camera's covariance reads like a point's.
                R = estimates[nid]["R"]
                J = np.zeros((6, 6))
                J[:3, :3] = R
                J[3:, 3:] = R
                C = J @ C @ J.T
            covariance[nid] = C
        pids = [nid for nid, node in graph.nodes.items() if node.type != "camera_pose"]
        point_joint = None
        if pids:
            kv = gtsam.KeyVector()
            for nid in pids:
                kv.append(keys[nid])
            point_joint = np.asarray(marg.jointMarginalCovariance(kv).fullMatrix())
        settings["gaugeFixed"] = True
    except RuntimeError as e:  # gtsam's IndeterminantLinearSystemException: the gauge is free
        settings["gaugeFixed"] = False
        settings["covarianceWhyNot"] = f"information matrix is singular (gauge not fixed): {e}"
    residuals = []
    by_id = {id(f): g for f, g in built}
    for f in graph.factors:
        if not f.enabled:
            residuals.append({"id": f.id, "type": f.type, "enabled": False})
            continue
        r = np.atleast_1d(np.asarray(by_id[id(f)].unwhitenedError(result), dtype=np.float64)) / f.sigma
        chi2 = float(r @ r)
        dof = len(r)
        residuals.append({"id": f.id, "type": f.type, "enabled": True, "nodes": list(f.nodes),
                          "measurement": _plain(f.measurement), "sigma": f.sigma, "source": f.source,
                          "whitened": [float(v) for v in r], "chi2": chi2, "dof": dof,
                          "inlier": chi2 <= CHI2_99[dof]})
    ev = graph.evidence_hash()
    version = hashlib.sha256((ev + json.dumps(settings, sort_keys=True)).encode()).hexdigest()[:16]
    err0, err1 = float(fg.error(initial)), float(fg.error(result))
    return Solution(version=version, evidence_hash=ev, settings=settings, estimates=estimates,
                    covariance=covariance, residuals=residuals, cost=err1, iterations=iterations,
                    # LM also stops when lambda passes its upper bound: it gave up, it did not converge
                    converged=iterations < max_iterations and float(opt.lambda_()) < params.getlambdaUpperBound(),
                    message=f"error {err0:.6g} -> {err1:.6g} in {iterations} iterations",
                    point_ids=pids if point_joint is not None else [], point_joint=point_joint)
