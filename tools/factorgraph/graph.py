"""The evidence factor graph: unknowns are nodes, evidence is factors (tools/factortest/README.md "A run").

``lm.py`` solves it (batch Levenberg-Marquardt with robust kernels, in NumPy and SciPy, as GTSAM does it: pip
installs it everywhere; ``gtsam_reference.py`` is the same solve through GTSAM, which the tests compare against).
This module keeps the evidence as plain records, so a graph can be hashed, stored and compared, and turns each
factor into an error function at every solve. A solve yields, per factor, the whitened residual,
its chi-squared value and an inlier flag (99%), and per node the marginal covariance.
Every solve is a version: a hash of the evidence set and the settings, so a past state can be reproduced and
compared.

Built so far (L0): camera pose (SE(3), the camera centre and a rotation perturbation in the tangent space), tie /
marker / control point (R^3); reprojection, control prior, gauge prior and marker size factors. Intrinsics are
known (fixed) at L0 and say so in the output.

Facts of the place and the day (L1 on): ``length`` (a tape, or a figure of known height: |a - b| = metres);
``heading`` (the compass bearing of the project's +Y, degrees), ``clock`` (seconds after the stated time) and
``geo`` (latitude, longitude in degrees) are nodes, each with its prior (``heading_prior``, ``clock_prior``,
``geo_prior``), so a wrong clock or place shows as a residual like any other evidence. ``sun_shadow`` ties a
point that casts a shadow and the point its shadow falls on to the sun's direction at that place and time
(``tools/factorgraph/sun.py``): the unit vector from the shadow to the caster minus the unit vector toward the sun
in the project frame, in radians. It fixes the heading (north) and the vertical; it does not give scale.

The types are open (``register_node_type``, ``register_factor_type``): a tool's own evidence is registered, never
patched in. A factor has a ``kind`` (``KINDS``): the covariance comes from the evidence and the gauge alone, so a
regulariser tightens nothing. A block factor's rows are weighted and gated per group. ``station`` is a surveyed
camera centre. See tools/factortest/README.md, "Evidence of your own".
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np


NODE_TYPES = ("camera_pose", "scan_pose", "tie_point", "marker_point", "control_point", "heading", "clock", "geo")
#: nodes that are poses (R, c), moved on SE(3): a camera, and a static scan (contract factor-graph 1.1 ``scan_pose``)
POSE_NODES = ("camera_pose", "scan_pose")
FACTOR_TYPES = ("reprojection", "control_prior", "gauge_prior", "marker_size", "length", "heading_prior",
                "clock_prior", "geo_prior", "sun_shadow", "focal_prior")
DOF = {"camera_pose": 6, "scan_pose": 6, "tie_point": 3, "marker_point": 3, "control_point": 3, "heading": 1, "clock": 1, "geo": 2}
#: nodes held as plain vectors (degrees or seconds), not as points
SCALAR_NODES = ("heading", "clock", "geo")


class _Chi2(dict):
    """The 99% point of chi-squared per degrees of freedom; any not listed is computed (SciPy) and kept."""

    def __missing__(self, dof):
        from scipy.stats import chi2
        self[dof] = float(chi2.ppf(0.99, dof))
        return self[dof]


CHI2_99 = _Chi2({1: 6.635, 2: 9.210, 3: 11.345, 6: 16.812})
HUBER_K = 1.345  # in sigmas: 95% efficiency on Gaussian residuals

#: What a factor is. Only ``measurement`` and ``prior`` are evidence about the scene. A ``gauge`` fixes the frame
#: (it holds no information about the scene). A ``regulariser`` is a preference of the modeller (smoothness,
#: spacing): it steers the solve, it is never counted as evidence, and a parameter it alone holds is reported as
#: not determined. ``uncalibrated``: a measurement whose sigma is assumed (no calibration against a known truth
#: exists for its type); solved and gated like one, and marked in every output.
KINDS = ("measurement", "prior", "gauge", "regulariser", "uncalibrated")
_DEFAULT_KIND = {"gauge_prior": "gauge", "heading_prior": "prior", "clock_prior": "prior", "geo_prior": "prior",
                 "focal_prior": "prior"}

#: The step a numeric derivative takes in each node type (``numeric_factor``), per number of the node: a camera
#: turns by 1e-6 rad and moves by 1e-5 m; a clock steps by 1 s (a smaller step sits at the rounding limit of the
#: day count inside ``sun.position``, and the derivative comes out zero or noise: L3 and L4 both hit it); a heading
#: or a place by 1e-5 degrees (the built-in ``sun_shadow`` factor's steps). A type with none here steps by
#: ``DEFAULT_STEP``; ``register_node_type(..., step=)`` names a new type's.
STEPS = {"camera_pose": (1e-6,) * 3 + (1e-5,) * 3, "scan_pose": (1e-6,) * 3 + (1e-5,) * 3, "clock": (1.0,), "heading": (1e-5,), "geo": (1e-5, 1e-5)}
DEFAULT_STEP = 1e-5

# -- the registry: node and factor types added by tools (a contour, a station, a map) ---------------------------
_FACTOR_REG: dict = {}


def register_node_type(name: str, dof: int, *, point: bool = False, step=None) -> None:
    """A new kind of unknown: ``dof`` numbers, held as a vector (``value["v"]``) or, with ``point``, as a place
    (``value["p"]``, three numbers, counted among the points). ``step``: the numeric derivative's step in it (one
    number, or one per number; ``STEPS``). Registering a name twice must agree."""
    global NODE_TYPES, SCALAR_NODES
    if point and dof != 3:
        raise ValueError(f"node type {name}: a point has 3 numbers")
    if step is not None:
        st = tuple(float(x) for x in np.broadcast_to(np.asarray(step, dtype=np.float64), (int(dof),)))
        if not all(x > 0 for x in st):
            raise ValueError(f"node type {name}: a step is positive")
        if name in STEPS and STEPS[name] != st:
            raise ValueError(f"node type {name} is registered already with another step")
        STEPS[name] = st
    if name in DOF:
        if DOF[name] != dof or (name in SCALAR_NODES) == point:
            raise ValueError(f"node type {name} is registered already, differently")
        return
    DOF[name] = int(dof)
    NODE_TYPES = (*NODE_TYPES, name)
    if not point:
        SCALAR_NODES = (*SCALAR_NODES, name)


def register_factor_type(name: str, build, dim, *, groups=None, default_kind: str = "measurement",
                         sigma=None, combine=None) -> None:
    """A new kind of evidence. ``build(factor)`` returns its error function ``fn(values, with_jac) -> (error,
    [Jacobian per node] or None)`` (unwhitened; see the block comment below). ``dim`` is its number of rows, or
    ``dim(factor)``. ``groups(factor)`` (optional) names each row's group for a block factor: rows of one group
    share a Huber weight and a 99% gate (a sample of a contour is one group; correlated rows are one group).
    ``sigma(factor)`` (optional): its sigma per row, for a type whose contract states fewer sigmas than rows
    (``stated_pose``: one for the rotation, one for the centre). ``combine(factors)`` (optional): of the type's
    factors that hold in a solve, those that say the same thing once (``{dropped id: the id kept for it}``):
    ``place_region``s from one source count as one (spec "Combining evidence")."""
    global FACTOR_TYPES
    if default_kind not in KINDS:
        raise ValueError(f"factor type {name}: unknown kind {default_kind!r}")
    if name in FACTOR_TYPES and name not in _FACTOR_REG:
        raise ValueError(f"factor type {name} is built in")
    _FACTOR_REG[name] = {"build": build, "dim": dim, "groups": groups, "kind": default_kind, "sigma": sigma,
                         "combine": combine}
    if name not in FACTOR_TYPES:
        FACTOR_TYPES = (*FACTOR_TYPES, name)


@dataclass
class Node:
    id: str
    type: str
    evidence: list[str]
    #: camera_pose: {"R": 3x3 R_project_cam, "c": centre}; points: {"p": xyz}; heading, clock, geo: {"v": [..]}
    value: dict

    def __post_init__(self):
        if self.type not in NODE_TYPES:
            raise ValueError(f"node {self.id}: unknown type {self.type!r}")


@dataclass
class Factor:
    id: str
    type: str
    nodes: list[str]
    #: reprojection: pixel [u, v]; control_prior: xyz; gauge_prior: {"R", "c"}; marker_size, length: metres;
    #: heading_prior: degrees; clock_prior: seconds; geo_prior: [lat, lon] degrees; sun_shadow: {"when": ISO
    #: time with offset} (nodes: heading, clock, geo, caster, shadow)
    measurement: object
    #: one sigma for every row, or a list with one per row. Fixed before the solve, from a stated source (a
    #: calibration, a data sheet): it is part of the evidence hash, so a sigma changed between solves is a new
    #: evidence set and shows as one.
    sigma: float | list
    source: str
    timestamp: str | None = None
    kernel: str = "none"  # "huber" or "none"
    switchable: bool = False
    enabled: bool = True
    #: camera intrinsics for a reprojection factor (fixed at L0)
    K: list | None = None
    #: see ``KINDS``; None: the type's default
    kind: str | None = None
    #: the evidence this factor was made from (ids of sources or of other factors): a trace, a detection, a file
    derived_from: list = field(default_factory=list)
    #: the frame its measurement is in, when not the project's ("geo", "source:<id>")
    frame: str | None = None
    #: its camera model (factor-graph 1.1): ``{"calibration": node id, "imageGeometry": node id}``; its ``K`` is
    #: then derived from those (``document``), never typed
    camera: dict | None = None
    #: the hypothesis it holds under (factor-graph 1.1): ``{choice node id: value id}``; None: every hypothesis
    when: dict | None = None

    def __post_init__(self):
        if self.type not in FACTOR_TYPES:
            raise ValueError(f"factor {self.id}: unknown type {self.type!r}")
        if not np.all(np.asarray(self.sigma, dtype=np.float64) > 0):
            raise ValueError(f"factor {self.id}: sigma must be positive")
        if self.kind is None:
            self.kind = _DEFAULT_KIND.get(self.type) or (_FACTOR_REG.get(self.type) or {}).get("kind") or "measurement"
        if self.kind not in KINDS:
            raise ValueError(f"factor {self.id}: unknown kind {self.kind!r}")


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    factors: list[Factor] = field(default_factory=list)
    #: camera models (factor-graph 1.1 ``camera_calibration`` / ``image_geometry`` nodes), id -> (type, evidence,
    #: value). Fixed in a solve for now, so they are not unknowns; the factors naming them carry the derived K.
    camera_models: dict = field(default_factory=dict)
    #: the pixel convention of every pixel and K: ``corner`` (1.1), or ``opencv`` for a graph read from a 1.0
    #: document (its K and pixels count centres from (0, 0) alike; it is written back as 1.0, never relabelled)
    pixels: str = "corner"
    #: the discrete choices (factor-graph 1.1 ``choice`` nodes), id -> (evidence, value): not unknowns of the
    #: continuous solve; a solve is under one assignment of them (``solve(..., assignment=)``)
    choices: dict = field(default_factory=dict)
    #: calibrations whose focal length is free even without a ``focal_prior`` naming them
    free_focal: set = field(default_factory=set)
    #: where a solve starts a free focal length (calibration id -> px), when not at its stated one; a start, not
    #: evidence (not in the hash)
    focal_start: dict = field(default_factory=dict)
    #: stage 3's unknowns beyond the focal length, per calibration (``INTRINSICS`` names, in that order): a free
    #: calibration's second node, ``intrinsics_id(cal)``. Not evidence: a model being tested (not in the hash)
    intrinsics: dict = field(default_factory=dict)

    def add_node(self, node: Node) -> None:
        if node.id in self.nodes:
            raise ValueError(f"node {node.id} twice")
        self.nodes[node.id] = node

    def add_factor(self, f: Factor) -> None:
        missing = [n for n in f.nodes if n not in self.nodes and n not in self.camera_models]
        if missing:
            raise ValueError(f"factor {f.id} names unknown nodes {missing}")
        if f.type == "reprojection" and f.camera and f.camera.get("imageGeometry") in self.camera_models:
            geo = self.camera_models[f.camera["imageGeometry"]][2]
            if not picture_holds(geo, f.measurement):
                raise ValueError(f"factor {f.id}: pixel {list(f.measurement)} is outside the picture "
                                 f"({geo['sizePx']}{' and its mask' if 'maskPx' in geo else ''}): not in the picture, "
                                 "so not seen in it")
        self.factors.append(f)

    def evidence_hash(self) -> str:
        """A hash of every factor as given (not of the estimates): the evidence set."""
        def row(f):
            d = {"id": f.id, "type": f.type, "nodes": f.nodes, "m": _plain(f.measurement),
                 "sigma": _plain(f.sigma), "source": f.source, "enabled": f.enabled, "kernel": f.kernel,
                 # K as numbers, so a K written with an integer 0 and one derived from a camera model hash alike
                 # (2026-12-15; before, the K's own JSON text was hashed)
                 "K": None if f.K is None else _plain(np.asarray(f.K, dtype=np.float64))}
            # later fields enter only when set, so the hash of an older evidence set stays what it was
            if f.kind != (_DEFAULT_KIND.get(f.type) or "measurement"):
                d["kind"] = f.kind
            if f.derived_from:
                d["derivedFrom"] = list(f.derived_from)
            if f.frame:
                d["frame"] = f.frame
            if f.when:
                d["when"] = dict(f.when)
            return json.dumps(d, sort_keys=True)
        rows = sorted(row(f) for f in self.factors)
        return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16]


def picture_holds(geo: dict, uv) -> bool:
    """Whether a working-picture pixel is in the picture: inside its size and its mask (``maskPx``), edges included.
    A pixel outside is no observation of it (spec test 13)."""
    from tools.cameras import model as cam_model

    u, v = (float(x) for x in uv)
    w, h = geo["sizePx"]
    if not (0.0 <= u <= w and 0.0 <= v <= h):
        return False
    mask = geo.get("maskPx")
    return mask is None or bool(cam_model._inside(np.asarray(mask, float), np.array([[u, v]]))[0])


def _plain(v):
    """A measurement or sigma as plain JSON numbers, rounded to 1e-9, an array keeping its shape (a 2 x 3 array is
    two lists of three; before 2026-12-13 it was flattened, so a graph holding arrays of two or more dimensions
    hashes differently from then on)."""
    if isinstance(v, np.ndarray):
        return np.round(v.astype(np.float64), 9).tolist() if v.ndim else round(float(v), 9)
    if isinstance(v, np.generic):
        return _plain(v.item())
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, float):
        return round(v, 9)
    return v


# -- numeric derivatives for a factor of your own --------------------------------------------------------------------

def step_of(node_type: str) -> tuple:
    """The numeric derivative's step per number of a node type (``STEPS``)."""
    if node_type in STEPS:
        return STEPS[node_type]
    if node_type not in DOF:
        raise ValueError(f"unknown node type {node_type!r}")
    return (DEFAULT_STEP,) * DOF[node_type]


def numeric_factor(err, node_types):
    """A factor's error function from ``err(values) -> residual vector``: ``fn(values, with_jac)`` as
    ``register_factor_type`` wants it, the Jacobians by central differences. ``node_types``: the type of each of
    the factor's nodes, in order (``"camera_pose"``, ``"clock"``, ``"arc_part"``, ...). Each node moves by its
    type's step (``step_of``): a camera on its tangent (turn, then move), every other node number by number. Use
    it rather than writing the differences yourself; a clock stepped like a length gives a zero derivative.

    ``"pose"`` and ``"vec"`` are still taken for ``camera_pose`` and a vector with ``DEFAULT_STEP``."""
    from tools.factorgraph import lm
    types = [{"pose": "camera_pose"}.get(t, t) for t in node_types]
    steps = [None if t == "vec" else step_of(t) for t in types]
    kinds = ["pose" if t in POSE_NODES else "vec" for t in types]

    def jac(vals, e0):
        out = []
        for i, (v, kind, st) in enumerate(zip(vals, kinds, steps)):
            n = lm.dim(kind, v)
            st = st or (DEFAULT_STEP,) * n
            if len(st) != n:
                raise ValueError(f"node {i}: a {types[i]} has {len(st)} numbers, the value given has {n}")
            J = np.zeros((len(e0), n))
            for k in range(n):
                d = np.zeros(n)
                d[k] = st[k]
                hi = [*vals[:i], lm.retract(kind, v, d), *vals[i + 1:]]
                lo = [*vals[:i], lm.retract(kind, v, -d), *vals[i + 1:]]
                J[:, k] = (np.asarray(err(hi), dtype=np.float64) - np.asarray(err(lo), dtype=np.float64)) / (2 * st[k])
            out.append(J)
        return out

    def fn(vals, with_jac):
        e = np.atleast_1d(np.asarray(err(vals), dtype=np.float64))
        return e, (jac(vals, e) if with_jac else None)
    return fn


# -- each factor's error and its Jacobians (shared by lm.py and the GTSAM reference) -----------------------------
#
# Values: a camera pose is (R, t) with R = R_project_cam and t its centre, perturbed as R Exp(w), t + R v with the
# tangent [w, v] (GTSAM's Pose3 convention); a point is xyz; heading, clock and geo are vectors. ``fn(values,
# with_jac)`` returns the unwhitened error and, when asked, one Jacobian per node in the factor's node order.

def project(K, R, t, p):
    """Pixel of world point ``p`` in a camera (R_project_cam, centre t), OpenCV axes; its camera-frame point."""
    q = R.T @ (np.asarray(p, float) - t)
    return np.array([K[0][0] * q[0] / q[2] + K[0][2], K[1][1] * q[1] / q[2] + K[1][2]]), q


def _reprojection_fn(K, uv):
    uv = np.asarray(uv, float)

    def fn(vals, with_jac):
        (R, t), p = vals
        pix, q = project(K, R, t, p)
        if q[2] <= 0:  # behind the camera: GTSAM's GenericProjectionFactor returns 2 fx, no gradient
            return np.full(2, 2.0 * K[0][0]), [np.zeros((2, 6)), np.zeros((2, 3))]
        if not with_jac:
            return pix - uv, None
        fx, fy = K[0][0], K[1][1]
        Dq = np.array([[fx / q[2], 0.0, -fx * q[0] / q[2] ** 2], [0.0, fy / q[2], -fy * q[1] / q[2] ** 2]])
        from tools.factorgraph.lm import skew
        return pix - uv, [Dq @ np.hstack([skew(q), -np.eye(3)]), Dq @ R.T]
    return fn


def _point_prior_fn(m):
    m = np.asarray(m, float)
    return lambda vals, with_jac: (vals[0] - m, [np.eye(3)] if with_jac else None)


def _pose_prior_fn(m):
    """GTSAM's PriorFactorPose3: Logmap(prior^-1 x); its Jacobian by central differences on the retraction."""
    from tools.factorgraph import lm
    Rp, tp = np.asarray(m["R"], float), np.asarray(m["c"], float)

    def err(R, t):
        return lm.pose_log(Rp.T @ R, Rp.T @ (t - tp))

    def fn(vals, with_jac):
        R, t = vals[0]
        e = err(R, t)
        if not with_jac:
            return e, None
        J = np.zeros((6, 6))
        for k in range(6):
            d = np.zeros(6)
            d[k] = 1e-6
            J[:, k] = (err(*lm.retract("pose", (R, t), d)) - err(*lm.retract("pose", (R, t), -d))) / 2e-6
        return e, [J]
    return fn


def _length_fn(length):
    """|a - b| = length between two points."""
    def fn(vals, with_jac):
        d = np.asarray(vals[0]) - np.asarray(vals[1])
        n = float(np.linalg.norm(d))
        g = (d / max(n, 1e-12)).reshape(1, 3)
        return np.array([n - length]), ([g, -g] if with_jac else None)
    return fn


def _scalar_prior_fn(value, wrap=False):
    """A prior on a vector node (heading, clock, geo); ``wrap``: the difference is an angle in degrees."""
    m = np.atleast_1d(np.asarray(value, dtype=np.float64))

    def fn(vals, with_jac):
        d = np.asarray(vals[0], float) - m
        if wrap:
            d = (d + 180.0) % 360.0 - 180.0
        return d, ([np.eye(len(m))] if with_jac else None)
    return fn


def sun_shadow_residual(heading: float, clock: float, geo, caster, shadow, when: str) -> np.ndarray:
    """The ``sun_shadow`` residual (radians): unit(caster - shadow) minus the unit vector toward the sun."""
    from tools.factorgraph import sun

    az, el = sun.position(float(geo[0]), float(geo[1]), when, float(clock))
    d = np.asarray(caster, float) - np.asarray(shadow, float)
    return d / max(float(np.linalg.norm(d)), 1e-12) - sun.toward_sun(az, el, float(heading))


def _sun_shadow_fn(when):
    """unit(caster - shadow) = toward the sun at (geo, stated time + clock), in a frame at ``heading``.
    Analytic Jacobians for the points and the heading; the clock and geo ones by central differences (the solar
    formula is smooth: 1 s and 1e-5 deg steps)."""
    from tools.factorgraph import sun

    def fn(vals, with_jac):
        psi, clk = float(vals[0][0]), float(vals[1][0])
        geo = np.asarray(vals[2], float)
        P, Q = np.asarray(vals[3], float), np.asarray(vals[4], float)
        r = sun_shadow_residual(psi, clk, geo, P, Q, when)
        if not with_jac:
            return r, None
        d = P - Q
        n = max(float(np.linalg.norm(d)), 1e-12)
        u = d / n
        Ju = (np.eye(3) - np.outer(u, u)) / n
        az, el = sun.position(float(geo[0]), float(geo[1]), when, clk)
        a, e = np.radians(az - psi), np.radians(el)
        ds_dpsi = -np.radians(1.0) * np.array([np.cos(a) * np.cos(e), -np.sin(a) * np.cos(e), 0.0])
        jc = (sun_shadow_residual(psi, clk + 1.0, geo, P, Q, when)
              - sun_shadow_residual(psi, clk - 1.0, geo, P, Q, when)) / 2.0
        jg = np.zeros((3, 2))
        for i in range(2):
            dg = np.zeros(2)
            dg[i] = 1e-5
            jg[:, i] = (sun_shadow_residual(psi, clk, geo + dg, P, Q, when)
                        - sun_shadow_residual(psi, clk, geo - dg, P, Q, when)) / 2e-5
        return r, [(-ds_dpsi).reshape(3, 1), jc.reshape(3, 1), jg, Ju, -Ju]
    return fn


def factor_fn(f: Factor):
    """The error function of an enabled factor (see the block comment above)."""
    if f.kernel not in ("none", "huber"):
        raise ValueError(f"factor {f.id}: unknown kernel {f.kernel!r}")
    if f.type == "reprojection":
        return _reprojection_fn(f.K, f.measurement)
    if f.type == "control_prior":
        return _point_prior_fn(f.measurement)
    if f.type == "gauge_prior":
        return _pose_prior_fn(f.measurement)
    if f.type in ("marker_size", "length"):
        return _length_fn(float(f.measurement))
    if f.type in ("heading_prior", "clock_prior", "geo_prior", "focal_prior"):
        return _scalar_prior_fn(f.measurement, wrap=f.type == "heading_prior")
    if f.type == "sun_shadow":
        return _sun_shadow_fn(f.measurement["when"])
    if f.type in _FACTOR_REG:
        return _FACTOR_REG[f.type]["build"](f)
    raise ValueError(f.type)


def _dim(f: Factor) -> int:
    if f.type in _FACTOR_REG:
        d = _FACTOR_REG[f.type]["dim"]
        return int(d(f) if callable(d) else d)
    return {"reprojection": 2, "control_prior": 3, "gauge_prior": 6, "marker_size": 1, "length": 1,
            "heading_prior": 1, "clock_prior": 1, "geo_prior": 2, "sun_shadow": 3, "focal_prior": 1}[f.type]


def row_sigma(f: Factor):
    """A factor's sigma per row (a number for every row, or an array)."""
    s = (_FACTOR_REG.get(f.type) or {}).get("sigma")
    if s is not None:
        return np.asarray(s(f), dtype=np.float64)
    return f.sigma if np.isscalar(f.sigma) else np.asarray(f.sigma, dtype=np.float64)


def _groups(f: Factor):
    """A block factor's group per row (see ``register_factor_type``), or None."""
    g = (_FACTOR_REG.get(f.type) or {}).get("groups")
    return None if g is None else np.asarray(g(f))


def _station_fn(m):
    """A surveyed camera station: the camera's centre minus the fix (project frame, metres)."""
    m = np.asarray(m, float)

    def fn(vals, with_jac):
        R, t = vals[0]
        return t - m, ([np.hstack([np.zeros((3, 3)), R])] if with_jac else None)     # t + R v
    return fn


register_factor_type("station", lambda f: _station_fn(f.measurement), 3)


def _scan_point_fn(m):
    """A point a static scan measured in its own frame: ``R_scanᵀ (p − c_scan)`` less the measurement (metres)."""
    m = np.asarray(m, float)

    def fn(vals, with_jac):
        (R, c), p = vals
        R = np.asarray(R, float)
        d = np.asarray(p, float) - np.asarray(c, float)
        q = R.T @ d
        if not with_jac:
            return q - m, None
        # the pose moves in its own frame (lm.retract: R exp(w), c + R t)
        return q - m, [np.hstack([_skew(q), -np.eye(3)]), R.T]
    return fn


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


register_factor_type("scan_point", lambda f: _scan_point_fn(f.measurement), 3)


def node_value(node: Node):
    if node.type in POSE_NODES:
        return (np.asarray(node.value["R"], dtype=np.float64), np.asarray(node.value["c"], dtype=np.float64))
    if node.type in SCALAR_NODES:
        return np.atleast_1d(np.asarray(node.value["v"], dtype=np.float64))
    return np.asarray(node.value["p"], dtype=np.float64)


@dataclass
class Solution:
    version: str
    evidence_hash: str
    settings: dict
    estimates: dict           # node id -> {"R","c"} or {"p"}
    #: node id -> marginal covariance in the project frame: points 3x3; cameras 6x6 as [rotation(3), centre(3)],
    #: both perturbations expressed in the project frame. Empty when the gauge is not fixed (see settings).
    covariance: dict
    #: per factor: {"id","type","kind","nodes","measurement","sigma","source","whitened","chi2","dof","inlier"};
    #: a block factor adds "groups": per group its rows, chi2, dof and inlier flag, and "outsideGate" (a count)
    residuals: list
    cost: float
    iterations: int
    converged: bool
    message: str
    #: the joint marginal covariance of every point node (3N x 3N, in ``point_ids`` order): points that share
    #: evidence (one frame, one scale) have correlated errors, which per-node covariances do not show
    point_ids: list = field(default_factory=list)
    point_joint: np.ndarray | None = None
    #: per factor type: {"kind","factors","rows","chi2","chi2PerRow","outsideGate"} (unweighted whitened rows)
    families: dict = field(default_factory=dict)
    #: the evidence's chi-squared over its redundancy (rows of evidence minus unknowns): near 1 when the sigmas
    #: are honest and the model fits; None without redundancy. Reported, never used to rescale a sigma.
    variance_factor: float | None = None
    #: the joint covariance of every node in the solve's tangent (a camera as [w, v] in its own frame), and each
    #: node's slice of it: for a quantity derived from several nodes (``place.photo_geo``). None without a gauge.
    joint: np.ndarray | None = None
    offsets: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        est = {}
        for k, v in self.estimates.items():
            est[k] = {"R": np.asarray(v["R"]).tolist(), "c": np.asarray(v["c"]).tolist()} if "R" in v \
                else {"v": np.asarray(v["v"]).tolist()} if "v" in v else {"p": np.asarray(v["p"]).tolist()}
            if "focalPx" in v:
                est[k]["focalPx"] = np.asarray(v["focalPx"]).tolist()
        cov = {k: np.asarray(v).tolist() for k, v in self.covariance.items()}
        return {"version": self.version, "evidenceHash": self.evidence_hash, "settings": self.settings,
                "estimates": est, "covariance": cov, "residuals": self.residuals, "cost": self.cost,
                "iterations": self.iterations, "converged": self.converged, "message": self.message,
                "families": self.families, "varianceFactor": self.variance_factor}


def estimates_and_covariance(graph: Graph, values: dict, C: np.ndarray | None, offs: dict) -> tuple:
    """Per node its estimate, and (when ``C``, the joint covariance in the solve's tangent, is given) its marginal
    covariance in the project frame and the points' joint covariance."""
    estimates, covariance = {}, {}
    for nid, node in graph.nodes.items():
        v = values[nid]
        if node.type in POSE_NODES:
            estimates[nid] = {"R": np.asarray(v[0]), "c": np.asarray(v[1])}
        elif node.type in SCALAR_NODES:
            estimates[nid] = {"v": np.asarray(v)}
        else:
            estimates[nid] = {"p": np.asarray(v)}
    if C is None:
        return estimates, covariance, [], None
    for nid, node in graph.nodes.items():
        a, b = offs[nid]
        Cn = C[a:b, a:b]
        if node.type in POSE_NODES:
            # the tangent is [rotation, translation] in the camera's frame; turn both into the project frame so a
            # camera's covariance reads like a point's
            R = estimates[nid]["R"]
            J = np.zeros((6, 6))
            J[:3, :3] = R
            J[3:, 3:] = R
            Cn = J @ Cn @ J.T
        covariance[nid] = Cn
    pids = [nid for nid, node in graph.nodes.items() if node.type not in (*POSE_NODES, *SCALAR_NODES)]
    point_joint = None
    if pids:
        idx = np.concatenate([np.arange(*offs[n]) for n in pids])
        point_joint = C[np.ix_(idx, idx)]
    return estimates, covariance, pids, point_joint


def active_factors(graph: Graph, assignment: dict | None = None) -> list:
    """The enabled factors that hold under ``assignment`` (``{choice id: value id}``): a factor without ``when``
    holds under every one. A graph with factors under choices is refused without an assignment: which hypothesis a
    solve is under is never left to chance."""
    if assignment is None and any(f.when for f in graph.factors):
        raise ValueError("the graph holds factors under choices (when): solve it under one assignment, "
                         "solve(graph, assignment={choice id: value id})")
    assignment = dict(assignment or {})
    for k, v in assignment.items():
        if k not in graph.choices:
            raise ValueError(f"assignment: {k!r} is not a choice of the graph")
        if v not in [x["id"] for x in graph.choices[k][1]["values"]]:
            raise ValueError(f"assignment: choice {k!r} has no value {v!r}")
    out = [f for f in graph.factors
           if f.enabled and all(assignment.get(k) == v for k, v in (f.when or {}).items())]
    gone = combined_away(out)
    return [f for f in out if f.id not in gone] if gone else out


def combined_away(factors) -> dict:
    """Of factors that hold together, those another says the same thing for: ``{dropped id: kept id}`` (each
    registered type's ``combine``)."""
    gone = {}
    for name, reg in _FACTOR_REG.items():
        if reg.get("combine"):
            same = [f for f in factors if f.type == name]
            if len(same) > 1:
                gone.update(reg["combine"](same))
    return gone


#: stage 3's calibration unknowns (contract ``cameras`` names) and their numbers: the principal point's shift in the
#: sensor's pixels (x, y); the aspect, fy = fx (1 + a); radial distortion, Brown-Conrady k1 and k2; ``projective``:
#: a general warp of the picture. A homography H on a camera K R with free rotation and focal length is again one,
#: H K R = K' R' (RQ), K' upper triangular: so the effective projective camera (11 numbers) is the pinhole's 7 and
#: 4 more, the principal point's shift (x, y), the aspect and the skew (fx s on y), all identifiable. Which split of
#: it into rotation, focal length and warp is the physical one is not.
INTRINSICS = {"principalPoint": 2, "aspect": 1, "distortion": 2, "projective": 4}


def intrinsics_id(cal: str) -> str:
    return f"{cal}#intrinsics"


def intrinsics_of(graph: Graph, cal: str) -> tuple:
    names = tuple(graph.intrinsics.get(cal, ()))
    bad = [n for n in names if n not in INTRINSICS]
    if bad:
        raise ValueError(f"calibration {cal}: unknown intrinsics {bad}; known: {list(INTRINSICS)}")
    return tuple(n for n in INTRINSICS if n in names)


def free_calibrations(graph: Graph, factors) -> list:
    """The calibrations whose focal length is an unknown of the solve: named by a ``focal_prior``, freed, or given
    stage 3's unknowns (``intrinsics``)."""
    named = set(graph.free_focal) | {f.nodes[0] for f in factors if f.type == "focal_prior"} | \
        {c for c, v in graph.intrinsics.items() if v}
    unknown = named - set(graph.camera_models)
    if unknown:
        raise ValueError(f"free focal lengths of calibrations the graph does not hold: {sorted(unknown)}")
    return [c for c in graph.camera_models if c in named]


def _intrinsics0(graph: Graph, cal: str) -> np.ndarray:
    return np.zeros(sum(INTRINSICS[n] for n in intrinsics_of(graph, cal)))


def _scale_key(cal: dict) -> str:
    """The calibration's number a free "focal length" scales: ``pixelsPerMetre`` for an orthographic camera (its
    scale), ``focalPx`` for every other projection."""
    return "pixelsPerMetre" if cal["projection"] == "orthographic" else "focalPx"


def _focal0(graph: Graph, cid: str) -> float:
    cal = graph.camera_models[cid][2]
    return float(cal[_scale_key(cal)][0])


def general_model(graph: Graph, cal: str, geo: str | None) -> bool:
    """Whether a reprojection through ``cal`` and ``geo`` needs the full camera model (``tools/cameras/model``):
    a projection other than the pinhole, distortion, or image operations other than crop and resize."""
    c = graph.camera_models[cal][2]
    if c["projection"] != "pinhole" or c["distortion"]["model"] != "none":
        return True
    ops = graph.camera_models[geo][2]["ops"] if geo in graph.camera_models else []
    return any(op["op"] not in ("crop", "resize") for op in ops)


_MODEL_CACHE: dict = {}


def _sensor_to_working(graph: Graph, cal: str, geo: str | None) -> tuple:
    from tools.cameras import model as cam_model

    c = graph.camera_models[cal][2]
    g = graph.camera_models[geo][2] if geo in graph.camera_models else {"ops": [], "sizePx": list(c["sensorPx"])}
    A, size = np.eye(3), (int(c["sensorPx"][0]), int(c["sensorPx"][1]))
    for op in g["ops"]:
        M, size = cam_model.op_map(op, size)
        A = M @ A
    return A, size, g


def _reprojection_model_fn(graph: Graph, cal: str, geo: str | None, uv, free: bool):
    """A reprojection through the full camera model (fisheye, equirectangular, cubemap, orthographic, distortion, turned,
    mirrored or warped pictures), in the working picture's pixels; with ``free``, the calibration's focal length
    (an orthographic camera's scale) is an unknown. A point the projection does not see is 2 focal lengths off; an
    equirectangular picture's horizontal error is taken the short way round its seam."""
    from tools.cameras import model as cam_model

    c0 = graph.camera_models[cal][2]
    key = _scale_key(c0)
    f0 = np.asarray(c0[key], float)
    A, size, g = _sensor_to_working(graph, cal, geo)
    uv = np.asarray(uv, float)

    def err(vals):
        (R, t), p = vals[0], vals[1]
        c = dict(c0)
        if free:
            c[key] = (f0 * float(vals[2][0]) / f0[0]).tolist()
        cam = cam_model.Camera({"calibration": c, "imageGeometry": g}, A, size, np.asarray(R, float),
                               np.asarray(t, float))
        if c0["projection"] == "cubemap":
            # on the face the pixel was seen on: a point near an edge stays on that face's plane, so its error grows
            # smoothly instead of jumping a whole face when the prediction crosses the edge
            side = float(c0["sensorPx"][1])
            s_obs = cam_model._homog(np.linalg.inv(A), uv[None])[0]
            k = np.array([min(max(int(s_obs[0] // side), 0), 5)])
            xc = (np.asarray(p, float)[None] - np.asarray(t, float)) @ np.asarray(R, float)
            s_pred, seen = cam_model.cube_on_face(xc, k, side, c["focalPx"], c["principalPx"])
            pred = cam_model._homog(A, s_pred)
        else:
            pred, seen = cam.project(np.asarray(p, float))
        if not seen[0]:
            return np.full(2, 2.0 * float(np.asarray(c[key])[0]) * (1.0 if key == "focalPx" else 100.0))
        e = pred[0] - uv
        if c0["projection"] == "equirectangular":     # 360 degrees across: the seam is no edge
            turn = 2.0 * np.pi * float(c["focalPx"][0]) * float(A[0, 0])
            e[0] = (e[0] + 0.5 * turn) % turn - 0.5 * turn
        return e
    return numeric_factor(err, ("camera_pose", "vec") + (("vec",) if free else ()))


def _reprojection_free_fn(K, uv, fx0: float):
    """A reprojection through a calibration whose focal length ``f`` is free: ``K`` is the effective K at the
    calibration's stated focal ``fx0`` (its crop and resize kept), fx and fy both scaled by ``f / fx0``."""
    K, uv = np.asarray(K, float), np.asarray(uv, float)

    def fn(vals, with_jac):
        (R, t), p, fv = vals
        s = float(fv[0]) / fx0
        Ks = K.copy()
        Ks[0, 0] *= s
        Ks[1, 1] *= s
        pix, q = project(Ks, R, t, p)
        if q[2] <= 0:
            return np.full(2, 2.0 * Ks[0, 0]), [np.zeros((2, 6)), np.zeros((2, 3)), np.zeros((2, 1))]
        if not with_jac:
            return pix - uv, None
        _, (Jc, Jp) = _reprojection_fn(Ks, uv)(vals[:2], True)
        Jf = ((pix - Ks[:2, 2]) / float(fv[0])).reshape(2, 1)
        return pix - uv, [Jc, Jp, Jf]
    return fn


def _reprojection_intrinsics_fn(K, uv, fx0: float, names: tuple):
    """A reprojection through a free calibration with stage 3's unknowns (``INTRINSICS``) beside its focal length.
    The principal point's shift is in the sensor's pixels, scaled by the picture's resize (``K`` at the stated
    focal, crop and resize kept); distortion on the normalised coordinates, x (1 + k1 r^2 + k2 r^4)."""
    K, uv = np.asarray(K, float), np.asarray(uv, float)
    resize = K[0, 0] / fx0

    def err(vals):
        (R, t), p, fv, iv = vals
        s = float(fv[0]) / fx0
        fx, fy, cx, cy = K[0, 0] * s, K[1, 1] * s, K[0, 2], K[1, 2]
        i, k1, k2, skew = 0, 0.0, 0.0, 0.0
        for n in names:
            if n == "principalPoint":
                cx, cy = cx + resize * float(iv[i]), cy + resize * float(iv[i + 1])
            elif n == "aspect":
                fy = fy * (1.0 + float(iv[i]))
            elif n == "distortion":
                k1, k2 = float(iv[i]), float(iv[i + 1])
            else:
                cx, cy = cx + resize * float(iv[i]), cy + resize * float(iv[i + 1])
                fy, skew = fy * (1.0 + float(iv[i + 2])), float(iv[i + 3])
            i += INTRINSICS[n]
        q = np.asarray(R, float).T @ (np.asarray(p, float) - np.asarray(t, float))
        if q[2] <= 0:
            return np.full(2, 2.0 * fx)
        x, y = q[0] / q[2], q[1] / q[2]
        d = 1.0 + k1 * (x * x + y * y) + k2 * (x * x + y * y) ** 2
        return np.array([fx * (x + skew * y) * d + cx, fy * y * d + cy]) - uv
    return numeric_factor(err, ("camera_pose", "vec", "vec", "vec"))


def built(graph: Graph, f: Factor, free) -> tuple:
    """A factor's error function and the nodes it reads, with a free calibration's focal length (and its stage 3
    unknowns) added."""
    cal = (f.camera or {}).get("calibration")
    if f.type == "reprojection" and cal in graph.camera_models and (
            f.K is None or general_model(graph, cal, f.camera.get("imageGeometry"))):
        if intrinsics_of(graph, cal):
            raise ValueError(f"calibration {cal}: stage 3's unknowns are for a pinhole; a "
                             f"{graph.camera_models[cal][2]['projection']} keeps its stated numbers")
        fn = _reprojection_model_fn(graph, cal, f.camera.get("imageGeometry"), f.measurement, cal in free)
        return fn, [*f.nodes, cal] if cal in free else list(f.nodes)
    if cal in free:
        if f.type != "reprojection":
            raise ValueError(f"factor {f.id}: a {f.type} through calibration {cal}, whose focal length is free: only "
                             "reprojections follow a free focal length yet")
        names = intrinsics_of(graph, cal)
        if names:
            return (_reprojection_intrinsics_fn(f.K, f.measurement, _focal0(graph, cal), names),
                    [*f.nodes, cal, intrinsics_id(cal)])
        return _reprojection_free_fn(f.K, f.measurement, _focal0(graph, cal)), [*f.nodes, cal]
    return factor_fn(f), list(f.nodes)


def residual_rows(graph: Graph, values: dict, *, assignment: dict | None = None) -> list:
    rows = []
    act = active_factors(graph, assignment)
    active = {id(f) for f in act}
    into = combined_away([f for f in graph.factors if f.enabled and all(
        (assignment or {}).get(k) == v for k, v in (f.when or {}).items())])
    # a free calibration missing from ``values`` (rows at the start, before a solve) is at where a solve starts it
    fc = free_calibrations(graph, act)
    values = {**{c: np.array([float(graph.focal_start.get(c, _focal0(graph, c)))]) for c in fc},
              **{intrinsics_id(c): _intrinsics0(graph, c) for c in fc if intrinsics_of(graph, c)}, **values}
    free = [c for c in graph.camera_models if c in values]
    for f in graph.factors:
        if id(f) not in active:
            row = {"id": f.id, "type": f.type, "enabled": False}
            if f.id in into:
                row["combinedInto"] = into[f.id]      # the same source's evidence, counted once
            if f.enabled and f.when:
                row["when"] = dict(f.when)          # enabled, but not under this assignment
            rows.append(row)
            continue
        fn, nodes = built(graph, f, free)
        r = np.atleast_1d(fn([values[n] for n in nodes], False)[0]).astype(np.float64) \
            / np.asarray(row_sigma(f), dtype=np.float64)
        chi2 = float(r @ r)
        dof = len(r)
        row = {"id": f.id, "type": f.type, "kind": f.kind, "enabled": True, "nodes": list(f.nodes),
               "measurement": _plain(f.measurement), "sigma": _plain(f.sigma), "source": f.source,
               "whitened": [float(v) for v in r], "chi2": chi2, "dof": dof}
        g = _groups(f)
        if g is None:
            row["inlier"] = chi2 <= CHI2_99[dof]
        else:   # a block: the gate is per group, so one bad sample shows and the rest stand
            names, inv = np.unique(g, return_inverse=True)
            c2 = np.bincount(inv, weights=r * r)
            n = np.bincount(inv)
            ok = [bool(c <= CHI2_99[int(k)]) for c, k in zip(c2, n)]
            row["groups"] = [{"group": _plain(a.item() if hasattr(a, "item") else a), "rows": int(k),
                              "chi2": float(c), "inlier": o} for a, k, c, o in zip(names, n, c2, ok)]
            row["outsideGate"] = int(len(ok) - sum(ok))
            row["inlier"] = row["outsideGate"] == 0
        if f.derived_from:
            row["derivedFrom"] = list(f.derived_from)
        if f.frame:
            row["frame"] = f.frame
        if f.when:
            row["when"] = dict(f.when)
        rows.append(row)
    return rows


def families(rows: list) -> dict:
    """Per factor type: how many factors and rows, their chi-squared (unweighted), chi-squared per row and how
    many gates failed. The per-family check of the sigmas: a family far from 1 per row has a wrong sigma or a
    wrong model, and says which."""
    out: dict = {}
    for r in rows:
        if not r.get("enabled"):
            continue
        f = out.setdefault(r["type"], {"kind": r["kind"], "factors": 0, "rows": 0, "chi2": 0.0, "outsideGate": 0})
        f["factors"] += 1
        f["rows"] += r["dof"]
        f["chi2"] += r["chi2"]
        f["outsideGate"] += r.get("outsideGate", 0 if r["inlier"] else 1)
    for f in out.values():
        f["chi2PerRow"] = f["chi2"] / max(f["rows"], 1)
    return out


def _not_determined(H, offs: dict, tol: float = 1e-9) -> list:
    """The nodes that have a direction the information ``H`` does not hold (its null space, after scaling the
    diagonal to one)."""
    Hd = H.toarray() if hasattr(H, "toarray") else np.asarray(H)
    d = np.diag(Hd).copy()
    free = d <= 0
    s = 1.0 / np.sqrt(np.where(free, 1.0, d))
    w, V = np.linalg.eigh(Hd * s[:, None] * s[None, :])
    null = V[:, w < tol]
    out = []
    for nid, (a, b) in offs.items():
        if free[a:b].any() or (null.shape[1] and float(np.abs(null[a:b]).max()) > 1e-3):
            out.append(nid)
    return out


def _version(graph: Graph, settings: dict) -> tuple[str, str]:
    ev = graph.evidence_hash()
    return ev, hashlib.sha256((ev + json.dumps(settings, sort_keys=True)).encode()).hexdigest()[:16]


@dataclass
class Problem:
    """What ``solve`` hands the optimiser: the factors under the assignment, the free calibrations, the unknowns
    (ids, kinds, start values) and the optimiser's factors."""
    active: list
    free: list
    ids: list
    kinds: list
    values: list
    factors: list


def problem(graph: Graph, assignment: dict | None = None) -> Problem:
    from tools.factorgraph import lm

    active = active_factors(graph, assignment)
    if not active:
        raise ValueError("the graph has no enabled factor" + (" under this assignment" if assignment else ""))
    free = free_calibrations(graph, active)
    extra = [c for c in free if intrinsics_of(graph, c)]
    ids = [*graph.nodes, *free, *(intrinsics_id(c) for c in extra)]
    pos = {nid: i for i, nid in enumerate(ids)}
    kinds = ["pose" if nid in graph.nodes and graph.nodes[nid].type in POSE_NODES else "vec" for nid in ids]
    values = [node_value(graph.nodes[n]) for n in graph.nodes] + [np.array([float(graph.focal_start.get(c, _focal0(graph, c)))]) for c in free] + [_intrinsics0(graph, c) for c in extra]
    factors = []
    for f in active:
        fn, nodes = built(graph, f, free)
        factors.append(lm.Factor([pos[n] for n in nodes], fn, row_sigma(f),
                                 HUBER_K if f.kernel == "huber" else None, _groups(f)))
    return Problem(active, free, ids, kinds, values, factors)


def solve(graph: Graph, *, max_iterations: int = 100, marquardt: bool = False,
          assignment: dict | None = None) -> Solution:
    """Batch Levenberg-Marquardt over the whole graph, the authoritative solve (spec "Solving"): ``lm.py``, in
    NumPy and SciPy; ``gtsam_reference.solve`` is the same solve through GTSAM, for the tests. ``marquardt``:
    damping scaled per variable (``lm.optimize``), for factors whose error is not smooth (an outline).
    ``assignment``: the hypothesis the solve is under (``{choice id: value id}``), required when factors hold under
    choices (``when``). A calibration named by a ``focal_prior`` (or in ``graph.free_focal``) is an unknown: its
    focal length, in its sensor's pixels."""
    from tools.factorgraph import lm

    p = problem(graph, assignment)
    active, free, ids, kinds, values, factors = p.active, p.free, p.ids, p.kinds, p.values, p.factors
    res = lm.optimize(kinds, values, factors, max_iterations=max_iterations, marquardt=marquardt)
    settings = {"solver": "lite-step lm (numpy/scipy) LevenbergMarquardt",
                "kernel": "huber" if any(f.kernel == "huber" for f in active) else "none", "huberK": HUBER_K,
                "maxIterations": max_iterations, "intrinsics": {"free": list(free)} if free else "fixed"}
    if assignment:
        settings["assignment"] = dict(assignment)
    if marquardt:
        settings["damping"] = "marquardt"
    vals = dict(zip(ids, res.values))
    C, offs = None, {}
    # The covariance comes from the evidence and the gauge alone. A regulariser steers the solve, it is no
    # evidence: where the evidence leaves a node free, the node is named (``notDetermined``) and no covariance is
    # given, whatever a regulariser says about it.
    evidence = [lf for lf, f in zip(factors, active) if f.kind != "regulariser"]
    try:
        H, o = lm.information(kinds, res.values, evidence)
        offs = {nid: (int(o[i]), int(o[i + 1])) for i, nid in enumerate(ids)}
        C = lm.covariance(H)
        settings["gaugeFixed"] = True
    except lm.Singular as e:
        settings["gaugeFixed"] = False
        settings["covarianceWhyNot"] = f"information matrix is singular (gauge not fixed): {e}"
        if len(evidence) != len(factors):
            settings["notDetermined"] = _not_determined(H, offs) if H.shape[0] <= 3000 else None
            settings["covarianceWhyNot"] = ("the evidence does not determine every node (see notDetermined); "
                                            f"the regularisers are not counted: {e}")
    estimates, covariance, pids, point_joint = estimates_and_covariance(graph, vals, C, offs)
    for c in free:
        key = _scale_key(graph.camera_models[c][2])
        fx0, fy0 = (float(v) for v in graph.camera_models[c][2][key])
        fv = float(vals[c][0])
        estimates[c] = {"v": np.array([fv]), key: np.array([fv, fv * fy0 / fx0])}
        if C is not None:
            a, b = offs[c]
            covariance[c] = C[a:b, a:b]
        iid = intrinsics_id(c)
        if iid in vals:
            estimates[iid] = {"v": np.asarray(vals[iid], float), "names": list(intrinsics_of(graph, c))}
            if C is not None:
                a, b = offs[iid]
                covariance[iid] = C[a:b, a:b]
    ev, version = _version(graph, settings)
    rows = residual_rows(graph, vals, assignment=assignment)
    n_ev = sum(r["dof"] for r in rows if r.get("enabled") and r["kind"] in ("measurement", "prior", "uncalibrated"))
    chi2_ev = sum(r["chi2"] for r in rows if r.get("enabled") and r["kind"] in ("measurement", "prior", "uncalibrated"))
    n_unknown = int(sum(lm.dim(k, v) for k, v in zip(kinds, res.values)))
    n_gauge = sum(r["dof"] for r in rows if r.get("enabled") and r["kind"] == "gauge")
    redundancy = n_ev - max(n_unknown - n_gauge, 0)
    return Solution(version=version, evidence_hash=ev, settings=settings, estimates=estimates,
                    covariance=covariance, residuals=rows, cost=res.cost,
                    iterations=res.iterations, converged=res.converged, message=res.message,
                    point_ids=pids if point_joint is not None else [], point_joint=point_joint,
                    families=families(rows), variance_factor=chi2_ev / redundancy if redundancy > 0 else None,
                    joint=C, offsets=offs if C is not None else {})
