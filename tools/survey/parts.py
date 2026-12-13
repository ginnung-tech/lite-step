"""A visible part: one smooth body of which the photos show a stretch above the ground.

A back that rises out of the sand, a dome, a hill, a trunk: model what is seen, one part per visible stretch, and
leave what is buried or hidden unknown. A part has few numbers (``arc_part``, 11 of them, metres):

- three points on its centreline, at the start, the middle and the end (a parabola passes through them);
- the radius at the start and at the end (linear between them).

The body is the union of the balls along that centreline, cut at the ground (``z = 0``). It has rounded ends, so
a free tip is modelled and an end that dives into the ground simply ends below it.

Three kinds of evidence compare a part with a photo, each a factor type of the factor graph
(``tools.factorgraph.graph``), the part and the photo's camera its two nodes:

- ``part_support``: how far the part's blob reaches in a set of image directions (``observed_support`` of a mask
  or a rough contour). Coarse, with a wide reach: it needs no outline, only which blob is which part. For the
  first fit.
- ``part_outline``: traced outline points (pixels) lie on the part's outline. Fine, for the last fit. Each row is
  the point's distance to the outline in pixels, positive outside.
- ``horizon``: points on the horizon in a photo, for the camera's pitch and roll.

**A line** (spec A5): a drawn or traced stretch of outline in one photo. Its points share an error (a hand drifts
for a stretch, an edge finder follows one blur), so a line is not many independent points:

- node ``line_offset`` (1 number, px): how far this line sits off the true edge, along the outline's outward normal;
- factor ``outline_line`` on a part, a camera and the line's ``line_offset``: one row per kept point, the point's
  ``clearance`` minus the offset, with the source's ``sigmaPointPx``. All rows of a line are one group, so the
  robust weight and the 99% gate act on the line;
- factor ``line_offset_prior`` on the ``line_offset``: the source's ``biasPx``, with its ``sigmaLinePx``
  (kind ``prior``);
- thinning (``thin``): one row per ``correlationPx`` of the line's length (40 px for a drawn line, a person's or
  an agent's; 20 px for snapped points), a line shorter than two lengths gives two rows;
- the factor's kind is ``measurement`` when the source is calibrated (``status: measured``), else
  ``uncalibrated``; ``derived_from`` names the trace file, the stretch id and, for a person's line, the drawing.

``add_line`` adds one line, ``add_snapped`` every line of a snapped trace (snapped stretches go through the same
model, with the snap's figures). The figures come from ``tools.survey.sources``; none is chosen here. A typed point
(a ``corner`` or ``tip`` feature) enters only where no tool measures it: ``add_point`` makes it a ``reprojection``
with its source's point sigma.

A thing of known shape standing on the ground (a scale figure, a car, a container) holds the cameras and the
scale: ``ground_pose`` (4 numbers: x, y, yaw in degrees, height in metres) places a template of its corners, and
``object_support`` compares its reach in a photo, as ``part_support`` does for a part. ``linear`` is any linear
statement about one vector node (``A v = b``): a known height, a gauge, a regulariser.

What no photo shows, no photo fixes: an end that dives into the ground can slide along under it. ``part_prior``
holds a part near given numbers. It is a regulariser: it steers the solve, is never counted as evidence, and the
solve names what it alone holds (``notDetermined``).

No sigma is built in: say where yours comes from (a calibration of the tracing against a known scene, or
``kind="uncalibrated"``). All three are exact for the union of balls: no rendering and no mesh.

A camera is the graph's ``camera_pose``: ``(R, c)``, ``R`` camera to project (OpenCV axes: x right, y down, z
forward) and ``c`` its centre. ``K`` is the 3 x 3 intrinsic matrix, on the factor.
"""

from __future__ import annotations

import numpy as np

#: The balls a part is sampled as. Their scallops are below a centimetre for a body tens of metres long.
BALLS = 65
EARTH_RADIUS_M = 6_371_000.0


def balls(part, n: int = BALLS) -> tuple[np.ndarray, np.ndarray]:
    """The part's balls: centres (n x 3) and radii (n)."""
    p = np.asarray(part, dtype=np.float64)
    a, b, c = p[:9].reshape(3, 3)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) * (1 - 2 * t) * a + 4 * t * (1 - t) * b + t * (2 * t - 1) * c, p[9] + t[:, 0] * (p[10] - p[9])


def directions(n: int = 16) -> np.ndarray:
    """``n`` unit directions in the image, evenly round the circle."""
    a = np.arange(n) * 2 * np.pi / n
    return np.stack([np.cos(a), np.sin(a)], axis=1)


def observed_support(points, dirs) -> np.ndarray:
    """How far a blob's pixels (N x 2, pixel centres) reach in each direction: ``max(p . d)``."""
    return (np.asarray(points, dtype=np.float64) @ np.asarray(dirs, dtype=np.float64).T).max(axis=0)


def support(part, R, c, K, dirs, *, every: bool = False) -> np.ndarray:
    """How far the part's picture reaches in each image direction ``dirs`` (D x 2, unit): ``max(pixel . d)`` over
    the part above the ground. Minus infinity where nothing of the part is above the ground or in front of the
    camera. ``every``: the reach of each ball (balls x D)."""
    P, r = balls(part)
    K = np.asarray(K, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    dirs = np.atleast_2d(np.asarray(dirs, dtype=np.float64))
    scaled = dirs * [K[0, 0], K[1, 1]]
    s = np.linalg.norm(scaled, axis=1)
    dn = scaled / s[:, None]
    up = R[2]                                                    # the world's up, in the camera's axes
    r = r[:, None]

    with np.errstate(invalid="ignore", divide="ignore"):
        # a whole ball: the plane through the camera that grazes it, normal (d, -h)
        X = (P - c) @ R
        u, z = X[:, :2] @ dn.T, X[:, 2:]
        h = (u * z + r * np.sqrt(u * u + z * z - r * r)) / (z * z - r * r)
        grazes_at = P[:, 2:] + r * (dn @ up[:2] - h * up[2]) / np.sqrt(1 + h * h)     # height of the grazed point
        # a ball cut by the ground: the plane grazes the circle the ground cuts from it
        Q = P * [1.0, 1.0, 0.0]
        Xq = (Q - c) @ R
        uq, zq = Xq[:, :2] @ dn.T, Xq[:, 2:]
        rr = np.maximum(r * r - P[:, 2:] ** 2, 0.0)
        a, e = dn @ up[:2], up[2]
        A = zq * zq - rr * (1 - e * e)
        B = uq * zq + rr * a * e
        h0 = (B + np.sqrt(np.maximum(B * B - A * (uq * uq - rr * (1 - a * a)), 0.0))) / A
        reach = np.where(grazes_at >= 0, h, np.where(rr > 0, h0, -np.inf))
        reach = np.where((z > r) & (P[:, 2:] > -r), reach, -np.inf)
    H = s * reach + dirs @ K[:2, 2]
    return H if every else H.max(axis=0)


#: The image directions a pixel's distance to the outline is measured over (the error is the ball's radius in
#: pixels times 1 - cos(half a step): 0.03 px for a ball 100 px across).
_ROUND = directions(120)


def clearance(part, R, c, K, pixels) -> np.ndarray:
    """Each pixel's distance (px) to the part's outline: positive outside the part's picture, negative inside,
    zero on the outline (the outline against the sky and the line where the part meets the ground alike).

    Each ball's picture is convex, so a pixel's distance to it is its largest overshoot of the ball's reach over
    all directions; the part's is the nearest ball's."""
    H = support(part, R, c, K, _ROUND, every=True)               # balls x directions
    if not np.isfinite(H).any():
        raise ValueError("no part of it is above the ground and in front of the camera")
    pix = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    out = np.full(len(pix), np.inf)
    along = pix @ _ROUND.T                                       # pixels x directions
    for h in H[np.isfinite(H).all(axis=1)]:
        out = np.minimum(out, (along - h).max(axis=1))
    return out


def horizon_error(R, c, K, points, *, earth: bool = False) -> np.ndarray:
    """Each horizon point's distance (px, along the image's vertical through the principal point) from where the
    camera puts the horizon. ``earth``: the horizon of a round Earth, which dips below the level by
    ``acos(Re / (Re + height))`` (0.32 degrees from 100 m); without it, the edge of a flat endless ground."""
    K = np.asarray(K, dtype=np.float64)
    pix = np.atleast_2d(np.asarray(points, dtype=np.float64))
    v = np.c_[pix, np.ones(len(pix))] @ np.linalg.inv(K).T
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    rise = np.arcsin(np.clip(v @ np.asarray(R, dtype=np.float64)[2], -1.0, 1.0))      # above the level, rad
    dip = np.arccos(EARTH_RADIUS_M / (EARTH_RADIUS_M + max(float(c[2]), 0.0))) if earth else 0.0
    return (rise + dip) * K[1, 1] / v[:, 2] ** 2


def _orderings(blobs: int, part_count: int):
    """Every way to give ``blobs`` blobs, in their order along the picture, to parts in their order along the
    body: neighbouring blobs may be one part (a part seen in two pieces), parts may be skipped (hidden), and the
    body may run either way across the picture. Yields one part index per blob."""
    from itertools import combinations
    seen = set()
    for cuts in range(2 ** (blobs - 1)):
        group = [0]
        for b in range(1, blobs):
            group.append(group[-1] + ((cuts >> (b - 1)) & 1))
        for chosen in combinations(range(part_count), group[-1] + 1):
            for way in (chosen, chosen[::-1]):
                owners = tuple(way[k] for k in group)
                if owners not in seen:
                    seen.add(owners)
                    yield owners


def assign(part_values, R, c, K, blobs, *, dirs=None, refit: bool = True) -> list:
    """Which blob of a photo is which part: every ordering (``_orderings``) scored against the parts as they
    stand, best first.

    ``part_values``: the parts in their order along the body, fitted from the other photos (leave this photo's
    own factors out, or its mistake is already in them). ``blobs``: each blob's pixels (N x 2), in any order;
    they are ordered along the picture here. For each ordering the photo's camera is fitted again from
    ``(R, c)`` (``refit``), so a camera pulled off by a wrong assignment does not hide the right one. Returns
    ``[{"owners": [part index per blob, in the order given], "rmsPx", "R", "c"}, ...]``.

    A best ordering far below the second (half its error or less) is safe to take; two close ones need a person
    or another photo."""
    from scipy.optimize import least_squares
    from tools.factorgraph import lm
    dirs = directions(16) if dirs is None else np.asarray(dirs, dtype=np.float64)
    blobs = [np.asarray(b, dtype=np.float64) for b in blobs]
    centres = np.array([b.mean(axis=0) for b in blobs])
    axis = np.linalg.svd(centres - centres.mean(axis=0))[2][0] if len(blobs) > 1 else np.array([1.0, 0.0])
    order = np.argsort(centres @ axis)
    R, c = np.asarray(R, dtype=np.float64), np.asarray(c, dtype=np.float64)
    far = 2.0 * max(K[0][0], K[1][1])

    def score(owners, evals):
        reach = {}
        for b, j in zip(order, owners):                          # two blobs of one part reach as one
            reach[j] = np.maximum(reach.get(j, -np.inf), observed_support(blobs[b], dirs))

        def err(d):
            Rd, cd = lm.retract("pose", (R, c), d)
            e = np.concatenate([support(part_values[j], Rd, cd, K, dirs) - y for j, y in reach.items()])
            return np.where(np.isfinite(e), e, far)
        d = np.zeros(6)
        if evals:
            d = least_squares(err, d, loss="soft_l1", f_scale=4.0, x_scale=[1e-3] * 3 + [1.0] * 3, max_nfev=evals).x
        Rd, cd = lm.retract("pose", (R, c), d)
        given = [0] * len(blobs)
        for b, j in zip(order, owners):
            given[b] = int(j)
        return {"owners": given, "rmsPx": float(np.sqrt(np.mean(err(d) ** 2))), "R": Rd.tolist(), "c": cd.tolist()}

    # a short fit of every ordering, then a full one of the best few
    out = sorted((score(o, 6 if refit else 0) | {"_o": o} for o in _orderings(len(blobs), len(part_values))),
                 key=lambda r: r["rmsPx"])
    if refit:
        out = sorted([score(r["_o"], 60) | {"_o": r["_o"]} for r in out[:6]] + out[6:], key=lambda r: r["rmsPx"])
    for r in out:
        del r["_o"]
    return out


def _numeric(err, vals, kinds, steps=(1e-6, 1e-5)) -> list:
    """Central-difference Jacobians of ``err(vals)``: a pose moves on its tangent (rad, m), a vector by entry."""
    from tools.factorgraph import lm
    out = []
    for i, (v, kind) in enumerate(zip(vals, kinds)):
        n = lm.dim(kind, v)
        J = np.zeros((len(err(vals)), n))
        for k in range(n):
            d = np.zeros(n)
            d[k] = steps[0] if kind == "pose" and k < 3 else steps[1]
            hi = [*vals[:i], lm.retract(kind, v, d), *vals[i + 1:]]
            lo = [*vals[:i], lm.retract(kind, v, -d), *vals[i + 1:]]
            J[:, k] = (err(hi) - err(lo)) / (2 * d[k])
        out.append(J)
    return out


def _factor(err, kinds):
    def fn(vals, with_jac):
        e = err(vals)
        return e, (_numeric(err, vals, kinds) if with_jac else None)
    return fn


def _support_fn(f):
    dirs = np.asarray(f.measurement["dirs"], dtype=np.float64)
    reach = np.asarray(f.measurement["reach"], dtype=np.float64)
    far = 2.0 * max(f.K[0][0], f.K[1][1])                        # nothing of the part shows: far off, no slope

    def err(vals):
        part, (R, c) = vals
        e = support(part, R, c, f.K, dirs) - reach
        return np.where(np.isfinite(e), e, far)
    return _factor(err, ("vec", "pose"))


def _outline_fn(f):
    pts = np.asarray(f.measurement["points"], dtype=np.float64)

    def err(vals):
        part, (R, c) = vals
        return clearance(part, R, c, f.K, pts)
    return _factor(err, ("vec", "pose"))


def _horizon_fn(f):
    pts = np.asarray(f.measurement["points"], dtype=np.float64)
    earth = bool(f.measurement.get("earth", False))
    return _factor(lambda vals: horizon_error(vals[0][0], vals[0][1], f.K, pts, earth=earth), ("pose",))


def _line_fn(f):
    pts = np.asarray(f.measurement["points"], dtype=np.float64)

    def err(vals):
        part, (R, c), off = vals
        return clearance(part, R, c, f.K, pts) - off[0]
    return _factor(err, ("vec", "pose", "vec"))


def _line_prior_fn(f):
    mean = float(f.measurement["mean"])
    return lambda vals, with_jac: (np.atleast_1d(vals[0]) - mean, [np.ones((1, 1))] if with_jac else None)


def thin(points, correlation_px: float) -> np.ndarray:
    """A line's rows: one per ``correlation_px`` of its length, at the middles of equal pieces along it, read off
    the line itself (interpolated along its points, in order). A line shorter than two lengths gives two rows."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("a line has two points or more")
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if s[-1] <= 0:
        raise ValueError("a line of no length")
    n = max(2, int(s[-1] // float(correlation_px)))
    at = (np.arange(n) + 0.5) * s[-1] / n
    return np.stack([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])], axis=1)


def add_line(graph, *, id: str, part: str, camera: str, K, points, source: str, kind: str, trace_file: str,
             stretch: str, drawing: str | None = None, cal: dict | None = None, sigma_point_px: float | None = None,
             value: float | None = None, sigma: dict | None = None, sigma_reason: str | None = None) -> dict:
    """One line into the graph: its ``line_offset`` node ``<id>/offset``, its ``outline_line`` factor ``id`` and
    the offset's prior ``<id>/prior``. ``source`` is ``person``, ``agent`` or ``snap``; ``kind`` the kind of edge.
    The figures are the source's (``sources.entry``); ``sigma_point_px`` only to pass a snapped row's own sigma
    (the snap's calibration widened by what the looker said of the edge). ``sigma`` (``{"sigmaPointPx",
    "sigmaLinePx"}``, either or both) and ``sigma_reason``: the agent's own figures over the defaults (spec D4,
    ``sources.resolve``: refused without a reason, or for an agent or detector at or below a person's). Both
    factors record ``sigmaFrom`` and the reason in their measurement. Returns what was added, the rows before and
    after thinning, and the sigma row for the result (``sigma``)."""
    from tools.factorgraph import graph as G
    from . import sources
    e = sources.resolve(source, kind, cal, sigma=sigma, sigma_reason=sigma_reason)
    pts = np.asarray(points, dtype=np.float64)
    kept = thin(pts, e["correlationPx"])
    sig = float(sigma_point_px) if sigma_point_px is not None and not (sigma or {}).get("sigmaPointPx") \
        else e["sigmaPointPx"]
    said = {"sigmaFrom": e["sigmaFrom"], **({"sigmaReason": e["sigmaReason"]} if e["sigmaFrom"] == "agent" else {})}
    derived = [trace_file, stretch] + ([drawing] if drawing else [])
    oid = f"{id}/offset"
    graph.add_node(G.Node(oid, "line_offset", [id], {"v": [e["biasPx"] if value is None else float(value)]}))
    f = G.Factor(id, "outline_line", [part, camera, oid],
                 {"points": kept.tolist(), "source": source, "edgeKind": kind, **said}, sig,
                 f"{e['basis']}; one row per {e['correlationPx']:g} px", K=[list(map(float, r)) for r in np.asarray(K)],
                 kernel="huber", kind=e["factorKind"], derived_from=derived)
    prior = G.Factor(f"{id}/prior", "line_offset_prior", [oid], {"mean": e["biasPx"], **said}, e["sigmaLinePx"],
                     e["basis"], derived_from=derived)
    graph.add_factor(f)
    graph.add_factor(prior)
    return {"factor": f.id, "offset": oid, "prior": prior.id, "rowsBefore": int(len(pts)), "rowsAfter": int(len(kept)),
            "kind": e["factorKind"], "sigma": sources.as_result_row(e | {"sigmaPointPx": sig})}


def add_snapped(graph, snapped: dict, *, parts: dict, camera: str, K, trace_file: str, cal: dict | None = None,
                far_px: dict | None = None, prefix: str | None = None, sigmas: list | None = None) -> dict:
    """Every stretch of a snapped trace (``tools.survey.trace.snap``) that entered the graph, as one line each:
    the source that measured it (``measuredBy``), its found points, its sigma. ``parts``: owner -> part node id.
    ``far_px`` (optional, per ``"drawn"`` / ``"snapped"``): a line whose median clearance at the graph's present
    values lies further than this from its part is left out, ``far from every part`` with its distance.
    ``sigmas``: the agent's sigma table (``sources.check_sigmas``, the result's ``sigmas``); the row for a line's
    source, kind and photo (``sources.pick``) is put over the defaults, with its reason.
    Returns ``{"lines": [...], "unused": [...]}`` in the contract's ``unused`` shape."""
    from . import sources
    from tools.factorgraph import graph as G
    rows: dict = {}
    for r in snapped["points"]:
        if r.get("inGraph"):
            rows.setdefault(r["stretchId"], []).append(r)
    info = {s["id"]: s for s in snapped.get("stretches", [])}
    lines, unused = [], []
    for sid, rs in rows.items():
        by = rs[0]["measuredBy"]
        owner = rs[0]["owner"]
        if owner not in parts:
            raise ValueError(f"stretch {sid}: its owner {owner!r} is not a part of the graph ({sorted(parts)})")
        pts = np.asarray([r["found"] for r in rs], dtype=np.float64)
        if far_px:
            node = graph.nodes[parts[owner]]
            cam = G.node_value(graph.nodes[camera])
            d = float(np.median(np.abs(clearance(G.node_value(node), cam[0], cam[1], K, pts))))
            gate = far_px.get("snapped" if by == "snap" else "drawn")
            if gate is not None and d > gate:
                unused.append({"ref": sid, "what": "stretch", "why": "far from every part", "distancePx": round(d, 1)})
                continue
        lid = f"{prefix or snapped.get('photo') or camera}/{sid}"
        row = sources.pick(sigmas, by, rs[0]["kind"], snapped.get("photo"))
        own = {k: row[k] for k in ("sigmaPointPx", "sigmaLinePx") if k in row} if row and row["from"] == "agent" else None
        lines.append(add_line(graph, id=lid, part=parts[owner], camera=camera, K=K, points=pts, source=by,
                              kind=rs[0]["kind"], trace_file=trace_file, stretch=sid,
                              drawing=(info.get(sid) or {}).get("drawing"), cal=cal,
                              sigma_point_px=rs[0]["sigmaPx"] if by == "snap" else None, sigma=own,
                              sigma_reason=row.get("reason") if own else None) | {"stretch": sid})
    return {"lines": lines, "unused": unused}


def add_point(graph, feature: dict, *, camera: str, point: str, K, trace_file: str, cal: dict | None = None):
    """A typed point (a trace's ``corner`` or ``tip`` feature) as a ``reprojection`` on ``camera`` and the 3D point
    node ``point``, with its source's point sigma: only where no tool measures it. An agent's is ``uncalibrated``
    unless its source is measured."""
    from tools.factorgraph import graph as G
    from . import sources
    src = feature.get("source", "agent")
    kinds = sources.MEASURED_KINDS
    cal = sources.load() if cal is None else cal
    # a point has no kind of edge: the source's widest point sigma over the kinds
    e = max((sources.entry(src, k, cal) for k in kinds), key=lambda x: x["sigmaPointPx"])
    f = G.Factor(f"{feature['id']}@{camera}", "reprojection", [camera, point], list(map(float, feature["px"])),
                 e["sigmaPointPx"], f"source {src}, a typed {feature['kind']}: {e['basis']}",
                 K=[list(map(float, r)) for r in np.asarray(K)], kind=e["factorKind"],
                 derived_from=[trace_file, feature["id"]])
    graph.add_factor(f)
    return f


def surface_gap(part, points) -> np.ndarray:
    """Each point's distance (m) to the part's skin: positive outside the body, negative inside."""
    P, r = balls(part)
    x = np.atleast_2d(np.asarray(points, dtype=np.float64))
    return (np.linalg.norm(x[:, None, :] - P[None, :, :], axis=2) - r[None, :]).min(axis=1)


def place(pose, template, height: float) -> np.ndarray:
    """The template's points (N x 3, the object ``height`` tall, standing at the origin) at a ``ground_pose``."""
    x, y, yaw, h = np.asarray(pose, dtype=np.float64)
    a = np.radians(yaw)
    c, s = np.cos(a), np.sin(a)
    return np.asarray(template, dtype=np.float64) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) * (h / height) + [x, y, 0]


def _object_fn(f):
    m = f.measurement
    dirs = np.asarray(m["dirs"], dtype=np.float64)
    reach = np.asarray(m["reach"], dtype=np.float64)
    template, height = np.asarray(m["template"], dtype=np.float64), float(m["height"])
    K = np.asarray(f.K, dtype=np.float64)

    def err(vals):
        pose, (R, c) = vals
        q = (place(pose, template, height) - c) @ R
        pix = q[:, :2] / np.maximum(q[:, 2:], 1e-6) * [K[0, 0], K[1, 1]] + K[:2, 2]
        return (pix @ dirs.T).max(axis=0) - reach
    return _factor(err, ("vec", "pose"))


def _linear_fn(f):
    A = np.atleast_2d(np.asarray(f.measurement["A"], dtype=np.float64))
    b = np.atleast_1d(np.asarray(f.measurement["b"], dtype=np.float64))
    return lambda vals, with_jac: (A @ vals[0] - b, [A] if with_jac else None)


def solid(part, *, n: int = 49, segments: int = 48):
    """The part above the ground as one closed mesh: vertices (m) and triangles."""
    from itertools import pairwise

    from manifold3d import Manifold, OpType
    P, r = balls(part, n)
    spheres = [Manifold.sphere(float(rad), segments).translate([float(v) for v in p]) for p, rad in zip(P, r)]
    body = Manifold.batch_boolean([Manifold.batch_hull([a, b]) for a, b in pairwise(spheres)], OpType.Add)
    body = body.trim_by_plane((0.0, 0.0, 1.0), 0.0)
    if body.volume() <= 0:
        raise ValueError("no part of it is above the ground")
    m = body.to_mesh()
    return np.asarray(m.vert_properties, dtype=np.float64)[:, :3], np.asarray(m.tri_verts, dtype=np.int64)


def lite_step_mesh(part, *, color: str = "#9b9fa5"):
    """The part as a Lite-STEP ``Mesh`` (integer millimetres), for a model script's element."""
    from lite_step.models import Mesh, Point
    V, F = solid(part)
    pts = [Point(x=int(round(x * 1000)), y=int(round(y * 1000)), z=int(round(z * 1000))) for x, y, z in V]
    return Mesh(vertices=pts, faces=[tuple(map(int, f)) for f in F], is_watertight=True, color=color)


def _prior_fn(f):
    value = np.asarray(f.measurement["value"], dtype=np.float64)
    return lambda vals, with_jac: (vals[0] - value, [np.eye(len(value))] if with_jac else None)


def register() -> None:
    """Add the part's node and factor types to the factor graph (safe to call again)."""
    from tools.factorgraph import graph as G
    G.register_node_type("arc_part", 11)
    rows = lambda key: (lambda f: len(f.measurement[key]))       # noqa: E731
    each = lambda key: (lambda f: np.arange(len(f.measurement[key])))   # noqa: E731
    #: {"dirs": [[dx, dy], ...] unit, "reach": [px, ...]}; nodes: arc_part, camera_pose; K on the factor
    G.register_factor_type("part_support", _support_fn, rows("reach"), groups=each("reach"))
    #: {"points": [[u, v], ...]}; nodes: arc_part, camera_pose; K on the factor
    G.register_factor_type("part_outline", _outline_fn, rows("points"), groups=each("points"))
    #: {"points": [[u, v], ...], "earth": bool}; node: camera_pose; K on the factor
    G.register_factor_type("horizon", _horizon_fn, rows("points"), groups=each("points"))
    #: {"value": [11 numbers]}; node: arc_part; sigma: one per number
    G.register_factor_type("part_prior", _prior_fn, 11, default_kind="regulariser")
    G.register_node_type("ground_pose", 4)
    #: {"template": [[x, y, z], ...], "height": m, "dirs", "reach"}; nodes: ground_pose, camera_pose; K on the factor
    G.register_factor_type("object_support", _object_fn, rows("reach"), groups=each("reach"))
    #: {"A": [[...]], "b": [...]}: A v - b over one vector node; say its kind (measurement, gauge, regulariser)
    G.register_factor_type("linear", _linear_fn, rows("b"))
    G.register_node_type("line_offset", 1)
    #: {"points": [[u, v], ...] (thinned), "source", "edgeKind"}; nodes: arc_part, camera_pose, line_offset; K on
    #: the factor; one group: the line
    G.register_factor_type("outline_line", _line_fn, rows("points"),
                           groups=lambda f: np.zeros(len(f.measurement["points"]), dtype=np.int64))
    #: {"mean": px}; node: line_offset; sigma: the source's sigmaLinePx
    G.register_factor_type("line_offset_prior", _line_prior_fn, 1, default_kind="prior")


register()
