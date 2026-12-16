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


#: How far (px) an edge point may lie from a part's predicted outline and still be given to it (spec B7, from the
#: L7 run): a snapped or detected point 26 px, a drawn line's point (a person's or an agent's) 40 px.
GATE_PX = {"snapped": 26.0, "drawn": 40.0}


def assign_points(part_values: dict, R, c, K, points, *, kind: str = "sky", source: str = "snapped",
                  owner: str | None = None, toward_sun=None, gate_px: float | None = None) -> dict:
    """Which part each edge point of one photo belongs to (spec B7): the part whose predicted edge of that kind
    (``edge_gap``: the outline, the ground ring, the cast shadow) is nearest, within the gate (``GATE_PX`` by
    ``source``: ``snapped`` for a snapped or detected point, ``drawn`` for a person's or an agent's line). A
    stretch's ``owner`` in the trace overrides the choice (the trace says which part is in front): every point
    goes to it, and only the gate applies. ``part_values``: part name -> its 11 numbers, as they stand.

    Returns ``{"owners": [name or None per point], "distancePx": [per point, to its part or to the nearest],
    "unused": [{"index", "why": "far from every part", "distancePx"}]}``. A point beyond the gate is not
    given to any part and says how far it was."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    if source not in GATE_PX:
        raise ValueError(f"source is one of {tuple(GATE_PX)} (the gate), not {source!r}")
    gate = float(GATE_PX[source] if gate_px is None else gate_px)
    names = [owner] if owner is not None else list(part_values)
    if owner is not None and owner not in part_values:
        raise ValueError(f"the owner {owner!r} is not one of the parts {sorted(part_values)}")
    D = np.stack([np.abs(edge_gap(kind, part_values[n], R, c, K, pts, toward_sun=toward_sun)) for n in names], axis=1)
    j = np.argmin(D, axis=1)
    d = D[np.arange(len(pts)), j]
    owners = [names[k] if dist <= gate else None for k, dist in zip(j, d)]
    unused = [{"index": int(i), "why": "far from every part", "distancePx": round(float(dist), 1)}
              for i, dist in enumerate(d) if dist > gate]
    return {"owners": owners, "distancePx": [round(float(x), 2) for x in d], "unused": unused}


def _numeric(err, vals, kinds) -> list:
    """Central-difference Jacobians of ``err(vals)`` (kept for scripts that called it; use
    ``tools.factorgraph.graph.numeric_factor``, which steps each node by its type)."""
    from tools.factorgraph import graph as G
    return G.numeric_factor(err, kinds)(vals, True)[1]


def _factor(err, kinds):
    """``tools.factorgraph.graph.numeric_factor`` (``kinds``: node types; ``"pose"``/``"vec"`` still taken)."""
    from tools.factorgraph import graph as G
    return G.numeric_factor(err, kinds)


def _support_fn(f):
    dirs = np.asarray(f.measurement["dirs"], dtype=np.float64)
    reach = np.asarray(f.measurement["reach"], dtype=np.float64)
    far = 2.0 * max(f.K[0][0], f.K[1][1])                        # nothing of the part shows: far off, no slope

    def err(vals):
        part, (R, c) = vals
        e = support(part, R, c, f.K, dirs) - reach
        return np.where(np.isfinite(e), e, far)
    return _factor(err, ("arc_part", "camera_pose"))


def _outline_fn(f):
    pts = np.asarray(f.measurement["points"], dtype=np.float64)

    def err(vals):
        part, (R, c) = vals
        return clearance(part, R, c, f.K, pts)
    return _factor(err, ("arc_part", "camera_pose"))


def _horizon_fn(f):
    pts = np.asarray(f.measurement["points"], dtype=np.float64)
    earth = bool(f.measurement.get("earth", False))
    return _factor(lambda vals: horizon_error(vals[0][0], vals[0][1], f.K, pts, earth=earth), ("camera_pose",))


def _line_fn(f):
    pts = np.asarray(f.measurement["points"], dtype=np.float64)

    def err(vals):
        part, (R, c), off = vals
        return clearance(part, R, c, f.K, pts) - off[0]
    return _factor(err, ("arc_part", "camera_pose", "line_offset"))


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
             value: float | None = None, sigma: dict | None = None, sigma_reason: str | None = None,
             sun: dict | None = None) -> dict:
    """One line into the graph: its ``line_offset`` node ``<id>/offset``, its ``outline_line`` factor ``id`` and
    the offset's prior ``<id>/prior``. ``source`` is ``person``, ``agent`` or ``snap``; ``kind`` the kind of edge.
    The figures are the source's (``sources.entry``); ``sigma_point_px`` only to pass a snapped row's own sigma
    (the snap's calibration widened by what the looker said of the edge). ``sigma`` (``{"sigmaPointPx",
    "sigmaLinePx"}``, either or both) and ``sigma_reason``: the agent's own figures over the defaults (spec D4,
    ``sources.resolve``: refused without a reason, or for an agent or detector at or below a person's). Both
    factors record ``sigmaFrom`` and the reason in their measurement. Returns what was added, the rows before and
    after thinning, and the sigma row for the result (``sigma``).

    The factor follows the kind of edge (B5): ``contact`` (where the part meets the ground) is a ``ground_line``,
    ``cast`` (the edge of the shadow the part casts on the ground) a ``shadow_line`` on the ``sun`` nodes
    (``{"heading", "clock", "geo"}``: node ids, and ``"when"``: the stated time), every other kind an
    ``outline_line``."""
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
    ftype, nodes, extra = "outline_line", [part, camera, oid], {}
    if kind == "contact":
        ftype = "ground_line"
    elif kind == "cast":
        if not sun or any(k not in sun for k in ("heading", "clock", "geo", "when")):
            raise ValueError(f"line {id}: a cast shadow's edge needs the sun's nodes: sun={{heading, clock, geo, when}}")
        ftype, nodes, extra = "shadow_line", [*nodes, sun["heading"], sun["clock"], sun["geo"]], {"when": sun["when"]}
    f = G.Factor(id, ftype, nodes,
                 {"points": kept.tolist(), "source": source, "edgeKind": kind, **extra, **said}, sig,
                 f"{e['basis']}; one row per {e['correlationPx']:g} px", K=[list(map(float, r)) for r in np.asarray(K)],
                 kernel="huber", kind=e["factorKind"], derived_from=derived)
    prior = G.Factor(f"{id}/prior", "line_offset_prior", [oid], {"mean": e["biasPx"], **said}, e["sigmaLinePx"],
                     e["basis"], derived_from=derived)
    graph.add_factor(f)
    graph.add_factor(prior)
    return {"factor": f.id, "offset": oid, "prior": prior.id, "rowsBefore": int(len(pts)), "rowsAfter": int(len(kept)),
            "kind": e["factorKind"], "sigma": sources.as_result_row(e | {"sigmaPointPx": sig})}


def add_snapped(graph, snapped: dict, *, parts: dict, camera: str, K, trace_file: str, cal: dict | None = None,
                far_px: dict | None = None, prefix: str | None = None, sigmas: list | None = None,
                sun: dict | None = None) -> dict:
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
            d = float(np.median(np.abs(edge_gap(rs[0]["kind"], G.node_value(node), cam[0], cam[1], K, pts,
                                                toward_sun=sun_vector(graph, sun) if sun else None))))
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
                              sigma_reason=row.get("reason") if own else None, sun=sun) | {"stretch": sid})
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


# -- a curved part's ground ring and cast shadow (spec "Pixel evidence by source", B5) ---------------------------
#
# Decided 2026-12-13 (open question 2): no part type of its own for a sphere. The limb (``outline_line`` on a
# ``sky``, ``ground`` or ``body`` stretch), the ground ring (``ground_line`` on a ``contact`` stretch) and the cast
# shadow (``shadow_line`` on a ``cast`` stretch) work on any curved part through its balls; a sphere is the
# one-ball case of ``arc_part`` (``sphere``, held so by ``add_one_ball``). Real geometry rarely has perfect
# spheres; a type only the test scenes would use is not built.

def sphere(centre, radius) -> list:
    """The one-ball ``arc_part``: its three centreline points at ``centre``, both radii ``radius``."""
    c = [float(v) for v in centre]
    return [*c, *c, *c, float(radius), float(radius)]


#: ``A v = 0`` for the one-ball case: the start and end centreline points at the middle one, the radii equal
ONE_BALL = np.zeros((7, 11))
for _i in range(3):
    ONE_BALL[_i, _i], ONE_BALL[_i, 3 + _i] = 1.0, -1.0
    ONE_BALL[3 + _i, 6 + _i], ONE_BALL[3 + _i, 3 + _i] = 1.0, -1.0
ONE_BALL[6, 9], ONE_BALL[6, 10] = 1.0, -1.0


def add_one_ball(graph, part: str, *, sigma: float = 1e-6) -> None:
    """Hold an ``arc_part`` node to one ball (a sphere, cut at the ground). A ``linear`` factor of kind
    ``gauge``: it removes the seven numbers the one-ball case does not have, and is counted so (a gauge's rows
    are taken off the unknowns, not added to the evidence), so the variance factor stays honest."""
    from tools.factorgraph import graph as G
    graph.add_factor(G.Factor(f"{part}/one-ball", "linear", [part], {"A": ONE_BALL.tolist(), "b": [0.0] * 7},
                              sigma, "the model: the part is one ball (a sphere)", kind="gauge"))


def _rays(R, c, K, pixels) -> np.ndarray:
    pix = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    d = np.c_[pix, np.ones(len(pix))] @ np.linalg.inv(np.asarray(K, dtype=np.float64)).T @ np.asarray(R).T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def surface_hit(part, R, c, K, pixels) -> np.ndarray:
    """Where each pixel's ray from the camera first meets the part (the union of its balls, above the ground):
    n x 3, NaN where it misses."""
    C, r = balls(part)
    d = _rays(R, c, K, pixels)                                   # n x 3
    oc = np.asarray(c, dtype=np.float64)[None, :] - C            # m x 3
    b = d @ oc.T                                                 # n x m
    cc = (oc * oc).sum(1) - r * r                                # m
    disc = b * b - cc[None, :]
    with np.errstate(invalid="ignore"):
        t = -b - np.sqrt(disc)
    t = np.where((disc >= 0) & (t > 0), t, np.inf)
    hit = np.asarray(c, dtype=np.float64)[None, :] + t.min(1)[:, None] * d
    # below the ground the body is cut: a first hit there is no hit on what is seen
    hit[~np.isfinite(t.min(1)) | (hit[:, 2] < 0)] = np.nan
    return hit


def tie_gap(part, Ra, ca, Ka, Rb, cb, Kb, a, b) -> np.ndarray:
    """Surface ties (B6): camera a's ray through each ``a`` pixel meets the part; that place seen from camera b,
    less the ``b`` pixel it was matched to. 2 rows a match (u, v; pixels). A ray that misses the part gives a large
    constant (``2 f``), with no slope: the match is on something else, and the gate says so."""
    X = surface_hit(part, Ra, ca, Ka, a)
    Kb = np.asarray(Kb, dtype=np.float64)
    q = (X - np.asarray(cb, dtype=np.float64)) @ np.asarray(Rb, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        pix = q[:, :2] / q[:, 2:] * [Kb[0, 0], Kb[1, 1]] + Kb[:2, 2]
    e = pix - np.asarray(b, dtype=np.float64)
    far = 2.0 * max(Kb[0, 0], Kb[1, 1])
    e[~np.isfinite(e).all(1) | (q[:, 2] <= 0)] = far
    return e.ravel()


def _tie_fn(f):
    a = np.asarray(f.measurement["a"], dtype=np.float64)
    b = np.asarray(f.measurement["b"], dtype=np.float64)
    Kb = np.asarray(f.measurement["Kb"], dtype=np.float64)

    def err(vals):
        part, (Ra, ca), (Rb, cb) = vals
        return tie_gap(part, Ra, ca, f.K, Rb, cb, Kb, a, b)
    return _factor(err, ("arc_part", "camera_pose", "camera_pose"))


def _on_ground(R, c, K, pixels) -> tuple[np.ndarray, np.ndarray]:
    """Where each pixel's ray meets the ground (z = 0), and whether it does (in front of the camera)."""
    d = _rays(R, c, K, pixels)
    c = np.asarray(c, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -c[2] / d[:, 2]
    ok = np.isfinite(t) & (t > 0)
    return c + np.where(ok, t, 0.0)[:, None] * d, ok


def _signed_px(R, c, K, pixels, X, Y, e) -> np.ndarray:
    """``e``'s sign times how far (px) the pixel lies from ``Y``'s picture: a ground gap measured in the photo."""
    K = np.asarray(K, dtype=np.float64)
    q = (np.asarray(Y) - np.asarray(c)) @ np.asarray(R)
    with np.errstate(divide="ignore", invalid="ignore"):
        pix = q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
    out = np.sign(e) * np.linalg.norm(pix - np.atleast_2d(np.asarray(pixels, dtype=np.float64)), axis=1)
    return np.where(q[:, 2] > 0, out, np.nan)


def ground_gap(part, R, c, K, pixels) -> np.ndarray:
    """Each pixel's distance (px) to where the part meets the ground, read where the pixel's ray meets the ground:
    positive outside the part's footprint, negative inside. The footprint is the union of the circles the ground
    cuts from the balls; the pixel's ground point is moved to the nearest footprint edge and that point's picture
    is measured from the pixel. A ray that misses the ground, or a part that does not reach it, is far off."""
    P, r = balls(part)
    far = 2.0 * float(np.asarray(K)[0][0])
    X, ok = _on_ground(R, c, K, pixels)
    rho2 = r * r - P[:, 2] ** 2
    cut = rho2 > 0
    if not cut.any():
        return np.full(len(X), far)
    Pc, rho = P[cut, :2], np.sqrt(rho2[cut])
    v = X[:, None, :2] - Pc[None, :, :]                             # pixels x balls x 2
    dist = np.linalg.norm(v, axis=2)
    d = dist - rho[None, :]
    j = np.argmin(d, axis=1)
    rows = np.arange(len(X))
    e = d[rows, j]
    u = v[rows, j] / np.maximum(dist[rows, j], 1e-12)[:, None]
    Y = np.c_[Pc[j] + rho[j][:, None] * u, np.zeros(len(X))]
    out = _signed_px(R, c, K, pixels, X, Y, e)
    return np.where(ok & np.isfinite(out), out, far)


def shadow_gap(part, R, c, K, pixels, toward_sun) -> np.ndarray:
    """Each pixel's distance (px) to the edge of the shadow the part casts on the ground, read where the pixel's
    ray meets the ground: positive on the lit side, negative in the shadow. A ground point is in a ball's shadow
    when its line toward the sun passes within the ball's radius of the centre (the ball between it and the sun).
    The gap in metres is moved along its own gradient on the ground to the edge (first order), and that point's
    picture is measured from the pixel."""
    P, r = balls(part)
    s = np.asarray(toward_sun, dtype=np.float64)
    s = s / np.linalg.norm(s)
    far = 2.0 * float(np.asarray(K)[0][0])
    X, ok = _on_ground(R, c, K, pixels)
    w = P[None, :, :] - X[:, None, :]                              # pixels x balls x 3
    along = w @ s
    perp = w - along[..., None] * s
    dist = np.linalg.norm(perp, axis=2)
    d = np.where(along > 0, dist - r[None, :], np.inf)
    j = np.argmin(d, axis=1)
    rows = np.arange(len(X))
    e = d[rows, j]
    grad = -perp[rows, j] / np.maximum(dist[rows, j], 1e-12)[:, None]       # d(dist)/dX
    g = grad[:, :2]
    g2 = np.maximum((g * g).sum(axis=1), 1e-12)
    Y = np.c_[X[:, :2] - (np.where(np.isfinite(e), e, 0.0) / g2)[:, None] * g, np.zeros(len(X))]
    out = _signed_px(R, c, K, pixels, X, Y, e)
    return np.where(ok & np.isfinite(e) & np.isfinite(out), out, far)


def _ground_line_fn(f):
    pts = np.asarray(f.measurement["points"], dtype=np.float64)

    def err(vals):
        part, (R, c), off = vals
        return ground_gap(part, R, c, f.K, pts) - off[0]
    return _factor(err, ("arc_part", "camera_pose", "line_offset"))


def _shadow_line_fn(f):
    from tools.factorgraph import sun as SUN
    pts = np.asarray(f.measurement["points"], dtype=np.float64)
    when = f.measurement["when"]

    def err(vals):
        part, (R, c), off, heading, clock, geo = vals
        az, el = SUN.position(float(geo[0]), float(geo[1]), when, float(clock[0]))
        return shadow_gap(part, R, c, f.K, pts, SUN.toward_sun(az, el, float(heading[0]))) - off[0]
    return _factor(err, ("arc_part", "camera_pose", "line_offset", "heading", "clock", "geo"))


def sun_vector(graph, sun: dict) -> np.ndarray:
    """Toward the sun in the project frame, at the graph's present heading, clock and place (``sun``: their node
    ids and ``when``)."""
    from tools.factorgraph import graph as G
    from tools.factorgraph import sun as SUN
    h, clk, geo = (G.node_value(graph.nodes[sun[k]]) for k in ("heading", "clock", "geo"))
    az, el = SUN.position(float(geo[0]), float(geo[1]), sun["when"], float(clk[0]))
    return SUN.toward_sun(az, el, float(h[0]))


def edge_gap(kind: str, part, R, c, K, pixels, *, toward_sun=None) -> np.ndarray:
    """Each pixel's distance (px) to the part's edge of that kind: ``ground_gap`` for ``contact``, ``shadow_gap``
    for ``cast`` (needs ``toward_sun``), ``clearance`` for the rest."""
    if kind == "contact":
        return ground_gap(part, R, c, K, pixels)
    if kind == "cast":
        if toward_sun is None:
            raise ValueError("a cast shadow's gap needs the sun's direction")
        return shadow_gap(part, R, c, K, pixels, toward_sun)
    return clearance(part, R, c, K, pixels)


# -- seeds: a ball's tangent cone from its limb ----------------------------------------------------------------------

def cone_from_points(K, pixels) -> dict:
    """The tangent cone of a ball from pixels on its limb (a traced or snapped ``sky`` stretch): its axis (a unit
    ray in the camera's frame) and half-angle, fitted so every pixel's ray grazes the cone. ``q`` is the axis
    times ``1 / sin(half-angle)``: the ball's centre over its radius, in the camera's frame."""
    from scipy.optimize import least_squares
    d = _rays(np.eye(3), np.zeros(3), K, pixels)
    f = float(np.asarray(K)[0][0])
    a0 = d.mean(axis=0)
    a0 /= np.linalg.norm(a0)
    ang0 = float(np.mean(np.arccos(np.clip(d @ a0, -1, 1))))
    q0 = a0 / np.sin(max(ang0, 1e-3))

    def err(q):
        n = np.linalg.norm(q)
        return (np.linalg.norm(np.cross(d, q), axis=1) - 1.0) * f / np.sqrt(max(n * n - 1.0, 1e-9))
    q = least_squares(err, q0, loss="soft_l1", f_scale=2.0).x
    n = float(np.linalg.norm(q))
    return {"q": q.tolist(), "axis": (q / n).tolist(), "halfAngleDeg": float(np.degrees(np.arcsin(1.0 / n))),
            "rmsPx": float(np.sqrt(np.mean(err(q) ** 2)))}


def cone_vote(image, K, radius_px, *, step_px: float = 3.0, keep: float = 1.3) -> dict | None:
    """A ball's tangent cone found without a trace (a detector, for a seed only; lifted from the L4 runs, which
    both wrote it): Canny edges vote for a circle centre at each radius in ``radius_px`` (lo, hi), along each
    edge's gradient; the best few centres are refined as cones (``cone_from_points`` on the edges within a
    shrinking band that face the centre). Returns the cone with the most supporting edges and their count, or
    None. Its pixels never enter the graph: seed the part, then trace."""
    import cv2
    img = np.asarray(image) if not isinstance(image, (str, bytes)) else cv2.imread(str(image))
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    b = cv2.GaussianBlur(grey, (5, 5), 1)
    y, x = np.where(cv2.Canny(b, 30, 65) > 0)
    if len(x) < 25:
        return None
    p = np.c_[x, y].astype(np.float64) + 0.5                       # pixel centres, corner convention
    gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0)[y, x], cv2.Sobel(b, cv2.CV_32F, 0, 1)[y, x]
    g = np.c_[gx, gy] / np.maximum(np.hypot(gx, gy), 1e-9)[:, None]
    h_img, w_img = grey.shape
    K = np.asarray(K, dtype=np.float64)
    scores = []
    for rad in np.arange(radius_px[0], radius_px[1], step_px):
        for sign in (1, -1):
            hst, _, _ = np.histogram2d(*(p + sign * g * rad).T, bins=(max(w_img // 8, 1), max(h_img // 8, 1)),
                                       range=((0, w_img), (0, h_img)))
            i, j = np.unravel_index(hst.argmax(), hst.shape)
            scores.append((hst[i, j], (i + 0.5) * 8, (j + 0.5) * 8, rad))
    best = None
    for _, u, v, rad in sorted(scores, reverse=True)[:14]:
        near = np.abs(np.linalg.norm(p - [u, v], axis=1) - rad)
        for band in (12.0, 7.0, 4.0, 2.0, keep):
            facing = np.abs(np.sum((p - [u, v]) / np.maximum(np.linalg.norm(p - [u, v], axis=1), 1e-9)[:, None] * g, axis=1)) > 0.94
            m = (near < band) & facing
            if m.sum() < 25:
                break
            cone = cone_from_points(K, p[m])
            ax = np.asarray(cone["axis"])
            centre = K @ ax
            u, v = centre[:2] / centre[2]
            rad = K[0, 0] * np.tan(np.radians(cone["halfAngleDeg"]))
            near = np.abs(np.linalg.norm(p - [u, v], axis=1) - rad)
        else:
            if best is None or m.sum() > best["edges"]:
                best = {**cone, "edges": int(m.sum())}
    return best


def ball_seed(cones: list, cameras: list) -> dict:
    """A ball from its tangent cones in two or more photos with known cameras (``(R, c)`` each, ``R`` camera to
    world): the centre where the cones' axes pass nearest each other, the radius from each cone's half-angle at
    that distance (their median). Returns ``{"centre", "radius", "part"}`` (``part``: ``sphere``)."""
    A, b, axes = np.zeros((3, 3)), np.zeros(3), []
    for cone, (R, c) in zip(cones, cameras):
        a = np.asarray(R, dtype=np.float64) @ np.asarray(cone["axis"], dtype=np.float64)
        a /= np.linalg.norm(a)
        M = np.eye(3) - np.outer(a, a)
        A += M
        b += M @ np.asarray(c, dtype=np.float64)
        axes.append((a, np.asarray(c, dtype=np.float64), np.radians(cone["halfAngleDeg"])))
    centre = np.linalg.solve(A, b)
    radius = float(np.median([np.linalg.norm(centre - c) * np.sin(h) for _, c, h in axes]))
    return {"centre": centre.tolist(), "radius": radius, "part": sphere(centre, radius)}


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
    return _factor(err, ("ground_pose", "camera_pose"))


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
    line = lambda f: np.zeros(len(f.measurement["points"]), dtype=np.int64)     # noqa: E731
    #: {"points" (thinned), "source", "edgeKind": "contact"}; nodes: arc_part, camera_pose, line_offset; one group
    G.register_factor_type("ground_line", _ground_line_fn, rows("points"), groups=line)
    #: {"points" (thinned), "source", "edgeKind": "cast", "when": ISO time}; nodes: arc_part, camera_pose,
    #: line_offset, heading, clock, geo; one group
    G.register_factor_type("shadow_line", _shadow_line_fn, rows("points"), groups=line)
    #: {"a": [[u, v], ...], "b": [[u, v], ...], "Kb", "method"}; nodes: arc_part, camera a, camera b; K (camera
    #: a's) on the factor; each match a group of 2 rows (tools/survey/ties.py)
    G.register_factor_type("surface_tie", _tie_fn, lambda f: 2 * len(f.measurement["a"]),
                           groups=lambda f: np.repeat(np.arange(len(f.measurement["a"])), 2))


register()
