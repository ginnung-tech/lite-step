"""The staged alignment's evidence in the factor graph (contract ``factor-graph`` 1.1; spec "Camera models and
staged alignment", stages 1 and 2).

Factor types registered here:

- ``place_region``: the distance from a camera's centre to a region, 0 inside (metres). Shapes ``sphere`` (a
  horizontal distance when its centre has two numbers), ``z_band``, ``polygon`` (extruded), ``surface`` (a
  ``standing`` layer's surfaces lifted by a band) and ``excluded`` (how deep the centre is inside the layer's
  solids). With ``frame: "geo"`` the nodes are camera, heading, geo and the region's coordinates are latitude,
  longitude (and height).
- ``line_of_sight``: per measured point, how deep the line from the camera to it runs inside geometry that may
  block it (metres). Only complete, standing, opaque and verified geometry cuts; the rest shades
  (``SHADE_SIGMA_FACTOR``, at most ``SHADE_CAP_SIGMAS`` per row).
- ``rotation_prior``: a camera's heading, pitch and roll (XMP GPano's angles of the view axis), in degrees.
- ``stated_pose``: a camera stated whole in a viewer's frame, through a ``source_frame`` node (7 numbers, as a
  ``run_tie``: ``project = exp(s) R(w) p + t``).
- ``rig_offset``: two cameras of one rig (a dual-fisheye camera's lenses, a 360 video's frames through one rig), the
  second's rotation and centre in the first's frame as the rig's own calibration states them (``R = R1^T R2``,
  ``c = R1^T (c2 - c1)``); sigma ``[rotation rad, centre m]``. Each lens keeps its own calibration.
- ``scale_gauge``: a relative frame's unit, the distance between two cameras' centres (kind ``gauge``); added by
  ``alignment.relative_scale`` when no evidence states a length.

``focal_prior`` (a camera calibration's focal length) is solved in ``graph.solve``: a calibration it names is a
free unknown there, and the reprojections through that calibration follow it.

A ``standing`` layer (contract ``layers`` 1.7) is loaded once per solve with ``load_standing``; a factor naming one
that is not loaded is refused, loudly.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date as Date
from pathlib import Path

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import lm, runs

#: A shading item (incomplete, transparent, unverified, or not known to stand at the photo's date) lowers the
#: likelihood but never removes a candidate: its depth is weighed with the factor's sigma times this.
SHADE_SIGMA_FACTOR = 10.0
#: samples along a line of sight (the deepest one counts)
SIGHT_SAMPLES = 96
#: a line's ends left out, metres (at most 2 % of it): a point on a wall is not inside the wall. A fixed length, so a
#: camera 10 m inside a block is not left out of a 500 m line
SIGHT_END_M = 0.25
#: a shading row's most, in its factor's sigmas: shading lowers the likelihood but never removes a candidate (a
#: 20 m incomplete block would otherwise weigh 40 sigma)
SHADE_CAP_SIGMAS = 1.0
SURFACE_USES = ("terrain", "street", "roof", "terrace", "deck", "bridge", "floor", "water")
SIGHTS = ("opaque", "transparent", "unknown")


# -- the standing layer ------------------------------------------------------------------------------------------

@dataclass
class Item:
    id: str
    kind: str                     # "surface" | "solid"
    geometry: dict
    source: str
    accuracy: float
    complete: bool
    start: Date | None
    end: Date | None
    sight: str
    verified: bool = False
    use: str | None = None
    #: a planar polygon's fit: z = a x + b y + c
    plane: tuple | None = None
    #: a solid's bounding box (lo, hi), made on first use (``_box``): a line that misses it is not inside it
    box: tuple | None = None


@dataclass
class Standing:
    name: str
    items: dict[str, Item] = field(default_factory=dict)

    def surfaces(self, ids) -> list[Item]:
        return [self._get(i, "surface") for i in ids]

    def solids(self, ids) -> list[Item]:
        return [self._get(i, "solid") for i in ids]

    def _get(self, i: str, kind: str) -> Item:
        it = self.items.get(i)
        if it is None or it.kind != kind:
            raise ValueError(f"standing layer {self.name}: no {kind} {i!r}")
        return it


_LOADED: dict[str, Standing] = {}


class StandingError(ValueError):
    """A standing layer refused at ``path`` (the dotted path contract ``layers`` names)."""

    def __init__(self, name: str, path: str, reason: str):
        super().__init__(f"{name}: {path}: {reason}")
        self.path, self.reason = path, reason


def check_standing(doc: dict) -> dict | None:
    """``{"path", "reason"}`` of the first refusal of a ``standing.json``, or None when it is taken."""
    try:
        parse_standing(doc, "standing.json")
    except StandingError as e:
        return {"path": e.path, "reason": e.reason}
    return None


def _date(v, where: str) -> Date | None:
    if v is None:
        return None
    try:
        return Date.fromisoformat(v)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: {v!r} is not a date YYYY-MM-DD") from None


def _transform(path: Path):
    """The similarity of the layer record beside ``standing.json`` (identity when there is none)."""
    rec = path.parent / "layer.json"
    if not rec.exists():
        return 1.0, np.eye(3), np.zeros(3)
    t = json.loads(rec.read_text(encoding="utf-8"))["transform"]
    return float(t["scale"]), np.asarray(t["rotation"], float), np.asarray(t["translation"], float)


def parse_standing(doc: dict, name: str, transform=(1.0, np.eye(3), np.zeros(3))) -> Standing:
    """A ``standing.json`` 1.0 document as a ``Standing``, its coordinates taken to the model's frame. Refuses what
    contract ``layers`` 1.7 refuses, naming the path."""
    if doc.get("standing") != "1.0":
        raise StandingError(name, "standing", f"an unsupported version {doc.get('standing')!r}")
    s, Rt, tt = transform
    if abs(s - 1.0) > 1e-12 or np.abs(Rt - np.eye(3)).max() > 1e-12:
        if np.abs(Rt[2] - [0, 0, 1]).max() > 1e-9:
            raise StandingError(name, "transform", "a standing layer is turned about z only (its heights are heights)")

    def xyz(p):
        return s * Rt @ np.asarray(p, float) + tt

    def xy(p):
        return (s * Rt[:2, :2] @ np.asarray(p, float) + tt[:2])

    out = Standing(name)
    surface_ids = {x["id"] for x in doc.get("surfaces", [])}
    for kind, key in (("surface", "surfaces"), ("solid", "solids")):
        for i, x in enumerate(doc.get(key, [])):
            where = f"{key}[{i}]"
            for k in ("id", "geometry", "source", "accuracyM", "complete", "from", "to", "sight"):
                if k not in x:
                    raise StandingError(name, f"{where}.{k}", "is required")
            if not isinstance(x["source"], str) or not x["source"]:
                raise StandingError(name, f"{where}.source", "is required")
            if x["id"] in out.items:
                raise StandingError(name, f"{where}.id", f"{x['id']!r} twice")
            if not float(x["accuracyM"]) > 0:
                raise StandingError(name, f"{where}.accuracyM", "must be above 0")
            if x["sight"] not in SIGHTS:
                raise StandingError(name, f"{where}.sight", f"{x['sight']!r} is not one of {SIGHTS}")
            try:
                start = _date(x["from"], "from")
            except ValueError as e:
                raise StandingError(name, f"{where}.from", str(e)) from None
            try:
                end = _date(x["to"], "to")
            except ValueError as e:
                raise StandingError(name, f"{where}.to", str(e)) from None
            if start and end and end < start:
                raise StandingError(name, f"{where}.to", "is before its from")
            g = dict(x["geometry"])
            plane = None
            if kind == "surface":
                if x.get("use") not in SURFACE_USES:
                    raise StandingError(name, f"{where}.use", f"{x.get('use')!r} is not one of {SURFACE_USES}")
                if "polygon" in g:
                    P = np.array([xyz(p) for p in g["polygon"]])
                    if len(P) < 3:
                        raise StandingError(name, f"{where}.geometry.polygon", "needs 3 points or more")
                    A = np.c_[P[:, :2], np.ones(len(P))]
                    plane = tuple(np.linalg.lstsq(A, P[:, 2], rcond=None)[0])
                    g = {"polygon": P}
                else:
                    raise StandingError(name, f"{where}.geometry", "only a polygon surface is read yet (a mesh is not)")
            else:
                if x.get("verified") is None:
                    raise StandingError(name, f"{where}.verified", "is required")
                if x["sight"] == "opaque" and not x["verified"]:
                    raise StandingError(name, f"{where}.sight", "an opaque solid must be verified")
                if "prism" in g:
                    o = np.array([xy(p) for p in g["prism"]["outline"]])
                    z0, z1 = (float(v) for v in g["prism"]["z"])
                    if len(o) < 3:
                        raise StandingError(name, f"{where}.geometry.prism.outline", "needs 3 points or more")
                    if not z1 > z0:
                        raise StandingError(name, f"{where}.geometry.prism.z", "its top is not above its bottom")
                    g = {"prism": {"outline": o, "z": (s * z0 + tt[2], s * z1 + tt[2])}}
                elif "below" in g:
                    if g["below"] not in surface_ids:
                        raise StandingError(name, f"{where}.geometry.below", f"names no surface: {g['below']!r}")
                else:
                    raise StandingError(name, f"{where}.geometry", "a prism or below (a closed mesh is not read yet)")
            out.items[x["id"]] = Item(x["id"], kind, g, x["source"], float(x["accuracyM"]) * s, bool(x["complete"]),
                                      start, end, x["sight"], bool(x.get("verified", False)), x.get("use"), plane)
    return out


def load_standing(path: Path, *, name: str | None = None) -> Standing:
    """Read a ``standing.json`` (and its ``layer.json`` transform) and keep it for the factors naming ``name``
    (by default the path as given)."""
    path = Path(path)
    st = parse_standing(json.loads(path.read_text(encoding="utf-8")), name or str(path), _transform(path))
    _LOADED[name or str(path).replace("\\", "/")] = st
    return st


def use_standing(name: str, standing: Standing) -> None:
    """Keep an already-built standing layer under the name factors use."""
    _LOADED[name] = standing


def standing(name: str) -> Standing:
    if name not in _LOADED:
        raise ValueError(f"standing layer {name!r} is not loaded: call staged.load_standing(...) before the solve")
    return _LOADED[name]


# -- planar geometry ---------------------------------------------------------------------------------------------

def inside_polygon(p, outline) -> bool:
    x, y = float(p[0]), float(p[1])
    o = np.asarray(outline, float)
    inside = False
    j = len(o) - 1
    for i in range(len(o)):
        xi, yi, xj, yj = o[i, 0], o[i, 1], o[j, 0], o[j, 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def edge_distance(p, outline) -> float:
    """The distance from ``p`` (x, y) to the outline's edges."""
    o = np.asarray(outline, float)[:, :2]
    a, b = o, np.roll(o, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", np.asarray(p[:2], float) - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-24), 0, 1)
    q = a + t[:, None] * ab
    return float(np.min(np.linalg.norm(q - np.asarray(p[:2], float), axis=1)))


def outside_polygon(p, outline) -> float:
    """0 inside the outline, else the distance to it."""
    return 0.0 if inside_polygon(p, outline) else edge_distance(p, outline)


def _band(v: float, lo: float, hi: float) -> float:
    return max(lo - v, 0.0, v - hi)


def surface_height(item: Item, p) -> float:
    a, b, c = item.plane
    return a * float(p[0]) + b * float(p[1]) + c


def depth_in(item: Item, p, layer: Standing) -> float:
    """How deep ``p`` is inside a solid, shrunk by its accuracy (0 or below: outside)."""
    g = item.geometry
    if "prism" in g:
        o, (z0, z1) = g["prism"]["outline"], g["prism"]["z"]
        if not inside_polygon(p, o):
            return -edge_distance(p, o)
        return min(edge_distance(p, o), float(p[2]) - z0, z1 - float(p[2])) - item.accuracy
    under = layer.surfaces([g["below"]])[0]
    if not inside_polygon(p, under.geometry["polygon"][:, :2]):
        return 0.0
    return surface_height(under, p) - float(p[2]) - item.accuracy


def stands(item: Item, on: Date | None) -> bool:
    """Whether an item is known to stand at the photo's date (``None``: the date is unknown)."""
    if on is None:
        return item.start is None and item.end is None
    return item.start is not None and item.start <= on and (item.end is None or on <= item.end)


def cuts(item: Item, on: Date | None) -> bool:
    """Only complete, standing, opaque (and, for a solid, verified) geometry cuts; the rest shades."""
    return item.complete and stands(item, on) and item.sight == "opaque" and (item.kind != "solid" or item.verified)


# -- place_region ------------------------------------------------------------------------------------------------

def region_distance(m: dict, c, to_project=None) -> float:
    """The distance from the centre ``c`` (project frame) to the region ``m`` (0 inside). ``to_project(lat, lon,
    h)`` takes a geo coordinate to the project frame, for a region in ``frame: geo``."""
    return float(np.linalg.norm(region_rows(m, c, to_project)))


def region_rows(m: dict, c, to_project=None) -> np.ndarray:
    """The distance to the region as the factor's rows: across and up for a polygon or a surface (two hinges,
    whose squares add to the distance's; as one row their corner is a cone a solve cannot follow), else one."""
    c = np.asarray(c, float)
    shape = m["shape"]
    if shape == "sphere":
        q = list(m["centre"])
        if to_project is not None:
            q = list(to_project(q[0], q[1], q[2] if len(q) == 3 else 0.0))[:len(m["centre"])]
        q = np.asarray(q, float)
        d = float(np.linalg.norm(c[:len(q)] - q))
        return np.array([max(d - float(m["radius"]), 0.0)])
    if shape == "z_band":
        return np.array([_band(float(c[2]), *m["z"])])
    if shape == "polygon":
        o = np.asarray(m["outline"], float)
        if to_project is not None:
            o = np.array([to_project(lat, lon, 0.0)[:2] for lat, lon in o])
        return np.array([outside_polygon(c, o), _band(float(c[2]), *m["z"])])
    layer = standing(m["layer"])
    if shape == "surface":
        lo, hi = m["band"]
        best = None
        for s in layer.surfaces(m["surfaces"]):
            o = s.geometry["polygon"][:, :2]
            rows = np.array([outside_polygon(c, o), _band(float(c[2]) - surface_height(s, c), lo, hi)])
            if best is None or np.linalg.norm(rows) < np.linalg.norm(best):
                best = rows
        return best
    if shape == "excluded":
        return np.array([max(0.0, *(depth_in(s, c, layer) for s in layer.solids(m["solids"])))])
    raise ValueError(f"place_region: unknown shape {shape!r}")


#: below this distance (metres) a camera is on its region's edge, and the region's slope is taken as 0
REGION_EDGE = 4e-9


def _place_region_fn(f):
    """The distance to the region, 0 inside (rows: ``region_rows``). Each row's slope is taken with a step of at most a quarter of the distance,
    so both probes stay outside (a distance moves at most as fast as the camera): a fixed step straddled the edge
    when a solve's minimum sat just outside it (a deck holding a camera the lens pulls away, 5e-5 m out), gave half
    the slope, and the solve crawled for hundreds of iterations."""
    m = f.measurement
    if f.frame == "geo":
        from tools.factorgraph import place

        def err(vals):
            (R, t), psi, geo = vals
            return region_rows(m, t, lambda la, lo, h: place.to_project(la, lo, h, geo, float(psi[0])))
        return G.numeric_factor(err, ("camera_pose", "heading", "geo"))
    step = G.step_of("camera_pose")[3]

    def fn(vals, with_jac):
        R, c = (np.asarray(v, float) for v in vals[0])
        r = region_rows(m, c)
        if not with_jac:
            return r, None
        J = np.zeros((len(r), 6))
        for i, d in enumerate(r):
            if d > REGION_EDGE:
                h = min(step, d / 4.0)
                for k in range(3):               # the tangent's move v: the centre moves by R v
                    J[i, 3 + k] = (region_rows(m, c + h * R[:, k])[i] - region_rows(m, c - h * R[:, k])[i]) / (2 * h)
        return r, [J]
    return fn


def _region_dim(f) -> int:
    return 2 if f.measurement.get("shape") in ("polygon", "surface") else 1


def _region_sigma(f):
    return np.full(_region_dim(f), float(np.max(f.sigma)))


#: how specific a region's shape is, most first: of regions from one source, the most specific is used
SPECIFIC = {"sphere": 0, "polygon": 1, "z_band": 2, "surface": 3}


def _region_size(m: dict) -> float:
    if m["shape"] == "sphere":
        return float(m["radius"])
    if m["shape"] == "polygon":
        o = np.asarray(m["outline"], float)
        area = 0.5 * abs(float(np.dot(o[:, 0], np.roll(o[:, 1], -1)) - np.dot(o[:, 1], np.roll(o[:, 0], -1))))
        return area * float(m["z"][1] - m["z"][0])
    if m["shape"] == "z_band":
        return float(m["z"][1] - m["z"][0])
    return float(m["band"][1] - m["band"][0]) if "band" in m else math.inf


def combine_regions(factors) -> dict:
    """Regions on one camera from the same source say one thing once (spec "Combining evidence"): the most specific
    is kept (shape, then size, then sigma), the rest are dropped into it. Only regions from independent sources
    multiply. Excluded volumes say where the camera is not; they are never combined."""
    groups: dict = {}
    for f in factors:
        m = f.measurement
        if m["shape"] == "excluded":
            continue
        groups.setdefault((tuple(f.nodes), f.frame, m["provenance"]), []).append(f)
    gone = {}
    for same in groups.values():
        if len(same) < 2:
            continue
        best = min(same, key=lambda f: (SPECIFIC[f.measurement["shape"]], _region_size(f.measurement),
                                        float(np.max(f.sigma)), f.id))
        gone.update({f.id: best.id for f in same if f is not best})
    return gone


# -- line_of_sight -----------------------------------------------------------------------------------------------

def _inside_many(X, outline) -> np.ndarray:
    """``inside_polygon`` for many points at once (the same crossing rule)."""
    o = np.asarray(outline, float)[:, :2]
    xi, yi = o[:, 0][None, :], o[:, 1][None, :]
    xj, yj = np.roll(o[:, 0], 1)[None, :], np.roll(o[:, 1], 1)[None, :]
    x, y = X[:, 0:1], X[:, 1:2]
    span = (yi > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = x < (xj - xi) * (y - yi) / np.where(yj == yi, np.inf, yj - yi) + xi
    return (np.count_nonzero(span & cross, axis=1) % 2) == 1


def _edge_distance_many(X, outline) -> np.ndarray:
    o = np.asarray(outline, float)[:, :2]
    a, ab = o, np.roll(o, -1, axis=0) - o
    q = X[:, None, :2] - a[None]
    t = np.clip(np.einsum("nij,ij->ni", q, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-24)[None], 0, 1)
    return np.min(np.linalg.norm(q - t[..., None] * ab[None], axis=2), axis=1)


def depths_in(item: Item, X, layer: Standing) -> np.ndarray:
    """``depth_in`` for many points at once."""
    X = np.asarray(X, float).reshape(-1, 3)
    g = item.geometry
    if "prism" in g:
        o, (z0, z1) = g["prism"]["outline"], g["prism"]["z"]
        inside, e = _inside_many(X, o), _edge_distance_many(X, o)
        deep = np.minimum(np.minimum(e, X[:, 2] - z0), z1 - X[:, 2]) - item.accuracy
        return np.where(inside, deep, -e)
    under = layer.surfaces([g["below"]])[0]
    a, b, c = under.plane
    inside = _inside_many(X, under.geometry["polygon"][:, :2])
    return np.where(inside, a * X[:, 0] + b * X[:, 1] + c - X[:, 2] - item.accuracy, 0.0)


#: the refinement of a segment's deepest point: passes, and samples per pass between the best's neighbours
REFINE_PASSES, REFINE_SAMPLES = 6, 16


def _deepest(item: Item, layer: Standing, c, p, s) -> float:
    """The deepest a segment runs inside a solid: the best of the samples, then refined between its neighbours,
    pass by pass (inside a convex solid the depth along a line has one peak)."""
    d = depths_in(item, c + s[:, None] * (p - c), layer)
    i = int(np.argmax(d))
    best = float(d[i])
    if best <= -item.accuracy - 1.0:            # far from the solid all along
        return best
    lo, hi = s[max(i - 1, 0)], s[min(i + 1, len(s) - 1)]
    for _ in range(REFINE_PASSES):
        t = np.linspace(lo, hi, REFINE_SAMPLES)
        d = depths_in(item, c + t[:, None] * (p - c), layer)
        i = int(np.argmax(d))
        best = max(best, float(d[i]))
        lo, hi = t[max(i - 1, 0)], t[min(i + 1, len(t) - 1)]
    return best


def _box(item: Item, layer: Standing) -> tuple:
    if item.box is None:
        g = item.geometry
        if "prism" in g:
            o = np.asarray(g["prism"]["outline"], float)[:, :2]
            z0, z1 = (float(v) for v in g["prism"]["z"])
            item.box = (np.array([*o.min(0), z0]), np.array([*o.max(0), z1]))
        else:
            under = layer.surfaces([g["below"]])[0]
            o = np.asarray(under.geometry["polygon"], float)
            top = max(surface_height(under, q) for q in o)
            item.box = (np.array([*o[:, :2].min(0), -np.inf]), np.array([*o[:, :2].max(0), top]))
    return item.box


def sight_depths(layer: Standing, c, points, on: Date | None, *, shade_cap: float | None = None) -> np.ndarray:
    """Per point: the deepest the line from ``c`` to it runs inside cutting geometry, or (weighed down by
    ``SHADE_SIGMA_FACTOR``) inside shading geometry. The ends are left out (a point on a wall is not inside it).
    A solid whose bounding box the line's box misses is skipped: the line is nowhere inside it. ``shade_cap``: the
    most a shading row gives (metres), so shading never outweighs a cut."""
    c = np.asarray(c, float)
    solids = [it for it in layer.items.values() if it.kind == "solid"]
    out = []
    for p in np.asarray(points, float).reshape(-1, 3):
        worst = 0.0
        end = min(0.02, SIGHT_END_M / max(float(np.linalg.norm(p - c)), 1e-9))
        s = np.linspace(end, 1.0 - end, SIGHT_SAMPLES)
        lo, hi = np.minimum(c, p), np.maximum(c, p)
        for it in solids:
            blo, bhi = _box(it, layer)
            if np.any(hi < blo) or np.any(lo > bhi):
                continue
            d = _deepest(it, layer, c, p, s)
            if d > 0:
                shade = d / SHADE_SIGMA_FACTOR if shade_cap is None else min(d / SHADE_SIGMA_FACTOR, shade_cap)
                worst = max(worst, d if cuts(it, on) else shade)
        out.append(worst)
    return np.array(out)


def _line_of_sight_fn(f):
    """Each row reads the camera's centre and its own point only, so its Jacobians are taken row by row: the
    centre's (its turn gives none) from every row at once, each point's from its own row (``numeric_factor`` would
    step every point through every row, N squared)."""
    m = f.measurement
    on = _date(m.get("date"), f"factor {f.id}: date")
    step = G.step_of("camera_pose")[3]
    pstep = G.DEFAULT_STEP
    cap = SHADE_CAP_SIGMAS * float(np.max(f.sigma))

    def depths(layer, c, P, on):
        return sight_depths(layer, c, P, on, shade_cap=cap)

    def fn(vals, with_jac):
        layer = standing(m["layer"])
        (R, c), P = vals[0], np.array(vals[1:], float).reshape(-1, 3)
        e = depths(layer, c, P, on)
        if not with_jac:
            return e, None
        Jc = np.zeros((len(P), 6))
        R = np.asarray(R, float)
        for k in range(3):                       # the tangent's move v: the centre moves by R v
            d = R[:, k] * step
            Jc[:, 3 + k] = (depths(layer, c + d, P, on) - depths(layer, c - d, P, on)) / (2 * step)
        Js = [Jc]
        for i, q in enumerate(P):
            J = np.zeros((len(P), 3))
            for k in range(3):
                d = np.zeros(3)
                d[k] = pstep
                J[i, k] = (depths(layer, c, (q + d)[None], on)[0]
                           - depths(layer, c, (q - d)[None], on)[0]) / (2 * pstep)
            Js.append(J)
        return e, Js
    return fn


# -- rotation_prior ----------------------------------------------------------------------------------------------

ANGLES = ("heading", "pitch", "roll")


def view_angles(R) -> dict:
    """Heading (clockwise from the frame's +y), pitch (up from level) and roll of a camera, degrees, from its
    camera-to-frame rotation (OpenCV axes: x right, y down, z forward). Roll as XMP GPano: positive turns the
    horizon counterclockwise in the picture (the camera rolled clockwise as seen from behind it)."""
    R = np.asarray(R, float)
    z, x, y = R[:, 2], R[:, 0], R[:, 1]
    return {"heading": float(np.degrees(np.arctan2(z[0], z[1]))),
            "pitch": float(np.degrees(np.arcsin(np.clip(z[2], -1.0, 1.0)))),
            "roll": float(np.degrees(np.arctan2(-x[2], -y[2])))}


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _rotation_prior_fn(f):
    m = f.measurement
    given = [a for a in ANGLES if a in m]
    geo = f.frame == "geo"

    def err(vals):
        ang = view_angles(vals[0][0])
        if geo:
            ang["heading"] += float(vals[1][0])        # the project's +y is at ``heading`` from true north
        return np.array([_wrap(ang[a] - float(m[a])) for a in given])
    return G.numeric_factor(err, ("camera_pose", "heading") if geo else ("camera_pose",))


# -- stated_pose ---------------------------------------------------------------------------------------------------

def _stated_pose_fn(f):
    Rs, cs = np.asarray(f.measurement["R"], float), np.asarray(f.measurement["c"], float)

    def err(vals):
        (R, c), frame = vals
        Rp, cp = runs.camera_on_site(frame, Rs, cs)
        return lm.pose_log(Rp.T @ R, Rp.T @ (c - cp))
    return G.numeric_factor(err, ("camera_pose", "source_frame"))


def _stated_pose_sigma(f):
    rot, pos = (float(v) for v in f.sigma)
    return np.array([rot] * 3 + [pos] * 3)


def _rig_offset_fn(f):
    Rm, cm = np.asarray(f.measurement["R"], float), np.asarray(f.measurement["c"], float)

    def err(vals):
        (R1, c1), (R2, c2) = vals
        R1, R2 = np.asarray(R1, float), np.asarray(R2, float)
        rel_R, rel_c = R1.T @ R2, R1.T @ (np.asarray(c2, float) - np.asarray(c1, float))
        return lm.pose_log(Rm.T @ rel_R, Rm.T @ (rel_c - cm))
    return G.numeric_factor(err, ("camera_pose", "camera_pose"))


def _scale_gauge_fn(f):
    def err(vals):
        (_, a), (_, b) = vals
        return np.array([float(np.linalg.norm(np.asarray(b, float) - np.asarray(a, float))) - float(f.measurement)])
    return G.numeric_factor(err, ("camera_pose", "camera_pose"))


def register() -> None:
    """Add the staged alignment's types to the factor graph (safe to call again)."""
    G.register_node_type("source_frame", 7)
    G.register_factor_type("place_region", _place_region_fn, _region_dim, default_kind="prior", combine=combine_regions,
                           sigma=_region_sigma)
    G.register_factor_type("line_of_sight", _line_of_sight_fn, lambda f: len(f.nodes) - 1, default_kind="prior")
    G.register_factor_type("rotation_prior", _rotation_prior_fn,
                           lambda f: sum(a in f.measurement for a in ANGLES), default_kind="prior")
    G.register_factor_type("stated_pose", _stated_pose_fn, 6, sigma=_stated_pose_sigma)
    G.register_factor_type("scale_gauge", _scale_gauge_fn, 1, default_kind="gauge")
    G.register_factor_type("rig_offset", _rig_offset_fn, 6, sigma=_stated_pose_sigma)


register()
