"""The compile's side of surfaces: which way each material lies on each element.

Only the compiler knows a member's axis, a wall's run and a roof's fall line; a
consumer reading triangles cannot recover them. So the IFC generator records
every (product, element, material) it associates, :func:`plan_surfaces` turns
each into a frame or a path, and :func:`write_surfaces` writes
``<ifc stem>.surfaces.json`` and the texture files beside the IFC. Nothing is
written into the IFC.

Where each lay comes from:

``axis``   the element's own sweep path (``Sweep.path`` or its legacy
           ``start``/``end``, ``Bar.path``, ``Pipe.path``); for a ``Box`` or an
           ``Extrude`` of member stock, its one longest dimension.
``run``    the wall's stamped frame (``compiler.frames``): ``u`` = its ``along``,
           ``v`` = up, origin = its start corner at its base.
``fall``   the contour's plane: ``v`` = the steepest way up it, ``u`` = level
           along the eaves, origin = the contour's lowest eaves corner. A
           ``Sweep`` whose straight path climbs the slope: ``v`` = its path.
``span``   the contour's longest edge (a ``Box``: its longer horizontal side).
``world``  no entry: every consumer falls back to the world frame.

A lay that cannot be resolved is a warning naming the element, and the element
uses the world frame. It is never a silent guess. Only an ``auto`` lay (the
registry's table) first tries the one next row that fits the element's kind of
geometry (:func:`_auto_next`): a sweep along a level path in a roof follows its
path, and a box with two equally long sides lies along its sides as a slab does.

Coordinates here are the generator's (metres, authoring space); the sidecar is
millimetres in the IFC's world frame, so each frame goes through the element's
placement on the way out. (A storey's elevation moves nothing: an element's
coordinates are world coordinates whichever storey holds it.)
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from lite_step.surfaces import mapping as m
from lite_step.surfaces.bundled import BUNDLED, LICENCE, RESOLUTION, bundled_file

Vec = tuple[float, float, float]

#: ``render.finish`` -> roughness, used by a consumer when a texture has no
#: ``arm`` map.
FINISH_ROUGHNESS = {"matt": 0.80, "satin": 0.45, "gloss": 0.25, "metallic": 0.30}

#: Generic ``Element(ifc_class=)`` containers that set a lay context.
_CLASS_CONTEXT = {"IfcWall": "wall", "IfcRoof": "roof", "IfcSlab": "slab"}
_CONTAINER_CONTEXT = {"Wall": "wall", "Roof": "roof", "Slab": "slab"}

_Z: Vec = (0.0, 0.0, 1.0)
_X: Vec = (1.0, 0.0, 0.0)
_Y: Vec = (0.0, 1.0, 0.0)

#: A contour whose normal is this close to horizontal is a vertical plane; one
#: this close to vertical is level. Neither has a fall line.
_VERTICAL_NZ = 0.01
_LEVEL_NZ = 1.0 - 1e-9


class _Unresolved(Exception):
    """This lay has no answer on this element; the message says why."""


@dataclass
class SurfacePlan:
    """What the sidecar will say, before any file is touched."""
    #: IfcMaterial name -> sidecar ``materials`` entry.
    materials: dict[str, dict] = field(default_factory=dict)
    #: texture slug -> ``{"source", "licence", "authors", "url",
    #: "files": {map kind: {resolution: source Path}}}``.
    textures: dict[str, dict] = field(default_factory=dict)
    #: GlobalId -> material name -> sidecar ``elements`` entry.
    elements: dict[str, dict[str, dict]] = field(default_factory=dict)
    #: Compile warnings, without the ``warning:`` prefix.
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ geometry

def _xyz(p: Any) -> Vec:
    return (float(p.x), float(p.y), float(p.z))


def _canonical(direction: Vec) -> Vec:
    """One of the two senses of a line: toward +X, ties +Y, then +Z."""
    for c in direction:
        if abs(c) > 1e-9:
            return direction if c > 0 else m.mul(direction, -1.0)
    return direction


def _bears_geometry(elem: Any) -> bool:
    return (bool(getattr(elem, "contour", None)) or bool(getattr(elem, "path", None))
            or getattr(elem, "start", None) is not None
            or type(elem).__name__ == "Mesh")


def _geometry_of(elem: Any) -> Optional[Any]:
    """The element whose points decide the lay: itself, or a container's body."""
    if _bears_geometry(elem):
        return elem
    from lite_step.compiler.frames import _body_of
    from lite_step.compiler.layers import layered_body_child

    return layered_body_child(elem) or _body_of(elem)


def _parent_of(node: Any, slices: dict) -> Optional[Any]:
    """The element above ``node``. A layer slice is a detached copy with no
    parent; ``slices`` (``EntityCache.slice_containers``) names its container."""
    parent = getattr(node, "_parent", None)
    return parent if parent is not None else slices.get(id(node))


def _context(elem: Any, slices: Optional[dict] = None) -> tuple[Optional[str], Optional[Any]]:
    """``wall`` / ``roof`` / ``slab`` from the nearest such container at or above
    ``elem``, with that container. A beam or a column above it ends the search."""
    slices = slices or {}
    node, seen = elem, set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        name = type(node).__name__
        if name in _CONTAINER_CONTEXT:
            return _CONTAINER_CONTEXT[name], node
        if name in ("Beam", "Column"):
            return None, None
        if name == "Element":
            ifc_class = getattr(node, "ifc_class", None)
            if ifc_class in _CLASS_CONTEXT:
                return _CLASS_CONTEXT[ifc_class], node
            if (ifc_class == "IfcCovering"
                    and str(getattr(node, "predefined_type", "") or "").upper()
                    in ("CEILING", "FLOORING")):
                return "slab", node
        node = _parent_of(node, slices)
    return None, None


def _box_corners(geo: Any) -> tuple[Vec, Vec]:
    a, b = _xyz(geo.start), _xyz(geo.end)
    lo = (min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2]))
    hi = (max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2]))
    return lo, hi


def _is_box(geo: Any) -> bool:
    return type(geo).__name__ == "Box"


def _contour(geo: Any) -> Optional[list[Vec]]:
    contour = getattr(geo, "contour", None)
    return [_xyz(p) for p in contour] if contour else None


def _plane_frame(points: Sequence[Vec], u: Vec, v: Vec) -> dict:
    """Frame (u, v) with its origin at the points' lowest corner along both."""
    n = m.cross(u, v)
    a = min(m.dot(p, u) for p in points)
    b = min(m.dot(p, v) for p in points)
    c = m.dot(points[0], n)
    origin = m.add(m.add(m.mul(u, a), m.mul(v, b)), m.mul(n, c))
    return {"origin": origin, "u": u, "v": v}


def _across(direction: Vec) -> Vec:
    """The section's horizontal axis for a segment direction, by the rule a
    ``Sweep`` orients its profile with: ``unit(up_ref x d)``, ``up_ref`` = Z, or
    world X on a near-vertical segment."""
    up_ref = _X if abs(direction[2]) > 0.99 else _Z
    return m.unit(m.cross(up_ref, direction))


def _path_lay(points: Sequence[Vec]) -> dict:
    path: list[Vec] = []
    for p in points:
        if not path or math.dist(p, path[-1]) > 1e-9:
            path.append(p)
    if len(path) < 2:
        raise _Unresolved("its path has no length")
    directions = [m.unit(m.sub(b, a)) for a, b in zip(path, path[1:])]
    for candidate in (_across(directions[0]), _Z, _X, _Y):
        if all(abs(m.dot(candidate, d)) < 0.999 for d in directions):
            return {"path": path, "v": candidate}
    raise _Unresolved("no direction lies across every segment of its path")


def _axis(geo: Any) -> dict:
    path = getattr(geo, "path", None)
    if path:
        return _path_lay([_xyz(p) for p in path])
    if getattr(geo, "start", None) is not None and not _is_box(geo):
        return _path_lay([_xyz(geo.start), _xyz(geo.end)])        # legacy Sweep
    if _is_box(geo):
        lo, hi = _box_corners(geo)
        spans = [hi[i] - lo[i] for i in range(3)]
        longest = max(spans)
        axes = [i for i in range(3) if longest - spans[i] <= 1e-9]
        if len(axes) != 1:
            raise _Unresolved("a box with no single longest side has no axis")
        mid = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
        start, end = list(mid), list(mid)
        start[axes[0]], end[axes[0]] = lo[axes[0]], hi[axes[0]]
        return _path_lay([tuple(start), tuple(end)])
    contour = _contour(geo)
    if contour:
        from lite_step.compiler.frames import contour_normal

        normal = contour_normal(geo.contour)
        if normal is None:
            raise _Unresolved("its contour is degenerate")
        edges = [m.sub(contour[(i + 1) % len(contour)], p) for i, p in enumerate(contour)]
        longest = max(edges, key=lambda e: m.dot(e, e))
        length = math.sqrt(m.dot(longest, longest))
        thickness = _thickness(geo)
        centre = tuple(sum(p[i] for p in contour) / len(contour) for i in range(3))
        if thickness is not None and abs(thickness - length) <= 1e-9:
            raise _Unresolved("its contour and its thickness are equally long")
        if thickness is not None and thickness > length:
            return _path_lay([centre, m.add(centre, m.mul(normal, thickness))])
        direction = _canonical(m.unit(longest))
        along = [m.dot(m.sub(p, centre), direction) for p in contour]
        return _path_lay([m.add(centre, m.mul(direction, min(along))),
                          m.add(centre, m.mul(direction, max(along)))])
    raise _Unresolved(f"a {type(geo).__name__} has no sweep path")


def _thickness(geo: Any) -> Optional[float]:
    """An Extrude's thickness in the tree's units (a Material's stays in mm)."""
    thickness = getattr(geo, "thickness", None)
    if thickness is not None:
        return float(thickness)
    selection = getattr(geo, "material", None)
    thickness_mm = getattr(selection, "thickness_mm", None)
    return None if thickness_mm is None else thickness_mm / _TO_MM


def _run(geo: Any, context: Optional[str], container: Optional[Any]) -> dict:
    frame = None
    if context == "wall" and container is not None:
        frame = getattr(container, "_frame", None)
    if frame is None or not str(frame.rule).startswith("wall"):
        own = getattr(geo, "_frame", None)
        frame = own if own is not None and str(own.rule).startswith("wall") else None
    if frame is not None:
        # The frame is in its owner's coordinates, not in those of the element
        # being laid: a member inside a window uses the WALL's placement here.
        owner = container if frame is getattr(container, "_frame", None) else geo
        return {"origin": tuple(frame.origin), "u": tuple(frame.along), "v": _Z,
                "owner": owner}

    # Not part of a wall: the element's own vertical plane, if it has one.
    from lite_step.compiler.frames import (
        _axes_from_extrude, _extents_and_origin, contour_normal, element_aabb,
    )
    axes = None
    if _contour(geo):
        normal = contour_normal(geo.contour)
        axes = _axes_from_extrude("wall", normal) if normal is not None else None
        if axes is None:
            raise _Unresolved("its contour is not a vertical plane, so it has no run")
    elif _is_box(geo):
        lo, hi = _box_corners(geo)
        dx, dy = hi[0] - lo[0], hi[1] - lo[1]
        if abs(dx - dy) <= 1e-9:
            raise _Unresolved("a box that is square in plan has no run")
        along = _X if dx > dy else _Y
        axes = (along, m.cross(_Z, along), _Z)
    if axes is None:
        raise _Unresolved(f"a {type(geo).__name__} outside a wall has no run")
    box = element_aabb(geo)
    if box is None:
        raise _Unresolved("it has no extent")
    origin, _, _, _ = _extents_and_origin(box, *axes)
    return {"origin": origin, "u": axes[0], "v": _Z}


def _up_normal(geo: Any) -> tuple[list[Vec], Vec]:
    from lite_step.compiler.frames import contour_normal

    contour = _contour(geo)
    if not contour:
        raise _Unresolved(f"a {type(geo).__name__} has no contour")
    normal = contour_normal(geo.contour)
    if normal is None:
        raise _Unresolved("its contour is degenerate")
    if normal[2] < 0:
        normal = m.mul(normal, -1.0)
    return contour, normal


def _fall(geo: Any) -> dict:
    path = getattr(geo, "path", None)
    if path:
        # A band swept up the slope: its path IS the fall line.
        points = [_xyz(p) for p in path]
        low, high = (points[0], points[-1]) if points[0][2] <= points[-1][2] else (
            points[-1], points[0])
        if math.dist(low, high) < 1e-9:
            raise _Unresolved("its path has no length")
        v = m.unit(m.sub(high, low))
        if any(abs(abs(m.dot(m.unit(m.sub(b, a)), v)) - 1.0) > 1e-6
               for a, b in zip(points, points[1:]) if math.dist(a, b) > 1e-9):
            raise _Unresolved("its path is not one straight line up a slope")
        if abs(v[2]) <= _VERTICAL_NZ:
            raise _Unresolved("its path is level, so it does not say which way the roof falls")
        if abs(v[2]) >= _LEVEL_NZ:
            raise _Unresolved("its path is vertical, which is not a roof plane")
        return {"origin": low, "u": m.unit(m.cross(v, _Z)), "v": v}
    contour, normal = _up_normal(geo)
    if abs(normal[2]) <= _VERTICAL_NZ:
        raise _Unresolved("its contour is a vertical plane, which has no fall")
    if normal[2] >= _LEVEL_NZ:
        raise _Unresolved("its contour is level, which has no fall")
    v = m.unit(m.sub(_Z, m.mul(normal, normal[2])))      # the steepest way up the plane
    u = m.unit(m.cross(v, normal))                       # level; u x v = the up normal
    return _plane_frame(contour, u, v)


def _span(geo: Any) -> dict:
    if _is_box(geo):
        lo, hi = _box_corners(geo)
        u = _X if (hi[0] - lo[0]) >= (hi[1] - lo[1]) else _Y
        return {"origin": lo, "u": u, "v": m.cross(_Z, u)}
    contour, normal = _up_normal(geo)
    edges = [m.sub(contour[(i + 1) % len(contour)], p) for i, p in enumerate(contour)]
    best = None
    for edge in edges:                       # the first of equally long edges
        length = m.dot(edge, edge)
        if best is None or length > best[0] * (1.0 + 1e-9):
            best = (length, edge)
    if best is None or best[0] < 1e-18:
        raise _Unresolved("its contour has no edge")
    u = _canonical(m.unit(best[1]))
    return _plane_frame(contour, u, m.unit(m.cross(normal, u)))


def _auto_next(word: str, geo: Any) -> Optional[str]:
    """The lay an ``auto`` lay tries when the table's choice has no answer on ``geo``, or ``None``.

    ``fall`` on a sweep: its path runs level (a hook or a ridge piece along the eaves), so it says
    nothing of the slope; the piece follows its path. ``axis`` on a box: two of its sides are equally
    long (a square landing), so it has no one axis; it lies along its sides as a slab does."""
    if word == "fall" and getattr(geo, "path", None):
        return "axis"
    if word == "axis" and _is_box(geo):
        return "span"
    return None


def _lay_by(word: str, geo: Any, context: Optional[str], container: Optional[Any]) -> dict:
    """The frame or path of lay ``word`` on ``geo``; raises ``_Unresolved``."""
    if word == "axis":
        return _axis(geo)
    if word == "run":
        return _run(geo, context, container)
    if word == "fall":
        return _fall(geo)
    return _span(geo)


def auto_lay(mdef: Any, context: Optional[str]) -> str:
    """The lay word ``auto`` stands for: the registry's table, row by row."""
    form = mdef.geometry.form
    if mdef.surface.grain == "none":
        return "world"
    if form in ("member", "bar"):
        return "axis"
    if form == "fill" or (form == "mass" and getattr(mdef.geometry, "cast_in_place", False)):
        return "world"
    if context == "roof":
        return "fall"
    if context == "wall" and form in ("mass", "sheet"):
        return "run"
    if context == "slab":
        return "span"
    return "world"


# ------------------------------------------------------------- world and units

#: The generator's tree is in metres; the sidecar is in millimetres.
_TO_MM = 1000.0


def _world_matrix(elem: Any, matrices: dict, opening_frames: dict,
                  slices: Optional[dict] = None) -> Any:
    """4x4 authoring -> world (tree units) for ``elem``, or ``None`` for identity.

    The nearest placed ancestor's matrix. Anything inside a ``Window``/``Door``
    is authored in the opening's own frame, so that frame comes first: the very
    one the generator emitted the opening's children through
    (``EntityCache.opening_child_frames``), not a second derivation of it.
    """
    import numpy as np

    from lite_step.models.elements import _opening_ancestor

    opening = _opening_ancestor(elem)
    matrix = None
    if opening is not None:
        emitted = opening_frames.get(id(opening))
        if emitted is None:
            raise _Unresolved("its opening has no emitted frame")
        ox, oy, oz, cos_a, sin_a = (float(c) for c in emitted)
        matrix = np.array([[cos_a, -sin_a, 0.0, ox],
                           [sin_a, cos_a, 0.0, oy],
                           [0.0, 0.0, 1.0, oz],
                           [0.0, 0.0, 0.0, 1.0]])

    node, seen = (opening if opening is not None else elem), set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        found = matrices.get(id(node))
        if found is not None:
            found = np.asarray(found, dtype=float)
            return found if matrix is None else found @ matrix
        node = _parent_of(node, slices or {})
    return matrix


def _point(matrix: Any, p: Vec) -> Vec:
    if matrix is None:
        return p
    return tuple(float(matrix[i][0] * p[0] + matrix[i][1] * p[1] + matrix[i][2] * p[2]
                       + matrix[i][3]) for i in range(3))


def _direction(matrix: Any, d: Vec) -> Vec:
    if matrix is None:
        return d
    return m.unit(tuple(float(matrix[i][0] * d[0] + matrix[i][1] * d[1] + matrix[i][2] * d[2])
                        for i in range(3)))


def _clean(vec: Vec) -> list[float]:
    return [round(c, 9) + 0.0 for c in vec]


def _mm(p: Vec) -> list[int]:
    return [int(round(c * _TO_MM)) for c in p]


def _entry(word: str, lay: Optional[dict], matrix: Any, override: Any) -> Optional[dict]:
    """The sidecar ``elements`` entry, in world millimetres, with the model's
    turn and shift folded in. ``None`` = no entry (the plain world frame)."""
    turn_cdeg = getattr(override, "turn_cdeg", 0)
    shift = getattr(override, "shift_mm", (0, 0))
    turned = bool(turn_cdeg or shift[0] or shift[1])

    if lay is not None and "path" in lay:
        path: list[list[int]] = []
        for p in lay["path"]:
            q = _mm(_point(matrix, p))
            if not path or q != path[-1]:
                path.append(q)
        if len(path) < 2:
            raise _Unresolved("its path is shorter than a millimetre")
        return {"lay": word, "path": path, "v": _clean(_direction(matrix, lay["v"]))}

    if lay is None:
        if not turned:
            return None
        origin_mm, u, v = [0.0, 0.0, 0.0], _X, _Z
    else:
        origin_mm = [c * _TO_MM for c in _point(matrix, lay["origin"])]
        u, v = _direction(matrix, lay["u"]), _direction(matrix, lay["v"])
    if turned:
        angle = math.radians(turn_cdeg / 100.0)
        c, s = math.cos(angle), math.sin(angle)
        # a turn about the face normal n = u x v
        u, v = (m.add(m.mul(u, c), m.mul(v, s)), m.add(m.mul(u, -s), m.mul(v, c)))
        origin_mm = [origin_mm[i] + shift[0] * u[i] + shift[1] * v[i] for i in range(3)]
    return {"lay": word, "origin": [int(round(c)) for c in origin_mm],
            "u": _clean(u), "v": _clean(v)}


# ------------------------------------------------------------------- the plan

@dataclass
class ProjectTextures:
    """The project's own textures: ``model/textures`` and its lock (``lite-step textures add``)."""
    folder: Path
    lock: Any                       # lite_step.surfaces.lock.Lock


def project_textures(folder: Optional[Path], warnings: list[str]) -> Optional[ProjectTextures]:
    """The lock in ``folder``, or ``None`` when there is none. A lock that breaks
    the contract is a warning naming the field; only the bundled textures are
    used then."""
    from lite_step.surfaces import lock as lockfile

    if folder is None or not (folder / lockfile.FILE_NAME).is_file():
        return None
    try:
        return ProjectTextures(folder, lockfile.load(folder / lockfile.FILE_NAME))
    except (lockfile.LockError, OSError) as exc:
        warnings.append(
            f"surfaces: {folder / lockfile.FILE_NAME} is refused ({exc}); only the "
            f"bundled textures are used")
        return None


def _warn_once(plan: SurfacePlan, message: str) -> None:
    if message not in plan.warnings:
        plan.warnings.append(message)


def _texture_source(key: str, surface: Any, plan: SurfacePlan,
                    textures: Optional[ProjectTextures]) -> Optional[dict]:
    """Where a material's picture comes from: the project's lock when it lists the
    slug (every map it holds, each hashed), else the bundled colour map. ``None``
    (with a warning naming the material) when it has to render flat."""
    from lite_step.surfaces.lock import asset_files

    asset = textures.lock.assets.get(surface.asset) if textures is not None else None
    if asset is not None:
        found, problems = asset_files(textures.folder, surface.asset, asset)
        for problem in problems:
            _warn_once(plan, f"surfaces: texture {surface.asset!r} in the project's lock: "
                             f"{problem}; that file is left out")
        if "diff" not in found:
            plan.warnings.append(
                f"surfaces: material {key!r}: texture {surface.asset!r} has no usable "
                f"colour map in the project's lock; it renders flat")
            return None
        return {"source": asset.source, "licence": asset.licence,
                "authors": list(asset.authors) if asset.authors else None,
                "url": asset.url, "files": found}

    files: dict[str, dict[str, Path]] = {}
    for kind in surface.maps:
        source = bundled_file(surface.asset, kind)
        if source is None and kind == "diff":
            plan.warnings.append(
                f"surfaces: material {key!r}: texture {surface.asset!r} is not among "
                f"the bundled textures nor in the project's textures.lock.json "
                f"(lite-step textures add {surface.asset}); it renders flat")
            return None
        if source is None:
            plan.warnings.append(
                f"surfaces: material {key!r}: texture {surface.asset!r} has no "
                f"{kind!r} map file; that map is left out")
            continue
        files[kind] = {RESOLUTION: source}
    provenance = BUNDLED[surface.asset]
    return {"source": surface.source, "licence": LICENCE, "authors": list(provenance.authors),
            "url": provenance.url, "files": files}


def _material_entry(key: str, mdef: Any, plan: SurfacePlan,
                    textures: Optional[ProjectTextures] = None) -> Optional[dict]:
    """The sidecar ``materials`` entry of a registry material, or ``None`` (with
    one warning) when it has to render flat.

    The size of one repeat is the registry's (``size_mm`` or ``units_in_image``);
    a surface that states none takes the size the project's lock recorded."""
    surface = mdef.surface
    size = mdef.surface_size_mm
    asset = textures.lock.assets.get(surface.asset) if textures is not None else None
    if size is None and asset is not None:
        size = tuple(asset.size_mm)
    if size is None:
        plan.warnings.append(
            f"surfaces: material {key!r} names texture {surface.asset!r} with no real "
            f"size (surface.size_mm or units_in_image); it renders flat")
        return None
    texture = _texture_source(key, surface, plan, textures)
    if texture is None:
        return None
    known = plan.textures.get(surface.asset)
    if known is None:
        plan.textures[surface.asset] = texture
    else:
        for kind, by_resolution in texture["files"].items():
            known["files"].setdefault(kind, {}).update(by_resolution)

    repeat: dict = {"kind": surface.repeat.kind}
    if surface.repeat.fraction is not None:
        repeat["fraction"] = list(surface.repeat.fraction)
    metal = mdef.category == "metal" or mdef.render.finish == "metallic"
    entry = {"texture": surface.asset, "sizeMm": list(size), "grain": surface.grain,
             "repeat": repeat, "roughness": FINISH_ROUGHNESS[mdef.render.finish],
             "metallic": 1.0 if metal else 0.0}
    if surface.vary is not None:
        entry["vary"] = {"offset": surface.vary.offset, "flip": surface.vary.flip}
    return entry


def _elements_by_name(proj: Any) -> dict:
    from lite_step.materials import iter_material_elements

    index: dict = {}
    for elem in iter_material_elements(proj):
        name = getattr(elem, "_canonical_name", None)
        if name and name not in index:
            index[name] = elem
    return index


def plan_surfaces(proj: Any, uses: Sequence[tuple], placement_matrices: dict,
                  opening_frames: Optional[dict] = None,
                  slice_containers: Optional[dict] = None,
                  textures_dir: Optional[Path] = None) -> SurfacePlan:
    """Resolve every recorded material association to a sidecar entry.

    ``uses`` holds ``(ifc product, DSL element or None, Material selection)`` in
    emission order, read after GlobalIds are final. ``None`` for the element
    means "the one this product is named after" (a layered container).
    ``placement_matrices`` is ``placement.resolve_placement_matrices``'s result,
    ``opening_frames`` the generator's ``opening_child_frames`` and
    ``slice_containers`` its ``slice_containers`` (a layer slice's container).
    ``textures_dir`` is the project's ``model/textures`` (the folder beside the
    model file); its ``textures.lock.json``, when there is one, is read and its
    files are used before the bundled ones.
    """
    from lite_step.materials import registry_definition

    plan = SurfacePlan()
    textures = project_textures(textures_dir, plan.warnings)
    slices = slice_containers or {}
    flat: set[str] = set()
    index: Optional[dict] = None

    for product, elem, selection in uses:
        key = selection.key
        mdef = registry_definition(key)
        if mdef is None or mdef.surface is None or key in flat:
            continue
        if key not in plan.materials:
            entry = _material_entry(key, mdef, plan, textures)
            if entry is None:
                flat.add(key)
                continue
            plan.materials[key] = entry

        if elem is None:
            if index is None:
                index = _elements_by_name(proj)
            elem = index.get(product.Name)
        label = (getattr(elem, "_canonical_name", None) or product.Name
                 or getattr(elem, "name", None) or product.GlobalId)
        global_id = product.GlobalId

        override = selection.lay
        word = override if isinstance(override, str) else mdef.surface.lay
        lay_override = None if isinstance(override, str) else override
        stated = getattr(lay_override, "path_mm", None)
        try:
            if elem is None:
                raise _Unresolved("no model element carries its name")
            context, container = _context(elem, slices)
            auto = word == "auto"
            if auto:
                word = auto_lay(mdef, context)
            lay = None
            if stated is not None:
                # The element states its own axis (a freeform Mesh has none to read):
                # points in its own coordinates, millimetres on the selection.
                word = "axis"
                lay = _path_lay([tuple(c / _TO_MM for c in p) for p in stated])
                lay_override = None
            elif word != "world":
                geo = _geometry_of(elem)
                if geo is None:
                    raise _Unresolved("it has no geometry of its own")
                try:
                    lay = _lay_by(word, geo, context, container)
                except _Unresolved as first:
                    nearest = _auto_next(word, geo) if auto else None
                    if nearest is None:
                        raise
                    try:
                        lay = _lay_by(nearest, geo, context, container)
                    except _Unresolved:
                        raise first from None
                    word = nearest
            matrix = None
            if lay is not None:
                owner = lay.pop("owner", None)
                matrix = _world_matrix(owner if owner is not None else _geometry_of(elem),
                                       placement_matrices, opening_frames or {}, slices)
            if lay is not None and "path" in lay and lay_override is not None and (
                    lay_override.turn_cdeg or any(lay_override.shift_mm)):
                plan.warnings.append(
                    f"surfaces: {label}: Lay(turn_cdeg=, shift_mm=) does not apply to "
                    f"the axis lay of {key!r} and is left out")
                lay_override = None
            entry = _entry(word, lay, matrix, lay_override)
        except _Unresolved as exc:
            plan.warnings.append(
                f"surfaces: {label}: lay {word!r} of {key!r} cannot be resolved "
                f"({exc}); it uses the world frame")
            continue
        if entry is None:
            continue
        seen = plan.elements.setdefault(global_id, {})
        if key in seen:
            if seen[key] != entry:
                plan.warnings.append(
                    f"surfaces: {label}: {key!r} lies two ways on one element; "
                    f"the first is kept")
            continue
        seen[key] = entry
    return plan


# ----------------------------------------------------------------- the files

def sidecar_path(ifc_path: Path) -> Path:
    """``output.ifc`` -> ``output.surfaces.json``, beside it."""
    return ifc_path.with_name(ifc_path.stem + ".surfaces.json")


def write_surfaces(ifc_path: Path, plan: Optional[SurfacePlan]) -> Optional[Path]:
    """Write the sidecar and copy the textures it names beside ``ifc_path``.

    A plan with no surfaced material writes nothing, and removes a sidecar an
    earlier compile left there: its GlobalIds describe a model that is gone.
    """
    from lite_step.surfaces import sidecar

    target = sidecar_path(ifc_path)
    # The sidecar an earlier compile left describes a model that is gone. It goes
    # first, so a failure below leaves no sidecar rather than a stale one.
    if target.is_file():
        target.unlink()
    if plan is None or not plan.materials:
        return None

    textures: dict[str, dict] = {}
    for slug in sorted(plan.textures):
        planned = plan.textures[slug]
        files: dict[str, dict] = {}
        for kind in sorted(planned["files"]):
            for resolution, source in sorted(planned["files"][kind].items()):
                relative = f"textures/{slug}/{source.name}"
                data = source.read_bytes()
                destination = ifc_path.parent / relative
                if not (destination.is_file() and destination.read_bytes() == data):
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(data)
                files.setdefault(kind, {})[resolution] = {
                    "path": relative, "sha256": hashlib.sha256(data).hexdigest()}
        textures[slug] = {"source": planned["source"], "files": files,
                          "licence": planned["licence"]}
        if planned.get("authors"):
            textures[slug]["authors"] = list(planned["authors"])
        if planned.get("url"):
            textures[slug]["url"] = planned["url"]

    doc = {
        "surfaces": sidecar.VERSION, "frame": "z-up", "units": "mm",
        "textures": textures,
        "materials": {key: plan.materials[key] for key in sorted(plan.materials)},
        "elements": {gid: dict(sorted(plan.elements[gid].items()))
                     for gid in sorted(plan.elements)},
    }
    partial = target.with_name(target.name + ".part")
    try:
        sidecar.dump(doc, partial)
        os.replace(partial, target)
    finally:
        if partial.is_file():
            partial.unlink()
    return target
