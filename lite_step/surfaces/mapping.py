"""surfaces 1.1: a vertex of a face to UV coordinates. Standard library only.

The one implementation every consumer of ``<ifc stem>.surfaces.json`` uses. It
reproduces the contract's ``mapping.json`` within 1e-6.

Units: millimetres in, repeats out. V points up the image: a glTF writer stores
``(U, 1 - V)``, Blender takes ``(U, V)``.

The normal is always the FACE normal, never a smoothed vertex normal: a vertex
shared by faces that project differently has a different UV on each, which is
why :func:`mesh_uvs` returns one UV per triangle corner and leaves the vertex
split to the caller.
"""
from __future__ import annotations

import hashlib
import math
from typing import Mapping, Optional, Sequence

EPS = 1e-6

Vec = tuple[float, float, float]
UV = tuple[float, float]

#: The frame of an element and material with no ``elements`` entry.
WORLD_FRAME: dict = {"origin": (0.0, 0.0, 0.0), "u": (1.0, 0.0, 0.0), "v": (0.0, 0.0, 1.0)}


def sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def mul(a: Sequence[float], s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a: Sequence[float]) -> Vec:
    n = math.sqrt(dot(a, a))
    if n < 1e-12:
        raise ValueError("zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def _project(d: Vec, normal: Sequence[float], u: Sequence[float],
             v: Sequence[float]) -> tuple[float, float]:
    """Box projection in the frame (u, v, n = u x v). Millimetres (a, b)."""
    n = cross(u, v)
    dn, dv, du = abs(dot(normal, n)), abs(dot(normal, v)), abs(dot(normal, u))
    if dn >= dv - EPS and dn >= du - EPS:
        return dot(d, u), dot(d, v)      # the face lies in the u-v plane
    if dv >= du - EPS:
        return dot(d, u), dot(d, n)      # the face looks along v (a top, a soffit)
    return dot(d, n), dot(d, v)          # the face looks along u (an end)


def nearest_on_path(p: Sequence[float], path: Sequence[Sequence[float]]) -> tuple[Vec, Vec, float]:
    """Nearest point on the polyline: (point, segment direction, arc length to it).

    The first and the last segment extend without limit, so a two-point path is a
    plain frame. Ties go to the earliest segment.
    """
    best = None
    walked = 0.0
    last = len(path) - 2
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        seg = sub(b, a)
        length = math.sqrt(dot(seg, seg))
        t_dir = unit(seg)
        s = dot(sub(p, a), t_dir)
        lo = -math.inf if i == 0 else 0.0
        hi = math.inf if i == last else length
        s = min(max(s, lo), hi)
        q = add(a, mul(t_dir, s))
        gap = sub(p, q)
        dist = math.sqrt(dot(gap, gap))
        if best is None or dist < best[0] - EPS:
            best = (dist, q, t_dir, walked + s)
        walked += length
    if best is None:
        raise ValueError("a path needs two or more points")
    return best[1], best[2], best[3]


def unit_offset(global_id: str, material: str) -> UV:
    """``per_unit``: a fixed offset per element and material, in repeats, in [0, 1)."""
    h = hashlib.sha256(f"{global_id}|{material}".encode("utf-8")).digest()
    return (int.from_bytes(h[0:4], "big") / 2**32, int.from_bytes(h[4:8], "big") / 2**32)


#: ``vary.offset`` and ``vary.flip``: which image axes a per-element variation touches.
AXES = ("none", "u", "v", "uv")


def vary_transform(global_id: str, material: str,
                   vary: Optional[Mapping]) -> tuple[UV, tuple[bool, bool]]:
    """``vary`` (surfaces 1.1): the offset and the mirror of one element and material.

    Seeded by ``sha256("<GlobalId>|<material>")``, the hash ``per_unit`` uses: the
    offset is bytes 0-3 and 4-7 (as :func:`unit_offset`), each kept only on the axes
    ``vary["offset"]`` names; bit 0 of byte 8 mirrors U and bit 1 mirrors V, each
    only on the axes ``vary["flip"]`` names. ``None`` is no variation. The same
    GlobalId gives the same answer in every build.
    """
    if vary is None:
        return (0.0, 0.0), (False, False)
    offset_axes, flip_axes = vary["offset"], vary["flip"]
    if offset_axes not in AXES or flip_axes not in AXES:
        raise ValueError(f"vary axes must be one of {AXES}, got {offset_axes!r}, {flip_axes!r}")
    h = hashlib.sha256(f"{global_id}|{material}".encode("utf-8")).digest()
    du = int.from_bytes(h[0:4], "big") / 2**32 if "u" in offset_axes else 0.0
    dv = int.from_bytes(h[4:8], "big") / 2**32 if "v" in offset_axes else 0.0
    flip_u = "u" in flip_axes and bool(h[8] & 1)
    flip_v = "v" in flip_axes and bool(h[8] & 2)
    return (du, dv), (flip_u, flip_v)


def uv(point: Sequence[float], normal: Sequence[float], *,
       size_mm: Sequence[float], grain: str = "none",
       frame: Optional[Mapping] = None,
       path: Optional[Sequence[Sequence[float]]] = None,
       path_v: Optional[Sequence[float]] = None,
       offset: Sequence[float] = (0.0, 0.0),
       flip: Sequence[bool] = (False, False)) -> UV:
    """One vertex of one face. ``normal`` is the FACE normal, unit length.

    frame   ``{"origin", "u", "v"}``: a straight lay. ``None`` with ``path``
            ``None`` is the world frame.
    path    polyline in mm for ``lay: axis``; ``path_v`` is the reference
            direction across it (an ``elements`` entry's ``v``).
    offset  the ``per_unit`` or ``vary`` offset in repeats, added last.
    flip    ``vary``'s mirror: ``(U, V)``, each negated when true, before the offset.
    """
    if path is not None:
        if path_v is None:
            raise ValueError("a path needs path_v")
        q, t_dir, s = nearest_on_path(point, path)
        v_perp = unit(sub(path_v, mul(t_dir, dot(path_v, t_dir))))
        a, b = _project(sub(point, q), normal, t_dir, v_perp)
        n = cross(t_dir, v_perp)
        # along the path the first coordinate is the arc length, except on an end face
        dn, dv, du = abs(dot(normal, n)), abs(dot(normal, v_perp)), abs(dot(normal, t_dir))
        if not (du > dn + EPS and du > dv + EPS):
            a = s
    else:
        f = frame or WORLD_FRAME
        a, b = _project(sub(point, f["origin"]), normal, f["u"], f["v"])
    su, sv = size_mm
    if grain == "v":
        u_out, v_out = -b / su, a / sv
    else:
        u_out, v_out = a / su, b / sv
    if flip[0]:
        u_out = -u_out
    if flip[1]:
        v_out = -v_out
    return (u_out + offset[0], v_out + offset[1])


def face_normal(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> Vec:
    """Unit normal of triangle (a, b, c); ``(0, 0, 0)`` for a degenerate one."""
    n = cross(sub(b, a), sub(c, a))
    length = math.sqrt(dot(n, n))
    if length < 1e-12:
        return (0.0, 0.0, 0.0)
    return (n[0] / length, n[1] / length, n[2] / length)


def mesh_uvs(vertices: Sequence[Sequence[float]],
             triangles: Sequence[Sequence[int]], *,
             size_mm: Sequence[float], grain: str = "none",
             frame: Optional[Mapping] = None,
             path: Optional[Sequence[Sequence[float]]] = None,
             path_v: Optional[Sequence[float]] = None,
             offset: Sequence[float] = (0.0, 0.0),
             flip: Sequence[bool] = (False, False)) -> list[tuple[UV, UV, UV]]:
    """UVs of a triangle mesh: one ``(uv, uv, uv)`` per triangle, corner by corner.

    ``vertices`` are points in mm in the sidecar's frame (z-up, before any origin
    offset a consumer applies); ``triangles`` index them. Each triangle is mapped
    with its own normal, so a vertex two faces share can come back with two UVs:
    the caller splits it. Nothing is split or welded here. A degenerate triangle
    maps as a face in the frame's plane.

    The other arguments are :func:`uv`'s: an ``elements`` entry gives either
    ``frame`` (``origin``, ``u``, ``v``) or ``path`` with ``path_v`` (its ``v``);
    neither is the world frame.
    """
    out: list[tuple[UV, UV, UV]] = []
    for i0, i1, i2 in triangles:
        a, b, c = vertices[i0], vertices[i1], vertices[i2]
        normal = face_normal(a, b, c)
        kw = dict(size_mm=size_mm, grain=grain, frame=frame, path=path,
                  path_v=path_v, offset=offset, flip=flip)
        out.append((uv(a, normal, **kw), uv(b, normal, **kw), uv(c, normal, **kw)))
    return out


def element_arguments(material_entry: Mapping, element_entry: Optional[Mapping],
                      global_id: str, material: str) -> dict:
    """The keyword arguments of :func:`uv` / :func:`mesh_uvs` for one element and
    material, from the sidecar's ``materials`` entry and its ``elements`` entry
    (``None``: the world frame). Every consumer builds them here, so ``per_unit``
    and ``vary`` are applied the same way everywhere."""
    kw: dict = {"size_mm": tuple(material_entry["sizeMm"]), "grain": material_entry["grain"]}
    if element_entry is not None and element_entry.get("path") is not None:
        kw["path"] = [tuple(p) for p in element_entry["path"]]
        kw["path_v"] = tuple(element_entry["v"])
    elif element_entry is not None:
        kw["frame"] = {"origin": tuple(element_entry["origin"]), "u": tuple(element_entry["u"]),
                       "v": tuple(element_entry["v"])}
    if material_entry["repeat"]["kind"] == "per_unit":
        kw["offset"] = unit_offset(global_id, material)
    vary = material_entry.get("vary")
    if vary is not None:
        kw["offset"], kw["flip"] = vary_transform(global_id, material, vary)
    return kw
