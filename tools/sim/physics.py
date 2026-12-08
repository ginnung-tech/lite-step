"""Heat and air on one lattice, any step: ``ginnung.physics`` (sim-solver 1.14).

The everyday engine for what OpenFOAM and FDS answer slowly: how air moves and warms around hot
surfaces, how hot every element's surface and inside get, with radiation between surfaces. One static
lattice of cubes (the voxels' grid padded with air) and a step the person chooses, from 0.01 s to an hour:
every part of the method is unconditionally stable (``physics_kernels``), so a long step loses detail,
never the run.

``Lattice`` + ``Simulation`` are the engine, usable on any grid (the tests build small ones); ``solve``
reads a run folder (``voxels`` with owners, ``materials``, ``spaces``) and writes a result like
``openfoam.air``'s, so one picture serves both.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

try:
    from scipy import ndimage
except ImportError:  # pragma: no cover - refused by name in _wp()
    ndimage = None

from tools.sim.records import SimError, write_json

AIR_CP = 1005.0
AIR_K = 0.026
AIR_NU = 1.5e-5            # m2/s, at 20 °C (1.8e-5 Pa s over 1.2 kg/m3)
CS = 0.17                  # Smagorinsky
PRT = 0.5                  # turbulent Prandtl
FIRST_GAP_M = 0.001        # the surface layer's first gap
SWEEPS = 6                 # Jacobi sweeps per implicit diffusion
CG_TOL = 1.0e-4            # the pressure solve's residual, relative
CG_MAX = 400
SETTLE = 0.05             # low Mach: the share of the gap between the gas carried and its state closed each step
#: About this far apart (m) the points of an element's cloud lie; within it of a hot element, every face cell.
POINT_STEP_M = 0.3
ROOM_AIR_SHARE = 0.05
TOLERANCE_T = 2.0
MAX_CELLS = 100_000_000


def _wp():
    try:
        import warp as wp
    except ImportError as e:  # pragma: no cover - the dependency is in requirements-sim
        raise SimError("needs", "ginnung.physics needs NVIDIA Warp and SciPy: pip install -e .[physics] (warp-lang, scipy)") from e
    if ndimage is None:  # pragma: no cover
        raise SimError("needs", "ginnung.physics needs SciPy: pip install -e .[physics] (warp-lang, scipy)")
    wp.config.quiet = True
    wp.init()
    return wp


def layer_gaps(half_cell: float, nodes: int, first: float = FIRST_GAP_M) -> np.ndarray:
    """The gaps of a surface layer: ``nodes`` gaps from the face to the cell's centre, the first ``first``
    (or an even share when the half cell is too thin for it), growing geometrically to fill ``half_cell``."""
    first = min(first, half_cell / nodes)
    if abs(first * nodes - half_cell) < 1e-12:
        return np.full(nodes, first)
    lo, hi = 1.0, 10.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        total = first * (r ** nodes - 1) / (r - 1)
        lo, hi = (r, hi) if total < half_cell else (lo, r)
    gaps = first * r ** np.arange(nodes)
    return gaps * half_cell / gaps.sum()


def hemisphere(rays: int) -> np.ndarray:
    """Cosine-weighted directions over the half-sphere about +z, stratified: (rays, 3)."""
    n = int(round(math.sqrt(rays)))
    out = []
    for a in range(n):
        for b in range(rays // n):
            u1 = (a + 0.5) / n
            u2 = (b + 0.5) / (rays // n)
            r, phi = math.sqrt(u1), 2 * math.pi * u2 + 0.5 * a      # turned per ring, so rays do not line up
            out.append((r * math.cos(phi), r * math.sin(phi), math.sqrt(max(0.0, 1 - u1))))
    return np.array(out, dtype=np.float32)


def face_directions(rays: int) -> np.ndarray:
    """Per face direction (0 -x … 5 +z), its rays: (6, rays, 3)."""
    local = hemisphere(rays)
    out = np.zeros((6, rays, 3), dtype=np.float32)
    for d in range(6):
        axis, sign = d // 2, (1.0 if d % 2 else -1.0)
        a1, a2 = [a for a in range(3) if a != axis]
        out[d, :, axis] = sign * local[:, 2]
        out[d, :, a1] = local[:, 0]
        out[d, :, a2] = local[:, 1]
    return out


def air_labels(air: np.ndarray, open_: Optional[tuple] = None) -> tuple[np.ndarray, int]:
    """The air's connected parts: cells joined across faces, only faces open at all (``open_``) when given."""
    if open_ is None:
        return ndimage.label(air)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.arange(air.size).reshape(air.shape)
    a_list, b_list = [], []
    for axis, o in enumerate(open_):
        n = air.shape[axis]
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, n - 1), slice(1, n)
        inner = [slice(None)] * 3
        inner[axis] = slice(1, n)
        joined = air[tuple(lo)] & air[tuple(hi)] & (o[tuple(inner)] > 0)
        a_list.append(idx[tuple(lo)][joined])
        b_list.append(idx[tuple(hi)][joined])
    a = np.concatenate(a_list)
    b = np.concatenate(b_list)
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(air.size, air.size))
    _n, comp = connected_components(g, directed=False)
    comp = comp.reshape(air.shape)
    # renumber the air's parts 1..n, solids 0, as ndimage.label does
    ids = np.unique(comp[air])
    lut = np.zeros(comp.max() + 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return np.where(air, lut[comp], 0), len(ids)


def closed_pockets(air: np.ndarray, sides_open: bool, open_: Optional[tuple] = None) -> tuple[np.ndarray, list[float]]:
    """Pockets of air that touch no open boundary (the top always, the sides when open): (per cell its pocket's
    number, -1 for a solid or air that reaches outside; each pocket's cell count). Face-connected, through
    faces open at all (``open_``)."""
    labels, n = air_labels(air, open_)
    open_ = set(np.unique(labels[:, :, -1]).tolist())
    if sides_open:
        for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
            open_ |= set(np.unique(edge).tolist())
    closed = [lab for lab in range(1, n + 1) if lab not in open_]
    ids = np.full(n + 1, -1, np.int32)
    ids[closed] = np.arange(len(closed), dtype=np.int32)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    return ids[labels], [float(sizes[lab]) for lab in closed]


@dataclass
class Fire:
    """A fire over the cells ``lo`` to ``hi`` (exclusive), its largest heat release ``kw``, lit at ``start_s``
    and put out at ``end_s`` (None: burns to the end), growing from when it is lit as ``1000 (t / growth_s)^2``
    kW (``growth_s`` 0: at full heat at once). Fuel given off before it is put out still burns after."""
    lo: tuple[int, int, int]
    hi: tuple[int, int, int]
    kw: float
    growth_s: float = 0.0
    start_s: float = 0.0
    end_s: Optional[float] = None

    def wanted_w(self, t: float) -> float:
        if t <= self.start_s or (self.end_s is not None and t > self.end_s):
            return 0.0
        if self.growth_s <= 0:
            return self.kw * 1000.0
        return min(self.kw, 1000.0 * ((t - self.start_s) / self.growth_s) ** 2) * 1000.0


RADIANT = 0.3
O2_AMBIENT = 0.232


def air_density(t_c):
    """kg/m3 of air at ``t_c`` °C and one atmosphere (an ideal gas)."""
    return 101325.0 * 0.02896 / (8.314462618 * (np.asarray(t_c, np.float64) + 273.15))


@dataclass
class Lattice:
    """What the engine is given. ``kind``: 0 air, 1 a solved solid, 2 a solid held at ``hot_c``. Per cell
    ``k`` (W/mK), ``rhoc`` (J/m3K) and ``eps`` (emissivity); ``t0`` the start temperature (°C)."""
    kind: np.ndarray
    k: np.ndarray
    rhoc: np.ndarray
    eps: np.ndarray
    t0: np.ndarray
    h: float
    hot_c: float = 0.0
    ambient_c: float = 20.0
    wind: tuple[float, float] = (0.0, 0.0)       # m/s at 10 m, x and y
    fire: Optional[Fire] = None
    # The share of each face between two air cells that air passes through (``open_faces``): (x, y, z) arrays
    # shaped as the faces, (nx+1, ny, nz) and so on. None: every such face whole. 0 shuts a face.
    open: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None


DETAIL = 4             # the model's voxels are this many times finer than the solver's cells (solver.json needs)
WHOLE = 0.999          # a face open by at least this share is whole
SLIVER_CELLS = 8       # a volume of fewer cells is a sliver beside a surface: it joins the neighbour it is most open to
JOINS = WHOLE          # only whole faces join two cells into one volume of air; a face open in part is a passage (air_graph)


def open_faces(fine_air: np.ndarray, d: int) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Cells of ``d`` x ``d`` x ``d`` fine voxels from a fine grid of air (True) and solid (its sides multiples
    of ``d``): (which cells are air, and the open share of every face, x, y, z, shaped as the faces).

    A cell is air when at least half of it is, unless a whole fine layer across it is solid with air on both
    sides (a pane, a door leaf, a thin wall in the cell's middle): that cell stays solid, so a thin element keeps
    its cells and its heat as before; a leaf with a gap under it does not shut its layer whole, and the cell under
    it stays air. A face between two cells passes air through the narrowest fine
    layer between the two cells' middles: its share is the least, over those ``d`` layers across the passage,
    of how much of the face's footprint each layer leaves open. That is the pressure test's rule for a hole
    (the narrowest cross-section on the way through) and it lets a gap smaller than a cell through: the 5 cm
    under a door on 10 cm cells is a face half open where the leaf shuts the rest. It reads a gap as straight:
    two layers open at different heights count as open where either is. Faces on the domain's edge are whole."""
    shp = fine_air.shape
    n = tuple(s // d for s in shp)
    if any(s != c * d for s, c in zip(shp, n)):
        raise ValueError(f"the fine grid {shp} is not a whole number of {d}-voxel cells")
    f = fine_air.astype(np.float32)
    air = f.reshape(n[0], d, n[1], d, n[2], d).mean(axis=(1, 3, 5)) >= 0.5
    for axis in range(3):
        g = np.moveaxis(f, axis, 0)
        others = [n[a] for a in range(3) if a != axis]
        s = g.reshape(n[axis], d, others[0], d, others[1], d).mean(axis=(3, 5))   # (cell, layer, cell, cell)
        open_ = s > 0
        before = np.maximum.accumulate(open_, axis=1)
        after = np.maximum.accumulate(open_[:, ::-1], axis=1)[:, ::-1]
        split = np.zeros_like(open_)
        split[:, 1:-1] = ~open_[:, 1:-1] & before[:, :-2] & after[:, 2:]
        air &= ~np.moveaxis(split.any(axis=1), 0, axis)
    out = []
    for axis in range(3):
        g = np.moveaxis(f, axis, 0)                               # the passage's axis first
        m = n[axis]
        others = [n[a] for a in range(3) if a != axis]
        layer = g.reshape(m * d, others[0], d, others[1], d).mean(axis=(2, 4))
        o = np.ones((m + 1, others[0], others[1]), np.float32)
        if m > 1:
            narrow = layer[d // 2: d // 2 + (m - 1) * d].reshape(m - 1, d, others[0], others[1]).min(axis=1)
            o[1:m] = np.where(narrow >= WHOLE, 1.0, narrow)
        out.append(np.moveaxis(o, 0, axis))
    return air, (out[0], out[1], out[2])


def _face_pairs(labels: np.ndarray, open_: tuple):
    """Per axis, the labels either side of every face open in part between two different volumes and its share."""
    for axis, o in enumerate(open_):
        m = labels.shape[axis]
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, m - 1), slice(1, m)
        la, lb, share = labels[tuple(lo)], labels[tuple(hi)], o[tuple(hi)]
        g = (la > 0) & (lb > 0) & (la != lb) & (share > 0)
        yield la[g], lb[g], share[g]


def air_graph(air: np.ndarray, open_: tuple, h: float, origin: np.ndarray, sides_open: bool,
              rooms: Optional[list[tuple[str, np.ndarray, np.ndarray]]] = None) -> dict:
    """The air as a graph, as a pressure test sees it: volumes of air joined by whole faces (``JOINS``), and
    the passages between volumes (faces open in part: a gap under a door, round a window), each
    with its open area (m2), its number of faces and its middle. The volume that reaches the open boundary is
    ``outside``; every other names the rooms (``rooms``: ref, lo cell, hi cell) most of whose air it holds."""
    joined = tuple(np.where(o >= JOINS, o, 0.0) for o in open_)
    labels, n = air_labels(air, joined)
    # slivers (fewer than SLIVER_CELLS cells, all their faces open in part: along a slab's edge, under a leaf)
    # join the neighbour they are most open to, until none is left
    for _ in range(8):
        sizes = np.bincount(labels.ravel(), minlength=n + 1)
        if not ((sizes[1:] > 0) & (sizes[1:] < SLIVER_CELLS)).any():
            break
        shared: dict[tuple[int, int], float] = {}          # (sliver, neighbour) -> open share summed over faces
        for la, lb, share in _face_pairs(labels, open_):
            for x, y, s in zip(la.tolist(), lb.tolist(), share.tolist()):
                for p, q in ((x, y), (y, x)):
                    if sizes[p] < SLIVER_CELLS:
                        shared[(p, q)] = shared.get((p, q), 0.0) + s
        into: dict[int, tuple[float, int]] = {}
        for (p, q), s in shared.items():
            if p not in into or (s, sizes[q]) > (into[p][0], sizes[into[p][1]]):
                into[p] = (s, q)
        lut = np.arange(n + 1)
        for p, (_s, q) in into.items():
            # a sliver joins the neighbour it is most open to; of two slivers open most to each other the
            # smaller (or lower id) joins the other, so no pair swaps places
            if not (q in into and into[q][1] == p and (sizes[q], q) < (sizes[p], p)):
                lut[p] = q
        if (lut == np.arange(n + 1)).all():
            break
        for _ in range(n):                                  # follow a chain of slivers to where it ends
            nxt = lut[lut]
            if (nxt == lut).all():
                break
            lut = nxt
        labels = lut[labels]
        ids = np.unique(labels[labels > 0])
        renum = np.zeros(n + 1, np.int64)
        renum[ids] = np.arange(1, len(ids) + 1)
        labels = renum[labels]
        n = len(ids)
    edge = set(np.unique(labels[:, :, -1]).tolist())
    if sides_open:
        for e in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
            edge |= set(np.unique(e).tolist())
    edge.discard(0)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    nodes = []
    for lab in range(1, n + 1):
        node = {"id": lab, "cells": int(sizes[lab]), "volumeM3": round(float(sizes[lab]) * h ** 3, 4), "outside": lab in edge, "rooms": []}
        nodes.append(node)
    for ref, lo, hi in rooms or []:
        box = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        found, counts = np.unique(box[box > 0], return_counts=True)
        if len(found):
            nodes[int(found[np.argmax(counts)]) - 1]["rooms"].append(ref)
    passages: dict[tuple[int, int], dict] = {}
    for axis, o in enumerate(open_):
        m = air.shape[axis]
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        inner = [slice(None)] * 3
        lo[axis], hi[axis], inner[axis] = slice(0, m - 1), slice(1, m), slice(1, m)
        la, lb, share = labels[tuple(lo)], labels[tuple(hi)], o[tuple(inner)]
        gap = (la > 0) & (lb > 0) & (la != lb) & (share > 0)
        if not gap.any():
            continue
        where = np.argwhere(gap)
        for (c, a_, b_, s) in zip(where, la[gap], lb[gap], share[gap]):
            key = (int(min(a_, b_)), int(max(a_, b_)))
            p = passages.setdefault(key, {"between": list(key), "areaM2": 0.0, "faces": 0, "_sum": np.zeros(3)})
            p["areaM2"] += float(s) * h * h
            p["faces"] += 1
            # the face lies between the lower cell c and the next along the axis
            p["_sum"] += origin + (c.astype(np.float64) + 0.5 + np.eye(3)[axis] * 0.5) * h
    edges = []
    for p in passages.values():
        at = p.pop("_sum") / p["faces"]
        p["at"] = [round(float(x), 3) for x in at]
        p["areaM2"] = round(p["areaM2"], 5)
        edges.append(p)
    edges.sort(key=lambda e: -e["areaM2"])
    return {"airGraph": "1.0", "cellM": h, "joinsAt": JOINS, "volumes": nodes, "passages": edges}


PARTITION_T = 2.5      # air_t is stored as regions within this of every cell's value (sim-solver 1.15)
NO_REGION = 4294967295
PARTITION_BLOCK = 32


def partition_regions(lo: np.ndarray, hi: np.ndarray, known: np.ndarray, span: float) -> tuple[np.ndarray, int]:
    """Regions of cells whose values stay within ``span`` of each other over every frame (``lo`` and ``hi``
    each cell's lowest and highest), for storing a field as one value per region (sim-solver 1.15): (each
    cell's region, NO_REGION where not ``known``; how many). Blocks of 32, 16, 8, 4 and 2 cells that fit are
    taken first, largest first; then neighbouring regions are joined, the pair with the smallest joint span
    first, while the joint span still fits. Joined along faces only."""
    n = np.array(known.shape)
    region = np.full(known.shape, -1, np.int64)
    taken = ~known
    rid = 0
    lo_k = np.where(known, lo, np.inf)
    hi_k = np.where(known, hi, -np.inf)
    s = PARTITION_BLOCK
    while s >= 2:
        shp = tuple(int(np.ceil(x / s)) for x in n)
        pad = [(0, shp[a] * s - int(n[a])) for a in range(3)]

        def blocks(a, fill):
            return np.pad(a, pad, constant_values=fill).reshape(shp[0], s, shp[1], s, shp[2], s)
        fits = (~blocks(taken, True).any(axis=(1, 3, 5))) & (blocks(hi_k, -np.inf).max(axis=(1, 3, 5)) - blocks(lo_k, np.inf).min(axis=(1, 3, 5)) <= span)
        if fits.any():
            ids = np.full(fits.shape, -1, np.int64)
            ids[fits] = np.arange(rid, rid + int(fits.sum()))
            rid += int(fits.sum())
            full = np.repeat(np.repeat(np.repeat(ids, s, 0), s, 1), s, 2)[:n[0], :n[1], :n[2]]
            put = full >= 0
            region[put] = full[put]
            taken = taken | put
        s //= 2
    rest = known & (region < 0)
    region[rest] = np.arange(rid, rid + int(rest.sum()))
    rid += int(rest.sum())
    if rid == 0:
        return np.full(known.shape, NO_REGION, np.uint32), 0
    rlo = np.full(rid, np.inf)
    rhi = np.full(rid, -np.inf)
    np.minimum.at(rlo, region[known], lo[known])
    np.maximum.at(rhi, region[known], hi[known])
    a_list, b_list = [], []
    for axis in range(3):
        r = np.moveaxis(region, axis, 0)
        a, b = r[:-1].ravel(), r[1:].ravel()
        m = (a >= 0) & (b >= 0) & (a != b)
        a_list.append(np.minimum(a[m], b[m]))
        b_list.append(np.maximum(a[m], b[m]))
    pairs = np.unique(np.stack([np.concatenate(a_list), np.concatenate(b_list)], axis=1), axis=0) if a_list else np.zeros((0, 2), np.int64)
    if len(pairs):
        joint = np.maximum(rhi[pairs[:, 0]], rhi[pairs[:, 1]]) - np.minimum(rlo[pairs[:, 0]], rlo[pairs[:, 1]])
        pairs = pairs[np.argsort(joint, kind="stable")]
        pairs = pairs[joint[np.argsort(joint, kind="stable")] <= span]
    parent = np.arange(rid)

    def root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs.tolist():
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        l, h = min(rlo[ra], rlo[rb]), max(rhi[ra], rhi[rb])
        if h - l <= span:
            parent[rb] = ra
            rlo[ra], rhi[ra] = l, h
    roots = np.array([root(i) for i in range(rid)])
    _u, final = np.unique(roots, return_inverse=True)
    out = np.full(known.shape, NO_REGION, np.uint32)
    out[known] = final[region[known]].astype(np.uint32)
    return out, int(final.max()) + 1


def region_values(values: np.ndarray, regions: np.ndarray, count: int) -> np.ndarray:
    """One frame's value per region: the middle of its cells' lowest and highest."""
    known = regions != NO_REGION
    labels = regions[known].astype(np.int64) + 1
    v = values[known].astype(np.float64)
    idx = np.arange(1, count + 1)
    lo = np.asarray(ndimage.minimum(v, labels, idx), np.float64)
    hi = np.asarray(ndimage.maximum(v, labels, idx), np.float64)
    return ((lo + hi) * 0.5).astype(np.float32)


MG_SWEEPS = 2          # damped Jacobi sweeps before and after each coarse correction (even: ping-pong buffers)
MG_COARSEST = 24       # sweeps on the coarsest level (even)
MG_OMEGA = 0.8
MG_SMALLEST = 4        # stop coarsening once a side would drop below this many cells


def mg_levels(air: np.ndarray, sides_open: bool, open_: Optional[tuple] = None) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """The multigrid hierarchy for the pressure operator on ``air``: per level the face weights ``wx`` (nx+1,
    ny, nz), ``wy``, ``wz`` (a face between two cells of the level: how many fine faces between air cells cross
    it) and ``open`` (per cell: how many of its fine faces open onto ambient pressure). Level 0 is the
    operator ``laplace`` applies; each next level is blocks of 2 x 2 x 2 (Galerkin, piecewise constant)."""
    nx, ny, nz = air.shape
    f = np.float32
    wx = np.zeros((nx + 1, ny, nz), f)
    wx[1:nx] = air[1:] & air[:-1]
    wy = np.zeros((nx, ny + 1, nz), f)
    wy[:, 1:ny] = air[:, 1:] & air[:, :-1]
    wz = np.zeros((nx, ny, nz + 1), f)
    wz[:, :, 1:nz] = air[:, :, 1:] & air[:, :, :-1]
    if open_ is not None:
        wx, wy, wz = wx * open_[0], wy * open_[1], wz * open_[2]   # a gap's share of its face (open_faces)
    op = np.zeros(air.shape, f)
    op[:, :, -1] += air[:, :, -1]
    if sides_open:
        op[0] += air[0]
        op[-1] += air[-1]
        op[:, 0] += air[:, 0]
        op[:, -1] += air[:, -1]
    levels = [(wx, wy, wz, op)]

    def pad(a, axes):
        widths = [(0, (a.shape[ax] % 2) if ax in axes else 0) for ax in range(3)]
        return np.pad(a, widths)

    def pairs(a, axes):
        a = pad(a, axes)
        for ax in axes:
            a = a.take(range(0, a.shape[ax], 2), axis=ax) + a.take(range(1, a.shape[ax], 2), axis=ax)
        return a

    while min(op.shape) >= 2 * MG_SMALLEST:
        cx, cy, cz = ((n + 1) // 2 for n in op.shape)
        # a coarse face is every other fine face across, summed over the 2 x 2 fine faces in it
        fx = wx[0::2]
        fx = np.pad(fx, ((0, cx + 1 - fx.shape[0]), (0, 0), (0, 0)))
        fy = wy[:, 0::2]
        fy = np.pad(fy, ((0, 0), (0, cy + 1 - fy.shape[1]), (0, 0)))
        fz = wz[:, :, 0::2]
        fz = np.pad(fz, ((0, 0), (0, 0), (0, cz + 1 - fz.shape[2])))
        wx, wy, wz = pairs(fx, (1, 2)), pairs(fy, (0, 2)), pairs(fz, (0, 1))
        op = pairs(op, (0, 1, 2))
        levels.append((wx, wy, wz, op))
    return levels


class Simulation:
    def __init__(self, lat: Lattice, device: Optional[str] = None, low_mach: bool = True):
        wp = self.wp = _wp()
        from tools.sim import physics_kernels as K
        self.K = K
        self.lat = lat
        self.device = device or ("cuda:0" if wp.is_cuda_available() else "cpu")
        nx, ny, nz = lat.kind.shape
        self.shape = (nx, ny, nz)
        dev = self.device
        h = lat.h
        f32 = np.float32
        self.kind = wp.array(lat.kind.astype(np.int8), dtype=wp.int8, device=dev)
        self.k = wp.array(lat.k.astype(f32), dtype=float, device=dev)
        self.rhoc = wp.array(lat.rhoc.astype(f32), dtype=float, device=dev)
        self.eps = wp.array(lat.eps.astype(f32), dtype=float, device=dev)
        t0 = lat.t0.astype(f32).copy()
        t0[lat.kind == 2] = lat.hot_c
        self.t = wp.array(t0, dtype=float, device=dev)
        self.t_tmp = wp.zeros(self.shape, dtype=float, device=dev)
        self.t_old = wp.zeros(self.shape, dtype=float, device=dev)
        self.wind = wp.vec3(float(lat.wind[0]), float(lat.wind[1]), 0.0)
        self.sides_open = 0 if (lat.wind[0] or lat.wind[1]) else 1
        self.ground_wind = h                         # the profile's lowest height, one cell
        # velocities, what holds them, and the held values
        solid = lat.kind != 0
        faces = self._held(solid)
        # the open share of every face (Lattice.open): 1 where not given; a shut face (0) is held at 0
        shapes = [(nx + 1, ny, nz), (nx, ny + 1, nz), (nx, ny, nz + 1)]
        opens = [np.ones(s, f32) if lat.open is None else np.asarray(lat.open[a], f32) for a, s in enumerate(shapes)]
        for a, o in enumerate(opens):
            if o.shape != shapes[a]:
                raise ValueError(f"Lattice.open[{a}] is {o.shape}, the faces are {shapes[a]}")
        faces = [(m | (opens[a] <= 0), hd, np.where(opens[a] <= 0, 0.0, s)) for a, (m, hd, s) in enumerate(faces)]
        self.open = [wp.array(o, dtype=float, device=dev) for o in opens]
        self.fixed = [wp.array(m.astype(np.int8), dtype=wp.int8, device=dev) for m, _h, _s in faces]
        self.held = [wp.array(hd.astype(f32), dtype=float, device=dev) for _m, hd, _s in faces]
        self.vel = [wp.array(s.astype(f32), dtype=float, device=dev) for _m, _h, s in faces]
        self.vel_tmp = [wp.zeros_like(a) for a in self.vel]
        self.vel_src = [wp.zeros_like(a) for a in self.vel]
        self.nu = wp.zeros(self.shape, dtype=float, device=dev)
        self.flux = [wp.zeros_like(a) for a in self.vel]
        self.vmax = wp.zeros(1, dtype=float, device=dev)
        self.substeps: list[int] = []
        # pressure
        self.phi = wp.zeros(self.shape, dtype=float, device=dev)
        self.b = wp.zeros(self.shape, dtype=float, device=dev)
        self.r = wp.zeros(self.shape, dtype=float, device=dev)
        self.z = wp.zeros(self.shape, dtype=float, device=dev)
        self.p = wp.zeros(self.shape, dtype=float, device=dev)
        self.ap = wp.zeros(self.shape, dtype=float, device=dev)
        self.diag = wp.zeros(self.shape, dtype=float, device=dev)
        self.s1 = wp.zeros(1, dtype=wp.float64, device=dev)
        self.s2 = wp.zeros(1, dtype=wp.float64, device=dev)
        self.s3 = wp.zeros(1, dtype=wp.float64, device=dev)
        wp.launch(K.diagonal, self.shape, [self.kind, self.sides_open, self.diag], device=dev)
        # the multigrid that preconditions the CG: per level its weights, diagonal, unknowns and right side
        self.mg = []
        for wx_, wy_, wz_, op_ in mg_levels(lat.kind == 0, self.sides_open == 1, None if lat.open is None else tuple(opens)):
            dg = op_ + wx_[:-1] + wx_[1:] + wy_[:, :-1] + wy_[:, 1:] + wz_[:, :, :-1] + wz_[:, :, 1:]
            arr = lambda a: wp.array(np.ascontiguousarray(a, np.float32), dtype=float, device=dev)
            self.mg.append({"wx": arr(wx_), "wy": arr(wy_), "wz": arr(wz_), "diag": arr(dg),
                            "x": wp.zeros(dg.shape, dtype=float, device=dev),
                            "b": wp.zeros(dg.shape, dtype=float, device=dev),
                            "tmp": wp.zeros(dg.shape, dtype=float, device=dev)})
        self.diag = wp.array(np.maximum(self.mg[0]["diag"].numpy(), 1.0), dtype=float, device=dev)
        self.mg[0]["x"] = self.z
        self.mg[0]["b"] = self.r
        self.use_mg = True
        self.sbb = wp.zeros(1, dtype=wp.float64, device=dev)
        self.srr = wp.zeros(1, dtype=wp.float64, device=dev)
        self.cg_count = wp.zeros(1, dtype=int, device=dev)
        self.cg_cond = wp.zeros(1, dtype=int, device=dev)
        self._project_graph = None
        # low Mach: each air cell's expansion rate (1/s), and the closed pockets of air whose expansion sums to 0
        self.low_mach = low_mach
        self.expand = wp.zeros(self.shape, dtype=float, device=dev)
        self.t_carried = wp.zeros(self.shape, dtype=float, device=dev)
        self.pending = wp.zeros(self.shape, dtype=float, device=dev)
        self.rt = wp.zeros(self.shape, dtype=float, device=dev)
        region, counts = closed_pockets(lat.kind == 0, self.sides_open == 1, None if lat.open is None else tuple(opens))
        self.n_pockets = len(counts)
        self.region = wp.array(region, dtype=int, device=dev)
        self.pocket_sums = wp.zeros(max(1, self.n_pockets), dtype=wp.float64, device=dev)
        self.pocket_counts = wp.array(np.asarray(counts if counts else [1.0], np.float64), dtype=wp.float64, device=dev)
        # each closed pocket keeps the air it starts with: its pressure rises as it heats
        in_pocket = region >= 0
        mass = (np.bincount(region[in_pocket], weights=air_density(t0[in_pocket]), minlength=self.n_pockets)
                / np.maximum(np.asarray(counts), 1.0)).tolist() if self.n_pockets else [1.2]
        self.pocket_mass = wp.array(np.asarray(mass, np.float64), dtype=wp.float64, device=dev)
        self.pocket_inv_t = wp.zeros(max(1, self.n_pockets), dtype=wp.float64, device=dev)
        self.pocket_p = wp.array(np.full(max(1, self.n_pockets), 101325.0, np.float32), dtype=float, device=dev)
        self.blocks = (nx * ny * nz + K.TILE - 1) // K.TILE
        # the fire: oxygen and soot in the air, what it released, how many of its cells were short of air
        # oxygen, fuel and soot are kg/m3, carried in flux form: their mass is kept as the gas expands
        # the gas itself (kg/m3), carried as they are: what the fire and the faces heat, what the shares are of
        self.rho_outside = float(air_density(lat.ambient_c))
        self.rho = wp.array(air_density(t0).astype(np.float32), dtype=float, device=dev)
        self.o2_outside = O2_AMBIENT * self.rho_outside
        self.o2 = wp.array((O2_AMBIENT * air_density(t0)).astype(np.float32), dtype=float, device=dev)
        self.soot = wp.zeros(self.shape, dtype=float, device=dev)
        self.fuel = wp.zeros(self.shape, dtype=float, device=dev)
        self.wanted = 0.0
        self.released = wp.zeros(1, dtype=float, device=dev)
        self.short = wp.zeros(1, dtype=int, device=dev)
        self.short_steps = 0
        self.first_short: Optional[float] = None
        # faces of the solids on the air
        self._faces(lat)
        self.time = 0.0
        if self.sides_open == 0:
            self.project()

    # ---------------------------------------------------------------- set up

    def _held(self, solid: np.ndarray):
        """Per face array (x, y, z): which faces are held, at what, and the velocity to start from. Next to a
        solid: 0. The ground: 0. With a wind, the four sides: the wind at the face's height, and the air
        starts moving with it."""
        nx, ny, nz = self.shape
        h = self.lat.h
        wx, wy = self.lat.wind
        windy = bool(wx or wy)
        out = []
        for axis, n in ((0, nx), (1, ny), (2, nz)):
            shp = list(self.shape)
            shp[axis] += 1
            pad = [(0, 0)] * 3
            pad[axis] = (1, 1)
            s = np.pad(solid, pad, constant_values=False)
            lo = [slice(None)] * 3
            hi = [slice(None)] * 3
            lo[axis] = slice(0, n + 1)
            hi[axis] = slice(1, n + 2)
            fixed = s[tuple(lo)] | s[tuple(hi)]
            if axis == 2:
                fixed[:, :, 0] = True
            speed = (wx, wy, 0.0)[axis]
            z = (np.arange(shp[2]) + (0.0 if axis == 2 else 0.5)) * h
            prof = (np.maximum(z, h) / 10.0) ** 0.2
            blowing = np.broadcast_to((speed * prof)[None, None, :], shp).astype(np.float64)
            start = np.where(fixed, 0.0, blowing) if windy else np.zeros(shp)
            held = np.zeros(shp)
            if axis < 2 and windy:
                ends = [slice(None)] * 3
                for e in (0, n):
                    ends[axis] = e
                    fixed[tuple(ends)] = True
                    held[tuple(ends)] = blowing[tuple(ends)]
                    start[tuple(ends)] = blowing[tuple(ends)]
            out.append((fixed, held, start))
        return out

    def _faces(self, lat: Lattice):
        wp, K = self.wp, self.K
        dev = self.device
        kind = lat.kind
        nx, ny, nz = self.shape
        cells, dirs = [], []
        mask = np.zeros(self.shape, dtype=np.int16)
        for d in range(6):
            axis, sgn = d // 2, (1 if d % 2 else -1)
            nb = np.full(self.shape, -1, dtype=np.int8)
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if sgn > 0:
                dst[axis], src[axis] = slice(0, -1), slice(1, None)
            else:
                dst[axis], src[axis] = slice(1, None), slice(0, -1)
            nb[tuple(dst)] = kind[tuple(src)]
            on = (kind != 0) & (nb == 0)
            mask |= (on.astype(np.int16) << d)
        solid_with = np.argwhere(mask > 0)
        base = np.full(self.shape, -1, dtype=np.int32)
        counts = np.array([bin(int(m)).count("1") for m in mask[tuple(solid_with.T)]], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]]) if len(counts) else np.zeros(0, dtype=np.int64)
        base[tuple(solid_with.T)] = starts
        for (i, j, k), m in zip(solid_with, mask[tuple(solid_with.T)]):
            for d in range(6):
                if (int(m) >> d) & 1:
                    cells.append((i, j, k))
                    dirs.append(d)
        self.n_faces = len(cells)
        self.face_cells_np = np.array(cells, dtype=np.int32).reshape(-1, 3)
        self.face_dirs_np = np.array(dirs, dtype=np.int32)
        nf = max(self.n_faces, 1)
        self.face_cell = wp.array(self.face_cells_np if self.n_faces else np.zeros((1, 3), np.int32), dtype=wp.vec3i, device=dev)
        self.face_dir = wp.array(self.face_dirs_np if self.n_faces else np.zeros(1, np.int32), dtype=int, device=dev)
        self.face_base = wp.array(base, dtype=int, device=dev)
        self.face_mask = wp.array(mask.astype(np.int8), dtype=wp.int8, device=dev)
        gaps = layer_gaps(lat.h / 2, K.LAYER)
        self.gaps = K.vec8(*[float(g) for g in gaps])
        start = lat.t0[tuple(self.face_cells_np.T)] if self.n_faces else np.zeros(1)
        self.layer = wp.array(np.repeat(np.asarray(start, np.float32)[:, None], K.LAYER, axis=1), dtype=float, device=dev)
        hotf = lat.kind[tuple(self.face_cells_np.T)] == 2 if self.n_faces else np.zeros(1, bool)
        tf = np.where(hotf, lat.hot_c, start).astype(np.float32) if self.n_faces else np.zeros(1, np.float32)
        self.t_face = wp.array(tf, dtype=float, device=dev)
        epsf = lat.eps[tuple(self.face_cells_np.T)].astype(np.float32) if self.n_faces else np.zeros(1, np.float32)
        self.eps_face = wp.array(epsf, dtype=float, device=dev)
        self.conv_h = wp.zeros(nf, dtype=float, device=dev)
        self.back_q = wp.zeros(nf, dtype=float, device=dev)
        self.irr = wp.zeros(nf, dtype=float, device=dev)
        self.jface = wp.zeros(nf, dtype=float, device=dev)
        self.air_ha = wp.zeros(self.shape, dtype=float, device=dev)
        self.air_hat = wp.zeros(self.shape, dtype=float, device=dev)
        self.solid_q = wp.zeros(self.shape, dtype=float, device=dev)
        self.hits = wp.zeros((nf, K.RAYS), dtype=int, device=dev)
        if self.n_faces:
            dirs_ = wp.array(face_directions(K.RAYS), dtype=wp.vec3, device=dev)
            wp.launch(K.cast_rays, (self.n_faces, K.RAYS), [self.face_cell, self.face_dir, dirs_, self.kind,
                                                             self.face_base, self.face_mask, self.hits], device=dev)
        self.fire_view = wp.zeros(nf, dtype=float, device=dev)
        fire = lat.fire
        if fire is not None and self.n_faces:
            centre = wp.vec3(*[0.5 * (a + b) for a, b in zip(fire.lo, fire.hi)])
            wp.launch(K.view_fire, self.n_faces, [self.face_cell, self.face_dir, self.kind, centre, wp.vec3i(*fire.lo),
                                                  wp.vec3i(*fire.hi), self.fire_view], device=dev)
            view = self.fire_view.numpy() / (lat.h * lat.h)
            self.fire_view = wp.array(view.astype(np.float32), dtype=float, device=dev)
        amb = self.lat.ambient_c + 273.15
        self.sky = float(K.SIGMA * amb ** 4)
        # irradiance at the start: what the faces see as they start
        if self.n_faces:
            self.radiate()

    # ---------------------------------------------------------------- the steps

    def _dot(self, a, b, out):
        """``out[0] += a . b`` (zero ``out`` first), a block of K.TILE cells adding once."""
        self.wp.launch_tiled(self.K.dot, dim=[self.blocks], inputs=[a.reshape(-1), b.reshape(-1), out],
                             block_dim=self.K.TILE, device=self.device)

    def project(self):
        """Make the velocities divergence-free: solve ``A phi = b`` by CG preconditioned
        with a multigrid V-cycle (``mg_levels``), warm-started.

        On CUDA the whole solve is one CUDA graph, captured on the first call and replayed after: the loop runs
        on the device (``wp.capture_while``), testing the residual every iteration, with no read by the host. At
        10 cm cells Python launching ~8 kernels an iteration, and waiting on each test, was half of every step."""
        wp = self.wp
        if self._project_graph is None and self.device.startswith("cuda"):
            with wp.ScopedCapture(device=self.device) as capture:
                self._project_body()
            self._project_graph = capture.graph
        if self._project_graph is not None:
            wp.capture_launch(self._project_graph)
        else:
            self._project_body()

    def cg_last(self) -> int:
        """How many CG iterations the last pressure solve took (reads the device)."""
        return int(self.cg_count.numpy()[0])

    def _precondition(self):
        """``z = M r``: a multigrid V-cycle, or the diagonal (``use_mg`` False)."""
        if self.use_mg:
            self._vcycle(0)
        else:
            self.wp.launch(self.K.precondition, self.shape, [self.r, self.diag, self.z], device=self.device)

    def _smooth(self, lv, sweeps, from_zero):
        """``sweeps`` damped Jacobi sweeps on level ``lv`` (an even number: x -> tmp -> x)."""
        wp, K, L = self.wp, self.K, self.mg[lv]
        shape = L["diag"].shape
        for s in range(sweeps):
            src, dst = (L["x"], L["tmp"]) if s % 2 == 0 else (L["tmp"], L["x"])
            wp.launch(K.mg_smooth, shape, [src, L["b"], L["wx"], L["wy"], L["wz"], L["diag"], MG_OMEGA,
                                           1 if (from_zero and s == 0) else 0, dst], device=self.device)

    def _vcycle(self, lv):
        wp, K, L = self.wp, self.K, self.mg[lv]
        if lv == len(self.mg) - 1:
            self._smooth(lv, MG_COARSEST, True)
            return
        self._smooth(lv, MG_SWEEPS, True)
        C = self.mg[lv + 1]
        wp.launch(K.mg_restrict, C["diag"].shape, [L["x"], L["b"], L["wx"], L["wy"], L["wz"], L["diag"], C["b"]],
                  device=self.device)
        self._vcycle(lv + 1)
        wp.launch(K.mg_prolong, L["diag"].shape, [C["x"], L["diag"], L["x"]], device=self.device)
        self._smooth(lv, MG_SWEEPS, False)

    def _project_body(self):
        wp, K = self.wp, self.K
        dev, h = self.device, self.lat.h
        u, v, w = self.vel
        wp.launch(K.divergence, self.shape, [u, v, w, *self.open, self.kind, self.expand, h, self.b], device=dev)
        # r = b - A phi (warm start)
        wp.launch(K.mg_apply, self.shape, [self.phi, self.mg[0]["wx"], self.mg[0]["wy"], self.mg[0]["wz"], self.mg[0]["diag"], self.ap], device=dev)
        wp.copy(self.r, self.b)
        wp.launch(K.subtract, self.shape, [self.r, self.ap], device=dev)
        self._precondition()
        wp.copy(self.p, self.z)
        self.s1.zero_()
        self._dot(self.r, self.z, self.s1)      # rz
        self.sbb.zero_()
        self._dot(self.b, self.b, self.sbb)
        self.srr.zero_()
        self._dot(self.r, self.r, self.srr)
        self.cg_count.zero_()
        wp.launch(K.cg_go_on, 1, [self.sbb, self.srr, self.cg_count, CG_MAX, CG_TOL * CG_TOL, 0, self.cg_cond], device=dev)
        wp.capture_while(self.cg_cond, self._cg_iteration)
        for axis, a in enumerate(self.vel):
            wp.launch(K.subtract_gradient, a.shape, [a, self.phi, self.kind, self.fixed[axis], axis, self.sides_open], device=dev)

    def _cg_iteration(self):
        wp, K, dev = self.wp, self.K, self.device
        wp.launch(K.mg_apply, self.shape, [self.p, self.mg[0]["wx"], self.mg[0]["wy"], self.mg[0]["wz"], self.mg[0]["diag"], self.ap], device=dev)
        self.s2.zero_()
        self._dot(self.p, self.ap, self.s2)
        wp.launch(K.axpy_pair, self.shape, [self.s1, self.s2, self.p, self.ap, self.phi, self.r], device=dev)
        self._precondition()
        self.s3.zero_()
        self._dot(self.r, self.z, self.s3)      # rz new
        wp.launch(K.new_direction, self.shape, [self.s3, self.s1, self.z, self.p], device=dev)
        wp.copy(self.s1, self.s3)
        self.srr.zero_()
        self._dot(self.r, self.r, self.srr)
        wp.launch(K.cg_go_on, 1, [self.sbb, self.srr, self.cg_count, CG_MAX, CG_TOL * CG_TOL, 1, self.cg_cond], device=dev)

    def carry(self, values, dt: float):
        """Carries each value with the air, conservatively (what one cell loses its neighbour gains), in as many
        sub-steps as keep the fastest face under one cell per sub-step."""
        wp, K = self.wp, self.K
        dev, h = self.device, self.lat.h
        self.vmax.zero_()
        wp.launch(K.fastest, self.shape, [*self.vel, self.kind, self.vmax], device=dev)
        vmax = float(self.vmax.numpy()[0])
        n = max(1, math.ceil(vmax * dt / (0.9 * h)))
        self.substeps.append(n)
        sub = dt / n
        for c, outside, by_gas in values:
            for _ in range(n):
                for axis, a in enumerate(self.vel):
                    wp.launch(K.face_flux, a.shape, [c, self.kind, a, axis, sub / h, outside, self.open[axis], self.flux[axis]], device=dev)
                wp.launch(K.apply_flux, self.shape, [c, self.kind, self.flux[0], self.flux[1], self.flux[2], *self.vel, *self.open, sub / h, by_gas], device=dev)

    def radiate(self):
        wp, K = self.wp, self.K
        dev = self.device
        wp.launch(K.radiosity, self.n_faces, [self.t_face, self.eps_face, self.irr, self.jface], device=dev)
        wp.launch(K.irradiate, self.n_faces, [self.hits, self.jface, self.sky, self.sky, self.fire_view, self.released,
                                              RADIANT, self.irr], device=dev)

    def step(self, dt: float):
        wp, K = self.wp, self.K
        dev, h = self.device, self.lat.h
        shape = self.shape
        u, v, w = self.vel
        amb = float(self.lat.ambient_c)
        # --- the air: carried, pushed up, mixed, made divergence-free
        for axis, a in enumerate(self.vel):
            wp.launch(K.advect_face, a.shape, [a, axis, u, v, w, dt / h, self.wind, self.ground_wind, h, self.vel_tmp[axis]], device=dev)
        fire = self.lat.fire
        if self.n_pockets:
            self.pocket_inv_t.zero_()
            wp.launch(K.sum_inverse_t, shape, [self.t, self.region, self.pocket_inv_t], device=dev)
            wp.launch(K.pocket_pressure, self.n_pockets, [self.pocket_mass, self.pocket_inv_t, self.pocket_counts, self.pocket_p], device=dev)
        # The air carries its heat (rho T) and its mass, not degrees: mixing a thin hot parcel with a dense cold one
        # by degrees made gas out of nothing (avg rho x avg T > rho T), half again too heavy in a fire's plume.
        wp.launch(K.to_heat, shape, [self.t, self.rho, self.kind, self.rt], device=dev)
        carried = [(self.rt, self.rho_outside * amb, 0.0), (self.rho, self.rho_outside, 0.0)] + (
            [(self.o2, self.o2_outside, 0.0), (self.soot, 0.0, 0.0), (self.fuel, 0.0, 0.0)] if fire is not None else [])
        self.carry(carried, dt)
        wp.launch(K.from_heat, shape, [self.rt, self.rho, self.kind, self.t], device=dev)
        wp.copy(self.t_carried, self.t)
        for axis in range(3):
            self.vel[axis].assign(self.vel_tmp[axis])
        if fire is not None:
            self.released.zero_()
            size = tuple(b - a for a, b in zip(fire.lo, fire.hi))
            self.wanted = fire.wanted_w(self.time + dt)
            wp.launch(K.release_fuel, size, [self.rho, self.fuel, self.kind, wp.vec3i(*fire.lo), self.wanted,
                                             float(int(np.prod(size))), dt, h ** 3], device=dev)
            wp.launch(K.combust, shape, [self.t, self.o2, self.fuel, self.soot, self.kind, self.rho, dt, h ** 3, 1.0 - RADIANT,
                                         self.released], device=dev)
        # --- low Mach: how fast the gas grows this step (the fire's heat now, the rest's from the last step)
        if self.low_mach:
            if self.n_pockets:
                self.pocket_sums.zero_()
            wp.launch(K.expansion, shape, [self.t, self.t_carried, self.kind, self.rho, self.region, self.pocket_p, dt, SETTLE,
                                           self.pending, self.expand, self.pocket_sums], device=dev)
            if self.n_pockets:
                wp.launch(K.close_pockets, shape, [self.region, self.pocket_sums, self.pocket_counts, self.expand], device=dev)
        wp.launch(K.buoyancy, (shape[0], shape[1], shape[2] + 1), [self.vel[2], self.t, self.kind, dt, amb + 273.15], device=dev)
        wp.launch(K.eddy_viscosity, shape, [u, v, w, self.kind, h, CS, AIR_NU, self.nu], device=dev)
        for axis, a in enumerate(self.vel):
            self.vel_src[axis].assign(a)
            for _ in range(SWEEPS // 2):
                wp.launch(K.diffuse_face, a.shape, [a, self.vel_src[axis], self.fixed[axis], self.nu, axis, dt / (h * h), self.vel_tmp[axis]], device=dev)
                wp.launch(K.diffuse_face, a.shape, [self.vel_tmp[axis], self.vel_src[axis], self.fixed[axis], self.nu, axis, dt / (h * h), a], device=dev)
            wp.launch(K.hold_faces, a.shape, [a, self.fixed[axis], self.held[axis]], device=dev)
        self.project()
        # --- heat: the faces, the air in front of them, the solids behind
        wp.copy(self.t_carried, self.t)       # what heats the gas from here on grows it in the next step
        if self.n_faces:
            wp.launch(K.surface_layer, self.n_faces, [self.face_cell, self.face_dir, self.kind, self.t, self.k, self.rhoc, self.eps,
                                                      u, v, w, self.irr, self.gaps, dt, float(self.lat.hot_c),
                                                      self.layer, self.t_face, self.conv_h, self.back_q], device=dev)
            self.air_ha.zero_()
            self.air_hat.zero_()
            self.solid_q.zero_()
            wp.launch(K.gather_faces, self.n_faces, [self.face_cell, self.face_dir, self.t_face, self.conv_h, self.back_q, h * h,
                                                     self.air_ha, self.air_hat, self.solid_q], device=dev)
            wp.launch(K.air_from_faces, shape, [self.t, self.kind, self.air_ha, self.air_hat, self.rho, dt, h ** 3], device=dev)
        self.t_old.assign(self.t)
        for _ in range(SWEEPS // 2):
            wp.launch(K.conduct, shape, [self.t, self.t_old, self.kind, self.k, self.rhoc, self.solid_q, dt, h, self.t_tmp], device=dev)
            wp.launch(K.conduct, shape, [self.t_tmp, self.t_old, self.kind, self.k, self.rhoc, self.solid_q, dt, h, self.t], device=dev)
        alpha = AIR_K / (1.2 * AIR_CP)
        self.t_old.assign(self.t)
        for _ in range(SWEEPS // 2):
            wp.launch(K.diffuse_air, shape, [self.t, self.t_old, self.kind, self.nu, PRT, alpha, dt / (h * h), amb, 1, self.rho, *self.open, self.t_tmp], device=dev)
            wp.launch(K.diffuse_air, shape, [self.t_tmp, self.t_old, self.kind, self.nu, PRT, alpha, dt / (h * h), amb, 1, self.rho, *self.open, self.t], device=dev)
        # The gas's own mass does not diffuse; what it holds diffuses as its share (kg per kg), weighted by mass
        # like heat, so a share stays a share (diffused as kg/m3 beside an undiffused gas, oxygen fell below its
        # 0.15 floor where nothing burnt).
        if fire is not None:
            for a, share_outside in ((self.o2, O2_AMBIENT), (self.soot, 0.0), (self.fuel, 0.0)):
                wp.launch(K.from_heat, shape, [a, self.rho, self.kind, self.rt], device=dev)       # the share
                self.t_old.assign(self.rt)
                for _ in range(SWEEPS // 2):
                    wp.launch(K.diffuse_air, shape, [self.rt, self.t_old, self.kind, self.nu, PRT, alpha, dt / (h * h), share_outside, 1, self.rho, *self.open, self.t_tmp], device=dev)
                    wp.launch(K.diffuse_air, shape, [self.t_tmp, self.t_old, self.kind, self.nu, PRT, alpha, dt / (h * h), share_outside, 1, self.rho, *self.open, self.rt], device=dev)
                wp.launch(K.to_heat, shape, [self.rt, self.rho, self.kind, a], device=dev)
        if self.n_faces:
            self.radiate()
        # --- low Mach: the growth of what heated the gas after the pressure solve, for the next one
        if self.low_mach:
            wp.launch(K.heat_growth, shape, [self.t, self.t_carried, self.kind, self.rho, self.region, self.pocket_p, dt,
                                             self.pending], device=dev)
        self.time += dt

    # ---------------------------------------------------------------- reading

    def temperature(self) -> np.ndarray:
        return self.t.numpy()

    def velocity(self) -> np.ndarray:
        out = self.wp.zeros((*self.shape, 3), dtype=float, device=self.device)
        u, v, w = self.vel
        self.wp.launch(self.K.cell_velocity, self.shape, [u, v, w, self.kind, out], device=self.device)
        return out.numpy()

    def faces(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(cells (n, 3), directions (n,), face temperatures °C (n,))."""
        return self.face_cells_np, self.face_dirs_np, self.t_face.numpy()[:self.n_faces]

    def fire_state(self) -> tuple[float, float]:
        """The heat the fire released in the last step and the heat it asked for (W): less released than
        asked is a fire short of air (its fuel goes unburnt, with the flow)."""
        return float(self.released.numpy()[0]), float(self.wanted)

    def unburnt(self) -> np.ndarray:
        return self.fuel.numpy()

    def smoke(self) -> np.ndarray:
        """The share of light one metre of the air stops: ``1 - exp(-8700 x soot kg/m3)``; NaN in solids."""
        out = 1.0 - np.exp(-8700.0 * np.maximum(self.soot.numpy().astype(np.float64), 0.0))
        out[self.lat.kind != 0] = np.nan
        return out

    def oxygen(self) -> np.ndarray:
        """Oxygen's share of the gas's mass."""
        return self.o2.numpy() / self.gas_density()

    def gas_density(self) -> np.ndarray:
        """kg/m3 of the gas in each cell, as carried with the flow."""
        return self.rho.numpy()

    def state_density(self) -> np.ndarray:
        """kg/m3 the gas would have at its temperature as an ideal gas: one atmosphere, or its closed pocket's
        pressure. Beside ``gas_density``, how far the carried gas and its temperature have drifted apart."""
        rho = air_density(self.t.numpy())
        region = self.region.numpy()
        if self.n_pockets:
            p = self.pocket_p.numpy().astype(np.float64)
            pocket = region >= 0
            rho[pocket] *= p[region[pocket]] / 101325.0
        return rho.astype(np.float32)

    def pocket_pressures(self) -> np.ndarray:
        """Each closed pocket of air's pressure (Pa)."""
        return self.pocket_p.numpy()[:self.n_pockets].astype(np.float64)

    def irradiance(self) -> np.ndarray:
        return self.irr.numpy()[:self.n_faces]


# ====================================================================================== the run folder

def _complete(m: dict) -> bool:
    return all(m.get(k) is not None for k in ("densityKgPerM3", "conductivityWPerMK", "specificHeatJPerKgK", "emissivity"))


def one_material(mats: list[dict]) -> Optional[dict]:
    """An element's matter as one solid: its one material, or its layers together (density by thickness,
    heat capacity by mass, conductivity in series, emissivity of the first). None when any says too little."""
    if not mats or not all(_complete(m) for m in mats):
        return None
    if len(mats) == 1:
        m = mats[0]
        return {"name": m["name"], "rho": m["densityKgPerM3"], "k": m["conductivityWPerMK"], "cp": m["specificHeatJPerKgK"], "eps": m["emissivity"]}
    if not all(m.get("thicknessM") for m in mats):
        return None
    th = np.array([m["thicknessM"] for m in mats], dtype=np.float64)
    mass = th * np.array([m["densityKgPerM3"] for m in mats], dtype=np.float64)
    return {"name": " + ".join(m["name"] for m in mats), "rho": float(mass.sum() / th.sum()),
            "k": float(th.sum() / sum(ti / m["conductivityWPerMK"] for ti, m in zip(th, mats))),
            "cp": float(sum(mi * m["specificHeatJPerKgK"] for mi, m in zip(mass, mats)) / mass.sum()), "eps": mats[0]["emissivity"]}


def solid_cells(surface: np.ndarray, owners: np.ndarray, room_boxes) -> tuple[np.ndarray, np.ndarray]:
    """The solid cells and their owners. Air is what reaches the grid's sides or top or fills a room's box;
    the rest is solid, each cell owned by the nearest owned surface cell."""
    solid = solid_mask(surface, room_boxes)
    return solid, nearest_owner(solid, owners)


def nearest_owner(solid: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """Each solid cell's owner: that of the nearest cell a surface of an owner passes through."""
    if not (owners > 0).any():
        return np.zeros(solid.shape, np.int64)
    _d, idx = ndimage.distance_transform_edt(owners <= 0, return_indices=True)
    return np.where(solid, owners[idx[0], idx[1], idx[2]], 0).astype(np.int64)


def solid_mask(surface: np.ndarray, room_boxes) -> np.ndarray:
    """Air is what reaches the grid's sides or top or fills a room's box; the rest (surfaces and what they
    enclose) is solid."""
    labels, _n = ndimage.label(surface == 0)
    air = set(np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
                                        labels[:, -1].ravel(), labels[:, :, -1].ravel()])).tolist())
    for lo, hi in room_boxes:
        inside = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        found, counts = np.unique(inside[inside > 0], return_counts=True)
        air |= {lab for lab, c in zip(found.tolist(), counts.tolist()) if c >= ROOM_AIR_SHARE * inside.size}
    air.discard(0)
    return ~np.isin(labels, list(air))


def cloud_cells(mask: np.ndarray, others: np.ndarray, step: int, near: Optional[np.ndarray] = None) -> np.ndarray:
    """An element's cells to show: those facing air or another element, one per ``step``-cell bin, every one
    inside ``near``, and the one deepest inside it."""
    inner = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=1)
    face = mask & ~(inner & ~others)
    face = mask & ~inner if face.sum() == 0 else face
    cells = np.argwhere(face)
    _u, first = np.unique(cells // max(1, step), axis=0, return_index=True)
    picked = cells[np.sort(first)]
    if near is not None:
        close = cells[near[tuple(cells.T)]]
        if len(close):
            picked = np.unique(np.vstack([picked, close]), axis=0)
    depth = ndimage.distance_transform_edt(mask)
    deepest = np.array(np.unravel_index(int(np.argmax(depth)), mask.shape))
    if not (picked == deepest).all(axis=1).any():
        picked = np.vstack([picked, deepest[None, :]])
    return picked


def plan_axes(points: np.ndarray) -> np.ndarray:
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    if len(xy) < 3 or np.allclose(xy, 0):
        return np.eye(3)
    w, v = np.linalg.eigh(xy.T @ xy)
    along = np.array([*v[:, int(np.argmax(w))], 0.0])
    along /= np.linalg.norm(along)
    up = np.array([0.0, 0.0, 1.0])
    return np.array([along, np.cross(up, along), up])


def box_record(points: np.ndarray, axes: np.ndarray, grow: float) -> dict:
    local = points @ axes.T
    lo, hi = local.min(axis=0) - grow, local.max(axis=0) + grow
    return {"origin": [round(float(v), 6) for v in lo @ axes], "axes": [[round(float(c), 9) for c in a] for a in axes],
            "sizeM": [round(float(v), 6) for v in np.maximum(hi - lo, 0.01)]}


def raw_in(box: dict, points: np.ndarray) -> np.ndarray:
    axes, origin, size = np.array(box["axes"]), np.array(box["origin"]), np.array(box["sizeM"])
    local = (points - origin) @ axes.T / size
    return np.round(np.clip(local, 0.0, 1.0) * 65535.0).astype("<u2")


def _npy(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def _npy_bytes(a: np.ndarray, descr: str) -> bytes:
    import io
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(a.astype(descr)), allow_pickle=False)
    return buf.getvalue()


def solve(run: Path) -> None:
    """Reads ``<run>/in``, runs the lattice, writes ``<run>/out`` (contract sim-solver 1.14)."""
    started = time.perf_counter()
    run = Path(run)
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    inputs = scenario["inputs"]
    model = run / "in" / "model"
    vox = json.loads((model / "voxels.json").read_text(encoding="utf-8"))
    if "owners" not in vox:
        raise SimError("needs", "voxels must be exported with owners: true")
    surface = _npy(model / vox["file"]).astype(np.uint8)
    owners = _npy(model / vox["owners"]).astype(np.int64)
    items = json.loads((model / "materials.json").read_text(encoding="utf-8"))["items"]
    elements = vox["elements"]
    if [e["globalId"] for e in elements] != [m["globalId"] for m in items]:
        raise SimError("materials", "materials.json and voxels.json do not list the same elements in the same order")
    spaces = json.loads((model / "spaces.json").read_text(encoding="utf-8"))
    fine = float(vox["cellM"])
    cell = float(inputs.get("cell_m", fine))
    detail = max(1, int(round(cell / fine)))                    # 0.2.0: the voxels are `detail` times finer
    if abs(detail * fine - cell) > 1e-6 * cell:
        raise SimError("inputs.cell_m", f"the voxels' cell of {fine:g} m does not divide the cell of {cell:g} m")
    hot_c, start_c, ambient_c = float(inputs["hot_c"]), float(inputs["start_c"]), float(inputs["ambient_c"])
    duration, frame_s, dt = float(inputs["duration_s"]), float(inputs["frame_s"]), float(inputs["dt_s"])
    if frame_s < dt:
        raise SimError("inputs.frame_s", f"{frame_s:g} s between pictures is shorter than the step of {dt:g} s")
    margin, above = float(inputs["margin_m"]), float(inputs["above_m"])
    fire_kw = float(inputs.get("fire_kw", 0.0))
    hot_refs = list(inputs.get("hot", []))
    if fire_kw <= 0 and not hot_refs:
        raise SimError("inputs", "nothing to simulate: give a fire (fire_kw and fire_at) or hot elements")
    if fire_kw > 0 and "fire_at" not in inputs:
        raise SimError("inputs.fire_at", "a fire needs fire_at, the point it stands on")
    assumptions: list[str] = []
    events: list[dict] = []

    by_name: dict[str, list[int]] = {}
    for n, e in enumerate(elements, start=1):
        by_name.setdefault(e["ref"], []).append(n)
        by_name.setdefault(e["globalId"], []).append(n)
    hot: list[int] = []
    for i, ref in enumerate(hot_refs):
        if ref not in by_name:
            raise SimError(f"inputs.hot[{i}]", f"the model has no element '{ref}' with geometry")
        hot += by_name[ref]
    hot = sorted(set(hot))

    # --- the lattice, padded with air; the model read `detail` times finer and gathered into cells (0.2.0)
    pad_side, pad_top = int(round(margin / cell)), int(round(above / cell))
    nxf, nyf, nzf = surface.shape
    nx0, ny0, nz0 = (int(math.ceil(s / detail)) for s in surface.shape)
    nx, ny, nz = nx0 + 2 * pad_side, ny0 + 2 * pad_side, nz0 + pad_top
    if nx * ny * nz > MAX_CELLS:
        raise SimError("inputs.cell_m", f"{nx} x {ny} x {nz} cells of {cell:g} m is more than {MAX_CELLS:,}: use a larger cell")
    fs = np.zeros((nx * detail, ny * detail, nz * detail), dtype=np.uint8)
    fo = np.zeros(fs.shape, dtype=np.uint16)
    p = pad_side * detail
    fs[p:p + nxf, p:p + nyf, :nzf] = surface
    fo[p:p + nxf, p:p + nyf, :nzf] = owners
    origin = np.array(vox["origin"], dtype=np.float64) - np.array([pad_side, pad_side, 0]) * cell

    def cell_of(p) -> np.ndarray:
        return np.floor((np.asarray(p, dtype=np.float64) - origin) / cell).astype(np.int64)

    rooms = []
    for s in spaces["items"]:
        outline = np.array(s["outline"], dtype=np.float64)
        lo = np.array([outline[:, 0].min(), outline[:, 1].min(), s["floorM"]])
        hi = np.array([outline[:, 0].max(), outline[:, 1].max(), s["floorM"] + s["heightM"]])
        rooms.append({"ref": s["ref"], "lo": lo, "hi": hi})
    room_cells = [(np.clip(cell_of(r["lo"]), 0, [nx, ny, nz]), np.clip(cell_of(r["hi"]) + 1, 0, [nx, ny, nz])) for r in rooms]
    fine_rooms = [(lo * detail, hi * detail) for lo, hi in room_cells]
    fine_solid = solid_mask(fs, fine_rooms)
    air_c, open_ = open_faces(~fine_solid, detail)
    solid = ~air_c
    # an owner per cell: of the surfaces in it (any one), then each solid cell the nearest one's
    block_owner = fo.reshape(nx, detail, ny, detail, nz, detail).max(axis=(1, 3, 5)).astype(np.int64)
    whose = nearest_owner(solid, block_owner)
    del fs, fo, fine_solid
    shut = sum(int(((o[tuple(slice(1, -1) if a == ax else slice(None) for a in range(3))] <= 0)
                    & np.take(air_c, range(0, air_c.shape[ax] - 1), axis=ax)
                    & np.take(air_c, range(1, air_c.shape[ax]), axis=ax)).sum()) for ax, o in enumerate(open_))
    partial = sum(int(((o > 0) & (o < 1)).sum()) for o in open_)

    # --- matter per cell
    kind = np.where(solid, 1, 0).astype(np.int8)
    k = np.zeros(kind.shape)
    rhoc = np.zeros(kind.shape)
    eps = np.zeros(kind.shape)
    inert, thin = [], []
    mats: dict[int, dict] = {}
    for o in sorted(set(np.unique(whose).tolist()) - {0}):
        mask = whose == o
        if o in hot:
            kind[mask] = 2
            mat = one_material(items[o - 1]["materials"])
            eps[mask] = mat["eps"] if mat else 0.9
            continue
        mat = one_material(items[o - 1]["materials"])
        if mat is None:
            inert.append(elements[o - 1]["ref"])
            k[mask], rhoc[mask], eps[mask] = 1e-6, 1e3, 0.9            # passes no heat, holds next to none
            continue
        mats[o] = mat
        scale = 1.0
        t_el = elements[o - 1].get("thicknessM")
        if t_el is not None and 0 < t_el < cell:
            scale = cell / t_el
            thin.append(f"{elements[o - 1]['ref']} ({t_el * 1000:.0f} mm)")
        k[mask] = mat["k"] * scale
        rhoc[mask] = mat["rho"] * mat["cp"] / scale
        eps[mask] = mat["eps"]
    t0 = np.full(kind.shape, ambient_c)
    t0[kind != 0] = start_c
    for lo, hi in room_cells:
        box = t0[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        box[kind[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] == 0] = start_c

    fire = None
    if fire_kw > 0:
        at = cell_of(inputs["fire_at"])
        side = max(1, int(round(float(inputs.get("fire_size_m", 0.5)) / cell)))
        lo = (int(at[0] - side // 2), int(at[1] - side // 2), int(at[2]))
        hi = (lo[0] + side, lo[1] + side, lo[2] + side)
        if min(lo) < 0 or hi[0] > nx or hi[1] > ny or hi[2] > nz:
            raise SimError("inputs.fire_at", "the fire's cube does not fit inside the domain")
        if np.all(kind[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] != 0):
            raise SimError("inputs.fire_at", "the fire's cube holds no air: it stands inside a solid")
        start_s = float(inputs.get("fire_start_s", 0.0))
        end_s = float(inputs["fire_end_s"]) if "fire_end_s" in inputs else None
        if end_s is not None and end_s <= start_s:
            raise SimError("inputs.fire_end_s", f"the fire is put out at {end_s:g} s, not after it is lit at {start_s:g} s")
        fire = Fire(lo, hi, kw=fire_kw, growth_s=float(inputs.get("fire_growth_s", 0.0)), start_s=start_s, end_s=end_s)

    wind_ms, wind_from = float(inputs.get("wind_ms", 0.0)), float(inputs.get("wind_from_deg", 270.0))
    to = math.radians(wind_from + 180.0)
    wind = (wind_ms * math.sin(to), wind_ms * math.cos(to))
    lat = Lattice(kind, k, rhoc, eps, t0, cell, hot_c=hot_c, ambient_c=ambient_c, wind=wind, fire=fire, open=open_)
    sim = Simulation(lat)
    print(f"ginnung.physics: {nx}x{ny}x{nz} = {nx * ny * nz:,} cells of {cell:g} m on {sim.device}, {sim.n_faces:,} faces on the air", flush=True)

    # --- what the picture shows of the elements
    out = run / "out"
    out.mkdir(parents=True, exist_ok=True)
    graph = air_graph(kind == 0, open_, cell, origin, sim.sides_open == 1, [(r["ref"], lo, hi) for r, (lo, hi) in zip(rooms, room_cells)])
    write_json(out / "air-graph.json", graph)
    print(f"ginnung.physics: the air is {len(graph['volumes'])} volume(s) joined by {len(graph['passages'])} passage(s); "
          f"{partial:,} face(s) open in part, {shut:,} shut inside the air", flush=True)
    step = max(1, int(round(POINT_STEP_M / cell)))
    near = ndimage.binary_dilation(kind == 2, iterations=step) if (kind == 2).any() else None
    if fire is not None:
        firebox = np.zeros(kind.shape, bool)
        firebox[fire.lo[0]:fire.hi[0], fire.lo[1]:fire.hi[1], fire.lo[2]:fire.hi[2]] = True
        near = ndimage.binary_dilation(firebox, iterations=2 * step) if near is None else near | ndimage.binary_dilation(firebox, iterations=2 * step)
    owner_rows, cloud_c, cloud_o = [], [], []
    for o in sorted(set(np.unique(whose).tolist()) - {0}):
        if o not in mats and o not in hot:
            continue
        mask = whose == o
        cells = cloud_cells(mask, solid & ~mask, step, near)
        centres = origin + (np.argwhere(mask) + 0.5) * cell
        axes = plan_axes(centres)
        owner_rows.append({"ref": elements[o - 1]["ref"], "globalId": elements[o - 1]["globalId"] or None, "in": "element",
                           **box_record(centres, axes, cell / 2)})
        cloud_c.append(cells)
        cloud_o.append(np.full(len(cells), len(owner_rows) - 1))
    pcells = np.vstack(cloud_c) if cloud_c else np.zeros((0, 3), dtype=np.int64)
    pown = np.concatenate(cloud_o) if cloud_o else np.zeros(0, dtype=np.int64)
    praw = np.zeros((len(pcells), 3), dtype="<u2")
    pworld = origin + (pcells + 0.5) * cell
    for o in np.unique(pown):
        praw[pown == o] = raw_in(owner_rows[int(o)], pworld[pown == o])
    if len(pcells) > 65535:
        raise SimError("solids", f"{len(pcells)} points for the elements: more than 65,535")
    flat_of = np.ravel_multi_index(tuple(pcells.T), kind.shape) if len(pcells) else np.zeros(0, np.int64)
    fcells, _fdirs, _tf = sim.faces()
    face_flat = np.ravel_multi_index(tuple(fcells.T), kind.shape) if len(fcells) else np.zeros(0, np.int64)

    # --- the run
    frames = int(math.floor(duration / frame_s + 1e-9)) + 1
    per_frame = max(1, int(round(frame_s / dt)))
    spans = {"air_t": [math.inf, -math.inf], "air_v": 0.0, "t": [math.inf, -math.inf], "smoke": 0.0}
    hottest: dict[str, float] = {}
    hrr: list[float] = []
    short_at = None
    progress = (out / "progress.jsonl").open("w", encoding="utf-8")

    def write(name: str, f: int, data: np.ndarray, descr: str) -> None:
        target = out / name / f"{f:05d}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_npy_bytes(data, descr))

    last_t = last_v = None
    t_lo = np.full(kind.shape, np.inf)
    t_hi = np.full(kind.shape, -np.inf)
    for f in range(frames):
        if f > 0:
            released = wanted = 0.0
            for _ in range(per_frame):
                sim.step(dt)
                if fire is not None:
                    q, want = sim.fire_state()
                    released += q
                    wanted += want
            hrr.append(released / per_frame)
            if fire is not None and short_at is None and wanted > 0 and released < 0.9 * wanted:
                short_at = round(sim.time, 3)
        else:
            hrr.append(0.0)
        t = sim.temperature()
        air_t = np.where(kind == 0, t, np.nan)
        vel = sim.velocity()
        known = air_t[np.isfinite(air_t)]
        spans["air_t"] = [min(spans["air_t"][0], float(known.min())), max(spans["air_t"][1], float(known.max()))]
        spans["air_v"] = max(spans["air_v"], float(np.linalg.norm(vel, axis=-1).max()))
        write("air_t", f, air_t, "<f4")
        t_lo = np.fmin(t_lo, air_t)
        t_hi = np.fmax(t_hi, air_t)
        write("air_v", f, vel, "<f4")
        if fire is not None:
            smoke = sim.smoke()
            spans["smoke"] = max(spans["smoke"], float(np.nanmax(smoke)))
            write("smoke", f, smoke, "<f4")
        # a cell on the air shows its hottest face; any other its centre
        _c, _d, tf = sim.faces()
        surf = np.full(kind.size, -np.inf)
        np.maximum.at(surf, face_flat, tf.astype(np.float64))
        values = t.ravel()[flat_of].astype(np.float64)
        sv = surf[flat_of]
        values = np.where(np.isfinite(sv), sv, values)
        values[kind.ravel()[flat_of] == 2] = hot_c
        spans["t"] = [min(spans["t"][0], float(values.min(initial=math.inf))), max(spans["t"][1], float(values.max(initial=-math.inf)))]
        for n, row in enumerate(owner_rows):
            mine = values[pown == n]
            if len(mine):
                hottest[row["ref"]] = max(hottest.get(row["ref"], -math.inf), float(mine.max()))
        write("solids/points", f, praw, "<u2")
        write("solids/owner", f, pown, "<u2")
        write("solids/t", f, values, "<f4")
        last_t, last_v = air_t, vel
        progress.write(json.dumps({"t": round(sim.time, 3), "of": duration}) + "\n")
        progress.flush()
        print(f"ginnung.physics: t = {sim.time:g} s of {duration:g}" + (f", fire {hrr[-1] / 1000:.0f} kW" if fire else "")
              + f", air up to {float(known.max()):.0f} °C, {sim.substeps[-1] if sim.substeps else 1} sub-steps", flush=True)
    progress.close()
    # --- air_t stored as regions within PARTITION_T of every cell (sim-solver 1.15): rewrite each frame
    regions, n_regions = partition_regions(t_lo, t_hi, kind == 0, 2 * PARTITION_T)
    (out / "air_t" / "regions.npy").write_bytes(_npy_bytes(regions, "<u4"))
    stored = [math.inf, -math.inf]
    for f in range(frames):
        target = out / "air_t" / f"{f:05d}.npy"
        vals = region_values(_npy(target), regions, n_regions)
        if len(vals):
            stored = [min(stored[0], float(vals.min())), max(stored[1], float(vals.max()))]
        target.write_bytes(_npy_bytes(vals, "<f4"))
    spans["air_t"] = stored
    print(f"ginnung.physics: the air's temperature as {n_regions:,} regions for {int((kind == 0).sum()):,} air cells", flush=True)
    _write_json = write_json
    owners_path = out / "solids" / "owners.json"
    _write_json(owners_path, owner_rows)

    # --- events
    end_t = round(sim.time, 3)
    for r, (lo, hi) in zip(rooms, room_cells):
        bt = last_t[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        bv = np.linalg.norm(last_v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], axis=-1)
        if np.isfinite(bt).any():
            events.append({"t": end_t, "kind": "end", "ref": r["ref"],
                           "text": f"{r['ref']}: air {np.nanmin(bt):.0f} to {np.nanmax(bt):.0f} °C, fastest {float(bv.max()):.2f} m/s"})
    for ref, tmax in sorted(hottest.items(), key=lambda kv: -kv[1])[:8]:
        events.append({"t": end_t, "kind": "end", "ref": ref, "text": f"{ref}: hottest {tmax:.0f} °C"})
    if fire is not None and short_at is not None:
        events.append({"t": short_at, "kind": "fire", "text": f"the fire is short of air by {short_at:g} s: over a frame it released under 90 % of the heat asked for; the rest of its fuel goes unburnt with the flow"})
    crossing = cell / max(spans["air_v"], 1e-6)
    regime = ("the step is shorter than the time the air takes to cross a cell: the flow is followed as it moves"
              if dt <= crossing else
              f"the step ({dt:g} s) is longer than the air takes to cross a cell ({crossing:.2f} s at its fastest): the values the air carries are moved in sub-steps, but the flow itself only settles within each step (right for averages, not for a flickering plume)")
    assumptions += [
        f"ginnung.physics on one lattice of {cell:g} m cubes ({nx}x{ny}x{nz}), the model's voxels with {margin:g} m of air on every side and {above:g} m above; steps of {dt:g} s on {sim.device}",
        regime,
        "a solid is every cell inside the surfaces, owned by the nearest owned surface; an element of layers is one solid (density by thickness, heat capacity by mass, conductivity in series, emissivity of the first)",
        f"the model is read {detail} times finer ({fine:g} m) and gathered into the cells: a cell is air when half of it is; a face passes air by the narrowest share of it the fine layers between the two cells leave open, so a gap smaller than a cell lets air through ({partial:,} faces open in part)"
        + (f"; {shut:,} faces inside the air are shut by something thinner than a cell (a door leaf), which then passes no heat across" if shut else ""),
        f"the air's temperature is stored as {n_regions:,} regions, each within {PARTITION_T:g} °C of every cell in it in every frame",
        "the air is low-Mach air (an ideal gas at one pressure: heated gas grows by Q R / (p cp), a sealed pocket of air keeps its mass and its pressure rises instead) with buoyancy against the outside air's temperature; heat (rho T), the gas and what it holds carried conservatively, so mixing weighs by mass; Smagorinsky eddies (Cs 0.17, Prt 0.5), transparent to radiation; heat capacity 1005 J/kgK",
        "every face on the air has a surface layer of 8 nodes from 1 mm to half a cell; convection h = max(1.31 dT^(1/3), 5.7 + 3.8 v) W/m²K; radiation between faces by 64 rays each, the sky and ground beyond at the outside temperature",
        f"the rooms' air and the solids start at {start_c:g} °C, the air outside at {ambient_c:g} °C" + (f"; a wind of {wind_ms:g} m/s from {wind_from:g}° (north along the model's +Y)" if wind_ms else "; no wind"),
        "every property of a solid is the model's (materials.json); none is filled in",
    ]
    if hot:
        assumptions.append(", ".join(elements[o - 1]["ref"] for o in hot[:8]) + f" held at {hot_c:g} °C on every face")
    if fire is not None:
        lit = (f"lit at {fire.start_s:g} s" if fire.start_s else "lit at the start") + (f", put out at {fire.end_s:g} s (the fuel already given off still burns)" if fire.end_s is not None else "")
        assumptions.append(f"a fire of {fire_kw:g} kW, {lit}," + (f" growing as 1000 (t / {fire.growth_s:g})² kW" if fire.growth_s else " at full heat at once")
                           + f" gives off fuel over a cube of {(fire.hi[0] - fire.lo[0]) * cell:g} m; the fuel burns where it meets oxygen above 0.15 (20 MJ/kg, 13.1 MJ per kg of oxygen); "
                           "30 % of the heat is radiated from the cube's middle as from a point, 70 % stays in the air; soot 0.05 kg per kg of fuel; the smoke does not radiate")
    if thin:
        assumptions.append("thinner than a cell, kept as cells that resist and hold heat across them as their real thickness does (along them heat passes too easily): " + ", ".join(thin[:16]))
    if inert:
        assumptions.append(f"{len(inert)} element(s) state no complete material and pass no heat: " + ", ".join(inert[:16]))
    events = [{"t": 0.0, "kind": "assumed", "text": a} for a in assumptions] + events
    events.sort(key=lambda e: e["t"])
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")

    def span(s) -> list[float]:
        return [0.0, 0.0] if not math.isfinite(s[0]) else [math.floor(s[0] * 1e4) / 1e4, math.ceil(s[1] * 1e4) / 1e4]

    items_out = [{"id": "air_t", "kind": "field", "on": "grid", "quantity": "air_temperature", "unit": "degC", "dtype": "<f4",
                  "scale": 1, "offset": 0, "range": span(spans["air_t"]), "partition": "air_t/regions.npy", "tolerance": PARTITION_T},
                 {"id": "air_v", "kind": "vectors", "on": "grid", "quantity": "air_velocity", "unit": "m/s", "dtype": "<f4",
                  "range": [0.0, math.ceil(spans["air_v"] * 1e4) / 1e4]},
                 {"id": "solids", "kind": "cloud", "owners": "solids/owners.json",
                  "values": [{"id": "t", "quantity": "temperature", "unit": "degC", "range": span(spans["t"]), "tolerance": TOLERANCE_T}]}]
    if fire is not None:
        items_out.append({"id": "smoke", "kind": "field", "on": "grid", "quantity": "smoke_density", "unit": "1", "dtype": "<f4",
                          "scale": 1, "offset": 0, "range": [0.0, math.ceil(spans["smoke"] * 1e4) / 1e4]})
        write_json(out / "hrr.json", {"series": [{"id": "hrr", "quantity": "heat_flow", "unit": "W", "v": [round(v, 1) for v in hrr]}]})
        items_out.append({"id": "hrr", "kind": "series", "file": "hrr.json"})
    items_out.append({"id": "events", "kind": "events", "file": "events.jsonl"})
    solver = info["solver"]
    storeys = sorted(({"ref": s["ref"], "globalId": s["globalId"], "elevationM": float(s["elevationM"])} for s in spaces.get("storeys", [])),
                     key=lambda s: s["elevationM"])
    write_json(out / "result.json", {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"], "level": info["level"],
                "method": solver["method"], "scenario": scenario["name"], "scenarioSha256": info["scenarioSha256"],
                "modelCommit": info["modelCommit"], "inputsSha256": info["inputsSha256"],
                "device": "gpu" if sim.device.startswith("cuda") else "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m", "storeys": storeys,
        "time": {"t0": 0.0, "dt": frame_s, "frames": frames, "complete": True},
        "compression": "none",
        "grid": {"origin": [round(float(v), 6) for v in origin], "cellM": cell, "shape": [nx, ny, nz]},
        "items": items_out})


