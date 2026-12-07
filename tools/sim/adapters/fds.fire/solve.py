"""A fire on an element, solved by NIST's Fire Dynamics Simulator (FDS, https://pages.nist.gov/fds-smv/).
FDS is public domain; the person installs it, and nothing of it is shipped with Ginnung.

An adapter: it reads what the runner put in ``in/`` (the scenario, the model as owned voxels, what each
element is made of, the rooms), writes an FDS input, runs FDS in ``work/`` of the run folder and writes
the result to ``out/``: a ``cloud`` of temperature and smoke in the rooms and of temperature on and through
every element that conducts heat, a series of the fire's heat release, and events.

**Every property of matter comes from the model** (``materials.json``, from the IFC's material property
sets: in lite-step its material library). Nothing is filled in here. A solid whose material does not state
density, conductivity, heat capacity and emissivity passes no heat (FDS' ``ADIABATIC``) and is named in
an event; the burning elements must state how they burn, or the run is refused.

How the model becomes FDS' (each step is also said in the result's events):

- the voxel grid is FDS' mesh, cell for cell, with air around the model on every side and above, open to
  the outside there; the ground under the lowest solid is FDS' floor;
- a solid is every cell inside the surfaces: what neither the air outside nor the air of a room reaches,
  each cell owned by the nearest owned surface cell;
- each element's solid is boxes (``OBST``) of one ``SURF``: its material as one layer as thick as the
  element is (per cell its shortest run across, the median over its cells), conducted in one dimension through each face, the far
  side at the outside temperature (FDS' default backing);
- the burning elements' faces are a burner of their own material (``HRRPUA``, a t-squared ramp to the
  peak), so their temperature is still computed; the gas burns by FDS' one-step reaction from the
  material's fuel formula, heat of combustion and soot and CO yields.

It is started with the run folder as its working directory, and that is all it is given.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage

#: Air beyond the model on every side and above it (m), open to the outside at its edge.
MARGIN_SIDE_M = 0.5
MARGIN_TOP_M = 1.0
#: About this far apart (m) the points on an element's faces lie.
FACE_STEP_M = 0.3
#: The rooms' lattice: at most this many points across in plan, this far apart up (m).
ROOM_ACROSS = 6
ROOM_UP_M = 0.3
#: Visibility is at most this (m); light falls off as exp(-K L) and visibility is 3 / K (FDS' own constant
#: for a light-reflecting sign is 3; the contract's ginnung.smoke uses the same).
MAX_VISIBILITY_M = 30.0
#: A room's air is the air the room's box holds most of.
ROOM_AIR_SHARE = 0.05
TOLERANCE = {"t": 2.0, "thickness": 0.02, "visibility": 0.5}


class Refused(Exception):
    def __init__(self, at: str, reason: str):
        super().__init__(f"{at}: {reason}")
        self.at, self.reason = at, reason


# ---------------------------------------------------------------------------------- small readers

def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _npy(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def _npy_bytes(array: np.ndarray, descr: str) -> bytes:
    a = np.ascontiguousarray(np.asarray(array).astype(descr))
    header = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (descr, repr(tuple(a.shape)))
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode("latin1") + a.tobytes()


def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


def nice(n: int) -> int:
    """The least m >= n whose only prime factors are 2, 3 and 5 (what FDS' pressure solver takes best)."""
    m = max(1, int(n))
    while True:
        k = m
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        if k == 1:
            return m
        m += 1


def formula_atoms(formula: str) -> dict[str, float]:
    """``CH1.7O0.74N0.002`` -> {C: 1, H: 1.7, O: 0.74, N: 0.002}; only C, H, O and N."""
    atoms: dict[str, float] = {}
    for sym, count in re.findall(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)", formula.replace(" ", "")):
        if sym not in ("C", "H", "O", "N"):
            raise Refused("materials", f"the fuel formula '{formula}' holds {sym}; FDS' simple chemistry takes C, H, O and N")
        atoms[sym] = atoms.get(sym, 0.0) + (float(count) if count else 1.0)
    if "C" not in atoms and "H" not in atoms:
        raise Refused("materials", f"the fuel formula '{formula}' names no carbon or hydrogen")
    return atoms


def _formula(atoms: dict[str, float]) -> str:
    """The formula again, as FDS reads it (C, H, O, N in that order)."""
    return "".join(f"{k}{_g(atoms[k]) if atoms[k] != 1 else ''}" for k in ("C", "H", "O", "N") if k in atoms)


def _g(x: float) -> str:
    return f"{x:.6g}"


# ---------------------------------------------------------------------------------- the solid

def complete(material: dict) -> bool:
    return all(material.get(k) is not None for k in ("densityKgPerM3", "conductivityWPerMK", "specificHeatJPerKgK", "emissivity"))


def solids(surface: np.ndarray, owners: np.ndarray, room_boxes: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """The solid cells and their owners. ``surface`` and ``owners`` are padded grids; ``room_boxes`` are
    (lo, hi) cell indices. Air is what reaches the grid's edge or fills a room's box; the rest is solid."""
    empty = surface == 0
    labels, _n = ndimage.label(empty)
    air_labels = set(np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
                                               labels[:, -1].ravel(), labels[:, :, -1].ravel()])).tolist())
    for lo, hi in room_boxes:
        inside = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        found, counts = np.unique(inside[inside > 0], return_counts=True)
        for lab, c in zip(found.tolist(), counts.tolist()):
            if c >= ROOM_AIR_SHARE * inside.size:
                air_labels.add(lab)
    air_labels.discard(0)
    air = np.isin(labels, list(air_labels))
    solid = ~air
    owned = owners > 0
    _d, idx = ndimage.distance_transform_edt(~owned, return_indices=True)
    whose = owners[idx[0], idx[1], idx[2]]
    whose = np.where(solid, whose, 0).astype(np.int64)
    return solid, whose


def boxes(whose: np.ndarray) -> list[tuple[int, int, int, int, int, int, int]]:
    """Solid cells of one owner merged into boxes: runs along x, then equal runs along y. Each is
    (owner, i0, i1, j0, j1, k0, k1), ends exclusive."""
    nx, ny, nz = whose.shape
    runs: dict[tuple[int, int, int, int], list[int]] = {}
    for k in range(nz):
        for j in range(ny):
            row = whose[:, j, k]
            if not row.any():
                continue
            change = np.flatnonzero(np.diff(np.concatenate([[0], row, [0]])) != 0)
            for a, b in zip(change[:-1], change[1:]):
                o = int(row[a]) if a < nx else 0
                if o:
                    runs.setdefault((o, int(a), int(b), k), []).append(j)
    out = []
    for (o, a, b, k), js in runs.items():
        start = prev = js[0]
        for j in js[1:] + [None]:
            if j is not None and j == prev + 1:
                prev = j
                continue
            out.append((o, a, b, start, prev + 1, k, k + 1))
            if j is not None:
                start = prev = j
    out.sort(key=lambda r: (r[0], r[5], r[3], r[1]))
    return out


def element_thicknesses(whose: np.ndarray, cell: float) -> dict[int, float]:
    """Each element's thickness: per cell, the shortest of its three runs of the same element along x, y and z;
    the element's is the median of those over its cells. A one-cell part is one cell thick (a distance transform
    would call it two)."""
    shortest = np.full(whose.shape, np.iinfo(np.int32).max, dtype=np.int32)
    for axis in range(3):
        w = np.moveaxis(whose, axis, -1)
        flat = w.reshape(-1, w.shape[-1])
        change = np.ones(flat.shape, dtype=bool)
        change[:, 1:] = flat[:, 1:] != flat[:, :-1]
        run_id = np.cumsum(change.ravel()) - 1           # each row starts a run, so ids never span two rows
        lengths = np.bincount(run_id)[run_id].astype(np.int32).reshape(flat.shape)
        shortest = np.minimum(shortest, np.moveaxis(lengths.reshape(w.shape), -1, axis))
    owners = whose.ravel()
    runs = shortest.ravel()
    out: dict[int, float] = {}
    for o in np.unique(owners):
        if o:
            out[int(o)] = float(np.median(runs[owners == o])) * cell
    return out


def open_rooms(surface: np.ndarray, room_boxes: list[tuple[np.ndarray, np.ndarray]]) -> list[bool]:
    """Per room box: whether its air is one with the outside air (what reaches the grid's edge), through an
    opening this grid sees (a missing roof, a window without a pane, a door standing open)."""
    labels, _n = ndimage.label(surface == 0)
    outside = set(np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
                                            labels[:, -1].ravel(), labels[:, :, -1].ravel()])).tolist()) - {0}
    out = []
    for lo, hi in room_boxes:
        inside = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        found, counts = np.unique(inside[inside > 0], return_counts=True)
        out.append(any(lab in outside and c >= ROOM_AIR_SHARE * inside.size
                       for lab, c in zip(found.tolist(), counts.tolist())))
    return out


def covered_faces(solid: np.ndarray, mask: np.ndarray, reach: int = 3) -> tuple[list[tuple[np.ndarray, int]], int]:
    """The faces to air of an element, or, for one that lies under others at this grid (moss between two
    logs), the faces of what covers it nearest: the element grown cell by cell through the solid, at most
    ``reach`` cells. Returns the faces and how many cells it was grown (0: its own faces)."""
    grown = mask
    for n in range(reach + 1):
        faces = faces_to_air(solid, grown)
        if any(len(c) for c, _ior in faces):
            return faces, n
        grown = ndimage.binary_dilation(grown) & solid
    return faces, reach


def faces_to_air(solid: np.ndarray, mask: np.ndarray) -> list[tuple[np.ndarray, int]]:
    """Per direction the cells of ``mask`` whose neighbour that way is air: [(cells (n, 3), ior)].
    ``ior`` is FDS' orientation of the face, pointing into the gas (+-1, +-2, +-3)."""
    out = []
    for axis in range(3):
        for sign in (1, -1):
            neighbour_air = np.ones_like(solid)
            if sign == 1:
                sl_from = [slice(None)] * 3
                sl_from[axis] = slice(1, None)
                sl_to = [slice(None)] * 3
                sl_to[axis] = slice(None, -1)
            else:
                sl_from = [slice(None)] * 3
                sl_from[axis] = slice(None, -1)
                sl_to = [slice(None)] * 3
                sl_to[axis] = slice(1, None)
            neighbour_air[tuple(sl_to)] = ~solid[tuple(sl_from)]
            cells = np.argwhere(mask & neighbour_air)
            out.append((cells, sign * (axis + 1)))
    return out


def plan_axes(points: np.ndarray) -> np.ndarray:
    """Axes for an element's box: its longest direction in plan, across it in plan, and up."""
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    if len(xy) < 3 or np.allclose(xy, 0):
        return np.eye(3)
    w, v = np.linalg.eigh(xy.T @ xy)
    along = np.array([*v[:, int(np.argmax(w))], 0.0])
    along /= np.linalg.norm(along)
    up = np.array([0.0, 0.0, 1.0])
    across = np.cross(up, along)
    return np.array([along, across, up])


def box_record(points: np.ndarray, axes: np.ndarray, grow: float) -> dict:
    local = points @ axes.T
    lo, hi = local.min(axis=0) - grow, local.max(axis=0) + grow
    size = np.maximum(hi - lo, 0.01)
    return {"origin": [round(float(v), 6) for v in lo @ axes], "axes": [[round(float(c), 9) for c in a] for a in axes],
            "sizeM": [round(float(v), 6) for v in size]}


def raw_in(box: dict, points: np.ndarray) -> np.ndarray:
    axes, origin, size = np.array(box["axes"]), np.array(box["origin"]), np.array(box["sizeM"])
    local = (points - origin) @ axes.T / size
    return np.round(np.clip(local, 0.0, 1.0) * 65535.0).astype("<u2")


# ---------------------------------------------------------------------------------- the run

def solve(run: Path, fds: str) -> None:
    started = time.perf_counter()
    scenario = _json(run / "in" / "scenario.json")
    info = _json(run / "in" / "run.json")
    inputs = scenario["inputs"]
    model = run / "in" / "model"
    vox = _json(model / "voxels.json")
    if "owners" not in vox:
        raise Refused("needs", "voxels must be exported with owners: true")
    surface = _npy(model / vox["file"]).astype(np.uint8)
    owners = _npy(model / vox["owners"]).astype(np.int64)
    items = _json(model / "materials.json")["items"]
    elements = vox["elements"]
    if [e["globalId"] for e in elements] != [m["globalId"] for m in items]:
        raise Refused("materials", "materials.json and voxels.json do not list the same elements in the same order")
    spaces = _json(model / "spaces.json")
    cell = float(vox["cellM"])
    outside_c, inside_c = float(inputs["outside_c"]), float(inputs["inside_c"])
    peak, growth = float(inputs["peak_kw"]), float(inputs["growth_s"])
    duration, frame_s = float(inputs["duration_s"]), float(inputs["frame_s"])
    processes = int(inputs["processes"])
    if not 1 <= processes <= 16:
        raise Refused("inputs.processes", f"{processes} processes: from 1 to 16")
    events: list[dict] = []
    assumptions: list[str] = []

    # --- the burning elements, by ref or GlobalId
    wanted = list(inputs["burning"])
    by_name: dict[str, list[int]] = {}
    for n, e in enumerate(elements, start=1):
        by_name.setdefault(e["ref"], []).append(n)
        by_name.setdefault(e["globalId"], []).append(n)
    burning: list[int] = []
    for i, ref in enumerate(wanted):
        if ref not in by_name:
            raise Refused(f"inputs.burning[{i}]", f"the model has no element '{ref}' with geometry")
        burning += by_name[ref]
    burning = sorted(set(burning))
    fuels = {json.dumps(next((m["burning"] for m in items[o - 1]["materials"] if m.get("burning")), None), sort_keys=True) for o in burning}
    for o in burning:
        mats = items[o - 1]["materials"]
        if not mats or not any(m.get("burning") for m in mats):
            raise Refused("inputs.burning", f"'{elements[o - 1]['ref']}' is of {', '.join(m['name'] for m in mats) or 'no material'}, "
                          "which does not say how it burns (DK_Burning: FuelFormula, EffectiveHeatOfCombustion, SootYield, COYield)")
        if not all(complete(m) for m in mats):
            raise Refused("inputs.burning", f"'{elements[o - 1]['ref']}' is of a material that does not state density, conductivity, "
                          "heat capacity and emissivity")
    if len(fuels) != 1:
        raise Refused("inputs.burning", "the burning elements burn differently (their materials' DK_Burning differ); name elements of one material")
    fuel = json.loads(next(iter(fuels)))

    # --- the grid, padded with air
    pad_side, pad_top = int(round(MARGIN_SIDE_M / cell)), int(round(MARGIN_TOP_M / cell))
    nx0, ny0, nz0 = surface.shape
    nx, ny, nz = nice(nx0 + 2 * pad_side), nice(ny0 + 2 * pad_side), nice(nz0 + pad_top)
    while nx % processes:
        nx = nice(nx + 1)
    ox, oy = (nx - nx0) // 2, (ny - ny0) // 2
    grid_s = np.zeros((nx, ny, nz), dtype=np.uint8)
    grid_o = np.zeros((nx, ny, nz), dtype=np.int64)
    grid_s[ox:ox + nx0, oy:oy + ny0, :nz0] = surface
    grid_o[ox:ox + nx0, oy:oy + ny0, :nz0] = owners
    origin = np.array(vox["origin"], dtype=np.float64) - np.array([ox, oy, 0]) * cell
    top = origin + np.array([nx, ny, nz]) * cell

    def cell_of(p: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(p) - origin) / cell).astype(np.int64)

    rooms = []
    for s in spaces["items"]:
        outline = np.array(s["outline"], dtype=np.float64)
        lo = np.array([outline[:, 0].min(), outline[:, 1].min(), s["floorM"]])
        hi = np.array([outline[:, 0].max(), outline[:, 1].max(), s["floorM"] + s["heightM"]])
        rooms.append({"ref": s["ref"], "globalId": s["globalId"], "outline": outline, "lo": lo, "hi": hi})
    room_cells = [(np.clip(cell_of(r["lo"]), 0, [nx, ny, nz]), np.clip(cell_of(r["hi"]) + 1, 0, [nx, ny, nz])) for r in rooms]
    solid, whose = solids(grid_s, grid_o, room_cells)
    opened = [r["ref"] for r, is_open in zip(rooms, open_rooms(grid_s, room_cells)) if is_open]
    if opened:
        say = (f"{', '.join(opened)}: the air is one with the outside air (an opening this grid sees: a missing "
               f"roof, a window without a pane, a door standing open); it starts at {_g(inside_c)} °C but becomes "
               f"outside air within seconds")
        print(f"fds.fire: WARNING {say}", flush=True)
        events.append({"t": 0.0, "kind": "warning", "text": say})
        assumptions.append(say)

    # --- materials and surfaces
    used = sorted(set(np.unique(whose).tolist()) - {0})
    measured = element_thicknesses(whose, cell)
    thick = {o: max(cell, measured[o]) for o in used}
    mean_c = (inside_c + outside_c) / 2.0
    matl_lines, surf_lines = [], []
    matl_id: dict[str, str] = {}
    surf_of: dict[int, str] = {}
    adiabatic: list[str] = []

    def matl(m: dict) -> str:
        key = json.dumps([m["name"], m["densityKgPerM3"], m["conductivityWPerMK"], m["specificHeatJPerKgK"], m["emissivity"]])
        if key not in matl_id:
            matl_id[key] = f"M{len(matl_id) + 1}"
            matl_lines.append(f"&MATL ID='{matl_id[key]}', DENSITY={_g(m['densityKgPerM3'])}, CONDUCTIVITY={_g(m['conductivityWPerMK'])}, "
                              f"SPECIFIC_HEAT={_g(m['specificHeatJPerKgK'] / 1000.0)}, EMISSIVITY={_g(m['emissivity'])} / {m['name']}")
        return matl_id[key]

    surf_key: dict[str, str] = {}
    for o in used:
        mats = items[o - 1]["materials"]
        is_burning = o in burning
        if not mats or not all(complete(m) for m in mats):
            adiabatic.append(elements[o - 1]["ref"])
            surf_of[o] = "INSULATED"
            continue
        t = round(thick[o], 3)
        layered = all(m.get("thicknessM") for m in mats) and len(mats) > 1
        if layered:
            ids = [matl(m) for m in mats]
            layer = ", ".join(f"MATL_ID({n + 1},1)='{i}'" for n, i in enumerate(ids))
            thicknesses = ", ".join(_g(m["thicknessM"]) for m in mats)
            body = f"{layer}, THICKNESS={thicknesses}"
        else:
            body = f"MATL_ID='{matl(mats[0])}', THICKNESS={_g(t)}"
        key = json.dumps([body, is_burning])
        if key not in surf_key:
            sid = f"S{len(surf_key) + 1}"
            surf_key[key] = sid
            if is_burning:
                surf_lines.append((sid, f"&SURF ID='{sid}', {body}, TMP_INNER={_g(mean_c)}, HRRPUA=__HRRPUA__, TAU_Q=__TAUQ__, COLOR='RED' /"))
            else:
                surf_lines.append((sid, f"&SURF ID='{sid}', {body}, TMP_INNER={_g(mean_c)} /"))
        surf_of[o] = surf_key[key]

    # --- the burner: its faces to air, and the heat release over them
    burning_mask = np.isin(whose, burning)
    burner_faces = faces_to_air(solid, burning_mask)
    burner_area = sum(len(c) for c, _ior in burner_faces) * cell * cell
    if burner_area <= 0:
        raise Refused("inputs.burning", "the burning elements have no face that sees air at this cell size")
    hrrpua = peak / burner_area
    t_peak = growth * math.sqrt(peak / 1000.0)
    surf_text = "\n".join(line.replace("__HRRPUA__", _g(hrrpua)).replace("__TAUQ__", _g(-t_peak)) for _sid, line in surf_lines)

    # --- devices: the rooms' lattice
    devices: list[str] = []
    points: list[np.ndarray] = []
    point_owner: list[int] = []
    kinds: list[str] = []          # "gas" or "solid"
    owner_rows: list[dict] = []
    for r in rooms:
        xs = np.linspace(r["lo"][0], r["hi"][0], ROOM_ACROSS + 2)[1:-1]
        ys = np.linspace(r["lo"][1], r["hi"][1], ROOM_ACROSS + 2)[1:-1]
        zs = np.arange(r["lo"][2] + ROOM_UP_M / 2, r["hi"][2], ROOM_UP_M)
        mine = []
        for x in xs:
            for y in ys:
                if not _inside(r["outline"], x, y):
                    continue
                for z in zs:
                    c = cell_of([x, y, z])
                    if np.all(c >= 0) and np.all(c < [nx, ny, nz]) and not solid[tuple(c)]:
                        mine.append([x, y, z])
        if not mine:
            assumptions.append(f"{r['ref']} has no air this grid sees inside its outline: it is not pictured")
            continue
        row = {"ref": r["ref"], "globalId": r["globalId"], "in": "space", "origin": [round(float(v), 6) for v in r["lo"]],
               "axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
               "sizeM": [round(float(v), 6) for v in np.maximum(r["hi"] - r["lo"], 0.01)],
               "outline": [[round(float(x), 6), round(float(y), 6)] for x, y in r["outline"]]}
        owner_rows.append(row)
        for p in mine:
            points.append(np.array(p))
            point_owner.append(len(owner_rows) - 1)
            kinds.append("gas")

    # --- devices: the elements, on their faces, at the face and halfway through
    # Every element that conducts heat is pictured, near the fire or not: a person reads the whole building.
    pictured = [o for o in used if surf_of.get(o) != "INSULATED"]
    covered: list[str] = []          # elements under others at this grid, shown at the faces of what covers them
    solid_devices: list[tuple[np.ndarray, int, float, bool]] = []    # face point, ior, depth, flame (a burning face)
    for o in pictured:
        mask = whose == o
        centres = origin + (np.argwhere(mask) + 0.5) * cell
        axes = plan_axes(centres)
        row = {"ref": elements[o - 1]["ref"], "globalId": elements[o - 1]["globalId"] or None, "in": "element",
               **box_record(centres, axes, cell / 2)}
        owner_rows.append(row)
        half = thick[o] / 2.0
        # Halfway in only where it is its own place: not in a part under three cells thick (it would share the
        # face's voxel), and not in a burner (FDS keeps a burner's inside cool; the number would mean nothing).
        # Datum grades an element from its nearest samples, so a meaningless cold sample would pale its face.
        depths = (0.0, half) if thick[o] >= 3 * cell - 1e-9 and o not in burning else (0.0,)
        faces, grown = covered_faces(solid, mask)
        if grown:
            covered.append(f"{elements[o - 1]['ref']} ({grown} cell{'s' if grown > 1 else ''} in)")
        for cells, ior in faces:
            if not len(cells):
                continue
            axis, sign = abs(ior) - 1, 1 if ior > 0 else -1
            face = origin + (cells + 0.5) * cell
            face[:, axis] += sign * cell / 2
            bins = np.floor(face / FACE_STEP_M).astype(np.int64)
            _u, first = np.unique(bins, axis=0, return_index=True)
            normal = np.zeros(3)
            normal[axis] = sign
            for p in face[np.sort(first)]:
                for k, d in enumerate(depths):
                    solid_devices.append((p, ior, d, k == 0 and o in burning))   # depths[0] is the face
                    points.append(p - normal * max(d, 0.005))
                    point_owner.append(len(owner_rows) - 1)
                    kinds.append("solid")
    if covered:
        assumptions.append("under other elements at this grid, so shown at the faces of what covers them nearest: "
                           + ", ".join(covered))
    for n, (p, kind) in enumerate(zip(points, kinds)):
        if kind == "gas":
            devices.append(f"&DEVC ID='T{n}', XYZ={_g(p[0])},{_g(p[1])},{_g(p[2])}, QUANTITY='TEMPERATURE' /")
            devices.append(f"&DEVC ID='K{n}', XYZ={_g(p[0])},{_g(p[1])},{_g(p[2])}, QUANTITY='EXTINCTION COEFFICIENT' /")
    solid_n = [n for n, k in enumerate(kinds) if k == "solid"]
    for n, (p, ior, d, flame) in zip(solid_n, solid_devices):
        if flame:
            # FDS prescribes a burner's burning and does not hold its surface at a burning temperature (its
            # fuel leaves the face cold): a burning face is shown at the flame on it, the gas half a cell out.
            g = p.copy()
            g[abs(ior) - 1] += (1 if ior > 0 else -1) * cell / 2
            devices.append(f"&DEVC ID='T{n}', XYZ={_g(g[0])},{_g(g[1])},{_g(g[2])}, QUANTITY='TEMPERATURE' /")
        else:
            devices.append(f"&DEVC ID='T{n}', XYZ={_g(p[0])},{_g(p[1])},{_g(p[2])}, IOR={ior}, QUANTITY='INSIDE WALL TEMPERATURE', DEPTH={_g(d)} /")

    # --- the input file
    work = run / "work"
    work.mkdir(parents=True, exist_ok=True)
    chid = "fire"
    title = re.sub(r"[^A-Za-z0-9 ._-]", "_", str(scenario["name"]))[:60]   # FDS reads a quote as the end of the title
    lines = [f"&HEAD CHID='{chid}', TITLE='{title}' /"]
    step = nx // processes
    for p in range(processes):
        x0, x1 = origin[0] + p * step * cell, origin[0] + (p + 1) * step * cell
        lines.append(f"&MESH IJK={step},{ny},{nz}, XB={_g(x0)},{_g(x1)},{_g(origin[1])},{_g(top[1])},{_g(origin[2])},{_g(top[2])} /")
    lines += [f"&TIME T_END={_g(duration)} /",
              f"&MISC TMPA={_g(outside_c)} /",
              f"&DUMP DT_DEVC={_g(frame_s)}, DT_HRR={_g(frame_s)}, SMOKE3D=F, DT_BNDF={_g(duration)}, DT_SLCF={_g(duration)}, DT_PL3D={_g(duration * 10)} /",
              f"&SPEC ID='FUEL', FORMULA='{_formula(formula_atoms(fuel['fuelFormula']))}' /",
              "&REAC FUEL='FUEL'"
              + f", SOOT_YIELD={_g(fuel['sootYield'])}, CO_YIELD={_g(fuel['coYield'])}, HEAT_OF_COMBUSTION={_g(fuel['heatOfCombustionJPerKg'] / 1000.0)} /",
              *matl_lines,
              "&SURF ID='INSULATED', ADIABATIC=T, COLOR='GRAY' /",
              surf_text]
    for (o, i0, i1, j0, j1, k0, k1) in boxes(whose):
        a, b = origin + np.array([i0, j0, k0]) * cell, origin + np.array([i1, j1, k1]) * cell
        lines.append(f"&OBST XB={_g(a[0])},{_g(b[0])},{_g(a[1])},{_g(b[1])},{_g(a[2])},{_g(b[2])}, SURF_ID='{surf_of[o]}' /")
    for xb in (f"{_g(origin[0])},{_g(origin[0])},{_g(origin[1])},{_g(top[1])},{_g(origin[2])},{_g(top[2])}",
               f"{_g(top[0])},{_g(top[0])},{_g(origin[1])},{_g(top[1])},{_g(origin[2])},{_g(top[2])}",
               f"{_g(origin[0])},{_g(top[0])},{_g(origin[1])},{_g(origin[1])},{_g(origin[2])},{_g(top[2])}",
               f"{_g(origin[0])},{_g(top[0])},{_g(top[1])},{_g(top[1])},{_g(origin[2])},{_g(top[2])}",
               f"{_g(origin[0])},{_g(top[0])},{_g(origin[1])},{_g(top[1])},{_g(top[2])},{_g(top[2])}"):
        lines.append(f"&VENT XB={xb}, SURF_ID='OPEN' /")
    for r in rooms:
        lines.append(f"&INIT XB={_g(r['lo'][0])},{_g(r['hi'][0])},{_g(r['lo'][1])},{_g(r['hi'][1])},{_g(r['lo'][2])},{_g(r['hi'][2])}, "
                     f"TEMPERATURE={_g(inside_c)} /")
    lines += devices + ["&TAIL /"]
    (work / f"{chid}.fds").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"fds.fire: {nx}x{ny}x{nz} cells of {cell} m in {processes} meshes, {len(boxes(whose))} obstructions, "
          f"{len(devices)} devices, burner {burner_area:.2f} m2 at {hrrpua:.0f} kW/m2", flush=True)

    # --- run FDS
    bin_dir = Path(fds).resolve().parent
    mpi = bin_dir / "mpi"
    env = dict(os.environ)
    if mpi.is_dir():
        env["PATH"] = f"{mpi}{os.pathsep}{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env["I_MPI_ROOT"] = str(mpi)
    mpiexec = mpi / "mpiexec.exe" if (mpi / "mpiexec.exe").is_file() else None
    argv = ([str(mpiexec), "-localonly", "-n", str(processes), str(fds), f"{chid}.fds"] if mpiexec and processes > 1
            else [str(fds), f"{chid}.fds"])
    with (work / "fds.log").open("w", encoding="utf-8", errors="replace") as log:
        done = subprocess.run(argv, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=False)  # NOSONAR: an argv list, no shell; the program is the person's FDS, processes checked above
    tail = (work / "fds.log").read_text(encoding="utf-8", errors="replace")[-2000:]
    if done.returncode != 0 or "FDS completed successfully" not in tail:
        raise Refused("fds", f"FDS stopped (exit {done.returncode}): {tail[-600:]}")

    # --- read it back
    times, cols = _devc(work / f"{chid}_devc.csv")
    frames = int(math.floor(duration / frame_s + 1e-9)) + 1
    rows = [int(np.argmin(np.abs(times - f * frame_s))) for f in range(frames)]
    pts = np.array(points)
    own = np.array(point_owner, dtype=np.int64)
    gas = np.array([k == "gas" for k in kinds])
    out = run / "out"
    base = out / "fire"
    spans = {v: [math.inf, -math.inf] for v in ("t", "thickness", "visibility")}
    raw = np.zeros((len(pts), 3), dtype="<u2")
    for o in np.unique(own):
        raw[own == o] = raw_in(owner_rows[int(o)], pts[own == o])
    last: Optional[dict] = None
    for f, row in enumerate(rows):
        t = np.array([cols[f"T{n}"][row] for n in range(len(pts))], dtype=np.float64)
        k = np.array([cols[f"K{n}"][row] if gas[n] else np.nan for n in range(len(pts))], dtype=np.float64)
        thickness = np.where(gas, 1.0 - np.exp(-np.maximum(k, 0.0)), np.nan)
        visibility = np.where(gas, np.minimum(MAX_VISIBILITY_M, 3.0 / np.maximum(k, 1e-9)), np.nan)
        now = {"t": t, "thickness": thickness, "visibility": visibility}
        if last is not None and all(_within(last[v], now[v], TOLERANCE[v]) for v in now):
            continue
        last = now
        files = {"points": _npy_bytes(raw, "<u2"), "owner": _npy_bytes(own, "<u2")}
        for v, data in now.items():
            files[v] = _npy_bytes(data, "<f4")
            known = data[np.isfinite(data)]
            if len(known):
                spans[v] = [min(spans[v][0], float(known.min())), max(spans[v][1], float(known.max()))]
        for name, data in files.items():
            target = base / name / f"{f:05d}.npy"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    _write_json(base / "owners.json", owner_rows)
    hrr_t, hrr = _hrr(work / f"{chid}_hrr.csv")
    hrr_v = [round(float(np.interp(f * frame_s, hrr_t, hrr)) * 1000.0, 1) for f in range(frames)]
    _write_json(out / "hrr.json", {"series": [{"id": "hrr", "quantity": "heat_flow", "unit": "W", "v": hrr_v}]})

    # --- events
    burner_refs = ", ".join(elements[o - 1]["ref"] for o in burning[:8]) + (" …" if len(burning) > 8 else "")
    at_fire = (origin + (np.argwhere(burning_mask).mean(axis=0) + 0.5) * cell).round(3).tolist()
    events.append({"t": round(min(t_peak, duration), 3), "kind": "fire", "at": at_fire,
                   "text": (f"the fire on {burner_refs} reaches its peak of {peak:,.0f} kW ({hrrpua:,.0f} kW/m2 over {burner_area:.2f} m2)"
                            if t_peak <= duration else f"the fire on {burner_refs} grows to {1000 * (duration / growth) ** 2:,.0f} kW by the end; its peak of {peak:,.0f} kW is not reached")})
    end = rows[-1]
    for n_room, r in enumerate(owner_rows):
        if r["in"] != "space":
            continue
        mine = [n for n in range(len(pts)) if own[n] == n_room]
        temps = [cols[f"T{n}"][end] for n in mine]
        ks = [cols[f"K{n}"][end] for n in mine]
        events.append({"t": round(float(times[end]), 3), "kind": "end", "ref": r["ref"],
                       "text": f"{r['ref']}: hottest air {max(temps):.0f} °C, least visibility {min(MAX_VISIBILITY_M, 3.0 / max(max(ks), 1e-9)):.1f} m"})
    hottest = {}
    for n in range(len(pts)):
        if not gas[n]:
            o = owner_rows[own[n]]["ref"]
            hottest[o] = max(hottest.get(o, -math.inf), max(cols[f"T{n}"][r] for r in rows))
    for ref, tmax in sorted(hottest.items(), key=lambda kv: -kv[1])[:6]:
        events.append({"t": round(float(times[end]), 3), "kind": "end", "ref": ref, "text": f"{ref}: hottest {tmax:.0f} °C (face or halfway in)"})
    assumptions += [
        f"FDS ({_version(work / 'fds.log')}) on a grid of {cell:g} m, the model's voxels, with {MARGIN_SIDE_M:g} m of air on every side and {MARGIN_TOP_M:g} m above, open to the outside there; the ground under the model is FDS' floor",
        "a solid is every cell inside the surfaces (what neither the air outside nor a room's air reaches), owned by the nearest owned surface",
        "each element is one layer of its material as thick as it is (per cell its shortest run across, the median over its cells), heat conducted in one dimension through each face, the far side at the outside temperature",
        f"the solids start at {mean_c:g} °C (between inside and outside), the rooms' air at {inside_c:g} °C, the rest at {outside_c:g} °C",
        "a burning element's faces are shown at the temperature of the flame on them (FDS' gas half a cell out): FDS prescribes the burning and does not raise the burner's own surface to a burning temperature, so a burning element has no point halfway in; an element at least three cells thick that is not burning also shows the temperature FDS conducts halfway in",
        f"the burning elements' faces that see air burn at {hrrpua:,.0f} kW/m2 at the peak, growing as t-squared ({growth:g} s to 1 MW); nothing else catches fire",
        f"the gas burns by FDS' one-step reaction: fuel {fuel['fuelFormula']}, {fuel['heatOfCombustionJPerKg'] / 1e6:g} MJ/kg, soot yield {fuel['sootYield']:g}, CO yield {fuel['coYield']:g} (from the burning material)",
        "every property of matter is the model's (materials.json); none is filled in by this adapter",
        f"visibility is 3 / K (K FDS' extinction coefficient), at most {MAX_VISIBILITY_M:g} m; smoke thickness is 1 - exp(-K)",
        "no wind, no sun, no glass breaking",
    ]
    if adiabatic:
        assumptions.append(f"{len(adiabatic)} element(s) state no complete material (density, conductivity, heat capacity, emissivity) and pass no heat (FDS' ADIABATIC): "
                           + ", ".join(adiabatic[:16]) + (" …" if len(adiabatic) > 16 else ""))
    events += [{"t": 0.0, "kind": "assumed", "text": a} for a in assumptions]
    events.sort(key=lambda e: e["t"])
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")

    solver = info["solver"]
    storeys = sorted(({"ref": s["ref"], "globalId": s["globalId"], "elevationM": float(s["elevationM"])} for s in spaces.get("storeys", [])),
                     key=lambda s: s["elevationM"])
    _write_json(out / "result.json", {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m", "storeys": storeys,
        "time": {"t0": 0.0, "dt": frame_s, "frames": frames, "complete": True},
        "compression": "none", "grid": None,
        "items": [{"id": "fire", "kind": "cloud", "owners": "fire/owners.json",
                   "values": [{"id": "t", "quantity": "temperature", "unit": "degC", "range": _span(spans["t"]), "tolerance": TOLERANCE["t"]},
                              {"id": "thickness", "quantity": "smoke_density", "unit": "1", "range": _span(spans["thickness"]), "tolerance": TOLERANCE["thickness"]},
                              {"id": "visibility", "quantity": "visibility", "unit": "m", "range": _span(spans["visibility"]), "tolerance": TOLERANCE["visibility"]}]},
                  {"id": "hrr", "kind": "series", "file": "hrr.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]})


def _inside(outline: np.ndarray, x: float, y: float) -> bool:
    inside = False
    n = len(outline)
    for i in range(n):
        (x1, y1), (x2, y2) = outline[i], outline[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _within(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return False
    known = ~np.isnan(a)
    return not known.any() or float(np.abs(a[known] - b[known]).max()) <= tol


def _span(span: list[float]) -> list[float]:
    return [0.0, 0.0] if not math.isfinite(span[0]) else [span[0], span[1]]


def _devc(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open(encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        names = [n.strip() for n in next(reader)]
        rows = [[float(v) for v in row] for row in reader if row]
    data = np.array(rows, dtype=np.float64)
    return data[:, 0], {n: data[:, i] for i, n in enumerate(names) if i}


def _hrr(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times, cols = _devc(path)
    return times, cols["HRR"]


def _version(log: Path) -> str:
    seen = re.search(r"Revision\s*:\s*(\S+)", log.read_text(encoding="utf-8", errors="replace"))
    return seen.group(1) if seen else "version as found"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fds", required=True)
    a = ap.parse_args()
    try:
        solve(Path.cwd(), a.fds)
    except Refused as exc:
        print(f"refused at {exc.at}: {exc.reason}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
