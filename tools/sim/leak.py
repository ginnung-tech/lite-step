"""The pressure test: where does a model's envelope let air out?

``ginnung.leak`` puts the rooms under pressure and finds the holes, as a blower-door test does on a
finished house. Here it is the model that is tested: a wall that stops short of the roof, a window
that does not fill its opening, a slab that misses a wall.

The method, on the grid of the model's surfaces (``voxels``, doors and windows shut):

1. **Is the room tight?** Air is let in from the grid's edge and spreads through every cell that
   holds no surface. A room it never reaches is tight.
2. **Hole, or open?** Every surface is thickened by the probe (``seal_m``), which closes gaps
   narrower than about twice that. A room the outside air still reaches is standing open (a missing
   wall or roof), and is reported as that.
3. **Where are the holes?** With the surfaces thickened, the room's air and the outside air are
   apart. Both are then let into the thickened band, a cell at a time. Where the two fronts meet
   half-way is a hole: only there is a cell as many steps from the room as from the outside.
4. **How large?** Half-way through the wall, in the plane across the passage, the open cells that
   hang together are counted. An opening
   whose edges fall on the grid is counted exactly; one whose edges do not reads up to a cell
   narrower each way, because a surface fills the whole cell it passes through. The flow is that of a sharp-edged opening of that area at the test pressure,
   ``Q = 0.61 A sqrt(2 dp / rho)``.

Nothing here knows Lite-STEP: it reads the run folder's ``voxels`` and ``spaces`` only.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from tools.sim.records import SimError, model_storeys, npy_bytes, write_json

DISCHARGE = 0.61            # a sharp-edged opening
AIR_KG_M3 = 1.2
MAX_STEPS = 4000
MAX_HOLES = 200


def _grown(a: np.ndarray, corners: bool = False) -> np.ndarray:
    """``a`` and every cell beside one of its cells (across faces; with ``corners`` also across edges and corners)."""
    out = a.copy()
    for axis in range(3):
        src = out if corners else a
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(1, None), slice(None, -1)
        step = src.copy()
        step[tuple(lo)] |= src[tuple(hi)]
        step[tuple(hi)] |= src[tuple(lo)]
        out |= step
    return out


def _flood(seed: np.ndarray, passable: np.ndarray) -> np.ndarray:
    """Every passable cell that can be reached from ``seed`` through passable cells."""
    reached = seed & passable
    count = int(reached.sum())
    for _ in range(MAX_STEPS):
        reached = _grown(reached) & passable
        now = int(reached.sum())
        if now == count:
            return reached
        count = now
    raise SimError("run", "the grid is too large to flood: use a larger cell_m")


def _steps(seed: np.ndarray, band: np.ndarray) -> np.ndarray:
    """How many steps each cell of ``band`` lies from ``seed`` going through the band only; -1 where it cannot be reached."""
    depth = np.full(seed.shape, -1, dtype=np.int32)
    reached = seed.copy()
    for step in range(1, MAX_STEPS):
        front = _grown(reached) & band & ~reached
        if not front.any():
            return depth
        depth[front] = step
        reached |= front
    return depth


def _inside(outline: list, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Which of the points (x, y) lie inside the polygon ``outline`` (even-odd)."""
    poly = np.asarray(outline, dtype=float)
    inside = np.zeros(x.shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        if y0 == y1:
            continue
        crosses = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        inside ^= crosses
    return inside


def _room_cells(space: dict, origin: np.ndarray, cell: float, shape: tuple) -> np.ndarray:
    """The cells whose middle lies in a room: inside its outline, a cell clear of its floor and ceiling."""
    xs = origin[0] + (np.arange(shape[0]) + 0.5) * cell
    ys = origin[1] + (np.arange(shape[1]) + 0.5) * cell
    zs = origin[2] + (np.arange(shape[2]) + 0.5) * cell
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    plan = _inside(space["outline"], gx, gy)
    for hole in space.get("holes", []):
        plan &= ~_inside(hole, gx, gy)
    tall = (zs > space["floorM"] + cell) & (zs < space["floorM"] + space["heightM"] - cell)
    return plan[:, :, None] & tall[None, None, :]


def _most_beside(ids: np.ndarray, counts: np.ndarray) -> list[int]:
    """The (at most) two elements that own the most solid cells round a hole, most first, as indices
    into the elements (``ids`` are owner ids, 0 for none). Of two that own as many, the one with the
    lower id comes first: the sort is stable, where NumPy's default sort leaves ties in whatever order
    its vectorised code reaches, and a second engine could not say the same."""
    return [int(i) - 1 for i in ids[np.argsort(-counts, kind="stable")] if i > 0][:2]


def _clusters(cells: np.ndarray) -> list[np.ndarray]:
    """The groups of cells that touch each other (faces, edges or corners), each as its (n, 3) indices."""
    left = cells.copy()
    out: list[np.ndarray] = []
    while left.any():
        if len(out) >= MAX_HOLES:
            break
        seed = np.zeros_like(left)
        seed[tuple(np.argwhere(left)[0])] = True
        group = seed
        count = 1
        while True:
            group = _grown(group, corners=True) & left
            now = int(group.sum())
            if now == count:
                break
            count = now
        out.append(np.argwhere(group))
        left &= ~group
    return out


def find(solid: np.ndarray, owners: np.ndarray | None, rooms: list[tuple[dict, np.ndarray]], *, cell: float, probe_cells: int) -> dict:
    """The test itself, on a grid that is already padded with air. Returns ``{"rooms": [{space, state}],
    "holes": [{cells (n, 3), areaM2, direction (3,), owners [index, …]}]}``; a room's state is
    ``tight``, ``leaks`` or ``open``."""
    free = ~solid
    edge = np.zeros_like(solid)
    for axis in range(3):
        for end in (0, -1):
            index = [slice(None)] * 3
            index[axis] = end
            edge[tuple(index)] = True
    outside = _flood(edge, free)
    fat = solid
    for _ in range(probe_cells):
        fat = _grown(fat)
    outside_sealed = _flood(edge, ~fat)

    states = []
    cores = np.zeros_like(solid)
    for space, cells in rooms:
        air = cells & free
        if not air.any():
            states.append({"space": space, "state": "no_air"})
        elif not (air & outside).any():
            states.append({"space": space, "state": "tight"})
        elif (air & outside_sealed).any():
            # Open at its top when the outside reaches the room's highest layer of air: no roof or ceiling over it.
            top = int(np.argwhere(air)[:, 2].max())
            states.append({"space": space, "state": "open", "top": bool((air & outside_sealed)[:, :, top].any())})
        else:
            states.append({"space": space, "state": "leaks"})
            cores |= air & ~fat
    holes: list[dict] = []
    if cores.any():
        inside_sealed = _flood(cores, ~fat & ~outside_sealed)
        band = free & fat
        from_room = _steps(inside_sealed, band)
        from_out = _steps(outside_sealed, band)
        both = (from_room > 0) & (from_out > 0)
        ahead = from_out - from_room
        meeting = both & ((ahead == 0) | (ahead == 1))
        for cells in _clusters(meeting):
            near = np.zeros_like(solid)
            near[tuple(cells.T)] = True
            for _ in range(3):
                near = _grown(near, corners=True)
            near &= both
            # Which way out: from the cells nearer the room towards the cells nearer the outside.
            inner, outer = np.argwhere(near & (ahead > 1)), np.argwhere(near & (ahead < 0))
            direction = (outer.mean(axis=0) - inner.mean(axis=0)) if len(inner) and len(outer) else np.zeros(3)
            length = float(np.linalg.norm(direction))
            direction = direction / length if length > 0 else np.array([0.0, 0.0, 1.0])
            # The hole's cross-section: the two fronts meet half-way through the thickened band, which
            # is half-way through the wall. In the plane across the passage there, the open cells
            # that hang together are the hole, and solid bounds them on every side.
            through = int(np.argmax(np.abs(direction)))
            layer = int(np.round(cells[:, through].mean()))
            in_plane = np.zeros_like(solid)
            index = [slice(None)] * 3
            index[through] = layer
            in_plane[tuple(index)] = True
            seeds = np.zeros_like(solid)
            on_layer = cells[cells[:, through] == layer]
            seeds[tuple((on_layer if len(on_layer) else cells).T)] = True
            throat = np.argwhere(_flood(_grown(seeds) & in_plane, free & in_plane))
            if not len(throat):
                throat = cells
            beside: list[int] = []
            if owners is not None:
                ids, counts_by = np.unique(owners[_grown(_grown(near, corners=True), corners=True) & solid], return_counts=True)
                beside = _most_beside(ids, counts_by)
            holes.append({"cells": throat, "areaM2": len(throat) * cell * cell, "direction": direction, "owners": beside})
    return {"rooms": states, "holes": holes}


def _opening_at(openings: list[dict], at: np.ndarray, slack: float) -> dict | None:
    """The door or window whose opening holds the point ``at``, if any."""
    for o in openings:
        d = at - np.array(o["origin"], dtype=float)
        if abs(float(d @ np.array(o["along"]))) <= o["widthM"] / 2 + slack and -slack <= d[2] <= o["heightM"] + slack                 and abs(float(d @ np.array(o["through"]))) <= o.get("halfDepthM", 0.35) + slack:
            return o
    return None


def solve(run: Path) -> dict:
    """Runs the scenario in ``run/in`` and writes ``run/out``. Returns the result record."""
    started = time.perf_counter()
    run = Path(run)
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    inputs = scenario["inputs"]
    grid = json.loads((run / "in" / "model" / "voxels.json").read_text(encoding="utf-8"))
    spaces = json.loads((run / "in" / "model" / "spaces.json").read_text(encoding="utf-8"))["items"]
    openings = json.loads((run / "in" / "model" / "openings.json").read_text(encoding="utf-8"))["items"]
    wanted = list(inputs.get("rooms", []))
    for i, ref in enumerate(wanted):
        if not any(ref in (s["ref"], s["globalId"]) for s in spaces):
            raise SimError(f"inputs.rooms[{i}]", f"the model has no room '{ref}'; its rooms are: {', '.join(s['ref'] for s in spaces[:20])}")
    tested = [s for s in spaces if not wanted or s["ref"] in wanted or s["globalId"] in wanted]
    if not tested:
        raise SimError("spaces", "the model has no rooms (IfcSpace): the test must know what is inside")

    cell, pressure = float(grid["cellM"]), float(inputs.get("pressure_pa", 50.0))
    probe = max(1, int(round(float(inputs.get("seal_m", 0.5)) / cell)))
    pad = probe + 2
    solid = np.pad(np.load(run / "in" / "model" / grid["file"]) == 1, pad, constant_values=False)
    owners_file = run / "in" / "model" / "voxel-owners.npy"
    owners = np.pad(np.load(owners_file), pad, constant_values=0) if owners_file.is_file() else None
    origin = np.array(grid["origin"], dtype=float) - pad * cell
    found = find(solid, owners, [(s, _room_cells(s, origin, cell, solid.shape)) for s in tested], cell=cell, probe_cells=probe)

    speed = DISCHARGE * math.sqrt(2.0 * pressure / AIR_KG_M3)          # m/s through a sharp-edged opening
    elements = grid.get("elements", [])
    holes = sorted(found["holes"], key=lambda h: -h["areaM2"])
    events, points, velocity, flows = [], [], [], []
    for hole in holes:
        at = origin + (hole["cells"].mean(axis=0) + 0.5) * cell
        flow = hole["areaM2"] * speed * 1000.0                           # litres a second
        beside = [elements[i]["ref"] for i in hole["owners"] if i < len(elements)]
        through = _opening_at(openings, at, cell)
        if through is not None:
            # A doorway or a window opening with nothing in it, or with a leaf or a pane that does not fill it.
            kind = "door" if through["ifcClass"] == "IfcDoor" else "window"
            where, ref = f" in the opening of {through['ref']} (the {kind} does not close it)", through["ref"]
        else:
            where, ref = (f" beside {' and '.join(beside)}" if beside else ""), (beside[0] if beside else None)
        events.append({"t": 0.0, "kind": "leak", **({"ref": ref} if ref else {}), "at": [round(float(v), 3) for v in at],
                       "text": f"a hole of about {hole['areaM2'] * 1e4:.0f} cm2{where} lets out about {flow:.0f} l/s at {pressure:g} Pa"})
        points.append(at)
        velocity.append(hole["direction"] * speed)
        flows.append(flow)
    floor_area = sum(float(r["space"].get("areaM2", 0.0)) for r in found["rooms"])
    for r in found["rooms"]:
        text = {"tight": "is tight: no hole of {c:g} cm or more", "leaks": "leaks",
                "open": "stands open to the outside: an opening wider than about {w:g} m, not a hole",
                "no_air": "holds no air on this grid: it is thinner than two cells"}[r["state"]]
        if r.get("top"):
            text = text.replace("stands open to the outside", "stands open to the sky: nothing closes it above (no roof or "
                                "ceiling), so it cannot be pressure-tested; it is")
        events.append({"t": 0.0, "kind": r["state"], "ref": r["space"]["ref"],
                       "text": f"{r['space']['ref']} {text.format(c=cell * 100, w=2 * probe * cell)}"})
    total = float(sum(flows))
    if holes:
        per_floor = f", {total / floor_area:.1f} l/s for each m2 of floor" if floor_area > 0 else ""
        events.append({"t": 0.0, "kind": "leakage", "text": f"{len(holes)} hole(s) let out about {total:.0f} l/s in all at {pressure:g} Pa{per_floor}"})
    elif all(r["state"] == "tight" for r in found["rooms"]):
        events.append({"t": 0.0, "kind": "tight", "text": f"the model is tight: no hole of {cell * 100:g} cm or more in {len(found['rooms'])} room(s)"})

    out = run / "out"
    (out / "leaks" / "velocity").mkdir(parents=True, exist_ok=True)
    (out / "leaks" / "flow").mkdir(parents=True, exist_ok=True)
    size = np.array(solid.shape, dtype=float) * cell
    write_json(out / "leaks" / "owners.json", [{"ref": "model", "globalId": None, "origin": [round(float(v), 6) for v in origin],
                                                "axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                                                "sizeM": [round(float(v), 6) for v in size], "first": 0, "count": len(holes)}])
    if holes:
        raw = np.clip(np.round((np.array(points) - origin) / size * 65535.0), 0, 65535).astype("<u2")
        (out / "leaks" / "points.npy").write_bytes(npy_bytes(raw, "<u2"))
        (out / "leaks" / "velocity" / "00000.npy").write_bytes(npy_bytes(np.array(velocity).astype("<f4"), "<f4"))
        (out / "leaks" / "flow" / "00000.npy").write_bytes(npy_bytes(np.array(flows).astype("<f4"), "<f4"))
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    solver = info["solver"]
    record = {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m", "storeys": model_storeys(run),
        "time": {"t0": 0.0, "dt": 1.0, "frames": 1, "complete": True},
        "compression": "none", "grid": None,
        "items": [{"id": "leaks", "kind": "samples", "in": "space", "owners": "leaks/owners.json", "count": len(holes),
                   "values": [{"id": "velocity", "quantity": "air_velocity", "unit": "m/s", "vector": True, "range": [0.0, round(speed * 1.001, 6)]},
                              {"id": "flow", "quantity": "air_flow", "unit": "l/s", "range": [0.0, round(max(flows, default=0.0) * 1.001 + 1e-9, 6)]}]},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]}
    write_json(out / "result.json", record)
    return record
