"""``ginnung.egress``: people leaving one floor of a building.

A solver like any other: it reads the run folder's ``in/`` and writes its ``out/`` (contract
``sim-solver``). It never sees the IFC, the project or a token.

The method, as ``solver.json`` states it:

- The floor is the ``walkable`` grid (0.1 m). Solid cells are widened by 0.2 m for a body.
- A door is open unless the scenario closes it. A window is a way out only when the scenario
  names it; it is climbed at 0.3 m/s.
- *Outside* is what the grid's edge reaches without passing a door or a window. Everyone walks
  the shortest way there (distances by Dijkstra over the grid, corners not cut).
- People keep 0.4 m apart: someone whose next step is taken by a person ahead waits (``queue``).
- A door lets through at most 1.3 persons per metre of width per second (the handbook figure
  for a level doorway), counted where people enter it.
- Everyone starts at once and knows the way. No stairs, no smoke, no behaviour.

Deterministic: the same ``in/`` gives the same ``out/``, byte for byte.
"""
from __future__ import annotations

import heapq
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from tools.sim.records import SimError, gz, npy_bytes, write_json

BODY_M = 0.2             # a body's half width: solid cells are widened by this much
SPACING_M = 0.4          # people keep this far apart
DOOR_FLOW = 1.3          # persons per metre of clear width per second
WINDOW_SPEED = 0.3       # m/s over a sill
STEP_S = 0.1             # the method's own time step
FRAME_S = 0.5            # the time between written frames
LOOKAHEAD = 4            # cells ahead a person aims for, so paths are not staircases
CHUNK_FRAMES = 120
NEAR_DOOR_M = 1.0        # a door stands open while someone is this near it
MEANS = ["walk", "queue", "wait", "door", "window", "out"]
_CODE = {name: i + 1 for i, name in enumerate(MEANS)}
_NEIGHBOURS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
               (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _npy(path: Path) -> np.ndarray:
    from tools.sim.records import read_npy
    return read_npy(path)


def _inside(poly: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Even-odd test of points against a closed ring given without its repeated last point."""
    inside = np.zeros(x.shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(poly, np.roll(poly, -1, axis=0)):
        if y0 == y1:
            continue
        crosses = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        inside ^= crosses
    return inside


def _widen(blocked: np.ndarray, cells: int) -> np.ndarray:
    out = blocked.copy()
    for dx in range(-cells, cells + 1):
        for dy in range(-cells, cells + 1):
            if (dx or dy) and dx * dx + dy * dy <= cells * cells:
                src = blocked[max(0, -dx):blocked.shape[0] - max(0, dx), max(0, -dy):blocked.shape[1] - max(0, dy)]
                out[max(0, dx):blocked.shape[0] - max(0, -dx), max(0, dy):blocked.shape[1] - max(0, -dy)] |= src
    return out


class Floor:
    """The grid a run walks on."""

    def __init__(self, run: Path, closed: list[str], windows: list[str]):
        record = _read(run / "in" / "model" / "walkable.json")
        self.cell = float(record["cellM"])
        self.origin = np.array(record["origin"][:2], dtype=np.float64)
        self.floor_z = float(record["floorM"])
        free = _npy(run / "in" / "model" / record["file"]) == 1
        self.shape = free.shape
        blocked = _widen(~free, int(round(BODY_M / self.cell)))

        nx, ny = self.shape
        cx = self.origin[0] + (np.arange(nx) + 0.5) * self.cell
        cy = self.origin[1] + (np.arange(ny) + 0.5) * self.cell
        self.cx, self.cy = np.meshgrid(cx, cy, indexing="ij")

        openings = _read(run / "in" / "model" / "openings.json")["items"]
        by_ref = {k: o for o in openings for k in (o["ref"], o["globalId"])}
        for i, ref in enumerate(closed):
            if ref not in by_ref:
                raise SimError(f"inputs.closed[{i}]", f"'{ref}' is not a door or a window of this model")
        for i, ref in enumerate(windows):
            if ref not in by_ref or by_ref[ref]["ifcClass"] != "IfcWindow":
                raise SimError(f"inputs.windows[{i}]", f"'{ref}' is not a window of this model")
        shut = {by_ref[r]["globalId"] for r in closed}
        usable = {by_ref[r]["globalId"] for r in windows}

        #: 0 none, else 1 + the index into self.ways
        self.way = np.zeros(self.shape, dtype=np.int32)
        self.ways: list[dict] = []
        for o in openings:
            is_door = o["ifcClass"] == "IfcDoor"
            # Only what stands on this floor: a door of the floor above is no way out of here.
            if abs(o["sillM"] - self.floor_z) > (0.5 if is_door else 1.5):
                continue
            corners = np.array(o["footprint"], dtype=np.float64)
            cells = self._cells(corners)
            if o["globalId"] in shut:
                blocked |= cells
                continue
            if not is_door and o["globalId"] not in usable:
                continue
            # The way through stays open past the wall's widened faces; the jambs keep their widening.
            along = (corners[1] - corners[0]) / max(1e-9, float(np.linalg.norm(corners[1] - corners[0])))
            through = (corners[3] - corners[0]) / max(1e-9, float(np.linalg.norm(corners[3] - corners[0])))
            inset = min(BODY_M, max(0.0, float(o["widthM"]) / 2 - 0.3))
            reach = BODY_M + self.cell
            blocked &= ~self._cells(np.array([corners[0] + along * inset - through * reach, corners[1] - along * inset - through * reach,
                                              corners[2] - along * inset + through * reach, corners[3] + along * inset + through * reach]))
            blocked &= ~cells
            self.way[cells] = len(self.ways) + 1
            self.ways.append({"ref": o["ref"], "door": is_door, "width": float(o["widthM"]),
                              "centre": np.array(o["origin"][:2], dtype=np.float64)})
        self.free = ~blocked

        # Outside: what the edge of the grid reaches without passing a door or a window.
        self.outside = np.zeros(self.shape, dtype=bool)
        todo: deque[tuple[int, int]] = deque()
        passable = self.free & (self.way == 0)
        for i in range(nx):
            for j in (0, ny - 1):
                if passable[i, j] and not self.outside[i, j]:
                    self.outside[i, j] = True
                    todo.append((i, j))
        for j in range(ny):
            for i in (0, nx - 1):
                if passable[i, j] and not self.outside[i, j]:
                    self.outside[i, j] = True
                    todo.append((i, j))
        while todo:
            i, j = todo.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < nx and 0 <= b < ny and passable[a, b] and not self.outside[a, b]:
                    self.outside[a, b] = True
                    todo.append((a, b))

        # The way out from every cell: seconds at 1 m/s (a window's cells cost more).
        slow = np.ones(self.shape)
        for k, way in enumerate(self.ways):
            if not way["door"]:
                slow[self.way == k + 1] = 1.0 / WINDOW_SPEED
        self.dist = np.full(self.shape, np.inf)
        self.next = np.full(self.shape + (2,), -1, dtype=np.int32)
        heap: list[tuple[float, int, int]] = []
        walk = self.free & ~self.outside
        for i, j in zip(*np.nonzero(self.outside)):
            near = False
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < nx and 0 <= b < ny and walk[a, b]:
                    near = True
            if near:
                self.dist[i, j] = 0.0
                heap.append((0.0, int(i), int(j)))
        heapq.heapify(heap)
        while heap:
            d, i, j = heapq.heappop(heap)
            if d > self.dist[i, j]:
                continue
            for di, dj, length in _NEIGHBOURS:
                a, b = i + di, j + dj
                if not (0 <= a < nx and 0 <= b < ny) or not walk[a, b]:
                    continue
                if di and dj and not (self._open(i + di, j) and self._open(i, j + dj)):
                    continue  # a corner is not cut
                nd = d + length * self.cell * (slow[a, b] + slow[i, j]) / 2
                if nd < self.dist[a, b] - 1e-12:
                    self.dist[a, b] = nd
                    self.next[a, b] = (i, j)
                    heapq.heappush(heap, (nd, a, b))
        self.inside = walk & np.isfinite(self.dist)

    def _open(self, i: int, j: int) -> bool:
        return 0 <= i < self.shape[0] and 0 <= j < self.shape[1] and bool(self.free[i, j])

    def _cells(self, poly: np.ndarray) -> np.ndarray:
        return _inside(poly, self.cx, self.cy)

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor((x - self.origin[0]) / self.cell)), int(math.floor((y - self.origin[1]) / self.cell)))

    def centre(self, i: int, j: int) -> tuple[float, float]:
        return (float(self.origin[0] + (i + 0.5) * self.cell), float(self.origin[1] + (j + 0.5) * self.cell))


def _place(floor: Floor, spaces: dict, occupants: list[dict]) -> tuple[list[tuple[float, float]], list[str]]:
    """Where everyone stands at the start: spread over the room, 0.45 m apart at least, the same every run."""
    by_ref = {k: s for s in spaces["items"] for k in (s["ref"], s["globalId"])}
    storeys = {k: s for s in spaces.get("storeys", []) for k in (s["ref"], s["globalId"])}
    taken: list[tuple[float, float]] = []
    groups: list[str] = []
    standable = floor.free & ~floor.outside & (floor.way == 0)
    for n, entry in enumerate(occupants):
        ref, count = entry["space"], int(entry["count"])
        if ref in by_ref:
            room = _inside(np.array(by_ref[ref]["outline"], dtype=np.float64), floor.cx, floor.cy)
            for hole in by_ref[ref].get("holes", []):
                room &= ~_inside(np.array(hole, dtype=np.float64), floor.cx, floor.cy)
        elif ref in storeys:
            room = np.ones(floor.shape, dtype=bool)
        else:
            raise SimError(f"inputs.occupants[{n}].space", f"'{ref}' is neither a space nor a storey of this model")
        # Where a way out can be reached, when the room has such a place: nobody stands in a gap
        # too narrow to leave. A room with none is still filled, and its people are reported trapped.
        can_leave = room & standable & floor.inside
        cells = np.argwhere(can_leave if can_leave.any() else room & standable)
        if not len(cells):
            raise SimError(f"inputs.occupants[{n}].space",
                           f"'{ref}' has nowhere to stand that is inside: it is open to the outside, or not on this floor")
        # A fixed shuffle: the same scenario places the same people in the same spots.
        order = np.random.default_rng(1 + n).permutation(len(cells))
        placed = 0
        for k in order:
            x, y = floor.centre(int(cells[k][0]), int(cells[k][1]))
            if all((x - a) ** 2 + (y - b) ** 2 >= 0.45 ** 2 for a, b in taken):
                taken.append((x, y))
                groups.append(ref)
                placed += 1
                if placed == count:
                    break
        if placed < count:
            raise SimError(f"inputs.occupants[{n}].count", f"'{ref}' holds {placed} people standing 0.45 m apart, not {count}")
    return taken, groups


def solve(run: Path) -> dict:
    """Runs the scenario in ``run/in`` and writes ``run/out``. Returns the result record."""
    started = time.perf_counter()
    run = Path(run)
    scenario = _read(run / "in" / "scenario.json")
    info = _read(run / "in" / "run.json")
    inputs = scenario["inputs"]
    speed = float(inputs.get("walking_speed_m_s", 1.2))
    duration = float(inputs["duration_s"])
    out = run / "out"
    (out / "people").mkdir(parents=True, exist_ok=True)
    progress = (out / "progress.jsonl").open("w", encoding="utf-8")

    floor = Floor(run, list(inputs.get("closed", [])), list(inputs.get("windows", [])))
    start, groups = _place(floor, _read(run / "in" / "model" / "spaces.json"), inputs["occupants"])
    n = len(start)
    pos = np.array(start, dtype=np.float64)
    present = np.ones(n, dtype=bool)
    #: left since the last frame: shown once more, as out, where they left
    leaving = np.zeros(n, dtype=bool)
    trapped = np.array([not floor.inside[floor.cell_of(x, y)] for x, y in start])
    tokens = [1.0] * len(floor.ways)
    passed = [0] * len(floor.ways)
    first_pass = [math.nan] * len(floor.ways)
    near_cells = int(round(NEAR_DOOR_M / floor.cell))

    frames_pos: list[np.ndarray] = []
    frames_means: list[np.ndarray] = []
    out_count: list[int] = []
    queue_count: list[int] = []
    door_open: list[list[float]] = [[] for _ in floor.ways]
    events: list[dict] = []
    out_at = [math.nan] * n
    if trapped.any():
        where = sorted({groups[a] for a in range(n) if trapped[a]})
        events.append({"t": 0.0, "kind": "trapped",
                       "text": f"{int(trapped.sum())} of {n} people cannot reach a way out (in {', '.join(where)}): "
                               "no passage wide enough for a person leads outside"})

    steps_per_frame = int(round(FRAME_S / STEP_S))
    max_frames = int(math.floor(duration / FRAME_S)) + 1
    means = np.full(n, _CODE["walk"], dtype=np.uint8)
    means[trapped] = _CODE["wait"]
    moved = np.zeros(n)
    cleared_at = math.nan
    frame = 0
    while True:
        # --- write the frame
        t = frame * FRAME_S
        row = np.full((n, 3), np.nan, dtype=np.float32)
        shown = present | leaving
        row[shown, 0], row[shown, 1], row[shown, 2] = pos[shown, 0], pos[shown, 1], floor.floor_z
        code = np.where(leaving, _CODE["out"], np.where(present, means, 0)).astype(np.uint8)
        leaving[:] = False
        frames_pos.append(row)
        frames_means.append(code)
        out_count.append(int(n - present.sum()))
        queue_count.append(int((code == _CODE["queue"]).sum()))
        for k, way in enumerate(floor.ways):
            near = False
            for a in np.nonzero(present)[0]:
                if (pos[a, 0] - way["centre"][0]) ** 2 + (pos[a, 1] - way["centre"][1]) ** 2 <= (NEAR_DOOR_M + way["width"] / 2) ** 2:
                    i, j = floor.cell_of(pos[a, 0], pos[a, 1])
                    lo_i, lo_j = max(0, i - near_cells), max(0, j - near_cells)
                    if floor.way[i, j] == k + 1 or (floor.way[lo_i:i + near_cells + 1, lo_j:j + near_cells + 1] == k + 1).any():
                        near = True
                        break
            door_open[k].append(1.0 if near else 0.0)
        if frame % 20 == 0:
            progress.write(json.dumps({"t": t, "of": duration, "note": f"{out_count[-1]} of {n} out"}) + "\n")
            progress.flush()
        everyone_done = not (present & ~trapped).any()
        if everyone_done and math.isnan(cleared_at) and not trapped.all():
            cleared_at = t
        if frame + 1 >= max_frames or (everyone_done and (math.isnan(cleared_at) or t >= cleared_at + 2.0)) or (trapped.all() and frame >= 4):
            break
        frame += 1

        # --- walk to the next frame
        moved[:] = 0.0
        in_way = np.zeros(n, dtype=np.int32)
        for _ in range(steps_per_frame):
            for k, way in enumerate(floor.ways):
                if way["door"]:
                    tokens[k] = min(max(1.0, DOOR_FLOW * way["width"] * FRAME_S), tokens[k] + DOOR_FLOW * way["width"] * STEP_S)
            active = [a for a in range(n) if present[a] and not trapped[a]]
            active.sort(key=lambda a: (floor.dist[floor.cell_of(pos[a, 0], pos[a, 1])], a))
            buckets: dict[tuple[int, int], list[int]] = {}
            for a in np.nonzero(present)[0]:
                buckets.setdefault((int(pos[a, 0] // SPACING_M), int(pos[a, 1] // SPACING_M)), []).append(int(a))
            for a in active:
                i, j = floor.cell_of(pos[a, 0], pos[a, 1])
                here = floor.dist[i, j]
                # Aim a few cells down the way out; fall back to the very next cell.
                ti, tj = i, j
                for _k in range(LOOKAHEAD):
                    ni, nj = floor.next[ti, tj]
                    if ni < 0:
                        break
                    ti, tj = int(ni), int(nj)
                target = floor.centre(ti, tj)
                rate = WINDOW_SPEED if floor.way[i, j] and not floor.ways[floor.way[i, j] - 1]["door"] else speed
                reach = rate * STEP_S
                done = False
                for goal in (target, floor.centre(*[int(v) for v in floor.next[i, j]]) if floor.next[i, j][0] >= 0 else target):
                    dx, dy = goal[0] - pos[a, 0], goal[1] - pos[a, 1]
                    length = math.hypot(dx, dy)
                    if length < 1e-9:
                        continue
                    f = min(1.0, reach / length)
                    nx_, ny_ = pos[a, 0] + dx * f, pos[a, 1] + dy * f
                    ci, cj = floor.cell_of(nx_, ny_)
                    if not (floor.free[ci, cj] or floor.outside[ci, cj]) or floor.dist[ci, cj] > here + 1e-9:
                        continue
                    # Someone ahead within arm's length: wait behind them.
                    bx, by = int(nx_ // SPACING_M), int(ny_ // SPACING_M)
                    crowded = False
                    for ox in (-1, 0, 1):
                        for oy in (-1, 0, 1):
                            for b in buckets.get((bx + ox, by + oy), ()):
                                if b != a and (nx_ - pos[b, 0]) ** 2 + (ny_ - pos[b, 1]) ** 2 < SPACING_M ** 2:
                                    db = floor.dist[floor.cell_of(pos[b, 0], pos[b, 1])]
                                    if db < here or (db == here and b < a):
                                        crowded = True
                    if crowded:
                        continue
                    entering = int(floor.way[ci, cj])
                    if entering and entering != in_way[a] and floor.way[i, j] != entering and floor.ways[entering - 1]["door"]:
                        if tokens[entering - 1] < 1.0:
                            continue  # the doorway is full for now
                        tokens[entering - 1] -= 1.0
                        passed[entering - 1] += 1
                        if math.isnan(first_pass[entering - 1]):
                            first_pass[entering - 1] = frame * FRAME_S
                    if entering:
                        in_way[a] = entering
                    old = (int(pos[a, 0] // SPACING_M), int(pos[a, 1] // SPACING_M))
                    buckets[old].remove(a)
                    moved[a] += math.hypot(nx_ - pos[a, 0], ny_ - pos[a, 1])
                    pos[a] = (nx_, ny_)
                    buckets.setdefault((bx, by), []).append(a)
                    done = True
                    break
                if done and floor.outside[floor.cell_of(pos[a, 0], pos[a, 1])]:
                    present[a] = False
                    leaving[a] = True
                    buckets[(int(pos[a, 0] // SPACING_M), int(pos[a, 1] // SPACING_M))].remove(a)
                    out_at[a] = frame * FRAME_S
        for a in range(n):
            if trapped[a] or not present[a]:
                continue
            w = int(floor.way[floor.cell_of(pos[a, 0], pos[a, 1])])
            if w:
                means[a] = _CODE["door" if floor.ways[w - 1]["door"] else "window"]
            else:
                means[a] = _CODE["walk"] if moved[a] > 0.25 * speed * FRAME_S else _CODE["queue"]
    progress.close()
    return _write(run, scenario, info, floor, groups, frames_pos, frames_means, out_count, queue_count, door_open,
                  events, out_at, cleared_at, trapped, passed, first_pass, time.perf_counter() - started)


def _write(run: Path, scenario: dict, info: dict, floor: Floor, groups: list[str], frames_pos: list, frames_means: list,
           out_count: list[int], queue_count: list[int], door_open: list[list[float]], events: list[dict],
           out_at: list[float], cleared_at: float, trapped: np.ndarray, passed: list[int], first_pass: list[float],
           wall_s: float) -> dict:
    out = run / "out"
    n, frames = len(groups), len(frames_pos)
    agents = [{"id": f"p-{a + 1:03d}", "group": groups[a]} for a in range(n)]
    write_json(out / "people" / "agents.json", agents)
    for c in range(math.ceil(frames / CHUNK_FRAMES)):
        part = slice(c * CHUNK_FRAMES, min(frames, (c + 1) * CHUNK_FRAMES))
        (out / "people" / f"pos-{c:05d}.npy.gz").write_bytes(gz(npy_bytes(np.stack(frames_pos[part]), "<f4")))
        (out / "people" / f"means-{c:05d}.npy.gz").write_bytes(gz(npy_bytes(np.stack(frames_means[part]), "|u1")))

    states = []
    for k, way in enumerate(floor.ways):
        samples = [[0.0, door_open[k][0]]]
        for f in range(1, frames):
            if door_open[k][f] != door_open[k][f - 1]:
                samples.append([f * FRAME_S, door_open[k][f]])
        if len(samples) > 1 or samples[0][1]:
            states.append({"ref": way["ref"], "samples": samples})
    write_json(out / "doors.json", {"states": states})

    write_json(out / "counts.json", {"series": [
        {"id": "people_out", "quantity": "count", "unit": "persons", "v": out_count},
        {"id": "people_inside", "quantity": "count", "unit": "persons", "v": [n - v for v in out_count]},
        {"id": "people_queueing", "quantity": "count", "unit": "persons", "v": queue_count}]})

    left = sorted((t, a) for a, t in enumerate(out_at) if not math.isnan(t))
    if left:
        marks = {0: "the first person is out", len(left) // 2: "half are out", len(left) - 1: "the last person is out"}
        for rank, (t, a) in enumerate(left):
            if n <= 20:
                events.append({"t": t, "kind": "out", "text": f"{agents[a]['id']} is out"})
            elif rank in marks:
                events.append({"t": t, "kind": "out", "text": marks[rank]})
    for k, way in enumerate(floor.ways):
        if passed[k]:
            events.append({"t": first_pass[k], "kind": "used", "ref": way["ref"],
                           "text": f"{way['ref']} is used, by {passed[k]} {'person' if passed[k] == 1 else 'people'} in all"})
    last_t = (frames - 1) * FRAME_S
    still = n - len(left) - int(trapped.sum())
    if not math.isnan(cleared_at):
        events.append({"t": cleared_at, "kind": "cleared", "text": f"everyone who could leave is out after {cleared_at:g} s"})
    elif still:
        events.append({"t": last_t, "kind": "not_cleared", "text": f"{still} of {n} people are still inside after {last_t:g} s"})
    events.sort(key=lambda e: e["t"])
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")

    record = {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": info["solver"]["id"], "version": info["solver"]["version"], "solverSha256": info["solver"]["sha256"],
                "level": info["level"], "method": info["solver"]["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(wall_s, 2)},
        "frame": "z-up", "units": "m",
        "time": {"t0": 0.0, "dt": FRAME_S, "frames": frames, "complete": True},
        "compression": "gzip", "grid": None,
        "items": [{"id": "people", "kind": "paths", "agents": "people/agents.json", "means": MEANS, "chunkFrames": CHUNK_FRAMES},
                  {"id": "doors", "kind": "states", "file": "doors.json"},
                  {"id": "counts", "kind": "series", "file": "counts.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]}
    write_json(out / "result.json", record)
    return record
