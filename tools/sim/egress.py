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

Deterministic: the same ``in/`` gives the same ``out/``, byte for byte, in every implementation
(placement uses a spelled-out shuffle; distances are plain square roots, never ``hypot``).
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

from tools.sim.records import SimError, gz, model_storeys, npy_bytes, write_json

BODY_M = 0.2             # a body's half width: solid cells are widened by this much
SPACING_M = 0.4          # people keep this far apart
PLACE_APART_M = 0.45     # and start at least this far apart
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


def _unit(v: np.ndarray) -> np.ndarray:
    """``v`` at length 1, by a plain square root (never a library norm: every engine must agree)."""
    return v / max(1e-9, math.sqrt(float(v[0]) * float(v[0]) + float(v[1]) * float(v[1])))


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
            along = _unit(corners[1] - corners[0])
            through = _unit(corners[3] - corners[0])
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


_MASK64 = (1 << 64) - 1


def shuffled(count: int, seed: int) -> list[int]:
    """``0 .. count-1`` in a fixed order that depends on ``seed`` alone: a Fisher-Yates shuffle driven
    by SplitMix64. Spelled out, not taken from a library, so every implementation of this solver
    places the same people in the same spots."""
    state = seed & _MASK64
    order = list(range(count))
    for i in range(count - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & _MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        z ^= z >> 31
        j = z % (i + 1)
        order[i], order[j] = order[j], order[i]
    return order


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
        order = shuffled(len(cells), 1 + n)
        placed = 0
        for k in order:
            x, y = floor.centre(int(cells[k][0]), int(cells[k][1]))
            if all((x - a) * (x - a) + (y - b) * (y - b) >= PLACE_APART_M * PLACE_APART_M for a, b in taken):
                taken.append((x, y))
                groups.append(ref)
                placed += 1
                if placed == count:
                    break
        if placed < count:
            raise SimError(f"inputs.occupants[{n}].count", f"'{ref}' holds {placed} people standing 0.45 m apart, not {count}")
    return taken, groups


class Crowd:
    """Everyone in a run: where they are, and what the run records about them frame by frame."""

    def __init__(self, floor: Floor, start: list[tuple[float, float]], groups: list[str], speed: float):
        self.floor, self.groups, self.speed = floor, groups, speed
        self.n = n = len(start)
        self.pos = np.array(start, dtype=np.float64)
        self.present = np.ones(n, dtype=bool)
        #: left since the last frame: shown once more, as out, where they left
        self.leaving = np.zeros(n, dtype=bool)
        self.trapped = np.array([not floor.inside[floor.cell_of(x, y)] for x, y in start])
        self.means = np.full(n, _CODE["walk"], dtype=np.uint8)
        self.means[self.trapped] = _CODE["wait"]
        self.moved = np.zeros(n)
        self.in_way = np.zeros(n, dtype=np.int32)
        self.out_at = [math.nan] * n
        self.tokens = [1.0] * len(floor.ways)
        self.passed = [0] * len(floor.ways)
        self.first_pass = [math.nan] * len(floor.ways)
        self.frames_pos: list[np.ndarray] = []
        self.frames_means: list[np.ndarray] = []
        self.out_count: list[int] = []
        self.queue_count: list[int] = []
        self.door_open: list[list[float]] = [[] for _ in floor.ways]
        self.cleared_at = math.nan
        self.events: list[dict] = []
        if self.trapped.any():
            where = sorted({groups[a] for a in range(n) if self.trapped[a]})
            self.events.append({"t": 0.0, "kind": "trapped",
                                "text": f"{int(self.trapped.sum())} of {n} people cannot reach a way out (in {', '.join(where)}): "
                                        "no passage wide enough for a person leads outside"})

    # --- recording

    def record(self, t: float) -> None:
        """Writes down the frame at ``t``: where everyone is, by what means, and which doors stand open."""
        row = np.full((self.n, 3), np.nan, dtype=np.float32)
        shown = self.present | self.leaving
        row[shown, 0], row[shown, 1], row[shown, 2] = self.pos[shown, 0], self.pos[shown, 1], self.floor.floor_z
        code = np.where(self.leaving, _CODE["out"], np.where(self.present, self.means, 0)).astype(np.uint8)
        self.leaving[:] = False
        self.frames_pos.append(row)
        self.frames_means.append(code)
        self.out_count.append(int(self.n - self.present.sum()))
        self.queue_count.append(int((code == _CODE["queue"]).sum()))
        for k in range(len(self.floor.ways)):
            self.door_open[k].append(1.0 if self._someone_near(k) else 0.0)
        if self.all_done() and math.isnan(self.cleared_at) and not self.trapped.all():
            self.cleared_at = t

    def _someone_near(self, k: int) -> bool:
        floor, way = self.floor, self.floor.ways[k]
        reach = int(round(NEAR_DOOR_M / floor.cell))
        for a in np.nonzero(self.present)[0]:
            x, y = self.pos[a]
            dx, dy, near = x - way["centre"][0], y - way["centre"][1], NEAR_DOOR_M + way["width"] / 2
            if dx * dx + dy * dy > near * near:
                continue
            i, j = floor.cell_of(x, y)
            if (floor.way[max(0, i - reach):i + reach + 1, max(0, j - reach):j + reach + 1] == k + 1).any():
                return True
        return False

    def all_done(self) -> bool:
        """Nobody who can leave is still inside."""
        return not (self.present & ~self.trapped).any()

    def finished(self, t: float) -> bool:
        """The run may stop: all are out (and two more seconds were shown), or nobody can move at all."""
        if self.trapped.all():
            return len(self.frames_pos) > 4
        return self.all_done() and (math.isnan(self.cleared_at) or t >= self.cleared_at + 2.0)

    # --- walking

    def walk(self, t_next: float) -> None:
        """Everyone walks for one frame's time; ``t_next`` is the time of the frame this leads to."""
        floor = self.floor
        self.moved[:] = 0.0
        self.in_way[:] = 0
        for _ in range(int(round(FRAME_S / STEP_S))):
            for k, way in enumerate(floor.ways):
                if way["door"]:
                    flow = DOOR_FLOW * way["width"]
                    self.tokens[k] = min(max(1.0, flow * FRAME_S), self.tokens[k] + flow * STEP_S)
            active = [a for a in range(self.n) if self.present[a] and not self.trapped[a]]
            active.sort(key=lambda a: (floor.dist[floor.cell_of(self.pos[a, 0], self.pos[a, 1])], a))
            buckets: dict[tuple[int, int], list[int]] = {}
            for a in np.nonzero(self.present)[0]:
                buckets.setdefault(self._bucket(self.pos[a, 0], self.pos[a, 1]), []).append(int(a))
            for a in active:
                if self._step(a, buckets, t_next) and floor.outside[floor.cell_of(self.pos[a, 0], self.pos[a, 1])]:
                    self.present[a] = False
                    self.leaving[a] = True
                    buckets[self._bucket(self.pos[a, 0], self.pos[a, 1])].remove(a)
                    self.out_at[a] = t_next
        for a in range(self.n):
            if self.trapped[a] or not self.present[a]:
                continue
            w = int(floor.way[floor.cell_of(self.pos[a, 0], self.pos[a, 1])])
            if w:
                self.means[a] = _CODE["door" if floor.ways[w - 1]["door"] else "window"]
            else:
                self.means[a] = _CODE["walk"] if self.moved[a] > 0.25 * self.speed * FRAME_S else _CODE["queue"]

    @staticmethod
    def _bucket(x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / SPACING_M)), int(math.floor(y / SPACING_M)))

    def _goals(self, i: int, j: int) -> list[tuple[float, float]]:
        """Where a person in cell (i, j) aims: a few cells down the way out, else the very next cell."""
        floor = self.floor
        ti, tj = i, j
        for _ in range(LOOKAHEAD):
            ni, nj = floor.next[ti, tj]
            if ni < 0:
                break
            ti, tj = int(ni), int(nj)
        goals = [floor.centre(ti, tj)]
        if floor.next[i, j][0] >= 0:
            goals.append(floor.centre(int(floor.next[i, j][0]), int(floor.next[i, j][1])))
        return goals

    def _crowded(self, a: int, x: float, y: float, here: float, buckets: dict) -> bool:
        """Someone ahead (nearer the way out) stands within arm's length of (x, y)."""
        bx, by = self._bucket(x, y)
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for b in buckets.get((bx + ox, by + oy), ()):
                    dx, dy = x - self.pos[b, 0], y - self.pos[b, 1]
                    if b == a or dx * dx + dy * dy >= SPACING_M * SPACING_M:
                        continue
                    ahead = self.floor.dist[self.floor.cell_of(self.pos[b, 0], self.pos[b, 1])]
                    if ahead < here or (ahead == here and b < a):
                        return True
        return False

    def _admit(self, a: int, from_way: int, entering: int, t_next: float) -> bool:
        """Lets person ``a`` into way ``entering`` (1-based; 0 is none) if its flow allows. A window has no limit."""
        if not entering or entering == self.in_way[a] or from_way == entering or not self.floor.ways[entering - 1]["door"]:
            return True
        if self.tokens[entering - 1] < 1.0:
            return False  # the doorway is full for now
        self.tokens[entering - 1] -= 1.0
        self.passed[entering - 1] += 1
        if math.isnan(self.first_pass[entering - 1]):
            self.first_pass[entering - 1] = t_next
        return True

    def _step(self, a: int, buckets: dict, t_next: float) -> bool:
        """One time step for person ``a``. True when they moved."""
        floor = self.floor
        x, y = self.pos[a]
        i, j = floor.cell_of(x, y)
        here = floor.dist[i, j]
        from_way = int(floor.way[i, j])
        rate = WINDOW_SPEED if from_way and not floor.ways[from_way - 1]["door"] else self.speed
        for gx, gy in self._goals(i, j):
            length = math.sqrt((gx - x) * (gx - x) + (gy - y) * (gy - y))
            if length < 1e-9:
                continue
            f = min(1.0, rate * STEP_S / length)
            nx, ny = x + (gx - x) * f, y + (gy - y) * f
            ci, cj = floor.cell_of(nx, ny)
            if not (floor.free[ci, cj] or floor.outside[ci, cj]) or floor.dist[ci, cj] > here + 1e-9:
                continue
            if self._crowded(a, nx, ny, here, buckets):
                continue
            entering = int(floor.way[ci, cj])
            if not self._admit(a, from_way, entering, t_next):
                continue
            if entering:
                self.in_way[a] = entering
            buckets[self._bucket(x, y)].remove(a)
            self.moved[a] += math.sqrt((nx - x) * (nx - x) + (ny - y) * (ny - y))
            self.pos[a] = (nx, ny)
            buckets.setdefault(self._bucket(nx, ny), []).append(a)
            return True
        return False


def solve(run: Path) -> dict:
    """Runs the scenario in ``run/in`` and writes ``run/out``. Returns the result record."""
    started = time.perf_counter()
    run = Path(run)
    scenario = _read(run / "in" / "scenario.json")
    info = _read(run / "in" / "run.json")
    inputs = scenario["inputs"]
    duration = float(inputs["duration_s"])
    out = run / "out"
    (out / "people").mkdir(parents=True, exist_ok=True)

    floor = Floor(run, list(inputs.get("closed", [])), list(inputs.get("windows", [])))
    start, groups = _place(floor, _read(run / "in" / "model" / "spaces.json"), inputs["occupants"])
    crowd = Crowd(floor, start, groups, float(inputs.get("walking_speed_m_s", 1.2)))
    max_frames = int(math.floor(duration / FRAME_S)) + 1
    with (out / "progress.jsonl").open("w", encoding="utf-8") as progress:
        for frame in range(max_frames):
            t = frame * FRAME_S
            crowd.record(t)
            if frame % 20 == 0:
                progress.write(json.dumps({"t": t, "of": duration, "note": f"{crowd.out_count[-1]} of {crowd.n} out"}) + "\n")
                progress.flush()
            if crowd.finished(t):
                break
            if frame + 1 < max_frames:
                crowd.walk(t + FRAME_S)
    return _write(run, scenario, info, crowd, time.perf_counter() - started)


def _events(crowd: Crowd, agents: list[dict], last_t: float) -> list[dict]:
    """What happened, in order of time: who is trapped, each way's first use, who got out, how it ended."""
    events = list(crowd.events)
    n = crowd.n
    left = sorted((t, a) for a, t in enumerate(crowd.out_at) if not math.isnan(t))
    marks = {0: "the first person is out", len(left) // 2: "half are out", len(left) - 1: "the last person is out"}
    for rank, (t, a) in enumerate(left):
        if n <= 20:
            events.append({"t": t, "kind": "out", "text": f"{agents[a]['id']} is out"})
        elif rank in marks:
            events.append({"t": t, "kind": "out", "text": marks[rank]})
    for k, way in enumerate(crowd.floor.ways):
        if crowd.passed[k]:
            who = "1 person" if crowd.passed[k] == 1 else f"{crowd.passed[k]} people"
            events.append({"t": crowd.first_pass[k], "kind": "used", "ref": way["ref"],
                           "text": f"{way['ref']} is used, by {who} in all"})
    still = n - len(left) - int(crowd.trapped.sum())
    if not math.isnan(crowd.cleared_at):
        events.append({"t": crowd.cleared_at, "kind": "cleared",
                       "text": f"everyone who could leave is out after {crowd.cleared_at:g} s"})
    elif still:
        events.append({"t": last_t, "kind": "not_cleared", "text": f"{still} of {n} people are still inside after {last_t:g} s"})
    events.sort(key=lambda e: e["t"])
    return events


def _door_states(crowd: Crowd) -> list[dict]:
    """Each way's open value over time, as samples at its changes. A way nobody came near is left out."""
    states = []
    for k, way in enumerate(crowd.floor.ways):
        values = crowd.door_open[k]
        samples = [[0.0, values[0]]] + [[f * FRAME_S, values[f]] for f in range(1, len(values)) if values[f] != values[f - 1]]
        if len(samples) > 1 or samples[0][1]:
            states.append({"ref": way["ref"], "samples": samples})
    return states


def _write(run: Path, scenario: dict, info: dict, crowd: Crowd, wall_s: float) -> dict:
    out = run / "out"
    n, frames = crowd.n, len(crowd.frames_pos)
    agents = [{"id": f"p-{a + 1:03d}", "group": crowd.groups[a]} for a in range(n)]
    write_json(out / "people" / "agents.json", agents)
    for c in range(math.ceil(frames / CHUNK_FRAMES)):
        part = slice(c * CHUNK_FRAMES, min(frames, (c + 1) * CHUNK_FRAMES))
        (out / "people" / f"pos-{c:05d}.npy.gz").write_bytes(gz(npy_bytes(np.stack(crowd.frames_pos[part]), "<f4")))
        (out / "people" / f"means-{c:05d}.npy.gz").write_bytes(gz(npy_bytes(np.stack(crowd.frames_means[part]), "|u1")))
    write_json(out / "doors.json", {"states": _door_states(crowd)})
    write_json(out / "counts.json", {"series": [
        {"id": "people_out", "quantity": "count", "unit": "persons", "v": crowd.out_count},
        {"id": "people_inside", "quantity": "count", "unit": "persons", "v": [n - v for v in crowd.out_count]},
        {"id": "people_queueing", "quantity": "count", "unit": "persons", "v": crowd.queue_count}]})
    events = _events(crowd, agents, (frames - 1) * FRAME_S)
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")

    solver = info["solver"]
    record = {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(wall_s, 2)},
        "frame": "z-up", "units": "m", "storeys": model_storeys(run),
        "time": {"t0": 0.0, "dt": FRAME_S, "frames": frames, "complete": True},
        "compression": "gzip", "grid": None,
        "items": [{"id": "people", "kind": "paths", "agents": "people/agents.json", "means": MEANS, "chunkFrames": CHUNK_FRAMES},
                  {"id": "doors", "kind": "states", "file": "doors.json"},
                  {"id": "counts", "kind": "series", "file": "counts.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]}
    write_json(out / "result.json", record)
    return record
