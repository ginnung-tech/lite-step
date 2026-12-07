"""Smoke filling the rooms from one fire, for a picture: ``ginnung.smoke`` (sim-solver 1.11).

A two-zone model of the kind fire engineers begin with, kept small. Every room holds a smoke layer under
its ceiling over clear air. The fire's plume carries air up into its room's layer; the layer deepens; once
its bottom is below a door's top, smoke spills through the door into the layer of the room beyond, or out
of the building. Each step is 0.5 s.

- **The plume** (Zukoski, CIBSE Guide E): ``m = 0.071 Qc^(1/3) z^(5/3) + 0.0018 Qc`` kg/s, ``Qc`` the
  convective 70 % of the fire in kW and ``z`` the clear height under the layer.
- **A layer** is one temperature and one soot load over its room; its depth is its volume over the floor
  area. 60 % of the convective heat goes into the walls and ceiling, not the layer.
- **A door** lets smoke through once the layer is below its top:
  ``m = 2/3 x 0.7 x width x 1.2 x sqrt(2 g dT / T) x (top - layer bottom)^1.5`` kg/s.
- **Soot**: 1 kg of fuel per 20 MJ, 0.05 kg of soot per kg burnt; light falls off as ``exp(-K L)`` with
  ``K = 8700 x soot per m3``; visibility ``3 / K`` m, at most 30.

The picture is a ``cloud`` (tools/sim/cloud.py) of points on a lattice through each room. Under a layer
the air is clear; across 0.3 m about its bottom the values pass smoothly from one to the other.

Nothing here knows Lite-STEP: it reads the run folder's ``spaces`` and ``openings`` only.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from tools.sim.cloud import Cloud, Value
from tools.sim.heat import in_outline
from tools.sim.records import SimError, model_storeys, write_json

STEP_S = 0.5
AMBIENT_C = 20.0
AMBIENT_K = AMBIENT_C + 273.15
AIR_KG_M3 = 1.2
CP_KJ_KGK = 1.005
G = 9.81
CONVECTIVE = 0.7            # the share of a fire's heat its plume carries
TO_WALLS = 0.6              # the share of the convective heat the walls and ceiling take
DISCHARGE = 0.7             # a door's flow coefficient
FUEL_MJ_KG = 20.0           # heat of combustion
SOOT_KG_KG = 0.05           # soot yield
EXTINCTION_M2_KG = 8700.0   # mass extinction coefficient of soot
MAX_VISIBILITY_M = 30.0
#: A door joins the rooms whose outline holds a point this far beyond its faces, within FLOOR_M of its floor.
BEYOND_M = 0.3
FLOOR_M = 0.5
#: The picture: at most this many points across a room in plan, one every LATTICE_UP_M up, at most UP_POINTS.
PLAN_POINTS = 5
LATTICE_UP_M = 0.25
UP_POINTS = 16
#: The layer's bottom is drawn as a smooth change over this height.
BORDER_M = 0.3
#: When a room's layer counts as low and its smoke as thick (for events): above its floor, and visibility.
EYE_M = 1.8
SEE_M = 10.0


@dataclass
class Room:
    ref: str
    global_id: Optional[str]
    floor: float
    height: float
    area: float
    outline: list
    low: np.ndarray
    high: np.ndarray
    volume: float = 0.0          # of the layer, m3
    mass: float = 0.0            # of the layer, kg
    energy: float = 0.0          # above ambient, kJ
    soot: float = 0.0            # kg
    seen: dict = field(default_factory=dict)   # what has been said of it, for events

    @property
    def depth(self) -> float:
        return min(self.height, self.volume / self.area) if self.area > 0 else 0.0

    @property
    def bottom(self) -> float:
        """The layer's bottom above the room's floor (m)."""
        return self.height - self.depth

    @property
    def rise_k(self) -> float:
        return self.energy / (self.mass * CP_KJ_KGK) if self.mass > 1e-9 else 0.0

    @property
    def extinction(self) -> float:
        return EXTINCTION_M2_KG * self.soot / self.volume if self.volume > 1e-9 else 0.0


@dataclass
class Door:
    ref: str
    width: float
    top: float                   # above the floor of the room it leaves, set per side
    sill: float
    rooms: tuple                 # (index or None, index or None): the two sides


def fire_kw(t: float, peak: float, growth: float) -> float:
    return min(peak, 1000.0 * (t / growth) ** 2)


def plume_kg_s(q_kw: float, clear_m: float) -> float:
    qc = CONVECTIVE * q_kw
    if qc <= 0:
        return 0.0
    return 0.071 * qc ** (1.0 / 3.0) * max(clear_m, 0.0) ** (5.0 / 3.0) + 0.0018 * qc


def door_kg_s(width: float, rise_k: float, below_top_m: float) -> float:
    if below_top_m <= 0 or rise_k <= 0:
        return 0.0
    layer_k = AMBIENT_K + rise_k
    return 2.0 / 3.0 * DISCHARGE * width * AIR_KG_M3 * math.sqrt(2 * G * rise_k / layer_k) * below_top_m ** 1.5


def _rooms(spaces: list[dict]) -> list[Room]:
    rooms = []
    for s in spaces:
        outline = s.get("outline") or []
        if len(outline) < 3:
            continue
        xy = np.asarray(outline, dtype=float)
        low = np.array([xy[:, 0].min(), xy[:, 1].min(), float(s["floorM"])])
        high = np.array([xy[:, 0].max(), xy[:, 1].max(), float(s["floorM"]) + float(s["heightM"])])
        rooms.append(Room(ref=s["ref"], global_id=s.get("globalId"), floor=float(s["floorM"]), height=float(s["heightM"]),
                          area=float(s["areaM2"]), outline=outline, low=low, high=high))
    return rooms


def _side(rooms: list[Room], at: np.ndarray) -> Optional[int]:
    for i, room in enumerate(rooms):
        if abs(at[2] - room.floor) <= FLOOR_M and in_outline(at[None, :2], room.outline)[0]:
            return i
    return None


def _doors(openings: list[dict], rooms: list[Room], closed: set[str]) -> tuple[list[Door], list[str]]:
    """The open doors and the rooms on either side of each; and the doors that join nothing, by ref."""
    doors, lone = [], []
    for o in openings:
        if o["ifcClass"] != "IfcDoor" or o["ref"] in closed or o.get("globalId") in closed:
            continue
        origin, through = np.asarray(o["origin"], dtype=float), np.asarray(o["through"], dtype=float)
        reach = float(o.get("halfDepthM", 0.1)) + BEYOND_M
        sides = (_side(rooms, origin + through * reach), _side(rooms, origin - through * reach))
        if sides[0] is None and sides[1] is None:
            lone.append(o["ref"])
            continue
        if sides[0] == sides[1]:
            continue
        doors.append(Door(ref=o["ref"], width=float(o["widthM"]), top=float(o["sillM"]) + float(o["heightM"]),
                          sill=float(o["sillM"]), rooms=sides))
    return doors, lone


def _lattice(room: Room) -> np.ndarray:
    size = room.high - room.low
    across = [max(1, min(PLAN_POINTS, int(round(size[k] / 1.0)))) for k in (0, 1)]
    up = max(2, min(UP_POINTS, int(round(room.height / LATTICE_UP_M)) + 1))
    xs = room.low[0] + (np.arange(across[0]) + 0.5) * size[0] / across[0]
    ys = room.low[1] + (np.arange(across[1]) + 0.5) * size[1] / across[1]
    zs = room.floor + np.linspace(0.0, room.height, up)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    kept = grid[in_outline(grid[:, :2], room.outline)]
    if not len(kept):                     # a room too narrow for the lattice: a column at its middle
        middle = room.low[:2] + size[:2] / 2
        kept = np.column_stack([np.full(up, middle[0]), np.full(up, middle[1]), zs])
    return kept


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def picture(room: Room, places: np.ndarray) -> dict[str, np.ndarray]:
    """The values at a room's points: the layer's above its bottom, clear air under it, a smooth change between."""
    above = places[:, 2] - room.floor - room.bottom
    share = _smoothstep(above / BORDER_M + 0.5) if room.depth > 0 else np.zeros(len(places))
    k = room.extinction
    thickness = (1.0 - math.exp(-k)) * share
    k_here = k * share
    visibility = np.where(k_here > 3.0 / MAX_VISIBILITY_M, 3.0 / np.maximum(k_here, 1e-12), MAX_VISIBILITY_M)
    t = AMBIENT_C + room.rise_k * share
    return {"thickness": thickness, "visibility": visibility, "t": t}


def _step(rooms: list[Room], doors: list[Door], fire: int, q_kw: float, events: list[dict], t: float) -> None:
    """One step of 0.5 s."""
    room = rooms[fire]
    plume = plume_kg_s(q_kw, room.bottom)
    gained = [(0.0, 0.0, 0.0) for _ in rooms]      # mass, energy, soot coming in
    lost = [(0.0, 0.0, 0.0) for _ in rooms]
    heat = CONVECTIVE * q_kw * (1 - TO_WALLS) * STEP_S
    soot = q_kw / 1000.0 / FUEL_MJ_KG * SOOT_KG_KG * STEP_S
    gained[fire] = (plume * STEP_S, heat, soot)
    for door in doors:
        for side in (0, 1):
            here, there = door.rooms[side], door.rooms[1 - side]
            if here is None:
                continue
            r = rooms[here]
            m = door_kg_s(door.width, r.rise_k, door.top - r.bottom) * STEP_S
            if m <= 0 or r.mass <= 1e-9:
                continue
            m = min(m, 0.5 * r.mass)
            share = m / r.mass
            moved = (m, r.energy * share, r.soot * share)
            lost[here] = tuple(a + b for a, b in zip(lost[here], moved))
            if there is not None:
                gained[there] = tuple(a + b for a, b in zip(gained[there], moved))
            if door.ref not in r.seen:
                r.seen[door.ref] = True
                events.append({"t": round(t, 3), "kind": "door", "ref": door.ref,
                               "text": f"smoke goes through {door.ref} out of {r.ref}" + ("" if there is not None else ", out of the building")})
    for i, r in enumerate(rooms):
        m = r.mass + gained[i][0] - lost[i][0]
        if m <= 1e-9:
            r.mass = r.volume = r.energy = r.soot = 0.0
            continue
        r.energy = max(0.0, r.energy + gained[i][1] - lost[i][1])
        r.soot = max(0.0, r.soot + gained[i][2] - lost[i][2])
        r.mass = m
        layer_k = AMBIENT_K + r.rise_k
        r.volume = min(r.area * r.height, r.mass / (AIR_KG_M3 * AMBIENT_K / layer_k))


def _said(rooms: list[Room], events: list[dict], t: float) -> None:
    for r in rooms:
        middle = [round(float(v), 3) for v in ((r.low + r.high) / 2)]
        if "low" not in r.seen and r.depth > 0 and r.bottom < EYE_M:
            r.seen["low"] = True
            events.append({"t": round(t, 3), "kind": "layer", "ref": r.ref, "at": middle,
                           "text": f"the smoke in {r.ref} is down to {EYE_M:g} m above its floor"})
        k = r.extinction
        if "dark" not in r.seen and r.bottom < EYE_M and k > 0 and 3.0 / k < SEE_M:
            r.seen["dark"] = True
            events.append({"t": round(t, 3), "kind": "visibility", "ref": r.ref, "at": middle,
                           "text": f"in {r.ref} one sees less than {SEE_M:g} m at {EYE_M:g} m above the floor"})


def solve(run: Path) -> dict:
    """Runs the scenario in ``run/in`` and writes ``run/out``. Returns the result record."""
    started = time.perf_counter()
    run = Path(run)
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    inputs = scenario["inputs"]
    spaces = json.loads((run / "in" / "model" / "spaces.json").read_text(encoding="utf-8"))["items"]
    openings = json.loads((run / "in" / "model" / "openings.json").read_text(encoding="utf-8"))["items"]
    rooms = _rooms(spaces)
    if not rooms:
        raise SimError("spaces", "the model has no rooms with an outline (IfcSpace): smoke fills rooms")
    wanted = inputs["fire_room"]
    fire = next((i for i, r in enumerate(rooms) if wanted in (r.ref, r.global_id)), None)
    if fire is None:
        raise SimError("inputs.fire_room", f"the model has no room '{wanted}'; its rooms are: {', '.join(r.ref for r in rooms[:20])}")
    closed = set(inputs.get("closed", []))
    doors, lone = _doors(openings, rooms, closed)
    peak, growth = float(inputs["peak_kw"]), float(inputs["growth_s"])
    duration, frame_s = float(inputs["duration_s"]), float(inputs["frame_s"])
    frames = int(math.floor(duration / frame_s)) + 1
    steps_per_frame = max(1, int(round(frame_s / STEP_S)))

    cloud = Cloud("smoke", [Value("thickness", "smoke_density", "1", tolerance=0.02),
                            Value("visibility", "visibility", "m", tolerance=0.5),
                            Value("t", "temperature", "degC", tolerance=1.0)])
    places, owner = [], []
    for r in rooms:
        o = cloud.room(r.ref, r.global_id, r.low, r.high, r.outline)
        pts = _lattice(r)
        places.append(pts)
        owner.append(np.full(len(pts), o))
    every = np.concatenate(places)
    owners = np.concatenate(owner)

    def frame() -> None:
        values = [picture(r, pts) for r, pts in zip(rooms, places)]
        cloud.frame(every, owners, {k: np.concatenate([v[k] for v in values]) for k in ("thickness", "visibility", "t")})

    events: list[dict] = []
    t = 0.0
    reached = peak <= 0
    frame()
    for f in range(1, frames):
        for _ in range(steps_per_frame):
            q = fire_kw(t + STEP_S / 2, peak, growth)
            _step(rooms, doors, fire, q, events, t)
            t += STEP_S
            if not reached and q >= peak:
                reached = True
                events.append({"t": round(t, 3), "kind": "fire", "ref": rooms[fire].ref,
                               "text": f"the fire in {rooms[fire].ref} reaches its peak of {peak:,.0f} kW"})
        _said(rooms, events, t)
        frame()
    if not reached:
        events.append({"t": 0.0, "kind": "fire", "ref": rooms[fire].ref,
                       "text": f"the fire in {rooms[fire].ref} grows to {fire_kw(duration, peak, growth):,.0f} kW by the end; its peak of {peak:,.0f} kW is not reached"})
    for r in rooms:
        if r.depth > 0:
            events.append({"t": round(t, 3), "kind": "end", "ref": r.ref,
                           "text": f"{r.ref}: the smoke's bottom is {r.bottom:.2f} m above the floor, at about {AMBIENT_C + r.rise_k:.0f} °C"})
    assumptions = [
        "a two-zone model: one smoke layer under each ceiling over clear air, each one temperature and one soot load over its room",
        "the fire's plume carries air up into its room's layer by Zukoski's formula (CIBSE Guide E), 70 % of its heat convective",
        "60 % of the convective heat goes into the walls and ceiling, not into the layer",
        "a door lets smoke through once the layer is below its top; every door stands open but those named shut",
        "windows stay shut and whole; no sprinklers, no mechanical ventilation, no smoke up stairs or through floors",
        f"1 kg of fuel per {FUEL_MJ_KG:g} MJ, {SOOT_KG_KG:g} kg of soot per kg burnt, light falls off by {EXTINCTION_M2_KG:g} m2 per kg of soot",
    ]
    if lone:
        assumptions.append(f"{len(lone)} door(s) join no room this run knows and are left out: " + ", ".join(lone[:12]))
    events += [{"t": 0.0, "kind": "assumed", "text": text} for text in assumptions]
    events.sort(key=lambda e: e["t"])

    out = run / "out"
    out.mkdir(parents=True, exist_ok=True)
    item = cloud.write(out)
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    solver = info["solver"]
    record = {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m", "storeys": model_storeys(run),
        "time": {"t0": 0.0, "dt": frame_s, "frames": frames, "complete": True},
        "compression": "none", "grid": None,
        "items": [item, {"id": "events", "kind": "events", "file": "events.jsonl"}]}
    write_json(out / "result.json", record)
    return record
