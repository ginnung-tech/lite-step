"""``ginnung.smoke`` (sim-solver 1.11): smoke filling the rooms from one fire, handed over as a ``cloud``.

Two rooms side by side, 4 x 3 m and 2.5 m high, joined by a door 0.9 x 2.1 m; a door out of the second room.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.sim import runner, smoke  # noqa: E402
from tools.sim.cloud import Box  # noqa: E402
from tools.sim.records import check_result, read_npy  # noqa: E402

TWO_ROOMS_ONE_DOOR = '''
from lite_step import compile_main
from lite_step.models import Project, Wall, Door, Slab, Space, Box, Point, Material

T, H = 200, 2500
CONCRETE = Material(key="Concrete_C25-30")


def box(name, x0, y0, z0, x1, y1, z1):
    return Box(name=name, start=Point(x=x0, y=y0, z=z0), end=Point(x=x1, y=y1, z=z1), material=CONCRETE)


def wall(name, x0, y0, x1, y1):
    w = Wall(name=name)
    w.add(box("body", x0, y0, 0, x1, y1, H))
    return w


def generate_project():
    proj = Project(name="Two rooms")
    between = wall("between", 4000, 0, 4000 + T, 3000)
    between.anchor(Door(name="through", width=900, height=2100), along=1500)
    east = wall("east", 8000 + T, 0, 8000 + 2 * T, 3000)
    east.anchor(Door(name="out", width=900, height=2100), along=1500)
    floor = Slab(name="floor")
    floor.add(box("body", -T, -T, -200, 8000 + 2 * T, 3000 + T, 0))
    lid = Slab(name="lid")
    lid.add(box("body", -T, -T, H, 8000 + 2 * T, 3000 + T, H + 200))
    fire = Space(name="fire")
    fire.add(Box(start=Point(x=0, y=0, z=0), end=Point(x=4000, y=3000, z=H)))
    next_room = Space(name="next")
    next_room.add(Box(start=Point(x=4000 + T, y=0, z=0), end=Point(x=8000 + T, y=3000, z=H)))
    proj.add(wall("south", -T, -T, 8000 + 2 * T, 0), wall("north", -T, 3000, 8000 + 2 * T, 3000 + T),
             wall("west", -T, 0, 0, 3000), between, east, floor, lid, fire, next_room)
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
'''


@pytest.fixture(scope="module")
def two_rooms(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("smoke") / "two-rooms"
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(TWO_ROOMS_ONE_DOOR, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("LITE_STEP_SIM_RUNS", str(tmp_path / "runs"))
    return tmp_path / "runs"


def run_smoke(project: Path, tmp_path: Path, name: str, inputs: dict) -> dict:
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"scenario": "1.0", "name": name, "title": name, "solver": "ginnung.smoke", "inputs": inputs}),
                    encoding="utf-8")
    return runner.run_scenario(path, ifc=project / "model" / "output.ifc", project=project)


def _frame(folder: Path, f: int) -> tuple[list, np.ndarray, np.ndarray, dict]:
    """The cloud's owners and frame ``f`` (the last frame with files at or before it): places, owners, values."""
    base = folder / "smoke"
    while not (base / "points" / f"{f:05d}.npy").is_file():
        f -= 1
    owners = json.loads((base / "owners.json").read_text(encoding="utf-8"))
    raw = read_npy(base / "points" / f"{f:05d}.npy")
    own = read_npy(base / "owner" / f"{f:05d}.npy").astype(int)
    boxes = [Box(np.array(o["origin"]), np.array(o["axes"]), np.array(o["sizeM"])) for o in owners]
    places = np.array([boxes[o].place(r) for r, o in zip(raw, own)])
    values = {k: read_npy(base / k / f"{f:05d}.npy").astype(float) for k in ("thickness", "visibility", "t")}
    return owners, places, own, values


def test_the_plume_and_a_door_flow_as_the_formulas_say():
    """By hand. A 1 MW fire, 2.5 m of clear air: Qc = 700 kW, 0.071 x 700^(1/3) x 2.5^(5/3) + 0.0018 x 700
    = 0.071 x 8.879 x 4.605 + 1.26 = 4.163 kg/s. A door 0.9 m wide, a layer 200 K warmer, 0.5 m below its top:
    2/3 x 0.7 x 0.9 x 1.2 x sqrt(2 x 9.81 x 200 / 493.15) x 0.5^1.5 = 0.504 x 2.821 x 0.3536 = 0.5026 kg/s."""
    assert smoke.plume_kg_s(1000.0, 2.5) == pytest.approx(4.163, abs=1e-3)
    assert smoke.door_kg_s(0.9, 200.0, 0.5) == pytest.approx(0.5026, abs=1e-3)
    assert smoke.door_kg_s(0.9, 200.0, -0.1) == 0.0, "a layer above the door's top lets nothing through"
    assert smoke.fire_kw(150.0, 1000.0, 300.0) == pytest.approx(250.0) and smoke.fire_kw(900.0, 1000.0, 300.0) == 1000.0


def test_smoke_fills_the_fire_room_from_the_ceiling_then_spills_into_the_next(two_rooms, tmp_path):
    s = run_smoke(two_rooms, tmp_path, "fire-open", {"fire_room": "space:fire", "duration_s": 300, "frame_s": 10})
    folder = Path(s["folder"])
    record = check_result(folder)["record"]
    assert [i["kind"] for i in record["items"]] == ["cloud", "events"] and record["time"]["frames"] == 31
    owners, places, own, values = _frame(folder, 0)
    assert {o["ref"] for o in owners} == {"space:fire", "space:next"} and all(o["in"] == "space" and o["outline"] for o in owners)
    assert values["thickness"].max() == 0.0 and values["t"] == pytest.approx(20.0), "at the start every room is clear"

    fire = [o["ref"] for o in owners].index("space:fire")
    _, places, own, values = _frame(folder, 12)                     # two minutes in
    mine = own == fire
    top = mine & (places[:, 2] > 2.4)
    low = mine & (places[:, 2] < 0.3)
    assert values["thickness"][top].min() > 0.05 and values["t"][top].min() > 25, "smoke and heat under the fire room's ceiling"
    assert values["thickness"][low].max() == 0.0 and values["visibility"][low].min() == 30.0, "clear air near its floor"

    through = next(e for e in s["events"] if e["kind"] == "door")
    assert "through" in through["ref"] and "space:fire" in through["text"], through
    low_at = next(e["t"] for e in s["events"] if e["kind"] == "layer" and e["ref"] == "space:fire")
    assert 0 < through["t"] < low_at, "smoke spills through the door (top 2.1 m) before the layer is down to 1.8 m"
    _, places, own, values = _frame(folder, 30)
    beyond = own == [o["ref"] for o in owners].index("space:next")
    assert values["thickness"][beyond & (places[:, 2] > 2.4)].max() > 0.0, "by the end smoke has reached the next room"


def test_a_shut_door_keeps_the_next_room_clear(two_rooms, tmp_path):
    s = run_smoke(two_rooms, tmp_path, "fire-shut", {"fire_room": "space:fire", "duration_s": 300, "frame_s": 10,
                                                     "closed": ["door:through:wall:between"]})
    folder = Path(s["folder"])
    owners, places, own, values = _frame(folder, 30)
    beyond = own == [o["ref"] for o in owners].index("space:next")
    assert values["thickness"][beyond].max() == 0.0, "nothing passes a shut door"
    assert not any(e["kind"] == "door" for e in s["events"])


def test_the_layers_border_is_smooth_not_a_step():
    room = smoke.Room(ref="r", global_id=None, floor=0.0, height=2.5, area=12.0, outline=[[0, 0], [4, 0], [4, 3], [0, 3]],
                      low=np.zeros(3), high=np.array([4.0, 3.0, 2.5]), volume=12.0, mass=12.0, energy=1200.0, soot=0.003)
    assert room.bottom == pytest.approx(1.5)
    zs = np.linspace(1.2, 1.8, 13)
    thick = smoke.picture(room, np.column_stack([np.full(13, 2.0), np.full(13, 1.5), zs]))["thickness"]
    assert np.all(np.diff(thick) >= 0) and thick[0] == 0.0 and thick[-1] == pytest.approx(1 - np.exp(-8700 * 0.003 / 12))
    assert 0 < thick[6] < thick[-1], "at the layer's bottom the smoke is half as thick: a graded border"
