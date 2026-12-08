"""Heat, air, fire and smoke on one lattice: ``ginnung.physics`` (contract ``sim-solver`` 1.14).

Each check is against a closed form or a budget, never against the solver's own earlier output: conduction
from a held face against the semi-infinite solid, radiation between two facing squares against their view
factor, heat kept in a sealed box, a fire's heat against what it was asked for, and a small model through
the runner. Runs on a CUDA GPU when there is one, else on the CPU (NVIDIA Warp either way).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

warp = pytest.importorskip("warp", reason="ginnung.physics needs NVIDIA Warp (pip install -e .[physics])")

from lite_step.tests.test_tools_sim import REPO, runs, scenario  # noqa: E402,F401  (fixtures)
from tools.sim import runner  # noqa: E402
from tools.sim.physics import (Fire, Lattice, Simulation, air_graph, layer_gaps, mg_levels, open_faces,  # noqa: E402
                               partition_regions, region_values)
from tools.sim.records import check_result  # noqa: E402

SIGMA = 5.670374419e-8


def _box(n: int, h: float = 0.1):
    """A sealed concrete-shaped box of walls that pass and hold next to no heat: (kind, k, rhoc, eps, inside)."""
    kind = np.zeros((n, n, n), np.int8)
    a, b = 3, n - 3
    kind[a:b, a:b, 0:2] = 1
    kind[a:b, a:b, b - 2:b] = 1
    for sl in ((slice(a, a + 2), slice(a, b)), (slice(b - 2, b), slice(a, b)), (slice(a, b), slice(a, a + 2)), (slice(a, b), slice(b - 2, b))):
        kind[sl[0], sl[1], 2:b - 2] = 1
    k = np.where(kind > 0, 1e-9, 0.0)
    rhoc = np.where(kind > 0, 1e-3, 0.0)
    eps = np.zeros(kind.shape)
    inside = (slice(a + 2, b - 2), slice(a + 2, b - 2), slice(2, b - 2))
    return kind, k, rhoc, eps, inside


def test_the_surface_layer_starts_a_millimetre_in_and_fills_half_a_cell():
    g = layer_gaps(0.05, 8)
    assert g[0] == pytest.approx(0.001) and g.sum() == pytest.approx(0.05)
    assert np.all(np.diff(g) > 0), "each gap longer than the one before"
    assert layer_gaps(0.004, 8) == pytest.approx(np.full(8, 0.0005)), "a half cell too thin for 1 mm: even gaps"


def test_heat_conducts_from_a_held_face_as_into_a_semi_infinite_solid():
    # a column of pine, its end cell held at 100 °C; no air touches it but the far end
    h, n = 0.01, 40
    kind = np.ones((1, 1, n), np.int8)
    kind[0, 0, 0] = 2
    k = np.full(kind.shape, 0.12)
    rhoc = np.full(kind.shape, 500 * 1600.0)
    sim = Simulation(Lattice(kind, k, rhoc, np.full(kind.shape, 0.9), np.full(kind.shape, 20.0), h, hot_c=100.0))
    for _ in range(600):
        sim.step(1.0)                                     # 600 s
    t = sim.temperature()[0, 0]
    alpha = 0.12 / (500 * 1600.0)
    for i in (1, 2, 4):
        x = i * h                                         # from the held cell's centre
        want = 20 + 80 * math.erfc(x / (2 * math.sqrt(alpha * 600)))
        assert t[i] == pytest.approx(want, abs=2.0), f"{x * 100:.0f} cm in: {t[i]:.1f} °C, the closed form {want:.1f}"


def test_two_facing_squares_exchange_radiation_as_their_view_factor_says():
    # a 0.6 m square held at 900 °C faces a pine square 0.2 m away
    h = 0.1
    kind = np.zeros((20, 10, 10), np.int8)
    kind[2:4, 2:8, 2:8] = 2
    kind[6:8, 2:8, 2:8] = 1
    k = np.where(kind > 0, 0.12, 0.0)
    rhoc = np.where(kind > 0, 500 * 1600.0, 0.0)
    eps = np.where(kind > 0, 0.9, 0.0)
    sim = Simulation(Lattice(kind, k, rhoc, eps, np.full(kind.shape, 20.0), h, hot_c=900.0))
    sim.radiate()
    cells, dirs, _t = sim.faces()
    facing = (dirs == 0) & (kind[tuple(cells.T)] == 1)
    got = sim.irradiance()[facing].mean()
    X = Y = 0.6 / 0.2                                     # parallel, directly opposed squares (Incropera, table 13.2)
    F = 2 / (math.pi * X * Y) * (math.log(math.sqrt((1 + X * X) * (1 + Y * Y) / (1 + X * X + Y * Y)))
                                 + X * math.sqrt(1 + Y * Y) * math.atan(X / math.sqrt(1 + Y * Y))
                                 + Y * math.sqrt(1 + X * X) * math.atan(Y / math.sqrt(1 + X * X))
                                 - X * math.atan(X) - Y * math.atan(Y))
    hot = 0.9 * SIGMA * 1173.15 ** 4
    want = F * hot + (1 - F) * SIGMA * 293.15 ** 4
    assert got == pytest.approx(want, rel=0.12), f"{got / 1000:.1f} kW/m², view factor {F:.3f} gives {want / 1000:.1f}"
    for _ in range(100):
        sim.step(0.1)
    _c, _d, tf = sim.faces()
    assert tf[facing].mean() > 350, "a pine face under ~50 kW/m² passes 350 °C within 10 s (a 5 cm cell's centre would not)"
    assert sim.temperature()[6:8, 2:8, 2:8].max() < 25, "the heat has not reached the cells' centres"


def test_a_sealed_box_keeps_the_heat_of_a_warm_blob_as_the_air_moves():
    # Before the pressure was scaled by the cell (2026-12-08) 40 % went in a second; before the eddies'
    # diffusion was the same from both sides of a face, 15 %.
    kind, k, rhoc, eps, inside = _box(28)
    t0 = np.full(kind.shape, 20.0)
    t0[11:15, 11:15, 4:8] = 300.0
    sim = Simulation(Lattice(kind, k, rhoc, eps, t0, 0.1))

    # Low Mach (2026-12-08): the gas's density follows its temperature, so what a closed box keeps is its air's
    # mass; at one pressure that is its heat too (rho T is the same everywhere). The sum of degrees is not kept:
    # a warm blob mixing into cool air grows the cool air more than it shrinks itself.
    def mass() -> float:
        return float(sim.gas_density()[inside][kind[inside] == 0].astype(np.float64).sum())

    start = mass()
    for _ in range(60):
        sim.step(0.05)
    assert np.abs(sim.velocity()).max() > 0.3, "the warm air rose"
    assert mass() == pytest.approx(start, rel=0.01), "and its air, so its heat, stayed in the box"


def test_a_fire_releases_what_it_is_asked_for_in_the_open_and_smothers_in_a_closed_box():
    h = 0.1
    kind = np.zeros((24, 24, 24), np.int8)
    zeros = np.zeros(kind.shape)
    open_air = Simulation(Lattice(kind, zeros, zeros, zeros, np.full(kind.shape, 20.0), h,
                                  fire=Fire((10, 10, 0), (13, 13, 3), kw=100.0)))
    released = []
    for _ in range(100):
        open_air.step(0.05)
        released.append(open_air.fire_state()[0])
    assert np.mean(released[-40:]) == pytest.approx(100e3, rel=0.05), "in the open, the heat asked for"
    kind, k, rhoc, eps, inside = _box(24)
    boxed = Simulation(Lattice(kind, k, rhoc, eps, np.full(kind.shape, 20.0), h, fire=Fire((10, 10, 2), (13, 13, 5), kw=100.0)))
    late = []
    for s in range(800):
        boxed.step(0.1)
        if s >= 700:
            late.append(boxed.fire_state()[0])
    o2 = boxed.oxygen()[inside][kind[inside] == 0]
    assert np.mean(late) < 10e3, "in a sealed box the fire has used the oxygen and all but stopped"
    assert o2.mean() < 0.17, f"the box's oxygen is spent towards 0.15 ({o2.mean():.3f})"
    assert np.nanmean(boxed.smoke()[inside]) > 0.5, "and the box is full of smoke"


def test_heated_gas_expands_by_its_heat_and_a_sealed_room_takes_it_as_pressure():
    # Low Mach (2026-12-08): an ideal gas at one pressure has rho T the same everywhere, so gas heated at Q watts
    # grows by Q / (rho cp T) = Q R / (p cp) m3/s, whatever its temperature; incompressible, it grew by nothing.
    h = 0.1
    kind = np.zeros((24, 24, 24), np.int8)
    zeros = np.zeros(kind.shape)
    open_air = Simulation(Lattice(kind, zeros, zeros, zeros, np.full(kind.shape, 20.0), h,
                                  fire=Fire((10, 10, 0), (13, 13, 3), kw=100.0)))
    grown, heat = [], []
    for s in range(100):
        open_air.step(0.05)
        if s >= 60:
            grown.append(float(open_air.expand.numpy().astype(np.float64).sum()) * h ** 3)
            heat.append(open_air.fire_state()[0] * 0.7)       # the convective share goes into the gas
    want = np.mean(heat) * (8.314462618 / 0.02896) / (101325.0 * 1005.0)
    assert np.mean(grown) == pytest.approx(want, rel=0.15), f"the gas grows by its heat ({np.mean(grown):.3f} of {want:.3f} m3/s)"
    incompressible = Simulation(Lattice(kind, zeros, zeros, zeros, np.full(kind.shape, 20.0), h,
                                        fire=Fire((10, 10, 0), (13, 13, 3), kw=100.0)), low_mach=False)
    for _ in range(20):
        incompressible.step(0.05)
    assert float(np.abs(incompressible.expand.numpy()).sum()) == 0.0, "the incompressible air does not grow"
    # A sealed box cannot grow: the heat raises its pressure, as an ideal gas of the mass it held does.
    kind, k, rhoc, eps, inside = _box(24)
    boxed = Simulation(Lattice(kind, k, rhoc, eps, np.full(kind.shape, 20.0), h, fire=Fire((10, 10, 2), (13, 13, 5), kw=100.0)))
    start = boxed.gas_density()[inside][kind[inside] == 0].astype(np.float64).sum()
    for _ in range(100):
        boxed.step(0.1)
    p = boxed.pocket_pressures()
    t = boxed.temperature()[inside][kind[inside] == 0].astype(np.float64)
    assert boxed.n_pockets == 1 and p[0] > 101325.0 * 1.05, f"the box's pressure rose ({p})"
    assert p[0] == pytest.approx(101325.0 * np.mean(1.0 / (20.0 + 273.15)) / np.mean(1.0 / (t + 273.15)), rel=0.02),         "to what its air weighs at the temperatures it has now"
    assert boxed.gas_density()[inside][kind[inside] == 0].astype(np.float64).sum() == pytest.approx(start, rel=0.02),         "and the box kept its air"


HOUSE = """
from lite_step import compile_main
from lite_step.models import Project, Wall, Slab, Space, Element, Box, Point, Material

STONE, GLASS = Material(key="Concrete_C25-30"), Material(key="Glass_Monolithic")
T, L, H = 200, 1600, 1600


def wall(name, x0, y0, z0, x1, y1, z1):
    w = Wall(name=name)
    w.add(Box(name="body", start=Point(x=x0, y=y0, z=z0), end=Point(x=x1, y=y1, z=z1), material=STONE))
    return w


def generate_project():
    proj = Project(name="Box")
    floor, lid = Slab(name="floor"), Slab(name="lid")
    floor.add(Box(name="body", start=Point(x=-T, y=-T, z=-T), end=Point(x=L + T, y=L + T, z=0), material=STONE))
    lid.add(Box(name="body", start=Point(x=-T, y=-T, z=H), end=Point(x=L + T, y=L + T, z=H + T), material=STONE))
    pane = Element(name="pane", ifc_class="IfcWindow")
    pane.add(Box(name="glass", start=Point(x=400, y=-103, z=400), end=Point(x=1200, y=-97, z=1200), material=GLASS))
    room = Space(name="room")
    room.add(Box(start=Point(x=0, y=0, z=0), end=Point(x=L, y=L, z=H)))
    proj.add(floor, lid, wall("south_l", -T, -T, 0, 400, 0, H), wall("south_r", 1200, -T, 0, L + T, 0, H),
             wall("south_b", 400, -T, 0, 1200, 0, 400), wall("south_a", 400, -T, 1200, 1200, 0, H),
             wall("north", -T, L, 0, L + T, L + T, H), wall("west", -T, 0, 0, 0, L, H),
             wall("east_l", L, 0, 0, L + T, 600, H), wall("east_r", L, 1000, 0, L + T, L, H), wall("east_a", L, 600, 1200, L + T, 1000, H),
             pane, room)
    return proj


result = generate_project()
"""


@pytest.fixture(scope="module")
def house(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("physics") / "house"
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(HOUSE, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root


def _apply(level, x):
    """``A x`` on one multigrid level, from its face weights, in numpy."""
    wx, wy, wz, op = level
    y = (op + wx[:-1] + wx[1:] + wy[:, :-1] + wy[:, 1:] + wz[:, :, :-1] + wz[:, :, 1:]) * x
    y[1:] -= wx[1:-1] * x[:-1]
    y[:-1] -= wx[1:-1] * x[1:]
    y[:, 1:] -= wy[:, 1:-1] * x[:, :-1]
    y[:, :-1] -= wy[:, 1:-1] * x[:, 1:]
    y[:, :, 1:] -= wz[:, :, 1:-1] * x[:, :, :-1]
    y[:, :, :-1] -= wz[:, :, 1:-1] * x[:, :, 1:]
    return y


@pytest.mark.parametrize("shape, sides_open", [((19, 14, 17), True), ((24, 16, 11), False)])
def test_each_multigrid_level_is_the_finer_one_seen_in_blocks_of_two(shape, sides_open):
    # The V-cycle that preconditions the pressure solve (2026-12-08) is only right if its finest level is the
    # operator the CG solves and each coarser one is that operator on block-constant values, summed per block
    # (Galerkin). Odd sides leave half blocks; scattered solids leave faces partly open.
    from tools.sim import physics_kernels as K
    rng = np.random.default_rng(7)
    kind = (rng.random(shape) < 0.3).astype(np.int8)
    levels = mg_levels(kind == 0, sides_open)
    assert len(levels) >= 2
    x = rng.random(shape).astype(np.float32)
    x[kind != 0] = 0.0
    out = warp.zeros(shape, dtype=float, device="cpu")
    warp.launch(K.laplace, shape, [warp.array(x, dtype=float, device="cpu"),
                                   warp.array(kind, dtype=warp.int8, device="cpu"), int(sides_open), out], device="cpu")
    assert np.abs(_apply(levels[0], x) - out.numpy()).max() < 1e-4
    for fine, coarse in zip(levels, levels[1:]):
        fs, cs = fine[3].shape, coarse[3].shape
        xc = rng.random(cs)
        up = np.repeat(np.repeat(np.repeat(xc, 2, 0), 2, 1), 2, 2)[:fs[0], :fs[1], :fs[2]]
        down = np.pad(_apply(fine, up), [(0, n % 2) for n in fs]).reshape(cs[0], 2, cs[1], 2, cs[2], 2).sum((1, 3, 5))
        assert np.abs(down - _apply(coarse, xc)).max() < 1e-9


def test_the_multigrid_solves_the_pressure_as_the_plain_one_does_in_a_fraction_of_the_iterations():
    # A sealed box in open air (its own closed pocket, a singular block of the operator) and air moving at
    # random: projected with the multigrid and with the diagonal alone the flow left is the same, divergence-free.
    kind, k, rhoc, eps, _inside = _box(40)
    rng = np.random.default_rng(3)
    sims = []
    for mg in (False, True):
        sim = Simulation(Lattice(kind, k, rhoc, eps, np.full(kind.shape, 20.0), 0.1))
        sim.use_mg = mg
        for axis, a in enumerate(sim.vel):
            free = sim.fixed[axis].numpy() == 0
            a.assign((rng.standard_normal(a.shape) * free).astype(np.float32) if not sims else sims[0][1][axis])
        start = [a.numpy().copy() for a in sim.vel]
        sim.project()
        sims.append((sim, start))
    (plain, _), (multi, _) = sims
    b = warp.zeros(plain.shape, dtype=float, device=plain.device)
    u, v, w = multi.vel
    warp.launch(multi.K.divergence, multi.shape, [u, v, w, *multi.open, multi.kind, multi.expand, multi.lat.h, b], device=multi.device)
    assert np.abs(b.numpy()).max() < 0.02 * np.abs(sims[0][1][0]).max(), "the flow left is divergence-free"
    for a, c in zip(plain.vel, multi.vel):
        assert np.abs(a.numpy() - c.numpy()).max() < 0.02
    assert multi.cg_last() * 4 < plain.cg_last(), (multi.cg_last(), plain.cg_last())


def _door_room(gap_rows: int):
    """A room of 10 cm cells read at 2.5 cm (fine 48 x 48 x 48): concrete walls one cell thick, a door 0.4 m wide in
    the +x wall whose leaf, a fine layer in the wall's middle, stops ``gap_rows`` fine rows (2.5 cm each) above the
    floor. Air all round outside. (fine air, coarse kind, open shares)."""
    solid = np.zeros((48, 48, 48), bool)
    solid[8:40, 8:40, 0:4] = True                         # floor
    solid[8:40, 8:40, 32:36] = True                       # roof
    for sl in ((slice(8, 12), slice(8, 40)), (slice(36, 40), slice(8, 40)), (slice(8, 40), slice(8, 12)), (slice(8, 40), slice(36, 40))):
        solid[sl[0], sl[1], 4:32] = True
    solid[36:40, 16:32, 4:28] = False                     # the door opening: y 0.4 m, z 0.6 m
    solid[38, 16:32, 4 + gap_rows:28] = True              # the leaf, one fine layer, a gap under it
    air_c, open_ = open_faces(~solid, 4)
    return ~solid, np.where(air_c, 0, 1).astype(np.int8), open_


def test_a_gap_smaller_than_a_cell_lets_air_under_a_door():
    # 2026-12-08: on 10 cm cells the 5 cm under a door was a whole solid cell, and the room's air never left
    # under it. Read four times finer, the door's bottom row of faces is half open and the rest of the leaf shut.
    _fine, kind, open_ = _door_room(2)
    ox = open_[0]
    bottom = ox[10, 4:8, 1]                               # the faces from the door's wall cells out, the floor row
    assert np.allclose(bottom, 0.5), f"the bottom row is half open ({bottom})"
    assert (kind[9, 4:8, 2:7] == 1).all(), "above the gap the leaf keeps its wall cells solid"
    graph = air_graph(kind == 0, open_, 0.1, np.zeros(3), True, [("room", np.array([3, 3, 1]), np.array([9, 9, 8]))])
    inside = [v for v in graph["volumes"] if not v["outside"]]
    assert len(inside) == 1 and inside[0]["rooms"] == ["room"], graph["volumes"]
    gaps = [p for p in graph["passages"] if inside[0]["id"] in p["between"]]
    assert len(gaps) == 1 and gaps[0]["areaM2"] == pytest.approx(0.4 * 0.05), gaps
    assert gaps[0]["at"][2] == pytest.approx(0.15), "at the floor of the room, a cell up"
    # The same room, its gap shut: one closed pocket. Heated, its gas grows: it leaves only where the gap is.
    left = []
    for rows in (2, 0):
        _fine, kind, open_ = _door_room(rows)
        kind = kind.copy()
        kind[5:7, 5:7, 1:3] = 2                            # a hot block on the floor heats the room's air
        t0 = np.full(kind.shape, 20.0)
        z = np.zeros(kind.shape)
        k = np.where(kind > 0, 1e-9, 0.0)
        sim = Simulation(Lattice(kind, k, np.where(kind > 0, 1e-3, 0.0), np.where(kind == 2, 0.9, 0.0), t0, 0.1, hot_c=400.0, open=open_))
        room = (slice(3, 9), slice(3, 9), slice(1, 8))
        start = float(sim.gas_density()[room][kind[room] == 0].sum())
        for _ in range(20):
            sim.step(0.05)
        left.append(start - float(sim.gas_density()[room][kind[room] == 0].sum()))
        out_u = sim.velocity()[10, 4:8, 1, 0]
        if rows:
            assert (out_u > 0.02).all(), f"and it flows out under the leaf ({out_u})"
        else:
            assert sim.n_pockets == 1 and sim.pocket_pressures()[0] > 101325 + 100, "shut, the room is a pocket whose pressure rises"
    assert left[0] > 0.004 * start, f"gas left under the door ({left[0]:.4f} of {start:.3f} kg/m3 summed; shut {left[1]:.5f})"
    assert abs(left[1]) < 0.0005 * start, f"shut, the room kept its gas ({left[1]:.5f}; with the gap {left[0]:.4f})"


def test_a_field_stored_as_regions_keeps_every_cell_within_its_tolerance():
    # sim-solver 1.15: a grid field as regions, one value per region per frame (the air's temperature at 2.5 °C).
    rng = np.random.default_rng(5)
    frames = [np.full((20, 18, 16), 20.0) for _ in range(4)]
    for f, a in enumerate(frames):
        a[5:9, 5:9, 2:10] += 40.0 * (f + 1) + rng.random((4, 4, 8)) * 30.0    # a plume, hotter each frame
        a[12:, :, :] += 0.3 * f                                                 # air that barely changes
    known = np.ones(frames[0].shape, bool)
    known[0:3, 0:3, :] = False                                                  # a solid
    for a in frames:
        a[~known] = np.nan
    lo = np.fmin.reduce(frames)
    hi = np.fmax.reduce(frames)
    regions, count = partition_regions(lo, hi, known, 5.0)
    assert (regions[~known] == 4294967295).all() and (regions[known] < count).all()
    assert len(np.unique(regions[known])) == count, "numbered 0 to R - 1, each used"
    assert count < known.sum() / 20, f"the flat air is a few regions ({count} for {known.sum()} cells)"
    for a in frames:
        vals = region_values(a, regions, count)
        assert np.abs(vals[regions[known]] - a[known]).max() <= 2.5 + 1e-4, "every cell within 2.5 of its region"


def test_a_fire_in_a_small_house_through_the_runner(house, tmp_path, runs):
    inputs = {"fire_kw": 150, "fire_at": [0.6, 1.0, 0.0], "fire_size_m": 0.4, "duration_s": 10, "frame_s": 5, "dt_s": 0.1,
              "cell_m": 0.2, "margin_m": 0.4, "above_m": 0.6}
    s = runner.run_scenario(scenario(tmp_path, "fire", inputs, solver="ginnung.physics"), ifc=house / "model" / "output.ifc", project=house)
    folder = Path(s["folder"])
    check_result(folder)
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert [i["id"] for i in record["items"]] == ["air_t", "air_v", "solids", "smoke", "hrr", "events"]
    assert record["time"]["frames"] == 3
    grid = record["grid"]
    cell = grid["cellM"]
    # sim-solver 1.15: air_t is stored as regions (one value per region per frame)
    regions = np.load(folder / "air_t" / "regions.npy")
    def whole(f):
        vals = np.load(folder / "air_t" / f"{f:05d}.npy")
        return np.where(regions == 4294967295, np.nan, vals[np.minimum(regions, len(vals) - 1)])
    first, last = whole(0), whole(2)
    v = np.load(folder / "air_v" / "00002.npy")
    i, j = (int((p - grid["origin"][a]) / cell) for a, p in ((0, 0.6), (1, 1.0)))
    k = int((1.0 - grid["origin"][2]) / cell)
    assert np.nanmax(first) == pytest.approx(20.0, abs=0.01)
    assert last[i, j, k] > 60, f"the air a metre above the fire is hot ({last[i, j, k]:.0f} °C)"
    assert v[i, j, k, 2] > 0.3, "and rises"
    hrr = json.loads((folder / "hrr.json").read_text(encoding="utf-8"))["series"][0]
    assert hrr["quantity"] == "heat_flow" and hrr["unit"] == "W" and len(hrr["v"]) == 3
    assert hrr["v"][1] > 0.5 * 150e3, "the fire burns"
    texts = " ".join(e["text"] for e in s["events"])
    assert "glass:window:pane (6 mm)" in texts, "the pane is named as thinner than a cell, at its own thickness"
    assert np.nanmax(np.load(folder / "smoke" / "00002.npy")) > 0.1, "there is smoke"


def test_a_sliver_of_air_beside_a_surface_joins_the_volume_it_opens_into():
    # a room of 6x6x6 cells; beyond x=6 a sliver of one cell (6,0,0) that the room reaches only through a face
    # open in part, and a pocket of 3x3x3 cells behind a neck open in part: the sliver joins the room, the
    # pocket stays a volume with its passage
    air = np.zeros((10, 6, 6), bool)
    air[:6] = True
    air[6, 0, 0] = True
    air[6:9, 2:5, 2:5] = True
    open_ = []
    for axis in range(3):
        o = np.zeros(air.shape)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[axis], hi[axis] = slice(0, -1), slice(1, None)
        o[tuple(hi)] = air[tuple(lo)] & air[tuple(hi)]
        open_.append(o)
    open_[0][6] = 0.0
    open_[0][6, 0, 0] = 0.4
    open_[0][6, 3, 3] = 0.3
    g = air_graph(air, tuple(open_), 0.1, np.zeros(3), False)
    assert sorted(v["cells"] for v in g["volumes"]) == [27, 217]
    assert len(g["passages"]) == 1
    assert g["passages"][0]["areaM2"] == pytest.approx(0.003)


def test_a_fire_burns_only_between_when_it_is_lit_and_put_out_and_grows_from_when_it_is_lit():
    from tools.sim.physics import Fire
    fire = Fire((0, 0, 0), (1, 1, 1), kw=500, growth_s=10, start_s=5, end_s=95)
    assert fire.wanted_w(4.9) == 0
    assert fire.wanted_w(10) == pytest.approx(1000.0 * 0.25 * 1000)      # 5 s after lighting: 250 kW
    assert fire.wanted_w(60) == pytest.approx(500_000)
    assert fire.wanted_w(95.1) == 0
    assert Fire((0, 0, 0), (1, 1, 1), kw=500).wanted_w(1000) == pytest.approx(500_000)
