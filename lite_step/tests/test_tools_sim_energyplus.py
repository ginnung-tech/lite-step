"""The ``energyplus.heat-year`` adapter (contract ``sim-solver`` 1.10): the built-in heat-year scenario,
solved by EnergyPlus (its own licence, BSD-3-Clause with a clause on its name), run as a program of
its own.

The adapter writes the rooms, the surfaces and the weather of the thermal export as an epJSON
document, runs EnergyPlus on it, and reads the hours back from its SQLite output into the same items
``ginnung.heat-year`` writes. The two do not agree to the watt, and are not meant to: EnergyPlus
counts each surface's inside film by convection and long-wave radiation, where ginnung.heat-year
takes the combined resistances of EN ISO 6946; it puts the sun on walls and roofs too. Measured on
the steady box below, and said in tools/README.md for a villa and a cabin.

Without EnergyPlus on this computer the live tests skip, saying so; the rest checks the document the
adapter writes and how it reads EnergyPlus' output.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sqlite3
from pathlib import Path

import pytest

from lite_step.tests.test_tools_sim import (  # noqa: F401  (fixtures)
    REPO,
    U_FLOOR_ON_GROUND,
    U_ROOF,
    U_WALL,
    _epw,
    heat_box,
    run_year,
    runs,
    scenario,
)
from lite_step.tests.test_tools_sim_envs import needs_uv
from tools.sim import envs, runner
from tools.sim.records import check_solver

ADAPTER = REPO / "tools" / "sim" / "adapters" / "energyplus.heat-year"
NAMED = "energyplus.heat-year 0.1.0"
BY_HAND = 50 * U_WALL * 32 + 24 * U_ROOF * 32 + 24 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 60 * 32


def _energyplus() -> str:
    """Why the live tests cannot run here, or "" when EnergyPlus is found as the runner finds it."""
    entry = json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8"))["requires"][0]
    try:
        envs.find_program(entry, 0)
    except Exception as e:  # noqa: BLE001  (the reason is the skip's text)
        return f"EnergyPlus is not found (on PATH, or LITE_STEP_PROGRAM_ENERGYPLUS): {e}"
    return ""


needs_energyplus = pytest.mark.skipif(bool(_energyplus()), reason=_energyplus() or "EnergyPlus found")


def _solve():
    spec = importlib.util.spec_from_file_location("energyplus_heat_year_solve", ADAPTER / "solve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inputs(**given) -> dict:
    schema = json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8"))["inputs"]["properties"]
    return {**{k: v.get("default") for k, v in schema.items()}, **given}


def _surface(ref: str, kind: str, to: str, u, area: float, azimuth=None, tilt=90.0, **more) -> dict:
    return {"ref": ref, "globalId": ref, "kind": kind, "to": to, "toZone": more.pop("toZone", None), "uWPerM2K": u,
            "areaM2": area, "azimuthDeg": azimuth, "tiltDeg": tilt, "capacityJPerM2K": more.pop("store", 200000.0),
            "gValue": more.pop("g", None), "glazedShare": more.pop("glazed", None), "shade": more.pop("shade", None), **more}


def _two_rooms() -> list:
    """Two rooms side by side, 4 x 3 x 2.5 m each, through one wall: west has a south window."""
    def box(x0):
        return {"min": [x0, 0.0, 0.0], "max": [x0 + 4.0, 3.0, 2.5]}
    west = {"ref": "space:west", "globalId": "west", "floorM": 0.0, "heightM": 2.5, "areaM2": 12.0, "volumeM3": 30.0, "boxM": box(0.0),
            "surfaces": [_surface("wall:south-w", "wall", "outside", 0.5, 10.0, 180.0),
                         _surface("window:w", "window", "outside", 1.2, 2.0, 180.0, g=0.6, glazed=0.7),
                         _surface("slab:roof", "roof", "outside", 0.2, 12.0, None, 0.0, store=None),
                         _surface("slab:floor", "floor", "ground", 0.3, 12.0, None, 180.0),
                         _surface("wall:between", "wall", "zone", 1.0, 7.5, 90.0, toZone="space:east")]}
    east = {"ref": "space:east", "globalId": "east", "floorM": 0.0, "heightM": 2.5, "areaM2": 12.0, "volumeM3": 30.0, "boxM": box(4.0),
            "surfaces": [_surface("wall:south-e", "wall", "outside", 0.5, 10.0, 180.0),
                         _surface("window:e", "window", "outside", 1.4, 1.0, 0.0),
                         _surface("wall:between", "wall", "zone", 1.0, 7.5, 270.0, toZone="space:west")]}
    return [west, east]


def _build(tmp_path, zones, inputs=None, **kw):
    solve = _solve()
    weather = {"latitude": 55.7, "longitude": 12.6, "zone": 1.0}
    unheated = kw.get("no_heater", [])
    return solve, solve.build(zones, inputs or _inputs(), unheated, {}, kw.get("cooled", []), weather, tmp_path, "26.2.0")


def _area(vertices) -> float:
    """The area of a flat polygon given by its corners (Newell's method)."""
    p = [(v["vertex_x_coordinate"], v["vertex_y_coordinate"], v["vertex_z_coordinate"]) for v in vertices]
    n = [0.0, 0.0, 0.0]
    for a, b in zip(p, p[1:] + p[:1]):
        n[0] += (a[1] - b[1]) * (a[2] + b[2])
        n[1] += (a[2] - b[2]) * (a[0] + b[0])
        n[2] += (a[0] - b[0]) * (a[1] + b[1])
    return math.sqrt(sum(c * c for c in n)) / 2.0


def test_the_energyplus_adapter_takes_the_scenarios_of_the_built_in_heat_year_solver():
    ours = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.heat-year" / "solver.json").read_text(encoding="utf-8"))
    theirs = check_solver(json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8")))
    assert theirs["inputs"] == ours["inputs"], "one scenario file serves both: no field renamed or re-typed"
    assert theirs["outputs"] == ours["outputs"] and theirs["needs"] == ours["needs"]
    assert theirs["run"]["env"] == "uv" and theirs["source"] == "project" and theirs["level"] == "experimental"
    assert theirs["requires"][0]["program"] == "energyplus" and "{program:energyplus}" in theirs["run"]["argv"]
    assert "BSD" in theirs["licence"] and "commercially" in theirs["licence"], "the licence is said as it is"
    assert "energyplus.heat-year" in [a.id for a in runner.adapters()]


def test_each_opaque_surface_is_one_layer_with_its_u_value_and_its_heat_store(tmp_path):
    """Checked by hand: the south wall's U 0.5 between the inside film of 0.13 and the outside film of
    0.04 leaves a layer of 1.83 m2K/W; its 200,000 J/m2K stores in 0.1 m at 2,000 kg/m3 and 1,000 J/kgK.
    EnergyPlus adds its own films, so the U it counts is not exactly 0.5: that is the measured difference."""
    _solve, (doc, _names, said) = _build(tmp_path, _two_rooms())
    walls = {k: v for k, v in doc["Construction"].items() if k.startswith("U0.5 ")}
    (key,) = walls
    layer = doc["Material"][key]
    assert layer["thickness"] == pytest.approx(0.1) and layer["density"] == pytest.approx(2000.0) and layer["specific_heat"] == 1000.0
    assert layer["thickness"] / layer["conductivity"] == pytest.approx(1 / 0.5 - 0.13 - 0.04)
    roof = next(v for k, v in doc["Material"].items() if k.startswith("U0.2 "))
    assert roof["thickness"] / roof["conductivity"] == pytest.approx(1 / 0.2 - 0.10 - 0.04)
    assert said["noStore"] == {"slab:roof"}, "a surface with no heat store given is given a medium one, by name"
    ground = next(s for s in doc["BuildingSurface:Detailed"].values() if s["outside_boundary_condition"] == "Ground")
    assert doc["Material"][ground["construction_name"]]["thickness"] / doc["Material"][ground["construction_name"]]["conductivity"] \
        == pytest.approx(1 / 0.3 - 0.17), "no outside film on the ground"
    assert doc["Site:GroundTemperature:BuildingSurface"]["Site:GroundTemperature:BuildingSurface 1"]["july_ground_temperature"] == 10.0


def test_a_window_sits_in_its_rooms_wall_facing_its_way_and_lets_in_its_glazed_share_of_g(tmp_path):
    """The south window (2 m2, g 0.6, 70 % glass) is set in the south wall, which grows by its area so
    the wall's own area stays 10 m2. The north window of the east room has no wall facing north: it
    gets a sliver of wall of its own, said by name, and the scenario's g and frame share."""
    _solve, (doc, _names, said) = _build(tmp_path, _two_rooms())
    windows = doc["FenestrationSurface:Detailed"]
    assert len(windows) == 2
    by_glazing = {w["construction_name"]: w for w in windows.values()}
    south = by_glazing["Glazing U1.2 SHGC0.42"]
    assert doc["WindowMaterial:SimpleGlazingSystem"]["Glazing U1.2 SHGC0.42"]["solar_heat_gain_coefficient"] == pytest.approx(0.42)
    host = doc["BuildingSurface:Detailed"][south["building_surface_name"]]
    assert host["zone_name"] == "Z1" and host["outside_boundary_condition"] == "Outdoors"
    assert _area(host["vertices"]) == pytest.approx(12.0), "10 m2 of wall and the 2 m2 window in it"
    north = by_glazing[f"Glazing U1.4 SHGC{0.75 * 0.5:g}"]
    assert said["sliver"] == {"window:e"} and said["noG"] == {"window:e"} and said["noShare"] == {"window:e"}
    assert _area(doc["BuildingSurface:Detailed"][north["building_surface_name"]]["vertices"]) == pytest.approx(1.01)


def test_a_wall_between_two_rooms_of_the_run_is_written_once(tmp_path):
    """EnergyPlus makes the other room's side of a wall between zones itself: written from both
    rooms, the wall would count twice. With one room the other side is held at the room's own
    temperature (adiabatic), which is what heat-year counts for a neighbour heated alike."""
    _solve, (doc, _names, _said) = _build(tmp_path, _two_rooms())
    between = [s for s in doc["BuildingSurface:Detailed"].values() if s["outside_boundary_condition"] == "Zone"]
    assert len(between) == 1 and between[0]["zone_name"] == "Z1" and between[0]["outside_boundary_condition_object"] == "Z2"
    inside = doc["Material"][between[0]["construction_name"]]
    assert inside["thickness"] / inside["conductivity"] == pytest.approx(1 / 1.0 - 0.13 - 0.13), "a film on each side, no outside film"
    _solve, (alone, _names, _said) = _build(tmp_path, _two_rooms()[:1])
    assert [s["outside_boundary_condition"] for s in alone["BuildingSurface:Detailed"].values()].count("Adiabatic") == 1


def test_every_heated_room_has_an_ideal_heater_held_at_its_temperature_and_a_cooler_only_where_asked(tmp_path):
    _solve, (doc, names, _said) = _build(tmp_path, _two_rooms(), _inputs(cooling_c=26), cooled=["space:west"])
    assert names["heat"] == {"Z1": "Z1 Ideal", "Z2": "Z2 Ideal"} and names["cool"] == {"Z1": "Z1 Ideal"}
    assert set(doc["ThermostatSetpoint:DualSetpoint"]) == {"Z1 Setpoints"} and set(doc["ThermostatSetpoint:SingleHeating"]) == {"Z2 Setpoint"}
    assert doc["Schedule:Constant"]["Heat 20"]["hourly_value"] == 20 and doc["Schedule:Constant"]["Cool 26"]["hourly_value"] == 26
    for name in ("Z1", "Z2"):
        connections = doc["ZoneHVAC:EquipmentConnections"][f"{name} Connections"]
        assert connections["zone_return_air_node_or_nodelist_name"] == f"{name} Return", "EnergyPlus refuses a zone with no return node"
    assert doc["ZoneInfiltration:DesignFlowRate"]["Z1 Air"]["air_changes_per_hour"] == 0.5
    variables = {v["variable_name"] for v in doc["Output:Variable"].values()}
    assert "Zone Ideal Loads Zone Sensible Cooling Rate" in variables and "Zone Mean Air Temperature" in variables


def test_a_cooler_is_let_blow_air_colder_than_the_room_it_cools(tmp_path):
    """EnergyPlus refuses an ideal cooler whose coldest air is warmer than its setpoint: at 10 °C the
    cooler may blow 5 °C, at 26 °C the usual 13 °C."""
    for cooling, coldest in ((26, 13.0), (10, 5.0)):
        _solve, (doc, _names, _said) = _build(tmp_path, _two_rooms(), _inputs(inside_c=5, cooling_c=cooling), cooled=["space:west"])
        ideal = doc["ZoneHVAC:IdealLoadsAirSystem"]
        assert ideal["Z1 Ideal"]["minimum_cooling_supply_air_temperature"] == coldest
        assert ideal["Z2 Ideal"]["minimum_cooling_supply_air_temperature"] == 13.0, "an uncooled room's cooler never runs"


def test_a_wall_between_two_rooms_with_no_u_value_is_said_to_be_left_out(tmp_path):
    zones = _two_rooms()
    for z in zones:
        next(s for s in z["surfaces"] if s["ref"] == "wall:between")["uWPerM2K"] = None
    _solve, (doc, _names, said) = _build(tmp_path, zones)
    assert sorted(s["ref"] for _z, s in said["missing"]) == ["wall:between", "wall:between"]
    assert not [s for s in doc["BuildingSurface:Detailed"].values() if s["outside_boundary_condition"] == "Zone"]


def test_a_weather_file_with_an_hour_not_measured_is_refused_by_its_line(tmp_path):
    """EPW writes 99.9 for a temperature and 9999 for radiation that was not measured: published as
    weather, they would read as 99.9 °C. heat-year refuses them, and so does the adapter."""
    solve = _solve()
    path = _epw(tmp_path / "w.epw")
    assert solve.read_epw(path)["outside"][0] == -12.0
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = lines[8 + 100].split(",")
    cells[6] = "99.9"
    lines[8 + 100] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        solve.read_epw(path)
    assert "line 109 has no dry-bulb temperature (99.9)" in str(refused.value.code)


def test_rooms_with_nothing_counted_are_refused_by_name(tmp_path):
    zones = _two_rooms()
    for z in zones:
        for s in z["surfaces"]:
            s["uWPerM2K"] = None
    with pytest.raises(SystemExit) as refused:
        _build(tmp_path, zones)
    assert "nothing that bounds the rooms has a U-value" in str(refused.value.code)


def _sql(path: Path, hours: dict, warmup: int = 24) -> Path:
    """An EnergyPlus SQLite output holding the tables the adapter reads: a warm-up day, then the year."""
    db = sqlite3.connect(str(path))
    db.executescript("CREATE TABLE Time (TimeIndex INTEGER, WarmupFlag INTEGER);"
                     "CREATE TABLE ReportDataDictionary (ReportDataDictionaryIndex INTEGER, Name TEXT, KeyValue TEXT, ReportingFrequency TEXT);"
                     "CREATE TABLE ReportData (TimeIndex INTEGER, ReportDataDictionaryIndex INTEGER, Value REAL);")
    for t in range(warmup + 8760):
        db.execute("INSERT INTO Time VALUES (?, ?)", (t, 1 if t < warmup else 0))
    for d, ((name, key), values) in enumerate(hours.items()):
        db.execute("INSERT INTO ReportDataDictionary VALUES (?, ?, ?, 'Hourly')", (d, name, key))
        for t in range(warmup + len(values)):
            db.execute("INSERT INTO ReportData VALUES (?, ?, ?)", (t, d, -999.0 if t < warmup else values[t - warmup]))
    db.commit()
    db.close()
    return path


def test_the_hours_are_read_from_energyplus_output_without_its_warm_up_days(tmp_path):
    solve = _solve()
    year = [float(h % 24) for h in range(8760)]
    sql = _sql(tmp_path / "out.sql", {("Zone Mean Air Temperature", "Z1"): year, ("Zone Mean Air Temperature", "Z2"): year[::-1]})
    got = solve.read_hours(sql, "Zone Mean Air Temperature", {0: "z1", 1: "Z2"})
    assert got[0] == year and got[1] == year[::-1], "the key read as EnergyPlus writes it, in capitals or not"
    assert -999.0 not in got[0], "the warm-up days are not the year"
    short = _sql(tmp_path / "short.sql", {("Zone Mean Air Temperature", "Z1"): year[:100]})
    with pytest.raises(SystemExit) as refused:
        solve.read_hours(short, "Zone Mean Air Temperature", {0: "Z1"})
    assert "100 hours" in str(refused.value.code) and "8760" in str(refused.value.code)


EPW_HEADER = ("DESIGN CONDITIONS,0", "TYPICAL/EXTREME PERIODS,0", "GROUND TEMPERATURES,0", "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0",
              "COMMENTS 1,made by the test", "COMMENTS 2,", "DATA PERIODS,1,1,Data,Friday, 1/ 1,12/31")


def _energyplus_epw(path: Path) -> Path:
    """``_epw``'s file as EnergyPlus reads it: its seven header lines named, the dew point under the air
    (-12 °C air holds no 0 °C dew point), and the sky's infrared 9999, 'not measured', for EnergyPlus to
    derive from the air: a 0 W/m2 sky would be colder than space."""
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = []
    for line in lines[8:]:
        f = line.split(",")
        f[7], f[12] = f"{float(f[6]) - 3:.1f}", "9999"
        rows.append(",".join(f))
    path.write_text("\n".join([lines[0], *EPW_HEADER, *rows]) + "\n", encoding="utf-8")
    return path


#: The surface films of EN ISO 6946 as convection coefficients (W/m2K): inside by the way heat flows, outside 1 / 0.04.
ISO_FILMS = {"Wall": 1 / 0.13, "Roof": 1 / 0.10, "Ceiling": 1 / 0.10, "Floor": 1 / 0.17}


@needs_uv
@needs_energyplus
def test_energyplus_heats_the_steady_box_as_the_hand_calculation_once_its_films_are_the_standards(heat_box, tmp_path):
    """The box of ``test_a_closed_box_loses_what_the_hand_calculation_says`` (10,341.2 W at -12 °C by
    EN ISO 6946), at -12 °C every hour of the year with no sun.

    As the scenario runs it, EnergyPlus needs 5,651 W (EnergyPlus 26.2): 45 % less. Its ideal heater
    warms the air alone, and air reaches a wall by convection, about 2.5 W/m2K, where the standard's
    inside film of 0.13 m2K/W (7.7 W/m2K) counts radiation from warmer surfaces too; on 200 mm of
    concrete (U 3.7) the film is half the wall's resistance. Given the standard's films as fixed
    convection coefficients and no long-wave exchange, the same document needs 10,377 W: 0.3 % over
    the hand value, which takes air at 0.34 Wh/m3K where EnergyPlus weighs the -12 °C air. So the
    rooms, the surfaces, their U-values, the ground and the air are exported as the hand counts them,
    and the difference is EnergyPlus' physics, not the adapter."""
    _energyplus_epw(_epw(tmp_path / "inputs" / "weather.epw"))
    s = runner.run_scenario(scenario(tmp_path, "steady", {"weather": "inputs/weather.epw"}, solver="energyplus.heat-year"),
                            ifc=heat_box / "model" / "output.ifc", project=_added(heat_box))
    assert s["solver"] == NAMED
    folder = Path(s["folder"])
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert [(i["id"], i.get("on")) for i in record["items"]] == [("air", "space"), ("heating", "space"), ("weather", None), ("events", None)]
    from tools.sim.records import read_npy
    power, air = read_npy(folder / "heating" / "frames.npy"), read_npy(folder / "air" / "frames.npy")
    assert power.shape == (8760, 1) and float(air.min()) == pytest.approx(20.0, abs=0.05)
    steady = float(power[24:].mean())
    assert float(power[24:].max() - power[24:].min()) < 0.01 * steady, "steady weather, steady need"
    assert 0.45 * BY_HAND < steady < 0.65 * BY_HAND, f"{steady:.0f} W against {BY_HAND:.0f} W by hand"
    assert any(e["kind"] == "total" for e in s["events"]), "the year's total is said, as heat-year says it"

    solve, run = _solve(), folder.parent
    inputs = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))["inputs"]
    weather_path = run / "in" / "files" / "weather.epw"
    zones = json.loads((run / "in" / "model" / "thermal.json").read_text(encoding="utf-8"))["zones"]
    doc, names, _said = solve.build(zones, inputs, [], {}, [], solve.read_epw(weather_path), tmp_path, "26.2.0")
    doc["SurfaceProperty:ConvectionCoefficients"] = {
        f"{name} Films": {"surface_name": name, "convection_coefficient_1_location": "Inside", "convection_coefficient_1_type": "Value",
                          "convection_coefficient_1": ISO_FILMS[surface["surface_type"]],
                          **({"convection_coefficient_2_location": "Outside", "convection_coefficient_2_type": "Value",
                              "convection_coefficient_2": 1 / 0.04} if surface["outside_boundary_condition"] == "Outdoors" else {})}
        for name, surface in doc["BuildingSurface:Detailed"].items()}
    for kind in ("Material", "Material:NoMass"):
        for material in doc.get(kind, {}).values():
            material["thermal_absorptance"] = 1e-5
    program = envs.find_program(json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8"))["requires"][0], 0)["path"]
    sql = solve.run_energyplus(program, doc, weather_path, tmp_path)
    films = solve.read_hours(sql, "Zone Ideal Loads Zone Sensible Heating Rate", {0: names["heat"]["Z1"]})[0][24:]
    assert sum(films) / len(films) == pytest.approx(BY_HAND, rel=0.01), f"{sum(films) / len(films):.0f} W"


def _added(project: Path) -> Path:
    if not (project / "simulations" / "solvers" / "energyplus.heat-year").is_dir():
        runner.add_adapter("energyplus.heat-year", project)
    return project
