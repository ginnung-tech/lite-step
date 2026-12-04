"""Heat over a year, solved by EnergyPlus (https://energyplus.net). EnergyPlus is free to use, also
commercially and in a cloud service, under its own BSD-style licence (BSD-3-Clause and a fourth clause:
a copy passed on unchanged is called "EnergyPlus version X", and the name may not be used to promote a
product). The person installs it; nothing of it is shipped with Ginnung.

An adapter: it reads what the runner put in ``in/`` (the scenario of ``ginnung.heat-year``, the rooms and
what bounds them as ``thermal.json``, the weather file), writes them as an EnergyPlus input (epJSON),
runs EnergyPlus in a folder of its own under the system's temporary folder, reads its SQLite output
and writes the result to ``out/`` in the same items as the built-in ``ginnung.heat-year``, so the same
scenario plays the same way from either.

How the rooms become EnergyPlus' zones (each step is also said in the result's events):

- every room is a zone with the room's floor area and volume;
- every surface of the export that has a U-value is a rectangle of its area, facing its way (azimuth
  and tilt), but not in its place: ``thermal.json`` says how large a surface is and which way it looks,
  not where its corners are. So EnergyPlus casts no shade of its own (``MinimalShadowing``); the shade
  the export found on a window is given to it hour by hour as the share of the window the direct sun
  reaches (``ShadowCalculation`` ``Scheduled``);
- a wall, floor or roof is one layer whose resistance is the U-value less the surface resistances of
  EN ISO 6946 that the U-value was made with, and that stores what the export says it stores
  (``capacityJPerM2K``, or 110 kJ/m2K where it says nothing). EnergyPlus adds its own surface heat
  transfer (convection and long-wave exchange) on both sides;
- a window, or a door with glass, is EnergyPlus' simple glazing with the window's U-value and a solar
  heat gain coefficient of the glass' share of the window times its g-value, set in a wall of the same
  room that faces the same way (or in a sliver of wall of its own when the room has none);
- a surface to another room of the run sees that room's air (``Zone``); one to a room outside the run,
  or to a space the export calls ``unheated``, passes no heat (``Adiabatic``); a floor on the ground sees
  ``ground_c`` all year;
- the air changes ``air_changes_per_h`` times an hour with outside air; people and equipment give
  ``gains_w_per_m2`` to the air of every heated room;
- an ideal heater (EnergyPlus' ideal loads air system) holds each heated room at ``inside_c`` (or its own
  ``room_c``) and, with ``cooling_c``, an ideal cooler holds each cooled room at ``cooling_c``.

It is started with the run folder as its working directory, and that is all it is given.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

HOURS = 8760
HOUR_S = 3600.0
#: EN ISO 6946 surface resistances (m2K/W) the export's U-values were made with, as in tools/sim/heat.py
RSI = {"wall": 0.13, "window": 0.13, "door": 0.13, "roof": 0.10, "floor": 0.17}
RSE = 0.04
FAR_KIND = {"roof": "floor", "floor": "roof"}
#: A construction that does not say what it stores is taken as this (J/m2K; "medium", ISO 52016-1), as ginnung.heat-year does.
MEDIUM_J_M2K = 110_000.0
#: The one layer of a wall is as thick as a layer of this heat capacity per volume holding what the wall
#: stores (J/m3K, about concrete's), between 10 mm and 500 mm: what EnergyPlus' transfer functions take well.
LAYER_J_M3K = 2.0e6
LAYER_M = (0.01, 0.5)
#: A layer with less resistance than this is a layer with no mass (EnergyPlus' transfer functions do
#: not take a thin store that conducts this well); its store is not counted.
MASSLESS_BELOW_M2K_W = 0.02
LEAST_M2K_W = 0.001
#: EnergyPlus' simple glazing takes a U-value up to this (W/m2K).
MOST_GLAZING_U = 7.0
#: Two directions count as one for a window in a wall within this many degrees.
SAME_WAY_DEG = 15.0
#: A window that has no wall of its room facing its way is set in a wall of its own this much larger.
SLIVER_M2 = 0.01
TOO_WARM_C = 26.0
NAMED = 12
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
DRY_BULB, GLOBAL_H = 6, 13
SHADE_COLUMNS, SHADE_BANDS = 36, 9
_DOTTED = re.compile(r"\d+(?:\.\d+)+")
TIMESTEPS_PER_HOUR = 4


def refuse(path: str, reason: str) -> None:
    sys.exit(f"{path}: {reason}")


def write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def npy_f4(rows: list[list[float]]) -> bytes:
    """A ``.npy`` 1.0 file of ``<f4``, shape (len(rows), len(rows[0])), C order: the format the contract
    writes out byte by byte, so no package is needed for it."""
    shape = (len(rows), len(rows[0]) if rows else 0)
    header = "{'descr': '<f4', 'fortran_order': False, 'shape': (%d, %d), }" % shape
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * (pad % 64) + "\n"
    body = struct.pack(f"<{shape[0] * shape[1]}f", *(v for row in rows for v in row))
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("latin1") + body


# ------------------------------------------------------------------------------------- the scenario

def named_zones(zones: list[dict], wanted: list, at: str) -> list[str]:
    refs: list[str] = []
    for i, ref in enumerate(wanted):
        found = next((z["ref"] for z in zones if ref in (z["ref"], z["globalId"])), None)
        if found is None:
            refuse(f"{at}[{i}]", f"the model has no room '{ref}'; its rooms are: {', '.join(z['ref'] for z in zones[:20])}")
        if found not in refs:
            refs.append(found)
    return refs


def room_temperatures(zones: list[dict], inputs: dict, unheated: list[str]) -> dict:
    kept: dict = {}
    for i, said in enumerate(inputs.get("room_c") or []):
        at = f"inputs.room_c[{i}].room"
        ref = next((z["ref"] for z in zones if said["room"] in (z["ref"], z["globalId"])), None)
        if ref is None:
            refuse(at, f"the model has no room '{said['room']}'; its rooms are: {', '.join(z['ref'] for z in zones[:20])}")
        if ref in kept:
            refuse(at, f"{ref} is given a temperature twice")
        if ref in unheated:
            refuse(at, f"{ref} is named as unheated: a room with no heater is not kept at a temperature")
        kept[ref] = float(said["c"])
    return kept


def cooled_rooms(all_zones: list[dict], zones: list[dict], inputs: dict, no_heater: list[str], kept: dict) -> list[str]:
    """The heated rooms of the run that a cooler holds, refused as ginnung.heat-year refuses them."""
    uncooled = named_zones(all_zones, list(inputs.get("uncooled", [])), "inputs.uncooled")
    cooling_c = inputs.get("cooling_c")
    if cooling_c is None:
        if uncooled:
            refuse("inputs.uncooled", "names rooms with no cooler, but cooling_c is not given: nothing cools")
        return []
    cooling_c = float(cooling_c)
    cooled = [z["ref"] for z in zones if z["ref"] not in no_heater and z["ref"] not in uncooled]
    if not cooled:
        refuse("inputs.uncooled", "every heated room of the run is named as uncooled: there is nothing to cool")
    for i, said in enumerate(inputs.get("room_c") or []):
        ref = next(z["ref"] for z in all_zones if said["room"] in (z["ref"], z["globalId"]))
        if ref in cooled and float(said["c"]) > cooling_c:
            refuse(f"inputs.room_c[{i}].c", f"{ref} is kept at {float(said['c']):g} °C, warmer than cooling_c {cooling_c:g} °C: "
                                            "its heater and its cooler would work against each other")
    if cooling_c < float(inputs["inside_c"]) and any(ref not in kept for ref in cooled):
        refuse("inputs.cooling_c", f"{cooling_c:g} °C is below inside_c {float(inputs['inside_c']):g} °C: the heater and the cooler would work "
                                   "against each other")
    return cooled


# -------------------------------------------------------------------------------------- the weather

def read_epw(path: Path) -> dict:
    """What the result says of the weather: where, and per hour the air's temperature and the sun on the
    ground. EnergyPlus reads the file itself; one it cannot read is refused by it."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        refuse("inputs.weather", f"cannot be read ({exc})")
    head = lines[0].split(",") if lines else []
    if len(head) < 10 or head[0].strip().upper() != "LOCATION":
        refuse("inputs.weather", "is not an EnergyPlus weather file: its first line is not LOCATION")
    rows = [line.split(",") for line in lines[8:] if line.strip()]
    if len(rows) != HOURS:
        refuse("inputs.weather", f"holds {len(rows)} hours; a year of {HOURS} is needed (a leap year's file is not read)")
    try:
        outside = [float(r[DRY_BULB]) for r in rows]
        sun = [float(r[GLOBAL_H]) for r in rows]
        latitude, longitude, zone = float(head[6]), float(head[7]), float(head[8])
        year = int(rows[0][0])
    except (ValueError, IndexError):
        refuse("inputs.weather", "a row does not hold a year, a dry-bulb temperature and the global radiation as numbers")
    # EPW writes 99.9 and 9999 for a value that was not measured: refused as heat-year refuses it, not published as weather.
    for h, (temperature, radiation) in enumerate(zip(outside, sun)):
        if not -90 < temperature < 70:
            refuse("inputs.weather", f"line {h + 9} has no dry-bulb temperature ({rows[h][DRY_BULB]})")
        if not 0 <= radiation < 9000:
            refuse("inputs.weather", f"line {h + 9} has no global radiation ({rows[h][GLOBAL_H]})")
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    return {"city": head[1].strip() or "a place with no name", "latitude": latitude, "longitude": longitude, "zone": zone,
            "year": year if 1 <= year <= 9999 and not leap else 2001, "outside": outside, "global": sun}


def sun_bins(latitude: float, longitude: float, zone: float) -> list[int]:
    """Which bin of the export's ``shade`` the sun stands in at the middle of every hour (-1 under the
    horizon): the same sun and the same bins as ginnung.heat-year (tools/sim/heat_year.py)."""
    lat = math.radians(latitude)
    bins = []
    for h in range(HOURS):
        day, clock = h // 24 + 1, h % 24 + 0.5
        b = 2 * math.pi * (day - 81) / 364.0
        equation_min = 9.87 * math.sin(2 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)
        declination = math.radians(23.45) * math.sin(2 * math.pi * (284 + day) / 365.0)
        angle = math.radians(15.0 * (clock + (4.0 * (longitude - 15.0 * zone) + equation_min) / 60.0 - 12.0))
        east = -math.cos(declination) * math.sin(angle)
        north = math.cos(lat) * math.sin(declination) - math.sin(lat) * math.cos(declination) * math.cos(angle)
        up = math.sin(lat) * math.sin(declination) + math.cos(lat) * math.cos(declination) * math.cos(angle)
        if up <= 0:
            bins.append(-1)
            continue
        altitude = math.degrees(math.asin(max(-1.0, min(1.0, up))))
        azimuth = math.degrees(math.atan2(east, north)) % 360.0
        bins.append(min(int(altitude // 10.0), SHADE_BANDS - 1) * SHADE_COLUMNS + int(azimuth // 10.0) % SHADE_COLUMNS)
    return bins


# -------------------------------------------------------------------------------- the geometry

def normal_of(azimuth_deg, tilt_deg: float) -> tuple:
    tilt, turn = math.radians(tilt_deg), math.radians(azimuth_deg or 0.0)
    return (math.sin(turn) * math.sin(tilt), math.cos(turn) * math.sin(tilt), math.cos(tilt))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return tuple(x / n for x in v)


def rectangle(centre, normal, area: float) -> list:
    """A square of ``area`` around ``centre`` facing ``normal``, as EnergyPlus reads it: from the upper left
    corner, counterclockwise seen from outside."""
    up = (0.0, 0.0, 1.0)
    along_up = tuple(u - (normal[2]) * n for u, n in zip(up, normal))
    v = _unit(along_up) if math.sqrt(sum(x * x for x in along_up)) > 1e-6 else (0.0, 1.0, 0.0)
    u = _cross(v, normal)
    half = math.sqrt(area) / 2.0
    corner = lambda a, b: tuple(round(c + a * half * ui + b * half * vi, 6) for c, ui, vi in zip(centre, u, v))  # noqa: E731
    return [corner(-1, 1), corner(-1, -1), corner(1, -1), corner(1, 1)]


def surface_type(kind: str, tilt: float, outdoors: bool) -> str:
    if kind == "floor" or tilt > 120.0:
        return "Floor"
    if kind == "roof" or tilt < 60.0:
        return "Roof" if outdoors else "Ceiling"
    return "Wall"


def _way_apart(a: dict, b: dict) -> float:
    tilt = abs(a["tiltDeg"] - b["tiltDeg"])
    if a["azimuthDeg"] is None or b["azimuthDeg"] is None:
        return tilt if a["azimuthDeg"] is None and b["azimuthDeg"] is None else 180.0
    turn = abs((a["azimuthDeg"] - b["azimuthDeg"] + 180.0) % 360.0 - 180.0)
    return max(tilt, turn)


# -------------------------------------------------------------------------------- the input

def build(zones: list[dict], inputs: dict, no_heater: list[str], kept: dict, cooled: list[str], weather: dict,
          work: Path, version: str) -> tuple:
    """The epJSON document, the zone and output names it reads back by, and what had to be left out or
    assumed (by name)."""
    index = {z["ref"]: k for k, z in enumerate(zones)}
    inside = float(inputs["inside_c"])
    setpoint = {z["ref"]: kept.get(z["ref"], inside) for z in zones}
    said = {"missing": [], "noStore": set(), "noG": set(), "noShare": set(), "massless": set(), "clippedU": set(),
            "sliver": set(), "adiabatic": set(), "shaded": 0, "unshaded": set()}
    ep: dict = {
        "Version": {"Version 1": {"version_identifier": ".".join(version.split(".")[:2])}},
        "SimulationControl": {"SimulationControl 1": {
            "do_zone_sizing_calculation": "No", "do_system_sizing_calculation": "No", "do_plant_sizing_calculation": "No",
            "run_simulation_for_sizing_periods": "No", "run_simulation_for_weather_file_run_periods": "Yes"}},
        "Building": {"Building": {"north_axis": 0.0, "terrain": "Suburbs", "solar_distribution": "MinimalShadowing",
                                  "maximum_number_of_warmup_days": 50, "minimum_number_of_warmup_days": 6}},
        "Timestep": {"Timestep 1": {"number_of_timesteps_per_hour": TIMESTEPS_PER_HOUR}},
        "GlobalGeometryRules": {"GlobalGeometryRules 1": {"starting_vertex_position": "UpperLeftCorner",
                                                          "vertex_entry_direction": "Counterclockwise", "coordinate_system": "World"}},
        "RunPeriod": {"Year": {"begin_month": 1, "begin_day_of_month": 1, "end_month": 12, "end_day_of_month": 31,
                               "use_weather_file_holidays_and_special_days": "No", "use_weather_file_daylight_saving_period": "No",
                               "apply_weekend_holiday_rule": "No", "use_weather_file_rain_indicators": "Yes",
                               "use_weather_file_snow_indicators": "Yes"}},
        "Site:GroundTemperature:BuildingSurface": {"Site:GroundTemperature:BuildingSurface 1": {
            f"{m.lower()}_ground_temperature": float(inputs["ground_c"]) for m in
            ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")}},
        "ScheduleTypeLimits": {"Any Number": {}, "Fraction": {"lower_limit_value": 0.0, "upper_limit_value": 1.0, "numeric_type": "Continuous"},
                               "Control Type": {"lower_limit_value": 0, "upper_limit_value": 4, "numeric_type": "Discrete"}},
        "Schedule:Constant": {"Always On": {"schedule_type_limits_name": "Fraction", "hourly_value": 1.0}},
        "Zone": {}, "Material": {}, "Material:NoMass": {}, "WindowMaterial:SimpleGlazingSystem": {}, "Construction": {},
        "BuildingSurface:Detailed": {}, "FenestrationSurface:Detailed": {},
        "ZoneInfiltration:DesignFlowRate": {}, "OtherEquipment": {},
        "ZoneHVAC:EquipmentConnections": {}, "ZoneHVAC:EquipmentList": {}, "ZoneHVAC:IdealLoadsAirSystem": {},
        "ZoneControl:Thermostat": {}, "ThermostatSetpoint:SingleHeating": {}, "ThermostatSetpoint:DualSetpoint": {},
        "Output:SQLite": {"Output:SQLite 1": {"option_type": "Simple"}},
        "Output:Variable": {},
    }
    names = {"zones": [], "heat": {}, "cool": {}}
    shading_columns: list = []          # per shaded window: its sunlit share, hour by hour
    surfaces = ep["BuildingSurface:Detailed"]

    def construction_of(s: dict, rse: float) -> str:
        """An opaque construction: one layer with the U-value's resistance, less the surface resistances, and its store."""
        u = s["uWPerM2K"]
        resistance = 1.0 / u - RSI[s["kind"]] - rse
        stored = s.get("capacityJPerM2K")
        if stored is None:
            stored = MEDIUM_J_M2K
            said["noStore"].add(s["ref"])
        key = f"U{u:.6g} C{stored:.6g} R{rse:g} {s['kind']}"
        if key in ep["Construction"]:
            return key
        if resistance < MASSLESS_BELOW_M2K_W:
            said["massless"].add(s["ref"])
            ep["Material:NoMass"][key] = {"roughness": "MediumRough", "thermal_resistance": max(resistance, LEAST_M2K_W),
                                          "thermal_absorptance": 0.9, "solar_absorptance": 0.7, "visible_absorptance": 0.7}
        else:
            thick = min(max(stored / LAYER_J_M3K, LAYER_M[0]), LAYER_M[1])
            ep["Material"][key] = {"roughness": "MediumRough", "thickness": round(thick, 6), "conductivity": thick / resistance,
                                   "density": stored / thick / 1000.0, "specific_heat": 1000.0,
                                   "thermal_absorptance": 0.9, "solar_absorptance": 0.7, "visible_absorptance": 0.7}
        ep["Construction"][key] = {"outside_layer": key}
        return key

    def glazing_of(s: dict) -> str:
        u = s["uWPerM2K"]
        if u > MOST_GLAZING_U:
            said["clippedU"].add(s["ref"])
            u = MOST_GLAZING_U
        g = s.get("gValue")
        if g is None:
            g = float(inputs["window_g"])
            said["noG"].add(s["ref"])
        glazed = s.get("glazedShare")
        if glazed is None:
            glazed = 1.0 - float(inputs["window_frame_share"])
            said["noShare"].add(s["ref"])
        shgc = min(max(glazed * g, 0.001), 0.99)
        key = f"Glazing U{u:.6g} SHGC{shgc:.6g}"
        if key not in ep["Construction"]:
            ep["WindowMaterial:SimpleGlazingSystem"][key] = {"u_factor": u, "solar_heat_gain_coefficient": shgc,
                                                             "visible_transmittance": min(max(glazed * 0.8, 0.001), 0.99)}
            ep["Construction"][key] = {"outside_layer": key}
        return key

    count = 0
    for z, zone in enumerate(zones):
        name = f"Z{z + 1}"
        names["zones"].append(name)
        box = zone["boxM"]
        centre = tuple((lo + hi) / 2.0 for lo, hi in zip(box["min"], box["max"]))
        ep["Zone"][name] = {"direction_of_relative_north": 0.0, "x_origin": 0.0, "y_origin": 0.0, "z_origin": 0.0, "multiplier": 1,
                            "ceiling_height": zone["heightM"], "volume": zone["volumeM3"], "floor_area": zone["areaM2"]}
        heated = zone["ref"] not in no_heater
        bases: list = []                 # this zone's outside walls, roofs and floors: [surface, its name, its gross area]
        windows: list = []
        for s in zone["surfaces"]:
            to, kind = s["to"], s["kind"]
            glazed_door = kind == "door" and bool(s.get("glazedShare"))
            if to == "outside" and (kind == "window" or glazed_door):
                if s["uWPerM2K"] is None:
                    said["missing"].append((z, s))
                else:
                    windows.append(s)
                continue
            beside = s.get("toZone")
            passes = to == "zone" and beside in index and (zone["ref"] in no_heater or beside in no_heater
                                                            or setpoint[beside] != setpoint[zone["ref"]])
            if to == "zone" and beside not in index:
                passes = False
                if kept.get(beside, inside) != setpoint[zone["ref"]]:
                    said["adiabatic"].add(s["ref"])
            if s["uWPerM2K"] is None:
                # A wall between two rooms of the run counts in EnergyPlus even when both are heated alike.
                if to in ("outside", "ground") or passes or (to == "zone" and beside in index):
                    said["missing"].append((z, s))
                continue
            if to == "zone" and beside in index and index[beside] < z and any(
                    o["to"] == "zone" and o["ref"] == s["ref"] and o.get("toZone") == zone["ref"] and o["uWPerM2K"] is not None
                    for o in zones[index[beside]]["surfaces"]):
                continue                  # EnergyPlus makes the other room's side of it from the one already written
            count += 1
            sname = f"S{count}"
            if to == "ground":
                boundary, rse = {"outside_boundary_condition": "Ground"}, 0.0
            elif to == "outside":
                boundary, rse = {"outside_boundary_condition": "Outdoors", "sun_exposure": "SunExposed", "wind_exposure": "WindExposed"}, RSE
            elif to == "zone" and beside in index:
                boundary = {"outside_boundary_condition": "Zone", "outside_boundary_condition_object": f"Z{index[beside] + 1}"}
                rse = RSI[FAR_KIND.get(kind, kind)]
            else:
                boundary, rse = {"outside_boundary_condition": "Adiabatic"}, RSI[FAR_KIND.get(kind, kind)]
            boundary.setdefault("sun_exposure", "NoSun")
            boundary.setdefault("wind_exposure", "NoWind")
            normal = normal_of(s["azimuthDeg"], s["tiltDeg"])
            record = {"surface_type": surface_type(kind, s["tiltDeg"], to == "outside"), "construction_name": construction_of(s, rse),
                      "zone_name": name, **boundary, "number_of_vertices": 4}
            surfaces[sname] = record
            if to == "outside" and kind != "door":
                bases.append([s, sname, s["areaM2"], centre, normal])
            else:
                record["vertices"] = [dict(zip(("vertex_x_coordinate", "vertex_y_coordinate", "vertex_z_coordinate"), p))
                                      for p in rectangle(centre, normal, s["areaM2"])]
        # A window is set in a wall of its room facing its way: the wall's area there is net of it.
        placed: dict = {}
        for w in windows:
            base = min(bases, key=lambda b, w=w: _way_apart(b[0], w), default=None)
            if base is None or _way_apart(base[0], w) > SAME_WAY_DEG:
                count += 1
                said["sliver"].add(w["ref"])
                sliver = {"kind": "wall" if 60.0 <= w["tiltDeg"] <= 120.0 else ("roof" if w["tiltDeg"] < 60.0 else "floor"),
                          "ref": w["ref"], "uWPerM2K": w["uWPerM2K"], "capacityJPerM2K": None, "azimuthDeg": w["azimuthDeg"],
                          "tiltDeg": w["tiltDeg"]}
                record = {"surface_type": surface_type(sliver["kind"], w["tiltDeg"], True),
                          "construction_name": construction_of(sliver, RSE), "zone_name": name,
                          "outside_boundary_condition": "Outdoors", "sun_exposure": "SunExposed", "wind_exposure": "WindExposed",
                          "number_of_vertices": 4}
                said["noStore"].discard(w["ref"])
                surfaces[f"S{count}"] = record
                base = [sliver, f"S{count}", SLIVER_M2, centre, normal_of(w["azimuthDeg"], w["tiltDeg"])]
                bases.append(base)
            base[2] += w["areaM2"]
            placed.setdefault(base[1], []).append(w)
        for s, sname, gross, at, normal in bases:
            corners = rectangle(at, normal, gross)
            surfaces[sname]["vertices"] = [dict(zip(("vertex_x_coordinate", "vertex_y_coordinate", "vertex_z_coordinate"), p))
                                           for p in corners]
            for w in placed.get(sname, []):
                count += 1
                wname = f"W{count}"
                pane = rectangle(at, normal, w["areaM2"])
                fields = {f"vertex_{k + 1}_{axis}_coordinate": p[a] for k, p in enumerate(pane) for a, axis in enumerate("xyz")}
                ep["FenestrationSurface:Detailed"][wname] = {"surface_type": "Window", "construction_name": glazing_of(w),
                                                            "building_surface_name": sname, "number_of_vertices": 4, **fields}
                shade = w.get("shade")
                if shade is None:
                    said["unshaded"].add(w["ref"])
                else:
                    said["shaded"] += 1
                    shading_columns.append((wname, shade))
        # The air, the gains, the heater and the cooler.
        ep["ZoneInfiltration:DesignFlowRate"][f"{name} Air"] = {
            "zone_or_zonelist_or_space_or_spacelist_name": name, "schedule_name": "Always On",
            "design_flow_rate_calculation_method": "AirChanges/Hour", "air_changes_per_hour": float(inputs["air_changes_per_h"]),
            "constant_term_coefficient": 1.0, "temperature_term_coefficient": 0.0, "velocity_term_coefficient": 0.0,
            "velocity_squared_term_coefficient": 0.0}
        if not heated:
            continue
        if float(inputs["gains_w_per_m2"]) > 0:
            ep["OtherEquipment"][f"{name} Gains"] = {
                "fuel_type": "None", "zone_or_zonelist_or_space_or_spacelist_name": name, "schedule_name": "Always On",
                "design_level_calculation_method": "Watts/Area", "power_per_floor_area": float(inputs["gains_w_per_m2"]),
                "fraction_latent": 0.0, "fraction_radiant": 0.0, "fraction_lost": 0.0}
        ep["ZoneHVAC:EquipmentConnections"][f"{name} Connections"] = {
            "zone_name": name, "zone_conditioning_equipment_list_name": f"{name} Equipment",
            "zone_air_inlet_node_or_nodelist_name": f"{name} Inlet", "zone_air_node_name": f"{name} Air Node",
            "zone_return_air_node_or_nodelist_name": f"{name} Return"}
        ep["ZoneHVAC:EquipmentList"][f"{name} Equipment"] = {"load_distribution_scheme": "SequentialLoad", "equipment": [
            {"zone_equipment_object_type": "ZoneHVAC:IdealLoadsAirSystem", "zone_equipment_name": f"{name} Ideal",
             "zone_equipment_cooling_sequence": 1, "zone_equipment_heating_or_no_load_sequence": 1}]}
        ep["ZoneHVAC:IdealLoadsAirSystem"][f"{name} Ideal"] = {
            "zone_supply_air_node_name": f"{name} Inlet", "maximum_heating_supply_air_temperature": max(50.0, setpoint[zone["ref"]] + 10.0),
            # Under the cooling temperature, or EnergyPlus refuses a cooler that cannot reach it.
            "minimum_cooling_supply_air_temperature": min(13.0, float(inputs["cooling_c"]) - 5.0) if zone["ref"] in cooled else 13.0, "heating_limit": "NoLimit", "cooling_limit": "NoLimit",
            "dehumidification_control_type": "None", "humidification_control_type": "None",
            "outdoor_air_economizer_type": "NoEconomizer", "heat_recovery_type": "None"}
        names["heat"][name] = f"{name} Ideal"
        heat_at = f"Heat {setpoint[zone['ref']]:g}"
        ep["Schedule:Constant"].setdefault(heat_at, {"schedule_type_limits_name": "Any Number", "hourly_value": setpoint[zone["ref"]]})
        if zone["ref"] in cooled:
            cool_at = f"Cool {float(inputs['cooling_c']):g}"
            ep["Schedule:Constant"].setdefault(cool_at, {"schedule_type_limits_name": "Any Number", "hourly_value": float(inputs["cooling_c"])})
            ep["Schedule:Constant"].setdefault("Dual", {"schedule_type_limits_name": "Control Type", "hourly_value": 4})
            ep["ThermostatSetpoint:DualSetpoint"][f"{name} Setpoints"] = {
                "heating_setpoint_temperature_schedule_name": heat_at, "cooling_setpoint_temperature_schedule_name": cool_at}
            ep["ZoneControl:Thermostat"][f"{name} Thermostat"] = {
                "zone_or_zonelist_name": name, "control_type_schedule_name": "Dual",
                "control_1_object_type": "ThermostatSetpoint:DualSetpoint", "control_1_name": f"{name} Setpoints"}
            names["cool"][name] = f"{name} Ideal"
        else:
            ep["Schedule:Constant"].setdefault("Heating Only", {"schedule_type_limits_name": "Control Type", "hourly_value": 1})
            ep["ThermostatSetpoint:SingleHeating"][f"{name} Setpoint"] = {"setpoint_temperature_schedule_name": heat_at}
            ep["ZoneControl:Thermostat"][f"{name} Thermostat"] = {
                "zone_or_zonelist_name": name, "control_type_schedule_name": "Heating Only",
                "control_1_object_type": "ThermostatSetpoint:SingleHeating", "control_1_name": f"{name} Setpoint"}
    if shading_columns:
        # The export's shade, hour by hour: the share of each window the direct sun reaches from where it stands.
        bins = sun_bins(weather["latitude"], weather["longitude"], weather["zone"])
        table = work / "sunlit.csv"
        with table.open("w", encoding="utf-8", newline="\n") as f:
            f.write(",".join(w for w, _shade in shading_columns) + "\n")
            for h in range(HOURS):
                f.write(",".join(f"{(shade['sunlit'][bins[h]] if bins[h] >= 0 else 0.0):.4f}" for _w, shade in shading_columns) + "\n")
        ep["ShadowCalculation"] = {"ShadowCalculation 1": {"shading_calculation_method": "Scheduled",
                                                           "shading_calculation_update_frequency_method": "Periodic",
                                                           "shading_calculation_update_frequency": 1}}
        ep["Schedule:File"] = {f"{w} Sunlit": {"schedule_type_limits_name": "Fraction", "file_name": str(table), "column_number": k + 1,
                                               "rows_to_skip_at_top": 1, "number_of_hours_of_data": HOURS, "column_separator": "Comma",
                                               "interpolate_to_timestep": "No", "minutes_per_item": 60}
                               for k, (w, _shade) in enumerate(shading_columns)}
        ep["SurfaceProperty:LocalEnvironment"] = {f"{w} Shade": {"exterior_surface_name": w, "sunlit_fraction_schedule_name": f"{w} Sunlit"}
                                                  for w, _shade in shading_columns}
        # Every other surface in the sun is in it whole, as EnergyPlus casts no shade of its own here.
        shaded = {w for w, _shade in shading_columns}
        for sname, record in [*surfaces.items(), *ep["FenestrationSurface:Detailed"].items()]:
            if sname not in shaded and (record.get("outside_boundary_condition") == "Outdoors" or "building_surface_name" in record):
                ep["SurfaceProperty:LocalEnvironment"][f"{sname} Shade"] = {"exterior_surface_name": sname,
                                                                           "sunlit_fraction_schedule_name": "Always On"}
    variables = ["Zone Mean Air Temperature", "Zone Ideal Loads Zone Sensible Heating Rate"]
    if names["cool"]:
        variables.append("Zone Ideal Loads Zone Sensible Cooling Rate")
    ep["Output:Variable"] = {f"Output:Variable {k + 1}": {"key_value": "*", "variable_name": v, "reporting_frequency": "Hourly"}
                             for k, v in enumerate(variables)}
    for key in [k for k, v in ep.items() if v == {}]:
        del ep[key]
    if not ep.get("BuildingSurface:Detailed"):
        refuse("thermal", "nothing that bounds the rooms has a U-value: there is nothing to count")
    return ep, names, said


# ------------------------------------------------------------------------------------- running it

def version_of(program: str) -> str:
    # The program is the EnergyPlus the runner found and named in --energyplus, started from a list: no shell reads it.
    done = subprocess.run([program, "--version"], capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, timeout=60)  # NOSONAR
    seen = _DOTTED.search(done.stdout + done.stderr)
    if seen is None:
        refuse("requires[0]", f"'{program} --version' names no version")
    return seen.group(0)


def run_energyplus(program: str, doc: dict, weather_path: Path, work: Path) -> Path:
    (work / "in.epJSON").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    shutil.copyfile(weather_path, work / "in.epw")
    argv = [program, "--weather", str(work / "in.epw"), "--output-directory", str(work / "eplus"), str(work / "in.epJSON")]
    print("running", " ".join(argv), flush=True)
    # The program is the EnergyPlus the runner found, started from a list: no shell reads it (as in version_of).
    done = subprocess.run(argv, cwd=str(work), capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL)  # NOSONAR
    err = work / "eplus" / "eplusout.err"
    said = err.read_text(encoding="utf-8", errors="replace") if err.is_file() else ""
    # What EnergyPlus said of the run, every time: its warnings name what it changed or doubted.
    lines = said.splitlines()
    print("\n".join(line for line in lines if "** Severe" in line or "**  Fatal" in line or "EnergyPlus Completed" in line
                    or "EnergyPlus Terminated" in line or "Warning" in line)[:20000], flush=True)
    sql = work / "eplus" / "eplusout.sql"
    if done.returncode != 0 or not sql.is_file():
        print(done.stdout[-4000:], done.stderr[-4000:], said[-6000:], sep="\n", flush=True)
        refuse("energyplus", f"EnergyPlus did not finish (exit code {done.returncode}); what it said is above")
    return sql


def read_hours(sql: Path, variable: str, keys: dict) -> dict:
    """An hourly variable from EnergyPlus' SQLite output, by key: 8,760 values each, warm-up days left out."""
    db = sqlite3.connect(str(sql))
    try:
        rows = db.execute(
            "SELECT d.KeyValue, r.Value FROM ReportData r JOIN ReportDataDictionary d ON r.ReportDataDictionaryIndex = d.ReportDataDictionaryIndex "
            "JOIN Time t ON r.TimeIndex = t.TimeIndex WHERE d.Name = ? AND d.ReportingFrequency = 'Hourly' "
            "AND (t.WarmupFlag IS NULL OR t.WarmupFlag = 0) ORDER BY t.TimeIndex", (variable,)).fetchall()
    finally:
        db.close()
    found: dict = {}
    for key, value in rows:
        found.setdefault(key.upper(), []).append(float(value))
    out = {}
    for ours, theirs in keys.items():
        values = found.get(theirs.upper())
        if values is None or len(values) != HOURS:
            refuse("energyplus", f"its output holds {0 if values is None else len(values)} hours of '{variable}' for {theirs}; {HOURS} were expected")
        out[ours] = values
    return out


# ------------------------------------------------------------------------------------- the result

def when(year: int, hour: int) -> str:
    at = datetime(year, 1, 1) + timedelta(hours=int(hour))
    return f"{at.day} {MONTHS[at.month - 1]} at {at.hour:02d}:00"


def _named(refs) -> str:
    refs = sorted(refs)
    return ", ".join(refs[:NAMED]) + (f" and {len(refs) - NAMED} more" if len(refs) > NAMED else "")


def _argmax(values: list) -> int:
    return max(range(len(values)), key=lambda i: (values[i], -i))


def events_of(zones, inputs, weather, file_name, temps, power, chill, no_heater, cooled, said, assumptions, version) -> list:
    year, outside = weather["year"], weather["outside"]
    cools = inputs.get("cooling_c") is not None
    events = []
    for z, zone in enumerate(zones):
        t, p = [row[z] for row in temps], [row[z] for row in power]
        warmest = _argmax(t)
        box = zone["boxM"]
        middle = [round((lo + hi) / 2, 3) for lo, hi in zip(box["min"], box["max"])]
        over = (f"; {sum(1 for v in t if v > float(inputs['cooling_c'])):,} hour(s) over {float(inputs['cooling_c']):g} °C, not cooled"
                if cools and zone["ref"] not in cooled else "")
        if zone["ref"] in no_heater:
            coldest = min(range(HOURS), key=lambda i: (t[i], i))
            events.append({"t": coldest * HOUR_S, "kind": "room", "ref": zone["ref"], "at": middle,
                           "text": f"{zone['ref']} is not heated: coldest {t[coldest]:.1f} °C on {when(year, coldest)}, "
                                   f"warmest {t[warmest]:.1f} °C on {when(year, warmest)}{over}"})
            continue
        hardest = _argmax(p)
        needs = (f"needs {sum(p) / 1000:,.0f} kWh over the year and at most {p[hardest]:,.0f} W, on {when(year, hardest)} with "
                 f"{outside[hardest]:.1f} °C outside" if max(p) > 0 else "needs no heating all year")
        events.append({"t": hardest * HOUR_S, "kind": "room", "ref": zone["ref"], "at": middle,
                       "text": f"{zone['ref']} {needs}; warmest {t[warmest]:.1f} °C on {when(year, warmest)}; "
                               f"{sum(1 for v in t if v > TOO_WARM_C):,} hour(s) over {TOO_WARM_C:g} °C{over}"})
        if zone["ref"] in cooled:
            c = [row[z] for row in chill]
            cooling_c = float(inputs["cooling_c"])
            if max(c) <= 0:
                events.append({"t": 0.0, "kind": "cooling", "ref": zone["ref"], "at": middle,
                               "text": f"{zone['ref']} is cooled to {cooling_c:g} °C: needs no cooling all year"})
            else:
                top = _argmax(c)
                events.append({"t": top * HOUR_S, "kind": "cooling", "ref": zone["ref"], "at": middle,
                               "text": f"{zone['ref']} is cooled to {cooling_c:g} °C: {sum(c) / 1000:,.0f} kWh over the year and at most "
                                       f"{c[top]:,.0f} W, on {when(year, top)} with {outside[top]:.1f} °C outside; "
                                       f"{sum(1 for v in c if v > 0):,} hour(s) of cooling"})
    for z, s in said["missing"]:
        events.append({"t": 0.0, "kind": "missing", "ref": s["ref"],
                       "text": f"{s['ref']} ({s['kind']}, {s['areaM2']:.1f} m2 of {zones[z]['ref']}) has no U-value: it is left out, "
                               "and the room's figures do not count what passes through it"})
    together = [sum(row) for row in power]
    left_out = f", not counting {len(said['missing'])} surface(s) with no U-value" if said["missing"] else ""
    heated = [zone for zone in zones if zone["ref"] not in no_heater]
    if max(together) > 0:
        worst = _argmax(together)
        events.append({"t": worst * HOUR_S, "kind": "worst",
                       "text": f"the hardest hour is {when(year, worst)}: {len(heated)} room(s) need {together[worst]:,.0f} W "
                               f"together with {outside[worst]:.1f} °C outside{left_out}"})
    if cools:
        taken = [sum(row) for row in chill]
        if max(taken) > 0:
            hottest = _argmax(taken)
            events.append({"t": hottest * HOUR_S, "kind": "worst-cooling",
                           "text": f"the hardest hour of cooling is {when(year, hottest)}: {len(cooled)} room(s) need {taken[hottest]:,.0f} W "
                                   f"of cooling together with {outside[hottest]:.1f} °C outside{left_out}"})
    floor = sum(zone["areaM2"] for zone in heated)
    events.append({"t": 0.0, "kind": "total",
                   "text": f"{len(heated)} room(s) need {sum(together) / 1000:,.0f} kWh of heating over the year, "
                           f"{sum(together) / 1000 / floor:,.1f} kWh per m2 of floor, kept at {float(inputs['inside_c']):g} °C or warmer{left_out}"})
    if cools:
        cooled_floor = sum(zone["areaM2"] for zone in zones if zone["ref"] in cooled)
        events.append({"t": 0.0, "kind": "total-cooling",
                       "text": f"{len(cooled)} room(s) need {sum(taken) / 1000:,.0f} kWh of cooling over the year, "
                               f"{sum(taken) / 1000 / cooled_floor:,.1f} kWh per m2 of floor, kept at {float(inputs['cooling_c']):g} °C or cooler{left_out}"})
    told = [f"solved by EnergyPlus version {version}, {TIMESTEPS_PER_HOUR} steps an hour; each hour's value is the mean over the hour that ends then",
            f"the weather is {weather['city']} ({weather['latitude']:.2f}°, {weather['longitude']:.2f}°, UTC{weather['zone']:+g}), "
            f"from {file_name}; EnergyPlus warms the building up on the first days until it repeats itself",
            f"the ground is {float(inputs['ground_c']):g} °C all year; the air changes {float(inputs['air_changes_per_h']):g} times an hour; "
            f"people and equipment give {float(inputs['gains_w_per_m2']):g} W per m2 of floor every hour, all to the air",
            "the surfaces are rectangles of their area facing their way, not in their places: EnergyPlus casts no shade of its own and "
            "lays the sun that comes in on the floor; the sun also falls on walls and roofs (absorbing 70 %), which ginnung.heat-year leaves out",
            "a wall, floor or roof is one layer with the U-value's resistance less the surface resistances it was made with (EN ISO 6946) "
            "and the heat it stores; EnergyPlus works out the heat at its surfaces itself (convection, TARP inside and DOE-2 outside, and "
            "long-wave exchange), so its U-value differs a little from the one stated",
            "a window is EnergyPlus' simple glazing with its U-value and, as solar heat gain coefficient, its glass' share times its g-value"]
    if said["shaded"]:
        told.append(f"the shade the model casts on {said['shaded']} window(s) is given to EnergyPlus hour by hour as the share of the window "
                    "the direct sun reaches (by 10° of the sun's direction, as the export found it); the share of the sky they see is not, "
                    "so their diffuse light is not cut")
    if said["unshaded"]:
        told.append(f"{len(said['unshaded'])} window(s) state no shade and are not shaded: {_named(said['unshaded'])}")
    kept_c = {r["room"]: r["c"] for r in inputs.get("room_c") or []}
    if kept_c:
        told.append(f"{len(kept_c)} heated room(s) are kept at their own temperature, every other one at {float(inputs['inside_c']):g} °C")
    if no_heater:
        told.append(f"{len(no_heater)} room(s) have no heater: {_named(no_heater)}; people and equipment give nothing there")
    if cools:
        told.append(f"an ideal cooler holds the air of {len(cooled)} room(s) at {float(inputs['cooling_c']):g} °C or cooler, with no limit on its "
                    "power; what it takes out is sensible heat, not the electricity a machine would use")
    if said["adiabatic"]:
        told.append(f"{len(said['adiabatic'])} surface(s) to a room outside the run, kept at another temperature, pass no heat: "
                    f"{_named(said['adiabatic'])}")
    if said["sliver"]:
        told.append(f"{len(said['sliver'])} window(s) have no wall of their room facing their way and are set in {SLIVER_M2} m2 of wall "
                    f"of their own: {_named(said['sliver'])}")
    if said["massless"]:
        told.append(f"{len(said['massless'])} construction(s) are too thin for EnergyPlus' transfer functions and are counted with no "
                    f"heat store: {_named(said['massless'])}")
    if said["clippedU"]:
        told.append(f"{len(said['clippedU'])} window(s) have a U-value over EnergyPlus' simple glazing's {MOST_GLAZING_U:g} W/m2K and are "
                    f"counted at it: {_named(said['clippedU'])}")
    if said["noShare"]:
        told.append(f"{len(said['noShare'])} window(s) do not say how much of them is glass and let the sun in through "
                    f"{(1 - float(inputs['window_frame_share'])) * 100:.0f} % of their area: {_named(said['noShare'])}")
    if said["noG"]:
        told.append(f"{len(said['noG'])} window(s) state no share of the sun's heat that comes through (SolarHeatGainTransmittance) "
                    f"and are counted at {float(inputs['window_g']):g}: {_named(said['noG'])}")
    if said["noStore"]:
        told.append(f"{len(said['noStore'])} construction(s) do not say what heat they store (density and specific heat) and are "
                    f"counted at {MEDIUM_J_M2K / 1000:.0f} kJ/m2K: {_named(said['noStore'])}")
    return events + [{"t": 0.0, "kind": "assumed", "text": text} for text in [*told, *assumptions]]


def _span(rows: list, least: float) -> list:
    values = [v for row in rows for v in row]
    return [float(math.floor(min(min(values), least))), float(math.ceil(max(max(values), least + 1)))]


def main() -> None:
    started = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--energyplus", required=True, help="the EnergyPlus program, as the runner found it")
    a = ap.parse_args()
    if not Path(a.energyplus).is_file():
        refuse("--energyplus", f"names no program file ({a.energyplus})")
    run = Path.cwd()
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    thermal = json.loads((run / "in" / "model" / "thermal.json").read_text(encoding="utf-8"))
    storeys = json.loads((run / "in" / "model" / "spaces.json").read_text(encoding="utf-8")).get("storeys", [])
    inputs = scenario["inputs"]

    all_zones = thermal["zones"]
    no_heater = named_zones(all_zones, list(inputs.get("unheated", [])), "inputs.unheated")
    wanted = list(inputs.get("rooms", []))
    for i, ref in enumerate(wanted):
        if not any(ref in (z["ref"], z["globalId"]) for z in all_zones):
            refuse(f"inputs.rooms[{i}]", f"the model has no room '{ref}'; its rooms are: {', '.join(z['ref'] for z in all_zones[:20])}")
    zones = [z for z in all_zones if not wanted or z["ref"] in wanted or z["globalId"] in wanted or z["ref"] in no_heater]
    if all(z["ref"] in no_heater for z in zones):
        refuse("inputs.unheated", "every room of the run is named as unheated: there is nothing to heat")
    kept = room_temperatures(all_zones, inputs, no_heater)
    cooled = cooled_rooms(all_zones, zones, inputs, no_heater, kept)
    weather_name = inputs["weather"].split("/", 1)[1]
    weather_path = run / "in" / "files" / weather_name
    weather = read_epw(weather_path)
    version = version_of(a.energyplus)

    work = Path(tempfile.mkdtemp(prefix="lite-step-energyplus-"))
    try:
        doc, names, said = build(zones, inputs, no_heater, kept, cooled, weather, work, version)
        sql = run_energyplus(a.energyplus, doc, weather_path, work)
        zone_keys = {z: n for z, n in enumerate(names["zones"])}
        air = read_hours(sql, "Zone Mean Air Temperature", zone_keys)
        heat = read_hours(sql, "Zone Ideal Loads Zone Sensible Heating Rate",
                          {z: names["heat"][n] for z, n in zone_keys.items() if n in names["heat"]})
        cool = read_hours(sql, "Zone Ideal Loads Zone Sensible Cooling Rate",
                          {z: names["cool"][n] for z, n in zone_keys.items() if n in names["cool"]}) if names["cool"] else {}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    nothing = [0.0] * HOURS
    temps = [[air[z][h] for z in range(len(zones))] for h in range(HOURS)]
    power = [[max(heat.get(z, nothing)[h], 0.0) for z in range(len(zones))] for h in range(HOURS)]
    chill = [[max(cool.get(z, nothing)[h], 0.0) for z in range(len(zones))] for h in range(HOURS)]
    cools = inputs.get("cooling_c") is not None

    events = events_of(zones, inputs, weather, weather_name, temps, power, chill, no_heater, cooled, said, thermal["assumptions"], version)
    out = run / "out"
    rooms = [{"ref": z["ref"], "globalId": z["globalId"], "boxM": z["boxM"]} for z in zones]
    for item, values in (("air", temps), ("heating", power), *((("cooling", chill),) if cools else ())):
        write_json(out / item / "spaces.json", rooms)
        (out / item / "frames.npy").write_bytes(npy_f4(values))
    series = [
        {"id": "outside_c", "quantity": "air_temperature", "unit": "degC", "v": [round(v, 2) for v in weather["outside"]]},
        {"id": "sun_w_per_m2", "quantity": "irradiance", "unit": "W/m2", "v": [round(v, 1) for v in weather["global"]]},
        {"id": "heating_w", "quantity": "heat_flow", "unit": "W", "v": [round(sum(row), 1) for row in power]}]
    if cools:
        series.append({"id": "cooling_w", "quantity": "heat_flow", "unit": "W", "v": [round(sum(row), 1) for row in chill]})
    write_json(out / "weather.json", {"series": series})
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")

    def on_rooms(item: str, quantity: str, unit: str, span: list) -> dict:
        return {"id": item, "kind": "field", "on": "space", "quantity": quantity, "unit": unit, "dtype": "<f4",
                "scale": 1.0, "offset": 0.0, "range": span, "spaces": f"{item}/spaces.json"}

    most = lambda rows: float(math.ceil(max(max(max(row) for row in rows), 1.0)))  # noqa: E731
    solver = info["solver"]            # the runner states who computes: no solver works out a hash
    write_json(out / "result.json", {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m",
        "storeys": sorted(({"ref": s["ref"], "globalId": s["globalId"], "elevationM": float(s["elevationM"])} for s in storeys),
                          key=lambda s: s["elevationM"]),
        "time": {"t0": 0.0, "dt": HOUR_S, "frames": HOURS, "complete": True, "calendar": {"start": f"{weather['year']:04d}-01-01T00:00"}},
        "compression": "none", "grid": None,
        "items": [on_rooms("air", "air_temperature", "degC", _span(temps, float(inputs["inside_c"]) - 1)),
                  on_rooms("heating", "heat_flow", "W", [0.0, most(power)]),
                  *([on_rooms("cooling", "heat_flow", "W", [0.0, most(chill)])] if cools else []),
                  {"id": "weather", "kind": "series", "file": "weather.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]})


if __name__ == "__main__":
    main()
