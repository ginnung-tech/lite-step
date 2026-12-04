"""Heat over a year: every room's air temperature and what its heater gives, hour by hour.

The solver ``ginnung.heat-year``. It reads the rooms and what bounds them from ``thermal.json``
(``tools/sim/heat.py``) and a year of weather from an EnergyPlus weather file the scenario names.

**The model of a room**, one step per hour, implicit (backward Euler):

- the air is one temperature, holding ``AIR_J_M2K`` per square metre of floor;
- a wall, roof or floor to the outside or the ground is two resistances with one heat store between
  them, at the middle of the construction's own resistance;
- a surface to another room is a heat store behind the inside surface resistance; heat passes
  through it only when one of the two rooms has no heater or the two are kept at different
  temperatures (``room_c``);
- a window or a door stores nothing: ``U x A`` between the air and the outside;
- the sun comes in through windows only, as far as what stands in its way lets it (the export's
  ``shade``: the direct sun by the bin of its direction, the sky's light by the share of sky seen),
  and is laid on the room's heat stores by area;
- a heater holds the air at the wanted temperature (``inside_c``, or the room's own in ``room_c``)
  whenever it would be colder;
- with ``cooling_c`` (0.6.0), an ideal cooler holds the air of every heated room that ``uncooled``
  does not name at ``cooling_c`` whenever it would be warmer: the heater mirrored, in the same
  network and the same step. Without it nothing cools, and the result is 0.5.0's byte for byte.

Every heat store is joined to its own room's air and to nothing else, so an hour is solved by
elimination, for all rooms at once.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from tools.sim.heat import AIR_WH_M3K, MAX_ROOMS, RSE, RSI, _chosen, far_rsi, named_zones, room_temperatures
from tools.sim.records import SimError, input_file, model_storeys, npy_bytes, write_json

HOURS = 8760
HOUR_S = 3600.0
#: What the air and the furniture of a room store, per square metre of floor (J/m2K; ISO 52016-1).
AIR_J_M2K = 10_000.0
#: A construction that does not say what it stores is taken as this (J/m2K; "medium", ISO 52016-1).
MEDIUM_J_M2K = 110_000.0
#: The share of the sun on the ground that it throws back.
GROUND_REFLECTS = 0.2
#: An hour's air over this counts as too warm (degC).
TOO_WARM_C = 26.0
#: At most this many names are written out in one event.
NAMED = 12
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
#: The columns of an EPW data row that are read (0-based).
DRY_BULB, GLOBAL_H, DIRECT_N, DIFFUSE_H = 6, 13, 14, 15


# ------------------------------------------------------------------------------------- the weather

def read_epw(path: Path, at: str = "inputs.weather") -> dict:
    """An EnergyPlus weather file: where it is, and per hour the air's temperature and the sun.

    Refused with the line that is wrong: a year that is not 8,760 hours from 1 January, a missing
    value (EPW writes 99.9 and 9999 for those), a place that is not on the earth."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise SimError(at, f"cannot be read ({exc})") from exc
    head = lines[0].split(",") if lines else []
    if len(head) < 10 or head[0].strip().upper() != "LOCATION":
        raise SimError(at, "is not an EnergyPlus weather file: its first line is not LOCATION")
    try:
        latitude, longitude, zone = float(head[6]), float(head[7]), float(head[8])
    except ValueError:
        raise SimError(at, "line 1 does not state latitude, longitude and time zone as numbers") from None
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180 and -12 <= zone <= 14):
        raise SimError(at, f"line 1 states a place that is not on the earth ({latitude}, {longitude}, UTC{zone:+g})")
    rows = [(n, line.split(",")) for n, line in enumerate(lines[8:], start=9) if line.strip()]
    if len(rows) != HOURS:
        raise SimError(at, f"holds {len(rows)} hours; a year of {HOURS} is needed (a leap year's file is not read)")
    out = np.empty((HOURS, 4), dtype=np.float64)
    expected = [(m + 1, d + 1, h + 1) for m, days in enumerate(DAYS_IN_MONTH) for d in range(days) for h in range(24)]
    for i, (n, cells) in enumerate(rows):
        try:
            when = (int(cells[1]), int(cells[2]), int(cells[3]))
            out[i] = [float(cells[k]) for k in (DRY_BULB, GLOBAL_H, DIRECT_N, DIFFUSE_H)]
        except (ValueError, IndexError):
            raise SimError(at, f"line {n} is not a row of weather") from None
        if when != expected[i]:
            raise SimError(at, f"line {n} is {when[1]} {MONTHS[when[0] - 1] if 1 <= when[0] <= 12 else when[0]} hour {when[2]}; "
                               f"{expected[i][1]} {MONTHS[expected[i][0] - 1]} hour {expected[i][2]} was expected")
        if not -90 < out[i, 0] < 70:
            raise SimError(at, f"line {n} has no dry-bulb temperature ({cells[DRY_BULB]})")
        if not all(0 <= value < 9000 for value in out[i, 1:]):
            raise SimError(at, f"line {n} has no radiation (global, direct normal and diffuse are needed)")
    try:
        year = int(rows[0][1][0])
    except ValueError:
        raise SimError(at, "line 9 does not start with a year") from None
    # The file holds no 29 February, so its dates are those of a year that has none: its own when
    # that is one, else 2001. One year, for the calendar and for every date an event says.
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    return {"city": head[1].strip() or "a place with no name", "latitude": latitude, "longitude": longitude, "zone": zone,
            "year": year if 1 <= year <= 9999 and not leap else 2001,
            "outside": out[:, 0], "global": out[:, 1], "direct": out[:, 2], "diffuse": out[:, 3]}


def sun_vectors(latitude: float, longitude: float, zone: float) -> np.ndarray:
    """Where the sun is at the middle of every hour of the year, as a unit vector (east, north, up)."""
    hours = np.arange(HOURS)
    day = hours // 24 + 1
    clock = hours % 24 + 0.5
    b = 2 * np.pi * (day - 81) / 364.0
    equation_min = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    declination = np.radians(23.45) * np.sin(2 * np.pi * (284 + day) / 365.0)
    solar = clock + (4.0 * (longitude - 15.0 * zone) + equation_min) / 60.0
    angle = np.radians(15.0 * (solar - 12.0))
    lat = math.radians(latitude)
    return np.stack([-np.cos(declination) * np.sin(angle),
                     math.cos(lat) * np.sin(declination) - math.sin(lat) * np.cos(declination) * np.cos(angle),
                     math.sin(lat) * np.sin(declination) + math.cos(lat) * np.cos(declination) * np.cos(angle)], axis=1)


def sun_bin(sun: np.ndarray) -> np.ndarray:
    """Which bin of ``thermal``'s ``shade`` the sun stands in, per hour (-1 below the horizon): 10° of
    azimuth (0 north, 90 east) by 10° of altitude, the altitude band first."""
    altitude = np.degrees(np.arcsin(np.clip(sun[:, 2], -1.0, 1.0)))
    azimuth = np.degrees(np.arctan2(sun[:, 0], sun[:, 1])) % 360.0
    column = np.floor(azimuth / 10.0).astype(np.int64) % 36
    band = np.minimum(np.floor(altitude / 10.0).astype(np.int64), 8)
    return np.where(sun[:, 2] > 0, 36 * band + column, -1)


def on_plane(weather: dict, sun: np.ndarray, azimuth_deg: Optional[float], tilt_deg: float,
             shade: Optional[dict] = None, bins: Optional[np.ndarray] = None) -> np.ndarray:
    """The sun's power on a plane, per hour (W/m2): direct at its angle, the sky's diffuse light by
    the share of sky the plane sees, and what the ground throws back. A ``shade`` (``thermal`` 1.4) cuts
    the direct part by the share of the plane the sun reaches from its bin (``bins``, per hour) and the
    diffuse part by the share of the sky it sees."""
    tilt = math.radians(tilt_deg)
    turn = math.radians(azimuth_deg or 0.0)
    normal = np.array([math.sin(turn) * math.sin(tilt), math.cos(turn) * math.sin(tilt), math.cos(tilt)])
    direct = np.where(sun[:, 2] > 0, np.clip(sun @ normal, 0.0, None), 0.0) * weather["direct"]
    sky = (1 + math.cos(tilt)) / 2
    if shade is not None:
        lit = np.asarray(shade["sunlit"], dtype=np.float64)
        direct = direct * np.where(bins >= 0, lit[np.clip(bins, 0, None)], 0.0)
        sky = sky * float(shade["skyView"])
    return (direct + weather["diffuse"] * sky
            + GROUND_REFLECTS * weather["global"] * (1 - math.cos(tilt)) / 2)


# ----------------------------------------------------------------------------------- the rooms

#: What lies behind a heat store that is not a room of the run: the weather or the ground, or a
#: heated room that the run does not count (it is at the wanted temperature).
NOT_A_ROOM, HEATED_ELSEWHERE = -1, -2
#: A wall between two rooms whose stated U-value leaves it no resistance of its own is given this much (m2K/W).
THIN_M2K_W = 1e-6


def network(zones: list[dict], inputs: dict, weather: dict, unheated: Iterable[str] = (), kept: Optional[dict] = None,
            uncooled: Iterable[str] = ()) -> dict:
    """The rooms as one set of arrays: per room what joins its air to the outside, the temperature
    its heater keeps and, with ``cooling_c``, whether a cooler holds it at that or cooler; per heat
    store its room and what joins it to the air and to the other side; and the sun through each
    room's windows per hour. Also what had to be left out or assumed, by name. ``kept`` holds the
    heated rooms kept at their own temperature (``room_c``); ``uncooled`` the heated rooms with no cooler."""
    sun = sun_vectors(weather["latitude"], weather["longitude"], weather["zone"])
    bins = sun_bin(sun)
    count = len(zones)
    to_outside = np.zeros(count)                 # W/K between the air and the outside air, with no store
    to_ground = np.zeros(count)                  # W/K between the air and the ground, with no store
    sun_in = np.zeros((HOURS, count))            # W through the windows
    sun_free = np.zeros(count)                   # W h over the year through the shaded windows, were nothing in the way
    sun_shaded = np.zeros(count)                 # ... and as they are shaded
    no_shade: list[str] = []
    any_shade = False
    room, stored, to_air, to_other, on_ground, area, other_room = [], [], [], [], [], [], []
    index = {zone["ref"]: z for z, zone in enumerate(zones)}
    no_heater = np.array([zone["ref"] in set(unheated) for zone in zones], dtype=bool)
    kept = kept or {}
    inside = float(inputs.get("inside_c", 20.0))
    setpoint = np.array([kept.get(zone["ref"], inside) for zone in zones])
    cooling_c = inputs.get("cooling_c")
    no_cooler = set(uncooled)
    cooled = np.array([cooling_c is not None and zone["ref"] not in no_cooler for zone in zones], dtype=bool) & ~no_heater
    cool_at = np.full(count, np.inf if cooling_c is None else float(cooling_c))
    elsewhere: list[float] = []                  # per store, the temperature of a heated room beside it that the run does not count
    missing: list[tuple[int, dict]] = []
    no_store: list[str] = []
    no_g: list[str] = []
    no_share: list[str] = []
    for z, zone in enumerate(zones):
        to_outside[z] += AIR_WH_M3K * float(inputs["air_changes_per_h"]) * zone["volumeM3"]
        for s in zone["surfaces"]:
            a, u, rsi = s["areaM2"], s["uWPerM2K"], RSI[s["kind"]]
            # Heat passes between two rooms when one of them has no heater, or the two are kept at different
            # temperatures; else the other room is as warm.
            beside_c = setpoint[index[s["toZone"]]] if s.get("toZone") in index else kept.get(s.get("toZone"), inside)
            passes = s["to"] == "zone" and bool(no_heater[z] or (s["toZone"] in index and no_heater[index[s["toZone"]]])
                                                 or beside_c != setpoint[z])
            inside_only = s["to"] in ("zone", "unheated") and not passes
            light = s["kind"] in ("window", "door")
            if u is None and not inside_only:
                missing.append((z, s))
                continue
            glazed = s.get("glazedShare")
            outdoors = s["to"] not in ("zone", "unheated")
            if outdoors and (s["kind"] == "window" or (s["kind"] == "door" and glazed)):
                g = s.get("gValue")
                if g is None:
                    g = float(inputs["window_g"])
                    no_g.append(s["ref"])
                if glazed is None:
                    glazed = 1 - float(inputs["window_frame_share"])
                    no_share.append(s["ref"])
                shade = s.get("shade")
                through = a * glazed * g * on_plane(weather, sun, s.get("azimuthDeg"), s["tiltDeg"], shade, bins)
                sun_in[:, z] += through
                if shade is None:
                    no_shade.append(s["ref"])
                else:
                    any_shade = True
                    sun_free[z] += float((a * glazed * g * on_plane(weather, sun, s.get("azimuthDeg"), s["tiltDeg"])).sum())
                    sun_shaded[z] += float(through.sum())
            if light and not passes:
                to_outside[z] += 0.0 if inside_only else u * a
                continue
            capacity = 0.0 if light else s.get("capacityJPerM2K")
            if capacity is None:
                capacity = MEDIUM_J_M2K
                no_store.append(s["ref"])
            rse = 0.0 if s["to"] == "ground" else far_rsi(s["kind"]) if passes else RSE
            own = 0.0 if inside_only else 1.0 / u - rsi - rse
            if passes:                            # the whole wall's flow, and the half of its store that is this room's
                own = max(own, THIN_M2K_W)
            if not inside_only and own <= 0:      # a stated U-value with no room for a store between the surfaces
                (to_ground if s["to"] == "ground" else to_outside)[z] += u * a
                continue
            room.append(z)
            area.append(a)
            stored.append(a * capacity * (0.5 if inside_only or passes else 1.0))
            to_air.append(a / (rsi + own / 2))
            to_other.append(0.0 if inside_only else a / (own / 2 + rse))
            on_ground.append(s["to"] == "ground")
            other_room.append(index.get(s["toZone"], HEATED_ELSEWHERE) if passes else NOT_A_ROOM)
            elsewhere.append(float(beside_c))
    room_of = np.array(room, dtype=np.int64)
    areas = np.array(area)
    per_room = np.bincount(room_of, weights=areas, minlength=count) if len(room_of) else np.zeros(count)
    return {"count": count, "toOutside": to_outside, "toGround": to_ground, "sunIn": sun_in, "roomOf": room_of,
            "stored": np.array(stored), "toAir": np.array(to_air), "toOther": np.array(to_other),
            "onGround": np.array(on_ground, dtype=bool),
            "share": areas / per_room[room_of] if len(room_of) else areas,
            "hasStore": per_room > 0, "airStored": AIR_J_M2K * np.array([zone["areaM2"] for zone in zones]),
            "gains": float(inputs["gains_w_per_m2"]) * np.array([zone["areaM2"] for zone in zones]) * ~no_heater,
            "otherRoom": np.array(other_room, dtype=np.int64), "unheated": no_heater,
            "setpoint": setpoint, "elsewhere": np.array(elsewhere), "kept": dict(kept),
            "cooled": cooled, "coolSetpoint": cool_at,
            "missing": missing, "noStore": sorted(set(no_store)), "noG": sorted(set(no_g)),
            "noShare": sorted(set(no_share)), "noShade": sorted(set(no_shade)), "anyShade": any_shade,
            "sunFree": sun_free, "sunShaded": sun_shaded}


def run_year(net: dict, outside: np.ndarray, inside_c: float, ground_c: float, start: Optional[tuple] = None) -> tuple:
    """One year, hour by hour. Returns the air's temperature, the heater's power and the cooler's
    power (what it takes out, 0 or more) per hour and room, and the state at the year's end (to
    start the next year from)."""
    count, room_of = net["count"], net["roomOf"]
    setpoint = net.get("setpoint", np.full(count, inside_c))
    air = setpoint.astype(np.float64) if start is None else start[0].copy()
    store = (setpoint[room_of].astype(np.float64) if len(room_of) else np.zeros(0)) if start is None else start[1].copy()
    held = net["stored"] / HOUR_S
    air_held = net["airStored"] / HOUR_S
    own = held + net["toAir"] + net["toOther"]

    def per_room(values: np.ndarray) -> np.ndarray:
        return np.bincount(room_of, weights=values, minlength=count) if len(room_of) else np.zeros(count)

    joined = per_room(net["toAir"])
    whole = air_held + net["toOutside"] + net["toGround"] + joined
    reduced = whole - per_room(net["toAir"] ** 2 / own)
    sun_on_air = np.where(net["hasStore"], 0.0, 1.0)
    temps = np.empty((HOURS, count), dtype=np.float32)
    power = np.empty((HOURS, count), dtype=np.float32)
    chill = np.zeros((HOURS, count), dtype=np.float32)
    has_cooler = net.get("cooled", np.zeros(count, dtype=bool))
    cool_at = net.get("coolSetpoint", np.full(count, np.inf))
    cools = bool(has_cooler.any())
    between = net.get("otherRoom", np.full(len(room_of), NOT_A_ROOM))
    no_heater = net.get("unheated", np.zeros(count, dtype=bool))
    for h in range(HOURS):
        other = np.where(net["onGround"], ground_c, outside[h])
        if (between != NOT_A_ROOM).any():         # the room beside, as warm as it was the hour before
            elsewhere = net.get("elsewhere", np.full(len(room_of), inside_c))
            other = np.where(between >= 0, air[np.clip(between, 0, None)], np.where(between == HEATED_ELSEWHERE, elsewhere, other))
        sun = net["sunIn"][h]
        rhs = held * store + net["toOther"] * other + (net["share"] * sun[room_of] if len(room_of) else 0.0)
        free_in = air_held * air + net["toOutside"] * outside[h] + net["toGround"] * ground_c + net["gains"] + sun * sun_on_air
        floating = (free_in + per_room(net["toAir"] * rhs / own)) / reduced
        heated = (floating < setpoint) & ~no_heater
        now = np.where(heated, setpoint, floating)
        if cools:                                 # the heater mirrored: held at cooling_c when it would be warmer
            cooled = (floating > cool_at) & has_cooler
            now = np.where(cooled, cool_at, now)
        store = (rhs + net["toAir"] * now[room_of]) / own if len(room_of) else store
        need = whole * setpoint - per_room(net["toAir"] * store) - free_in
        power[h] = np.where(heated, np.clip(need, 0.0, None), 0.0)
        if cools:
            took = per_room(net["toAir"] * store) + free_in - whole * now
            chill[h] = np.where(cooled, np.clip(took, 0.0, None), 0.0)
        temps[h] = now
        air = now
    return temps, power, chill, (air, store)


# ------------------------------------------------------------------------------------- the result

def when(year: int, hour: int) -> str:
    """An hour of the year as a person says it: "14 Jan at 07:00"."""
    at = datetime(year, 1, 1) + timedelta(hours=int(hour))
    return f"{at.day} {MONTHS[at.month - 1]} at {at.hour:02d}:00"


def _named(refs: list[str]) -> str:
    return ", ".join(refs[:NAMED]) + (f" and {len(refs) - NAMED} more" if len(refs) > NAMED else "")


def _cut(net: dict, z: int) -> str:
    """How much the shade cut the sun through a room's windows over the year, as words; nothing where none is shaded."""
    free = float(net.get("sunFree", np.zeros(z + 1))[z])
    if free <= 0.0:
        return ""
    return f"; shade cuts the sun through its windows by {(1.0 - float(net['sunShaded'][z]) / free) * 100:.0f} %"


def _over(temps: np.ndarray, z: int, inputs: dict, cools: bool) -> str:
    """The hours a room that is not cooled is warmer than ``cooling_c``, as words; nothing without cooling."""
    if not cools:
        return ""
    c = float(inputs["cooling_c"])
    return f"; {int((temps[:, z] > c).sum()):,} hour(s) over {c:g} °C, not cooled"


def _cooling_event(zones: list[dict], weather: dict, chill: np.ndarray, inputs: dict, z: int) -> dict:
    """A cooled room's event, at its hardest hour of cooling."""
    year, outside, c = weather["year"], weather["outside"], float(inputs["cooling_c"])
    zone = zones[z]
    box = zone["boxM"]
    middle = [round((lo + hi) / 2, 3) for lo, hi in zip(box["min"], box["max"])]
    if chill[:, z].max() <= 0:
        return {"t": 0.0, "kind": "cooling", "ref": zone["ref"], "at": middle,
                "text": f"{zone['ref']} is cooled to {c:g} °C: needs no cooling all year"}
    hardest = int(chill[:, z].argmax())
    return {"t": hardest * HOUR_S, "kind": "cooling", "ref": zone["ref"], "at": middle,
            "text": f"{zone['ref']} is cooled to {c:g} °C: {chill[:, z].sum(dtype=np.float64) / 1000:,.0f} kWh over the year and at most "
                    f"{chill[hardest, z]:,.0f} W, on {when(year, hardest)} with {outside[hardest]:.1f} °C outside; "
                    f"{int((chill[:, z] > 0).sum()):,} hour(s) of cooling"}


def _events(zones: list[dict], net: dict, weather: dict, temps: np.ndarray, power: np.ndarray, inputs: dict,
            assumptions: list[str], file_name: str, chill: Optional[np.ndarray] = None) -> list[dict]:
    year, outside = weather["year"], weather["outside"]
    cools = chill is not None
    cooled = net.get("cooled", np.zeros(len(zones), dtype=bool))
    events = []
    for z, zone in enumerate(zones):
        hardest, warmest = int(power[:, z].argmax()), int(temps[:, z].argmax())
        too_warm = int((temps[:, z] > TOO_WARM_C).sum())
        box = zone["boxM"]
        middle = [round((lo + hi) / 2, 3) for lo, hi in zip(box["min"], box["max"])]
        if net["unheated"][z]:
            coldest = int(temps[:, z].argmin())
            events.append({"t": coldest * HOUR_S, "kind": "room", "ref": zone["ref"], "at": middle,
                           "text": f"{zone['ref']} is not heated: coldest {temps[coldest, z]:.1f} °C on {when(year, coldest)}, "
                                   f"warmest {temps[warmest, z]:.1f} °C on {when(year, warmest)}{_cut(net, z)}"
                                   f"{_over(temps, z, inputs, cools)}"})
            continue
        if power[:, z].max() > 0:
            needs = (f"needs {power[:, z].sum(dtype=np.float64) / 1000:,.0f} kWh over the year and at most {power[hardest, z]:,.0f} W, "
                     f"on {when(year, hardest)} with {outside[hardest]:.1f} °C outside")
        else:
            needs = "needs no heating all year"
        events.append({"t": hardest * HOUR_S, "kind": "room", "ref": zone["ref"], "at": middle,
                       "text": f"{zone['ref']} {needs}; warmest {temps[warmest, z]:.1f} °C on {when(year, warmest)}; "
                               f"{too_warm:,} hour(s) over {TOO_WARM_C:g} °C{_cut(net, z)}"
                               f"{_over(temps, z, inputs, cools and not cooled[z])}"})
        if cools and cooled[z]:
            events.append(_cooling_event(zones, weather, chill, inputs, z))
    for z, s in net["missing"]:
        events.append({"t": 0.0, "kind": "missing", "ref": s["ref"],
                       "text": f"{s['ref']} ({s['kind']}, {s['areaM2']:.1f} m2 of {zones[z]['ref']}) has no U-value: it is left out, "
                               "and the room's figures do not count what passes through it"})
    together = power.sum(axis=1, dtype=np.float64)
    worst = int(together.argmax())
    heated = int((~net["unheated"]).sum())
    floor = sum(zone["areaM2"] for z, zone in enumerate(zones) if not net["unheated"][z])
    # Not "at least": in warm weather what was left out would have let heat in.
    left_out = f", not counting {len(net['missing'])} surface(s) with no U-value" if net["missing"] else ""
    if together.max() > 0:
        events.append({"t": worst * HOUR_S, "kind": "worst",
                       "text": f"the hardest hour is {when(year, worst)}: {heated} room(s) need {together[worst]:,.0f} W "
                               f"together with {outside[worst]:.1f} °C outside{left_out}"})
    if cools:
        taken = chill.sum(axis=1, dtype=np.float64)
        hottest = int(taken.argmax())
        n_cooled = int(cooled.sum())
        if taken.max() > 0:
            events.append({"t": hottest * HOUR_S, "kind": "worst-cooling",
                           "text": f"the hardest hour of cooling is {when(year, hottest)}: {n_cooled} room(s) need {taken[hottest]:,.0f} W "
                                   f"of cooling together with {outside[hottest]:.1f} °C outside{left_out}"})
    events.append({"t": 0.0, "kind": "total",
                   "text": f"{heated} room(s) need {together.sum() / 1000:,.0f} kWh of heating over the year, "
                           f"{together.sum() / 1000 / floor:,.1f} kWh per m2 of floor, kept at {float(inputs['inside_c']):g} °C or warmer{left_out}"})
    if cools:
        cooled_floor = sum(zone["areaM2"] for z, zone in enumerate(zones) if cooled[z])
        events.append({"t": 0.0, "kind": "total-cooling",
                       "text": f"{n_cooled} room(s) need {taken.sum() / 1000:,.0f} kWh of cooling over the year, "
                               f"{taken.sum() / 1000 / cooled_floor:,.1f} kWh per m2 of floor, kept at {float(inputs['cooling_c']):g} °C or cooler{left_out}"})
    said = [f"the weather is {weather['city']} ({weather['latitude']:.2f}°, {weather['longitude']:.2f}°, UTC{weather['zone']:+g}), "
            f"from {file_name}; the year is run twice and the second is kept",
            f"the ground is {float(inputs['ground_c']):g} °C all year; the air changes {float(inputs['air_changes_per_h']):g} times an hour; "
            f"people and equipment give {float(inputs['gains_w_per_m2']):g} W per m2 of floor every hour",
            "the sun comes in through the glass of windows and doors; nothing shades" if not net.get("anyShade") else
            "the sun comes in through the glass of windows and doors, shaded by what stands in its way (the model's shade, "
            "by 10° of the sun's direction, and its share of the sky)"]
    if net.get("anyShade") and net.get("noShade"):
        said.append(f"{len(net['noShade'])} window(s) state no shade and are not shaded: {_named(net['noShade'])}")
    kept = net.get("kept") or {}
    if kept:
        said.append(f"{len(kept)} heated room(s) are kept at their own temperature, every other one at {float(inputs['inside_c']):g} °C: "
                    + _named([f"{ref} {c:g} °C" for ref, c in kept.items()])
                    + "; what passes between two heated rooms kept at different temperatures follows the temperature of the hour before")
    if net["unheated"].any():
        said.append(f"{int(net['unheated'].sum())} room(s) have no heater: {_named([z['ref'] for i, z in enumerate(zones) if net['unheated'][i]])}; "
                    "what passes between such a room and the room beside it follows the temperature of the hour before, and people "
                    "and equipment give nothing there")
    if cools:
        said.append(f"an ideal cooler holds the air of {int(cooled.sum())} room(s) at {float(inputs['cooling_c']):g} °C or cooler whenever it would be "
                    "warmer, with no limit on its power; it takes out heat only (no moisture), and what it takes out is heat, not the "
                    "electricity a machine would use")
        warm = [zone["ref"] for z, zone in enumerate(zones) if not net["unheated"][z] and not cooled[z]]
        if warm:
            said.append(f"{len(warm)} heated room(s) have no cooler: {_named(warm)}; what passes between one of them and a cooled room "
                        "beside it kept at the same heating temperature is not counted")
    if net["noShare"]:
        said.append(f"{len(net['noShare'])} window(s) do not say how much of them is glass and let the sun in through "
                    f"{(1 - float(inputs['window_frame_share'])) * 100:.0f} % of their area: {_named(net['noShare'])}")
    if net["noG"]:
        said.append(f"{len(net['noG'])} window(s) state no share of the sun's heat that comes through (SolarHeatGainTransmittance) "
                    f"and are counted at {float(inputs['window_g']):g}: {_named(net['noG'])}")
    if net["noStore"]:
        said.append(f"{len(net['noStore'])} construction(s) do not say what heat they store (density and specific heat) and are "
                    f"counted at {MEDIUM_J_M2K / 1000:.0f} kJ/m2K: {_named(net['noStore'])}")
    return events + [{"t": 0.0, "kind": "assumed", "text": text} for text in [*said, *assumptions]]


def _span(values: np.ndarray, least: float) -> list[float]:
    return [float(math.floor(min(values.min(), least))), float(math.ceil(max(values.max(), least + 1)))]


def _cooled_rooms(all_zones: list[dict], zones: list[dict], inputs: dict, no_heater: list[str], kept: dict) -> list[str]:
    """The refs ``uncooled`` names, after refusing what cannot be cooled as asked: rooms with no cooler
    and no ``cooling_c``; no room left to cool; a heater and a cooler that would work against each other."""
    uncooled = named_zones(all_zones, list(inputs.get("uncooled", [])), "inputs.uncooled")
    cooling_c = inputs.get("cooling_c")
    if cooling_c is None:
        if uncooled:
            raise SimError("inputs.uncooled", "names rooms with no cooler, but cooling_c is not given: nothing cools")
        return uncooled
    cooling_c = float(cooling_c)
    cooled = [zone["ref"] for zone in zones if zone["ref"] not in no_heater and zone["ref"] not in uncooled]
    if not cooled:
        raise SimError("inputs.uncooled", "every heated room of the run is named as uncooled: there is nothing to cool")
    for i, said in enumerate(inputs.get("room_c") or []):
        ref = next(z["ref"] for z in all_zones if said["room"] in (z["ref"], z["globalId"]))
        if ref in cooled and float(said["c"]) > cooling_c:
            raise SimError(f"inputs.room_c[{i}].c", f"{ref} is kept at {float(said['c']):g} °C, warmer than cooling_c {cooling_c:g} °C: "
                                                    "its heater and its cooler would work against each other")
    inside = float(inputs["inside_c"])
    if cooling_c < inside and any(ref not in kept for ref in cooled):
        raise SimError("inputs.cooling_c", f"{cooling_c:g} °C is below inside_c {inside:g} °C: the heater and the cooler would work "
                                           "against each other")
    return uncooled


def solve(run: Path) -> dict:
    """Runs the scenario in ``run/in`` and writes ``run/out``. Returns the result record."""
    started = time.perf_counter()
    run = Path(run)
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    thermal = json.loads((run / "in" / "model" / "thermal.json").read_text(encoding="utf-8"))
    inputs = scenario["inputs"]
    no_heater = named_zones(thermal["zones"], list(inputs.get("unheated", [])), "inputs.unheated")
    chosen = {z["ref"] for z in _chosen(thermal["zones"], list(inputs.get("rooms", [])))}
    zones = [z for z in thermal["zones"] if z["ref"] in chosen or z["ref"] in no_heater]   # a room with no heater is always part of the run
    if all(z["ref"] in no_heater for z in zones):
        raise SimError("inputs.unheated", "every room of the run is named as unheated: there is nothing to heat")
    if len(zones) > MAX_ROOMS:
        raise SimError("inputs.rooms", f"{len(zones)} rooms is over this solver's budget of {MAX_ROOMS}: name the rooms to count")
    file_name = input_file(inputs["weather"], ("epw",), "inputs.weather")
    weather = read_epw(run / "in" / "files" / file_name)
    kept = room_temperatures(thermal["zones"], inputs, no_heater)
    uncooled = _cooled_rooms(thermal["zones"], zones, inputs, no_heater, kept)
    net = network(zones, inputs, weather, no_heater, kept, uncooled)
    if not any(s["uWPerM2K"] is not None for zone in zones for s in zone["surfaces"]):
        raise SimError("thermal", "nothing that bounds the rooms has a U-value: there is nothing to count")

    inside, ground = float(inputs["inside_c"]), float(inputs["ground_c"])
    _first, _power, _chill, state = run_year(net, weather["outside"], inside, ground)
    temps, power, chill, _state = run_year(net, weather["outside"], inside, ground, state)
    cools = inputs.get("cooling_c") is not None

    events = _events(zones, net, weather, temps, power, inputs, thermal["assumptions"], file_name, chill if cools else None)
    out = run / "out"
    rooms = [{"ref": zone["ref"], "globalId": zone["globalId"], "boxM": zone["boxM"]} for zone in zones]
    for item, values in (("air", temps), ("heating", power), *((("cooling", chill),) if cools else ())):
        (out / item).mkdir(parents=True, exist_ok=True)
        write_json(out / item / "spaces.json", rooms)
        (out / item / "frames.npy").write_bytes(npy_bytes(values, "<f4"))
    together = power.sum(axis=1, dtype=np.float64)
    series = [
        {"id": "outside_c", "quantity": "air_temperature", "unit": "degC", "v": [round(float(v), 2) for v in weather["outside"]]},
        {"id": "sun_w_per_m2", "quantity": "irradiance", "unit": "W/m2", "v": [round(float(v), 1) for v in weather["global"]]},
        {"id": "heating_w", "quantity": "heat_flow", "unit": "W", "v": [round(float(v), 1) for v in together]}]
    if cools:
        series.append({"id": "cooling_w", "quantity": "heat_flow", "unit": "W",
                       "v": [round(float(v), 1) for v in chill.sum(axis=1, dtype=np.float64)]})
    write_json(out / "weather.json", {"series": series})
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    solver = info["solver"]

    def on_rooms(item: str, quantity: str, unit: str, span: list[float]) -> dict:
        return {"id": item, "kind": "field", "on": "space", "quantity": quantity, "unit": unit, "dtype": "<f4",
                "scale": 1.0, "offset": 0.0, "range": span, "spaces": f"{item}/spaces.json"}

    record = {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m", "storeys": model_storeys(run),
        "time": {"t0": 0.0, "dt": HOUR_S, "frames": HOURS, "complete": True,
                 "calendar": {"start": f"{weather['year']:04d}-01-01T00:00"}},
        "compression": "none", "grid": None,
        "items": [on_rooms("air", "air_temperature", "degC", _span(temps, inside - 1)),
                  on_rooms("heating", "heat_flow", "W", [0.0, float(math.ceil(max(power.max(), 1.0)))]),
                  *([on_rooms("cooling", "heat_flow", "W", [0.0, float(math.ceil(max(chill.max(), 1.0)))])] if cools else []),
                  {"id": "weather", "kind": "series", "file": "weather.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]}
    write_json(out / "result.json", record)
    return record
