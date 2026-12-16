"""The sun as latitude, declination and hour angle (``tools/factorgraph/sky.py``, spec "Sun and time", tests 14-16):
shadows say what they can without a place, a date or a clock, and what they cannot stays as candidates."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from tools.factorgraph import alignment as A
from tools.factorgraph import document as DOC
from tools.factorgraph import graph as G
from tools.factorgraph import sky, sun

DOC.register_all()

LAT, LON, DATE = 47.0, 8.5, "2026-04-20"      # the truth
HEADING = 25.0                                  # the project's +y, degrees from north
POLE = np.array([2.0, 3.0, 6.0])                # a pole's top, from the model


def _shadow(az: float, el: float) -> np.ndarray:
    d = sun.toward_sun(az, el, HEADING)
    return POLE - POLE[2] / d[2] * d


def _graph(times, *, clock_off_h=1.0, gps=False, date_days=None, start_lat=30.0, candidates=(0.0, 1.0),
           sessions=None, rng_seed=1):
    """Photos at local times ``times`` (``HH:MM`` on ``DATE``, UTC+2) of one pole, each a traced shadow tip.
    The camera's clock reads ``clock_off_h`` hours fast; its candidates are ``candidates`` (hours). ``sessions``:
    a session index per photo (a clock node each, linked by whole-hour candidates)."""
    rng = np.random.default_rng(rng_seed)
    g = G.Graph()
    sessions = sessions or [0] * len(times)
    g.add_node(G.Node("heading", "heading", ["free"], {"v": [0.0]}))
    g.add_node(G.Node("geo", "geo", ["free" if not gps else "GPS"], {"v": [start_lat, 0.0]}))
    g.add_node(G.Node("latitude", "latitude", ["free"], {"v": [start_lat]}))
    g.add_node(G.Node("day", "declination", ["free"], {"v": [0.0]}))
    g.add_node(G.Node("pole", "control_point", ["model"], {"p": POLE.tolist()}))
    g.add_factor(G.Factor("pole/at", "control_prior", ["pole"], POLE.tolist(), 1e-3, "model"))
    g.add_factor(G.Factor("place/lat", "geo_latitude", ["latitude", "geo"], {}, 1e-3, "one place", kind="prior"))
    if gps:
        g.add_factor(G.Factor("gps", "geo_prior", ["geo"], [LAT, LON], 1e-3, "GPS", kind="prior"))
    if date_days is not None:
        g.add_factor(G.Factor("date", "declination_prior", ["day"], {"date": DATE},
                              max(date_days, 1) * 0.4, f"the date, to {date_days} days", kind="prior"))
    for s in sorted(set(sessions)):
        clk = f"clock/s{s}"
        g.add_node(G.Node(clk, "clock", ["the camera's clock"], {"v": [0.0]}))
        if s == 0:
            ch = "choice/clock"
            g.choices[ch] = (["a camera set by hand"], {"kind": "clock", "per": clk, "values": [
                {"id": f"{c:+g}h", "prior": 1.0 / len(candidates)} for c in candidates]})
            for c in candidates:
                # the clock's error (seconds the reading is slow): a clock reading 1 h fast is -3600
                g.add_factor(G.Factor(f"clock/{c:+g}h", "clock_prior", [clk], -3600.0 * c, 120.0, "drift",
                                      kind="prior", when={ch: f"{c:+g}h"}))
        else:
            ch = f"choice/link-s{s}"
            g.choices[ch] = (["a session change"], {"kind": "clock", "per": clk, "values": [
                {"id": f"{c:+g}h", "prior": 1.0 / 3} for c in (-1, 0, 1)]})
            for c in (-1, 0, 1):
                g.add_factor(G.Factor(f"link-s{s}/{c:+g}h", "clock_link", [f"clock/s{s - 1}", clk], 3600.0 * c, 30.0,
                                      "a session change", kind="prior", when={ch: f"{c:+g}h"}))
    for k, (t, s) in enumerate(zip(times, sessions)):
        true = f"{DATE}T{t}:00+02:00"
        az, el = sun.position(LAT, LON, true)
        tip = _shadow(az, el) + np.r_[rng.normal(0, 0.01, 2), 0.0]
        off = clock_off_h + (1.0 if s > 0 else 0.0)          # after the change, one hour more
        hh, mm = (int(x) for x in t.split(":"))
        shown = f"{DATE}T{(hh + int(off)) % 24:02d}:{mm:02d}:00+02:00"
        g.add_node(G.Node(f"tip/v{k}", "control_point", ["traced"], {"p": tip.tolist()}))
        g.add_factor(G.Factor(f"tip/v{k}/at", "control_prior", [f"tip/v{k}"], tip.tolist(), 0.02, "traced in the photo"))
        g.add_node(G.Node(f"sun/v{k}", "sun", ["free"], {"v": [180.0, 40.0]}))
        g.add_node(G.Node(f"h/v{k}", "hour_angle", ["free"], {"v": [0.0]}))
        g.add_factor(G.Factor(f"shadow/v{k}", "sun_direction", ["heading", f"sun/v{k}", "pole", f"tip/v{k}"], {},
                              0.005, f"photo v{k}'s shadow"))
        g.add_factor(G.Factor(f"sky/v{k}", "sun_angles", [f"sun/v{k}", "latitude", "day", f"h/v{k}"], {}, 0.01,
                              "spherical astronomy", kind="prior"))
        g.add_factor(G.Factor(f"time/v{k}", "hour_clock", [f"h/v{k}", f"clock/s{s}", "geo"], {"when": shown}, 0.01,
                              "EXIF DateTimeOriginal", kind="prior"))
    return g


def _solve(g, assignment, start_lat=None):
    g = copy.deepcopy(g)
    if start_lat is not None:
        g.nodes["latitude"].value = {"v": [start_lat]}
        g.nodes["geo"].value = {"v": [start_lat, 0.0]}
        g.nodes["day"].value = {"v": [math.copysign(5.0, start_lat)]}
        for nid, node in g.nodes.items():        # the noon sun stands south in the north, north in the south
            if node.type == "sun":
                node.value = {"v": [180.0 if start_lat > 0 else 0.0, 40.0]}
    return G.solve(g, max_iterations=300, marquardt=True, assignment=assignment)


def test_sun_with_the_longitude_unknown_keeps_both_clocks_both_dates_and_the_hemisphere_from_the_order():
    """Test 14: two photos 3 h apart, one body and session, the clock 1 h fast, heading and place free. The latitude
    comes out within its interval; the declination is two dates; the hemisphere follows from the order of the
    photos; the 0 h and 1 h clock candidates both stay, the longitude taking up the difference."""
    g = _graph(["10:00", "13:00"])
    hs = {h.assignment["choice/clock"]: h for h in A.solve_hypotheses(g)}
    assert {k: h.status for k, h in hs.items()} == {"+0h": "active", "+1h": "active"}
    for h in hs.values():
        sol = h.solution
        dates = sun.dates_for(float(sol.estimates["day"]["v"][0]), 2026)
        assert len(dates) == 2, dates          # one declination, two dates: neither is chosen
    prof = sky.latitude_interval(g, assignment={"choice/clock": "+1h"})
    lo, hi = prof["interval"]
    assert lo <= LAT <= hi and hi - lo < 60.0           # an interval holding the truth, not a number
    assert prof["north"] and not prof["south"]          # the order of the two shadows: north of the tropics
    near = min(prof["samples"], key=lambda r: abs(r["latitude"] - LAT))
    at = sky._held(g, near["latitude"], {"choice/clock": "+1h"}, 200, None)
    dates = sun.dates_for(float(at.estimates["day"]["v"][0]), 2026)
    assert len(dates) == 2 and any(abs((int(d[5:7]) - 4) * 30 + int(d[8:]) - 20) <= 6 for d in dates), dates
    lon = {k: float(h.solution.estimates["geo"]["v"][1]) for k, h in hs.items()}
    # an hour of clock is 15 degrees of longitude: the fast clock read as right puts each photo an hour later in
    # UTC, and the same hour angle then needs the place 15 degrees further west
    assert lon["+0h"] - lon["+1h"] == pytest.approx(-15.0, abs=0.3)
    assert hs["+0h"].solution.cost == pytest.approx(hs["+1h"].solution.cost, abs=0.5)


def test_one_photo_leaves_both_hemispheres():
    prof = sky.latitude_interval(_graph(["11:00"]), assignment={"choice/clock": "+1h"})
    assert prof["north"] and prof["south"]          # the mirror fits one shadow as well


def test_sun_with_the_place_and_date_known_turns_the_wrong_clock_away():
    """Test 15: the same photos with GPS and a date to within a week: the 1 h candidate is kept and the 0 h one
    turned away."""
    g = _graph(["10:00", "13:00"], gps=True, date_days=7)
    hs = {h.assignment["choice/clock"]: h for h in A.solve_hypotheses(g)}
    assert hs["+1h"].status == "active" and hs["+0h"].status != "active"
    clk = float(hs["+1h"].solution.estimates["clock/s0"]["v"][0])
    assert clk == pytest.approx(-3600.0, abs=120.0)


def test_a_clock_across_a_daylight_saving_change_is_two_clocks_an_hour_apart():
    """Test 16: a body's photos before and after a daylight-saving change (its clock not moved, so an hour further
    off after it): two clock nodes linked by whole-hour candidates; the shadows, with place and date known, keep
    the hour step (the later clock an hour further fast: its error, seconds slow, 3600 less)."""
    g = _graph(["09:30", "12:00", "14:30", "16:00"], gps=True, date_days=1, sessions=[0, 0, 1, 1])
    hs = A.solve_hypotheses(g)
    best = max((h for h in hs if h.status == "active"), key=lambda h: h.support)
    assert best.assignment == {"choice/clock": "+1h", "choice/link-s1": "-1h"}
    c0, c1 = (float(best.solution.estimates[f"clock/s{s}"]["v"][0]) for s in (0, 1))
    assert c1 - c0 == pytest.approx(-3600.0, abs=60.0)


def test_exif_times_split_into_sessions_and_build_the_clocks():
    """camera-evidence 1.2: EXIF read as ``taken``; a body's photos split at an offset change (a daylight-saving
    date the camera was moved for), at a gap of days and where the clock runs backwards; ``add_time`` builds one
    clock per session, linked by whole-hour candidates, and with the place and date known the link the camera
    really made (none) is the one kept."""
    from tools.cameras import exif

    nikon = {"Make": "NIKON CORPORATION", "Model": "NIKON D750", "BodySerialNumber": "6001"}
    shots = {"v1": ("2026:03:28 10:00:00", "+01:00"), "v2": ("2026:03:28 13:00:00", "+01:00"),
             "v3": ("2026:03:29 11:30:00", "+02:00"), "v4": ("2026:03:29 15:00:00", "+02:00"),
             "v5": ("2026:04:03 09:00:00", "+02:00"), "v6": ("2026:04:03 08:00:00", "+02:00")}
    taken = {pid: exif.taken({**nikon, "DateTimeOriginal": dt, "OffsetTimeOriginal": off})
             for pid, (dt, off) in shots.items()}
    ss = exif.sessions(taken)
    assert [(s["startsBecause"], s["photos"]) for s in ss] == [
        ("first", ["v1", "v2"]), ("offset-change", ["v3", "v4"]), ("gap", ["v5"]), ("reset", ["v6"])]
    assert all(t["session"] for t in taken.values()) and taken["v3"]["session"] == ss[1]["id"]
    from tools.factorgraph import schema_lite
    from tools.cameras import model as CM  # noqa: F401
    import json
    from pathlib import Path
    schema = json.loads((Path(__file__).resolve().parents[2] / "tools" / "factorgraph" / "contracts" /
                         "camera-evidence" / "schema.json").read_text(encoding="utf-8"))
    doc = {"version": "1.2", "pixels": "corner", "sessions": ss,
           "photos": {pid: {"image": {"file": f"sources/{pid}.jpg", "size": [1600, 1067]}, "taken": t,
                            "lensMissing": "not read here"} for pid, t in taken.items()}}
    assert schema_lite.errors(schema, doc) == []

    # the first two sessions' photos as shadows, the place and dates known: the camera was moved for the change
    g = G.Graph()
    g.add_node(G.Node("heading", "heading", ["free"], {"v": [0.0]}))
    g.add_node(G.Node("geo", "geo", ["GPS"], {"v": [LAT, LON]}))
    g.add_node(G.Node("latitude", "latitude", ["free"], {"v": [LAT]}))
    g.add_factor(G.Factor("gps", "geo_prior", ["geo"], [LAT, LON], 1e-3, "GPS", kind="prior"))
    g.add_factor(G.Factor("place/lat", "geo_latitude", ["latitude", "geo"], {}, 1e-3, "one place", kind="prior"))
    g.add_node(G.Node("pole", "control_point", ["model"], {"p": POLE.tolist()}))
    g.add_factor(G.Factor("pole/at", "control_prior", ["pole"], POLE.tolist(), 1e-3, "model"))
    pids = ["v1", "v2", "v3", "v4"]
    for pid in pids:
        t = taken[pid]
        az, el = sun.position(LAT, LON, t["local"] + t["offset"])
        g.add_node(G.Node(f"tip/{pid}", "control_point", ["traced"], {"p": _shadow(az, el).tolist()}))
        g.add_factor(G.Factor(f"tip/{pid}/at", "control_prior", [f"tip/{pid}"], _shadow(az, el).tolist(), 0.02, "traced"))
        g.add_node(G.Node(f"sun/{pid}", "sun", ["free"], {"v": [180.0, 30.0]}))
        g.add_factor(G.Factor(f"shadow/{pid}", "sun_direction", ["heading", f"sun/{pid}", "pole", f"tip/{pid}"], {},
                              0.005, "shadow"))
    built = sky.add_time(g, {p: taken[p] for p in pids}, [s for s in ss if set(s["photos"]) <= set(pids)])
    for day, node in built["days"].items():
        g.add_factor(G.Factor(f"date/{day}", "declination_prior", [node], {"date": day}, 0.4, "EXIF date",
                              kind="prior"))
    assert len(built["clocks"]) == 2 and len(built["days"]) == 2
    hs = A.solve_hypotheses(g)
    best = max((h for h in hs if h.status == "active"), key=lambda h: h.support)
    first, second = (f"choice/clock/{s['id']}" for s in ss[:2])
    assert best.assignment[first] == "+0h" and best.assignment[second] == "+0h"
