"""The sun in the graph as spherical astronomy writes it (spec "Sun and time"; contract ``factor-graph`` 1.1).

    sky.register()                                   # done by document.register_all
    g.add_node(Node("latitude", "latitude", ["free"], {"v": [45.0]}))
    g.add_factor(Factor("sky/v1", "sun_angles", ["sun/v1", "latitude", "day/1", "h/v1"], {}, 0.01, "astronomy"))

- ``latitude`` (one per project), ``declination`` (one per day), ``hour_angle`` (one per photo): degrees.
- ``sun_angles``: a ``sun`` node's azimuth and elevation are those of (latitude, declination, hour angle). Shadows
  reach the ``sun`` node through ``sun_direction`` (with the heading); no longitude, time zone or date enters.
- ``hour_clock``: a photo's hour angle from its clock's reading, the clock's error and the place's longitude, with
  the equation of time. Only where the clock is used.
- ``geo_latitude``: the latitude is the place's, where the place is a node.
- ``declination_prior``: the declination on a date; its sigma is the date's doubt (``DEGREES_PER_DAY`` a day).
- ``clock_link``: one body's clock across a session change; a whole-hour step is a ``choice`` of ``clock_link``s.

What comes out by itself: one declination is two dates (``sun.dates_for``); (latitude, declination) and their
mirror fit one photo alike, and two photos at different times tell them apart; a clock off by whole hours and a
longitude off by 15 degrees an hour cannot be told apart until the longitude is held.
"""

from __future__ import annotations

import numpy as np

from tools.factorgraph import graph as G
from tools.factorgraph import sun

#: the declination's change in a day at most (near the equinoxes), degrees: a date known to n days is a sigma of
#: about n times this
DEGREES_PER_DAY = 0.4


def _wrap(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _sun_angles_fn(f):
    def err(vals):
        ae, phi, dec, h = vals
        az, el = sun.angles(float(phi[0]), float(dec[0]), float(h[0]))
        return np.array([_wrap(float(ae[0]) - az) * np.cos(np.radians(el)), float(ae[1]) - el])
    return G.numeric_factor(err, ("sun", "latitude", "declination", "hour_angle"))


def _hour_clock_fn(f):
    when = f.measurement["when"]
    sun.parse_time(when)

    def err(vals):
        h, clk, geo = vals
        return np.array([_wrap(float(h[0]) - sun.hour_angle(float(geo[1]), when, float(clk[0])))])
    return G.numeric_factor(err, ("hour_angle", "clock", "geo"))


def _geo_latitude_fn(f):
    def err(vals):
        return np.array([float(vals[0][0]) - float(vals[1][0])])
    return G.numeric_factor(err, ("latitude", "geo"))


def _declination_prior_fn(f):
    m = f.measurement
    dec = sun.declination(m["date"]) if "date" in m else float(m["degrees"])

    def err(vals):
        return np.array([float(vals[0][0]) - dec])
    return G.numeric_factor(err, ("declination",))


def _latitude_prior_fn(f):
    phi = float(f.measurement)

    def err(vals):
        return np.array([float(vals[0][0]) - phi])
    return G.numeric_factor(err, ("latitude",))


def _clock_link_fn(f):
    step = float(f.measurement)

    def err(vals):
        return np.array([float(vals[1][0]) - float(vals[0][0]) - step])
    return G.numeric_factor(err, ("clock", "clock"))


def register() -> None:
    from tools.factorgraph import place  # noqa: F401  (the sun node and sun_direction)

    for name in ("latitude", "declination", "hour_angle"):
        G.register_node_type(name, 1, step=1e-5)
    G.register_factor_type("sun_angles", _sun_angles_fn, 2)
    G.register_factor_type("hour_clock", _hour_clock_fn, 1)
    G.register_factor_type("geo_latitude", _geo_latitude_fn, 1, default_kind="prior")
    G.register_factor_type("declination_prior", _declination_prior_fn, 1, default_kind="prior")
    G.register_factor_type("clock_link", _clock_link_fn, 1, default_kind="prior")
    G.register_factor_type("latitude_prior", _latitude_prior_fn, 1, default_kind="prior")


#: the declination's range over a year, degrees
DECLINATION_MAX = 23.44
#: a profile's step in latitude, degrees, and the 95 % level of a one-number profile (half chi-square(1) at 95 %)
LATITUDE_STEP = 2.0
PROFILE_95 = 0.5 * 3.841458820694124


def _held(graph: G.Graph, lat: float, assignment, max_iterations: int, start: dict | None):
    import copy

    g = copy.deepcopy(graph)
    g.add_factor(G.Factor("profile/latitude", "latitude_prior", ["latitude"], float(lat), 1e-3,
                          "the profile's latitude", kind="prior"))
    for n in g.nodes.values():
        if n.type == "latitude":
            n.value = {"v": [float(lat)]}
    if start:
        for nid, v in start.items():
            if nid in g.nodes and nid != "latitude":
                g.nodes[nid].value = v
    sol = G.solve(g, max_iterations=max_iterations, marquardt=True, assignment=assignment)
    out = [(nid, float(sol.estimates[nid]["v"][0])) for nid, n in g.nodes.items() if n.type == "declination"]
    wild = [(nid, d) for nid, d in out if abs(d) > DECLINATION_MAX]
    if wild:            # the year's bound, held where the solve would leave it
        for nid, d in wild:
            g.add_factor(G.Factor(f"profile/{nid}", "declination_prior", [nid],
                                  {"degrees": float(np.sign(d) * DECLINATION_MAX)}, 1e-3, "the year's bound",
                                  kind="prior"))
            g.nodes[nid].value = {"v": [float(np.sign(d) * DECLINATION_MAX)]}
        sol = G.solve(g, max_iterations=max_iterations, marquardt=True, assignment=assignment)
    return sol


def latitude_interval(graph: G.Graph, *, assignment=None, step: float = LATITUDE_STEP,
                      max_iterations: int = 200) -> dict:
    """The latitude's profile: the graph solved with the latitude held at each ``step`` from -88 to 88 degrees
    (each declination kept within the year's range), walked out from the equator both ways so each solve starts
    from its neighbour's. ``{"samples": [{"latitude", "cost"}], "best", "interval": [lo, hi] | None, "north",
    "south"}``: the interval is every latitude within the 95 % level of the best, and ``north``/``south`` whether
    any of it lies there (a hemisphere the evidence keeps). A latitude the shadows only bound comes out as an
    interval, never as one number with a sigma it does not have."""
    lats = np.arange(-88.0, 88.0 + 1e-9, step)
    costs = {}
    for side in (lats[lats >= 0], lats[lats < 0][::-1]):
        start = None
        for lat in side:
            sol = _held(graph, float(lat), assignment, max_iterations, start)
            costs[float(lat)] = float(sol.cost)
            start = {nid: {k: np.asarray(v).tolist() for k, v in e.items() if k in ("v", "p", "R", "c")}
                     for nid, e in sol.estimates.items()}
    samples = [{"latitude": k, "cost": costs[k]} for k in sorted(costs)]
    best = min(samples, key=lambda r: r["cost"])
    near = [r["latitude"] for r in samples if r["cost"] - best["cost"] <= PROFILE_95]
    return {"samples": samples, "best": best["latitude"], "interval": [min(near), max(near)],
            "north": any(x > 0 for x in near), "south": any(x < 0 for x in near)}


#: a clock's drift sigma by its kind (camera-evidence 1.2 ``taken.clock``), seconds
DRIFT_S = {"phone": 1.0, "camera": 300.0, "unknown": 600.0}
#: whole-hour candidates of a clock whose offset was stated or read from GPS, and of one whose offset is assumed
#: (every zone, UTC-12 to UTC+14)
HOURS_STATED = (-1, 0, 1)
HOURS_ASSUMED = tuple(range(-12, 15))


def add_time(graph: G.Graph, taken: dict, sessions: list, *, geo: str = "geo", latitude: str = "latitude",
             sun_of=lambda pid: f"sun/{pid}", sigma_deg: float = 0.01) -> dict:
    """The time evidence of camera-evidence 1.2 into the graph: per session a ``clock`` node and a ``choice`` of its
    whole-hour candidates (a ``clock_prior`` each, its sigma the clock kind's drift); a later session of one body
    linked to the one before by whole-hour ``clock_link`` candidates; per photo an ``hour_angle``, its
    ``hour_clock`` and its sun's ``sun_angles``; per local date a ``declination``. ``taken``: ``{photo: taken}``;
    the ``sun`` nodes (``sun_of(photo)``), ``geo`` and ``latitude`` must be in the graph. Returns ``{"clocks":
    {session: node}, "days": {date: node}, "hours": {photo: node}}``."""
    out = {"clocks": {}, "days": {}, "hours": {}}
    by_body: dict = {}
    for s in sessions:
        by_body.setdefault(s["body"], []).append(s)
    for body, ss in by_body.items():
        for k, sess in enumerate(ss):
            first = taken[sess["photos"][0]]
            clk = f"clock/{sess['id']}"
            graph.add_node(G.Node(clk, "clock", [f"{body}'s clock, session {sess['id']} ({sess['why']})"],
                                  {"v": [0.0]}))
            out["clocks"][sess["id"]] = clk
            ch = f"choice/{clk}"
            if k == 0:
                hours = HOURS_ASSUMED if first["offsetFrom"] == "assumed" else HOURS_STATED
                graph.choices[ch] = ([f"{first['clock']} clock, offset {first['offsetFrom']}"], {
                    "kind": "clock", "per": clk, "values": [{"id": f"{h:+d}h", "prior": 1.0 / len(hours)}
                                                           for h in hours]})
                for h in hours:
                    graph.add_factor(G.Factor(f"{clk}/{h:+d}h", "clock_prior", [clk], -3600.0 * h,
                                              DRIFT_S[first["clock"]], f"a {first['clock']} clock {h:+d} h off",
                                              kind="prior", when={ch: f"{h:+d}h"}))
            else:
                prev = f"clock/{ss[k - 1]['id']}"
                graph.choices[ch] = ([f"a session change: {sess['why']}"], {
                    "kind": "clock", "per": clk, "values": [{"id": f"{h:+d}h", "prior": 1.0 / len(HOURS_STATED)}
                                                           for h in HOURS_STATED]})
                for h in HOURS_STATED:
                    graph.add_factor(G.Factor(f"{clk}/link{h:+d}h", "clock_link", [prev, clk], -3600.0 * h,
                                              DRIFT_S[first["clock"]], f"{sess['startsBecause']}: {h:+d} h",
                                              kind="prior", when={ch: f"{h:+d}h"}))
            for pid in sess["photos"]:
                t = taken[pid]
                day = t["local"][:10]
                if day not in out["days"]:
                    dnode = f"day/{day}"
                    if dnode not in graph.nodes:
                        graph.add_node(G.Node(dnode, "declination", ["free: one per day"], {"v": [0.0]}))
                    out["days"][day] = dnode
                when = t["local"] + (t.get("offset") or "+00:00")
                hnode = f"h/{pid}"
                graph.add_node(G.Node(hnode, "hour_angle", ["free: one per photo"], {"v": [0.0]}))
                out["hours"][pid] = hnode
                graph.add_factor(G.Factor(f"time/{pid}", "hour_clock", [hnode, clk, geo], {"when": when}, sigma_deg,
                                          t["source"], kind="prior"))
                graph.add_factor(G.Factor(f"sky/{pid}", "sun_angles", [sun_of(pid), latitude, out["days"][day], hnode],
                                          {}, sigma_deg, "spherical astronomy", kind="prior"))
    return out


register()
