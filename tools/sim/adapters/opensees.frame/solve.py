"""The frame under load, solved by OpenSees (https://opensees.berkeley.edu), through OpenSeesPy
(https://github.com/zhuminjie/OpenSeesPy). OpenSeesPy is not open source: it is free for research,
education and internal use, and its licence asks a commercial redistributor for a licence of their
own (see the README of lite-step's tools). It is installed by uv on the computer that runs this, never
shipped with Ginnung.

An adapter: it reads what the runner put in ``in/`` (the scenario, and the model's beams, columns
and members as lines with stiffness), has OpenSees solve it, and writes the result to ``out/`` in the
same items as the built-in ``ginnung.frame``, so the same scenario plays the same way from either.

It is started with the run folder as its working directory, and that is all it is given.
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import openseespy.opensees as ops

G_M_S2 = 9.81
STATIONS, FORCE_STATIONS, STEPS = 9, 17, 10
# The diagrams: id, quantity, unit, the member's cross axis each is drawn along, and the side.
FORCES = (("n", "force", "kN", "z", 1), ("vy", "force", "kN", "y", 1), ("vz", "force", "kN", "z", 1),
          ("my", "moment", "kNm", "z", -1), ("mz", "moment", "kNm", "y", -1))
CASE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,30}")
ON_AXIS_M = 1.0e-4          # a node nearer than this to a member's axis is on it
#: A rigid arm is this many times as stiff as the member it ties a joint to.
RIGID = 1.0e6
MERGE_M = 0.02              # a point load this near a node of its member acts on that node
POINT_REACH_M = 0.5         # farther than this from its member's axis a point load is refused
SHORTEST_STRETCH_M = 1.0e-3  # a line load covers at least this much of its member
SIDEWAYS_SAID_N = 50.0      # the supports' summed sideways force is said in words from this much on


def refuse(path: str, reason: str) -> None:
    sys.exit(f"{path}: {reason}")


def write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(array, dtype="<f4"))


# ------------------------------------------------------------------------------- the scenario

def member(frame: dict, name: str, path: str) -> dict:
    for m in frame["members"]:
        if name in (m["ref"], m["globalId"]):
            return m
    refuse(path, f"the frame has no member '{name}'")


def direction(load: dict, path: str, key: str = "direction", default=(0.0, 0.0, -1.0)) -> np.ndarray:
    """Which way a load pushes (or a moment turns), as a unit vector in the model's axes: downward unless it says."""
    if key not in load:
        return np.array(default, dtype=float)
    way = np.array(load[key], dtype=float)
    length = float(np.linalg.norm(way))
    if way.shape != (3,) or not math.isfinite(length) or length < 1e-9:
        what = "which way the load pushes" if key == "direction" else "the axis it turns about"
        refuse(f"{path}.{key}", f"has no length: say {what}, as [x, y, z] in the model's axes")
    return way / length


def on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple:
    run = b - a
    t = float(np.clip((p - a) @ run / (run @ run), 0.0, 1.0))
    return a + t * run, t


def reach(m: dict, said, start: np.ndarray, end: np.ndarray, path: str, what: str) -> tuple:
    """The point of a member's line from ``start`` to ``end`` nearest to a point a scenario said, and how
    far along (0 to 1); refused at ``path`` when the point lies farther than POINT_REACH_M from the axis."""
    point = np.array(said, dtype=float)
    on, t = on_segment(point, start, end)
    off = float(np.linalg.norm(on - point))
    if not off <= POINT_REACH_M:
        a, b = m["axis"]
        refuse(path, f"is {off:.2f} m from the axis of {m['ref']}, which runs from "
               f"[{a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}] to [{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}]: {what} lies within {POINT_REACH_M} m of its member's axis")
    return on, t


def line_loads(frame: dict, listed: list, path: str) -> dict:
    """Line loads by member ref, as stretches ``(s1, s2, q1, q2)``: metres along the member's own axis and
    N/m in the model's axes at each end, from a list that names members by ref or GlobalId."""
    loads: dict = {}
    for i, load in enumerate(listed):
        at = f"{path}[{i}]"
        m = member(frame, load["member"], f"{at}.member")
        start, end = np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float)
        real = float(np.linalg.norm(end - start))
        way = direction(load, at)
        s1 = reach(m, load["from_m"], start, end, f"{at}.from_m", "where a line load starts")[1] * real if "from_m" in load else 0.0
        s2 = reach(m, load["to_m"], start, end, f"{at}.to_m", "where a line load ends")[1] * real if "to_m" in load else real
        q1 = float(load["n_per_m"]) * way
        q2 = float(load.get("n_per_m_to", load["n_per_m"])) * way
        if abs(s2 - s1) < SHORTEST_STRETCH_M:
            refuse(f"{at}.to_m", f"lies where the load starts along {m['ref']}: a line load covers at least {SHORTEST_STRETCH_M * 1000:g} mm of its member")
        if s2 < s1:
            s1, s2, q1, q2 = s2, s1, q2, q1
        if np.any(q1) or np.any(q2):
            loads.setdefault(m["ref"], []).append((s1, s2, q1, q2))
    return loads


def point_loads(frame: dict, listed: list, path: str) -> list:
    """Point loads as ``(member ref, the point of its line they act on, the force and moment: N and Nm)``."""
    nodes = np.array(frame["nodes"], dtype=float)
    points = []
    for i, load in enumerate(listed):
        m = member(frame, load["member"], f"{path}[{i}].member")
        # Refused by its distance from the member's axis; it acts where the member's chain of joints
        # passes nearest, the line its node is added on (the same as the axis but where a joint lies off it).
        reach(m, load["at_m"], np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float), f"{path}[{i}].at_m", "a point load")
        on, _t = on_segment(np.array(load["at_m"], dtype=float), nodes[m["nodes"][0]], nodes[m["nodes"][-1]])
        points.append((m["ref"], on, np.concatenate([float(load["n"]) * direction(load, f"{path}[{i}]"), np.zeros(3)])))
    return points


def point_moments(frame: dict, listed: list, path: str) -> list:
    """Moments at a point as ``(member ref, the point of its line they act on, no force and the moment in Nm)``."""
    nodes = np.array(frame["nodes"], dtype=float)
    points = []
    for i, load in enumerate(listed):
        m = member(frame, load["member"], f"{path}[{i}].member")
        # Refused by its distance from the member's axis; it acts where the member's chain of joints
        # passes nearest, the line its node is added on (the same as the axis but where a joint lies off it).
        reach(m, load["at_m"], np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float), f"{path}[{i}].at_m", "a point moment")
        on, _t = on_segment(np.array(load["at_m"], dtype=float), nodes[m["nodes"][0]], nodes[m["nodes"][-1]])
        points.append((m["ref"], on, np.concatenate([np.zeros(3), float(load["nm"]) * direction(load, f"{path}[{i}]", "about", None)])))
    return points


def place_point_loads(frame: dict, cases: list) -> tuple:
    """The frame with a node wherever a case's point load or point moment acts, and each case's ``nodes``
    filled in: the force and moment on a node (six numbers), by node. Nodes are only added, so every node
    the frame had keeps its number. Also says which kinds of them fall between two diagram stations."""
    nodes = [list(n) for n in frame["nodes"]]
    chains = {m["ref"]: list(m["nodes"]) for m in frame["members"]}
    axes = {m["ref"]: (np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float)) for m in frame["members"]}
    between = set()
    for case in cases:
        case["nodes"] = {}
        for ref, on, load in case["points"]:
            if not np.any(load):
                continue
            chain = chains[ref]
            a, b = np.array(nodes[chain[0]]), np.array(nodes[chain[-1]])
            node = next((n for n in chain if np.linalg.norm(np.array(nodes[n]) - on) <= MERGE_M), None)
            if node is None:
                along = [on_segment(np.array(nodes[n]), a, b)[1] for n in chain]
                nodes.append([round(float(v), 6) for v in on])
                node = len(nodes) - 1
                chain.insert(int(np.searchsorted(along, on_segment(on, a, b)[1])), node)
            case["nodes"][node] = case["nodes"].get(node, np.zeros(6)) + load
            start, end = axes[ref]
            station = on_segment(on, start, end)[1] * (FORCE_STATIONS - 1)
            if abs(station - round(station)) * float(np.linalg.norm(end - start)) / (FORCE_STATIONS - 1) > 1e-3:
                between.add("load" if np.any(load[:3]) else "moment")
    return {**frame, "nodes": nodes, "members": [{**m, "nodes": chains[m["ref"]]} for m in frame["members"]]}, between


def load_cases(frame: dict, inputs: dict) -> tuple:
    """The scenario's loads as cases ``[{id, title, self_weight, loads, points}]`` and combinations
    ``[{id, title, factors: [(case index, factor)]}]``. The plain form is the one case ``load``."""
    if "cases" not in inputs:
        if "combinations" in inputs:
            refuse("inputs.combinations", "combinations add up load cases, and the scenario names none (inputs.cases)")
        return [{"id": "load", "title": "Load", "self_weight": bool(inputs.get("self_weight", True)),
                 "loads": line_loads(frame, inputs.get("line_loads", []), "inputs.line_loads"),
                 "points": point_loads(frame, inputs.get("point_loads", []), "inputs.point_loads")
                 + point_moments(frame, inputs.get("point_moments", []), "inputs.point_moments")}], []
    for key in ("self_weight", "line_loads", "point_loads", "point_moments"):
        if key in inputs:
            refuse(f"inputs.{key}", "the scenario names load cases: say each load in its case, not beside them")
    seen: dict = {}

    def named(entry: dict, path: str) -> str:
        if not CASE_ID.fullmatch(entry["id"]):
            refuse(f"{path}.id", "must be a-z, 0-9, - and _, starting with a letter or a digit, at most 31 long")
        if entry["id"] in seen:
            refuse(f"{path}.id", "used twice")
        seen[entry["id"]] = len(seen)
        return entry["id"]

    cases = []
    for i, case in enumerate(inputs["cases"]):
        path = f"inputs.cases[{i}]"
        cid = named(case, path)
        loads = line_loads(frame, case.get("line_loads", []), f"{path}.line_loads")
        points = (point_loads(frame, case.get("point_loads", []), f"{path}.point_loads")
                  + point_moments(frame, case.get("point_moments", []), f"{path}.point_moments"))
        own = bool(case.get("self_weight", False))
        if not own and not loads and not any(np.any(load) for _ref, _on, load in points):
            refuse(path, "this case holds no load: give it line_loads, point_loads, point_moments, or self_weight true")
        cases.append({"id": cid, "title": (case.get("title") or "").strip() or cid, "self_weight": own, "loads": loads, "points": points})
    index = dict(seen)
    combos = []
    for i, combo in enumerate(inputs.get("combinations", [])):
        path = f"inputs.combinations[{i}]"
        cid = named(combo, path)
        used, factors = set(), []
        for k, part in enumerate(combo["factors"]):
            if part["case"] not in index:
                refuse(f"{path}.factors[{k}].case", f"there is no case '{part['case']}'; the cases are: {', '.join(index)}")
            if part["case"] in used:
                refuse(f"{path}.factors[{k}].case", "named twice: give the case one factor")
            used.add(part["case"])
            factors.append((index[part["case"]], float(part["factor"])))
        combos.append({"id": cid, "title": (combo.get("title") or "").strip() or cid, "factors": factors})
    return cases, combos


def member_lengths(m: dict, real: float) -> list:
    """A member's lengths, ``(s1, s2, section)`` along its own axis: one, unless frame.json states ``sections``."""
    mid = {key: m[key] for key in ("areaM2", "iyM4", "izM4", "jM4")}
    stated = m.get("sections") or []
    if not stated:
        return [(0.0, real, mid)]
    whole = float(stated[-1]["toM"]) or real
    return [(float(p["fromM"]) / whole * real, float(p["toM"]) / whole * real, p) for p in stated]


def laid(stretches: list, s_lo: float, s_hi: float, scale: float) -> list:
    """The part of a member's line loads that lies on one piece of it, from ``s_lo`` to ``s_hi`` along the
    member's own axis, as ``(x1, x2, w1, w2)``: metres from the piece's start along the line it is analysed
    as (``scale`` times as long as the member) and N/m there, in the model's axes."""
    out = []
    for s1, s2, q1, q2 in stretches:
        lo, hi = max(s1, s_lo), min(s2, s_hi)
        if hi - lo <= 1e-12:
            continue
        at = lambda s, s1=s1, s2=s2, q1=q1, q2=q2: q1 + (q2 - q1) * ((s - s1) / (s2 - s1))   # noqa: E731
        out.append(((lo - s_lo) * scale, (hi - s_lo) * scale, at(lo) / scale, at(hi) / scale))
    return out


# --------------------------------------------------------------------------------- OpenSees

class Model:
    """One load case in OpenSees: its nodes by name, and its elements."""

    def __init__(self) -> None:
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        self.tags: dict = {}
        self.at: dict = {}
        self.elements = 0
        self.loads: list = []          # (element, its axes, its length, x1, x2, w1, w2): w in N/m, the model's axes

    def node(self, name: str, point) -> str:
        self.tags[name] = len(self.tags) + 1
        self.at[name] = np.array(point, dtype=float)
        ops.node(self.tags[name], *(float(v) for v in point))
        return name

    def beam(self, i: str, j: str, e: float, g: float, section: dict, z_hint, stiffer: float = 1.0) -> tuple:
        """An elastic beam from node ``i`` to node ``j``, whose local z lies in the plane of its axis and
        ``z_hint`` (OpenSees' vecxz). Returns its tag, its axes (rows x, y, z) and its length."""
        run = self.at[j] - self.at[i]
        length = float(np.linalg.norm(run))
        x = run / length
        y = np.cross(np.array(z_hint, dtype=float), x)
        if np.linalg.norm(y) < 1e-6:                  # an arm along the member's z: any other plane will do
            y = np.cross([1.0, 0.0, 0.0] if abs(x[0]) < 0.9 else [0.0, 1.0, 0.0], x)
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        self.elements += 1
        tag = self.elements
        ops.geomTransf("Linear", tag, *(float(v) for v in z))
        ops.element("elasticBeamColumn", tag, self.tags[i], self.tags[j], stiffer * section["areaM2"], e, g,
                    stiffer * section["jM4"], stiffer * section["iyM4"], stiffer * section["izM4"], tag)
        return tag, np.array([x, y, z]), length


#: Three Gauss points: exact for what a beam does under an even load that starts anywhere along it.
GAUSS = np.polynomial.legendre.leggauss(3)


def element_load(tag: int, axes: np.ndarray, length: float, x1: float, x2: float, w1: np.ndarray, w2: np.ndarray) -> None:
    """A load from ``x1`` to ``x2`` along an element (metres from its start): ``w1`` N/m at ``x1``, changing
    evenly to ``w2`` at ``x2``, in the model's axes. OpenSees' 3D beams take an even load over part of
    their length (``-beamUniform Wy Wz Wx aOverL bOverL``) and none that varies. A varying load is the
    even load ``w1`` and its growth ``k (x - x1)``, and the growth is the sum, over every ``xi`` from ``x1``
    to ``x2``, of an even load ``k dxi`` from ``xi`` to ``x2``. What a beam does under an even load from
    ``xi`` to its end is a polynomial of at most the fourth degree in ``xi``: three Gauss points sum it exactly."""
    lo, hi = max(0.0, x1), min(x2, length)
    if hi - lo <= 1e-12:
        return
    first = axes @ w1                                  # the model's axes to the element's own (x, y, z)
    growth = (axes @ w2 - first) / (x2 - x1)
    if np.any(first):
        ops.eleLoad("-ele", tag, "-type", "-beamUniform", float(first[1]), float(first[2]), float(first[0]), lo / length, hi / length)
    if np.any(growth):
        for g, weight in zip(*GAUSS):
            xi = lo + (g + 1.0) / 2.0 * (hi - lo)
            part = growth * (hi - lo) * weight / 2.0
            ops.eleLoad("-ele", tag, "-type", "-beamUniform", float(part[1]), float(part[2]), float(part[0]), xi / length, hi / length)


def analyse(frame: dict, loads: dict, self_weight: bool, node_loads: dict) -> dict:
    """One load case, solved by OpenSees. Per member ``stations`` (STATIONS, 6): translation and rotation
    in the model's axes, and ``forces`` (FORCE_STATIONS, 5): n, vy, vz (N), my, mz (Nm) in the member's
    own axes; and what every support carries (N, the model's axes)."""
    nodes = np.array(frame["nodes"], dtype=float)
    model = Model()
    for i, p in enumerate(nodes):
        model.node(f"n{i}", p)
    for s in frame["supports"]:
        ops.fix(model.tags[f"n{s['node']}"], 1, 1, 1, 1, 1, 1)
    read: dict = {}            # per member: the (element, end) each force station is read at, the node of each station
    for k, m in enumerate(frame["members"]):
        e, g = m["eNPerM2"], m["gNPerM2"]
        real = float(np.linalg.norm(np.array(m["axis"][1]) - np.array(m["axis"][0])))
        lengths = member_lengths(m, real)
        # A member is analysed on its own axis. Each node of its chain acts on it at the foot of the
        # perpendicular from the node to that axis; a node off the axis (a column under a beam that lies
        # to one side of it) is tied to its foot by a rigid arm: an elastic beam RIGID times as stiff as
        # the member, as in the PyNite adapter. (OpenSees' rigidLink ties one node to one other, and a
        # joint may be held by a support or reached by arms from several members.)
        start, along = np.array(m["axis"][0], dtype=float), np.array(m["x"], dtype=float)
        on_axis = [start + float((nodes[n] - start) @ along) * along for n in m["nodes"]]
        # A node this near the axis is on it: frame.json holds six decimals, not the axis itself.
        on_axis = [nodes[n] if np.linalg.norm(foot - nodes[n]) < ON_AXIS_M else foot for n, foot in zip(m["nodes"], on_axis)]
        places: list = []              # the places along the axis where joints act: [point, node, [frame nodes there]]
        for n, foot in zip(m["nodes"], on_axis):
            if not places or np.linalg.norm(foot - places[-1][0]) >= 1e-6:
                places.append([foot, None, []])
            places[-1][2].append(n)
        for i, place in enumerate(places):
            there = [n for n in place[2] if np.linalg.norm(nodes[n] - place[0]) < 1e-9]
            place[1] = f"n{there[0]}" if there else model.node(f"f{k}_{i}", place[0])
            for n in place[2]:
                if f"n{n}" != place[1]:
                    model.beam(f"n{n}", place[1], e, g, lengths[0][2], m["z"], stiffer=RIGID)
        # A member weighs what its own geometry does, and a line load is said per metre of it. The line
        # it is analysed as may be longer or shorter (a column runs on to the axis of the beam it
        # carries), so both are laid along that line, stretched to it: the sum is the element's weight
        # and the load on its own length, whatever the joints did to its ends. So are its lengths.
        run = sum(float(np.linalg.norm(q[0] - p[0])) for p, q in zip(places[:-1], places[1:]))
        if run < MERGE_M:
            refuse("frame", f"{m['ref']} has no length along its own axis between its joints")
        scale = run / real
        # The line is cut at every joint, where a length of another section starts, and at every station
        # the result is read at. OpenSees says what a beam does at its ends: with a node at every
        # station, every number of the result is one that OpenSees computed.
        a_axis, b_axis = np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float)
        at_station = [float(np.clip((a_axis + (b_axis - a_axis) * s / (FORCE_STATIONS - 1) - places[0][0]) @ along, 0.0, run))
                      for s in range(FORCE_STATIONS)]
        wanted = [s1 * scale for s1, _s2, _sec in lengths[1:]] + at_station
        reached, cuts = 0.0, [(0.0, places[0][1])]
        for i, (a, b) in enumerate(zip(places[:-1], places[1:])):
            if float((b[0] - a[0]) @ along) < 0:
                refuse("frame", f"{m['ref']}: its joints do not follow one another along its axis")
            gap = float(np.linalg.norm(b[0] - a[0]))
            for c, t in enumerate(sorted({round(t, 9) for t in wanted if reached + 1e-6 < t < reached + gap - 1e-6})):
                cuts.append((t, model.node(f"c{k}_{i}_{c}", a[0] + (b[0] - a[0]) * ((t - reached) / gap))))
            reached += gap
            cuts.append((reached, b[1]))
        stretches = loads.get(m["ref"], [])
        pieces = []
        for (lo, a_node), (hi, b_node) in zip(cuts[:-1], cuts[1:]):
            middle = (lo + hi) / 2.0 / scale
            s = next((s for s, (s1, s2, _sec) in enumerate(lengths) if s1 - 1e-9 <= middle <= s2 + 1e-9), len(lengths) - 1)
            tag, axes, length = model.beam(a_node, b_node, e, g, lengths[s][2], m["z"])
            # The member's own cross axes, as OpenSees takes them from vecxz. A joint counted as on the axis
            # may lie up to ON_AXIS_M beside it, at either end: the piece then leans by that much.
            lean = 1e-6 + 2.0 * ON_AXIS_M / length
            if not (np.allclose(axes[1], m["y"], atol=lean) and np.allclose(axes[2], m["z"], atol=lean)):
                refuse("frame", f"{m['ref']}: its cross axes could not be given to OpenSees as the model states them")
            own_weight = m["densityKgPerM3"] * lengths[s][2]["areaM2"] * G_M_S2 if self_weight else 0.0
            weight = [(0.0, real, np.array([0.0, 0.0, -own_weight]), np.array([0.0, 0.0, -own_weight]))] if own_weight else []
            for x1, x2, w1, w2 in laid([*stretches, *weight], lo / scale, hi / scale, scale):
                model.loads.append((tag, axes, length, x1, x2, w1, w2))
            pieces.append(tag)
        # A station reads the cut nearest to it. A force station that falls on a cut holds the value just
        # beyond it, at the start of the piece that begins there; the last cut has the end of the last piece.
        nearest = [min(range(len(cuts)), key=lambda c, t=t: abs(cuts[c][0] - t)) for t in at_station]
        read[m["ref"]] = {"forces": [(pieces[c], 0) if c < len(pieces) else (pieces[-1], 1) for c in nearest],
                          "stations": [cuts[c][1] for c in nearest[::(FORCE_STATIONS - 1) // (STATIONS - 1)]]}
    ops.timeSeries("Constant", 1)
    ops.pattern("Plain", 1, 1)
    for load in model.loads:
        element_load(*load)
    for node, load in node_loads.items():
        if np.any(load):
            ops.load(model.tags[f"n{node}"], *(float(v) for v in load))
    ops.system("UmfPack")
    ops.numberer("RCM")
    ops.constraints("Plain")
    ops.integrator("LoadControl", 1.0)
    ops.algorithm("Linear")
    ops.analysis("Static")
    if ops.analyze(1) != 0:
        refuse("frame", "OpenSees could not solve the frame: it is a mechanism, or a member has no stiffness (what OpenSees said is above)")
    moved = np.array([ops.nodeDisp(t) for t in model.tags.values()], dtype=float)
    if not np.all(np.isfinite(moved)) or np.abs(moved[:, :3]).max() > 1.0e3:
        refuse("frame", "OpenSees could not solve the frame: it moves without bound, so something in it is free to (a mechanism)")
    ops.reactions()

    stations, forces = {}, {}
    for m in frame["members"]:
        plan = read[m["ref"]]
        inner = np.zeros((FORCE_STATIONS, 5))
        for s, (tag, end) in enumerate(plan["forces"]):
            f = ops.eleResponse(tag, "localForce")
            # OpenSees gives the forces its nodes put on an element's ends, in the element's axes. At the
            # start that is what the part before puts on the part beyond; at the far end the element is the
            # part before, and they turn round. Its moment about z is positive where it stretches +y,
            # this contract's where it stretches -y.
            inner[s] = (-f[0], f[1], f[2], f[4], -f[5]) if end == 0 else (f[6], -f[7], -f[8], -f[10], f[11])
        forces[m["ref"]] = inner
        stations[m["ref"]] = np.array([ops.nodeDisp(model.tags[n]) for n in plan["stations"]], dtype=float)
    reactions = {s["node"]: [float(v) for v in ops.nodeReaction(model.tags[f"n{s['node']}"])[:3]] for s in frame["supports"]}
    return {"stations": stations, "forces": forces, "reactionsN": reactions}


def combine(solved: list) -> dict:
    """Solutions added up with factors: the method is linear, so the sum is the solution of the summed loads."""
    first = solved[0][1]
    return {"stations": {ref: sum(f * s["stations"][ref] for f, s in solved) for ref in first["stations"]},
            "forces": {ref: sum(f * s["forces"][ref] for f, s in solved) for ref in first["forces"]},
            "reactionsN": {n: [sum(f * s["reactionsN"][n][i] for f, s in solved) for i in range(3)] for n in first["reactionsN"]}}


# ------------------------------------------------------------------------------------ the result

def steps(whole: np.ndarray) -> list:
    """One case's frames: the whole answer grown from nothing in STEPS steps."""
    return [whole * step / STEPS for step in range(STEPS + 1)]


def member_reactions(frame: dict, reactions: dict) -> tuple:
    """The vertical force the support under each member carries (N, positive where the support pushes
    up), and whether any support is shared. A support several members stand on is shared out evenly."""
    standing: dict = {}
    for m in frame["members"]:
        for node in set(m["nodes"]) & set(reactions):
            standing[node] = standing.get(node, 0) + 1
    carried = []
    for m in frame["members"]:
        own = sorted(set(m["nodes"]) & set(reactions))
        if own:
            carried.append({"member": m, "n": sum(reactions[node][2] / standing[node] for node in own),
                            "at": [round(float(v), 3) for v in frame["nodes"][own[0]]]})
    return carried, any(count > 1 for count in standing.values())


def main() -> None:
    started = time.perf_counter()
    run = Path.cwd()
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    frame = json.loads((run / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    storeys = json.loads((run / "in" / "model" / "spaces.json").read_text(encoding="utf-8")).get("storeys", [])
    cases, combos = load_cases(frame, scenario["inputs"])
    frame, between_stations = place_point_loads(frame, cases)
    own = [analyse(frame, c["loads"], c["self_weight"], c["nodes"]) for c in cases]
    solved = own + [combine([(factor, own[i]) for i, factor in combo["factors"]]) for combo in combos]
    named = [{"id": c["id"], "title": c["title"], "frames": [i * (STEPS + 1), i * (STEPS + 1) + STEPS]}
             for i, c in enumerate(cases + combos)]

    out = run / "out"
    # One row per piece of geometry: every solid of a member bends as the member does.
    rows = [(part, m) for m in frame["members"] for part in m["parts"]]
    write_json(out / "bend" / "elements.json", [{"globalId": part, "axis": m["axis"]} for part, m in rows])
    events, carried, deflection = [], [], []
    largest, shared = 0.0, False
    for case, answer in zip(named, solved):
        full = np.stack([answer["stations"][m["ref"]] for _part, m in rows])
        for step, stored in enumerate(steps(full)):
            save(out / "bend" / f"{case['frames'][0] + step:05d}.npy", stored)
        moved = np.linalg.norm(full[..., :3], axis=-1)
        worst, worst_member = float(moved.max()), rows[int(np.argmax(moved.max(axis=1)))][1]
        span = float(np.linalg.norm(np.array(worst_member["axis"][1]) - np.array(worst_member["axis"][0])))
        largest = max(largest, worst)
        deflection += [round(worst * s / STEPS, 9) for s in range(STEPS + 1)]
        at_t, said = float(case["frames"][1]), f"{case['title']}: " if len(named) > 1 else ""
        events.append({"t": at_t, "kind": "deflection", "ref": worst_member["ref"],
                       "text": f"{said}{worst_member['ref']} moves most: {worst * 1000:.1f} mm" + (f", its length over {span / worst:.0f}" if worst > 0 else "")})
        on_supports, shared = member_reactions(frame, answer["reactionsN"])
        carried.append(on_supports)
        held = np.array(list(answer["reactionsN"].values()), dtype=float).sum(axis=0)
        events.append({"t": at_t, "kind": "reaction", "text": f"{said}the supports carry {round(held[2] / 1000, 1) + 0.0:.1f} kN in all"})
        sideways = math.hypot(float(held[0]), float(held[1]))
        if sideways >= SIDEWAYS_SAID_N:
            events.append({"t": at_t, "kind": "reaction", "text": f"{said}the supports hold {round(sideways, 3) / 1000:.1f} kN sideways"})
        for c in on_supports:
            ref, kn = c["member"]["ref"], round(c["n"] / 1000.0, 1) + 0.0      # as it is written: -0.04 is 0.0, and carried
            text = f"{ref} carries {kn:.1f} kN" if kn >= 0 else f"{ref} is held down with {-kn:.1f} kN: its support pulls"
            events.append({"t": at_t, "kind": "reaction", "ref": ref, "at": c["at"], "text": said + text})
    if shared:
        events.append({"t": 0.0, "kind": "assumed",
                       "text": "a support that several members stand on is shared out evenly between them in the reactions"})
    if "load" in between_stations:
        events.append({"t": 0.0, "kind": "assumed",
                       "text": f"a point load between two of a member's {FORCE_STATIONS} stations: the moment's peak under it is not drawn"})
    if "moment" in between_stations:
        events.append({"t": 0.0, "kind": "assumed",
                       "text": f"a point moment between two of a member's {FORCE_STATIONS} stations: its jump in the moment is drawn between them"})
    events += [{"t": 0.0, "kind": "assumed", "text": text} for text in frame["assumptions"]]
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    write_json(out / "summary.json", {"series": [
        {"id": "largest_deflection", "quantity": "displacement", "unit": "m", "v": deflection}]})

    write_json(out / "forces" / "elements.json", [{"globalId": m["globalId"], "axis": m["axis"], "y": m["y"], "z": m["z"]}
                                                    for m in frame["members"]])
    values = []
    for column, (name, quantity, unit, along, side) in enumerate(FORCES):
        low, high, at = 0.0, 0.0, 0
        for answer in solved:
            whole = np.stack([answer["forces"][m["ref"]][:, column] for m in frame["members"]]) / 1000.0
            for stored in steps(whole):
                stored = stored.astype("<f4")
                save(out / "forces" / name / f"{at:05d}.npy", stored)
                low, high, at = min(low, float(stored.min())), max(high, float(stored.max())), at + 1
        values.append({"id": name, "quantity": quantity, "unit": unit, "along": along, "side": side, "range": [low, high]})

    write_json(out / "reactions" / "elements.json", [c["member"]["globalId"] for c in carried[0]])
    low, high, at = 0.0, 0.0, 0
    for case in carried:
        for stored in steps(np.array([c["n"] / 1000.0 for c in case], dtype=np.float64)):
            stored = stored.astype("<f4")
            save(out / "reactions" / f"{at:05d}.npy", stored)
            low, high, at = min(low, float(stored.min())), max(high, float(stored.max())), at + 1
    reactions = {"id": "reactions", "kind": "field", "on": "element", "quantity": "force", "unit": "kN", "dtype": "<f4",
                 "scale": 1.0, "offset": 0.0, "elements": "reactions/elements.json", "range": [low, high]}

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
        "time": {"t0": 0.0, "dt": 1.0, "frames": len(named) * (STEPS + 1), "complete": True},
        "cases": named,
        "compression": "none", "grid": None,
        "items": [{"id": "bend", "kind": "displacement", "elements": "bend/elements.json", "stations": STATIONS,
                   "unit": "m", "range": [0.0, float(np.float32(largest)) * 1.000001 + 1e-12]},
                  {"id": "forces", "kind": "diagram", "elements": "forces/elements.json", "stations": FORCE_STATIONS, "values": values},
                  reactions,
                  {"id": "summary", "kind": "series", "file": "summary.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]})


if __name__ == "__main__":
    main()
