"""The frame under load, solved by CalculiX (https://www.calculix.de), Guido Dhondt's finite element
program. CalculiX is free software under the GNU General Public License (version 2 or later). This
adapter starts the person's own, unchanged ``ccx`` as a program of its own and reads what it prints:
the GPL asks nothing of a program that only runs another one. Shipping ``ccx`` (in an image, an
installer) is distributing it, and then its source and its licence go with it. Nothing of it is
shipped with Ginnung.

An adapter: it reads what the runner put in ``in/`` (the scenario, and the model's beams, columns and
members as lines with stiffness), writes them as a CalculiX input deck, runs CalculiX in a folder of its
own under the system's temporary folder, and writes the result to ``out/`` in the same items as the
built-in ``ginnung.frame``, so the same scenario plays the same way from either.

How the frame becomes CalculiX' (each choice is also said in the result's events):

- every member is a chain of CalculiX' U1 beams (a 3D Timoshenko beam on two nodes with a general
  section: area, two second moments, and a shear factor), cut at joints, where a tapered member's
  section changes, and at every one of the 17 stations the diagrams are read at;
- a beam here does not shear (as in ginnung.frame): each element's shear factor is made so large that
  its shear deformation is a millionth of its bending;
- U1 turns about its axis with G (I11 + I22), not G J. Each member's material gets the Poisson's ratio
  whose G makes that product G J. CalculiX takes no ratio of 0.5 or more, so a member whose J is small
  beside its I11 + I22 (most sections that are not round) turns stiffer than its J says; the result names
  every such member and by how much;
- U1 takes loads at its nodes only. A load along a member (its own weight, a line load) is given to
  the nodes at the ends of each element as the forces and moments of the beam's cubic shape functions
  (exact at the nodes for the even and linearly varying loads a scenario says), and the inner forces at
  an element's ends are CalculiX' plus what the element's own load puts there;
- a joint off a member's axis is tied to it by an elastic arm a million times as stiff, as in the
  PyNite and OpenSees adapters;
- what a support carries is summed from the end forces of the elements that meet it, not read from
  CalculiX' RF, which for U1 (2.24) holds the axial part with the wrong sign;
- every number in the deck is at most 20 characters: CalculiX reads 20 of a field and drops the rest.

It is started with the run folder as its working directory, and that is all it is given.
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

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


# --------------------------------------------------------------------------------- CalculiX

#: CalculiX' U1 beam is Timoshenko's: it bends and it shears. A member here is Euler-Bernoulli's, as in
#: ginnung.frame, so each element's shear stiffness is made this many times what would make its shear
#: as large as its bending (12 E I / (k G A L^2) = 1 / SHEAR_STIFFER): its shear deformation is then
#: a millionth of its bending, and the shear force is still read from it with all its digits.
SHEAR_STIFFER = 1.0e6
#: CalculiX takes Poisson's ratio below 0.5 and above -1.
NU_RANGE = (-0.99, 0.4999)


class Model:
    """The frame as a CalculiX deck: its nodes by name, and its U1 beam elements, each with a section
    of its own (CalculiX' U1 takes its shear factor per section)."""

    def __init__(self) -> None:
        self.tags: dict = {}
        self.at: dict = {}
        self.elements: list = []         # (tag, i, j, area, i_11, i_22, e2, material, xk)
        self.axes: dict = {}             # tag: the element's axes (rows x, y, z)
        self.materials: dict = {}        # name: (E, nu)
        self.stiffer_torsion: dict = {}  # member ref: how many times stiffer it turns than its J says

    def node(self, name: str, point) -> str:
        self.tags[name] = len(self.tags) + 1
        self.at[name] = np.array(point, dtype=float)
        return name

    def beam(self, i: str, j: str, e: float, g: float, section: dict, z_hint, stiffer: float = 1.0, ref: str = "") -> tuple:
        """A U1 beam from node ``i`` to node ``j``, whose local z lies in the plane of its axis and ``z_hint``.
        Returns its tag, its axes (rows x, y, z) and its length."""
        run = self.at[j] - self.at[i]
        length = float(np.linalg.norm(run))
        x = run / length
        y = np.cross(np.array(z_hint, dtype=float), x)
        if np.linalg.norm(y) < 1e-6:                  # an arm along the member's z: any other plane will do
            y = np.cross([1.0, 0.0, 0.0] if abs(x[0]) < 0.9 else [0.0, 1.0, 0.0], x)
        y /= np.linalg.norm(y)
        z = np.cross(x, y)
        a, iy, iz, j_t = (stiffer * section[k] for k in ("areaM2", "iyM4", "izM4", "jM4"))
        # U1 turns about its axis with G (I11 + I22). The material is given the Poisson's ratio whose G
        # makes that the member's G J; where that ratio would be 0.5 or more, the nearest CalculiX takes.
        wanted = g * j_t / (iy + iz)
        nu = e / (2.0 * wanted) - 1.0
        held = min(max(nu, NU_RANGE[0]), NU_RANGE[1])
        g_u1 = e / (2.0 * (1.0 + held))
        if ref and abs(held - nu) > 1e-12:
            self.stiffer_torsion[ref] = max(self.stiffer_torsion.get(ref, 1.0), g_u1 / wanted)
        material = f"M{len(self.materials) + 1}"
        key = (round(e, 3), round(held, 9))
        found = next((m for m, v in self.materials.items() if v == key), None)
        if found is None:
            self.materials[material] = key
        else:
            material = found
        xk = SHEAR_STIFFER * 12.0 * e * max(iy, iz) / (g_u1 * a * length * length)
        tag = len(self.elements) + 1
        # CalculiX' local 2-axis is the one given (y here): its I11 bends the beam along it, so is I about z.
        self.elements.append((tag, self.tags[i], self.tags[j], a, iz, iy, y, material, xk))
        self.axes[tag] = np.array([x, y, z])
        return tag, np.array([x, y, z]), length


#: Three Gauss points on [0, 1]: exact for a cubic shape function times a load that varies linearly.
GAUSS_X = np.array([0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15)])
GAUSS_W = np.array([5.0, 8.0, 5.0]) / 18.0


def equivalent_loads(length: float, x1: float, x2: float, w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """What a load from ``x1`` to ``x2`` along an element (``w1`` to ``w2``, N/m, in the element's own
    axes) puts on its two ends, as the twelve forces and moments of a beam's cubic shape functions:
    (u, v, w, rx, ry, rz) at each end. CalculiX' U1 takes no load along it; this is the load it gets."""
    lo, hi = max(0.0, x1), min(x2, length)
    out = np.zeros(12)
    if hi - lo <= 1e-12:
        return out
    for g, weight in zip(GAUSS_X, GAUSS_W):
        x = lo + g * (hi - lo)
        q = w1 + (w2 - w1) * ((x - x1) / (x2 - x1)) if x2 > x1 else w1
        xi = x / length
        dx = weight * (hi - lo)
        h1, h2 = 1 - 3 * xi ** 2 + 2 * xi ** 3, length * (xi - 2 * xi ** 2 + xi ** 3)
        h3, h4 = 3 * xi ** 2 - 2 * xi ** 3, length * (-xi ** 2 + xi ** 3)
        out[0] += (1 - xi) * q[0] * dx
        out[6] += xi * q[0] * dx
        out[1] += h1 * q[1] * dx
        out[5] += h2 * q[1] * dx
        out[7] += h3 * q[1] * dx
        out[11] += h4 * q[1] * dx
        out[2] += h1 * q[2] * dx
        out[4] -= h2 * q[2] * dx
        out[8] += h3 * q[2] * dx
        out[10] -= h4 * q[2] * dx
    return out


def inner_of(f: np.ndarray, end: int) -> np.ndarray:
    """The five inner forces (n, vy, vz, my, mz) at one end of an element from the twelve forces its
    nodes put on it, in its own axes: as opensees.frame reads OpenSees' ``localForce``."""
    return (np.array([-f[0], f[1], f[2], f[4], -f[5]]) if end == 0
            else np.array([f[6], -f[7], -f[8], -f[10], f[11]]))


def num(v: float) -> str:
    """A number as CalculiX reads it: it reads at most 20 characters of a field (Fortran's f20.0), and the
    rest of a longer one is lost, not refused: -1.77635683940025e-15 is read as -0.177."""
    text = f"{float(v):.12g}"
    assert len(text) <= 20, text
    return text


def deck(model: Model, frame: dict, cases: list, prints: dict) -> str:
    """The CalculiX input: the nodes, the elements, the supports and a step per load case."""
    lines = ["** Written by lite-step's calculix.frame adapter: the frame of in/model/frame.json", "*NODE, NSET=NALL"]
    lines += [f"{t}, {num(p[0])}, {num(p[1])}, {num(p[2])}" for (name, t), p in zip(model.tags.items(), model.at.values())]
    lines += ["*USER ELEMENT, TYPE=U1, INTEGRATION POINTS=2, MAXDOF=6, NODES=2"]
    for tag, i, j, *_rest in model.elements:
        lines += [f"*ELEMENT, TYPE=U1, ELSET=E{tag}", f"{tag}, {i}, {j}"]
    lines += ["*ELSET, ELSET=READ", *[", ".join(str(t) for t in prints["elements"][k:k + 16]) for k in range(0, len(prints["elements"]), 16)]]
    for name, (e, nu) in model.materials.items():
        lines += [f"*MATERIAL, NAME={name}", "*ELASTIC", f"{num(e)}, {num(nu)}"]
    for tag, _i, _j, a, i11, i22, e2, material, xk in model.elements:
        lines += [f"*BEAM SECTION, ELSET=E{tag}, MATERIAL={material}, SECTION=GENERAL",
                  f"{num(a)}, {num(i11)}, 0, {num(i22)}, {num(xk)}", f"{num(e2[0])}, {num(e2[1])}, {num(e2[2])}"]
    lines += ["*BOUNDARY", *[f"{t}, 1, 6" for t in prints["supports"]]]
    for case in cases:
        lines += ["*STEP", "*STATIC", "*CLOAD, OP=NEW"]
        for node, load in case.items():
            lines += [f"{node}, {dof + 1}, {num(v)}" for dof, v in enumerate(load) if abs(v) > 0.0]
        lines += ["*NODE PRINT, NSET=NALL", "U", "*EL PRINT, ELSET=READ", "S", "*END STEP"]
    return "\n".join(lines) + "\n"


def _blocks(text: str, title: str) -> list:
    """The tables CalculiX printed under a heading that starts with ``title``, one per step, each as rows of numbers."""
    tables, rows, inside = [], None, False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(title):
            rows = []
            tables.append(rows)
            inside = True
            continue
        if not inside:
            continue
        if not stripped:
            if rows:
                inside = False
            continue
        try:
            rows.append([float(v) for v in stripped.split()])
        except ValueError:
            inside = False
    return tables


def run_ccx(program: str, text: str) -> dict:
    work = Path(tempfile.mkdtemp(prefix="lite-step-calculix-"))
    try:
        (work / "frame.inp").write_text(text, encoding="utf-8")
        print("running", program, "-i frame", flush=True)
        # The program is the ccx the runner found and named in --ccx, started from a list: no shell reads it.
        done = subprocess.run([program, "-i", "frame"], cwd=str(work), capture_output=True, text=True, errors="replace",  # NOSONAR
                              stdin=subprocess.DEVNULL)
        said = done.stdout + done.stderr
        print("\n".join(line for line in said.splitlines() if "ERROR" in line or "WARNING" in line or "Job finished" in line)[:20000], flush=True)
        if done.returncode != 0 or not (work / "frame.dat").is_file() or "*ERROR" in said:
            print(said[-8000:], flush=True)
            refuse("calculix", f"CalculiX did not finish (exit code {done.returncode}); what it said is above")
        return {"dat": (work / "frame.dat").read_text(encoding="utf-8", errors="replace")}
    finally:
        shutil.rmtree(work, ignore_errors=True)


#: CalculiX' U1 prints, per end, N, M about its 3-axis (z), M about its 2-axis (y), the shear along 2 (y),
#: along 3 (z) and the torque, as the inner forces on the face that looks along the beam. As (n, vy, vz,
#: my, mz) of this result, measured against ginnung.frame on a cantilever:
FROM_U1 = ((0, 1.0), (3, 1.0), (4, 1.0), (2, -1.0), (1, -1.0))


def analyse(frame: dict, cases: list, program: str) -> tuple:
    """Every load case, solved by CalculiX in one run. Per case and member ``stations`` (STATIONS, 6):
    translation and rotation in the model's axes, and ``forces`` (FORCE_STATIONS, 5): n, vy, vz (N),
    my, mz (Nm) in the member's own axes; and what every support carries (N, the model's axes)."""
    nodes = np.array(frame["nodes"], dtype=float)
    model = Model()
    for i, p in enumerate(nodes):
        model.node(f"n{i}", p)
    read: dict = {}
    pieces_of: list = []         # (tag, axes, length, the loads on it per case: [(x1, x2, w1, w2)])
    for k, m in enumerate(frame["members"]):
        e, g = m["eNPerM2"], m["gNPerM2"]
        real = float(np.linalg.norm(np.array(m["axis"][1]) - np.array(m["axis"][0])))
        lengths = member_lengths(m, real)
        # The member's chain of joints on its own axis, as opensees.frame lays it: a node off the axis is
        # tied to its foot by a rigid arm, an elastic beam RIGID times as stiff as the member.
        start, along = np.array(m["axis"][0], dtype=float), np.array(m["x"], dtype=float)
        on_axis = [start + float((nodes[n] - start) @ along) * along for n in m["nodes"]]
        on_axis = [nodes[n] if np.linalg.norm(foot - nodes[n]) < ON_AXIS_M else foot for n, foot in zip(m["nodes"], on_axis)]
        places: list = []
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
        run = sum(float(np.linalg.norm(q[0] - p[0])) for p, q in zip(places[:-1], places[1:]))
        if run < MERGE_M:
            refuse("frame", f"{m['ref']} has no length along its own axis between its joints")
        scale = run / real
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
                if t - cuts[-1][0] < 1e-6:
                    continue              # a section change and a station a hair apart are one cut: no beam of no length
                cuts.append((t, model.node(f"c{k}_{i}_{c}", a[0] + (b[0] - a[0]) * ((t - reached) / gap))))
            reached += gap
            cuts.append((reached, b[1]))
        pieces = []
        for (lo, a_node), (hi, b_node) in zip(cuts[:-1], cuts[1:]):
            middle = (lo + hi) / 2.0 / scale
            s = next((s for s, (s1, s2, _sec) in enumerate(lengths) if s1 - 1e-9 <= middle <= s2 + 1e-9), len(lengths) - 1)
            tag, axes, length = model.beam(a_node, b_node, e, g, lengths[s][2], m["z"], ref=m["ref"])
            per_case = []
            for case in cases:
                own_weight = m["densityKgPerM3"] * lengths[s][2]["areaM2"] * G_M_S2 if case["self_weight"] else 0.0
                weight = [(0.0, real, np.array([0.0, 0.0, -own_weight]), np.array([0.0, 0.0, -own_weight]))] if own_weight else []
                per_case.append(laid([*case["loads"].get(m["ref"], []), *weight], lo / scale, hi / scale, scale))
            pieces_of.append((tag, axes, length, per_case, a_node, b_node))
            pieces.append(tag)
        nearest = [min(range(len(cuts)), key=lambda c, t=t: abs(cuts[c][0] - t)) for t in at_station]
        read[m["ref"]] = {"forces": [(pieces[c], 0) if c < len(pieces) else (pieces[-1], 1) for c in nearest],
                          "stations": [cuts[c][1] for c in nearest[::(FORCE_STATIONS - 1) // (STATIONS - 1)]]}
    # Each case's loads on the nodes: what the scenario puts on them, and what each element's own load puts on its ends.
    supports = {model.tags[f"n{s['node']}"] for s in frame["supports"]}
    node_loads, fixed_end = [], []
    for c, case in enumerate(cases):
        on_nodes: dict = {}
        ends: dict = {}
        for node, load in case["nodes"].items():
            if np.any(load):
                on_nodes[model.tags[f"n{node}"]] = on_nodes.get(model.tags[f"n{node}"], np.zeros(6)) + np.asarray(load, dtype=float)
        for tag, axes, length, per_case, a_node, b_node in pieces_of:
            f = np.zeros(12)
            for x1, x2, w1, w2 in per_case[c]:
                f += equivalent_loads(length, x1, x2, axes @ w1, axes @ w2)
            if not np.any(f):
                continue
            ends[tag] = f
            for end, node in ((0, a_node), (6, b_node)):
                t = model.tags[node]
                on_nodes[t] = on_nodes.get(t, np.zeros(6)) + np.concatenate([axes.T @ f[end:end + 3], axes.T @ f[end + 3:end + 6]])
        node_loads.append(on_nodes)
        fixed_end.append(ends)
    # A load on a support is carried by it at once: CalculiX is given none there, and its reaction takes it.
    given = [{t: v for t, v in on_nodes.items() if t not in supports} for on_nodes in node_loads]
    # What a support carries is read from the elements that meet it, not from CalculiX' RF: for the U1 beam
    # (2.24) RF holds the axial force with the wrong sign, so a column standing on it reads as pulled down.
    # Every element that meets a support counts, a rigid arm to a support beside a member's axis too.
    meeting = {t: [] for t in supports}
    for tag, i, j, *_rest in model.elements:
        for end, node in ((0, i), (1, j)):
            if node in supports:
                meeting[node].append((tag, end, model.axes[tag]))
    prints = {"elements": sorted({tag for plan in read.values() for tag, _end in plan["forces"]}
                                 | {tag for ends in meeting.values() for tag, _end, _axes in ends}),
              "supports": sorted(supports)}
    dat = run_ccx(program, deck(model, frame, given, prints))["dat"]
    found = read_dat_text(dat, len(cases))

    solved = []
    for c in range(len(cases)):
        moved = found["moved"][c]
        if not all(np.all(np.isfinite(v)) for v in moved.values()) or max(float(np.abs(v[:3]).max()) for v in moved.values()) > 1.0e3:
            refuse("frame", "CalculiX could not solve the frame: it moves without bound, so something in it is free to (a mechanism)")
        stations, forces = {}, {}
        for m in frame["members"]:
            plan = read[m["ref"]]
            inner = np.zeros((FORCE_STATIONS, 5))
            for s, (tag, end) in enumerate(plan["forces"]):
                printed = found["inner"][c][(tag, end + 1)]
                from_u1 = np.array([sign * printed[col] for col, sign in FROM_U1])
                # CalculiX' end forces are those of the moves alone; the element's own load adds what it puts on its ends.
                inner[s] = from_u1 + inner_of(-fixed_end[c].get(tag, np.zeros(12)), end)
            forces[m["ref"]] = inner
            stations[m["ref"]] = np.array([moved[model.tags[n]] for n in plan["stations"]], dtype=float)
        reactions = {}
        for sup in frame["supports"]:
            t = model.tags[f"n{sup['node']}"]
            held = -node_loads[c].get(t, np.zeros(6))[:3]
            for tag, end, axes in meeting[t]:
                printed = found["inner"][c][(tag, end + 1)]
                n, vy, vz, _my, _mz = (sign * printed[col] for col, sign in FROM_U1)
                # The force the support puts on the element through this end (the moves alone: the element's own
                # load at a support was never given to CalculiX and is in node_loads), in the model's axes.
                held = held + axes.T @ (np.array([-n, vy, vz]) if end == 0 else np.array([n, -vy, -vz]))
            reactions[sup["node"]] = [float(v) for v in held]
        solved.append({"stations": stations, "forces": forces, "reactionsN": reactions})
    return solved, model.stiffer_torsion


def read_dat_text(text: str, steps: int) -> dict:
    """The moves of every node and the inner forces of every printed element, per load case."""
    moved = _blocks(text, "displacements (vx,vy,vz)") or _blocks(text, "displacements (v(i),i=1..ndof)")
    inner = _blocks(text, "stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz)")
    if not (len(moved) == len(inner) == steps):
        refuse("calculix", f"its output holds {len(moved)} and {len(inner)} tables of moves and inner forces; "
                           f"{steps} load case(s) were asked for (what it said is in the log)")
    return {"moved": [{int(r[0]): np.array(r[1:7]) for r in t} for t in moved],
            "inner": [{(int(r[0]), int(r[1])): np.array(r[2:8]) for r in t} for t in inner]}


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--ccx", required=True, help="CalculiX' ccx program, as the runner found it")
    a = ap.parse_args()
    if not Path(a.ccx).is_file():
        refuse("--ccx", f"names no program file ({a.ccx})")
    run = Path.cwd()
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    frame = json.loads((run / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    storeys = json.loads((run / "in" / "model" / "spaces.json").read_text(encoding="utf-8")).get("storeys", [])
    cases, combos = load_cases(frame, scenario["inputs"])
    frame, between_stations = place_point_loads(frame, cases)
    own, stiffer_torsion = analyse(frame, cases, a.ccx)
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
    events.append({"t": 0.0, "kind": "assumed",
                   "text": "solved by CalculiX: every member a chain of its U1 beams, whose shear is made a millionth of their bending; "
                           "a load along a member is put on the elements' ends by the beam's shape functions"})
    if stiffer_torsion:
        turned = sorted(stiffer_torsion.items())
        # Every such member is named: twelve to an event.
        for at in range(0, len(turned), 12):
            events.append({"t": 0.0, "kind": "assumed",
                           "text": (f"{len(turned)} member(s) turn about their own axis stiffer than their section's J says, as CalculiX' U1 beam "
                                    "turns with G (Iy + Iz) and takes no Poisson's ratio of 0.5 or more: " if at == 0 else "also turning stiffer: ")
                                   + ", ".join(f"{ref} {times:.1f} times" for ref, times in turned[at:at + 12])})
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
