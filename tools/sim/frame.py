"""The frame: a model's beams, columns and members as lines with stiffness, and a linear solver on them.

Two parts, both read from the IFC alone (any IFC: nothing here knows Lite-STEP).

**The export** (``frame.json``, the ``frame`` need of a solver). For every ``IfcBeam``, ``IfcColumn``
and ``IfcMember``:

- its axis: the longest direction of its own geometry, through the centroid of its cross-section;
- its section: area and second moments measured on the cross-section cut at mid-length, so an
  I-section, a tube and a log all get their own numbers, with no profile table; a member whose section
  changes along its length (a tapered beam) also gets ``sections``, its section length by length;
- its material: density and stiffness from the material's property sets where IFC states them
  (``Pset_MaterialMechanical``), else derived from what it does state (a timber strength grade, a
  concrete strength, the word "steel"), and the export says which.

Members are joined where the end of one lies on another, and whatever stands lowest is held fixed.
Every such step that IFC did not state is listed in ``assumptions``: a result names them.

**The solver** (``ginnung.frame``): linear static analysis by the direct stiffness method, a straight
member having twelve degrees of freedom. The loads are the members' own weight, line loads (even, or
changing evenly along all or part of a member), point loads and moments at a point the scenario names,
as one load or as named load cases and combinations of them. A tapered member is analysed length by
length. It writes how each
member bends (a ``displacement``), the forces inside it (``forces``, a ``diagram``: axial force, shear
and moment along its axis) and what the support under each member carries (``reactions``, a field on
elements), every case in steps from no load to the whole load so a replay can show it happen.
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from tools.sim.records import SimError, model_storeys, npy_bytes, write_json

STRUCTURAL = ("IfcBeam", "IfcColumn", "IfcMember")
G_M_S2 = 9.81
#: Stations along every member in the result, and load steps from nothing to everything.
STATIONS = 9
STEPS = 10
#: Stations along every member in the diagrams of its inner forces.
FORCE_STATIONS = 17
#: The diagrams: id, quantity, unit, the member's cross axis each is drawn along, and the side.
#: A moment is positive when it stretches the side ``along`` points away from, and is drawn there.
FORCES = (("n", "force", "kN", "z", 1), ("vy", "force", "kN", "y", 1), ("vz", "force", "kN", "z", 1),
          ("my", "moment", "kNm", "z", -1), ("mz", "moment", "kNm", "y", -1))
MAX_CASES = 12
_CASE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,30}")
#: The end of a member is joined to another when it lies this close to the other's surface (metres).
JOIN_M = 0.05
#: Nodes closer than this are one node.
MERGE_M = 0.02
#: A node nearer than this to a member's axis is on it (metres).
ON_AXIS_M = 1.0e-4
#: Two joints at one place of a member are held together this many times stiffer than the member is along its length.
RIGID = 1.0e6
#: A point load acts on the member's axis at the point nearest to where it was said. Farther off than
#: this it is refused: it was meant for something else.
POINT_REACH_M = 0.5
#: A member whose section changes along its length is analysed as this many lengths, each with its own
#: section, when a length's area or second moment differs from the mid-length section's by more than TAPER_SHARE.
TAPER_LENGTHS = 8
TAPER_SHARE = 0.02
#: A line load's stretch along its member is at least this long (metres).
SHORTEST_STRETCH_M = 1.0e-3
#: Points of Gauss-Legendre integration on [0, 1]: exact for a polynomial of degree 5, more than a
#: linear load on a cubic shape function or the moment of a linear load times a lever ever needs.
GAUSS_X = (0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15))
GAUSS_W = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)
#: The supports' summed sideways force is said in words from this much on (it prints as 0.1 kN).
#: It is rounded to the millinewton before it is worded, so two solvers whose sums differ in the last
#: float digits of a load that ends on a half (1650 N) both say the same tenth of a kN.
SIDEWAYS_SAID_N = 50.0
#: Mean modulus of elasticity along the grain, EN 338 and EN 14080 (N/m2).
TIMBER_E = {"C14": 7.0e9, "C16": 8.0e9, "C18": 9.0e9, "C20": 9.5e9, "C22": 10.0e9, "C24": 11.0e9, "C27": 11.5e9,
            "C30": 12.0e9, "C35": 13.0e9, "C40": 14.0e9, "GL24H": 11.5e9, "GL28H": 12.6e9, "GL30H": 13.6e9,
            "GL32H": 14.2e9}


# ------------------------------------------------------------------------------------- the material

def material_facts(material: Any, psets: dict) -> dict:
    """What an IFC material states that a frame needs, as read: nothing is guessed here."""
    def number(pset: str, key: str) -> Optional[float]:
        v = psets.get(pset, {}).get(key)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    grade = psets.get("Pset_MaterialWood", {}).get("StrengthGrade")
    return {"name": str(getattr(material, "Name", "") or ""), "category": str(getattr(material, "Category", "") or ""),
            "densityKgPerM3": number("Pset_MaterialCommon", "MassDensity"),
            "eNPerM2": number("Pset_MaterialMechanical", "YoungModulus"),
            "gNPerM2": number("Pset_MaterialMechanical", "ShearModulus"),
            "timberGrade": str(grade) if isinstance(grade, str) else None,
            "concreteFckNPerM2": number("Pset_MaterialConcrete", "CompressiveStrength")}


TIMBER_WORDS = ("timber", "wood", "glulam", "spruce", "pine", "oak", "log")


def _timber(facts: dict) -> tuple[float, str]:
    grade = (facts.get("timberGrade") or "").upper().replace(" ", "")
    if grade in TIMBER_E:
        return TIMBER_E[grade], f"EN 338 mean modulus for strength grade {grade}"
    return 11.0e9, "timber of no stated grade, taken as C24"


def _concrete(facts: dict) -> tuple[float, str]:
    fck = facts.get("concreteFckNPerM2")
    if not fck:
        return 33.0e9, "concrete of no stated strength, taken as C30/37"
    fck_mpa = fck / 1e6 if fck > 1e4 else fck          # Pa as IFC says, or MPa as many files do
    return 22.0e9 * ((fck_mpa + 8.0) / 10.0) ** 0.3, f"EN 1992 secant modulus for fck {fck_mpa:g} MPa"


def _metal(words: str) -> Optional[tuple[float, str]]:
    if "stainless" in words:
        return 200.0e9, "stainless steel, 200 GPa"
    if "steel" in words:
        return 210.0e9, "steel, 210 GPa"
    if "alumin" in words:
        return 70.0e9, "aluminium, 70 GPa"
    return None


def stiffness(facts: dict) -> Optional[dict]:
    """E and G for a material, with where each came from; None when nothing says what it is."""
    words = f"{facts['name']} {facts['category']}".lower()
    # E / G: about 16 for timber along the grain (EN 338), 2.4 for concrete, 2.6 for metals.
    if facts.get("timberGrade") or any(w in words for w in TIMBER_WORDS):
        ratio, derived = 16.0, _timber(facts)
    elif facts.get("concreteFckNPerM2") or "concrete" in words:
        ratio, derived = 2.4, _concrete(facts)
    else:
        ratio, derived = 2.6, _metal(words)
    stated = facts.get("eNPerM2")
    if stated is None and derived is None:
        return None
    e, source = (float(stated), "Pset_MaterialMechanical.YoungModulus") if stated is not None else derived
    g = facts.get("gNPerM2")
    return {"eNPerM2": float(e), "gNPerM2": float(g) if g else float(e) / ratio, "eFrom": source,
            "gFrom": "Pset_MaterialMechanical.ShearModulus" if g else f"E / {ratio:g}"}


# -------------------------------------------------------------------------------------- the section

def section(tris: np.ndarray, origin: np.ndarray, e1: np.ndarray, e2: np.ndarray, e3: np.ndarray) -> Optional[dict]:
    """Area, centroid and second moments of the cross-section a mesh has on the plane through
    ``origin`` across ``e1``, measured in the (``e2``, ``e3``) frame. None when the plane cuts nothing closed."""
    d = (tris - origin) @ e1                                    # (n, 3) signed distances
    a_pts, b_pts = [], []
    for tri, dist in zip(tris[(d.min(axis=1) < 0) & (d.max(axis=1) > 0)], d[(d.min(axis=1) < 0) & (d.max(axis=1) > 0)]):
        cut = []
        for i in range(3):
            j = (i + 1) % 3
            if (dist[i] < 0) != (dist[j] < 0):
                w = dist[i] / (dist[i] - dist[j])
                cut.append(tri[i] + w * (tri[j] - tri[i]))
        if len(cut) != 2:
            continue
        p = np.array([(cut[0] - origin) @ e2, (cut[0] - origin) @ e3])
        q = np.array([(cut[1] - origin) @ e2, (cut[1] - origin) @ e3])
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        outward = np.array([normal @ e2, normal @ e3])
        run = q - p
        if (run[1] * outward[0] - run[0] * outward[1]) < 0:   # keep the solid on the left: loops run anticlockwise
            p, q = q, p
        a_pts.append(p)
        b_pts.append(q)
    if not a_pts:
        return None
    p, q = np.array(a_pts), np.array(b_pts)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    if cross.sum() < 0:          # a mesh whose faces look inward: the same outline, walked the other way
        p, q, cross = q, p, -cross
    area = float(cross.sum() / 2.0)
    if area <= 1e-10:
        return None
    cy = float(((p[:, 0] + q[:, 0]) * cross).sum() / (6.0 * area))
    cz = float(((p[:, 1] + q[:, 1]) * cross).sum() / (6.0 * area))
    i_yy = float(((p[:, 1] ** 2 + p[:, 1] * q[:, 1] + q[:, 1] ** 2) * cross).sum() / 12.0) - area * cz * cz   # about the e2 axis
    i_zz = float(((p[:, 0] ** 2 + p[:, 0] * q[:, 0] + q[:, 0] ** 2) * cross).sum() / 12.0) - area * cy * cy   # about the e3 axis
    i_yz = float(((p[:, 0] * q[:, 1] + 2 * p[:, 0] * p[:, 1] + 2 * q[:, 0] * q[:, 1] + q[:, 0] * p[:, 1]) * cross).sum() / 24.0) - area * cy * cz
    return {"area": area, "centroid": (cy, cz), "iyy": i_yy, "izz": i_zz, "iyz": i_yz,
            "half": float(max(np.abs(p).max(), np.abs(q).max()))}


def member_of(entry: dict, tris: np.ndarray) -> dict:
    """One structural element as a line with a section: its facts in ``entry``, its triangles (n, 3, 3)."""
    pts = tris.reshape(-1, 3)
    # The longest direction of the surface itself, each triangle counting by its area: how the mesh
    # happens to be cut into triangles must not turn the axis.
    areas = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1) / 2.0
    centre = (tris.mean(axis=1) * areas[:, None]).sum(axis=0) / areas.sum()
    d = tris - centre
    spread = np.einsum("t,tki,tkj->ij", areas / 12.0, d, d) + np.einsum("t,ti,tj->ij", areas / 12.0, d.sum(axis=1), d.sum(axis=1))
    _vals, vecs = np.linalg.eigh(spread)
    e1 = vecs[:, 2] / np.linalg.norm(vecs[:, 2])
    # Point the axis up for a column and along +x (else +y) for a beam, so "start" is where a person expects it.
    lead = int(np.argmax(np.abs(e1)))
    if e1[lead] < 0:
        e1 = -e1
    e2 = np.cross([0.0, 0.0, 1.0], e1)
    e2 = np.array([1.0, 0.0, 0.0]) if np.linalg.norm(e2) < 1e-6 else e2 / np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    along = (pts - centre) @ e1
    cut = section(tris, centre + e1 * (along.min() + along.max()) / 2.0, e1, e2, e3)
    if cut is None:
        raise SimError("frame", f"{entry['ref']} has no closed cross-section at mid-length: its geometry is not a solid there")
    # Turn the section frame to its principal axes: a member bends about those. The angle found is to
    # the axis of the larger second moment; where that is the other axis, y is a quarter turn from it,
    # so y and z never turn more than 45 degrees from where they started and z stays the upward one.
    turn = 0.5 * math.atan2(-2.0 * cut["iyz"], cut["iyy"] - cut["izz"]) if abs(cut["iyz"]) > 1e-12 * max(cut["iyy"], cut["izz"]) else 0.0
    if turn and cut["iyy"] < cut["izz"]:
        turn -= math.copysign(math.pi / 2.0, turn)
    y_dir = math.cos(turn) * e2 + math.sin(turn) * e3
    z_dir = np.cross(e1, y_dir)
    mean, diff = (cut["iyy"] + cut["izz"]) / 2.0, math.hypot((cut["iyy"] - cut["izz"]) / 2.0, cut["iyz"])
    about_y = mean + diff if (cut["iyy"] >= cut["izz"]) else mean - diff     # second moment about y_dir
    about_z = 2.0 * mean - about_y
    mid = centre + e1 * (along.min() + along.max()) / 2.0 + e2 * cut["centroid"][0] + e3 * cut["centroid"][1]
    half_len = (along.max() - along.min()) / 2.0
    polar = about_y + about_z
    member = {**entry, "start": mid - e1 * half_len, "end": mid + e1 * half_len, "x": e1, "y": y_dir, "z": z_dir,
              "areaM2": cut["area"], "iyM4": about_y, "izM4": about_z, "jM4": _torsion(cut["area"], polar),
              "halfM": cut["half"]}
    member["sections"] = _lengths(tris, centre + e1 * along.min(), 2.0 * half_len, (e1, e2, e3), turn, member)
    return member


def _torsion(area: float, polar: float) -> float:
    """Saint-Venant's estimate of a solid section's torsion constant; exact for a circle."""
    return area ** 4 / (4.0 * math.pi ** 2 * polar) if polar > 0 else 0.0


def _lengths(tris: np.ndarray, start: np.ndarray, length: float, frame: tuple, turn: float, mid: dict) -> Optional[list[dict]]:
    """A member's section length by length (TAPER_LENGTHS of them, each measured at its middle, about
    the member's own y and z), or None where every length is the mid-length section within TAPER_SHARE
    or a length cuts nothing closed (the member is then taken as its mid-length section all along)."""
    e1, e2, e3 = frame
    c, s = math.cos(turn), math.sin(turn)
    step = length / TAPER_LENGTHS
    lengths: list[dict] = []
    for k in range(TAPER_LENGTHS):
        cut = section(tris, start + e1 * step * (k + 0.5), e1, e2, e3)
        if cut is None:
            return None
        # The second moments about the member's y and z, which are e2 and e3 turned by ``turn``.
        about_y = c * c * cut["iyy"] + s * s * cut["izz"] - 2.0 * s * c * cut["iyz"]
        about_z = s * s * cut["iyy"] + c * c * cut["izz"] + 2.0 * s * c * cut["iyz"]
        lengths.append({"fromM": step * k, "toM": step * (k + 1), "areaM2": cut["area"], "iyM4": about_y, "izM4": about_z,
                        "jM4": _torsion(cut["area"], about_y + about_z)})
    changes = max(abs(part[key] / mid[key] - 1.0) for part in lengths for key in ("areaM2", "iyM4", "izM4") if mid[key] > 0)
    return lengths if changes > TAPER_SHARE else None


# ---------------------------------------------------------------------------------------- the frame

def _on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    run = b - a
    t = float(np.clip((p - a) @ run / (run @ run), 0.0, 1.0))
    return a + t * run, t


def _joined(members: list[dict]) -> tuple[list[list[np.ndarray]], list[list[np.ndarray]]]:
    """Each member's two ends, moved onto the member they rest on, and where others meet each member."""
    ends = [[m["start"].copy(), m["end"].copy()] for m in members]
    stops: list[list[np.ndarray]] = [[] for _ in members]
    for i, m in enumerate(members):
        for k, end in enumerate((m["start"], m["end"])):
            near = [(float(np.linalg.norm(_on_segment(end, o["start"], o["end"])[0] - end)), j)
                    for j, o in enumerate(members) if j != i]
            near = [(gap, j) for gap, j in near if gap <= members[j]["halfM"] + JOIN_M]
            if near:
                _gap, j = min(near)
                on_other = _on_segment(end, members[j]["start"], members[j]["end"])[0]
                ends[i][k] = on_other
                stops[j].append(on_other)
    return ends, stops


def _chains(members: list[dict], ends: list, stops: list) -> tuple[list[np.ndarray], list[list[int]]]:
    """The frame's nodes, and each member as the chain of nodes along it."""
    nodes: list[np.ndarray] = []

    def node(p: np.ndarray) -> int:
        for n, have in enumerate(nodes):
            if np.linalg.norm(have - p) <= MERGE_M:
                return n
        nodes.append(np.asarray(p, dtype=float))
        return len(nodes) - 1

    chains: list[list[int]] = []
    for m, (a, b), met in zip(members, ends, stops):
        if np.linalg.norm(b - a) < MERGE_M:
            raise SimError("frame", f"{m['ref']} has no length once joined to its neighbours")
        chain: list[int] = []
        for t in sorted({round(_on_segment(p, a, b)[1], 6) for p in [a, b, *met]}):
            n = node(a + t * (b - a))
            if not chain or chain[-1] != n:
                chain.append(n)
        chains.append(chain)
    return nodes, chains


def _unsupported(members: list[dict], chains: list[list[int]], supports: list[int]) -> list[str]:
    """The members that reach no support through joints: a part of the frame that hangs in the air."""
    reach = set(supports)
    grew = True
    while grew:
        grew = False
        for chain in chains:
            if not reach.isdisjoint(chain) and not reach.issuperset(chain):
                reach.update(chain)
                grew = True
    return [m["ref"] for m, chain in zip(members, chains) if not reach.issuperset(chain)]


def build(members: list[dict]) -> dict:
    """Joins members into a frame: nodes, each member as a chain of nodes, the supports, and what was assumed."""
    assumptions: list[str] = []
    ends, stops = _joined(members)
    if any(stops):
        assumptions.append("a member whose end lies on another is joined to it there, rigidly; where the two axes do not meet, the reach between them is a rigid arm")
    nodes, chains = _chains(members, ends, stops)
    lowest = min(float(n[2]) for n in nodes)
    supports = [n for n, p in enumerate(nodes) if p[2] <= lowest + 0.05]
    assumptions.append(f"the {len(supports)} lowest point(s) of the frame are held fixed, in every direction and against turning")
    loose = _unsupported(members, chains, supports)
    if loose:
        raise SimError("frame", f"{', '.join(loose[:5])} {'is' if len(loose) == 1 else 'are'} not joined to anything that stands on a support")
    return {"nodes": nodes, "chains": chains, "supports": supports, "assumptions": assumptions}


def export(structural: list[dict], meshes: dict) -> dict:
    """``frame.json`` for a read model: ``structural`` as model.py gathered it, ``meshes`` its geometry by product id."""
    if not structural:
        raise SimError("frame", "the model has no IfcBeam, IfcColumn or IfcMember: there is no frame to analyse")
    members: list[dict] = []
    notes: list[str] = []
    for s in structural:
        parts = [meshes[i][1][meshes[i][2]] for i in s["meshIds"] if i in meshes and len(meshes[i][2])]
        if not parts:
            raise SimError("frame", f"{s['ref']} has no geometry")
        if s.get("material") is None:
            raise SimError("frame", f"{s['ref']} has no material: a frame needs to know what each member is made of")
        stiff = stiffness(s["material"])
        if stiff is None:
            raise SimError("frame", f"{s['ref']} is of '{s['material']['name']}', which states no stiffness "
                           "(Pset_MaterialMechanical.YoungModulus) and is no timber, concrete, steel or aluminium by name")
        if s["material"].get("densityKgPerM3") is None:
            raise SimError("frame", f"{s['ref']} is of '{s['material']['name']}', which states no density (Pset_MaterialCommon.MassDensity)")
        member = member_of({"ref": s["ref"], "globalId": s["globalId"], "ifcClass": s["ifcClass"], "parts": s["parts"],
                            "material": s["material"]["name"], "densityKgPerM3": s["material"]["densityKgPerM3"], **stiff},
                           np.concatenate(parts))
        members.append(member)
        if not stiff["eFrom"].startswith("Pset_"):
            notes.append(f"{s['material']['name']}: {stiff['eFrom']}")
    frame = build(members)
    assumptions = ["each member's axis and section are measured on its geometry: the longest direction, and the cross-section at mid-length",
                   *frame["assumptions"], *[f"stiffness of {n}" for n in sorted(set(notes))]]
    if any(m["sections"] for m in members):
        assumptions.insert(1, f"a member whose section changes along its length is analysed as {TAPER_LENGTHS} lengths, each with the "
                              "section at its middle, about the axes of the section at mid-length")
    rnd = lambda v: [round(float(x), 6) for x in v]   # noqa: E731
    sig = lambda v: float(f"{v:.9g}")                 # noqa: E731
    sections = lambda m: {} if not m["sections"] else {"sections": [   # noqa: E731
        {"fromM": round(p["fromM"], 6), "toM": round(p["toM"], 6), **{key: sig(p[key]) for key in ("areaM2", "iyM4", "izM4", "jM4")}}
        for p in m["sections"]]}
    return {"frame": "1.0", "units": "m", "frame_of": "z-up",
            "nodes": [rnd(n) for n in frame["nodes"]],
            "members": [{"ref": m["ref"], "globalId": m["globalId"], "ifcClass": m["ifcClass"], "parts": m["parts"],
                         "axis": [rnd(m["start"]), rnd(m["end"])], "nodes": frame["chains"][i],
                         "x": rnd(m["x"]), "y": rnd(m["y"]), "z": rnd(m["z"]),
                         "areaM2": sig(m["areaM2"]), "iyM4": sig(m["iyM4"]), "izM4": sig(m["izM4"]),
                         "jM4": sig(m["jM4"]), **sections(m), "material": m["material"], "densityKgPerM3": m["densityKgPerM3"],
                         "eNPerM2": m["eNPerM2"], "gNPerM2": m["gNPerM2"], "eFrom": m["eFrom"], "gFrom": m["gFrom"]}
                        for i, m in enumerate(members)],
            "supports": [{"node": n, "fixed": True} for n in frame["supports"]],
            "assumptions": assumptions}


# --------------------------------------------------------------------------------------- the solver

def _local_stiffness(e: float, g: float, a: float, iy: float, iz: float, j: float, length: float) -> np.ndarray:
    """A straight member's stiffness in its own axes: u, v, w, rx, ry, rz at each end."""
    k = np.zeros((12, 12))
    ax, tor = e * a / length, g * j / length
    for i, jn, v in ((0, 6, ax), (3, 9, tor)):
        k[i, i] = k[jn, jn] = v
        k[i, jn] = k[jn, i] = -v
    for (d, r, ei, sign) in ((1, 5, e * iz, 1.0), (2, 4, e * iy, -1.0)):     # bending in x-y (about z), then in x-z (about y)
        d2, r2 = d + 6, r + 6
        a12, a6, a4, a2 = 12 * ei / length ** 3, 6 * ei / length ** 2, 4 * ei / length, 2 * ei / length
        k[d, d] = k[d2, d2] = a12
        k[d, d2] = k[d2, d] = -a12
        k[r, r] = k[r2, r2] = a4
        k[r, r2] = k[r2, r] = a2
        for p, q, v in ((d, r, a6), (d, r2, a6), (d2, r, -a6), (d2, r2, -a6)):
            k[p, q] = k[q, p] = sign * v
    return k


#: A load on a piece of a member: ``(x1, x2, q1, q2)``, from ``x1`` to ``x2`` metres from the piece's
#: start, ``q1`` N/m at ``x1`` and ``q2`` at ``x2`` (the member's own axes), changing evenly between.
Spread = tuple[float, float, np.ndarray, np.ndarray]


def _gauss(x1: float, x2: float):
    """Where to look and how much each look weighs, to integrate over [x1, x2]."""
    return [(x1 + gx * (x2 - x1), gw * (x2 - x1)) for gx, gw in zip(GAUSS_X, GAUSS_W)]


def _fixed_end(loads: list[Spread], length: float) -> np.ndarray:
    """What the loads on a piece put on its two ends while both are held: each load weighed by the
    shape functions of the piece's ends. For a straight member of one section that is exact (an even
    load ``q`` gives ``q L / 2`` and ``q L^2 / 12`` at each end)."""
    f = np.zeros(12)
    for x1, x2, q1, q2 in loads:
        for s, w in _gauss(x1, x2):
            q = q1 + (q2 - q1) * ((s - x1) / (x2 - x1))
            xi = s / length
            n1, n3 = 1 - 3 * xi ** 2 + 2 * xi ** 3, 3 * xi ** 2 - 2 * xi ** 3
            n2, n4 = length * xi * (1 - xi) ** 2, length * xi ** 2 * (xi - 1)
            f[[0, 6]] += w * q[0] * np.array([1 - xi, xi])
            f[[1, 5, 7, 11]] += w * q[1] * np.array([n1, n2, n3, n4])
            f[[2, 4, 8, 10]] += w * q[2] * np.array([n1, -n2, n3, -n4])
    return f


def _load_before(loads: list[Spread], x: float) -> tuple[np.ndarray, np.ndarray]:
    """The loads on a piece before ``x``: their sum (N) and their moment about ``x`` (Nm, as a sum of
    force times lever, per axis)."""
    total, moment = np.zeros(3), np.zeros(3)
    for x1, x2, q1, q2 in loads:
        upto = min(x2, x)
        if upto <= x1:
            continue
        for s, w in _gauss(x1, upto):
            q = q1 + (q2 - q1) * ((s - x1) / (x2 - x1))
            total += w * q
            moment += w * (x - s) * q
    return total, moment


def _inner_forces(piece: dict, x: float) -> np.ndarray:
    """The forces inside a member at ``x`` (metres from the piece's start), in the member's own axes:
    n, vy, vz in newtons, my, mz in newton metres.

    They follow from the balance of the part before ``x`` under what its start node puts on it and the
    load on it. ``n`` is positive in tension. ``my`` is positive when it stretches the member's -z
    side and ``mz`` its -y side. A shear is what the part before ``x`` puts on the part beyond it, which
    makes it the slope of its moment: ``vz`` of ``my``, ``vy`` of ``mz``."""
    end = piece["end"]                                                  # what the two nodes put on the piece
    total, moment = _load_before(piece["loads"], x)
    return np.array([-(end[0] + total[0]), end[1] + total[1], end[2] + total[2],
                     end[4] + x * end[2] + moment[2],
                     -end[5] + x * end[1] + moment[1]])


def _bent(piece: dict, x: float) -> np.ndarray:
    """How a piece has moved at ``x`` (metres from its start), in its own axes: u, v, w, rx, ry, rz.

    From its start node on, the slope grows by the moment over the stiffness and the deflection by the
    slope: ``w'' = my / E Iy``, ``v'' = mz / E Iz``, and the length by ``n / E A``. The integrals are taken
    piece by piece of the load, where every term is a polynomial the integration takes exactly."""
    ul, length = piece["ul"], piece["length"]
    cuts = sorted({0.0, x, *(b for x1, x2, _q1, _q2 in piece["loads"] for b in (x1, x2) if 0.0 < b < x)})
    longer, turn_y, turn_z, sag_w, sag_v = 0.0, 0.0, 0.0, 0.0, 0.0
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        for s, w in _gauss(lo, hi):
            n, _vy, _vz, my, mz = _inner_forces(piece, s)
            longer += w * n / piece["ea"]
            turn_y += w * my / piece["eiy"]
            turn_z += w * mz / piece["eiz"]
            sag_w += w * (x - s) * my / piece["eiy"]
            sag_v += w * (x - s) * mz / piece["eiz"]
    xi = x / length
    return np.array([ul[0] + longer, ul[1] + ul[5] * x + sag_v, ul[2] - ul[4] * x + sag_w,
                     (1 - xi) * ul[3] + xi * ul[9], ul[4] - turn_y, ul[5] + turn_z])


def feet(member: dict, nodes: np.ndarray) -> list[np.ndarray]:
    """Where each node of a member's chain acts on the member: the foot of the perpendicular from the
    node to the member's own axis line. A member is analysed on its own axis, never on a line that
    leans from it; a node off the axis (a column under a beam that lies to one side of it) is tied to
    its foot by a rigid arm."""
    start, along = np.array(member["axis"][0], dtype=float), np.array(member["x"], dtype=float)
    on_axis = [start + float((nodes[n] - start) @ along) * along for n in member["nodes"]]
    # A node this near the axis is on it: frame.json holds six decimals, not the axis itself.
    return [nodes[n] if np.linalg.norm(foot - nodes[n]) < ON_AXIS_M else foot for n, foot in zip(member["nodes"], on_axis)]


def _arm(reach: np.ndarray) -> np.ndarray:
    """What a point rigidly tied to a node does when the node moves: the point lies ``reach`` from it."""
    tie = np.eye(6)
    tie[:3, 3:] = -np.cross(np.eye(3), reach)      # u_point = u_node + turn x reach
    return tie


def _piece_beyond(own: list[dict], at: np.ndarray) -> tuple[dict, float]:
    """The piece of a member a station lies on and how far along it (0 to 1). A station on a joint
    belongs to the piece beyond it: a shear jumps there, and the value just beyond is the one held."""
    best = None
    for k, piece in enumerate(own):
        on, xi = _on_segment(at, piece["pa"], piece["pb"])
        key = (round(float(np.linalg.norm(on - at)), 6), xi >= 1.0 - 1e-9 and k < len(own) - 1)
        if best is None or key < best[0]:
            best = (key, piece, xi)
    return best[1], best[2]


def _stretches(said: Any, real: float) -> list[tuple[float, float, np.ndarray, np.ndarray]]:
    """A member's line loads as ``(s1, s2, q1, q2)``: from ``s1`` to ``s2`` metres along its own axis,
    ``q1`` N/m at ``s1`` and ``q2`` at ``s2`` (the model's axes). Takes what ``_line_loads`` makes, or
    one even load over the whole member: a number pushes down, three numbers push that way."""
    if isinstance(said, list) and said and isinstance(said[0], tuple):
        return said
    if not np.ndim(said):
        said = [0.0, 0.0, -float(said or 0.0)]
    pushed = np.array(said, dtype=float)
    return [(0.0, real, pushed, pushed)] if np.any(pushed) else []


def _member_lengths(m: dict, real: float) -> list[tuple[float, float, dict]]:
    """A member's lengths, ``(s1, s2, section)`` along its own axis: one, unless frame.json states ``sections``."""
    mid = {key: m[key] for key in ("areaM2", "iyM4", "izM4", "jM4")}
    stated = m.get("sections") or []
    if not stated:
        return [(0.0, real, mid)]
    whole = float(stated[-1]["toM"]) or real
    return [(float(p["fromM"]) / whole * real, float(p["toM"]) / whole * real, p) for p in stated]


def _laid(stretches: list, s_lo: float, s_hi: float, scale: float, rot: np.ndarray) -> list[Spread]:
    """The part of a member's line loads that lies on one piece of it, from ``s_lo`` to ``s_hi`` along the
    member's own axis, as loads on the piece (its own axes, metres from its start along the line it is
    analysed as, which is ``scale`` times as long as the member)."""
    laid: list[Spread] = []
    for s1, s2, q1, q2 in stretches:
        lo, hi = max(s1, s_lo), min(s2, s_hi)
        if hi - lo <= 1e-12:
            continue
        at = lambda s, s1=s1, s2=s2, q1=q1, q2=q2: q1 + (q2 - q1) * ((s - s1) / (s2 - s1))   # noqa: E731
        laid.append(((lo - s_lo) * scale, (hi - s_lo) * scale, rot @ at(lo) / scale, rot @ at(hi) / scale))
    return laid


def _span_matrices(span: dict) -> tuple[np.ndarray, np.ndarray]:
    """A span's stiffness and the loads on its nodes, in the model's axes: its two joints first and last."""
    size = 6 * span["nodes"]
    k_span, f_span = np.zeros((size, size)), np.zeros(size)
    for piece in span["pieces"]:
        k_span[np.ix_(piece["ldofs"], piece["ldofs"])] += piece["t"].T @ piece["k"] @ piece["t"]
        f_span[piece["ldofs"]] += piece["t"].T @ _fixed_end(piece["loads"], piece["length"])
    return k_span, f_span


def _condensed(span: dict) -> tuple[np.ndarray, np.ndarray]:
    """What a span puts on its two joints: its stiffness and loads with the nodes inside it condensed out
    (exact: nothing but the span's own pieces holds those nodes). A span of one piece is that piece."""
    k_span, f_span = _span_matrices(span)
    if span["nodes"] == 2:
        return k_span, f_span
    ends, inside = list(range(6)) + list(range(6 * span["nodes"] - 6, 6 * span["nodes"])), list(range(6, 6 * span["nodes"] - 6))
    span["kii"], span["kie"], span["fi"] = k_span[np.ix_(inside, inside)], k_span[np.ix_(inside, ends)], f_span[inside]
    return (k_span[np.ix_(ends, ends)] - span["kie"].T @ np.linalg.solve(span["kii"], span["kie"]),
            f_span[ends] - span["kie"].T @ np.linalg.solve(span["kii"], span["fi"]))


def _inside(span: dict, at_joints: np.ndarray) -> np.ndarray:
    """How every node of a span moved, from how its two joints did."""
    moved = np.zeros(6 * span["nodes"])
    moved[:6], moved[-6:] = at_joints[:6], at_joints[6:]
    if span["nodes"] > 2:
        moved[6:-6] = np.linalg.solve(span["kii"], span["fi"] - span["kie"] @ at_joints)
    return moved


def analyse(frame: dict, line_loads: dict, self_weight: bool = True, node_loads: Optional[dict] = None) -> dict:
    """Solves the frame under its own weight, the named line loads (by member ref: a number is an even
    load downward, three numbers an even load in the model's axes, N/m; or the stretches ``_line_loads``
    makes) and loads on nodes (by node: a force in N, or a force and a moment in N and Nm, the model's axes).
    Returns per member ``stations`` (STATIONS, 6): translation and rotation in the model's axes, and
    ``forces`` (FORCE_STATIONS, 5): n, vy, vz (N), my, mz (Nm) in the member's own axes."""
    nodes = np.array(frame["nodes"], dtype=float)
    pieces: list[dict] = []
    spans: list[dict] = []                  # the pieces between two joints of a member, and their own inner nodes
    ties: list[tuple[list[int], np.ndarray]] = []
    for m in frame["members"]:
        rot = np.array([m["x"], m["y"], m["z"]], dtype=float)        # rows: the member's axes in the model's
        # A member weighs what its own geometry does, and a line load is said per metre of it. The
        # line it is analysed as may be longer or shorter (a column runs on to the axis of the beam
        # it carries), so both are laid along that line, stretched to it: the sum is the element's
        # weight and the load on its own length, whatever the joints did to its ends. A member whose
        # section changes along its length is analysed length by length, stretched the same way.
        real = float(np.linalg.norm(np.array(m["axis"][1], dtype=float) - np.array(m["axis"][0], dtype=float)))
        on_axis = feet(m, nodes)
        run = sum(float(np.linalg.norm(q - p)) for p, q in zip(on_axis[:-1], on_axis[1:]))
        if run < MERGE_M:
            raise SimError("frame", f"{m['ref']} has no length along its own axis between its joints")
        scale = run / real
        stretches = _stretches(line_loads.get(m["ref"], 0.0), real)
        lengths = _member_lengths(m, real)
        turn = np.zeros((12, 12))
        for blk in range(4):
            turn[blk * 3:blk * 3 + 3, blk * 3:blk * 3 + 3] = rot
        stiffest = m["eNPerM2"] * m["areaM2"] / run
        reached = 0.0                       # how far along the analysed line the piece starts
        for (a, pa), (b, pb) in zip(zip(m["nodes"][:-1], on_axis[:-1]), zip(m["nodes"][1:], on_axis[1:])):
            length = float((pb - pa) @ rot[0])
            arm_a, arm_b = _arm(pa - nodes[a]), _arm(pb - nodes[b])
            if abs(length) < 1e-6:
                # Two joints at one place of the member (a beam's end on a column's top, and the column's
                # end on the beam's axis): nothing of the member lies between them, so they are held
                # together as one stiff body, both tied to that place.
                dofs = [a * 6 + i for i in range(6)] + [b * 6 + i for i in range(6)]
                tie = np.hstack([arm_a, -arm_b])
                ties.append((dofs, RIGID * stiffest * tie.T @ tie))
                continue
            if length < 0:
                raise SimError("frame", f"{m['ref']}: its joints do not follow one another along its axis")
            # Where a length of another section begins inside the piece, the piece is cut there: a span of
            # pieces between the two joints, whose inner nodes are condensed out before the frame is solved.
            cuts = [reached, *sorted(s1 * scale for s1, _s2, _p in lengths[1:] if reached + 1e-6 < s1 * scale < reached + length - 1e-6),
                    reached + length]
            spots = [pa, *(pa + (pb - pa) * ((t - reached) / length) for t in cuts[1:-1]), pb]
            arms_at = [arm_a, *([np.eye(6)] * (len(spots) - 2)), arm_b]
            span: dict = {"dofs": [a * 6 + d for d in range(6)] + [b * 6 + d for d in range(6)], "nodes": len(spots), "pieces": []}
            for k, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
                middle = (lo + hi) / 2.0 / scale
                sec = next((p for s1, s2, p in lengths if s1 - 1e-9 <= middle <= s2 + 1e-9), lengths[-1][2])
                own = m["densityKgPerM3"] * sec["areaM2"] * G_M_S2 if self_weight else 0.0
                loads = _laid([*stretches, *([(0.0, real, np.array([0.0, 0.0, -own]), np.array([0.0, 0.0, -own]))] if own else [])],
                              lo / scale, hi / scale, scale, rot)
                arms = np.zeros((12, 12))
                arms[:6, :6], arms[6:, 6:] = arms_at[k], arms_at[k + 1]
                piece = {"member": m["ref"], "pa": spots[k], "pb": spots[k + 1], "length": hi - lo, "t": turn @ arms, "rot": rot,
                         "loads": loads, "ldofs": list(range(6 * k, 6 * k + 12)),
                         "k": _local_stiffness(m["eNPerM2"], m["gNPerM2"], sec["areaM2"], sec["iyM4"], sec["izM4"], sec["jM4"], hi - lo),
                         "eiy": m["eNPerM2"] * sec["iyM4"], "eiz": m["eNPerM2"] * sec["izM4"], "ea": m["eNPerM2"] * sec["areaM2"]}
                pieces.append(piece)
                span["pieces"].append(piece)
            spans.append(span)
            reached += length
    size = 6 * len(nodes)
    k_all, f_all = np.zeros((size, size)), np.zeros(size)
    for dofs, stiff in ties:
        k_all[np.ix_(dofs, dofs)] += stiff
    for span in spans:
        k_span, f_span = _condensed(span)
        k_all[np.ix_(span["dofs"], span["dofs"])] += k_span
        f_all[span["dofs"]] += f_span
    for node, load in (node_loads or {}).items():
        load = np.asarray(load, dtype=float)
        f_all[node * 6:node * 6 + len(load)] += load
    held = {s["node"] * 6 + i for s in frame["supports"] for i in range(6)}
    free = [i for i in range(size) if i not in held]
    u = np.zeros(size)
    try:
        u[free] = np.linalg.solve(k_all[np.ix_(free, free)], f_all[free])
    except np.linalg.LinAlgError as exc:
        raise SimError("frame", "the frame is a mechanism: some part of it can move without bending anything") from exc
    reactions = k_all @ u - f_all
    for span in spans:
        moved = _inside(span, u[span["dofs"]])
        for piece in span["pieces"]:
            piece["ul"] = piece["t"] @ moved[piece["ldofs"]]
            piece["end"] = piece["k"] @ piece["ul"] - _fixed_end(piece["loads"], piece["length"])

    out: dict[str, np.ndarray] = {}
    inner: dict[str, np.ndarray] = {}
    for m in frame["members"]:
        a, b = np.array(m["axis"][0]), np.array(m["axis"][1])
        own = [p for p in pieces if p["member"] == m["ref"]]
        inner[m["ref"]] = np.zeros((FORCE_STATIONS, 5))
        for s in range(FORCE_STATIONS):
            piece, xi = _piece_beyond(own, a + (b - a) * s / (FORCE_STATIONS - 1))
            inner[m["ref"]][s] = _inner_forces(piece, xi * piece["length"])
        stations = np.zeros((STATIONS, 6))
        for s in range(STATIONS):
            at = a + (b - a) * s / (STATIONS - 1)
            piece = min(own, key=lambda p, at=at: float(np.linalg.norm(_on_segment(at, p["pa"], p["pb"])[0] - at)))
            _q, xi = _on_segment(at, piece["pa"], piece["pb"])
            local = _bent(piece, xi * piece["length"])
            stations[s, :3] = piece["rot"].T @ local[:3]
            stations[s, 3:] = piece["rot"].T @ local[3:]
        out[m["ref"]] = stations
    return {"stations": out, "forces": inner, "nodes": u.reshape(-1, 6),
            "reactionsN": {int(n): reactions[n * 6:n * 6 + 3].tolist() for n in sorted({s["node"] for s in frame["supports"]})}}


def combine(solved: list[tuple[float, dict]]) -> dict:
    """Solutions added up with factors: the method is linear, so the sum is the solution of the summed loads."""
    first = solved[0][1]
    return {"stations": {ref: sum(f * s["stations"][ref] for f, s in solved) for ref in first["stations"]},
            "forces": {ref: sum(f * s["forces"][ref] for f, s in solved) for ref in first["forces"]},
            "reactionsN": {n: [sum(f * s["reactionsN"][n][i] for f, s in solved) for i in range(3)] for n in first["reactionsN"]}}


def member_names(frame: dict, shown: int = 20) -> str:
    """The frame's members by name, for a refusal: all of them, or the first few and how many more."""
    refs = [m["ref"] for m in frame["members"]]
    if len(refs) <= shown:
        return f"its members are: {', '.join(refs)}"
    return f"the first {shown} of its {len(refs)} members are: {', '.join(refs[:shown])}"


def member_reactions(frame: dict, reactions_n: dict[int, list[float]]) -> tuple[list[dict], bool]:
    """The vertical force the support under each member carries, in newtons, positive where the
    support pushes up: ``[{member, n, at}]`` for every member that stands on a support, in the
    frame's order, and whether any support is shared.

    A member on a support at both ends gets the sum. A support that several members stand on is
    shared out evenly between them, so the values still add up to what the supports carry."""
    standing: dict[int, int] = {}
    for m in frame["members"]:
        for node in set(m["nodes"]) & set(reactions_n):
            standing[node] = standing.get(node, 0) + 1
    carried: list[dict] = []
    for m in frame["members"]:
        own = sorted(set(m["nodes"]) & set(reactions_n))
        if own:
            carried.append({"member": m, "n": sum(reactions_n[node][2] / standing[node] for node in own),
                            "at": [round(float(v), 3) for v in frame["nodes"][own[0]]]})
    return carried, any(count > 1 for count in standing.values())


def _reaction_events(carried: list[dict], total_n: float, at_t: float, said: str, sideways_n: float = 0.0) -> list[dict]:
    """What the supports carry in one case, in words: the total, what they hold sideways when the case
    pushes that way, then each supported member's own support."""
    events = [{"t": at_t, "kind": "reaction", "text": f"{said}the supports carry {round(total_n / 1000, 1) + 0.0:.1f} kN in all"}]
    if sideways_n >= SIDEWAYS_SAID_N:
        events.append({"t": at_t, "kind": "reaction", "text": f"{said}the supports hold {round(sideways_n, 3) / 1000:.1f} kN sideways"})
    for c in carried:
        ref, kn = c["member"]["ref"], round(c["n"] / 1000.0, 1) + 0.0      # as it is written: -0.04 is 0.0, and carried
        text = f"{ref} carries {kn:.1f} kN" if kn >= 0 else f"{ref} is held down with {-kn:.1f} kN: its support pulls"
        events.append({"t": at_t, "kind": "reaction", "ref": ref, "at": c["at"], "text": said + text})
    return events


def _steps(whole: np.ndarray) -> list[np.ndarray]:
    """One case's frames: the whole answer grown from nothing in STEPS steps, as stored."""
    return [(whole * step / STEPS).astype("<f4") for step in range(STEPS + 1)]


def _write_reactions(out: Path, carried: list[list[dict]]) -> dict:
    """``reactions``: a field on elements, kN, one value per supported member at every frame, the
    cases one after the other (``carried`` per case, alike in their members). Returns the item of the record."""
    (out / "reactions").mkdir(parents=True, exist_ok=True)
    write_json(out / "reactions" / "elements.json", [c["member"]["globalId"] for c in carried[0]])
    low, high, frame = 0.0, 0.0, 0
    for case in carried:
        for stored in _steps(np.array([c["n"] / 1000.0 for c in case], dtype=np.float64)):
            (out / "reactions" / f"{frame:05d}.npy").write_bytes(npy_bytes(stored, "<f4"))
            low, high, frame = min(low, float(stored.min())), max(high, float(stored.max())), frame + 1
    return {"id": "reactions", "kind": "field", "on": "element", "quantity": "force", "unit": "kN", "dtype": "<f4",
            "scale": 1.0, "offset": 0.0, "elements": "reactions/elements.json", "range": [low, high]}


def _write_forces(out: Path, frame: dict, solved: list[dict]) -> dict:
    """``forces``: a diagram per member, kN and kNm, at every frame. Returns the item of the record."""
    write_json(out / "forces" / "elements.json", [{"globalId": m["globalId"], "axis": m["axis"], "y": m["y"], "z": m["z"]}
                                                    for m in frame["members"]])
    values = []
    for column, (name, quantity, unit, along, side) in enumerate(FORCES):
        (out / "forces" / name).mkdir(parents=True, exist_ok=True)
        low, high, at = 0.0, 0.0, 0
        for case in solved:
            whole = np.stack([case["forces"][m["ref"]][:, column] for m in frame["members"]]) / 1000.0
            for stored in _steps(whole):
                (out / "forces" / name / f"{at:05d}.npy").write_bytes(npy_bytes(stored, "<f4"))
                low, high, at = min(low, float(stored.min())), max(high, float(stored.max())), at + 1
        values.append({"id": name, "quantity": quantity, "unit": unit, "along": along, "side": side, "range": [low, high]})
    return {"id": "forces", "kind": "diagram", "elements": "forces/elements.json", "stations": FORCE_STATIONS, "values": values}


def _member(frame: dict, name: str, path: str) -> dict:
    """A member of the frame by ref or GlobalId; refused by ``path`` when the frame has none."""
    for m in frame["members"]:
        if name in (m["ref"], m["globalId"]):
            return m
    raise SimError(path, f"the frame has no member '{name}'; {member_names(frame)}")


def _direction(load: dict, path: str, key: str = "direction", default: Optional[tuple] = (0.0, 0.0, -1.0)) -> np.ndarray:
    """Which way a load pushes (or a moment turns), as a unit vector in the model's axes: downward unless it says."""
    if key not in load:
        return np.array(default, dtype=float)
    way = np.array(load[key], dtype=float)
    length = float(np.linalg.norm(way))
    if way.shape != (3,) or not math.isfinite(length) or length < 1e-9:
        what = "which way the load pushes" if key == "direction" else "the axis it turns about"
        raise SimError(f"{path}.{key}", f"has no length: say {what}, as [x, y, z] in the model's axes")
    return way / length


def _reach(m: dict, said: Any, start: np.ndarray, end: np.ndarray, path: str, what: str) -> tuple[np.ndarray, float]:
    """The point of a member's line from ``start`` to ``end`` nearest to a point a scenario said, and how
    far along (0 to 1); refused at ``path`` when the point lies farther than POINT_REACH_M from the axis."""
    point = np.array(said, dtype=float)
    on, t = _on_segment(point, start, end)
    off = float(np.linalg.norm(on - point))
    if not off <= POINT_REACH_M:
        a, b = m["axis"]
        raise SimError(path, f"is {off:.2f} m from the axis of {m['ref']}, which runs from "
                       f"[{a[0]:.3f}, {a[1]:.3f}, {a[2]:.3f}] to [{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}]: {what} lies within {POINT_REACH_M} m of its member's axis")
    return on, t


def _line_loads(frame: dict, listed: list, path: str) -> dict[str, list]:
    """Line loads by member ref, as stretches ``(s1, s2, q1, q2)``: metres along the member's own axis and
    N/m in the model's axes at each end, from a list that names members by ref or GlobalId."""
    loads: dict[str, list] = {}
    for i, load in enumerate(listed):
        at = f"{path}[{i}]"
        m = _member(frame, load["member"], f"{at}.member")
        start, end = np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float)
        real = float(np.linalg.norm(end - start))
        way = _direction(load, at)
        s1 = _reach(m, load["from_m"], start, end, f"{at}.from_m", "where a line load starts")[1] * real if "from_m" in load else 0.0
        s2 = _reach(m, load["to_m"], start, end, f"{at}.to_m", "where a line load ends")[1] * real if "to_m" in load else real
        q1 = float(load["n_per_m"]) * way
        q2 = float(load.get("n_per_m_to", load["n_per_m"])) * way
        if abs(s2 - s1) < SHORTEST_STRETCH_M:
            raise SimError(f"{at}.to_m", f"lies where the load starts along {m['ref']}: a line load covers at least {SHORTEST_STRETCH_M * 1000:g} mm of its member")
        if s2 < s1:
            s1, s2, q1, q2 = s2, s1, q2, q1
        if np.any(q1) or np.any(q2):
            loads.setdefault(m["ref"], []).append((s1, s2, q1, q2))
    return loads


def _point_loads(frame: dict, listed: list, path: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Point loads as ``(member ref, the point of its line they act on, the force and moment: N and Nm)``."""
    nodes = np.array(frame["nodes"], dtype=float)
    points: list[tuple[str, np.ndarray, np.ndarray]] = []
    for i, load in enumerate(listed):
        m = _member(frame, load["member"], f"{path}[{i}].member")
        # Refused by its distance from the member's axis; it acts where the member's chain of joints
        # passes nearest, the line its node is added on (the same as the axis but where a joint lies off it).
        _reach(m, load["at_m"], np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float), f"{path}[{i}].at_m", "a point load")
        on, _t = _on_segment(np.array(load["at_m"], dtype=float), nodes[m["nodes"][0]], nodes[m["nodes"][-1]])
        points.append((m["ref"], on, np.concatenate([float(load["n"]) * _direction(load, f"{path}[{i}]"), np.zeros(3)])))
    return points


def _point_moments(frame: dict, listed: list, path: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Moments at a point as ``(member ref, the point of its line they act on, no force and the moment in Nm)``.
    A moment turns about ``about`` by the right-hand rule."""
    nodes = np.array(frame["nodes"], dtype=float)
    points: list[tuple[str, np.ndarray, np.ndarray]] = []
    for i, load in enumerate(listed):
        m = _member(frame, load["member"], f"{path}[{i}].member")
        # Refused by its distance from the member's axis; it acts where the member's chain of joints
        # passes nearest, the line its node is added on (the same as the axis but where a joint lies off it).
        _reach(m, load["at_m"], np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float), f"{path}[{i}].at_m", "a point moment")
        on, _t = _on_segment(np.array(load["at_m"], dtype=float), nodes[m["nodes"][0]], nodes[m["nodes"][-1]])
        points.append((m["ref"], on, np.concatenate([np.zeros(3), float(load["nm"]) * _direction(load, f"{path}[{i}]", "about", None)])))
    return points


def place_point_loads(frame: dict, cases: list[dict]) -> tuple[dict, set]:
    """The frame with a node wherever a case's point load or point moment acts, and each case's ``nodes``
    filled in: the force and moment on a node (N and Nm, six numbers), by node. Nodes are only added, so
    every node the frame had keeps its number. Also says which kinds of them ("load", "moment") fall
    between two of their member's diagram stations: empty when none does."""
    nodes = [list(n) for n in frame["nodes"]]
    chains = {m["ref"]: list(m["nodes"]) for m in frame["members"]}
    axes = {m["ref"]: (np.array(m["axis"][0], dtype=float), np.array(m["axis"][1], dtype=float)) for m in frame["members"]}
    between: set = set()
    for case in cases:
        case["nodes"] = {}
        for ref, on, load in case["points"]:
            if not np.any(load):
                continue
            chain = chains[ref]
            a, b = np.array(nodes[chain[0]]), np.array(nodes[chain[-1]])
            node = next((n for n in chain if np.linalg.norm(np.array(nodes[n]) - on) <= MERGE_M), None)
            if node is None:
                along = [_on_segment(np.array(nodes[n]), a, b)[1] for n in chain]
                nodes.append([round(float(v), 6) for v in on])
                node = len(nodes) - 1
                chain.insert(int(np.searchsorted(along, _on_segment(on, a, b)[1])), node)
            case["nodes"][node] = case["nodes"].get(node, np.zeros(6)) + load
            start, end = axes[ref]
            station = _on_segment(on, start, end)[1] * (FORCE_STATIONS - 1)
            if abs(station - round(station)) * float(np.linalg.norm(end - start)) / (FORCE_STATIONS - 1) > 1e-3:
                between.add("load" if np.any(load[:3]) else "moment")
    return {**frame, "nodes": nodes, "members": [{**m, "nodes": chains[m["ref"]]} for m in frame["members"]]}, between


def load_cases(frame: dict, inputs: dict) -> tuple[list[dict], list[dict]]:
    """The scenario's loads as cases ``[{id, title, self_weight, loads, points}]`` and combinations
    ``[{id, title, factors: [(case index, factor)]}]``. The plain form is the one case ``load``.
    ``points`` holds the point loads and the point moments."""
    if "cases" not in inputs:
        if "combinations" in inputs:
            raise SimError("inputs.combinations", "combinations add up load cases, and the scenario names none (inputs.cases)")
        return [{"id": "load", "title": "Load", "self_weight": bool(inputs.get("self_weight", True)),
                 "loads": _line_loads(frame, inputs.get("line_loads", []), "inputs.line_loads"),
                 "points": _point_loads(frame, inputs.get("point_loads", []), "inputs.point_loads")
                 + _point_moments(frame, inputs.get("point_moments", []), "inputs.point_moments")}], []
    for key in ("self_weight", "line_loads", "point_loads", "point_moments"):
        if key in inputs:
            raise SimError(f"inputs.{key}", "the scenario names load cases: say each load in its case, not beside them")
    seen: dict[str, int] = {}
    cases: list[dict] = []

    def named(entry: dict, path: str) -> str:
        if not _CASE_ID.fullmatch(entry["id"]):
            raise SimError(f"{path}.id", "must be a-z, 0-9, - and _, starting with a letter or a digit, at most 31 long")
        if entry["id"] in seen:
            raise SimError(f"{path}.id", "used twice")
        seen[entry["id"]] = len(seen)
        return entry["id"]

    for i, case in enumerate(inputs["cases"]):
        path = f"inputs.cases[{i}]"
        cid = named(case, path)
        loads = _line_loads(frame, case.get("line_loads", []), f"{path}.line_loads")
        points = (_point_loads(frame, case.get("point_loads", []), f"{path}.point_loads")
                  + _point_moments(frame, case.get("point_moments", []), f"{path}.point_moments"))
        own = bool(case.get("self_weight", False))
        if not own and not loads and not any(np.any(load) for _ref, _on, load in points):
            raise SimError(path, "this case holds no load: give it line_loads, point_loads, point_moments, or self_weight true")
        cases.append({"id": cid, "title": (case.get("title") or "").strip() or cid, "self_weight": own, "loads": loads, "points": points})
    index = dict(seen)
    combos: list[dict] = []
    for i, combo in enumerate(inputs.get("combinations", [])):
        path = f"inputs.combinations[{i}]"
        cid = named(combo, path)
        used: set[str] = set()
        factors = []
        for k, part in enumerate(combo["factors"]):
            if part["case"] not in index:
                raise SimError(f"{path}.factors[{k}].case", f"there is no case '{part['case']}'; the cases are: {', '.join(index)}")
            if part["case"] in used:
                raise SimError(f"{path}.factors[{k}].case", "named twice: give the case one factor")
            used.add(part["case"])
            factors.append((index[part["case"]], float(part["factor"])))
        combos.append({"id": cid, "title": (combo.get("title") or "").strip() or cid, "factors": factors})
    return cases, combos


def solve(run: Path) -> dict:
    """Runs the scenario in ``run/in`` and writes ``run/out``. Returns the result record."""
    started = time.perf_counter()
    run = Path(run)
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    frame = json.loads((run / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    cases, combos = load_cases(frame, scenario["inputs"])
    frame, between_stations = place_point_loads(frame, cases)
    own = [analyse(frame, c["loads"], c["self_weight"], c["nodes"]) for c in cases]
    solved = own + [combine([(factor, own[i]) for i, factor in combo["factors"]]) for combo in combos]
    named = [{"id": c["id"], "title": c["title"], "frames": [i * (STEPS + 1), i * (STEPS + 1) + STEPS]}
             for i, c in enumerate(cases + combos)]

    out = run / "out"
    (out / "bend").mkdir(parents=True, exist_ok=True)
    # One row per piece of geometry: every solid of a member bends as the member does.
    rows = [(part, m) for m in frame["members"] for part in m["parts"]]
    write_json(out / "bend" / "elements.json", [{"globalId": part, "axis": m["axis"]} for part, m in rows])
    events: list[dict] = []
    carried: list[list[dict]] = []
    deflection: list[float] = []
    largest, shared = 0.0, False
    for case, answer in zip(named, solved):
        full = np.stack([answer["stations"][m["ref"]] for _part, m in rows])
        for step, stored in enumerate(_steps(full)):
            (out / "bend" / f"{case['frames'][0] + step:05d}.npy").write_bytes(npy_bytes(stored, "<f4"))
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
        events += _reaction_events(on_supports, float(held[2]), at_t, said, math.hypot(float(held[0]), float(held[1])))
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
    solver = info["solver"]
    record = {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m", "storeys": model_storeys(run),
        "time": {"t0": 0.0, "dt": 1.0, "frames": len(named) * (STEPS + 1), "complete": True},
        "cases": named,
        "compression": "none", "grid": None,
        "items": [{"id": "bend", "kind": "displacement", "elements": "bend/elements.json", "stations": STATIONS,
                   "unit": "m", "range": [0.0, float(np.float32(largest)) * 1.000001 + 1e-12]},
                  _write_forces(out, frame, solved),
                  _write_reactions(out, carried),
                  {"id": "summary", "kind": "series", "file": "summary.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]}
    write_json(out / "result.json", record)
    return record
