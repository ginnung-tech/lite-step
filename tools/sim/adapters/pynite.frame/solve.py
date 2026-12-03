"""The frame under load, solved by PyNite (https://github.com/JWock82/Pynite, MIT).

An adapter: it reads what the runner put in ``in/`` (the scenario, and the model's beams, columns
and members as lines with stiffness), has PyNite solve it, and writes the result to ``out/`` in the
same items as the built-in ``ginnung.frame``, so the same scenario plays the same way from either.

It is started with the run folder as its working directory, and that is all it is given.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from Pynite import FEModel3D

G_M_S2 = 9.81
STATIONS, FORCE_STATIONS, STEPS = 9, 17, 10
# The diagrams: id, quantity, unit, the member's cross axis each is drawn along, and the side.
FORCES = (("n", "force", "kN", "z", 1), ("vy", "force", "kN", "y", 1), ("vz", "force", "kN", "z", 1),
          ("my", "moment", "kNm", "z", -1), ("mz", "moment", "kNm", "y", -1))
CASE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,30}")
COMBO = "c"
#: A member whose joints put it further than this off its own axis is named in the result (degrees).
LEAN_SAID_DEG = 0.01


def refuse(path: str, reason: str) -> None:
    sys.exit(f"{path}: {reason}")


def write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.ascontiguousarray(array, dtype="<f4"))


# ------------------------------------------------------------------------------- the scenario

def line_loads(frame: dict, listed: list, path: str) -> dict:
    """Line loads by member ref (N/m, downward), from a list that names members by ref or GlobalId."""
    by_name = {m["ref"]: m for m in frame["members"]} | {m["globalId"]: m for m in frame["members"]}
    loads: dict = {}
    for i, load in enumerate(listed):
        if load["member"] not in by_name:
            refuse(f"{path}[{i}].member", f"the frame has no member '{load['member']}'")
        ref = by_name[load["member"]]["ref"]
        loads[ref] = loads.get(ref, 0.0) + float(load["n_per_m"])
    return loads


def load_cases(frame: dict, inputs: dict) -> tuple:
    """The scenario's loads as cases ``[{id, title, self_weight, loads}]`` and combinations
    ``[{id, title, factors: [(case index, factor)]}]``. The plain form is the one case ``load``."""
    if "cases" not in inputs:
        if "combinations" in inputs:
            refuse("inputs.combinations", "combinations add up load cases, and the scenario names none (inputs.cases)")
        return [{"id": "load", "title": "Load", "self_weight": bool(inputs.get("self_weight", True)),
                 "loads": line_loads(frame, inputs.get("line_loads", []), "inputs.line_loads")}], []
    for key in ("self_weight", "line_loads"):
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
        own = bool(case.get("self_weight", False))
        if not own and not any(loads.values()):
            refuse(path, "this case holds no load: give it line_loads, or self_weight true")
        cases.append({"id": cid, "title": (case.get("title") or "").strip() or cid, "self_weight": own, "loads": loads})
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


# ----------------------------------------------------------------------------------- PyNite

def keep_its_joints(piece) -> None:
    """PyNite joins a member to every node that lies on its line, also one the frame does not join
    it to (two beams that cross where a column carries one of them). The frame says what is joined:
    while PyNite divides this piece it sees the piece's own two nodes and no other."""
    divide = piece.descritize

    def between_its_own_nodes() -> None:
        model, every = piece.model, piece.model.nodes
        model.nodes = {piece.i_node.name: piece.i_node, piece.j_node.name: piece.j_node}
        try:
            divide()
        finally:
            model.nodes = every

    piece.descritize = between_its_own_nodes


def analyse(frame: dict, loads: dict, self_weight: bool) -> dict:
    """One load case, solved by PyNite. Per member ``stations`` (STATIONS, 6): translation and rotation
    in the model's axes, and ``forces`` (FORCE_STATIONS, 5): n, vy, vz (N), my, mz (Nm) in the member's
    own axes; what every support carries (N, the model's axes); and ``leanDeg``, by member, where the
    line between a member's joints is not its own axis."""
    nodes = np.array(frame["nodes"], dtype=float)
    model = FEModel3D()
    for i, p in enumerate(nodes):
        model.add_node(f"n{i}", float(p[0]), float(p[1]), float(p[2]))
    for s in frame["supports"]:
        model.def_support(f"n{s['node']}", True, True, True, True, True, True)
    pieces: dict = {}
    lean: dict = {}
    for k, m in enumerate(frame["members"]):
        poisson = m["eNPerM2"] / (2.0 * m["gNPerM2"]) - 1.0
        model.add_material(f"mat{k}", m["eNPerM2"], m["gNPerM2"], poisson, m["densityKgPerM3"])
        model.add_section(f"sec{k}", m["areaM2"], m["iyM4"], m["izM4"], m["jM4"])
        # A member weighs what its own geometry does. The line it is analysed as may be longer or
        # shorter (a column runs on to the axis of the beam it carries), so its weight is spread
        # along that line: the sum is the element's weight, whatever the joints did to its ends.
        real = float(np.linalg.norm(np.array(m["axis"][1]) - np.array(m["axis"][0])))
        run = sum(float(np.linalg.norm(nodes[b] - nodes[a])) for a, b in zip(m["nodes"][:-1], m["nodes"][1:]))
        load = (m["densityKgPerM3"] * m["areaM2"] * G_M_S2 * real / run if self_weight else 0.0) + float(loads.get(m["ref"], 0.0))
        for p, (a, b) in enumerate(zip(m["nodes"][:-1], m["nodes"][1:])):
            name = f"m{k}_{p}"
            model.add_member(name, f"n{a}", f"n{b}", f"mat{k}", f"sec{k}")
            piece = model.members[name]
            keep_its_joints(piece)
            # PyNite's own cross axes, turned about the member until they are the model's. PyNite runs
            # a member from node to node. Where a joint moved an end sideways (a column under a beam
            # that lies off its axis) that line leans from the member's own, and the cross axes are
            # then the nearest to the model's that stand square to it.
            own = np.array(piece.T())[:3, :3]
            across = (float(np.dot(m["y"], own[1])), float(np.dot(m["y"], own[2])))
            if np.hypot(*across) < 1e-6:
                refuse("frame", f"{m['ref']}: the line between its joints runs along its own cross axis, so its section cannot be placed on it")
            piece.rotation = float(np.degrees(np.arctan2(across[1], across[0])))
            turned = np.array(piece.T())[:3, :3]
            off = float(np.degrees(np.arccos(np.clip(abs(float(np.dot(turned[0], m["x"]))), 0.0, 1.0))))
            if off > LEAN_SAID_DEG:
                lean[m["ref"]] = max(off, lean.get(m["ref"], 0.0))
            if load:
                model.add_member_dist_load(name, "FZ", -load, -load, case=COMBO)
            pieces.setdefault(m["ref"], []).append({"piece": piece, "a": nodes[a], "b": nodes[b], "axes": turned,
                                                    "length": float(np.linalg.norm(nodes[b] - nodes[a]))})
    model.add_load_combo(COMBO, {COMBO: 1.0})
    try:
        model.analyze_linear(check_stability=True)
    except Exception as exc:  # PyNite says a mechanism in its own words
        refuse("frame", f"PyNite could not solve the frame ({type(exc).__name__}: {exc})")

    def nearest(own: list, at: np.ndarray, beyond: bool) -> tuple:
        """The piece a point of the member's axis lies on, and how far along it (metres). ``beyond``
        takes the later piece at a joint, as a diagram does; a point past the last node stays on it."""
        best = None
        for part in own:
            x = float(np.clip(np.dot(at - part["a"], part["b"] - part["a"]) / part["length"], 0.0, part["length"]))
            off = float(np.linalg.norm(part["a"] + (part["b"] - part["a"]) * x / part["length"] - at))
            if best is None or off < best[0] - 1e-9 or (beyond and abs(off - best[0]) <= 1e-9):
                best = (off, part, x)
        return best[1], best[2]

    stations, forces = {}, {}
    for m in frame["members"]:
        own, a, b = pieces[m["ref"]], np.array(m["axis"][0]), np.array(m["axis"][1])
        inner = np.zeros((FORCE_STATIONS, 5))
        for s in range(FORCE_STATIONS):
            part, x = nearest(own, a + (b - a) * s / (FORCE_STATIONS - 1), beyond=True)
            piece = part["piece"]
            # PyNite counts a member's axial force and its moments the other way round.
            inner[s] = (-piece.axial(x, COMBO), piece.shear("Fy", x, COMBO), piece.shear("Fz", x, COMBO),
                        -piece.moment("My", x, COMBO), -piece.moment("Mz", x, COMBO))
        forces[m["ref"]] = inner
        moved = np.zeros((STATIONS, 6))
        for s in range(STATIONS):
            part, x = nearest(own, a + (b - a) * s / (STATIONS - 1), beyond=False)
            piece, length, axes = part["piece"], part["length"], part["axes"]
            local = np.array([piece.deflection(d, x, COMBO) for d in ("dx", "dy", "dz")])
            # At a node the section turns as the node does. Between nodes the turn is the slope of the
            # deflection, and the twist runs evenly from one end to the other.
            ends = [axes @ np.array([n.RX[COMBO], n.RY[COMBO], n.RZ[COMBO]]) for n in (piece.i_node, piece.j_node)]
            h = length * 1e-4
            if x <= h or x >= length - h:
                turn = ends[0] if x <= h else ends[1]
            else:
                slope_y = (piece.deflection("dy", x + h, COMBO) - piece.deflection("dy", x - h, COMBO)) / (2 * h)
                slope_z = (piece.deflection("dz", x + h, COMBO) - piece.deflection("dz", x - h, COMBO)) / (2 * h)
                turn = np.array([ends[0][0] + (ends[1][0] - ends[0][0]) * x / length, -slope_z, slope_y])
            moved[s, :3] = axes.T @ local
            moved[s, 3:] = axes.T @ turn
        stations[m["ref"]] = moved
    reactions = {s["node"]: [float(getattr(model.nodes[f"n{s['node']}"], key)[COMBO]) for key in ("RxnFX", "RxnFY", "RxnFZ")]
                 for s in frame["supports"]}
    return {"stations": stations, "forces": forces, "reactionsN": reactions, "leanDeg": lean}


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
    own = [analyse(frame, c["loads"], c["self_weight"]) for c in cases]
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
        total = sum(r[2] for r in answer["reactionsN"].values())
        events.append({"t": at_t, "kind": "reaction", "text": f"{said}the supports carry {total / 1000:.1f} kN in all"})
        for c in on_supports:
            ref, kn = c["member"]["ref"], c["n"] / 1000.0
            text = f"{ref} carries {kn:.1f} kN" if kn >= 0 else f"{ref} is held down with {-kn:.1f} kN: its support pulls"
            events.append({"t": at_t, "kind": "reaction", "ref": ref, "at": c["at"], "text": said + text})
    if shared:
        events.append({"t": 0.0, "kind": "assumed",
                       "text": "a support that several members stand on is shared out evenly between them in the reactions"})
    events += [{"t": 0.0, "kind": "assumed", "text": text} for text in frame["assumptions"]]
    lean = own[0]["leanDeg"]
    if lean:
        worst = max(lean, key=lean.get)
        events.append({"t": 0.0, "kind": "assumed",
                       "text": f"{len(lean)} member{'s are' if len(lean) > 1 else ' is'} analysed along the line between {'their' if len(lean) > 1 else 'its'} joints, "
                               f"which leans from the member's own axis (most for {worst}: {lean[worst]:.2f} degrees): a load along such a member also bends it, and forces are given in the axes of that line"})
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
