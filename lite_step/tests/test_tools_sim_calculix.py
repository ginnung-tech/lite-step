"""The ``calculix.frame`` adapter (contract ``sim-solver`` 1.10): the built-in frame scenario, solved by
CalculiX' ``ccx`` (GPL 2 or later, run unchanged as a program of its own) with its U1 beam element.

CalculiX and ``ginnung.frame`` share no code. Where nothing twists, they agree to 1 part in 100,000 on
every displacement, reaction and diagram. CalculiX' U1 beam turns about its axis with G (Iy + Iz),
not G J: where no Poisson's ratio CalculiX takes makes that the member's G J, the member turns stiffer
than it is, the adapter says so in an ``assumed`` event, and an out-of-plane load differs by a few per
cent (measured below).

Without ``ccx`` on this computer the live tests skip, saying so; the recorded test still runs the
adapter's own reading of a ``.dat`` CalculiX 2.24 wrote for an inclined cantilever.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

from lite_step.tests.test_tools_sim import (  # noqa: F401  (fixtures)
    REPO,
    _frame_project,
    _one_member,
    frame_of,
    run_frame,
    runs,
    scenario,
)
from lite_step.tests.test_tools_sim_envs import (
    CROSSING,
    OFF_AXIS,
    ON_TOP,
    _all_frames,
    needs_uv,
)
from tools.sim import envs, runner
from tools.sim.records import check_solver

ADAPTER = REPO / "tools" / "sim" / "adapters" / "calculix.frame"
RECORDED = REPO / "lite_step" / "tests" / "fixtures" / "calculix" / "inclined-cantilever.dat"
NAMED = "calculix.frame 0.1.0"
ITEMS = ("bend", "reactions", "forces/n", "forces/vy", "forces/vz", "forces/my", "forces/mz")


def _ccx() -> str:
    """Why the live tests cannot run here, or "" when ``ccx`` is found as the runner finds it."""
    entry = json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8"))["requires"][0]
    try:
        envs.find_program(entry, 0)
    except Exception as e:  # noqa: BLE001  (the reason is the skip's text)
        return f"CalculiX' ccx is not found (on PATH, or LITE_STEP_PROGRAM_CCX): {e}"
    return ""


needs_ccx = pytest.mark.skipif(bool(_ccx()), reason=_ccx() or "ccx found")
network = pytest.mark.skipif(not os.environ.get("LITE_STEP_TEST_NETWORK"),
                             reason="installs numpy into the adapter's environment from the package index (set LITE_STEP_TEST_NETWORK=1)")


def _solve():
    spec = importlib.util.spec_from_file_location("calculix_frame_solve", ADAPTER / "solve.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _added(root: Path) -> Path:
    runner.add_adapter("calculix.frame", root)
    return root


def _both(project_dir: Path, tmp_path: Path, inputs: dict) -> tuple[dict, dict, dict]:
    ours = run_frame(project_dir, tmp_path, "both", inputs)
    theirs = runner.run_scenario(scenario(tmp_path, "both", inputs, solver="calculix.frame"),
                                 ifc=project_dir / "model" / "output.ifc", project=project_dir)
    frame = json.loads((Path(theirs["folder"]).parent / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    return ours, theirs, frame


def _agree(ours: dict, theirs: dict, items=ITEMS, within: float = 1e-5) -> None:
    """Each item to ``within`` of its largest value. CalculiX prints 7 digits, so an inner force that is
    nothing in one solver is a few millionths of the largest inner force in the other: that is the floor."""
    largest = max(float(np.abs(_all_frames(ours, f)).max()) for f in ITEMS if f.startswith("forces/"))
    for item in items:
        x, y = _all_frames(ours, item), _all_frames(theirs, item)
        assert x.shape == y.shape, item
        floor = 1e-5 * largest if item.startswith("forces/") else 1e-9
        assert np.abs(x - y).max() <= within * np.abs(x).max() + floor, f"{item}: {np.abs(x - y).max()} of {np.abs(x).max()}"


def _said(summary: dict, kinds=("deflection", "reaction")) -> list:
    return [e["text"] for e in summary["events"] if e["kind"] in kinds]


def test_the_calculix_adapter_takes_the_scenarios_of_the_built_in_frame_solver():
    ours = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.frame" / "solver.json").read_text(encoding="utf-8"))
    theirs = check_solver(json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8")))
    assert theirs["inputs"] == ours["inputs"], "one scenario file serves both: no field renamed or re-typed"
    assert theirs["outputs"] == ours["outputs"] and theirs["needs"] == ours["needs"]
    assert theirs["run"]["env"] == "uv" and theirs["source"] == "project" and theirs["level"] == "experimental"
    assert theirs["requires"][0]["program"] == "ccx" and "{program:ccx}" in theirs["run"]["argv"]
    assert "GPL" in theirs["licence"] and "unchanged" in theirs["licence"], "the licence is said as it is"
    assert "calculix.frame" in [a.id for a in runner.adapters()]


def test_every_number_in_the_deck_fits_the_20_characters_calculix_reads():
    """CalculiX reads 20 characters of a field and drops the rest without a word: the equivalent load
    -1.77635683940025e-15 Nm was read as -0.177 Nm, and a cantilever under an even load came out 4 parts
    in 10,000 off. Every number the adapter writes is at most 20 characters."""
    solve = _solve()
    assert solve.num(-1.77635683940025e-15) == "-1.7763568394e-15"
    assert float(solve.num(-1.77635683940025e-15)) == pytest.approx(-1.77635683940025e-15, rel=1e-11)
    s = 2 ** -0.5
    frame = _one_member(y=(0, 1, 0), z=(-s, 0, s), axis=((0.0, 0.0, 0.0), (3.0, 0.0, 3.0)))
    cases = [{"loads": {"beam:arm": [(0.0, 3 * 2 ** 0.5, np.array([0, 0, -2000.0]), np.array([0, 0, -2000.0]))]},
              "self_weight": True, "nodes": {}}]
    seen = []
    solve.run_ccx = lambda program, text: seen.append(text) or {"dat": RECORDED.read_text(encoding="utf-8")}
    with pytest.raises(SystemExit):        # the recording holds three load cases, not one: refused, by name
        solve.analyse(frame, cases, "ccx")
    fields = [f.strip() for line in seen[0].splitlines() if not line.startswith("*") for f in line.split(",")]
    assert fields and max(len(f) for f in fields) <= 20, max(fields, key=len)


def test_a_recorded_calculix_run_is_read_as_the_built_in_solver_reads_the_same_frame():
    """An inclined cantilever (45 degrees, so its pull and its bending both reach the support) under an
    even load, a tip load in all three directions, and its own weight: CalculiX 2.24 solved it once and
    its ``.dat`` is kept. Read back, every station, inner force and reaction is ginnung.frame's to 1
    part in 100,000. CalculiX' own reaction (RF) holds the axial part of the U1 beam with the wrong sign:
    taken from RF, the support would push this cantilever along its axis the wrong way."""
    from tools.sim import frame as F
    solve = _solve()
    s = 2 ** -0.5
    frame = _one_member(y=(0, 1, 0), z=(-s, 0, s), axis=((0.0, 0.0, 0.0), (3.0, 0.0, 3.0)))
    tip = [300.0, -500.0, -1000.0, 0.0, 0.0, 0.0]
    cases = [{"loads": {"beam:arm": [(0.0, 3 * 2 ** 0.5, np.array([0, 0, -2000.0]), np.array([0, 0, -2000.0]))]}, "self_weight": False, "nodes": {}},
             {"loads": {}, "self_weight": False, "nodes": {1: np.array(tip)}},
             {"loads": {}, "self_weight": True, "nodes": {}}]
    decks = []
    solve.run_ccx = lambda program, text: decks.append(text) or {"dat": RECORDED.read_text(encoding="utf-8")}
    solved, stiffer = solve.analyse(frame, cases, "ccx")
    assert len(decks) == 1 and decks[0].count("*STEP") == 3, "one CalculiX run for every case"
    refs = [F.analyse(frame, {"beam:arm": 2000.0}, self_weight=False),
            F.analyse(frame, {}, self_weight=False, node_loads={1: tip}),
            F.analyse(frame, {}, self_weight=True)]
    for ref, got in zip(refs, solved):
        for key in ("stations", "forces"):
            x, y = ref[key]["beam:arm"], got[key]["beam:arm"]
            assert np.abs(x - y).max() <= 1e-5 * np.abs(x).max(), f"{key}: {np.abs(x - y).max()} of {np.abs(x).max()}"
        r, held = np.array(ref["reactionsN"][0]), np.array(got["reactionsN"][0])
        assert np.abs(r - held).max() <= 1e-5 * np.abs(r).max(), (r, held)
    assert solved[1]["reactionsN"][0] == pytest.approx([-300.0, 500.0, 1000.0], rel=1e-5), "the support holds the tip load back"
    assert stiffer == {"beam:arm": pytest.approx(11.07, rel=1e-3)}, "J 4e-5 against Iy + Iz 8.3e-5 at G = E / 16: no ratio makes it"


def test_a_frame_that_moves_without_bound_is_refused_by_name():
    solve = _solve()
    frame = _one_member(y=(0, 1, 0), z=(0, 0, 1))
    text = RECORDED.read_text(encoding="utf-8").replace("5.518609E-02", "5.518609E+05")
    solve.run_ccx = lambda program, t: {"dat": text}
    cases = [{"loads": {}, "self_weight": True, "nodes": {}}] * 3
    with pytest.raises(SystemExit) as refused:
        solve.analyse(frame, cases, "ccx")
    assert "mechanism" in str(refused.value.code)


@network
@needs_uv
@needs_ccx
def test_calculix_and_the_built_in_solver_agree_on_a_portal_frame_in_its_plane(tmp_path):
    """Own weight, snow, wind in the frame's plane with a point load on the lintel, and a combination."""
    portal = _added(_frame_project(tmp_path / "portal", portal=True))
    inputs = {"cases": [{"id": "own", "title": "Own weight", "self_weight": True},
                        {"id": "snow", "title": "Snow", "line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]},
                        {"id": "wind", "title": "Wind", "line_loads": [{"member": "column:west", "n_per_m": 900, "direction": [1, 0, 0]}],
                         "point_loads": [{"member": "beam:lintel", "at_m": [1.3, 0.0, 3.3], "n": 2500}]}],
              "combinations": [{"id": "uls", "title": "1.35 own + 1.5 snow", "factors": [{"case": "own", "factor": 1.35}, {"case": "snow", "factor": 1.5}]}]}
    ours, theirs, _frame = _both(portal, tmp_path, inputs)
    assert theirs["solver"] == NAMED and theirs["frames"] == ours["frames"] == 44 and theirs["items"] == ours["items"]
    _agree(ours, theirs)
    assert np.abs(_all_frames(ours, "bend")[..., :3]).max() > 1e-4, "and the frame does move"
    assert _said(theirs) == _said(ours)
    assert "Snow: column:west carries 8.4 kN" in _said(theirs), "a column standing on its support is pushed up, not pulled"


@network
@needs_uv
@needs_ccx
def test_out_of_its_plane_the_portal_turns_stiffer_in_calculix_and_says_so(tmp_path):
    """Wind across the frame twists the lintel. U1 turns about its axis 11 times as stiff as these
    members' J says, so the frame moves 3 % less across; in its plane nothing changes."""
    portal = _added(_frame_project(tmp_path / "portal", portal=True))
    inputs = {"line_loads": [{"member": "column:west", "n_per_m": 900, "direction": [1, 0.2, 0]}],
              "point_loads": [{"member": "column:east", "at_m": [4.0, 0.0, 1.7], "n": 800, "direction": [0, 1, 0]}]}
    ours, theirs, _frame = _both(portal, tmp_path, inputs)
    x, y = _all_frames(ours, "bend")[..., :3], _all_frames(theirs, "bend")[..., :3]
    off = float(np.abs(x - y).max() / np.abs(x).max())
    assert 0.005 < off < 0.1, f"stiffer in torsion, by a few per cent: {off:.4f}"
    assert float(np.abs(y).max()) < float(np.abs(x).max())
    assumed = _said(theirs, ("assumed",))
    assert any("turns" in t and "stiffer" in t for t in assumed), assumed
    _agree(ours, theirs, items=("forces/n",), within=1e-3)


@network
@needs_uv
@needs_ccx
def test_calculix_joins_only_what_the_frame_joins(tmp_path):
    """Two beams cross where a column carries one of them; the frame joins the column to that one alone."""
    ours, theirs, _frame = _both(_added(frame_of(tmp_path / "crossing", CROSSING)), tmp_path,
                                 {"line_loads": [{"member": "beam:balanced", "n_per_m": 5000}]})
    _agree(ours, theirs)
    said = {e["ref"]: e["text"] for e in theirs["events"] if e["kind"] == "reaction" and "ref" in e}
    assert said == {e["ref"]: e["text"] for e in ours["events"] if e["kind"] == "reaction" and "ref" in e}


@network
@needs_uv
@needs_ccx
def test_calculix_and_the_built_in_solver_agree_where_joints_lie_off_a_members_axis(tmp_path):
    """A beam to one side of its columns, and a beam whose ends rest on the columns' tops: rigid arms.
    The beam 40 mm aside twists the lintel as it bends the columns sideways, and U1 turns stiffer than
    its J: sideways (the moves, vy and mz) the two differ by 0.4 % (measured with CalculiX 2.24); the
    reactions and the forces in the frame's plane agree to 1 part in 10,000."""
    ours, theirs, _frame = _both(_added(frame_of(tmp_path / "off-axis", OFF_AXIS)), tmp_path,
                                 {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]})
    _agree(ours, theirs, items=("reactions", "forces/n", "forces/vz", "forces/my"), within=1e-4)
    _agree(ours, theirs, items=("bend", "forces/vy", "forces/mz"), within=1e-2)
    ours, theirs, _frame = _both(_added(frame_of(tmp_path / "on-top", ON_TOP)), tmp_path,
                                 {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]})
    _agree(ours, theirs, within=2e-5)


@network
@needs_uv
@needs_ccx
def test_calculix_and_the_built_in_solver_agree_on_varying_loads_and_a_tapered_lintel(tmp_path):
    """A load growing along the lintel, a moment on it and a wind growing up a column, in the frame's plane."""
    from lite_step.tests.test_tools_sim import TAPERED_PORTAL
    inputs = {"cases": [{"id": "own", "title": "Own weight", "self_weight": True},
                        {"id": "drift", "title": "Drift", "line_loads": [
                            {"member": "beam:haunch", "n_per_m": 500, "n_per_m_to": 3000, "from_m": [1.3, 0.0, 3.15], "to_m": [4.1, 0.0, 3.15]}]},
                        {"id": "wind", "title": "Wind", "line_loads": [
                            {"member": "column:west", "n_per_m": 200, "n_per_m_to": 900, "direction": [1, 0, 0]}],
                         "point_moments": [{"member": "beam:haunch", "at_m": [2.6, 0.0, 3.15], "nm": 1500, "about": [0, 1, 0]}]}],
              "combinations": [{"id": "uls", "title": "1.35 own + 1.5 drift", "factors": [{"case": "own", "factor": 1.35}, {"case": "drift", "factor": 1.5}]}]}
    ours, theirs, _frame = _both(_added(frame_of(tmp_path / "tapered", TAPERED_PORTAL)), tmp_path, inputs)
    assert theirs["solver"] == NAMED
    _agree(ours, theirs)
    assert _said(theirs) == _said(ours)
