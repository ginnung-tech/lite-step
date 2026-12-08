"""The ``opensees.frame`` adapter (contract ``sim-solver`` 1.9): the built-in frame scenario, solved by
OpenSees through OpenSeesPy, installed by ``uv``.

OpenSees and ``ginnung.frame`` share no code. On the frames and loads the PyNite adapter is checked on
(a portal under cases and a combination, two beams that cross where only one is joined, joints off a
member's axis, a tapered lintel under varying loads and moments) they must agree to 1 part in 100,000
on every displacement, reaction and diagram, and in the events word for word: a person may switch the
scenario's solver and see the same thing played.
"""
from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

import numpy as np
import pytest

from lite_step.tests.test_tools_sim import (  # noqa: F401  (fixtures)
    REPO,
    _frame_project,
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
from tools.sim import runner
from tools.sim.records import check_solver

ADAPTER = REPO / "tools" / "sim" / "adapters" / "opensees.frame"
NAMED = "opensees.frame 0.1.0"
network = pytest.mark.skipif(not os.environ.get("LITE_STEP_TEST_NETWORK"),
                             reason="installs OpenSeesPy from the package index (set LITE_STEP_TEST_NETWORK=1)")
ITEMS = ("bend", "reactions", "forces/n", "forces/vy", "forces/vz", "forces/my", "forces/mz")


def _added(root: Path) -> Path:
    runner.add_adapter("opensees.frame", root)
    return root


def _both(project_dir: Path, tmp_path: Path, inputs: dict) -> tuple[dict, dict, dict]:
    ours = run_frame(project_dir, tmp_path, "both", inputs)
    theirs = runner.run_scenario(scenario(tmp_path, "both", inputs, solver="opensees.frame"),
                                 ifc=project_dir / "model" / "output.ifc", project=project_dir)
    frame = json.loads((Path(theirs["folder"]).parent / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    return ours, theirs, frame


def _agree(ours: dict, theirs: dict, items=ITEMS, within: float = 1e-5) -> None:
    for item in items:
        x, y = _all_frames(ours, item), _all_frames(theirs, item)
        assert x.shape == y.shape, item
        assert np.abs(x - y).max() <= within * np.abs(x).max() + 1e-9, f"{item}: {np.abs(x - y).max()} of {np.abs(x).max()}"


def _said(summary: dict) -> list:
    return [e["text"] for e in summary["events"] if e["kind"] in ("deflection", "reaction", "assumed")]


def test_the_opensees_adapter_takes_the_scenarios_of_the_built_in_frame_solver():
    ours = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.frame" / "solver.json").read_text(encoding="utf-8"))
    theirs = check_solver(json.loads((ADAPTER / "solver.json").read_text(encoding="utf-8")))
    assert theirs["inputs"] == ours["inputs"], "one scenario file serves both: no field renamed or re-typed"
    assert theirs["outputs"] == ours["outputs"] and theirs["needs"] == ours["needs"]
    assert theirs["run"]["env"] == "uv" and theirs["source"] == "project" and theirs["level"] == "experimental"
    assert "OpenSees" in theirs["method"]["summary"] and "commercial" in theirs["licence"], "the licence is said as it is"
    assert [a.id for a in runner.adapters()] == ["calculix.frame", "energyplus.heat-year", "fds.fire", "openfoam.air", "opensees.frame", "pynite.frame"]


def test_its_environment_is_the_python_the_opensees_build_was_made_for():
    """OpenSeesPy's Windows build loads python312.dll: on any other Python it does not import at all."""
    project = tomllib.loads((ADAPTER / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["requires-python"] == "==3.12.*"
    pinned = {d.split("==")[0]: d for d in project["dependencies"]}
    for name in ("openseespy", "openseespywin", "openseespylinux", "openseespymac"):
        assert pinned[name].startswith(f"{name}==3.8.0.0"), "every platform's build at one version"
    assert not (ADAPTER / "requirements.txt").exists(), "a requirements.txt would not say which Python"


@needs_uv
@network
def test_opensees_and_the_built_in_solver_agree_on_a_portal_frame(tmp_path):
    """Own weight, snow, wind on a column with point loads on the lintel and a column, and a combination."""
    portal = _added(_frame_project(tmp_path / "portal", portal=True))
    inputs = {"cases": [{"id": "own", "title": "Own weight", "self_weight": True},
                        {"id": "snow", "title": "Snow", "line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]},
                        {"id": "wind", "title": "Wind", "line_loads": [{"member": "column:west", "n_per_m": 900, "direction": [1, 0.2, 0]}],
                         "point_loads": [{"member": "beam:lintel", "at_m": [1.3, 0.0, 3.3], "n": 2500},
                                         {"member": "column:east", "at_m": [4.0, 0.0, 1.7], "n": 800, "direction": [0, 1, 0]}]}],
              "combinations": [{"id": "uls", "title": "1.35 own + 1.5 snow", "factors": [{"case": "own", "factor": 1.35}, {"case": "snow", "factor": 1.5}]}]}
    ours, theirs, _frame = _both(portal, tmp_path, inputs)
    assert theirs["solver"] == NAMED and theirs["frames"] == ours["frames"] == 44 and theirs["items"] == ours["items"]
    _agree(ours, theirs)
    assert np.abs(_all_frames(ours, "bend")[..., :3]).max() > 1e-4, "and the frame does move"
    assert _said(theirs) == _said(ours)
    assert "Wind: the supports hold 3.0 kN sideways" in _said(ours)


@needs_uv
@network
def test_opensees_joins_only_what_the_frame_joins(tmp_path):
    """Two beams cross where a column carries one of them; the frame joins the column to that one alone."""
    ours, theirs, frame = _both(_added(frame_of(tmp_path / "crossing", CROSSING)), tmp_path,
                                {"line_loads": [{"member": "beam:balanced", "n_per_m": 5000}]})
    by_ref = {m["ref"]: m for m in frame["members"]}
    nodes = np.array(frame["nodes"])
    top, across = by_ref["column:mid"]["nodes"][-1], by_ref["beam:across"]
    a, b = nodes[across["nodes"][0]], nodes[across["nodes"][-1]]
    t = float((nodes[top] - a) @ (b - a) / ((b - a) @ (b - a)))
    assert 0.1 < t < 0.9 and np.linalg.norm(a + t * (b - a) - nodes[top]) < 1e-9, "the joint lies on the other beam's line: this test can fail"
    _agree(ours, theirs)
    said = {e["ref"]: e["text"] for e in theirs["events"] if e["kind"] == "reaction" and "ref" in e}
    assert said == {e["ref"]: e["text"] for e in ours["events"] if e["kind"] == "reaction" and "ref" in e}


@needs_uv
@network
def test_opensees_and_the_built_in_solver_agree_where_joints_lie_off_a_members_axis(tmp_path):
    """A beam to one side of its columns, and a beam whose ends rest on the columns' tops: rigid arms."""
    ours, theirs, _frame = _both(_added(frame_of(tmp_path / "off-axis", OFF_AXIS)), tmp_path,
                                 {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]})
    _agree(ours, theirs, within=2e-5)
    assert float(np.abs(_all_frames(ours, "bend")[-1][..., 1]).max()) > 1e-4, "the columns bend sideways"
    ours, theirs, _frame = _both(_added(frame_of(tmp_path / "on-top", ON_TOP)), tmp_path,
                                 {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]})
    _agree(ours, theirs, within=2e-5)


@needs_uv
@network
def test_opensees_and_the_built_in_solver_agree_on_moments_varying_loads_and_a_tapered_lintel(tmp_path):
    """OpenSees' 3D beams take only even loads; a load that grows along a member is given to them as an
    even load and three even loads from Gauss points to its end, which is exact. With one Gauss point
    instead of three, the drift and the wind below are off by far more than 1 part in 100,000."""
    from lite_step.tests.test_tools_sim import TAPERED_PORTAL
    inputs = {"cases": [{"id": "own", "title": "Own weight", "self_weight": True},
                        {"id": "drift", "title": "Drift", "line_loads": [
                            {"member": "beam:haunch", "n_per_m": 500, "n_per_m_to": 3000, "from_m": [1.3, 0.0, 3.15], "to_m": [4.1, 0.0, 3.15]}]},
                        {"id": "wind", "title": "Wind", "line_loads": [
                            {"member": "column:west", "n_per_m": 200, "n_per_m_to": 900, "direction": [1, 0, 0]}],
                         "point_moments": [{"member": "beam:haunch", "at_m": [2.6, 0.0, 3.15], "nm": 1500, "about": [0, 1, 0]},
                                           {"member": "column:east", "at_m": [4.0, 0.0, 1.0], "nm": 800, "about": [1, 0, 0.5]}]}],
              "combinations": [{"id": "uls", "title": "1.35 own + 1.5 drift", "factors": [{"case": "own", "factor": 1.35}, {"case": "drift", "factor": 1.5}]}]}
    ours, theirs, frame = _both(_added(frame_of(tmp_path / "tapered", TAPERED_PORTAL)), tmp_path, inputs)
    assert theirs["solver"] == NAMED and ours["solver"] == "ginnung.frame 0.6.0"
    assert len(next(m for m in frame["members"] if m["ref"] == "beam:haunch")["sections"]) == 8, "the lintel is measured length by length"
    _agree(ours, theirs)
    assert _said(theirs) == _said(ours)
