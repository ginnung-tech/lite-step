"""``lite-step sim``: a scenario in, a checked result out (contract ``sim-solver``).

One small model serves every test: a room 6 m x 4 m with one door 0.9 m wide and one window,
compiled once from Lite-STEP. The tests say what a person relies on: how long a room takes to
empty, what a shut door does, that a result is the same every time, that a bad scenario or a bad
result is refused where it is wrong, and that somebody else's solver runs without a token.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.sim import cli, heat, runner  # noqa: E402
from tools.sim.records import SimError, check_answer, check_question, check_result, check_solver, read_npy  # noqa: E402

ROOM = '''
from lite_step import compile_main
from lite_step.models import Project, Wall, Door, Window, Slab, Space, Box, Point, Material

T, H, LX, LY = 200, 2500, 6000, 4000


def wall(name, x0, y0, x1, y1):
    w = Wall(name=name)
    w.add(Box(name="body", start=Point(x=x0, y=y0, z=0), end=Point(x=x1, y=y1, z=H), material=Material(key="Concrete_C25-30")))
    return w


def generate_project():
    proj = Project(name="One room")
    south = wall("south", -T, -T, LX + T, 0)
    door = Door(name="main", width=900, height=2100)
    door.add(Box(name="leaf", start=Point(x=0, y=80, z=0), end=Point(x=900, y=120, z=2100), material=Material(key="Timber_C24")))
    south.opening(door, along_center=3000 + T, up=0)
    north = wall("north", -T, LY, LX + T, LY + T)
    win = Window(name="north", width=1200, height=1200)
    win.add(Box(name="glass", start=Point(x=0, y=90, z=0), end=Point(x=1200, y=110, z=1200), material=Material(key="Glass_Monolithic")))
    north.opening(win, along_center=2000 + T, up=900)
    room = Space(name="room")
    room.add(Box(start=Point(x=0, y=0, z=0), end=Point(x=LX, y=LY, z=H)))
    floor = Slab(name="floor")
    floor.add(Box(name="body", start=Point(x=-T, y=-T, z=-200), end=Point(x=LX + T, y=LY + T, z=0), material=Material(key="Concrete_C25-30")))
    proj.add(south, north, wall("west", -T, 0, 0, LY), wall("east", LX, 0, LX + T, LY), floor, room)
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
'''
DOOR, WINDOW, SPACE = "door:main:wall:south", "window:north:wall:north", "space:room"
DOOR_WIDTH_M, DOOR_FLOW = 0.9, 1.3
SHUFFLE_8_SEED_1 = [4, 3, 2, 7, 5, 6, 0, 1]


@pytest.fixture(scope="module")
def project(tmp_path_factory) -> Path:
    """A project folder with the compiled room at ``model/output.ifc``."""
    root = tmp_path_factory.mktemp("sim-project")
    (root / "model").mkdir()
    (root / "model" / "output.py").write_text(ROOM, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO), env=env,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and (root / "model" / "output.ifc").is_file(), done.stdout[-2000:] + done.stderr[-2000:]
    return root


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("LITE_STEP_SIM_RUNS", str(tmp_path / "runs"))
    return tmp_path / "runs"


def scenario(folder: Path, name: str, inputs: dict, solver: str = "ginnung.egress") -> Path:
    path = folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scenario": "1.0", "name": name, "title": name.replace("-", " "), "solver": solver,
                                "inputs": inputs}), encoding="utf-8")
    return path


def run(project: Path, tmp_path: Path, name: str, inputs: dict, **kw) -> dict:
    return runner.run_scenario(scenario(tmp_path, name, inputs), ifc=project / "model" / "output.ifc", project=project, **kw)


def series(summary: dict, series_id: str) -> list:
    doc = json.loads((Path(summary["folder"]) / "counts.json").read_text(encoding="utf-8"))
    return next(s["v"] for s in doc["series"] if s["id"] == series_id)


def test_a_room_empties_at_the_rate_its_door_allows(project, tmp_path):
    people = 20
    s = run(project, tmp_path, "twenty", {"occupants": [{"space": SPACE, "count": people}], "duration_s": 120})
    out = series(s, "people_out")
    assert out[-1] == people and out == sorted(out), "everyone leaves, and nobody comes back"
    cleared = next(e["t"] for e in s["events"] if e["kind"] == "cleared")
    by_hand = people / (DOOR_FLOW * DOOR_WIDTH_M)       # 17.1 s: the door alone
    assert by_hand - 1.0 <= cleared <= by_hand + 5.0, f"cleared after {cleared} s; the door alone takes {by_hand:.1f} s"
    assert max(series(s, "people_queueing")) > 0, "twenty people at one door wait their turn"
    doors = json.loads((Path(s["folder"]) / "doors.json").read_text(encoding="utf-8"))["states"]
    assert [d["ref"] for d in doors] == [DOOR] and doors[0]["samples"][-1][1] == 0.0, "the door opens for them and shuts after"
    assert s["level"] == "experimental" and "1.3 persons per metre" in s["method"] and s["unresolvedRefs"] == []


def test_fewer_people_leave_sooner_and_a_wider_flow_is_never_claimed(project, tmp_path):
    few = run(project, tmp_path, "five", {"occupants": [{"space": SPACE, "count": 5}], "duration_s": 120})
    many = run(project, tmp_path, "thirty", {"occupants": [{"space": SPACE, "count": 30}], "duration_s": 120})
    t_few = next(e["t"] for e in few["events"] if e["kind"] == "cleared")
    t_many = next(e["t"] for e in many["events"] if e["kind"] == "cleared")
    assert t_few < t_many
    out = series(many, "people_out")
    per_second = max(out[i + 4] - out[i] for i in range(len(out) - 4)) / 2.0     # over any 2 s
    assert per_second <= DOOR_FLOW * DOOR_WIDTH_M + 0.5, f"{per_second} persons per second through a 0.9 m door"


def test_a_shut_door_traps_everyone_and_a_named_window_lets_them_out(project, tmp_path):
    shut = run(project, tmp_path, "shut", {"occupants": [{"space": SPACE, "count": 3}], "closed": [DOOR], "duration_s": 60})
    assert series(shut, "people_out")[-1] == 0
    trapped = next(e for e in shut["events"] if e["kind"] == "trapped")
    assert "3 of 3" in trapped["text"] and SPACE in trapped["text"]

    climb = run(project, tmp_path, "climb", {"occupants": [{"space": SPACE, "count": 3}], "closed": [DOOR],
                                             "windows": [WINDOW], "duration_s": 120})
    assert series(climb, "people_out")[-1] == 3
    record = json.loads((Path(climb["folder"]) / "result.json").read_text(encoding="utf-8"))
    names = record["items"][0]["means"]
    codes = read_npy(Path(climb["folder"]) / "people" / "means-00000.npy.gz")
    assert names.index("window") + 1 in codes, "someone is shown climbing out of the window"
    assert names.index("door") + 1 not in codes


def test_the_same_scenario_gives_the_same_result_and_is_not_run_twice(project, tmp_path, runs):
    inputs = {"occupants": [{"space": SPACE, "count": 8}], "duration_s": 60}
    first = run(project, tmp_path, "same", inputs)
    again = run(project, tmp_path, "same", inputs)
    assert again["cached"] and again["runId"] == first["runId"]
    kept = (Path(first["folder"]) / "people" / "pos-00000.npy.gz").read_bytes()
    fresh = run(project, tmp_path, "same", inputs, fresh=True)
    assert not fresh["cached"] and (Path(fresh["folder"]) / "people" / "pos-00000.npy.gz").read_bytes() == kept
    other = run(project, tmp_path, "same", {**inputs, "walking_speed_m_s": 0.6})
    assert other["runId"] != first["runId"], "another input is another run"


@pytest.mark.parametrize("inputs, at, says", [
    ({"occupants": [{"space": SPACE, "count": 2}], "duration_s": 60, "speed": 2}, "inputs.speed", "unknown key"),
    ({"occupants": [{"space": SPACE, "count": 2}]}, "inputs.duration_s", "missing"),
    ({"occupants": [{"space": SPACE, "count": 0}], "duration_s": 60}, "inputs.occupants[0].count", "at least 1"),
    ({"occupants": [{"space": SPACE, "count": 2}], "duration_s": 5000}, "inputs.duration_s", "at most 1800"),
    ({"occupants": [{"space": SPACE, "count": 501}], "duration_s": 60}, "inputs.occupants", "budget of 500"),
    ({"occupants": [{"space": "space:kitchen", "count": 2}], "duration_s": 60}, "inputs", "neither a space nor a storey"),
    ({"occupants": [{"space": SPACE, "count": 2}], "closed": ["door:back"], "duration_s": 60}, "inputs.closed[0]", "not a door"),
    ({"occupants": [{"space": SPACE, "count": 400}], "duration_s": 60}, "inputs.occupants[0].count", "people standing 0.45 m apart"),
])
def test_a_scenario_that_is_wrong_is_refused_where_it_is_wrong(project, tmp_path, inputs, at, says):
    with pytest.raises(SimError) as refused:
        run(project, tmp_path, "wrong", inputs)
    assert refused.value.path == at and says in refused.value.reason, str(refused.value)


def test_a_result_is_kept_in_the_project_and_a_strangers_folder_is_left_alone(project, tmp_path):
    s = run(project, tmp_path, "kept", {"occupants": [{"space": SPACE, "count": 4}], "duration_s": 60}, keep_result=True)
    kept = project / "model" / "simulations" / "results" / "kept"
    assert Path(s["kept"]) == kept and check_result(kept)["people"] == 4
    assert not (kept / "progress.jsonl").exists(), "only the result is kept"
    run(project, tmp_path, "kept", {"occupants": [{"space": SPACE, "count": 6}], "duration_s": 60}, keep_result=True)
    assert check_result(kept)["people"] == 6, "a newer result of the same name replaces the kept one"

    stranger = project / "model" / "simulations" / "results" / "notes"
    stranger.mkdir()
    (stranger / "todo.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(SimError, match="not a kept result"):
        runner.keep(Path(s["folder"]), runner.results_dir(None, project), "notes")
    assert (stranger / "todo.txt").read_text(encoding="utf-8") == "mine"
    for bad in ("../escape", "Up", "a/b", ""):
        with pytest.raises(SimError):
            runner.keep(Path(s["folder"]), runner.results_dir(None, project), bad) if bad else runner.keep(Path(s["folder"]), runner.results_dir(None, project), "..")
    assert not (project / "model" / "simulations" / "escape").exists()


WARM = {"source": [3.0, 2.0, 1.0], "cell_m": 0.25, "frames": 4}


def test_a_workspace_that_is_the_model_folder_keeps_beside_the_scenario_and_runs_built_ins_only(project, tmp_path, capsys):
    """Ginnung's own machines work in the project's ``model/`` folder with no project around it."""
    work = tmp_path / "workdir"
    (work / "simulations").mkdir(parents=True)
    shutil.copyfile(project / "model" / "output.ifc", work / "output.ifc")
    path = scenario(work / "simulations", "leave", {"occupants": [{"space": SPACE, "count": 3}], "duration_s": 60})
    assert cli.main(["run", str(path), "--keep", "--builtin-only", "--runs", str(work / ".sim-runs"), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert Path(out["kept"]) == work / "simulations" / "results" / "leave"
    assert check_result(work / "simulations" / "results" / "leave")["people"] == 3
    assert (work / ".sim-runs").is_dir(), "run folders go where they were told to, not into a home folder"

    own_solver(project)
    theirs = scenario(project / "model" / "simulations", "theirs", WARM, solver="acme.warm-air")
    assert cli.main(["run", str(theirs), "--builtin-only", "--runs", str(work / ".sim-runs")]) == 1
    assert "only built-in solvers run here" in capsys.readouterr().err
    shutil.rmtree(project / "simulations" / "solvers" / "acme.warm-air")


def test_a_named_run_folder_is_used_and_used_again(project, tmp_path):
    inputs = {"occupants": [{"space": SPACE, "count": 2}], "duration_s": 60}
    named = tmp_path / "my-run"
    first = run(project, tmp_path, "named", inputs, run_dir=named)
    assert Path(first["folder"]) == named / "out" and sorted(p.name for p in named.iterdir()) == ["in", "out"]
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".staging")) == [], "nothing is left beside it"
    again = run(project, tmp_path, "named", {**inputs, "walking_speed_m_s": 0.9}, run_dir=named)
    assert again["runId"] != first["runId"] and (named / "out" / "result.json").is_file(), "another run takes the folder over"
    (named / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(SimError, match="not an empty folder or a run folder"):
        run(project, tmp_path, "named", inputs, run_dir=named, fresh=True)


def test_keeping_is_refused_before_the_run_when_there_is_nowhere_to_keep(project, tmp_path):
    loose = scenario(tmp_path, "loose", {"occupants": [{"space": SPACE, "count": 2}], "duration_s": 60})
    with pytest.raises(SimError, match="name the project"):
        runner.run_scenario(loose, ifc=project / "model" / "output.ifc", project=None, keep_result=True)


def own_solver(project: Path, mutate=None) -> Path:
    """The example solver, installed in the project as its own."""
    folder = project / "simulations" / "solvers" / "acme.warm-air"
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(REPO / "tools" / "sim" / "examples" / "acme.warm-air", folder)
    record = json.loads((folder / "solver.json").read_text(encoding="utf-8"))
    record["run"]["argv"][0] = sys.executable        # the tests' own Python, which has NumPy
    if mutate:
        mutate(record, folder)
    (folder / "solver.json").write_text(json.dumps(record), encoding="utf-8")
    return folder




def test_a_projects_own_solver_runs_without_a_token_and_its_result_is_checked(project, tmp_path, monkeypatch):
    def tell_tales(record, folder):
        # The solver refuses to work if it can see a token, or anything named like one.
        source = (folder / "solve.py").read_text(encoding="utf-8")
        (folder / "solve.py").write_text("import os, sys\nif any('TOKEN' in k or 'SECRET' in k for k in os.environ):\n    sys.exit('a token reached the solver')\n" + source, encoding="utf-8")

    own_solver(project, tell_tales)
    monkeypatch.setenv("GINNUNG_TOKEN", "not-for-solvers")
    monkeypatch.setenv("MY_SECRET", "nor-this")
    s = runner.run_scenario(scenario(tmp_path, "radiator", WARM, solver="acme.warm-air"),
                            ifc=project / "model" / "output.ifc", project=project)
    assert s["solver"] == "acme.warm-air 0.1.0" and s["frames"] == 4 and s["items"] == [{"id": "temperature", "kind": "field"}]
    record = json.loads((Path(s["folder"]) / "result.json").read_text(encoding="utf-8"))
    first = read_npy(Path(s["folder"]) / "temperature" / "00000.npy.gz")
    last = read_npy(Path(s["folder"]) / "temperature" / "00003.npy.gz")
    assert first.shape == tuple(record["grid"]["shape"])
    warm = lambda raw: int(((raw != 65535) & (raw > 100)).sum())  # noqa: E731 - cells more than 1 degree above the start
    assert warm(last) > warm(first) >= 1, "the warmth spreads from the spot"
    assert (first == 65535).any(), "walls are no data, not a temperature"


def test_a_solver_that_fails_or_writes_a_wrong_result_is_a_failed_run(project, tmp_path):
    def crash(record, folder):
        (folder / "solve.py").write_text("import sys\nprint('reading the model')\nsys.exit('the mesh did not converge')\n", encoding="utf-8")

    own_solver(project, crash)
    with pytest.raises(SimError) as failed:
        runner.run_scenario(scenario(tmp_path, "crash", WARM, solver="acme.warm-air"), ifc=project / "model" / "output.ifc", project=project)
    assert "exited with code 1" in failed.value.reason and "the mesh did not converge" in failed.value.reason

    def lie(record, folder):
        source = (folder / "solve.py").read_text(encoding="utf-8")
        (folder / "solve.py").write_text(source.replace('"range": [min(start, warm), max(start, warm)]', '"range": [0, 1]'), encoding="utf-8")

    own_solver(project, lie)
    with pytest.raises(SimError) as wrong:
        runner.run_scenario(scenario(tmp_path, "lie", WARM, solver="acme.warm-air"), ifc=project / "model" / "output.ifc", project=project)
    assert wrong.value.path == "items[0].range" and "outside 0 to 1" in wrong.value.reason

    def claim(record, folder):
        record["level"] = "full"

    own_solver(project, claim)
    s = runner.run_scenario(scenario(tmp_path, "claim", WARM, solver="acme.warm-air"), ifc=project / "model" / "output.ifc", project=project)
    assert s["level"] == "experimental", "a level is granted, never claimed"


def test_a_broken_solver_file_is_listed_as_refused_and_hides_no_other(project):
    folder = own_solver(project)
    record = json.loads((folder / "solver.json").read_text(encoding="utf-8"))
    record["method"]["validFor"] = ""
    (folder / "solver.json").write_text(json.dumps(record), encoding="utf-8")
    found, refused = runner.solvers(project)
    assert [s.id for s in found] == ["ginnung.egress", "ginnung.frame", "ginnung.heat-loss", "ginnung.heat-year", "ginnung.leak", "ginnung.physics", "ginnung.smoke"], "the built-in solvers are still listed"
    assert len(refused) == 1 and refused[0]["at"].endswith("method.validFor") and "non-empty" in refused[0]["reason"]
    shutil.rmtree(folder)


def test_the_built_in_solver_states_its_method_and_stays_in_step_with_the_contract():
    record = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.egress" / "solver.json").read_text(encoding="utf-8"))
    assert check_solver(record)["budget"] == {"maxPeople": 500, "maxSimulatedS": 1800}
    broken = {**record, "colour": "red"}
    with pytest.raises(SimError) as refused:
        check_solver(broken)
    assert refused.value.path == "colour" and refused.value.reason == "unknown key"


def test_the_command_line_runs_keeps_and_reports_refusals(project, tmp_path, capsys):
    path = scenario(project / "model" / "simulations", "cli", {"occupants": [{"space": SPACE, "count": 3}], "duration_s": 60})
    assert cli.main(["run", str(path), "--keep", "--json"]) == 0, "the project and its model/output.ifc are found from the scenario"
    out = json.loads(capsys.readouterr().out)
    assert out["people"] == 3 and Path(out["kept"]) == project / "model" / "simulations" / "results" / "cli"
    assert cli.main(["check", out["kept"], "--ifc", str(project / "model" / "output.ifc"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["unresolvedRefs"] == []

    bad = scenario(tmp_path, "bad", {"occupants": [], "duration_s": 60})
    assert cli.main(["run", str(bad), "--ifc", str(project / "model" / "output.ifc")]) == 1
    assert "inputs.occupants: needs at least 1 item(s)" in capsys.readouterr().err

    assert cli.main(["export", "--ifc", str(project / "model" / "output.ifc"), "--out", str(tmp_path / "x"), "--needs", "openings", "walkable"]) == 0
    capsys.readouterr()
    doors = [o for o in json.loads((tmp_path / "x" / "openings.json").read_text(encoding="utf-8"))["items"] if o["ifcClass"] == "IfcDoor"]
    assert len(doors) == 1 and doors[0]["ref"] == DOOR and doors[0]["widthM"] == pytest.approx(0.9, abs=0.01)
    grid = read_npy(tmp_path / "x" / "walkable.npy")
    assert grid.dtype == np.uint8 and 0 < grid.mean() < 1, "some of the floor is free and some is wall"


def test_the_command_line_finds_and_keeps_in_a_project_layout_clone(project, tmp_path, capsys):
    """Layout 2 (contract git-workspace): the scenario in project/simulations/, the model at
    project/models/main/output.ifc, the result kept in project/simulations/results/."""
    clone = tmp_path / "clone"
    (clone / "project" / "models" / "main").mkdir(parents=True)
    (clone / "ginnung.json").write_text("{}", encoding="utf-8")
    shutil.copy2(project / "model" / "output.ifc", clone / "project" / "models" / "main" / "output.ifc")
    path = scenario(clone / "project" / "simulations", "two", {"occupants": [{"space": SPACE, "count": 2}], "duration_s": 60})
    assert runner.find_project(path.parent) == clone.resolve()
    assert runner.results_dir(None, clone) == clone / "project" / "simulations" / "results"
    assert cli.main(["run", str(path), "--keep", "--json"]) == 0, "the model is found under project/models/main/"
    out = json.loads(capsys.readouterr().out)
    assert out["people"] == 2 and Path(out["kept"]) == (clone / "project" / "simulations" / "results" / "two").resolve()
    assert not (clone / "model").exists(), "nothing is written to the old layout's folder"


# ------------------------------------------------------------------------ the contract's own fixtures

CONTRACT = Path(__file__).resolve().parent / "fixtures" / "sim-solver"


def _contracts_checkout() -> Path | None:
    """The contract's fixtures in an ``infrastructure`` checkout beside this repository, when there is one."""
    given = os.environ.get("GINNUNG_CONTRACTS_DIR")
    for base in ([Path(given)] if given else [REPO.parent / "infrastructure" / "contracts", REPO.parent.parent / "infrastructure" / "contracts"]):
        if (base / "sim-solver" / "fixtures" / "invalid.json").is_file():
            return base / "sim-solver" / "fixtures"
    return None


def _at(doc, dotted: str):
    import re
    parts = re.findall(r"[^.\[\]]+|\[\d+\]", dotted)
    for part in parts[:-1]:
        doc = doc[int(part[1:-1])] if part.startswith("[") else doc[part]
    last = parts[-1]
    return doc, (int(last[1:-1]) if last.startswith("[") else last)


def test_the_contracts_valid_fixtures_are_read():
    egress = check_solver(json.loads((CONTRACT / "egress-solver.json").read_text(encoding="utf-8")))
    check_solver(json.loads((CONTRACT / "airflow-solver.json").read_text(encoding="utf-8")))
    from tools.sim.records import check_scenario
    check_scenario(json.loads((CONTRACT / "scenario.json").read_text(encoding="utf-8")), egress)
    assert check_result(CONTRACT / "one-room")["people"] == 3
    assert check_result(CONTRACT / "heat-box")["record"]["grid"]["shape"] == [4, 3, 2]
    per_element = check_result(CONTRACT / "frame-load")
    assert per_element["record"]["grid"] is None
    assert per_element["record"]["compression"] == "none"
    bent = check_result(CONTRACT / "bent-beam", known_refs=set())
    assert bent["record"]["items"][0]["kind"] == "displacement"
    assert bent["unresolvedRefs"] == ["0beamA00000000000000001"], "the elements a displacement names are refs like any other"
    both = check_result(CONTRACT / "bent-beam-moment", known_refs=set())
    assert [(i["id"], i["kind"], i["stations"]) for i in both["record"]["items"]] == [("bend", "displacement", 5), ("forces", "diagram", 9)],         "a member that bends, with its moment: the two items need not hold the same number of stations"
    assert read_npy(CONTRACT / "bent-beam-moment" / "forces" / "my" / "00002.npy")[0, 4] == pytest.approx(8.0)
    cases = check_result(CONTRACT / "cantilever-cases", known_refs=set())
    assert [c["id"] for c in cases["record"]["cases"]] == ["dead", "snow"]
    rooms = check_result(CONTRACT / "warm-rooms", known_refs={"space:living"})
    assert rooms["record"]["time"]["calendar"] == {"start": "2021-01-01T00:00"}
    assert rooms["unresolvedRefs"] == ["space:bed"], "the rooms a field names are refs like any other"
    assert cases["record"]["items"][0]["kind"] == "diagram"
    assert cases["unresolvedRefs"] == ["0beamA00000000000000001"], "the elements a diagram stands on are refs like any other"
    assert read_npy(CONTRACT / "cantilever-cases" / "forces" / "my" / "00001.npy")[0, 0] == pytest.approx(-9.0), "the contract's own hand check"
    leaky = check_result(CONTRACT / "leaky-box")
    assert leaky["record"]["items"][0]["kind"] == "samples"
    assert leaky["record"]["items"][0]["count"] == 2
    ours = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.egress" / "solver.json").read_text(encoding="utf-8"))
    assert ours["inputs"]["properties"].keys() == egress["inputs"]["properties"].keys(), "the built-in solver takes what the contract's fixture says"


def test_a_displacement_is_checked_against_its_arrays(tmp_path):
    def result(change):
        shutil.copytree(CONTRACT / "bent-beam", tmp_path / "r", dirs_exist_ok=True)
        doc = json.loads((CONTRACT / "bent-beam" / "result.json").read_text(encoding="utf-8"))
        change(doc["items"][0])
        (tmp_path / "r" / "result.json").write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(SimError) as refused:
            check_result(tmp_path / "r")
        return refused.value.path

    assert result(lambda item: item.update(stations=4)) == "bend/00000.npy", "the arrays hold five stations"
    assert result(lambda item: item.update(range=[0.0, 0.005])) == "items[0].range", "the beam sags 20 mm"
    assert result(lambda item: item.update(range=[-1.0, 0.02])) == "items[0].range", "a range starts at zero"
    assert result(lambda item: item.update(unit="mm")) == "items[0].unit"
    assert result(lambda item: item.update(stations=1)) == "items[0].stations"



def _broken(tmp_path, change_item=None, change_elements=None, add_items=()):
    """The broken-beam fixture, changed, checked: the path it is refused at, or None."""
    shutil.copytree(CONTRACT / "broken-beam", tmp_path / "r", dirs_exist_ok=True)
    doc = json.loads((CONTRACT / "broken-beam" / "result.json").read_text(encoding="utf-8"))
    elements = json.loads((CONTRACT / "broken-beam" / "breaks" / "elements.json").read_text(encoding="utf-8"))
    if change_item:
        change_item(doc["items"][0])
    if change_elements:
        change_elements(elements)
    for item in add_items:
        doc["items"].append(item)
    (tmp_path / "r" / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    (tmp_path / "r" / "breaks" / "elements.json").write_text(json.dumps(elements), encoding="utf-8")
    try:
        check_result(tmp_path / "r")
    except SimError as refused:
        return refused.path
    return None


def test_a_fracture_result_is_read_with_its_pieces():
    broken = check_result(CONTRACT / "broken-beam", known_refs=set())
    item = broken["record"]["items"][0]
    assert (item["kind"], item["pieces"], item["range"]) == ("fracture", 2, [0.0, 0.6])
    assert broken["unresolvedRefs"] == ["0beamA00000000000000001"], "the elements a fracture breaks are refs like any other"
    frame = read_npy(CONTRACT / "broken-beam" / "breaks" / "00000.npy")
    assert frame[1, 2] == pytest.approx(9.0), "frame 0 holds junk for the piece that appears at 1: a reader must not range-check it"


def test_a_fracture_is_checked_against_its_pieces_and_arrays(tmp_path):
    assert _broken(tmp_path) is None
    assert _broken(tmp_path, lambda i: i.update(pieces=3)) == "items[0].pieces", "the elements hold two pieces"
    assert _broken(tmp_path, lambda i: i.update(range=[0.0, 0.5])) == "items[0].range", "piece b drops 0.6 m"
    assert _broken(tmp_path, change_elements=lambda e: e[0]["pieces"][1].update(appear=3)) == "items[0].elements[0].pieces[1].appear",         "a piece appears on a frame of the result"
    assert _broken(tmp_path, change_elements=lambda e: e[0]["pieces"][0]["planes"][0].__setitem__(0, 2.0)) == "items[0].elements[0].pieces[0].planes[0]",         "a plane's normal is a unit vector"
    assert _broken(tmp_path, change_elements=lambda e: e[0]["pieces"][1].update(id="a")) == "items[0].elements[0].pieces[1].id"
    assert _broken(tmp_path, change_elements=lambda e: e[0]["pieces"][0].update(planes=[])) == "items[0].elements[0].pieces[0].planes"


def test_a_translation_of_infinite_length_is_refused_not_skipped(tmp_path):
    import numpy as np

    def poisoned(fixture, frame_file, index):
        shutil.copytree(CONTRACT / fixture, tmp_path / fixture, dirs_exist_ok=True)
        frame = tmp_path / fixture / frame_file
        data = read_npy(frame).copy()
        data[index] = np.inf
        with open(frame, "wb") as out:
            np.save(out, data)
        with pytest.raises(SimError) as refused:
            check_result(tmp_path / fixture)
        return refused.value.path

    assert poisoned("broken-beam", "breaks/00001.npy", (0, 0)) == "items[0].range", "a fracture piece"
    assert poisoned("bent-beam", "bend/00000.npy", (0, 0, 0)) == "items[0].range", "a bent element's station"


def test_an_element_may_not_both_bend_and_break(tmp_path):
    def bend(gid):
        (tmp_path / "r" / "bend").mkdir(parents=True, exist_ok=True)
        (tmp_path / "r" / "bend" / "elements.json").write_text(json.dumps([{"globalId": gid, "axis": [[0, 0, 3], [4, 0, 3]]}]), encoding="utf-8")
        import numpy as np
        for f in range(3):
            with open(tmp_path / "r" / "bend" / f"{f:05d}.npy", "wb") as out:
                np.save(out, np.zeros((1, 2, 6), dtype="<f4"))
        return {"id": "bend", "kind": "displacement", "elements": "bend/elements.json", "stations": 2, "unit": "m", "range": [0.0, 0.0]}

    shutil.copytree(CONTRACT / "broken-beam", tmp_path / "r", dirs_exist_ok=True)
    gid = json.loads((CONTRACT / "broken-beam" / "breaks" / "elements.json").read_text(encoding="utf-8"))[0]["globalId"]
    assert _broken(tmp_path, add_items=[bend("0beamB00000000000000002")]) is None, "another element may bend"
    assert _broken(tmp_path, add_items=[bend(gid)]) == "items[0].elements", "refused at the fracture's elements"

def _refusals():
    cases = json.loads((CONTRACT / "invalid.json").read_text(encoding="utf-8"))["cases"]
    return [pytest.param(c, id=f"{c['base']}: {c['why']}") for c in cases if c["base"] != "replay.json"]


@pytest.mark.parametrize("case", _refusals())
def test_every_refusal_of_the_contract_is_refused_at_its_path(case, tmp_path):
    from tools.sim.records import check_scenario
    folder = case["base"].split("/")[0] if case["base"].endswith("/result.json") else None
    source = CONTRACT / folder / "result.json" if folder else CONTRACT / case["base"]
    doc = json.loads(source.read_text(encoding="utf-8"))
    for dotted, value in case.get("set", {}).items():
        holder, key = _at(doc, dotted)
        holder[key] = value
    for dotted in case.get("delete", []):
        holder, key = _at(doc, dotted)
        del holder[key]
    with pytest.raises(SimError) as refused:
        if folder:
            shutil.copytree(CONTRACT / folder, tmp_path / "r")
            (tmp_path / "r" / "result.json").write_text(json.dumps(doc), encoding="utf-8")
            check_result(tmp_path / "r")
        elif "solver" in case["base"]:
            check_solver(doc)
        elif case["base"] == "ask-question.json":
            check_question(doc)
        elif case["base"] == "ask-answer.json":
            check_answer(doc)
        else:
            against = "heat-year-solver.json" if case["base"].startswith("heat-year") else "egress-solver.json"
            check_scenario(doc, json.loads((CONTRACT / against).read_text(encoding="utf-8")))
    assert refused.value.path == case["path"], f"{case['why']}: refused at {refused.value.path} ({refused.value.reason})"


def test_the_vendored_fixtures_are_the_contracts():
    """With an ``infrastructure`` checkout beside this repository, the copy here must equal it."""
    live = _contracts_checkout()
    if live is None:
        pytest.skip("no infrastructure checkout here: the vendored copy is what is tested")
    drift = [str(p.relative_to(CONTRACT)) for p in sorted(CONTRACT.rglob("*")) if p.is_file()
             and (not (live / p.relative_to(CONTRACT)).is_file() or (live / p.relative_to(CONTRACT)).read_bytes().replace(b"\r\n", b"\n") != p.read_bytes().replace(b"\r\n", b"\n"))]
    assert drift == [], "copy these again from infrastructure/contracts/sim-solver/fixtures"


def test_placement_uses_a_shuffle_any_implementation_can_repeat():
    from tools.sim.egress import shuffled
    assert shuffled(10, 1) == shuffled(10, 1) and sorted(shuffled(10, 1)) == list(range(10))
    assert shuffled(10, 1) != shuffled(10, 2)
    # Pinned: the C++ engine of this solver must give these exact orders.
    assert shuffled(8, 1) == SHUFFLE_8_SEED_1
    assert shuffled(1, 5) == [0] and shuffled(0, 5) == []


# ------------------------------------------------------------------------------------- the frame

FRAME_MODEL = '''
from lite_step import compile_main
from lite_step.models import Project, Column, Beam, Box, Point, Material

TIMBER = Material(key="Timber_C24")


def generate_project():
    proj = Project(name="Frame")
    parts = []
    if {portal}:
        for name, x in (("west", 0), ("east", 4000)):
            c = Column(name=name)
            c.add(Box(name="body", start=Point(x=x - 100, y=-100, z=0), end=Point(x=x + 100, y=100, z=3000), material=TIMBER))
            parts.append(c)
    beam = Beam(name="lintel")
    beam.add(Box(name="body", start=Point(x=-100, y=-100, z=3000), end=Point(x=4100, y=100, z=3300), material=TIMBER))
    proj.add(*parts, beam)
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
'''
FRAME_OF = '''
from lite_step import compile_main
from lite_step.models import Project, Column, Beam, Box, Extrude, Point, Material

TIMBER = Material(key="Timber_C24")


def column(name, x, y):
    c = Column(name=name)
    c.add(Box(name="body", start=Point(x=x - 100, y=y - 100, z=0), end=Point(x=x + 100, y=y + 100, z=3000), material=TIMBER))
    return c


def beam(name, start, end):
    b = Beam(name=name)
    b.add(Box(name="body", start=Point(x=start[0], y=start[1], z=3000), end=Point(x=end[0], y=end[1], z=3300), material=TIMBER))
    return b


def generate_project():
    proj = Project(name="Frame")
    proj.add({parts})
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
'''


def frame_of(root: Path, parts: str) -> Path:
    """A project whose model is the columns and beams named in ``parts`` (FRAME_OF), compiled."""
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(FRAME_OF.replace("{parts}", parts), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root


BEAM_B, BEAM_H, BEAM_L, E_C24, RHO_C24 = 0.2, 0.3, 4.2, 11.0e9, 420.0


def _frame_project(root: Path, portal: bool) -> Path:
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(FRAME_MODEL.replace("{portal}", str(portal)), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert (root / "model" / "output.ifc").is_file(), "the compile wrote the IFC"
    return root


def run_frame(project: Path, tmp_path: Path, name: str, inputs: dict) -> dict:
    return runner.run_scenario(scenario(tmp_path, name, inputs, solver="ginnung.frame"), ifc=project / "model" / "output.ifc", project=project)


def _bend(summary: dict) -> tuple[list, np.ndarray]:
    folder = Path(summary["folder"])
    elements = json.loads((folder / "bend" / "elements.json").read_text(encoding="utf-8"))
    return elements, read_npy(folder / "bend" / f"{summary['frames'] - 1:05d}.npy")


def test_a_beam_held_at_both_ends_sags_as_the_formula_says(tmp_path):
    """Checked by hand: an even load q on a beam built in at both ends sags q L^4 / (384 E I) in the middle."""
    project = _frame_project(tmp_path / "beam", portal=False)
    line = 4000.0
    s = run_frame(project, tmp_path, "one-beam", {"line_loads": [{"member": "beam:lintel", "n_per_m": line}]})
    frame = json.loads((Path(s["folder"]).parent / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    member = frame["members"][0]
    assert member["areaM2"] == pytest.approx(BEAM_B * BEAM_H, rel=1e-6), "the section is measured on the geometry"
    assert member["iyM4"] == pytest.approx(BEAM_B * BEAM_H ** 3 / 12, rel=1e-6)
    assert member["izM4"] == pytest.approx(BEAM_H * BEAM_B ** 3 / 12, rel=1e-6)
    assert member["axis"] == [[-0.1, 0.0, 3.15], [4.1, 0.0, 3.15]], "the axis runs through the middle of the section"
    assert member["eNPerM2"] == pytest.approx(E_C24), "stiffness from the strength grade IFC states"
    assert "C24" in member["eFrom"], "and it says where it came from"
    q = line + RHO_C24 * BEAM_B * BEAM_H * 9.81
    by_hand = q * BEAM_L ** 4 / (384 * E_C24 * BEAM_B * BEAM_H ** 3 / 12)
    elements, moved = _bend(s)
    assert moved.shape == (1, 9, 6)
    assert len(elements) == 1
    assert -moved[0, 4, 2] == pytest.approx(by_hand, rel=1e-4), f"mid-span sag {-moved[0, 4, 2] * 1000:.3f} mm; by hand {by_hand * 1000:.3f} mm"
    assert np.allclose(moved[0, [0, 8]], 0.0, atol=1e-9), "the ends neither move nor turn"
    assert any(e["kind"] == "assumed" and "lowest" in e["text"] for e in s["events"]), "what was assumed is in the result"
    assert s["unresolvedRefs"] == [], "the result names the solid that carries the beam's geometry"


def test_a_load_beside_a_columns_axis_bends_the_column_as_the_formula_says(tmp_path):
    """Checked by hand: a 2 m beam balanced on one column, lying 40 mm to one side of the column's axis,
    with 5,000 N/m on it and no weight counted. The column carries P = 10,000 N at e = 0.04 m beside its
    axis: a moment P e all the way down, which moves a point at height z sideways by P e z^2 / (2 E I)."""
    project = frame_of(tmp_path / "beside", 'column("post", 0, 0), beam("cap", (-1000, -60), (1000, 140))')
    s = run_frame(project, tmp_path, "beside", {"self_weight": False, "line_loads": [{"member": "beam:cap", "n_per_m": 5000}]})
    frame = json.loads((Path(s["folder"]).parent / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    post = next(m for m in frame["members"] if m["ref"] == "column:post")
    joint = frame["nodes"][post["nodes"][-1]]
    assert joint == pytest.approx([0.0, 0.04, 3.15], abs=1e-6), "the column is joined to the beam's axis, 40 mm beside its own"
    elements, moved = _bend(s)
    row = next(i for i, e in enumerate(elements) if e["axis"] == post["axis"])
    load, beside, stiff = 10000.0, 0.04, E_C24 * 0.2 ** 4 / 12
    for station, z in ((8, 3.0), (4, 1.5)):
        by_hand = load * beside * z ** 2 / (2 * stiff)
        assert moved[row, station, 1] == pytest.approx(by_hand, rel=1e-4), f"at {z} m: {moved[row, station, 1] * 1000:.4f} mm; by hand {by_hand * 1000:.4f} mm"
    assert abs(moved[row, 8, 0]) < 1e-9, "and it does not move the other way"
    forces = read_npy(Path(s["folder"]) / "forces" / "mz" / f"{s['frames'] - 1:05d}.npy")
    members = json.loads((Path(s["folder"]) / "forces" / "elements.json").read_text(encoding="utf-8"))
    at = next(i for i, e in enumerate(members) if e["globalId"] == post["globalId"])
    both = np.abs(np.stack([forces[at], read_npy(Path(s["folder"]) / "forces" / "my" / f"{s['frames'] - 1:05d}.npy")[at]]))
    assert both.max(axis=0) == pytest.approx(np.full(17, load * beside / 1000.0), rel=1e-4), "the moment is P e = 0.4 kNm from top to foot"
    assert any(e["kind"] == "assumed" and "rigid arm" in e["text"] for e in s["events"])


def test_two_joints_at_one_place_of_a_member_move_as_one_body():
    """A cantilever 2 m long, held at one end, with two joints at its tip: one on its axis and one 200 mm
    under it. Nothing of the member lies between them, so they are tied. A load on the lower one bends
    the beam as a load at its tip does, P L^3 / (3 E I), and the lower joint swings with the tip's turn."""
    from tools.sim import frame as frames
    e, g, b, h, length, load = 11.0e9, 0.69e9, 0.2, 0.3, 2.0, 1000.0
    beam = {"ref": "beam:arm", "axis": [[0.0, 0.0, 1.0], [length, 0.0, 1.0]], "nodes": [0, 1, 2],
            "x": [1.0, 0.0, 0.0], "y": [0.0, 1.0, 0.0], "z": [0.0, 0.0, 1.0],
            "areaM2": b * h, "iyM4": b * h ** 3 / 12, "izM4": h * b ** 3 / 12, "jM4": 1.0e-4,
            "densityKgPerM3": 420.0, "eNPerM2": e, "gNPerM2": g}
    made = {"nodes": [[0.0, 0.0, 1.0], [length, 0.0, 1.0], [length, 0.0, 0.8]], "members": [beam], "supports": [{"node": 0, "fixed": True}]}
    solved = frames.analyse(made, {}, self_weight=False, node_loads={2: [0.0, 0.0, -load]})
    tip, under = solved["nodes"][1], solved["nodes"][2]
    by_hand, turn = load * length ** 3 / (3 * e * beam["iyM4"]), load * length ** 2 / (2 * e * beam["iyM4"])
    assert -tip[2] == pytest.approx(by_hand, rel=1e-5) and tip[4] == pytest.approx(turn, rel=1e-5), "the tip sags and turns as the formula says"
    assert under[2] == pytest.approx(tip[2], rel=1e-5) and under[3:] == pytest.approx(tip[3:], rel=1e-5, abs=1e-12), "the joint under it goes with it"
    assert under[0] == pytest.approx(tip[0] - turn * 0.2, abs=1e-9), "and swings back by the turn times its 200 mm"
    assert solved["reactionsN"][0][2] == pytest.approx(load, rel=1e-6)


def test_a_portal_frame_lies_between_built_in_and_simply_supported(tmp_path):
    project = _frame_project(tmp_path / "portal", portal=True)
    s = run_frame(project, tmp_path, "portal", {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000.0}]})
    elements, moved = _bend(s)
    assert len(elements) == 3
    q, span, ei = 4000.0 + RHO_C24 * BEAM_B * BEAM_H * 9.81, 4.0, E_C24 * BEAM_B * BEAM_H ** 3 / 12
    sags = -moved[:, 4, 2]
    beam = int(np.argmax(sags))
    assert q * span ** 4 / (384 * ei) < sags[beam] < 5 * q * span ** 4 / (384 * ei), "columns hold the beam's ends less than a wall, more than a hinge"
    columns = [i for i in range(3) if i != beam]
    assert moved[columns[0], 4, 0] == pytest.approx(-moved[columns[1], 4, 0], rel=1e-4), "the columns bow alike"
    assert abs(moved[columns[0], 4, 0]) > 1e-5, "and they do bow"
    carried = float(next(e["text"] for e in s["events"] if e["kind"] == "reaction").split("carry ")[1].split(" kN")[0])
    weight = (q * BEAM_L + 2 * RHO_C24 * 0.04 * 9.81 * 3.0) / 1000
    assert carried == pytest.approx(weight, abs=0.06), "what the supports carry is what was put on"


def test_each_column_carries_half_of_what_lies_on_it_and_its_own_weight(tmp_path):
    """Checked by hand: a 200 x 300 mm C24 beam, 4.2 m long, lies on two 200 x 200 mm columns under
    4,000 N/m and its own weight. The frame is alike on both sides, so each column takes half of
    what lies on it, whatever the joints are, and its own weight on top:

    - the beam weighs 420 kg/m3 x 0.2 m x 0.3 m x 9.81 = 247.212 N/m, so it bears 4,247.212 N/m;
    - over 4.2 m that is 17,838.290 N, half of it 8,919.145 N;
    - a column is 3.0 m tall and weighs that, though the line it is analysed as runs 3.15 m, up to
      the beam's axis: 420 x 0.04 m2 x 9.81 x 3.0 = 494.424 N;
    - each support carries 8,919.145 + 494.424 = 9,413.569 N = 9.4136 kN, the two 18.8271 kN.
    """
    project = _frame_project(tmp_path / "portal", portal=True)
    s = run_frame(project, tmp_path, "reactions", {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000.0}]})
    folder = Path(s["folder"])
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    item = next(i for i in record["items"] if i["id"] == "reactions")
    assert (item["kind"], item["on"], item["quantity"], item["unit"]) == ("field", "element", "force", "kN")

    frame = json.loads((folder.parent / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    names = {m["globalId"]: m["ref"] for m in frame["members"]}
    ids = json.loads((folder / "reactions" / "elements.json").read_text(encoding="utf-8"))
    assert sorted(names[i] for i in ids) == ["column:east", "column:west"], "the members that stand on a support, by GlobalId"
    assert s["unresolvedRefs"] == [], "and the model has them"

    beam_n = (4000.0 + RHO_C24 * BEAM_B * BEAM_H * 9.81) * BEAM_L
    column_n = RHO_C24 * 0.04 * 9.81 * 3.0
    by_hand_kn = (beam_n / 2 + column_n) / 1000
    assert by_hand_kn == pytest.approx(9.4136, abs=5e-5), "the arithmetic of the docstring"
    assert s["frames"] == 11
    last = read_npy(folder / "reactions" / "00010.npy")
    assert last.dtype == np.dtype("<f4")
    assert last.shape == (2,)
    assert last.tolist() == pytest.approx([by_hand_kn, by_hand_kn], rel=1e-5), "positive: the support pushes up"
    assert float(last.astype(np.float64).sum()) == pytest.approx((beam_n + 2 * column_n) / 1000, rel=1e-5), "they add up to all that was put on"
    assert np.abs(read_npy(folder / "reactions" / "00000.npy")).max() < 1e-9, "no load, nothing to carry"
    assert read_npy(folder / "reactions" / "00005.npy").tolist() == pytest.approx([by_hand_kn / 2] * 2, rel=1e-5), "half the load, half the reaction"
    assert item["range"] == pytest.approx([0.0, by_hand_kn], rel=1e-5, abs=1e-12)

    said = [e for e in s["events"] if e["kind"] == "reaction"]
    assert said[0]["text"] == "the supports carry 18.8 kN in all", "the total is still said, first"
    assert "ref" not in said[0]
    assert {e["ref"]: e["text"] for e in said[1:]} == {"column:west": "column:west carries 9.4 kN", "column:east": "column:east carries 9.4 kN"}
    assert all(e["t"] == pytest.approx(10.0) and e["at"][2] == pytest.approx(0.0, abs=1e-6) for e in said[1:]), "at the last step, at the foot"


def test_a_frame_under_its_own_weight_alone_weighs_what_its_elements_do(tmp_path):
    """Checked by hand: two columns of 200 x 200 mm, 3.0 m tall, and a lintel of 200 x 300 mm, 4.2 m
    long, all of C24 at 420 kg/m3. A column is joined to the lintel at the lintel's axis, 150 mm above
    its own top, and that reach is no timber:

    - a column weighs 420 x 0.2 x 0.2 x 3.0 x 9.81 = 494.424 N;
    - the lintel weighs 420 x 0.2 x 0.3 x 4.2 x 9.81 = 1,038.290 N;
    - the supports carry 2 x 494.424 + 1,038.290 = 2,027.138 N, and each of the two half of it.
    """
    project = _frame_project(tmp_path / "portal", portal=True)
    s = run_frame(project, tmp_path, "own-weight", {})
    column_n = RHO_C24 * 0.2 * 0.2 * 3.0 * 9.81
    lintel_n = RHO_C24 * BEAM_B * BEAM_H * BEAM_L * 9.81
    assert 2 * column_n + lintel_n == pytest.approx(2027.138, abs=1e-3), "the arithmetic of the docstring"
    last = read_npy(Path(s["folder"]) / "reactions" / "00010.npy").astype(np.float64) * 1000.0
    assert last.shape == (2,)
    assert float(last.sum()) == pytest.approx(2 * column_n + lintel_n, rel=1e-5), "the supports carry the weight of what is built, no more"
    assert last.tolist() == pytest.approx([column_n + lintel_n / 2] * 2, rel=1e-5)


def test_a_column_shortens_under_its_own_weight_as_the_formula_says():
    """Checked by hand: a standing column of length L under its own weight q per metre is shorter by
    q (L x - x^2 / 2) / (E A) at height x: three eighths of q L^2 / (E A) half way up, half of it at the top."""
    from tools.sim import frame

    length, area, e, rho = 3.0, 0.01, 11.0e9, 420.0
    column = {"ref": "column:post", "globalId": "c", "ifcClass": "IfcColumn", "parts": ["c"], "axis": [[0, 0, 0], [0, 0, length]],
              "nodes": [0, 1], "x": [0, 0, 1], "y": [1, 0, 0], "z": [0, 1, 0], "areaM2": area, "iyM4": 8.0e-6, "izM4": 8.0e-6,
              "jM4": 1.0e-5, "densityKgPerM3": rho, "eNPerM2": e, "gNPerM2": e / 16}
    solved = frame.analyse({"nodes": [[0, 0, 0], [0, 0, length]], "members": [column], "supports": [{"node": 0, "fixed": True}]}, {}, True)
    q = rho * area * 9.81
    down = -solved["stations"]["column:post"][:, 2]
    assert down[8] == pytest.approx(q * length ** 2 / (2 * e * area), rel=1e-9), "the top"
    assert down[4] == pytest.approx(3 * q * length ** 2 / (8 * e * area), rel=1e-9), "half way up: more than half of the top's"
    assert solved["forces"]["column:post"][0, 0] == pytest.approx(-q * length, rel=1e-9), "and its foot carries all of it"


def test_a_frame_with_more_members_than_the_solver_takes_is_refused(tmp_path, monkeypatch):
    """The solver states how many members it takes (``budget.maxMembers``). Three members where it
    takes two is refused before anything is solved, with both numbers; three where it takes three runs."""
    stated = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.frame" / "solver.json").read_text(encoding="utf-8"))
    assert stated["budget"] == {"maxMembers": 2000}
    project = _frame_project(tmp_path / "portal", portal=True)
    real_solvers = runner.solvers

    def taking(most: int):
        def solvers(*args, **kw):
            found, refused = real_solvers(*args, **kw)
            for solver in found:
                if solver.id == "ginnung.frame":
                    solver.record["budget"] = {"maxMembers": most}
            return found, refused
        return solvers

    monkeypatch.setattr(runner, "solvers", taking(2))
    with pytest.raises(SimError) as refused:
        run_frame(project, tmp_path, "too-many", {})
    assert refused.value.path == "frame"
    assert "3 members" in refused.value.reason and "budget of 2" in refused.value.reason, str(refused.value)
    monkeypatch.setattr(runner, "solvers", taking(3))
    assert run_frame(project, tmp_path, "just-enough", {})["frames"] == 11, "as many members as the budget is within it"


def test_a_member_on_two_supports_gets_both_and_a_shared_support_is_shared_out():
    from tools.sim.frame import _reaction_events, member_reactions
    frame = {"nodes": [[0, 0, 0], [4, 0, 0], [2, 0, 0], [2, 0, 3]],
             "members": [{"ref": "beam:sill", "globalId": "a", "nodes": [0, 2, 1]},
                         {"ref": "column:post", "globalId": "b", "nodes": [2, 3]},
                         {"ref": "beam:top", "globalId": "c", "nodes": [3]}]}
    carried, shared = member_reactions(frame, {0: [0.0, 0.0, 1000.0], 1: [0.0, 0.0, 3000.0], 2: [5.0, 0.0, -2000.0]})
    assert shared, "the sill and the post stand on one support"
    assert [(c["member"]["ref"], c["n"]) for c in carried] == [("beam:sill", pytest.approx(3000.0)), ("column:post", pytest.approx(-1000.0))], \
        "both ends and half of the shared support; half of it for the post; nothing for a member on no support"
    assert sum(c["n"] for c in carried) == pytest.approx(2000.0), "shared out, the values still add up to the whole"
    said = _reaction_events(carried, 2000.0, 10.0, "")
    assert [e["text"] for e in said] == ["the supports carry 2.0 kN in all", "beam:sill carries 3.0 kN", "column:post is held down with 1.0 kN: its support pulls"]
    assert all(e["t"] == pytest.approx(10.0) for e in said)
    named = _reaction_events(carried, 2000.0, 21.0, "Snow: ")
    assert named[1]["text"] == "Snow: beam:sill carries 3.0 kN" and named[1]["t"] == pytest.approx(21.0), "a case is named, at its own last frame"


def test_a_frame_says_what_it_cannot_take(tmp_path, project):
    with pytest.raises(SimError) as refused:
        run_frame(project, tmp_path, "no-frame", {})
    assert refused.value.path == "frame", "a model with no members has no frame"
    assert "IfcBeam" in refused.value.reason
    frame_project = _frame_project(tmp_path / "beam", portal=False)
    with pytest.raises(SimError) as refused:
        run_frame(frame_project, tmp_path, "wrong-member", {"line_loads": [{"member": "beam:nope", "n_per_m": 1.0}]})
    assert refused.value.path == "inputs.line_loads[0].member"
    assert "beam:lintel" in refused.value.reason, "the refusal names the members there are, so the next try can be right"


def _turned_prism(b: float, h: float, length: float, degrees: float) -> np.ndarray:
    """A bar along x, b wide and h tall, turned about its own axis: its twelve triangles."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    pts = np.array([(x, c * y - s * z, s * y + c * z) for x in (0.0, length)
                    for y, z in ((-b / 2, -h / 2), (b / 2, -h / 2), (b / 2, h / 2), (-b / 2, h / 2))])
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    return np.array([[pts[q[0]], pts[q[i]], pts[q[i + 1]]] for q in quads for i in (1, 2)])


@pytest.mark.parametrize("b,h,degrees", [(0.1, 0.3, 20), (0.3, 0.1, 20), (0.3, 0.1, 0), (0.1, 0.3, -70), (0.3, 0.1, 80), (0.1, 0.3, 0)])
def test_a_section_turned_about_its_axis_keeps_its_stiff_and_its_weak_side(b, h, degrees):
    """A rafter's section is turned about its axis. Its second moments are those of the bar, about the
    axes the member says it has, whichever way it lies; and z is the axis nearer to up."""
    from tools.sim.frame import member_of
    m = member_of({"ref": "beam:rafter"}, _turned_prism(b, h, 4.0, degrees))
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    wide, tall = np.array([0.0, c, s]), np.array([0.0, -s, c])                     # the bar's own two cross axes
    about_wide, about_tall = b * h ** 3 / 12, h * b ** 3 / 12
    for axis, stated in ((m["y"], m["iyM4"]), (m["z"], m["izM4"])):
        assert stated == pytest.approx(about_wide * (axis @ wide) ** 2 + about_tall * (axis @ tall) ** 2, rel=1e-6),             f"turned {degrees}: the second moment about {np.round(axis, 3)}"
    assert m["z"][2] >= math.cos(math.radians(45.0)) - 1e-9, "z is the cross axis nearer to up"


def _one_member(y, z, axis=((0.0, 0.0, 3.0), (3.0, 0.0, 3.0))) -> dict:
    """A frame of one member held at its start: 100 x 200 mm of anything, the numbers do not matter to its forces."""
    a, b = np.array(axis[0]), np.array(axis[1])
    return {"nodes": [list(axis[0]), list(axis[1])], "supports": [{"node": 0, "fixed": True}],
            "members": [{"ref": "beam:arm", "globalId": "arm", "parts": ["arm"], "axis": [list(axis[0]), list(axis[1])], "nodes": [0, 1],
                         "x": ((b - a) / np.linalg.norm(b - a)).tolist(), "y": list(y), "z": list(z),
                         "areaM2": 0.02, "iyM4": 6.6667e-5, "izM4": 1.6667e-5, "jM4": 4.0e-5,
                         "densityKgPerM3": 420.0, "eNPerM2": 11.0e9, "gNPerM2": 0.69e9}]}


def test_a_cantilever_holds_the_shear_and_the_moment_the_formulas_say():
    """Checked by hand: a cantilever of 3 m under 2,000 N/m and no weight of its own. Beyond a point at x
    lies a load of 2,000 (3 - x) N, which the part before x holds up: that is the shear. The moment is 2,000 (3 - x)^2 / 2:
    6,000 N and 9,000 Nm at the root, 2,250 Nm half-way, nothing at the tip. The load stretches the top:
    the side the diagram's axis points to, so the moment is negative; the shear is its slope."""
    from tools.sim.frame import FORCE_STATIONS, analyse
    upright = analyse(_one_member(y=(0, 1, 0), z=(0, 0, 1)), {"beam:arm": 2000.0}, self_weight=False)["forces"]["beam:arm"]
    assert upright.shape == (FORCE_STATIONS, 5)
    n, vy, vz, my, mz = upright.T
    assert vz[0] == pytest.approx(6000.0, rel=1e-9) and my[0] == pytest.approx(-9000.0, rel=1e-9)
    assert my[8] == pytest.approx(-2250.0, rel=1e-9), "half-way"
    assert abs(vz[-1]) < 1e-6 and abs(my[-1]) < 1e-6, "nothing lies beyond the tip"
    assert np.abs(np.concatenate([n, vy, mz])).max() < 1e-6, "a load straight down neither pulls the arm nor bends it sideways"
    x = np.linspace(0.0, 3.0, FORCE_STATIONS)
    assert np.allclose(my, -2000.0 * (3.0 - x) ** 2 / 2.0, rtol=1e-9, atol=1e-6), "a parabola, as the formula says, at every station"
    assert np.allclose(np.gradient(my, x)[1:-1], vz[1:-1], rtol=1e-9, atol=1e-6), "the shear is the slope of the moment"

    # The same arm lying on its side: its y axis points up, so the same load bends it about z.
    on_its_side = analyse(_one_member(y=(0, 0, 1), z=(0, -1, 0)), {"beam:arm": 2000.0}, self_weight=False)["forces"]["beam:arm"]
    assert on_its_side[0, 1] == pytest.approx(6000.0, rel=1e-9) and on_its_side[0, 4] == pytest.approx(-9000.0, rel=1e-9), \
        "vy and mz hold what vz and my held: the moment negative again, for the top is stretched and y points to it"
    assert np.abs(on_its_side[:, [0, 2, 3]]).max() < 1e-6

    # Stood up as a post, the load runs along it: the foot is pressed with all of it, the top with nothing.
    post = analyse(_one_member(y=(1, 0, 0), z=(0, 1, 0), axis=((0.0, 0.0, 0.0), (0.0, 0.0, 3.0))), {"beam:arm": 2000.0}, self_weight=False)["forces"]["beam:arm"]
    assert post[0, 0] == pytest.approx(-6000.0, rel=1e-9) and abs(post[-1, 0]) < 1e-6, "pressed: an axial force is positive in tension"
    assert np.abs(post[:, 1:]).max() < 1e-6


def _forces(summary: dict, value: str, frame: int) -> np.ndarray:
    return read_npy(Path(summary["folder"]) / "forces" / value / f"{frame:05d}.npy").astype(np.float64)


def test_a_beam_held_at_both_ends_has_the_moments_of_the_formula_in_its_diagram(tmp_path):
    """Checked by hand: a beam built in at both ends under an even load q has q L / 2 of shear at each end,
    a moment of q L^2 / 12 stretching its top there and q L^2 / 24 stretching its underside in the middle.
    With 4,000 N/m and its own 247.212 N/m over 4.2 m: 8.919 kN, 6.243 kNm and 3.122 kNm."""
    project = _frame_project(tmp_path / "beam", portal=False)
    s = run_frame(project, tmp_path, "one-beam", {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000.0}]})
    folder = Path(s["folder"])
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    item = next(i for i in record["items"] if i["id"] == "forces")
    assert (item["kind"], item["stations"]) == ("diagram", 17)
    assert [(v["id"], v["quantity"], v["unit"], v["along"], v["side"]) for v in item["values"]] == [
        ("n", "force", "kN", "z", 1), ("vy", "force", "kN", "y", 1), ("vz", "force", "kN", "z", 1),
        ("my", "moment", "kNm", "z", -1), ("mz", "moment", "kNm", "y", -1)]
    elements = json.loads((folder / "forces" / "elements.json").read_text(encoding="utf-8"))
    assert len(elements) == 1 and elements[0]["z"] == [0.0, 0.0, 1.0], "one row per member, with the axes its values are drawn along"
    assert record["cases"] == [{"id": "load", "title": "Load", "frames": [0, 10]}], "a plain scenario is one case"

    q = (4000.0 + RHO_C24 * BEAM_B * BEAM_H * 9.81) / 1000.0
    assert q * BEAM_L / 2 == pytest.approx(8.919, abs=1e-3) and q * BEAM_L ** 2 / 12 == pytest.approx(6.243, abs=1e-3), "the arithmetic of the docstring"
    vz, my = _forces(s, "vz", 10)[0], _forces(s, "my", 10)[0]
    assert vz[0] == pytest.approx(q * BEAM_L / 2, rel=1e-5) and vz[-1] == pytest.approx(-q * BEAM_L / 2, rel=1e-5)
    assert my[0] == pytest.approx(-q * BEAM_L ** 2 / 12, rel=1e-5) and my[-1] == pytest.approx(-q * BEAM_L ** 2 / 12, rel=1e-5)
    assert my[8] == pytest.approx(q * BEAM_L ** 2 / 24, rel=1e-5), "sagging in the middle is positive"
    assert _forces(s, "my", 5)[0, 8] == pytest.approx(q * BEAM_L ** 2 / 48, rel=1e-5), "half the load, half the moment"
    assert np.abs(_forces(s, "my", 0)).max() < 1e-9
    my_range = next(v for v in item["values"] if v["id"] == "my")["range"]
    assert my_range == pytest.approx([-q * BEAM_L ** 2 / 12, q * BEAM_L ** 2 / 24], rel=1e-5), "the range spans zero and is the data's own"


def test_a_cantilever_with_a_load_at_its_tip_moves_and_holds_what_the_formulas_say():
    """Checked by hand: 3 m of 200 x 300 mm C24 with no weight of its own and 1,000 N downward at its tip.
    The tip moves P L^3 / (3 E I) = 1000 * 27 / (3 * 11e9 * 4.5e-4) = 1.8182 mm. Every section holds the
    1,000 N up, and the moment grows to P L = 3,000 Nm at the root, stretching the top."""
    from tools.sim import frame as solver
    arm = _one_member(y=(0, 1, 0), z=(0, 0, 1))
    arm["members"][0].update(areaM2=0.06, iyM4=0.2 * 0.3 ** 3 / 12, izM4=0.3 * 0.2 ** 3 / 12)
    cases, _combos = solver.load_cases(arm, {"self_weight": False, "point_loads": [{"member": "beam:arm", "at_m": [3.0, 0.0, 3.2], "n": 1000.0}]})
    placed, between = solver.place_point_loads(arm, cases)
    assert placed["nodes"] == arm["nodes"] and not between, "a load on a node the member has adds none"
    solved = solver.analyse(placed, cases[0]["loads"], cases[0]["self_weight"], cases[0]["nodes"])
    assert 1000.0 * 27 / (3 * 11.0e9 * 4.5e-4) == pytest.approx(1.8182e-3, rel=1e-4), "the arithmetic of the docstring"
    assert -solved["stations"]["beam:arm"][-1, 2] == pytest.approx(1.8182e-3, rel=1e-4)
    forces = solved["forces"]["beam:arm"]
    assert forces[:-1, 2] == pytest.approx(1000.0, rel=1e-9), "the shear is the load, all the way"
    assert forces[0, 3] == pytest.approx(-3000.0, rel=1e-9) and abs(forces[-1, 3]) < 1e-6
    assert solved["reactionsN"][0] == pytest.approx([0.0, 0.0, 1000.0], abs=1e-6)

    # The same load two thirds of the way out: a node is added there, the part beyond it holds nothing.
    cases, _combos = solver.load_cases(arm, {"self_weight": False, "point_loads": [{"member": "beam:arm", "at_m": [2.0, 0.0, 3.0], "n": 1000.0}]})
    placed, between = solver.place_point_loads(arm, cases)
    assert placed["nodes"] == [*arm["nodes"], [2.0, 0.0, 3.0]] and placed["members"][0]["nodes"] == [0, 2, 1]
    assert arm["members"][0]["nodes"] == [0, 1], "the frame as it was read is left as it was"
    assert between, "2.0 m is between two of the 17 stations of a 3 m member"
    solved = solver.analyse(placed, cases[0]["loads"], False, cases[0]["nodes"])
    forces = solved["forces"]["beam:arm"]
    assert forces[0, 3] == pytest.approx(-2000.0, rel=1e-9) and forces[0, 2] == pytest.approx(1000.0, rel=1e-9)
    assert np.abs(forces[11:, 2:4]).max() < 1e-6, "beyond the load nothing is held"
    by_hand = 1000.0 * 2.0 ** 2 * (3 * 3.0 - 2.0) / (6 * 11.0e9 * 4.5e-4)          # P a^2 (3 L - a) / (6 E I)
    assert -solved["stations"]["beam:arm"][-1, 2] == pytest.approx(by_hand, rel=1e-9), "the free end beyond the load stays straight"


def test_a_point_load_in_the_middle_of_a_built_in_beam(tmp_path):
    """Checked by hand: P in the middle of a beam built in at both ends puts P / 2 on each end, a moment
    of P L / 8 stretching the top at the ends and the underside in the middle, and sags P L^3 / (192 E I)."""
    project = _frame_project(tmp_path / "beam", portal=False)
    load = 6000.0
    middle = {"member": "beam:lintel", "at_m": [2.0, 0.0, 3.3], "n": load}                     # said on its top face
    s = run_frame(project, tmp_path, "middle", {"cases": [{"id": "post", "title": "A post", "point_loads": [middle]}]})
    vz, my = _forces(s, "vz", 10)[0], _forces(s, "my", 10)[0]
    assert vz[:8] == pytest.approx(load / 2000, rel=1e-5) and vz[8:] == pytest.approx(-load / 2000, rel=1e-5), \
        "the shear jumps at the load, and the station on it holds the value beyond"
    assert my[[0, 16]] == pytest.approx(-load * BEAM_L / 8000, rel=1e-5) and my[8] == pytest.approx(load * BEAM_L / 8000, rel=1e-5)
    _elements, moved = _bend(s)
    assert -moved[0, 4, 2] == pytest.approx(load * BEAM_L ** 3 / (192 * E_C24 * BEAM_B * BEAM_H ** 3 / 12), rel=1e-4)
    assert not any("stations" in e["text"] for e in s["events"]), "the middle is a station: nothing is cut"
    assert [e["text"] for e in s["events"] if e["kind"] == "reaction"][0] == "the supports carry 6.0 kN in all"

    off = run_frame(project, tmp_path, "off", {"self_weight": False, "point_loads": [{**middle, "at_m": [1.1, 0.0, 3.15]}]})
    assert any(e["kind"] == "assumed" and e["text"] == "a point load between two of a member's 17 stations: the moment's peak under it is not drawn"
               for e in off["events"])
    a, b = 1.2, BEAM_L - 1.2                                                    # the axis starts at x = -0.1
    assert _forces(off, "my", 10)[0][[0, 16]] == pytest.approx([-load * a * b ** 2 / BEAM_L ** 2 / 1000, -load * a ** 2 * b / BEAM_L ** 2 / 1000], rel=1e-5), \
        "P a b^2 / L^2 at the near end, P a^2 b / L^2 at the far one"


def test_wind_on_a_portal_is_held_sideways_and_tips_it_onto_one_column(tmp_path):
    """A portal with no weight of its own, 900 N/m of wind on the west column and 5,000 N sideways at the
    lintel's end. A column is 3.0 m long, so the supports hold 900 * 3.0 + 5,000 = 7,700 N sideways and
    nothing up or down in all: what one column's support carries, the other's is held down with."""
    project = _frame_project(tmp_path / "portal", portal=True)
    wind = {"cases": [{"id": "wind", "title": "Wind from the west",
                       "line_loads": [{"member": "column:west", "n_per_m": 900.0, "direction": [2.0, 0.0, 0.0]}],
                       "point_loads": [{"member": "beam:lintel", "at_m": [-0.1, 0.0, 3.15], "n": 5000.0, "direction": [1, 0, 0]}]},
                      {"id": "snow", "title": "Snow", "line_loads": [{"member": "beam:lintel", "n_per_m": 4000.0}]}]}
    s = run_frame(project, tmp_path, "wind", wind)
    said = [e["text"] for e in s["events"] if e["kind"] == "reaction"]
    assert said[:2] == ["Wind from the west: the supports carry 0.0 kN in all", "Wind from the west: the supports hold 7.7 kN sideways"]
    assert not any("-0.0" in text for text in said), "nothing is written as less than nothing"
    assert not any("sideways" in text for text in said if text.startswith("Snow")), "snow pushes nothing sideways"
    carried = read_npy(Path(s["folder"]) / "reactions" / "00010.npy").astype(np.float64)
    assert carried[0] == pytest.approx(-carried[1], rel=1e-5) and carried[1] > 1.0, "the east column is pressed down, the west one lifted"
    moved = read_npy(Path(s["folder"]) / "bend" / "00010.npy")                     # the wind's last frame
    assert moved[..., 0].min() > -1e-9 and moved[..., 0].max() > 1e-4, "the whole frame leans east"
    assert any(e["kind"] == "reaction" and "is held down with" in e["text"] and e["ref"] == "column:west" for e in s["events"])


def test_a_load_that_points_nowhere_or_lies_off_its_member_is_refused(tmp_path):
    project = _frame_project(tmp_path / "beam", portal=False)
    line = {"member": "beam:lintel", "n_per_m": 100.0}
    point = {"member": "beam:lintel", "at_m": [2.0, 0.0, 3.15], "n": 100.0}
    for name, inputs, path, says in [
            ("flat", {"line_loads": [{**line, "direction": [0, 0, 0]}]}, "inputs.line_loads[0].direction", "has no length"),
            ("flat-point", {"point_loads": [{**point, "direction": [0.0, 0.0, 0.0]}]}, "inputs.point_loads[0].direction", "has no length"),
            ("far", {"point_loads": [point, {**point, "at_m": [2.0, 0.0, 2.0]}]}, "inputs.point_loads[1].at_m", "is 1.15 m from the axis of beam:lintel, which runs from [-0.100, 0.000, 3.150] to [4.100, 0.000, 3.150]"),
            ("past-the-end", {"point_loads": [{**point, "at_m": [5.0, 0.0, 3.15]}]}, "inputs.point_loads[0].at_m", "is 0.90 m from"),
            ("whose", {"point_loads": [{**point, "member": "beam:nope"}]}, "inputs.point_loads[0].member", "beam:lintel"),
            ("two-d", {"point_loads": [{**point, "at_m": [2.0, 0.0]}]}, "inputs.point_loads[0].at_m", "3 item"),
            ("beside", {"cases": [{"id": "a", "self_weight": True}], "point_loads": [point]}, "inputs.point_loads", "say each load in its case"),
            ("empty", {"cases": [{"id": "a", "point_loads": [{**point, "n": 0.0}]}]}, "inputs.cases[0]", "holds no load")]:
        with pytest.raises(SimError) as refused:
            run_frame(project, tmp_path, name, inputs)
        assert refused.value.path == path and says in refused.value.reason, f"{name}: {refused.value.path}: {refused.value.reason}"
    alone = run_frame(project, tmp_path, "alone", {"cases": [{"id": "a", "point_loads": [point]}]})
    assert alone["frames"] == 11, "a case may hold a point load and nothing else"


def _held_beam(length: float = 4.0, both_ends: bool = True) -> dict:
    """A 200 x 300 mm C24 beam along x at 3 m, held at its start (and its end), as frame.json states it."""
    frame = _one_member(y=(0, 1, 0), z=(0, 0, 1), axis=((0.0, 0.0, 3.0), (length, 0.0, 3.0)))
    frame["members"][0].update(areaM2=0.06, iyM4=0.2 * 0.3 ** 3 / 12, izM4=0.3 * 0.2 ** 3 / 12)
    if both_ends:
        frame["supports"].append({"node": 1, "fixed": True})
    return frame


def _solved(frame: dict, inputs: dict) -> tuple[dict, set]:
    from tools.sim import frame as solver
    cases, _combos = solver.load_cases(frame, {"self_weight": False, **inputs})
    placed, between = solver.place_point_loads(frame, cases)
    return solver.analyse(placed, cases[0]["loads"], False, cases[0]["nodes"]), between


def test_a_moment_at_a_point_turns_a_member_as_the_formulas_say():
    """Checked by hand. A cantilever of 3 m, E I = 11e9 x 4.5e-4 = 4.95e6 Nm2, with 2,000 Nm at its tip
    about +y (right hand: +z turns towards +x, so the tip dips): the moment is 2,000 Nm all along,
    stretching the top (-2.000 kNm), there is no shear, the tip turns M L / E I = 1.2121e-3 and sinks
    M L^2 / (2 E I) = 1.8182 mm.

    A 4 m beam held at both ends with 3,000 Nm about +y in its middle: each end holds 3 M / (2 L) =
    1,125 N, one up and one down, the ends' moments are M / 4 = 750 Nm, and the moment jumps by the
    whole 3,000 Nm where it acts (from -1,500 to +1,500 Nm), so the middle does not sink at all."""
    e_i, moment = 11.0e9 * 0.2 * 0.3 ** 3 / 12, 2000.0
    assert e_i == pytest.approx(4.95e6) and moment * 3.0 / e_i == pytest.approx(1.2121e-3, rel=1e-4), "the arithmetic of the docstring"
    tip = {"member": "beam:arm", "at_m": [3.0, 0.0, 3.0], "nm": moment, "about": [0, 2, 0]}
    solved, between = _solved(_held_beam(3.0, both_ends=False), {"point_moments": [tip]})
    forces, moved = solved["forces"]["beam:arm"], solved["stations"]["beam:arm"]
    assert forces[:-1, 3] == pytest.approx(-moment, rel=1e-9), "the moment is the same all along, stretching the top"
    assert np.abs(forces[:, [0, 1, 2, 4]]).max() < 1e-6, "no shear, no pull, nothing sideways"
    assert moved[-1, 4] == pytest.approx(moment * 3.0 / e_i, rel=1e-9) and -moved[-1, 2] == pytest.approx(moment * 9.0 / (2 * e_i), rel=1e-9)
    assert -moved[4, 2] == pytest.approx(moment * 1.5 ** 2 / (2 * e_i), rel=1e-9), "half way out: M x^2 / (2 E I) between the nodes too"
    assert solved["reactionsN"][0] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6) and not between

    middle = {"member": "beam:arm", "at_m": [2.0, 0.0, 3.1], "nm": 3000.0, "about": [0, 1, 0]}
    solved, between = _solved(_held_beam(4.0), {"point_moments": [middle]})
    vz, my = solved["forces"]["beam:arm"][:, 2], solved["forces"]["beam:arm"][:, 3]
    assert np.abs(vz) == pytest.approx(np.full(17, 1125.0), rel=1e-9), "3 M / (2 L) of shear all along"
    assert abs(my[0]) == pytest.approx(750.0, rel=1e-9) and abs(my[16]) == pytest.approx(750.0, rel=1e-9)
    before = my[0] + vz[0] * 2.0                                          # the moment just before the middle
    assert before == pytest.approx(-1500.0, rel=1e-9) and my[8] == pytest.approx(1500.0, rel=1e-9), "it jumps by M where it acts"
    assert abs(solved["stations"]["beam:arm"][4, 2]) < 1e-12, "the middle turns but does not sink"
    assert sum(r[2] for r in solved["reactionsN"].values()) == pytest.approx(0.0, abs=1e-6) and not between

    solved, between = _solved(_held_beam(4.0), {"point_moments": [{**middle, "at_m": [1.1, 0.0, 3.0]}]})
    assert between == {"moment"}, "1.1 m is between two of the 17 stations of a 4 m member"


def test_a_load_that_grows_along_a_member_bends_it_as_the_formulas_say():
    """Checked by hand. A cantilever of 3 m, E I = 4.95e6 Nm2, under a load growing evenly from nothing at
    its root to q = 2,000 N/m at its tip: it carries q L / 2 = 3,000 N, whose centre lies 2 m out, so the
    root holds 3.000 kN and 6.000 kNm (q L^2 / 3), and the tip sinks 11 q L^4 / (120 E I) = 3.0000 mm.

    The same 2,000 N/m on the outer half only: 3,000 N whose centre lies 2.25 m out: 6.750 kNm at the root,
    and nothing of a shear on the inner half but the 3,000 N.

    A 4 m beam held at both ends under a load growing from nothing to q = 3,000 N/m: the ends hold
    3 q L / 20 = 1,800 N and 7 q L / 20 = 4,200 N, and the moments there are q L^2 / 30 = 1,600 Nm and
    q L^2 / 20 = 2,400 Nm, stretching the top."""
    e_i = 11.0e9 * 0.2 * 0.3 ** 3 / 12
    assert 11 * 2000.0 * 3.0 ** 4 / (120 * e_i) == pytest.approx(3.0e-3, rel=1e-9), "the arithmetic of the docstring"
    growing = {"member": "beam:arm", "n_per_m": 0.0, "n_per_m_to": 2000.0}
    solved, _between = _solved(_held_beam(3.0, both_ends=False), {"line_loads": [growing]})
    forces, moved = solved["forces"]["beam:arm"], solved["stations"]["beam:arm"]
    assert forces[0, 2] == pytest.approx(3000.0, rel=1e-9) and forces[0, 3] == pytest.approx(-6000.0, rel=1e-9)
    x = np.linspace(0.0, 3.0, 17)
    assert forces[:, 3] == pytest.approx(-2000.0 * (3.0 - x) ** 2 * (2 * 3.0 + x) / (6 * 3.0), rel=1e-9, abs=1e-6), \
        "the moment of a triangle beyond x at every station: q (L - x)^2 (2 L + x) / (6 L)"
    assert -moved[-1, 2] == pytest.approx(3.0e-3, rel=1e-9), "11 q L^4 / (120 E I)"
    assert solved["reactionsN"][0][2] == pytest.approx(3000.0, rel=1e-9)

    outer = {"member": "beam:arm", "n_per_m": 2000.0, "from_m": [1.5, 0.0, 3.2], "to_m": [3.0, 0.0, 3.0]}
    solved, _between = _solved(_held_beam(3.0, both_ends=False), {"line_loads": [outer]})
    forces = solved["forces"]["beam:arm"]
    assert forces[0, 3] == pytest.approx(-6750.0, rel=1e-9) and forces[:9, 2] == pytest.approx(3000.0, rel=1e-9)
    assert forces[12, 2] == pytest.approx(2000.0 * 0.75, rel=1e-9), "2.25 m out, 0.75 m of the load lies beyond"
    turned, _between = _solved(_held_beam(3.0, both_ends=False), {"line_loads": [{**outer, "from_m": outer["to_m"], "to_m": outer["from_m"]}]})
    assert np.allclose(turned["forces"]["beam:arm"], forces, rtol=1e-12, atol=1e-9), "from and to may be said either way round"

    solved, _between = _solved(_held_beam(4.0), {"line_loads": [{"member": "beam:arm", "n_per_m": 0.0, "n_per_m_to": 3000.0}]})
    held = solved["reactionsN"]
    assert held[0][2] == pytest.approx(1800.0, rel=1e-9) and held[1][2] == pytest.approx(4200.0, rel=1e-9)
    my = solved["forces"]["beam:arm"][:, 3]
    assert my[0] == pytest.approx(-1600.0, rel=1e-9) and my[16] == pytest.approx(-2400.0, rel=1e-9)


def test_an_even_load_said_the_new_way_is_the_even_load_it_was():
    """A load with n_per_m_to equal to n_per_m, from the start of the axis to its end, is the load the
    plain line load always was: the same numbers in every array."""
    plain, _between = _solved(_held_beam(4.0), {"line_loads": [{"member": "beam:arm", "n_per_m": 1500.0}]})
    said, _between = _solved(_held_beam(4.0), {"line_loads": [{"member": "beam:arm", "n_per_m": 1500.0, "n_per_m_to": 1500.0,
                                                               "from_m": [0.0, 0.0, 3.0], "to_m": [4.0, 0.0, 3.0]}]})
    for key in ("stations", "forces"):
        assert np.allclose(said[key]["beam:arm"], plain[key]["beam:arm"], rtol=1e-12, atol=1e-12), key
    by_hand = 1500.0 * 4.0 ** 4 / (384 * 11.0e9 * 0.2 * 0.3 ** 3 / 12)
    assert -plain["stations"]["beam:arm"][4, 2] == pytest.approx(by_hand, rel=1e-9), "q L^4 / (384 E I), as before"


def test_a_moment_or_a_stretch_that_is_wrong_is_refused_where_it_is_wrong(tmp_path):
    project = _frame_project(tmp_path / "beam", portal=False)
    moment = {"member": "beam:lintel", "at_m": [2.0, 0.0, 3.15], "nm": 100.0, "about": [0, 1, 0]}
    line = {"member": "beam:lintel", "n_per_m": 100.0}
    for name, inputs, path, says in [
            ("no-axis", {"point_moments": [{**moment, "about": [0, 0, 0]}]}, "inputs.point_moments[0].about", "the axis it turns about"),
            ("no-about", {"point_moments": [{k: v for k, v in moment.items() if k != "about"}]}, "inputs.point_moments[0].about", "missing"),
            ("far", {"point_moments": [{**moment, "at_m": [2.0, 0.0, 2.0]}]}, "inputs.point_moments[0].at_m", "is 1.15 m from the axis of beam:lintel"),
            ("far-start", {"line_loads": [{**line, "from_m": [2.0, 1.0, 3.15]}]}, "inputs.line_loads[0].from_m", "is 1.00 m from the axis"),
            ("nowhere", {"line_loads": [{**line, "from_m": [2.0, 0.0, 3.15], "to_m": [2.0, 0.2, 3.15]}]}, "inputs.line_loads[0].to_m", "at least 1 mm"),
            ("beside", {"cases": [{"id": "a", "self_weight": True}], "point_moments": [moment]}, "inputs.point_moments", "say each load in its case")]:
        with pytest.raises(SimError) as refused:
            run_frame(project, tmp_path, name, inputs)
        assert refused.value.path == path and says in refused.value.reason, f"{name}: {refused.value.path}: {refused.value.reason}"
    alone = run_frame(project, tmp_path, "alone", {"cases": [{"id": "a", "point_moments": [moment]}]})
    assert alone["frames"] == 11, "a case may hold a point moment and nothing else"


def test_a_point_on_the_axis_is_taken_where_a_joint_lies_far_beside_it():
    """A member's end joint 0.7 m under its axis (held there by a rigid arm). A load said on the axis at
    that end is 0.00 m from the axis, and taken; the line between the joints passes 0.69 m from it,
    which is what the reach was measured against before."""
    from tools.sim import frame as solver
    frame = _held_beam(4.0, both_ends=False)
    frame["nodes"][1] = [4.0, 0.0, 2.3]
    for key, said in (("point_loads", {"n": 1000.0}), ("point_moments", {"nm": 500.0, "about": [0, 1, 0]})):
        cases, _combos = solver.load_cases(frame, {"self_weight": False, key: [{"member": "beam:arm", "at_m": [4.0, 0.0, 3.0], **said}]})
        assert len(cases[0]["points"]) == 1, key
    with pytest.raises(SimError, match="is 0.60 m from the axis of beam:arm"):
        solver.load_cases(frame, {"point_loads": [{"member": "beam:arm", "at_m": [2.0, 0.0, 2.4], "n": 1.0}]})


def _tapered_bar(b: float, deep: float, shallow: float, length: float) -> np.ndarray:
    """A bar along x, b wide, its depth narrowing evenly from ``deep`` to ``shallow`` about z = 0: twelve triangles."""
    pts = np.array([(x, y, s * h / 2) for x, h in ((0.0, deep), (length, shallow)) for y, s in ((-b / 2, -1), (b / 2, -1), (b / 2, 1), (-b / 2, 1))])
    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    return np.array([[pts[q[0]], pts[q[i]], pts[q[i + 1]]] for q in quads for i in (1, 2)])


def test_a_tapered_member_is_measured_length_by_length():
    """A bar 200 mm wide, 4 m long, its depth narrowing from 400 to 200 mm. At the middle of the k-th of its
    8 lengths it is h = 0.4 - 0.2 (k + 0.5) / 8 deep: the first length's section is 0.2 x 0.3875 =
    0.0775 m2 with b h^3 / 12 = 9.6981e-4 m4, the last's 0.2 x 0.2125 = 0.0425 m2. A bar of one depth
    has no lengths: it is its mid-length section all along."""
    from tools.sim.frame import TAPER_LENGTHS, member_of
    m = member_of({"ref": "beam:haunch"}, _tapered_bar(0.2, 0.4, 0.2, 4.0))
    assert TAPER_LENGTHS == 8 and m["sections"] is not None and len(m["sections"]) == 8
    assert m["areaM2"] == pytest.approx(0.2 * 0.3, rel=1e-6), "the member's own section is still the one at mid-length"
    for k, part in enumerate(m["sections"]):
        h = 0.4 - 0.2 * (k + 0.5) / 8
        assert (part["fromM"], part["toM"]) == pytest.approx((0.5 * k, 0.5 * (k + 1)), abs=1e-9)
        assert part["areaM2"] == pytest.approx(0.2 * h, rel=1e-6)
        assert part["iyM4"] == pytest.approx(0.2 * h ** 3 / 12, rel=1e-6) and part["izM4"] == pytest.approx(h * 0.2 ** 3 / 12, rel=1e-6)
    assert m["sections"][0]["iyM4"] == pytest.approx(9.6981e-4, rel=1e-4), "the arithmetic of the docstring"
    assert member_of({"ref": "beam:even"}, _tapered_bar(0.2, 0.3, 0.3, 4.0))["sections"] is None
    for degrees in (0, 20, -70):
        assert member_of({"ref": "beam:turned"}, _turned_prism(0.1, 0.3, 4.0, degrees))["sections"] is None, \
            "a turned bar's lengths are its mid-length section about the same axes"


def test_a_tapered_cantilever_bends_as_its_lengths_do_and_weighs_what_they_do():
    """Checked by hand. The tapered bar above as a cantilever held at its deep end, C24, 1,000 N at its tip.
    By the unit-load method the tip sinks the sum over the lengths of P / (E I_k) x the integral of
    (L - x)^2 over the length: 2.9934 mm. The continuous taper sinks the integral of P (L - x)^2 / (E I(x))
    over the whole length, 2.9737 mm: 8 lengths come within 1 % of it. Measured at mid-length alone
    (0.2 x 0.3) it would sink P L^3 / (3 E I) = 4.3098 mm, 45 % too much.
    Under its own weight the support carries the 8 lengths' weight: 420 x 9.81 x 0.5 x (sum of their areas)
    = 420 x 9.81 x 0.24 = 988.85 N, which is also the continuous taper's 420 x 9.81 x 0.2 x 0.3 x 4."""
    from tools.sim import frame as solver
    m = solver.member_of({"ref": "beam:haunch"}, _tapered_bar(0.2, 0.4, 0.2, 4.0))
    frame = _one_member(y=(0, 1, 0), z=(0, 0, 1), axis=((0.0, 0.0, 3.0), (4.0, 0.0, 3.0)))
    frame["members"][0].update(areaM2=m["areaM2"], iyM4=m["iyM4"], izM4=m["izM4"], jM4=m["jM4"], sections=m["sections"])
    e, load, length = 11.0e9, 1000.0, 4.0
    solved, _between = _solved(frame, {"point_loads": [{"member": "beam:arm", "at_m": [4.0, 0.0, 3.0], "n": load}]})
    stepped = sum(load / (e * p["iyM4"]) * ((length - p["fromM"]) ** 3 - (length - p["toM"]) ** 3) / 3.0 for p in m["sections"])
    x = np.linspace(0.0, length, 200001)
    h = 0.4 - 0.2 * x / length
    continuous = float(np.trapezoid(load * (length - x) ** 2 / (e * 0.2 * h ** 3 / 12), x))
    tip = -solved["stations"]["beam:arm"][-1, 2]
    assert solved["nodes"].shape == (2, 6), "the lengths' inner nodes are condensed out: the frame is solved on its own two nodes"
    assert tip == pytest.approx(stepped, rel=1e-9), f"the tip sinks {tip * 1000:.4f} mm, the lengths' sum {stepped * 1000:.4f} mm"
    assert stepped == pytest.approx(2.9934e-3, rel=1e-4) and continuous == pytest.approx(2.9737e-3, rel=1e-4), "the arithmetic of the docstring"
    assert stepped == pytest.approx(continuous, rel=1e-2), "within 1 % of the true taper"
    assert load * length ** 3 / (3 * e * m["iyM4"]) == pytest.approx(4.3098e-3, rel=1e-4), "measured at mid-length alone it bent 45 % more"
    assert solved["forces"]["beam:arm"][0, 3] == pytest.approx(-load * length, rel=1e-9), "the moment is the load times its lever, whatever the section"

    weighed = solver.analyse(frame, {}, self_weight=True)
    assert weighed["reactionsN"][0][2] == pytest.approx(420.0 * 9.81 * 0.5 * sum(p["areaM2"] for p in m["sections"]), rel=1e-9)
    assert weighed["reactionsN"][0][2] == pytest.approx(988.85, abs=0.01), "the arithmetic of the docstring"


#: A portal whose lintel, 300 mm deep, is 300 mm wide over the west column and 100 mm over the east one.
TAPERED_PORTAL = ('column("west", 0, 0), column("east", 4000, 0), '
                  'Beam(name="haunch").add(Extrude(name="body", thickness=300, material=TIMBER, contour=['
                  'Point(x=-100, y=-150, z=3000), Point(x=4100, y=-50, z=3000), Point(x=4100, y=50, z=3000), Point(x=-100, y=150, z=3000)]))')


def test_a_tapered_lintel_is_written_with_its_lengths_and_said_to_be(tmp_path):
    project = frame_of(tmp_path / "tapered", TAPERED_PORTAL)
    s = run_frame(project, tmp_path, "tapered", {"line_loads": [{"member": "beam:haunch", "n_per_m": 4000.0}]})
    frame = json.loads((Path(s["folder"]).parent / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    haunch = next(m for m in frame["members"] if m["ref"] == "beam:haunch")
    assert len(haunch["sections"]) == 8 and haunch["sections"][-1]["toM"] == pytest.approx(4.2, abs=1e-6)
    assert haunch["sections"][0]["areaM2"] == pytest.approx(0.3 * (0.3 - 0.2 * 0.5 / 8), rel=1e-4), "the wide end, measured"
    assert all("sections" not in m for m in frame["members"] if m["ref"] != "beam:haunch"), "the columns are one section all along"
    assert any(e["kind"] == "assumed" and "8 lengths" in e["text"] for e in s["events"])
    own = 420.0 * 9.81 * (0.2 * 0.3 * 4.2 + 2 * 0.04 * 3.0)
    carried = read_npy(Path(s["folder"]) / "reactions" / "00010.npy").astype(np.float64).sum() * 1000.0
    assert carried == pytest.approx(4000.0 * 4.2 + own, rel=1e-4), "the supports carry the load and what the frame weighs"


def test_load_cases_are_solved_one_by_one_and_a_combination_is_their_sum(tmp_path):
    project = _frame_project(tmp_path / "portal", portal=True)
    snow = [{"member": "beam:lintel", "n_per_m": 4000.0}]
    s = run_frame(project, tmp_path, "cases", {
        "cases": [{"id": "dead", "title": "Own weight", "self_weight": True},
                  {"id": "snow", "title": "Snow", "line_loads": snow}],
        "combinations": [{"id": "uls", "title": "1.35 G + 1.5 S", "factors": [{"case": "dead", "factor": 1.35}, {"case": "snow", "factor": 1.5}]}]})
    folder = Path(s["folder"])
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert record["cases"] == [{"id": "dead", "title": "Own weight", "frames": [0, 10]}, {"id": "snow", "title": "Snow", "frames": [11, 21]},
                               {"id": "uls", "title": "1.35 G + 1.5 S", "frames": [22, 32]}]
    assert s["frames"] == 33

    def last(folder_name: str, case: int) -> np.ndarray:
        return read_npy(folder / folder_name / f"{case * 11 + 10:05d}.npy").astype(np.float64)

    column_n, lintel_n = RHO_C24 * 0.04 * 9.81 * 3.0, RHO_C24 * BEAM_B * BEAM_H * BEAM_L * 9.81
    assert last("reactions", 0).tolist() == pytest.approx([(column_n + lintel_n / 2) / 1000] * 2, rel=1e-5), "the weight alone"
    assert last("reactions", 1).tolist() == pytest.approx([4000.0 * BEAM_L / 2 / 1000] * 2, rel=1e-5), "the snow alone, with no weight in it"
    for name in ("reactions", "bend", "forces/my", "forces/n"):
        assert np.allclose(last(name, 2), 1.35 * last(name, 0) + 1.5 * last(name, 1), rtol=1e-5, atol=1e-7), f"{name}: the combination is the sum"
    for case in range(3):
        assert np.abs(read_npy(folder / "bend" / f"{case * 11:05d}.npy")).max() < 1e-12, "every case starts from no load"
    deflection = json.loads((folder / "summary.json").read_text(encoding="utf-8"))["series"][0]["v"]
    assert len(deflection) == 33 and deflection[11] == 0.0 and deflection[32] > deflection[21] > deflection[10] > 0.0

    said = [e for e in s["events"] if e["kind"] in ("reaction", "deflection")]
    assert [e["text"] for e in said if "in all" in e["text"]] == [
        "Own weight: the supports carry 2.0 kN in all", "Snow: the supports carry 16.8 kN in all", "1.35 G + 1.5 S: the supports carry 27.9 kN in all"]
    assert sorted({e["t"] for e in said}) == [10.0, 21.0, 32.0], "each case speaks at its own last frame"
    assert s["unresolvedRefs"] == []


@pytest.mark.parametrize("inputs,at,says", [
    ({"cases": [{"id": "snow", "line_loads": [{"member": "beam:lintel", "n_per_m": 1.0}]}], "self_weight": True}, "inputs.self_weight", "in its case"),
    ({"cases": [{"id": "snow", "line_loads": [{"member": "beam:lintel", "n_per_m": 1.0}]}], "line_loads": []}, "inputs.line_loads", "in its case"),
    ({"cases": [{"id": "nothing"}]}, "inputs.cases[0]", "holds no load"),
    ({"cases": [{"id": "Snow", "self_weight": True}]}, "inputs.cases[0].id", "a-z"),
    ({"cases": [{"id": "g", "self_weight": True}, {"id": "g", "self_weight": True}]}, "inputs.cases[1].id", "twice"),
    ({"cases": [{"id": "g", "self_weight": True}], "combinations": [{"id": "g", "factors": [{"case": "g", "factor": 1.0}]}]}, "inputs.combinations[0].id", "twice"),
    ({"cases": [{"id": "g", "self_weight": True}], "combinations": [{"id": "u", "factors": [{"case": "s", "factor": 1.0}]}]}, "inputs.combinations[0].factors[0].case", "the cases are: g"),
    ({"cases": [{"id": "g", "self_weight": True}], "combinations": [{"id": "u", "factors": [{"case": "g", "factor": 1.0}, {"case": "g", "factor": 2.0}]}]}, "inputs.combinations[0].factors[1].case", "twice"),
    ({"cases": [{"id": "g", "self_weight": True}], "combinations": [{"id": "u", "factors": [{"case": "g", "factor": 11}]}]}, "inputs.combinations[0].factors[0].factor", "at most 10"),
    ({"combinations": [{"id": "u", "factors": [{"case": "g", "factor": 1.0}]}]}, "inputs.combinations", "names none"),
    ({"cases": [{"id": "g", "line_loads": [{"member": "beam:nope", "n_per_m": 1.0}]}]}, "inputs.cases[0].line_loads[0].member", "beam:lintel"),
])
def test_load_cases_that_are_wrong_are_refused_where_they_are_wrong(tmp_path, inputs, at, says):
    project = _frame_project(tmp_path / "beam", portal=False)
    with pytest.raises(SimError) as refused:
        run_frame(project, tmp_path, "refused", inputs)
    assert refused.value.path == at and says in refused.value.reason, str(refused.value)


def test_a_long_list_of_members_says_it_is_cut_short():
    from tools.sim.frame import member_names
    few = {"members": [{"ref": f"beam:b{i}"} for i in range(3)]}
    assert member_names(few) == "its members are: beam:b0, beam:b1, beam:b2"
    many = {"members": [{"ref": f"beam:b{i}"} for i in range(25)]}
    told = member_names(many)
    assert told.startswith("the first 20 of its 25 members are: beam:b0, ")
    assert "beam:b19" in told
    assert "beam:b20" not in told


# ------------------------------------------------------------------------------- the pressure test

BOX_MODEL = '''
from lite_step import compile_main
from lite_step.models import Project, Wall, Door, Slab, Space, Box, Point, Material

T, H, LX, LY = 200, 2500, 6000, 4000
CONCRETE = Material(key="Concrete_C25-30")
LID = "{lid}"
DOORWAY = "{doorway}"


def wall(name, x0, y0, x1, y1):
    w = Wall(name=name)
    w.add(Box(name="body", start=Point(x=x0, y=y0, z=0), end=Point(x=x1, y=y1, z=H), material=CONCRETE))
    return w


def generate_project():
    proj = Project(name="Box")
    room = Space(name="room")
    room.add(Box(start=Point(x=0, y=0, z=0), end=Point(x=LX, y=LY, z=H)))
    floor = Slab(name="floor")
    floor.add(Box(name="body", start=Point(x=-T, y=-T, z=-200), end=Point(x=LX + T, y=LY + T, z=0), material=CONCRETE))
    south = wall("south", -T, -T, LX + T, 0)
    if DOORWAY == "yes":       # a door with no leaf: the doorway stands open
        south.opening(Door(name="way_out", width=900, height=2100), along_center=3050 + T, up=0)   # edges on the 100 mm grid
    parts = [south, wall("north", -T, LY, LX + T, LY + T), wall("west", -T, 0, 0, LY),
             wall("east", LX, 0, LX + T, LY), floor, room]
    if LID != "none":
        lid = Slab(name="lid")
        if LID == "whole":
            pieces = [(-T, -T, LX + T, LY + T)]
        else:   # a 300 x 300 mm hole in the middle
            pieces = [(-T, -T, 2000, LY + T), (2300, -T, LX + T, LY + T), (2000, -T, 2300, 1800), (2000, 2100, 2300, LY + T)]
        for i, (x0, y0, x1, y1) in enumerate(pieces):
            lid.add(Box(name=f"piece_{i}", start=Point(x=x0, y=y0, z=H), end=Point(x=x1, y=y1, z=H + 200), material=CONCRETE))
        parts.append(lid)
    proj.add(*parts)
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
'''


def _box_project(root: Path, lid: str, doorway: bool = False) -> Path:
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(BOX_MODEL.replace("{lid}", lid).replace("{doorway}", "yes" if doorway else "no"), encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root


def run_leak(project: Path, tmp_path: Path, name: str, inputs: dict) -> dict:
    return runner.run_scenario(scenario(tmp_path, name, inputs, solver="ginnung.leak"), ifc=project / "model" / "output.ifc", project=project)


def test_the_two_elements_beside_a_hole_are_ranked_by_how_much_of_it_they_own_and_ties_by_their_order():
    from tools.sim.leak import _most_beside

    ids, counts = np.array([0, 1, 2, 3, 4]), np.array([7, 12, 40, 40, 3])     # NumPy's default sort puts 3 before 2 here
    assert _most_beside(ids, counts) == [1, 2], "the most first; of two with 40, the lower id"
    assert _most_beside(np.array([0, 1, 2]), np.array([50, 9, 12])) == [1, 0], "what no element owns (0) is left out"
    assert _most_beside(np.array([0, 5]), np.array([3, 1])) == [4]
    assert _most_beside(np.array([0]), np.array([7])) == []


def test_a_closed_box_is_tight(tmp_path):
    s = run_leak(_box_project(tmp_path / "whole", "whole"), tmp_path, "tight", {})
    kinds = [e["kind"] for e in s["events"]]
    assert "leak" not in kinds, [e["text"] for e in s["events"]]
    assert kinds.count("tight") == 2, "the room is tight, and so the model"
    record = json.loads((Path(s["folder"]) / "result.json").read_text(encoding="utf-8"))
    assert record["items"][0]["count"] == 0
    assert not (Path(s["folder"]) / "leaks" / "points.npy").exists(), "a test that found nothing writes no arrays"


def _geometry_backwards(monkeypatch) -> None:
    """The geometry iterator hands its shapes over in descending entity id: the order its threads finish
    in is not the model's, and a busy machine changes it."""
    import ifcopenshell.geom

    real = ifcopenshell.geom.iterator

    class Backwards:
        def __init__(self, *args, **kwargs):
            it, self.shapes, self.at = real(*args, **kwargs), [], 0
            if it.initialize():
                while True:
                    self.shapes.append(it.get())
                    if not it.next():
                        break
            self.shapes.sort(key=lambda shape: shape.id, reverse=True)   # the model's order, backwards

        def initialize(self):
            return bool(self.shapes)

        def get(self):
            return self.shapes[self.at]

        def next(self):
            self.at += 1
            return self.at < len(self.shapes)

    monkeypatch.setattr(ifcopenshell.geom, "iterator", Backwards)


def test_the_model_is_read_in_its_own_order_whatever_order_the_geometry_comes_in(tmp_path, monkeypatch):
    from tools.sim import model as sim_model

    project = _box_project(tmp_path / "hole", "hole")
    _geometry_backwards(monkeypatch)
    model = sim_model.load(project / "model" / "output.ifc")
    assert len(model.meshes) > 2
    assert list(model.meshes) == sorted(model.meshes), "by entity id, as a model read back from the cache is"


def test_a_hole_is_named_by_the_same_two_pieces_whatever_order_the_geometry_comes_in(tmp_path, monkeypatch):
    """Two pieces of the lid own as many cells round the hole; the first in the model's order is named first."""
    project = _box_project(tmp_path / "hole", "hole")
    monkeypatch.setenv("LITE_STEP_SIM_RUNS", str(tmp_path / "runs"))   # read fresh: no model kept from another test
    _geometry_backwards(monkeypatch)
    s = run_leak(project, tmp_path, "backwards", {})
    leaks = [e for e in s["events"] if e["kind"] == "leak"]
    assert len(leaks) == 1 and "beside box:piece_0:slab:lid and box:piece_1:slab:lid" in leaks[0]["text"], leaks[0]["text"]


def test_a_hole_in_the_lid_is_found_where_it_is_and_as_large_as_it_is(tmp_path):
    """Checked by hand: a 300 x 300 mm hole is 900 cm2; at 50 Pa a sharp-edged opening lets out
    0.61 x 0.09 m2 x sqrt(2 x 50 / 1.2) = 0.501 m3/s."""
    s = run_leak(_box_project(tmp_path / "hole", "hole"), tmp_path, "one-hole", {})
    leaks = [e for e in s["events"] if e["kind"] == "leak"]
    assert len(leaks) == 1, [e["text"] for e in s["events"]]
    assert leaks[0]["at"][0] == pytest.approx(2.15, abs=0.06)
    assert leaks[0]["at"][1] == pytest.approx(1.95, abs=0.06)
    assert 2.4 < leaks[0]["at"][2] < 2.8, "in the thickness of the lid"
    assert "900 cm2" in leaks[0]["text"], leaks[0]["text"]
    assert "slab:lid" in leaks[0]["text"] or "lid" in leaks[0].get("ref", ""), "the hole is named by what lies beside it"
    assert "beside box:piece_0:slab:lid and box:piece_1:slab:lid" in leaks[0]["text"], "two pieces as near: in the model's order"
    folder = Path(s["folder"])
    flow = read_npy(folder / "leaks" / "flow" / "00000.npy")
    assert float(flow[0]) == pytest.approx(501.0, rel=0.01)
    velocity = read_npy(folder / "leaks" / "velocity" / "00000.npy")
    assert velocity[0, 2] > 5.0, "the air leaves upward, through the lid"
    assert abs(velocity[0, 0]) < 1.0
    assert abs(velocity[0, 1]) < 1.0
    owners = json.loads((folder / "leaks" / "owners.json").read_text(encoding="utf-8"))
    raw = read_npy(folder / "leaks" / "points.npy")[0].astype(float)
    placed = [owners[0]["origin"][i] + owners[0]["sizeM"][i] * raw[i] / 65535 for i in range(3)]
    assert placed == pytest.approx(leaks[0]["at"], abs=0.01), "a sample's place is read back from its owner's box"
    assert any(e["kind"] == "leaks" and e["ref"] == "space:room" for e in s["events"])


def test_a_room_with_no_lid_stands_open_and_is_not_called_a_hole(tmp_path):
    s = run_leak(_box_project(tmp_path / "none", "none"), tmp_path, "open", {})
    kinds = [e["kind"] for e in s["events"]]
    assert "open" in kinds
    assert "leak" not in kinds
    opened = next(e for e in s["events"] if e["kind"] == "open")
    assert "open to the sky" in opened["text"], opened["text"]
    assert "no roof or ceiling" in opened["text"], opened["text"]
    with pytest.raises(SimError) as refused:
        run_leak(tmp_path / "none", tmp_path, "wrong-room", {"rooms": ["space:nope"]})
    assert refused.value.path == "inputs.rooms[0]"
    assert "space:room" in refused.value.reason


def test_a_room_face_nothing_covers_is_said_and_a_closed_room_says_nothing(tmp_path, capsys):
    """lite-step#193: a room open to the sky lost heat through its top that no surface counted, silently."""
    from tools.sim import heat
    from tools.sim import model as sim_model

    open_top = heat.export(sim_model.load(_box_project(tmp_path / "none", "none") / "model" / "output.ifc"))
    said = [a for a in open_top["assumptions"] if a.startswith("space:room:")]
    assert len(said) == 1, open_top["assumptions"]
    assert "top (no roof or ceiling)" in said[0]
    assert "nothing is counted there" in said[0]
    assert "24.0 m2" in said[0], "the whole 6 x 4 m top"
    assert "sides" not in said[0], "the walls are there"
    assert "bottom" not in said[0], "the floor is there"
    assert "thermal: WARNING space:room" in capsys.readouterr().err
    closed = heat.export(sim_model.load(_box_project(tmp_path / "whole", "whole") / "model" / "output.ifc"))
    assert not any("has no element within" in a for a in closed["assumptions"]), closed["assumptions"]
    assert heat.bare_faces("space:x", [{"n": [0.0, 0.0, 1.0], "bareM2": heat.BARE_M2 - 0.01}]) is None

def test_a_surface_of_an_element_of_several_materials_takes_the_material_of_the_pieces_on_it():
    """lite-step#193: a log wall is logs and moss; the room sees the logs, so the wall's surface is pine."""
    from tools.sim import heat

    pine = {"name": "Timber_Log_Pine", "conductivity": 0.12, **heat.NO_STORE}
    moss = {"name": "Moss_Chinking", "conductivity": 0.04, **heat.NO_STORE}
    wall = {"ref": "wall:log", "layers": None, "materials": [pine, moss], "meshIds": [11, 12, 13],
            "partMaterials": [pine, moss, pine], "uStated": None}
    seen = heat._surface_entry(wall, {11: 1.2, 13: 0.4})
    assert seen["materials"] == [pine], "only logs lie on the surface"
    u, u_from, _assumed = heat.u_value(seen, "wall", "outside", 0.36)
    assert u == pytest.approx(1 / (0.13 + 0.36 / 0.12 + 0.04), rel=1e-5)
    assert "Timber_Log_Pine" in u_from
    both = heat._surface_entry(wall, {11: 1.0, 12: 0.2})["materials"]
    assert len(both) == 1 and both[0]["conductivity"] == pytest.approx((1.0 * 0.12 + 0.2 * 0.04) / 1.2, rel=1e-5), \
        "logs and moss on it: side by side, by their shares of the surface"
    assert both[0]["name"] == "Timber_Log_Pine 83% beside Moss_Chinking 17% (side by side)"
    assert heat._surface_entry(wall, {99: 1.0}) is wall, "a piece the element does not have"
    assert heat.u_value(wall, "wall", "outside", 0.36) == (None, None, None), "the whole wall still says nothing"
    unsaid = {**wall, "partMaterials": [{**pine, "conductivity": None}, moss, pine]}
    assert heat._surface_entry(unsaid, {11: 1.0}) is unsaid, "a material with no conductivity is not taken"

def _cylinder(y0, y1, x, z, r, n=24):
    """A closed round log along Y (triangles, N x 3 x 3)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[x + r * np.cos(a), z + r * np.sin(a)]
    tris = []
    for i in range(n):
        j = (i + 1) % n
        p0, p1 = ring[i], ring[j]
        q = [[p0[0], y0, p0[1]], [p1[0], y0, p1[1]], [p1[0], y1, p1[1]], [p0[0], y1, p0[1]]]
        tris += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
        tris += [[[x, y0, z], [p1[0], y0, p1[1]], [p0[0], y0, p0[1]]], [[x, y1, z], [p0[0], y1, p0[1]], [p1[0], y1, p1[1]]]]
    return np.asarray(tris, float)


def test_round_logs_that_touch_a_room_only_along_lines_cover_its_face(monkeypatch):
    """lite-step#193: a room is a flat box and a round log touches it along a line; the rest of the log's height
    is the wall there too. Ten logs of 0.15 m radius stacked against a 4 x 3 m face cover it, and the thickness
    is a log's diameter. Can fail: with ``ROUND_M`` at 0 only the strips the logs touch along are covered."""
    from tools.sim import heat

    r, logs = 0.15, 10
    room = np.asarray([[[0, 0, 0], [4, 0, 0], [4, 4, 0]], [[0, 0, 0], [4, 4, 0], [0, 4, 0]],
                       [[0, 0, 3], [4, 4, 3], [4, 0, 3]], [[0, 0, 3], [0, 4, 3], [4, 4, 3]],
                       [[4, 0, 0], [4, 0, 3], [4, 4, 3]], [[4, 0, 0], [4, 4, 3], [4, 4, 0]],
                       [[0, 0, 0], [0, 4, 3], [0, 0, 3]], [[0, 0, 0], [0, 4, 0], [0, 4, 3]],
                       [[0, 0, 0], [0, 0, 3], [4, 0, 3]], [[0, 0, 0], [4, 0, 3], [4, 0, 0]],
                       [[0, 4, 0], [4, 4, 3], [0, 4, 3]], [[0, 4, 0], [4, 4, 0], [4, 4, 3]]], float)
    faces, _volume = heat._faces(room)
    east = next(f for f in faces if f["n"][0] > 0.9)
    meshes = {k: ("IfcWall", t.reshape(-1, 3), np.arange(len(t) * 3).reshape(-1, 3))
              for k, t in enumerate(_cylinder(-0.5, 4.5, 4 + r, r * (2 * i + 1), r) for i in range(logs))}
    entry = {"ifcClass": "IfcWall", "meshIds": list(meshes), "paneIds": []}
    near = heat._near(heat._soup([entry], meshes), room)
    covered = heat._on_face(east, near, np.zeros(len(near["owner"]), bool))[0]
    assert covered["region"].area > 0.95 * 12.0          # all but the bands that look past ROUND_COS
    assert covered["thicknessM"] == pytest.approx(2 * r, abs=0.02)
    assert sum(covered["partAreas"].values()) == pytest.approx(covered["region"].area, rel=0.02)
    monkeypatch.setattr(heat, "ROUND_M", 0.0)
    strips = heat._on_face(east, near, np.zeros(len(near["owner"]), bool))[0]
    assert strips["region"].area < 4.0, "the lines the logs touch along, without what curves away"


def test_a_doorway_with_no_leaf_is_named_as_the_door_that_does_not_close(tmp_path):
    s = run_leak(_box_project(tmp_path / "doorway", "whole", doorway=True), tmp_path, "doorway", {})
    leaks = [e for e in s["events"] if e["kind"] == "leak"]
    assert len(leaks) == 1, [e["text"] for e in s["events"]]
    assert leaks[0]["ref"].startswith("door:way_out"), leaks[0]
    assert "the door does not close it" in leaks[0]["text"]
    assert "18900 cm2" in leaks[0]["text"], "900 x 2100 mm, counted exactly on a grid it lines up with"


# --------------------------------------------------------------------------------------- heat loss

TWO_ROOMS = """
from lite_step import compile_main
from lite_step.models import Project, Wall, Window, Slab, Space, Box, Point, Material

T, H, LY = 200, 2500, 3000
CONCRETE = Material(key="Concrete_C25-30")


def wall(name, x0, y0, x1, y1):
    w = Wall(name=name)
    w.add(Box(name="body", start=Point(x=x0, y=y0, z=0), end=Point(x=x1, y=y1, z=H), material=CONCRETE))
    return w


def slab(name, z):                                         # two layers of 100 mm that touch: one slab of 200 mm
    s = Slab(name=name)
    for layer, z0 in (("lower", z), ("upper", z + 100)):
        s.add(Box(name=layer, start=Point(x=-T, y=-T, z=z0), end=Point(x=16400, y=LY + T, z=z0 + 100), material=CONCRETE))
    return s


def room(name, x0, x1):
    r = Space(name=name)
    r.add(Box(start=Point(x=x0, y=0, z=0), end=Point(x=x1, y=LY, z=H)))
    return r


def generate_project():
    proj = Project(name="Two rooms")
    south = wall("south", -T, -T, 16400, 0)
    win = Window(name="view", width=1200, height=1200)     # a frame and a pane, and no U-value stated for the whole
    win.add(Box(name="frame", start=Point(x=0, y=60, z=0), end=Point(x=1200, y=140, z=50), material=Material(key="Timber_C24")))
    win.add(Box(name="glass", start=Point(x=0, y=90, z=50), end=Point(x=1200, y=110, z=1200), material=Material(key="Glass_Monolithic")))
    south.opening(win, along_center=2000 + T, up=900)
    proj.add(south, wall("north", -T, LY, 16400, LY + T), wall("west", -T, 0, 0, LY), wall("east", 16200, 0, 16400, LY),
             wall("middle", 4000, 0, 4200, LY), slab("floor", -200), slab("lid", H), room("living", 0, 4000), room("bed", 4200, 16200))
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
"""
# 200 mm of concrete at 2.0 W/mK between the surface resistances of EN ISO 6946.
U_WALL, U_ROOF, U_FLOOR_ON_GROUND = 1 / (0.13 + 0.1 + 0.04), 1 / (0.10 + 0.1 + 0.04), 1 / (0.17 + 0.1 + 0.0)


@pytest.fixture(scope="module")
def heat_box(tmp_path_factory) -> Path:
    return _box_project(tmp_path_factory.mktemp("heat") / "box", "whole")


@pytest.fixture(scope="module")
def two_rooms(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("heat") / "two-rooms"
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(TWO_ROOMS, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root


@pytest.fixture(scope="module")
def two_rooms_unsaid(tmp_path_factory) -> Path:
    """The two rooms with a window whose pane is of a material that says nothing: not that it is
    glass, and no conductivity."""
    root = tmp_path_factory.mktemp("heat") / "two-rooms-unsaid"
    (root / "model").mkdir(parents=True)
    source = TWO_ROOMS.replace('material=Material(key="Glass_Monolithic")', 'material="acrylic"')
    assert source != TWO_ROOMS
    (root / "model" / "output.py").write_text(source, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root


#: The window of TWO_ROOMS by hand: 1.2 x 1.2 m, of which the room sees 1.2 x 1.15 m of glass over a
#: rail of 1.2 x 0.05 m. The pane is 20 mm of glass at 1.0 W/mK, the rail 80 mm of timber at 0.12 W/mK.
GLAZED = 1.15 / 1.2
U_PANE, U_RAIL = 1 / (0.13 + 0.02 / 1.0 + 0.04), 1 / (0.13 + 0.08 / 0.12 + 0.04)
U_WINDOW = GLAZED * U_PANE + (1 - GLAZED) * U_RAIL


TWO_FLOORS = """
from lite_step import compile_main
from lite_step.models import Project, Wall, Door, Slab, Space, Element, Box, Point, Material

T, H = 200, 5700
CONCRETE = Material(key="Concrete_C25-30")
RISE, GOING, STEPS = 3000 / 17, 250, 16      # 17 risers of 176 mm; the last one lands on the upper floor


def box(name, x0, y0, z0, x1, y1, z1):
    return Box(name=name, start=Point(x=x0, y=y0, z=z0), end=Point(x=x1, y=y1, z=z1), material=CONCRETE)


def wall(name, x0, y0, x1, y1):
    w = Wall(name=name)
    w.add(box("body", x0, y0, 0, x1, y1, H))
    return w


def generate_project():
    proj = Project(name="Two floors")
    south = wall("south", -T, -T, 6200, 0)
    south.anchor(Door(name="out", width=1000, height=2100), along=1500)
    south.anchor(Door(name="gallery", width=1000, height=2100), along=4500, up=3000)   # out from the upper floor
    ground = Slab(name="ground")
    ground.add(box("body", -T, -T, -200, 6200, 4200, 0))
    mid = Slab(name="mid")                    # the upper floor, open over the stair
    mid.add(box("front", -T, -T, 2800, 6200, 2900, 3000), box("back", -T, 3900, 2800, 6200, 4200, 3000),
            box("left", -T, 2900, 2800, 500, 3900, 3000), box("right", 4500, 2900, 2800, 6200, 3900, 3000))
    lid = Slab(name="lid")
    lid.add(box("body", -T, -T, H, 6200, 4200, H + 200))
    bank = Slab(name="bank")                  # ground at the upper floor's level, outside its door
    bank.add(box("body", 3500, -3000, 2800, 6200, -T, 3000))
    stair = Element(ifc_class="IfcStair", name="up")
    for k in range(1, STEPS + 1):             # open treads, 1 m wide, climbing along +x
        stair.add(box(f"tread_{k}", 500 + (k - 1) * GOING, 2900, round(k * RISE) - 50, 500 + k * GOING, 3900, round(k * RISE)))
    rooms = []
    for name, z in (("hall", 0), ("loft", 3000)):
        room = Space(name=name)
        room.add(Box(start=Point(x=0, y=0, z=z), end=Point(x=6000, y=4000, z=z + 2500)))
        rooms.append(room)
    proj.add(south, wall("north", -T, 4000, 6200, 4200), wall("west", -T, 0, 0, 4000), wall("east", 6000, 0, 6200, 4000),
             ground, mid, lid, bank, *rooms, stair)          # the stair after the rooms: what is added later keeps its place
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
"""


@pytest.fixture(scope="module")
def two_floors(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("egress") / "two-floors"
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(TWO_FLOORS, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root


def run_heat(project: Path, tmp_path: Path, name: str, inputs: dict) -> dict:
    return runner.run_scenario(scenario(tmp_path, name, inputs, solver="ginnung.heat-loss"), ifc=project / "model" / "output.ifc", project=project)


def _zones(summary: dict) -> dict:
    """The run's ``thermal`` input: per room, its record and its surfaces by element."""
    thermal = json.loads((Path(summary["folder"]).parent / "in" / "model" / "thermal.json").read_text(encoding="utf-8"))
    return {z["ref"]: {**z, "by": {s["ref"]: s for s in z["surfaces"]}} for z in thermal["zones"]}


def _room_totals(summary: dict) -> dict:
    doc = json.loads((Path(summary["folder"]) / "rooms.json").read_text(encoding="utf-8"))
    return {s["id"]: s["v"][0] for s in doc["series"]}


def _element_losses(summary: dict, zones: dict) -> dict:
    """What each element lets out, by its name."""
    folder = Path(summary["folder"])
    names = {s["globalId"]: s["ref"] for z in zones.values() for s in z["surfaces"]}
    ids = json.loads((folder / "loss" / "elements.json").read_text(encoding="utf-8"))
    return {names[i]: float(v) for i, v in zip(ids, read_npy(folder / "loss" / "00000.npy"))}


def test_a_closed_box_loses_what_the_hand_calculation_says(heat_box, tmp_path):
    """Checked by hand. The room is 6 x 4 x 2.5 m inside 200 mm of concrete (2.0 W/mK), at 20 °C
    with -12 °C outside, 10 °C in the ground and half an air change an hour:

        walls   2 x 15 + 2 x 10 = 50 m2   U = 1 / (0.13 + 0.2 / 2.0 + 0.04) = 3.704   50 x 3.704 x 32 = 5,925.9 W
        roof    24 m2                     U = 1 / (0.10 + 0.2 / 2.0 + 0.04) = 4.167   24 x 4.167 x 32 = 3,200.0 W
        floor   24 m2, on the ground      U = 1 / (0.17 + 0.2 / 2.0 + 0)    = 3.704   24 x 3.704 x 10 =   888.9 W
        air     60 m3                     0.34 x 0.5 x 60 x 32                                        =   326.4 W
                                                                                                in all 10,341.2 W
    """
    s = run_heat(heat_box, tmp_path, "box", {})
    room = _zones(s)["space:room"]
    assert room["volumeM3"] == pytest.approx(60.0, abs=1e-3)
    areas = {ref: surface["areaM2"] for ref, surface in room["by"].items()}
    assert areas == pytest.approx({"wall:south": 15.0, "wall:north": 15.0, "wall:west": 10.0, "wall:east": 10.0,
                                   "slab:lid": 24.0, "slab:floor": 24.0}, abs=1e-3), "each element's part that faces the room"
    kinds = {ref: (surface["kind"], surface["to"]) for ref, surface in room["by"].items()}
    assert kinds["slab:lid"] == ("roof", "outside"), "a slab above the room is its roof"
    assert kinds["slab:floor"] == ("floor", "ground"), "a slab below the lowest room lies on the ground"
    assert kinds["wall:south"] == ("wall", "outside")
    assert room["by"]["wall:south"]["uWPerM2K"] == pytest.approx(U_WALL, rel=1e-5)
    assert room["by"]["slab:lid"]["uWPerM2K"] == pytest.approx(U_ROOF, rel=1e-5)
    assert room["by"]["slab:floor"]["uWPerM2K"] == pytest.approx(U_FLOOR_ON_GROUND, rel=1e-5)
    assert "200 mm Concrete_C25-30" in room["by"]["wall:south"]["uFrom"], "a derived U-value says what it was derived from"

    by_hand = 50 * U_WALL * 32 + 24 * U_ROOF * 32 + 24 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 60 * 32
    assert by_hand == pytest.approx(10341.2, abs=0.05), "the docstring's sum"
    assert _room_totals(s)["space_room"] == pytest.approx(by_hand, rel=1e-5)
    losses = _element_losses(s, {"space:room": room})
    assert losses["wall:south"] == pytest.approx(15 * U_WALL * 32, rel=1e-5)
    assert losses["slab:floor"] == pytest.approx(24 * U_FLOOR_ON_GROUND * 10, rel=1e-5)
    told = next(e["text"] for e in s["events"] if e["kind"] == "room")
    assert told == "space:room loses 10,341 W at -12 °C outside: walls 5,926, roof 3,200, floor 889, air 326"
    assert "10,341 W in all" in next(e["text"] for e in s["events"] if e["kind"] == "total")
    assert not any(e["kind"] == "missing" for e in s["events"])
    assumed = [e["text"] for e in s["events"] if e["kind"] == "assumed"]
    assert any("U 3.7 W/m2K" in text and "EN ISO 6946" in text for text in assumed), "every derived U-value is told as an assumption"
    assert s["unresolvedRefs"] == [], "the runner's own check passed, and every element and room named is in the model"

    warmer = run_heat(heat_box, tmp_path, "box-mild", {"outside_c": 4, "air_changes_per_h": 0})
    mild = 50 * U_WALL * 16 + 24 * U_ROOF * 16 + 24 * U_FLOOR_ON_GROUND * 10
    assert _room_totals(warmer)["space_room"] == pytest.approx(mild, rel=1e-5), "the ground stays at its own temperature"



def _cloud_frame(folder: Path, item: str = "volume", frame: int = 0) -> tuple[list, np.ndarray, np.ndarray, np.ndarray]:
    """A cloud's owners and one frame's points (in the model's frame), owners and first value."""
    from tools.sim.cloud import Box
    owners = json.loads((folder / item / "owners.json").read_text(encoding="utf-8"))
    raw = read_npy(folder / item / "points" / f"{frame:05d}.npy")
    own = read_npy(folder / item / "owner" / f"{frame:05d}.npy").astype(int)
    values = read_npy(folder / item / "t" / f"{frame:05d}.npy").astype(float)
    boxes = [Box(np.array(o["origin"]), np.array(o["axes"]), np.array(o["sizeM"])) for o in owners]
    places = np.array([boxes[o].place(r) for r, o in zip(raw, own)]).reshape(-1, 3)
    return owners, places, own, values


def test_the_volume_lays_the_temperature_through_each_wall_and_in_the_room(heat_box, tmp_path):
    """Checked by hand (sim-solver 1.11, heat-loss 0.5.0 volume). The south wall is 200 mm of concrete,
    U = 3.704 W/m2K, at 20 °C inside and -12 °C outside: q = 3.704 x 32 = 118.5 W/m2, so its room face is
    20 - 118.5 x 0.13 = 4.59 °C, its outside face -12 + 118.5 x 0.04 = -7.26 °C and its middle -1.33 °C."""
    plain = run_heat(heat_box, tmp_path, "box-plain", {})
    plain_items = json.loads((Path(plain["folder"]) / "result.json").read_text(encoding="utf-8"))["items"]
    assert "volume" not in [i["id"] for i in plain_items], "no picture unless asked: a result is 0.4.0's"
    assert not (Path(plain["folder"]) / "volume").exists()
    s = run_heat(heat_box, tmp_path, "box-volume", {"volume": True})
    folder = Path(s["folder"])
    record = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    item = next(i for i in record["items"] if i["id"] == "volume")
    assert item["kind"] == "cloud" and item["values"][0]["quantity"] == "temperature" and item["values"][0]["tolerance"] == 0.25
    owners, places, own, values = _cloud_frame(folder)
    kinds = {o["ref"]: o["in"] for o in owners}
    assert kinds["space:room"] == "space" and kinds["wall:south"] == "element" and kinds["slab:lid"] == "element"
    room = next(o for o in owners if o["ref"] == "space:room")
    assert room["outline"], "a room carries its outline, so its volume keeps its shape"

    q = U_WALL * 32
    face, far = 20 - q * 0.13, -12 + q * 0.04
    south = [i for i, o in enumerate(owners) if o["ref"] == "wall:south"][0]
    mine = own == south
    through = places[mine]
    # The south wall lies at y in [-0.2, 0]; its points run from the room's face (y = 0) out to y = -0.2.
    assert through[:, 1].max() == pytest.approx(0.0, abs=2e-3) and through[:, 1].min() == pytest.approx(-0.2, abs=2e-3)
    at_face = np.isclose(through[:, 1], 0.0, atol=2e-3)
    at_far = np.isclose(through[:, 1], -0.2, atol=2e-3)
    assert values[mine][at_face] == pytest.approx(face, abs=1e-3)
    assert values[mine][at_far] == pytest.approx(far, abs=1e-3)
    assert values[mine][~at_face & ~at_far] == pytest.approx((face + far) / 2, abs=1e-3)
    axes = np.array(owners[south]["axes"])
    assert abs(axes[1] @ np.array([0.0, -1.0, 0.0])) == pytest.approx(1.0), "the wall's box lies square to its face"
    assert owners[south]["sizeM"][1] == pytest.approx(0.2, abs=1e-3), "and is as thick as the wall"

    in_room = own == [i for i, o in enumerate(owners) if o["ref"] == "space:room"][0]
    air = values[in_room]
    assert air.max() == pytest.approx(20.0), "nothing in the room is warmer than its air"
    assert air.min() == pytest.approx(face, abs=1e-3), "the coldest air is beside a wall, at its face (4.59; the roof's is 6.67)"
    middle = np.linalg.norm(places[in_room] - np.array([3.0, 2.0, 1.25]), axis=1) < 1.0
    assert middle.any() and values[in_room][middle] == pytest.approx(20.0), "the room's middle reads as its air"
    near_south = in_room & np.isclose(places[:, 1], 0.02, atol=2e-3)
    assert values[near_south] == pytest.approx(face, abs=1e-3), "2 cm from the wall the air is as warm as its face"
    assert item["values"][0]["range"][0] <= far and item["values"][0]["range"][1] >= 20.0


def test_heat_loss_answers_the_temperature_at_a_wall_as_its_picture_draws_it(heat_box, tmp_path):
    """sim-solver 1.17. The south wall of the box (200 mm, U 3.704, 20 / -12 °C): 4.59 °C on the room's side,
    -7.26 °C outside, -1.33 °C in its middle, the numbers of the volume test above, asked of a run without
    the picture. Asked by the kept result's folder, by the run's id, and through the command line."""
    s = run_heat(heat_box, tmp_path, "box-ask", {})
    q = U_WALL * 32
    face, far = 20 - q * 0.13, -12 + q * 0.04
    def asked(at: dict, **more) -> dict:
        return runner.ask(s["folder"], {"ask": "1.0", "value": "t", "at": {"element": "wall:south", **at}, **more})
    side = asked({})
    assert side["value"] == pytest.approx(face, abs=0.01) and side["unit"] == "degC" and side["t"] == 0.0
    assert side["solver"] == "ginnung.heat-loss" and side["version"] == "0.6.0"
    assert side["where"] == "wall:south, on space:room's side" and "Rsi" in side["method"]
    middle = asked({"depthMm": 100})
    assert middle["value"] == pytest.approx((face + far) / 2, abs=0.01)
    assert middle["where"] == "wall:south, 100 mm in from space:room's side, of 200 mm"
    assert f"{face:.2f} °C on the room's side and {far:.2f} °C on the far side" in middle["method"]
    assert asked({"depthMm": 200, "room": "space:room"})["value"] == pytest.approx(far, abs=0.01)
    run_folder = Path(s["folder"]).parent
    by_id = runner.ask(run_folder.name, {"ask": "1.0", "value": "t", "at": {"element": "wall:south", "depthMm": 100}})
    assert by_id["value"] == middle["value"], "a run id finds the same run"
    written = json.loads((run_folder / "ask" / "answer.json").read_text(encoding="utf-8"))
    assert check_answer(written)["value"] == middle["value"] and "solver" not in written, "the answer file is the contract's alone"

    from tools.sim import cli
    import contextlib
    import io
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert cli.main(["ask", s["folder"], "--value", "t", "--at", "element:wall:south", "--depth-mm", "100"]) == 0
    first, second = out.getvalue().splitlines()
    assert first.startswith(f"{middle['value']:g} degC  (ginnung.heat-loss 0.6.0: steady;") and second.strip() == middle["where"]


def test_a_question_the_run_cannot_answer_is_refused_where_it_goes_wrong(heat_box, tmp_path):
    s = run_heat(heat_box, tmp_path, "box-refuse", {})
    def refused(question: dict) -> str:
        with pytest.raises(SimError) as exc:
            runner.ask(s["folder"], {"ask": "1.0", "value": "t", **question})
        return exc.value.path
    assert refused({"at": {"element": "wall:south", "depthMm": 250}}) == "question.at.depthMm", "past its 200 mm"
    assert refused({"at": {"element": "wall:nowhere"}}) == "question.at.element"
    assert refused({"at": {"element": "wall:south", "room": "space:other"}}) == "question.at.room"
    assert refused({"at": {"element": "wall:south"}, "t": 5.0}) == "question.t", "a run of one frame holds t = 0 only"
    assert refused({"value": "rh", "at": {"element": "wall:south"}}) == "question.value"
    assert refused({"at": {"element": "wall:south", "depth": 1}}) == "question.at.depth"
    run_json = Path(s["folder"]).parent / "in" / "run.json"
    info = json.loads(run_json.read_text(encoding="utf-8"))
    info["solver"]["sha256"] = "0" * 64
    run_json.write_text(json.dumps(info), encoding="utf-8")
    assert refused({"at": {"element": "wall:south"}}) == "run", "a solver that changed since the run does not answer for it"
    with pytest.raises(SimError) as gone:
        runner.ask("run-000000000000", {"ask": "1.0", "value": "t", "at": {"element": "wall:south"}})
    assert gone.value.path == "run" and "run the scenario again" in gone.value.reason


def test_the_contracts_answer_is_what_heat_loss_says_for_its_wall(tmp_path):
    """The contract's ask fixtures: a 300 mm wall of U 0.5 at -12 and 20 °C, 40 mm in. By hand: q = 16 W/m2,
    the room face 20 - 16 x 0.13 = 17.92, the far face -12 + 16 x 0.04 = -11.36, 40 mm in 17.92 - 29.28 x 40 / 300 = 14.02."""
    from tools.sim import heat
    question = json.loads((CONTRACT / "ask-question.json").read_text(encoding="utf-8"))
    expected = json.loads((CONTRACT / "ask-answer.json").read_text(encoding="utf-8"))
    run = tmp_path / "run"
    (run / "in" / "model").mkdir(parents=True)
    (run / "in" / "scenario.json").write_text(json.dumps({"inputs": {"inside_c": 20, "outside_c": -12, "ground_c": 10, "air_changes_per_h": 0.5}}), encoding="utf-8")
    wall = {"kind": "wall", "ref": "wall_north", "globalId": "0wall00000000000000north", "areaM2": 10.0, "to": "outside",
            "uWPerM2K": 0.5, "thicknessM": 0.3, "normal": [0.0, 1.0, 0.0], "places": [[2.0, 3.0, 1.2]]}
    zone = {"ref": "space:living", "globalId": "0room00000000000000livin", "floorM": 0.0, "heightM": 2.5, "areaM2": 12.0,
            "volumeM3": 30.0, "boxM": {"min": [0.0, 0.0, 0.0], "max": [4.0, 3.0, 2.5]}, "surfaces": [wall]}
    (run / "in" / "model" / "thermal.json").write_text(json.dumps({"thermal": "1.0", "units": "m", "zones": [zone], "assumptions": []}), encoding="utf-8")
    got = heat.ask(run, check_question(question))
    assert check_answer(got) == expected


def test_a_solver_json_says_what_it_answers(tmp_path):
    airflow = json.loads((CONTRACT / "airflow-solver.json").read_text(encoding="utf-8"))
    assert check_solver(airflow)["ask"]["at"] == ["element"], "an outside solver is asked by its argv"
    builtin = json.loads((Path(runner.BUILTIN_DIR) / "ginnung.heat-loss" / "solver.json").read_text(encoding="utf-8"))
    assert check_solver(builtin)["ask"]["values"][0]["id"] == "t"
    builtin["ask"]["argv"] = ["python", "ask.py"]
    with pytest.raises(SimError) as exc:
        check_solver(builtin)
    assert exc.value.path == "ask.argv", "a built-in solver is asked through its library"
    assert check_question(json.loads((CONTRACT / "ask-question.json").read_text(encoding="utf-8")), airflow["ask"])["value"] == "t"


def test_a_wall_past_two_rooms_is_shared_out_and_a_window_with_no_u_value_is_missing(two_rooms_unsaid, tmp_path):
    two_rooms = two_rooms_unsaid
    """Checked by hand. Two rooms 2.5 m high, a living room of 4 x 3 m and a long bedroom of 12 x 3 m, with
    200 mm of concrete all round and between them; the living room's south wall holds a window of
    1.2 x 1.2 m made of a timber rail and a sheet of a material that says nothing, which states no U-value.

        living  walls to outside (10 - 1.44) + 10 + 7.5 = 26.06 m2   26.06 x 3.704 x 32 = 3,088.6 W
                the wall to the bedroom, 7.5 m2: nothing, the bedroom is as warm
                roof 12 x 4.167 x 32 = 1,600.0   floor 12 x 3.704 x 10 = 444.4   air 0.34 x 0.5 x 30 x 32 = 163.2
                at least 5,296.2 W: the window is not counted
        bed     walls 30 + 30 + 7.5 = 67.5 m2   67.5 x 3.704 x 32 = 8,000.0 W
                roof 36 x 4.167 x 32 = 4,800.0   floor 36 x 3.704 x 10 = 1,333.3   air 0.34 x 0.5 x 90 x 32 = 489.6
                14,622.9 W
    """
    s = run_heat(two_rooms, tmp_path, "two-rooms", {})
    zones = _zones(s)
    living, bed = zones["space:living"], zones["space:bed"]
    assert living["by"]["wall:south"]["areaM2"] == pytest.approx(10 - 1.44, abs=1e-3), "the wall is net of its window"
    assert bed["by"]["wall:south"]["areaM2"] == pytest.approx(30.0, abs=1e-3), "the same wall, the part that faces the other room"
    assert living["by"]["wall:north"]["areaM2"] == pytest.approx(10.0, abs=1e-3), "4 m of a wall 16.6 m long"
    assert bed["by"]["slab:lid"]["uWPerM2K"] == pytest.approx(U_ROOF, rel=1e-5), "two layers that touch are 200 mm thick, not their mean"
    assert bed["by"]["slab:floor"]["uWPerM2K"] == pytest.approx(U_FLOOR_ON_GROUND, rel=1e-5)
    between = living["by"]["wall:middle"]
    assert between["to"] == "zone"
    assert between["toZone"] == "space:bed"
    assert between["areaM2"] == pytest.approx(7.5, abs=1e-3)
    window = living["by"]["window:view:wall:south"]
    assert window["kind"] == "window"
    assert window["areaM2"] == pytest.approx(1.44, abs=1e-3), "frame and pane together are the window"
    assert window["uWPerM2K"] is None, "two materials and no stated U-value: none is made up"
    assert window["uFrom"] is None

    living_by_hand = 26.06 * U_WALL * 32 + 12 * U_ROOF * 32 + 12 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 30 * 32
    bed_by_hand = 67.5 * U_WALL * 32 + 36 * U_ROOF * 32 + 36 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 90 * 32
    totals = _room_totals(s)
    assert totals["space_living"] == pytest.approx(living_by_hand, rel=1e-5)
    assert totals["space_bed"] == pytest.approx(bed_by_hand, rel=1e-5)
    rooms = {e["ref"]: e["text"] for e in s["events"] if e["kind"] == "room"}
    assert rooms["space:living"].startswith("space:living loses at least 5,296 W"), rooms["space:living"]
    assert rooms["space:bed"].startswith("space:bed loses 14,623 W"), "a room with nothing missing is not hedged"
    missing = [e for e in s["events"] if e["kind"] == "missing"]
    assert [e["ref"] for e in missing] == ["window:view:wall:south"], "only the window: the wall between the rooms loses nothing whatever its U-value"
    assert "at least 19,919 W in all" in next(e["text"] for e in s["events"] if e["kind"] == "total")
    losses = _element_losses(s, zones)
    assert losses["wall:south"] == pytest.approx((8.56 + 30) * U_WALL * 32, rel=1e-5), "an element's loss is summed over the rooms it faces"
    assert losses["wall:middle"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(losses["window:view:wall:south"]), "no data, not zero"
    assert s["unresolvedRefs"] == []

    summer = run_heat(two_rooms, tmp_path, "two-rooms-warm", {"outside_c": 30, "rooms": ["space:living"]})
    told = next(e["text"] for e in summer["events"] if e["kind"] == "room")
    assert "loses at most" in told, "with a warmer outside, what the window lets in could only lower the total"


def test_a_u_value_ifc_states_is_used_as_it_is(two_rooms, tmp_path):
    """The same two rooms, with the window stating 1.1 W/m2K: 1.44 x 1.1 x 32 = 50.7 W more, and nothing missing."""
    import ifcopenshell
    import ifcopenshell.api

    stated = tmp_path / "stated"
    (stated / "model").mkdir(parents=True)
    ifc = ifcopenshell.open(str(two_rooms / "model" / "output.ifc"))
    pset = ifcopenshell.api.run("pset.add_pset", ifc, product=ifc.by_type("IfcWindow")[0], name="Pset_WindowCommon")
    ifcopenshell.api.run("pset.edit_pset", ifc, pset=pset, properties={"ThermalTransmittance": 1.1})
    ifc.write(str(stated / "model" / "output.ifc"))

    s = run_heat(stated, tmp_path, "stated", {"rooms": ["space:living"]})
    window = _zones(s)["space:living"]["by"]["window:view:wall:south"]
    assert window["uWPerM2K"] == pytest.approx(1.1)
    assert window["uFrom"] == "Pset_WindowCommon.ThermalTransmittance"
    by_hand = 26.06 * U_WALL * 32 + 1.44 * 1.1 * 32 + 12 * U_ROOF * 32 + 12 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 30 * 32
    assert _room_totals(s) == pytest.approx({"space_living": by_hand}, rel=1e-5), "only the room asked for"
    told = next(e["text"] for e in s["events"] if e["kind"] == "room")
    assert "at least" not in told
    assert "windows 51" in told
    assert not any(e["kind"] == "missing" for e in s["events"])

    # A wall that states its U-value says nothing of the window in it.
    ifc = ifcopenshell.open(str(two_rooms / "model" / "output.ifc"))
    south = next(w for w in ifc.by_type("IfcWall") if w.Name == "wall:south")
    pset = ifcopenshell.api.run("pset.add_pset", ifc, product=south, name="Pset_WallCommon")
    ifcopenshell.api.run("pset.edit_pset", ifc, pset=pset, properties={"ThermalTransmittance": 0.3})
    ifc.write(str(tmp_path / "walled.ifc"))
    assert cli.main(["export", "--ifc", str(tmp_path / "walled.ifc"), "--out", str(tmp_path / "walled"), "--needs", "thermal"]) == 0
    thermal = json.loads((tmp_path / "walled" / "thermal.json").read_text(encoding="utf-8"))
    by = {s["ref"]: s for s in next(z for z in thermal["zones"] if z["ref"] == "space:living")["surfaces"]}
    assert by["wall:south"]["uWPerM2K"] == pytest.approx(0.3)
    assert by["window:view:wall:south"]["uWPerM2K"] == pytest.approx(U_WINDOW, rel=1e-4), \
        "the window is aggregated under the wall, and is still its own surface: it does not take the wall's 0.3"


def test_a_room_the_model_does_not_have_is_refused_by_name(two_rooms, tmp_path):
    with pytest.raises(SimError) as refused:
        run_heat(two_rooms, tmp_path, "wrong-room", {"rooms": ["space:nope"]})
    assert refused.value.path == "inputs.rooms[0]"
    assert "space:living" in refused.value.reason, "the refusal names the rooms there are"
    only_a_beam = _frame_project(tmp_path / "beam", portal=False)
    with pytest.raises(SimError) as no_rooms:
        run_heat(only_a_beam, tmp_path, "no-rooms", {})
    assert no_rooms.value.path == "thermal"
    assert "IfcSpace" in no_rooms.value.reason
    from tools.sim import heat
    stated = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.heat-loss" / "solver.json").read_text(encoding="utf-8"))
    assert stated["budget"] == {"maxRooms": heat.MAX_ROOMS}, "the budget the solver keeps to is the one it states"


def test_a_door_leaf_and_a_pane_in_a_walls_hole_are_surfaces_of_their_own(project, tmp_path):
    """The first room's door (0.9 x 2.1 m, a 40 mm timber leaf) and window (1.2 x 1.2 m, a 20 mm pane)
    are aggregated under their walls and stand in the walls' holes."""
    assert cli.main(["export", "--ifc", str(project / "model" / "output.ifc"), "--out", str(tmp_path / "x"), "--needs", "thermal"]) == 0
    thermal = json.loads((tmp_path / "x" / "thermal.json").read_text(encoding="utf-8"))
    by = {s["ref"]: s for s in thermal["zones"][0]["surfaces"]}
    assert by[DOOR]["kind"] == "door"
    assert by[DOOR]["areaM2"] == pytest.approx(0.9 * 2.1, abs=1e-3)
    assert by[DOOR]["uWPerM2K"] == pytest.approx(1 / (0.13 + 0.04 / 0.12 + 0.04), rel=1e-5)
    assert by[WINDOW]["areaM2"] == pytest.approx(1.44, abs=1e-3)
    assert by[WINDOW]["uWPerM2K"] == pytest.approx(1 / (0.13 + 0.02 / 1.0 + 0.04), rel=1e-5)
    assert by["wall:south"]["areaM2"] == pytest.approx(15 - 0.9 * 2.1, abs=1e-3)
    assert "roof" not in {s["kind"] for s in by.values()}, "the room has no lid, and none is made up"


def test_the_cold_surfaces_of_a_room_are_shown_where_they_are(heat_box, tmp_path):
    """Checked by hand. A surface is colder on the inside than the room by the drop across its inside surface
    resistance, ``U x Rsi x (inside - other side)``. In the closed concrete box at 20 °C with -12 °C outside:

        walls   3.704 x 0.13 x 32 = 15.41   ->   4.59 °C
        roof    4.167 x 0.10 x 32 = 13.33   ->   6.67 °C
        floor   3.704 x 0.17 x 10 =  6.30   ->  13.70 °C   (10 °C in the ground)
    """
    s = run_heat(heat_box, tmp_path, "cold", {})
    folder = Path(s["folder"])
    item = next(i for i in json.loads((folder / "result.json").read_text(encoding="utf-8"))["items"] if i["id"] == "surfaces")
    assert (item["kind"], item["in"], item["values"][0]["quantity"], item["values"][0]["unit"]) == ("samples", "space", "surface_temperature", "degC")
    owner, = json.loads((folder / "surfaces" / "owners.json").read_text(encoding="utf-8"))
    assert owner["ref"] == "space:room" and owner["sizeM"] == pytest.approx([6.0, 4.0, 2.5], abs=1e-3), "the room's own box"
    points = read_npy(folder / "surfaces" / "points.npy").astype(float) / 65535.0 * np.array(owner["sizeM"]) + np.array(owner["origin"])
    temps = read_npy(folder / "surfaces" / "temperature" / "00000.npy")
    assert len(points) == len(temps) == item["count"] == owner["count"]
    # Places about a metre apart, evenly over each surface: the walls are 2.5 m high (rounded half up: three rows),
    # so 6 x 3 + 6 x 3 + 4 x 3 + 4 x 3 = 60 on the walls, and 6 x 4 = 24 on the roof and on the floor.
    assert len(temps) == 108, len(temps)
    low, high = np.array(owner["origin"]), np.array(owner["origin"]) + np.array(owner["sizeM"])
    on_roof, on_floor = np.isclose(points[:, 2], high[2], atol=0.05), np.isclose(points[:, 2], low[2], atol=0.05)
    on_wall = ~on_roof & ~on_floor
    assert on_roof.sum() == 24 and on_floor.sum() == 24, "a place in the middle of every square metre"
    assert temps[on_wall] == pytest.approx(20 - U_WALL * 0.13 * 32, abs=1e-3) and 20 - U_WALL * 0.13 * 32 == pytest.approx(4.59, abs=0.005)
    assert temps[on_roof] == pytest.approx(20 - U_ROOF * 0.10 * 32, abs=1e-3) and 20 - U_ROOF * 0.10 * 32 == pytest.approx(6.67, abs=0.005)
    assert temps[on_floor] == pytest.approx(20 - U_FLOOR_ON_GROUND * 0.17 * 10, abs=1e-3)
    assert 20 - U_FLOOR_ON_GROUND * 0.17 * 10 == pytest.approx(13.70, abs=0.005)
    assert np.all((points >= low - 1e-3) & (points <= high + 1e-3)), "every place is in its room"
    on_a_wall = np.isclose(points[on_wall][:, [0, 1]], np.array([low[:2], high[:2]])[:, None, :].reshape(2, 1, 2), atol=0.05).any(axis=(0, 2))
    assert on_a_wall.all(), "a wall's places lie on the walls"
    coldest = next(e for e in s["events"] if e["kind"] == "coldest")
    assert coldest["text"].startswith("the coldest surface on the inside is wall:") and "about 4.6 °C with 20 °C in the room" in coldest["text"]
    assert len(coldest["at"]) == 3


def test_a_surface_with_no_u_value_has_no_temperature_and_one_to_a_room_is_as_warm_as_the_room(two_rooms_unsaid, tmp_path):
    s = run_heat(two_rooms_unsaid, tmp_path, "two-cold", {})
    zones = _zones(s)
    window = zones["space:living"]["by"]["window:view:wall:south"]
    assert window["uWPerM2K"] is None and window["places"], "the window is placed, and has no U-value"
    assert heat.inside_surface_c(window, 20.0, -12.0, 10.0) is None, "not computed, not guessed"
    between = next(sf for sf in zones["space:living"]["surfaces"] if sf["to"] == "zone")
    assert heat.inside_surface_c(between, 20.0, -12.0, 10.0) == 20.0
    folder = Path(s["folder"])
    owners = json.loads((folder / "surfaces" / "owners.json").read_text(encoding="utf-8"))
    assert [o["ref"] for o in owners] == ["space:living", "space:bed"] or {o["ref"] for o in owners} == {"space:living", "space:bed"}
    temps = read_npy(folder / "surfaces" / "temperature" / "00000.npy")
    assert sum(o["count"] for o in owners) == len(temps) and float(temps.max()) == pytest.approx(20.0), "the wall between the rooms"


# ----------------------------------------------------------------------------- where the floors are

TWO_STOREYS = """
from lite_step import compile_main
from lite_step.models import Project, Storey, Wall, Slab, Space, Column, Beam, Box, Point, Material

T, H, LX, LY = 200, 2500, 6000, 4000
CONCRETE, TIMBER = Material(key="Concrete_C25-30"), Material(key="Timber_C24")


def wall(name, x0, y0, x1, y1):
    w = Wall(name=name)
    w.add(Box(name="body", start=Point(x=x0, y=y0, z=0), end=Point(x=x1, y=y1, z=H), material=CONCRETE))
    return w


def slab(name, z):
    s = Slab(name=name)
    s.add(Box(name="body", start=Point(x=-T, y=-T, z=z), end=Point(x=LX + T, y=LY + T, z=z + 200), material=CONCRETE))
    return s


def generate_project():
    proj = Project(name="Two storeys")
    ground, upper = Storey(name="ground", elevation=0), Storey(name="upper", elevation=H + 200)
    proj.add_storey(upper)                                  # the upper one first: the order is by level, not as written
    proj.add_storey(ground)
    room = Space(name="room")
    room.add(Box(start=Point(x=0, y=0, z=0), end=Point(x=LX, y=LY, z=H)))
    post = Column(name="post")                              # a frame beside the room, for the frame solver
    post.add(Box(name="body", start=Point(x=9900, y=-100, z=0), end=Point(x=10100, y=100, z=3000), material=TIMBER))
    arm = Beam(name="arm")
    arm.add(Box(name="body", start=Point(x=9900, y=-100, z=3000), end=Point(x=12100, y=100, z=3300), material=TIMBER))
    ground.add(wall("south", -T, -T, LX + T, 0), wall("north", -T, LY, LX + T, LY + T), wall("west", -T, 0, 0, LY),
               wall("east", LX, 0, LX + T, LY), slab("floor", -200), room, post, arm)
    upper.add(slab("deck", H))
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
"""
EVERY_SOLVER = [("ginnung.egress", {"occupants": [{"space": "space:room:storey:ground", "count": 2}], "duration_s": 10}),
                ("ginnung.frame", {}), ("ginnung.leak", {}), ("ginnung.heat-loss", {})]


@pytest.fixture(scope="module")
def two_storeys(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("storeys") / "two"
    (root / "model").mkdir(parents=True)
    (root / "model" / "output.py").write_text(TWO_STOREYS, encoding="utf-8")
    done = subprocess.run([sys.executable, "-m", "lite_step", str(root / "model" / "output.py")], cwd=str(REPO),
                          env={**os.environ, "PYTHONPATH": str(REPO)}, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return root


def _storeys(summary: dict) -> list:
    return json.loads((Path(summary["folder"]) / "result.json").read_text(encoding="utf-8"))["storeys"]


@pytest.mark.parametrize("solver, inputs", EVERY_SOLVER, ids=[s for s, _ in EVERY_SOLVER])
def test_every_built_in_result_says_where_the_floors_are(two_storeys, tmp_path, solver, inputs):
    s = runner.run_scenario(scenario(tmp_path, "floors", inputs, solver=solver), ifc=two_storeys / "model" / "output.ifc", project=two_storeys)
    storeys = _storeys(s)
    assert [(st["ref"], st["elevationM"]) for st in storeys] == [("storey:ground", pytest.approx(0.0, abs=1e-9)), ("storey:upper", pytest.approx(2.7))], \
        "both storeys, in metres, lowest first"
    stated = json.loads((Path(s["folder"]).parent / "in" / "model" / "spaces.json").read_text(encoding="utf-8"))["storeys"]
    assert storeys == stated, "as the model input states them: nothing is measured again"
    assert s["unresolvedRefs"] == [], "a storey is named by a GlobalId the model has"


def test_a_model_with_no_storey_gives_an_empty_list_and_never_a_guess(two_storeys, tmp_path):
    import ifcopenshell
    import ifcopenshell.api
    ifc = ifcopenshell.open(str(two_storeys / "model" / "output.ifc"))
    for storey in ifc.by_type("IfcBuildingStorey"):
        ifcopenshell.api.run("root.remove_product", ifc, product=storey)
    bare = tmp_path / "bare.ifc"
    ifc.write(str(bare))
    assert len(ifcopenshell.open(str(bare)).by_type("IfcBuildingStorey")) == 0, "the model has no storey left"
    s = runner.run_scenario(scenario(tmp_path, "no-floors", {}, solver="ginnung.frame"), ifc=bare)
    assert _storeys(s) == [], "the room and the column still stand at 0 m; no level is made up from them"
    assert any(e["kind"] == "reaction" and e.get("ref") for e in s["events"]), "and the frame is solved all the same"


def test_a_results_storeys_are_checked_and_a_result_without_them_is_still_read(tmp_path):
    from tools.sim.records import model_storeys

    def refused_at(storeys) -> str:
        shutil.copytree(CONTRACT / "frame-load", tmp_path / "r", dirs_exist_ok=True)
        doc = json.loads((CONTRACT / "frame-load" / "result.json").read_text(encoding="utf-8"))
        assert "storeys" not in doc, "the contract's fixture is a result from before the key"
        doc["storeys"] = storeys
        (tmp_path / "r" / "result.json").write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(SimError) as refused:
            check_result(tmp_path / "r")
        return refused.value.path

    ground, upper = ({"ref": "storey:ground", "globalId": "g", "elevationM": 0.0}, {"ref": "storey:upper", "globalId": "u", "elevationM": 2.7})
    assert refused_at([upper, ground]) == "storeys[1].elevationM", "lowest first"
    assert refused_at([{**ground, "heightM": 2.7}]) == "storeys[0].heightM", "an unknown key is refused here as anywhere"
    assert refused_at([{"ref": "storey:ground", "elevationM": 0.0}]) == "storeys[0].globalId"
    assert refused_at([{**ground, "elevationM": "0"}]) == "storeys[0].elevationM"
    assert refused_at({"ground": 0.0}) == "storeys"
    doc = json.loads((tmp_path / "r" / "result.json").read_text(encoding="utf-8"))
    (tmp_path / "r" / "result.json").write_text(json.dumps({**doc, "storeys": [ground, upper]}), encoding="utf-8")
    unresolved = check_result(tmp_path / "r", known_refs={"g"})["unresolvedRefs"]
    assert "u" in unresolved, "a storey the model does not have is listed"
    assert "g" not in unresolved

    (tmp_path / "run" / "in" / "model").mkdir(parents=True)
    with pytest.raises(SimError) as missing:
        model_storeys(tmp_path / "run")
    assert missing.value.path == "needs", "a run with no spaces input is not read as a model with no storeys"
    assert "spaces" in missing.value.reason
    (tmp_path / "run" / "in" / "model" / "spaces.json").write_text(json.dumps({"storeys": [upper, ground], "items": []}), encoding="utf-8")
    assert [s["ref"] for s in model_storeys(tmp_path / "run")] == ["storey:ground", "storey:upper"]



# ------------------------------------------------------------------------------ heat over a year

def _epw(path: Path, outside=lambda h: -12.0, direct=lambda h: 0.0, diffuse=lambda h: 0.0, *, hours: int = 8760,
         place: str = "Testby,-,DNK,made-up,000000,55.70,12.60,1.0,5.0") -> Path:
    """A weather file in the EnergyPlus format, made here: the place, eight header lines, then a
    row per hour. The global radiation is written as the diffuse part alone: the tests that use
    the sun read planes, not the ground's reflection."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, hour = [f"LOCATION,{place}", *[f"HEADER {n}" for n in range(7)]], 0
    for month, days in enumerate((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31), start=1):
        for day in range(1, days + 1):
            for clock in range(1, 25):
                if hour < hours:
                    rows.append(f"2021,{month},{day},{clock},0,?,{outside(hour):.2f},0,50,101325,0,0,0,"
                                f"{diffuse(hour):.1f},{direct(hour):.1f},{diffuse(hour):.1f},0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0")
                hour += 1
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def run_year(project: Path, tmp_path: Path, name: str, inputs: dict) -> dict:
    return runner.run_scenario(scenario(tmp_path, name, {"weather": "inputs/weather.epw", **inputs}, solver="ginnung.heat-year"),
                               ifc=project / "model" / "output.ifc", project=project)


def _rooms_over_the_year(summary: dict, item: str) -> tuple[list[str], np.ndarray]:
    folder = Path(summary["folder"])
    rooms = json.loads((folder / item / "spaces.json").read_text(encoding="utf-8"))
    return [room["ref"] for room in rooms], read_npy(folder / item / "frames.npy")


def test_in_weather_that_never_changes_a_year_needs_what_the_cold_day_needs(heat_box, tmp_path):
    """Checked by hand, against the steady heat loss of the same box (10,341.2 W at -12 °C, the
    docstring of ``test_a_closed_box_loses_what_the_hand_calculation_says``): with -12 °C every
    hour and no sun, the heat stores settle and every hour needs exactly that."""
    _epw(tmp_path / "inputs" / "weather.epw")
    s = run_year(heat_box, tmp_path, "steady", {})
    refs, power = _rooms_over_the_year(s, "heating")
    _refs, air = _rooms_over_the_year(s, "air")
    assert refs == ["space:room"] and power.shape == (8760, 1)
    by_hand = 50 * U_WALL * 32 + 24 * U_ROOF * 32 + 24 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 60 * 32
    assert float(power.min()) == pytest.approx(by_hand, abs=0.1) and float(power.max()) == pytest.approx(by_hand, abs=0.1)
    assert float(air.min()) == pytest.approx(20.0) and float(air.max()) == pytest.approx(20.0), "the heater holds the air where it was asked to"

    record = json.loads((Path(s["folder"]) / "result.json").read_text(encoding="utf-8"))
    assert record["time"] == {"t0": 0.0, "dt": 3600.0, "frames": 8760, "complete": True, "calendar": {"start": "2021-01-01T00:00"}}
    assert [(i["id"], i.get("on")) for i in record["items"]] == [("air", "space"), ("heating", "space"), ("weather", None), ("events", None)]
    total = next(e["text"] for e in s["events"] if e["kind"] == "total")
    assert f"{by_hand * 8.76:,.0f} kWh" in total, total
    assert f"{by_hand * 8.76 / 24:,.1f} kWh per m2" in total, "the year's need per square metre of the room's 24 m2 floor"
    told = [e["text"] for e in s["events"] if e["kind"] == "assumed"]
    assert any("Testby (55.70°, 12.60°, UTC+1)" in t and "weather.epw" in t for t in told), "a result says whose weather it is"
    assert any("north is along the model's +Y" in t for t in told)


def test_the_export_says_which_way_a_surface_faces_and_what_it_stores(heat_box, tmp_path):
    _epw(tmp_path / "inputs" / "weather.epw")
    room = _zones(run_year(heat_box, tmp_path, "facing", {}))["space:room"]
    faces = {ref: (s["azimuthDeg"], s["tiltDeg"]) for ref, s in room["by"].items()}
    assert faces == {"wall:south": (180.0, 90.0), "wall:north": (0.0, 90.0), "wall:west": (270.0, 90.0), "wall:east": (90.0, 90.0),
                     "slab:lid": (None, 0.0), "slab:floor": (None, 180.0)}
    # Checked by hand: 0.2 m of concrete at 2,400 kg/m3 and 880 J/kgK stores 422,400 J per m2 and kelvin.
    assert room["by"]["wall:south"]["capacityJPerM2K"] == pytest.approx(0.2 * 2400 * 880, rel=1e-4)
    assert "MassDensity" in room["by"]["wall:south"]["capacityFrom"]
    assert all(s["gValue"] is None for s in room["by"].values()), "nothing here is a window"


def test_a_room_left_alone_cools_as_one_store_does():
    """Checked by hand. A room with no heat store in its walls: its air holds C = 240,000 J/K and
    loses H = 100 W/K. Left alone at 20 °C in 0 °C weather, backward Euler gives after each hour
    T x C / (C + H x 3600) = T x 0.4, and the true answer is T x exp(-1.5) = T x 0.2231: an hourly
    step is coarse for a room this light, and the test pins the method, not the physics."""
    from tools.sim import heat_year

    none = np.zeros(0)
    net = {"count": 1, "toOutside": np.array([100.0]), "toGround": np.array([0.0]), "sunIn": np.zeros((8760, 1)), "roomOf": np.zeros(0, dtype=np.int64),
           "stored": none, "toAir": none, "toOther": none, "onGround": np.zeros(0, dtype=bool), "share": none,
           "hasStore": np.array([False]), "airStored": np.array([240_000.0]), "gains": np.array([0.0])}
    temps, power, _chill, _state = heat_year.run_year(net, np.zeros(8760), -50.0, 10.0, (np.array([20.0]), none))
    assert temps[:3, 0] == pytest.approx([8.0, 3.2, 1.28], rel=1e-5)
    assert float(power.max()) == 0.0, "a heater set far below the room gives nothing"
    # The same room with 500 W of sun on its air and no loss but through the 100 W/K: it settles 5 K over the weather.
    net["sunIn"] = np.full((8760, 1), 500.0)
    temps, _power, _chill, _state = heat_year.run_year(net, np.zeros(8760), -50.0, 10.0, (np.array([20.0]), none))
    assert float(temps[-1, 0]) == pytest.approx(5.0, abs=1e-4)


def test_the_sun_stands_where_it_should_and_a_south_window_sees_more_of_it():
    """Checked by hand: at the equator at the spring equinox (day 81) the sun passes straight
    overhead at solar noon; at 55.7 °N at midwinter (day 355) it stands 90 - 55.7 - 23.45 = 10.85°
    over the horizon at noon, in the south."""
    from tools.sim import heat_year

    overhead = heat_year.sun_vectors(0.0, 0.0, 0.0)[80 * 24 + 11:80 * 24 + 13]
    assert overhead[:, 2].max() > 0.99
    noon = heat_year.sun_vectors(55.7, 15.0, 1.0)[354 * 24 + 11:354 * 24 + 13]
    height = np.degrees(np.arcsin(noon[:, 2].max()))
    assert height == pytest.approx(10.85, abs=0.25), "half an hour either side of noon the sun is a little lower"
    assert (noon[:, 1] < 0).all(), "north of the tropics the midday sun is in the south"

    weather = {"direct": np.full(8760, 800.0), "diffuse": np.full(8760, 100.0), "global": np.full(8760, 100.0)}
    sun = heat_year.sun_vectors(55.7, 15.0, 1.0)
    south, north = (heat_year.on_plane(weather, sun, azimuth, 90.0)[354 * 24 + 11] for azimuth in (180.0, 0.0))
    assert north == pytest.approx(100 * 0.5 + 0.2 * 100 * 0.5), "a north wall at midday gets half the sky and the ground's share, no direct sun"
    assert south == pytest.approx(north + 800 * float(-sun[354 * 24 + 11, 1]), rel=1e-6)
    flat = heat_year.on_plane(weather, sun, None, 0.0)[354 * 24 + 11]
    assert flat == pytest.approx(100 + 800 * float(sun[354 * 24 + 11, 2]), rel=1e-6), "a flat roof sees the whole sky and no ground"
    assert heat_year.on_plane(weather, sun, 180.0, 90.0)[2] == pytest.approx(north), "at night only what the file calls diffuse is left"


def _restated(project: Path, into: Path, psets: dict) -> Path:
    """The project with property sets added to its one window."""
    import ifcopenshell
    import ifcopenshell.api

    (into / "model").mkdir(parents=True)
    ifc = ifcopenshell.open(str(project / "model" / "output.ifc"))
    for name, properties in psets.items():
        pset = ifcopenshell.api.run("pset.add_pset", ifc, product=ifc.by_type("IfcWindow")[0], name=name)
        ifcopenshell.api.run("pset.edit_pset", ifc, pset=pset, properties=properties)
    ifc.write(str(into / "model" / "output.ifc"))
    return into


def test_a_window_with_no_stated_u_value_is_its_pane_and_its_frame_by_area(two_rooms, tmp_path):
    """Checked by hand (EN ISO 10077-1 without the edge term). The room sees 1.2 x 1.15 m of glass
    and 1.2 x 0.05 m of rail: 95.83 % glass.

        pane   20 mm of glass at 1.0 W/mK     U = 1 / (0.13 + 0.020 + 0.04) = 5.263
        rail   80 mm of timber at 0.12 W/mK   U = 1 / (0.13 + 0.667 + 0.04) = 1.195
        window 0.9583 x 5.263 + 0.0417 x 1.195 = 5.094 W/m2K        1.44 x 5.094 x 32 = 234.7 W
    """
    s = run_heat(two_rooms, tmp_path, "glazed", {"rooms": ["space:living"]})
    window = _zones(s)["space:living"]["by"]["window:view:wall:south"]
    assert window["glazedShare"] == pytest.approx(GLAZED, abs=1e-3)
    assert window["uWPerM2K"] == pytest.approx(U_WINDOW, rel=1e-4) and window["uWPerM2K"] == pytest.approx(5.094, abs=2e-3)
    assert window["uFrom"].startswith("pane and frame: 96 % glass as one solid sheet of 20 mm Glass_Monolithic")
    by_hand = 26.06 * U_WALL * 32 + 1.44 * U_WINDOW * 32 + 12 * U_ROOF * 32 + 12 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 30 * 32
    assert _room_totals(s) == pytest.approx({"space_living": by_hand}, rel=1e-4)
    assert not any(e["kind"] == "missing" for e in s["events"]), "a window that says what it is made of is counted"
    said = next(e["text"] for e in s["events"] if e["kind"] == "assumed" and "EN ISO 10077-1" in e["text"])
    assert "a single sheet has no spacer, so there is no loss along the edge of the glass" in said
    assert "an insulating unit must state its ThermalTransmittanceWinter" in said, "a solid sheet is not what a double pane is"
    assert window["glassEdgeM"] is None, "a single sheet has no edge term"
    wall = _zones(s)["space:living"]["by"]["wall:south"]
    assert wall["glazedShare"] is None and wall["gValue"] is None, "a wall has no glass"


#: The edge of the glass the living room sees: the pane is 1.2 x 1.15 m.
GLASS_EDGE = 2 * (1.2 + 1.15)


def test_the_glass_s_own_stated_u_value_is_weighed_with_the_frame(two_rooms, tmp_path):
    """A double pane says what it is: glass at 1.1 W/m2K, so coated, in a timber frame: psi 0.08 W/mK.
    0.9583 x 1.1 + 0.0417 x 1.195 + 4.70 m x 0.08 / 1.44 m2 = 1.104 + 0.261 = 1.365."""
    double = _restated(two_rooms, tmp_path / "double", {"Pset_DoorWindowGlazingType": {"ThermalTransmittanceWinter": 1.1}})
    s = run_heat(double, tmp_path, "double", {"rooms": ["space:living"]})
    window = _zones(s)["space:living"]["by"]["window:view:wall:south"]
    assert window["glassEdgeM"] == pytest.approx(GLASS_EDGE, abs=1e-3)
    assert window["uWPerM2K"] == pytest.approx(GLAZED * 1.1 + (1 - GLAZED) * U_RAIL + GLASS_EDGE * 0.08 / 1.44, rel=1e-4)
    assert window["uWPerM2K"] == pytest.approx(1.365, abs=2e-3)
    assert "Pset_DoorWindowGlazingType.ThermalTransmittanceWinter" in window["uFrom"]
    said = next(e["text"] for e in s["events"] if e["kind"] == "assumed" and "EN ISO 10077-1" in e["text"])
    assert "insulating unit" not in said, "nothing is taken as a single pane"
    assert "4.70 m of glass edge at psi 0.08 W/mK" in said and "a frame that is not metal and coated glass" in said
    whole = _restated(two_rooms, tmp_path / "whole", {"Pset_WindowCommon": {"ThermalTransmittance": 0.8},
                                                       "Pset_DoorWindowGlazingType": {"ThermalTransmittanceWinter": 1.1}})
    window = _zones(run_heat(whole, tmp_path, "whole", {"rooms": ["space:living"]}))["space:living"]["by"]["window:view:wall:south"]
    assert window["uWPerM2K"] == pytest.approx(0.8) and window["uFrom"] == "Pset_WindowCommon.ThermalTransmittance", \
        "what IFC states for the whole window is used as it is"
    assert window["glazedShare"] == pytest.approx(GLAZED, abs=1e-3), "and the glass is still measured, for the sun"
    assert window["glassEdgeM"] is None, "a stated U-value for the whole holds its edge already"


def test_an_uncoated_unit_loses_along_the_edge_of_its_glass_what_the_standard_s_default_says(two_rooms, tmp_path):
    """An uncoated double unit (Ug 2.8) in the timber frame: psi 0.06 W/mK, the default of EN ISO 10077-1
    for a conventional spacer in a frame that is not metal. Checked by hand:

        window  0.9583 x 2.8 + 0.0417 x 1.195 + 4.70 x 0.06 / 1.44 = 2.683 + 0.050 + 0.196 = 2.929 W/m2K
        edge    4.70 m x 0.06 W/mK x 32 K = 9.02 W of the room's total
    """
    unit = _restated(two_rooms, tmp_path / "uncoated", {"Pset_DoorWindowGlazingType": {"ThermalTransmittanceWinter": 2.8}})
    s = run_heat(unit, tmp_path, "uncoated", {"rooms": ["space:living"]})
    window = _zones(s)["space:living"]["by"]["window:view:wall:south"]
    without_edge = GLAZED * 2.8 + (1 - GLAZED) * U_RAIL
    assert window["uWPerM2K"] == pytest.approx(without_edge + GLASS_EDGE * 0.06 / 1.44, rel=1e-4)
    assert window["uWPerM2K"] == pytest.approx(2.929, abs=2e-3)
    assert window["uFrom"].startswith("pane, frame and the edge of the glass: ")
    rest = 26.06 * U_WALL * 32 + 12 * U_ROOF * 32 + 12 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 30 * 32
    assert _room_totals(s)["space_living"] == pytest.approx(rest + 1.44 * without_edge * 32 + GLASS_EDGE * 0.06 * 32, rel=1e-4)
    assert GLASS_EDGE * 0.06 * 32 == pytest.approx(9.02, abs=0.01)
    said = next(e["text"] for e in s["events"] if e["kind"] == "assumed" and "EN ISO 10077-1" in e["text"])
    assert "psi 0.06 W/mK" in said and "a frame that is not metal and uncoated glass" in said


def test_the_sun_comes_in_through_the_glass_that_is_there(two_rooms, two_rooms_unsaid, tmp_path):
    midday = lambda h: 600.0 if 10 <= h % 24 < 14 else 0.0   # noqa: E731
    _epw(tmp_path / "inputs" / "weather.epw", outside=lambda h: 5.0, direct=midday, diffuse=lambda h: midday(h) / 6)
    stated = {"Pset_WindowCommon": {"ThermalTransmittance": 1.1}}
    measured = run_year(_restated(two_rooms, tmp_path / "measured", stated), tmp_path, "measured", {})
    unsaid = run_year(_restated(two_rooms_unsaid, tmp_path / "unsaid", stated), tmp_path, "unsaid", {})
    half = run_year(_restated(two_rooms_unsaid, tmp_path / "half", {"Pset_WindowCommon": {"ThermalTransmittance": 1.1, "GlazingAreaFraction": 0.5}}),
                    tmp_path, "half", {})
    by = lambda s: _zones(s)["space:living"]["by"]["window:view:wall:south"]   # noqa: E731
    assert by(unsaid)["glazedShare"] is None and by(half)["glazedShare"] == pytest.approx(0.5)
    assumed = lambda s: [e["text"] for e in s["events"] if e["kind"] == "assumed"]   # noqa: E731
    assert any("do not say how much of them is glass" in t and "75 %" in t and "window:view:wall:south" in t for t in assumed(unsaid))
    assert not any("do not say how much of them is glass" in t for t in assumed(measured) + assumed(half))
    refs, most = _rooms_over_the_year(measured, "heating")
    _refs, default = _rooms_over_the_year(unsaid, "heating")
    _refs, least = _rooms_over_the_year(half, "heating")
    living = refs.index("space:living")
    assert most[:, living].sum() < default[:, living].sum() < least[:, living].sum(), \
        "the same window and weather: 96 % glass spares the heater more than the default 75 %, and that more than a stated 50 %"


def test_a_door_with_a_pane_lets_the_sun_in_and_a_plain_door_does_not(tmp_path):
    from tools.sim import heat_year

    weather = heat_year.read_epw(_epw(tmp_path / "weather.epw", direct=lambda h: 500.0 if 10 <= h % 24 < 14 else 0.0))
    inputs = {"air_changes_per_h": 0.5, "gains_w_per_m2": 0.0, "window_g": 0.5, "window_frame_share": 0.25}

    def room(**door) -> dict:
        return {"ref": "space:hall", "areaM2": 10.0, "volumeM3": 25.0,
                "surfaces": [{"kind": "door", "ref": "door:front", "areaM2": 2.0, "to": "outside", "uWPerM2K": 1.5,
                              "azimuthDeg": 180.0, "tiltDeg": 90.0, "gValue": None, "glazedShare": None, **door}]}

    plain = heat_year.network([room()], inputs, weather)
    glazed = heat_year.network([room(glazedShare=0.4, gValue=0.6)], inputs, weather)
    unsaid = heat_year.network([room(glazedShare=0.4)], inputs, weather)
    assert float(plain["sunIn"].sum()) == 0.0 and plain["noShare"] == [], "a door that states no glass is not given a window's default"
    assert float(glazed["sunIn"].sum()) > 0.0 and glazed["noG"] == []
    assert float(unsaid["sunIn"].sum()) == pytest.approx(float(glazed["sunIn"].sum()) * 0.5 / 0.6, rel=1e-9) and unsaid["noG"] == ["door:front"]


def _plate(x0: float, y0: float, x1: float, y1: float, z: float) -> np.ndarray:
    """A level rectangle as two triangles."""
    return np.array([[[x0, y0, z], [x1, y0, z], [x1, y1, z]], [[x0, y0, z], [x1, y1, z], [x0, y1, z]]], dtype=np.float64)


def test_the_sun_s_bins_run_by_altitude_then_azimuth_from_north_and_share_the_sky_out_whole():
    dirs, weight = heat.sun_bins(None)
    assert dirs.shape == (324, 3) and weight.sum() == pytest.approx(1.0, rel=1e-12), "sin 90 deg less sin 0"
    south_low = dirs[36 * 0 + 18]                                    # azimuth 185, altitude 5
    assert south_low[2] == pytest.approx(math.sin(math.radians(5)))
    assert math.degrees(math.atan2(south_low[0], south_low[1])) % 360 == pytest.approx(185.0)
    turned, _weight = heat.sun_bins([1.0, 0.0])                      # north along the model's +X
    assert turned[18][0] == pytest.approx(-math.cos(math.radians(5)) * math.cos(math.radians(5)), abs=1e-12), "south is -X"


def test_a_ray_is_hidden_by_what_it_meets_and_not_by_what_it_leaves_from_or_passes_beside():
    plate = _plate(-1, -1, 1, 1, 2.0)
    origins = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    up = np.tile([0.0, 0.0, 1.0], (4, 1))
    assert heat.hidden(origins, up, plate).tolist() == [True, False, False, False],         "under the plate; beside it; on it (leaves from it); above it"


def test_an_overhang_hides_the_high_sun_from_a_window_and_lets_the_low_sun_in():
    """Checked by hand. A window facing south (its one place at the origin) under a plate 1 m deep and 1 m
    above it, 100 m wide. A sun at azimuth 185 deg meets the plate when it climbs 1 m before it goes 1 m
    out: tan(altitude) >= cos(5 deg), altitude >= 44.9 deg. So the bin at 45 deg is hidden and that at 35 not;
    a sun from the north is behind the window."""
    solid = (_plate(-50, -1, 50, 0, 1.0), np.array([7, 7]))
    shade = heat.shade_of([[0.0, 0.0, 0.0]], [0.0, -1.0, 0.0], [], solid, heat.sun_bins(None))
    lit = shade["sunlit"]
    assert len(lit) == 324
    assert lit[36 * 4 + 18] == 0.0 and lit[36 * 3 + 18] == 1.0
    assert lit[36 * 0 + 0] == 0.0 and lit[36 * 3 + 0] == 0.0, "the north is behind the window"
    assert 0.0 < shade["skyView"] < 1.0
    free = heat.shade_of([[0.0, 0.0, 0.0]], [0.0, -1.0, 0.0], [7], solid, heat.sun_bins(None))
    assert free["skyView"] == 1.0 and min(free["sunlit"][36 * 3 + 9:36 * 3 + 27]) == 1.0, "its own element hides nothing"


def test_a_shaded_window_lets_in_only_what_its_shade_lets_through(tmp_path):
    from tools.sim import heat_year

    weather = heat_year.read_epw(_epw(tmp_path / "weather.epw", direct=lambda h: 500.0 if 10 <= h % 24 < 14 else 0.0,
                                      diffuse=lambda h: 100.0 if 8 <= h % 24 < 16 else 0.0))
    inputs = {"air_changes_per_h": 0.5, "gains_w_per_m2": 0.0, "window_g": 0.5, "window_frame_share": 0.25}

    def room(shade) -> dict:
        return {"ref": "space:hall", "areaM2": 10.0, "volumeM3": 25.0,
                "surfaces": [{"kind": "window", "ref": "window:south", "areaM2": 2.0, "to": "outside", "uWPerM2K": 1.2,
                              "azimuthDeg": 180.0, "tiltDeg": 90.0, "gValue": 0.6, "glazedShare": 0.7, "shade": shade}]}

    plain = heat_year.network([room(None)], inputs, weather)
    open_ = heat_year.network([room({"sunlit": [1.0] * 324, "skyView": 1.0})], inputs, weather)
    dark = heat_year.network([room({"sunlit": [0.0] * 324, "skyView": 0.0})], inputs, weather)
    half = heat_year.network([room({"sunlit": [0.5] * 324, "skyView": 0.5})], inputs, weather)
    assert np.array_equal(open_["sunIn"], plain["sunIn"]), "nothing in the way: as before"
    ground = 2.0 * 0.7 * 0.6 * 0.2 * weather["global"] * 0.5        # what the ground throws back: not shaded
    assert np.allclose(dark["sunIn"][:, 0], ground, rtol=1e-12, atol=1e-12), "all in the way: the ground's light alone"
    assert np.allclose(half["sunIn"], (plain["sunIn"] + dark["sunIn"]) / 2, rtol=1e-12), "half the sun and half the sky"
    assert plain["noShade"] == ["window:south"] and not plain["anyShade"] and half["noShade"] == []
    cut = 1 - float(half["sunIn"].sum()) / float(plain["sunIn"].sum())
    assert heat_year._cut(half, 0) == f"; shade cuts the sun through its windows by {cut * 100:.0f} %" and heat_year._cut(plain, 0) == ""
    assert 40 < cut * 100 < 50


def test_the_export_casts_a_shade_for_every_window_to_the_outside(two_rooms, tmp_path):
    _epw(tmp_path / "inputs" / "weather.epw", direct=lambda h: 400.0 if 10 <= h % 24 < 14 else 0.0)
    s = run_year(two_rooms, tmp_path, "shade", {})
    thermal = json.loads((Path(s["folder"]).parent / "in" / "model" / "thermal.json").read_text(encoding="utf-8"))
    assert thermal["thermal"] == "1.6"
    windows = [x for z in thermal["zones"] for x in z["surfaces"] if x["kind"] == "window"]
    assert windows and all(len(w["shade"]["sunlit"]) == 324 and 0.0 <= w["shade"]["skyView"] <= 1.0 for w in windows)
    assert all(x["shade"] is None for z in thermal["zones"] for x in z["surfaces"] if x["kind"] != "window")
    for w in windows:                                       # the wall the window sits in shades it when the sun runs along it
        assert max(w["shade"]["sunlit"]) == 1.0 and w["shade"]["skyView"] < 1.0, w["ref"]
    assert any("what shades a window" in a for a in thermal["assumptions"])
    assert any(e["kind"] == "assumed" and "shaded by what stands in its way" in e["text"] for e in s["events"])
    assert any(e["kind"] == "room" and "shade cuts the sun through its windows by" in e["text"] for e in s["events"])


#: The wall between the two rooms: 200 mm of concrete with a room's surface resistance on both sides.
U_BETWEEN = 1 / (0.13 + 0.1 + 0.13)


def _bed_with_no_heater(outside: float = -12.0) -> float:
    """Checked by hand. The bedroom of TWO_ROOMS with no heater, beside a living room at 20 °C:

        to the outside   walls 67.5 m2 x 3.704 + roof 36 m2 x 4.167 + air 0.34 x 0.5 x 90 = 250.0 + 150.0 + 15.3 = 415.3 W/K
        to the ground    floor 36 m2 x 3.704                                              = 133.3 W/K, at 10 °C
        to the living    wall 7.5 m2 x 2.778                                              =  20.8 W/K, at 20 °C

        T = (415.3 x -12 + 133.3 x 10 + 20.8 x 20) / (415.3 + 133.3 + 20.8) = -5.68 °C
    """
    out, ground, beside = 67.5 * U_WALL + 36 * U_ROOF + 0.34 * 0.5 * 90, 36 * U_FLOOR_ON_GROUND, 7.5 * U_BETWEEN
    return (out * outside + ground * 10.0 + beside * 20.0) / (out + ground + beside)


def test_a_room_with_no_heater_finds_its_own_temperature_and_the_room_beside_it_loses_to_it(two_rooms, tmp_path):
    cold = _bed_with_no_heater()
    assert cold == pytest.approx(-5.68, abs=0.01)
    s = run_heat(two_rooms, tmp_path, "no-heater", {"unheated": ["space:bed"]})
    told = next(e for e in s["events"] if e["kind"] == "unheated")
    assert told["ref"] == "space:bed" and len(told["at"]) == 3
    assert told["text"] == f"space:bed is not heated: {cold:.1f} °C with -12 °C outside, with {7.5 * U_BETWEEN * (20 - cold):,.0f} W from the rooms beside it"
    living = 26.06 * U_WALL * 32 + 1.44 * U_WINDOW * 32 + 12 * U_ROOF * 32 + 12 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 30 * 32
    through = 7.5 * U_BETWEEN * (20 - cold)
    assert _room_totals(s) == pytest.approx({"space_living": living + through}, rel=1e-4), "only the heated room has a total"
    room = next(e["text"] for e in s["events"] if e["kind"] == "room")
    assert f"to unheated rooms {through:,.0f}" in room
    assert "1 room(s) lose" in next(e["text"] for e in s["events"] if e["kind"] == "total")
    zones = _zones(s)
    losses = _element_losses(s, zones)
    assert losses["wall:middle"] == pytest.approx(through, rel=1e-4), "what passes between the rooms is counted once, from the heated side"
    assert losses["wall:north"] == pytest.approx(10 * U_WALL * 32 + 30 * U_WALL * (cold + 12), rel=1e-4),         "a wall past both rooms lets out what each room loses through it, the cold room at its own temperature"
    between = next(sf for sf in zones["space:living"]["surfaces"] if sf["to"] == "zone")
    assert heat.inside_surface_c(between, 20.0, -12.0, 10.0, {"space:bed": cold}) == pytest.approx(20 - U_BETWEEN * 0.13 * (20 - cold))
    with_heat = run_heat(two_rooms, tmp_path, "both-heated", {})
    assert _room_totals(with_heat)["space_living"] == pytest.approx(living, rel=1e-4), "with a heater in both, nothing passes between them"

    only = run_heat(two_rooms, tmp_path, "only-living", {"rooms": ["space:living"], "unheated": ["space:bed"]})
    assert _room_totals(only) == pytest.approx({"space_living": living + through}, rel=1e-4), "a room with no heater is part of the run whatever rooms says"
    with pytest.raises(SimError) as unknown:
        run_heat(two_rooms, tmp_path, "no-such", {"unheated": ["space:attic"]})
    assert unknown.value.path == "inputs.unheated[0]" and "space:attic" in unknown.value.reason


def test_a_slab_between_two_rooms_has_one_u_value_from_either_side():
    slab = {"uStated": None, "uStatedFrom": None, "layers": None, "materials": [{"name": "concrete", "conductivity": 2.0}]}
    by_hand = 1 / (0.10 + 0.2 / 2.0 + 0.17)          # a ceiling under, a floor over: 2.703
    for to in ("zone", "unheated"):
        below, _from, said = heat.u_value(slab, "roof", to, 0.2)
        above = heat.u_value(slab, "floor", to, 0.2)[0]
        assert below == pytest.approx(by_hand, rel=1e-5) and above == pytest.approx(by_hand, rel=1e-5),             "what leaves the room under is what enters the room over"
        assert "0.1 inside and 0.17 on the other side" in said
    assert heat.u_value(slab, "wall", "zone", 0.2)[0] == pytest.approx(U_BETWEEN, rel=1e-5), "a wall is a wall from both sides"
    assert heat.u_value(slab, "roof", "outside", 0.2)[0] == pytest.approx(U_ROOF, rel=1e-5), "and nothing changes towards the outside"


def test_a_room_named_twice_as_unheated_is_one_room(two_rooms, tmp_path):
    once = run_heat(two_rooms, tmp_path, "once", {"unheated": ["space:bed"]})
    bed = _zones(once)["space:bed"]["globalId"]
    zones = [{"ref": "space:bed", "globalId": bed}, {"ref": "space:living", "globalId": "x"}]
    assert heat.named_zones(zones, ["space:bed", bed, "space:living", "space:bed"], "inputs.unheated") == ["space:bed", "space:living"]
    twice = run_heat(two_rooms, tmp_path, "twice", {"unheated": ["space:bed", bed, "space:bed"]})
    assert _room_totals(twice) == pytest.approx(_room_totals(once), rel=1e-9)
    assert [e["text"] for e in twice["events"] if e["kind"] == "unheated"] == [e["text"] for e in once["events"] if e["kind"] == "unheated"]


def test_a_wall_with_no_u_value_between_a_room_and_one_with_no_heater_is_not_shown_as_no_loss():
    still = {"inside_c": 20, "outside_c": -12, "ground_c": 10, "air_changes_per_h": 0.5}
    shared = {"kind": "wall", "ref": "wall:middle", "globalId": "m", "areaM2": 7.5, "to": "zone", "uWPerM2K": None}
    beside = {"kind": "wall", "ref": "wall:lobby", "globalId": "l", "areaM2": 4.0, "to": "unheated", "toZone": None, "uWPerM2K": None}
    bed = {"ref": "space:bed", "volumeM3": 30.0, "surfaces": [{**shared, "toZone": "space:living"}, beside]}
    living = {"ref": "space:living", "volumeM3": 30.0, "surfaces": [{**shared, "toZone": "space:bed"}]}
    cold = {"space:bed": -12.0}
    not_heated = heat.unheated_room(bed, still, cold)
    assert not_heated["perSurface"] == [None, 0.0], "not known towards the room; nothing towards a space taken to be as warm"
    assert [s["ref"] for s in not_heated["missing"]] == ["wall:middle"]
    heated = heat.zone_loss(living, still, cold)
    refs, values = heat._per_element([living, bed], [heated, not_heated])
    assert np.isnan(values[refs.index("m")]), "the wall holds no data, not 0 W"


def test_a_room_with_no_heater_that_nothing_joins_to_anything_is_refused_by_name():
    still = {"inside_c": 20, "outside_c": -12, "ground_c": 10, "air_changes_per_h": 0}
    wall = {"kind": "wall", "ref": "wall:a", "areaM2": 10.0, "to": "outside", "toZone": None, "uWPerM2K": None}
    zones = [{"ref": "space:shed", "volumeM3": 30.0, "surfaces": [wall]},
             {"ref": "space:store", "volumeM3": 30.0, "surfaces": [{**wall, "uWPerM2K": 0.5}]}]
    with pytest.raises(SimError) as sealed:
        heat.unheated_temperatures(zones, ["space:store", "space:shed"], still)
    assert sealed.value.path == "inputs.unheated[1]", "the room that nothing joins, not the first one named"
    assert "space:shed" in sealed.value.reason
    assert heat.unheated_temperatures(zones, ["space:store"], still) == pytest.approx({"space:store": -12.0}),         "a room joined to the outside alone is as cold as the outside"
    assert heat.unheated_temperatures(zones, ["space:shed"], {**still, "air_changes_per_h": 0.5}) == pytest.approx({"space:shed": -12.0}),         "the air alone joins it to the outside"


def test_over_a_year_a_room_with_no_heater_settles_where_the_steady_figure_says(two_rooms, tmp_path):
    """A weather file of -12 °C and no sun all year: the bedroom with no heater ends at the temperature the
    steady balance gives it, and the living room's heater gives what the steady loss says, the wall
    between them included."""
    _epw(tmp_path / "inputs" / "weather.epw")
    s = run_year(two_rooms, tmp_path, "no-heater-year", {"unheated": ["space:bed"]})
    refs, air = _rooms_over_the_year(s, "air")
    _refs, power = _rooms_over_the_year(s, "heating")
    living, bed = refs.index("space:living"), refs.index("space:bed")
    cold = _bed_with_no_heater()
    assert float(air[-1, bed]) == pytest.approx(cold, abs=0.02)
    assert float(power[:, bed].max()) == 0.0, "no heater gives no heat"
    steady = (26.06 * U_WALL * 32 + 1.44 * U_WINDOW * 32 + 12 * U_ROOF * 32 + 12 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 30 * 32
              + 7.5 * U_BETWEEN * (20 - cold))
    assert float(power[-1, living]) == pytest.approx(steady, abs=1.0)
    told = {e["ref"]: e["text"] for e in s["events"] if e["kind"] == "room"}
    assert told["space:bed"].startswith(f"space:bed is not heated: coldest {cold:.1f} °C on ")
    total = next(e["text"] for e in s["events"] if e["kind"] == "total")
    assert total.startswith("1 room(s) need ") and f"{power[:, living].sum(dtype=np.float64) / 1000 / 12:,.1f} kWh per m2 of floor" in total,         "the floor of the heated room only"
    assert any("1 room(s) have no heater: space:bed" in e["text"] for e in s["events"] if e["kind"] == "assumed")
    with pytest.raises(SimError) as none:
        run_year(two_rooms, tmp_path, "nothing-heated", {"unheated": ["space:bed", "space:living"]})
    assert none.value.path == "inputs.unheated" and "nothing to heat" in none.value.reason


def _bed_kept_at(c: float, outside: float = -12.0) -> float:
    """Checked by hand. The bedroom of TWO_ROOMS heated to ``c`` beside the living room at 20 °C:

        to the outside   415.3 W/K x (c + 12)
        to the ground    133.3 W/K x (c - 10)
        to the living    7.5 m2 x 2.778 = 20.8 W/K x (c - 20)

    At 24 °C: 14,952 + 1,867 + 83 = 16,902 W, of which 83 W goes through the wall to the living room."""
    out, ground, beside = 67.5 * U_WALL + 36 * U_ROOF + 0.34 * 0.5 * 90, 36 * U_FLOOR_ON_GROUND, 7.5 * U_BETWEEN
    return out * (c - outside) + ground * (c - 10.0) + beside * (c - 20.0)


#: The living room of TWO_ROOMS at 20 °C with -12 °C outside, the wall to the bedroom left out.
LIVING_AT_20 = 26.06 * U_WALL * 32 + 1.44 * U_WINDOW * 32 + 12 * U_ROOF * 32 + 12 * U_FLOOR_ON_GROUND * 10 + 0.34 * 0.5 * 30 * 32


def test_two_heated_rooms_at_different_temperatures_pass_heat_through_the_wall_between_them(two_rooms, tmp_path):
    """The bedroom kept at 24 °C, the living room at 20: 7.5 m2 x 2.778 W/m2K x 4 K = 83.3 W go from the
    bedroom to the living room. The bedroom loses them, the living room gains them, and the two together
    lose what each loses to the outside and the ground."""
    through = 7.5 * U_BETWEEN * 4
    assert through == pytest.approx(83.3, abs=0.1)
    s = run_heat(two_rooms, tmp_path, "warm-bed", {"room_c": [{"room": "space:bed", "c": 24}]})
    totals = _room_totals(s)
    assert totals == pytest.approx({"space_living": LIVING_AT_20 - through, "space_bed": _bed_kept_at(24.0)}, rel=1e-4)
    told = {e["ref"]: e["text"] for e in s["events"] if e["kind"] == "room"}
    assert told["space:bed"].startswith(f"space:bed loses {_bed_kept_at(24.0):,.0f} W at -12 °C outside and 24 °C inside: ")
    assert f"to other rooms {through:,.0f}" in told["space:bed"] and f"to other rooms -{through:,.0f}" in told["space:living"]
    assert "inside:" not in told["space:living"].split("W at")[1].split(":")[0], "a room at the rooms' temperature is not said to be kept"
    losses = _element_losses(s, _zones(s))
    assert losses["wall:middle"] == pytest.approx(0.0, abs=1e-3), "what one room loses through it the other gains"
    said = next(e["text"] for e in s["events"] if e["kind"] == "assumed" and "own temperature" in e["text"])
    assert said.startswith("1 heated room(s) are kept at their own temperature, every other one at 20 °C: space:bed 24 °C")
    same = run_heat(two_rooms, tmp_path, "same", {"room_c": [{"room": "space:bed", "c": 20}]})
    assert _room_totals(same)["space_living"] == pytest.approx(LIVING_AT_20, rel=1e-4), "at the same temperature nothing passes"


def test_a_room_kept_warmer_warms_the_unheated_room_beside_it_and_a_wrong_room_c_is_refused(two_rooms, tmp_path):
    """The bedroom with no heater beside a living room kept at 25 °C instead of 20: the bedroom's balance takes
    the living room at 25. T = (415.3 x -12 + 133.3 x 10 + 20.8 x 25) / 569.4."""
    out, ground, beside = 67.5 * U_WALL + 36 * U_ROOF + 0.34 * 0.5 * 90, 36 * U_FLOOR_ON_GROUND, 7.5 * U_BETWEEN
    cold = (out * -12.0 + ground * 10.0 + beside * 25.0) / (out + ground + beside)
    assert cold > _bed_with_no_heater(), "a warmer room beside it warms it"
    s = run_heat(two_rooms, tmp_path, "warm-living", {"unheated": ["space:bed"], "room_c": [{"room": "space:living", "c": 25}]})
    told = next(e["text"] for e in s["events"] if e["kind"] == "unheated")
    assert told.startswith(f"space:bed is not heated: {cold:.1f} °C with -12 °C outside, with {beside * (25 - cold):,.0f} W from the rooms beside it")
    for room_c, reason in (([{"room": "space:bed", "c": 18}, {"room": "space:bed", "c": 19}], "twice"),
                           ([{"room": "space:attic", "c": 18}], "no room 'space:attic'")):
        with pytest.raises(SimError) as wrong:
            run_heat(two_rooms, tmp_path, "wrong", {"room_c": room_c})
        assert wrong.value.path == f"inputs.room_c[{len(room_c) - 1}].room" and reason in wrong.value.reason
    with pytest.raises(SimError) as both:
        run_heat(two_rooms, tmp_path, "both", {"unheated": ["space:bed"], "room_c": [{"room": "space:bed", "c": 18}]})
    assert both.value.path == "inputs.room_c[0].room" and "unheated" in both.value.reason


def test_over_a_year_two_rooms_at_their_own_temperatures_need_what_the_steady_figures_say(two_rooms, tmp_path):
    """A weather file of -12 °C and no sun all year, the bedroom kept at 24 °C: each heater gives what the
    steady loss says, the 83 W through the wall between them included, and each room's air is its own."""
    _epw(tmp_path / "inputs" / "weather.epw")
    s = run_year(two_rooms, tmp_path, "warm-bed-year", {"room_c": [{"room": "space:bed", "c": 24}]})
    refs, air = _rooms_over_the_year(s, "air")
    _refs, power = _rooms_over_the_year(s, "heating")
    living, bed = refs.index("space:living"), refs.index("space:bed")
    assert float(air[-1, bed]) == pytest.approx(24.0) and float(air[-1, living]) == pytest.approx(20.0)
    through = 7.5 * U_BETWEEN * 4
    assert float(power[-1, bed]) == pytest.approx(_bed_kept_at(24.0), abs=1.0)
    assert float(power[-1, living]) == pytest.approx(LIVING_AT_20 - through, abs=1.0)
    assert any(e["text"].startswith("1 heated room(s) are kept at their own temperature, every other one at 20 °C: space:bed 24 °C")
               for e in s["events"] if e["kind"] == "assumed")


def _with_a_stated_window(two_rooms: Path, into: Path, g: Optional[float] = None) -> Path:
    """The two rooms with the window stating 1.1 W/m2K, and how much of the sun's heat its glass lets through when asked."""
    import ifcopenshell
    import ifcopenshell.api

    (into / "model").mkdir(parents=True)
    ifc = ifcopenshell.open(str(two_rooms / "model" / "output.ifc"))
    window = ifc.by_type("IfcWindow")[0]
    pset = ifcopenshell.api.run("pset.add_pset", ifc, product=window, name="Pset_WindowCommon")
    ifcopenshell.api.run("pset.edit_pset", ifc, pset=pset, properties={"ThermalTransmittance": 1.1})
    if g is not None:
        glazing = ifcopenshell.api.run("pset.add_pset", ifc, product=window, name="Pset_DoorWindowGlazingType")
        ifcopenshell.api.run("pset.edit_pset", ifc, pset=glazing, properties={"SolarHeatGainTransmittance": g})
    ifc.write(str(into / "model" / "output.ifc"))
    return into


def test_the_sun_through_a_window_warms_the_room_and_spares_the_heater(two_rooms, tmp_path):
    midday = lambda h: 600.0 if 10 <= h % 24 < 14 else 0.0   # noqa: E731
    _epw(tmp_path / "dark" / "inputs" / "weather.epw", outside=lambda h: 5.0)
    for name in ("bright", "tinted"):
        _epw(tmp_path / name / "inputs" / "weather.epw", outside=lambda h: 5.0, direct=midday, diffuse=lambda h: midday(h) / 6)
    plain = _with_a_stated_window(two_rooms, tmp_path / "plain-model")
    # The same scenario, word for word, beside two weather files: only the file's bytes tell the runs apart.
    dark, bright = run_year(plain, tmp_path / "dark", "sun", {}), run_year(plain, tmp_path / "bright", "sun", {})
    tinted = run_year(_with_a_stated_window(two_rooms, tmp_path / "tinted-model", g=0.25), tmp_path / "tinted", "tinted", {})
    assert dark["runId"] != bright["runId"], "another weather file is another run: the file is part of what went in"
    refs, without = _rooms_over_the_year(dark, "heating")
    _refs, with_sun = _rooms_over_the_year(bright, "heating")
    _refs, behind_tint = _rooms_over_the_year(tinted, "heating")
    living, bed = refs.index("space:living"), refs.index("space:bed")
    assert with_sun[:, living].sum() < without[:, living].sum() - 1000.0, "the room with the window needs less heat when the sun comes in"
    assert with_sun[:, bed].sum() == pytest.approx(without[:, bed].sum(), rel=1e-6), "a room with no window gets no sun"
    assert _zones(tinted)["space:living"]["by"]["window:view:wall:south"]["gValue"] == pytest.approx(0.25)
    assert with_sun[:, living].sum() < behind_tint[:, living].sum() < without[:, living].sum(),         "glass that states it lets a quarter through spares less than the default half"
    assumed = lambda s: [e["text"] for e in s["events"] if e["kind"] == "assumed"]   # noqa: E731
    assert any("state no share of the sun's heat" in t and "window:view:wall:south" in t for t in assumed(bright)),         "a window that says nothing of its glass is counted at the stated default, and said"
    assert not any("state no share of the sun's heat" in t for t in assumed(tinted))
    shut = run_year(_with_a_stated_window(two_rooms, tmp_path / "shut-model", g=0.0), tmp_path / "bright", "shut", {})
    assert _zones(shut)["space:living"]["by"]["window:view:wall:south"]["gValue"] == 0.0, "glass that states it lets nothing through is not glass that says nothing"
    _refs, behind_shutters = _rooms_over_the_year(shut, "heating")
    assert behind_shutters[:, living].sum() == pytest.approx(without[:, living].sum(), rel=1e-6)
    rooms = [e for e in bright["events"] if e["kind"] == "room"]
    assert len(rooms) == len(refs) and all(" kWh over the year and at most " in e["text"] and e["at"] for e in rooms)


def test_a_floor_with_no_room_for_a_store_still_loses_to_the_ground_and_a_leap_year_gets_plain_dates(heat_box, tmp_path):
    """Checked by hand. The floor states U = 8 W/m2K, more than its surface resistance alone allows
    (1 / 0.17 = 5.9), so it has no heat store and is a plain U x A, to the ground at 10 °C and not to
    the -12 °C air: 24 x 8 x 10 = 1,920 W where the derived floor lost 888.9 W."""
    import ifcopenshell
    import ifcopenshell.api

    stated = tmp_path / "stated"
    (stated / "model").mkdir(parents=True)
    ifc = ifcopenshell.open(str(heat_box / "model" / "output.ifc"))
    floor = next(s for s in ifc.by_type("IfcSlab") if s.Name == "slab:floor")
    pset = ifcopenshell.api.run("pset.add_pset", ifc, product=floor, name="Pset_SlabCommon")
    ifcopenshell.api.run("pset.edit_pset", ifc, pset=pset, properties={"ThermalTransmittance": 8.0})
    ifc.write(str(stated / "model" / "output.ifc"))
    path = _epw(tmp_path / "inputs" / "weather.epw")
    path.write_text(path.read_text(encoding="utf-8").replace("\n2021,", "\n2020,"), encoding="utf-8")   # a leap year's number on 8,760 hours
    s = run_year(stated, tmp_path, "thin-floor", {})
    _refs, power = _rooms_over_the_year(s, "heating")
    by_hand = 50 * U_WALL * 32 + 24 * U_ROOF * 32 + 24 * 8.0 * 10 + 0.34 * 0.5 * 60 * 32
    assert float(power[-1, 0]) == pytest.approx(by_hand, abs=0.1)
    record = json.loads((Path(s["folder"]) / "result.json").read_text(encoding="utf-8"))
    assert record["time"]["calendar"] == {"start": "2001-01-01T00:00"}, "8,760 hours have no 29 February: the dates are a plain year's"


def test_a_weather_file_that_is_wrong_is_refused_where_it_is_wrong(heat_box, tmp_path):
    with pytest.raises(SimError) as none:
        run_year(heat_box, tmp_path / "none", "no-file", {})
    assert none.value.path == "inputs.weather" and "no file inputs/weather.epw" in none.value.reason
    with pytest.raises(SimError) as outside:
        runner.run_scenario(scenario(tmp_path, "climbs-out", {"weather": "inputs/../../secret.epw"}, solver="ginnung.heat-year"),
                            ifc=heat_box / "model" / "output.ifc", project=heat_box)
    assert outside.value.path == "inputs.weather" and "'..'" in outside.value.reason
    with pytest.raises(SimError) as other:
        runner.run_scenario(scenario(tmp_path, "not-weather", {"weather": "inputs/weather.csv"}, solver="ginnung.heat-year"),
                            ifc=heat_box / "model" / "output.ifc", project=heat_box)
    assert "must end in .epw" in other.value.reason
    elsewhere = _epw(tmp_path / "elsewhere" / "weather.epw")
    (tmp_path / "linked" / "inputs").mkdir(parents=True)
    try:
        os.symlink(elsewhere, tmp_path / "linked" / "inputs" / "weather.epw")
    except OSError:
        pass   # this machine does not let a test make a link (Windows without the right): the rest still holds
    else:
        with pytest.raises(SimError) as linked:
            run_year(heat_box, tmp_path / "linked", "a-link", {})
        assert "leads out of inputs/" in linked.value.reason, "a link under inputs/ to a file elsewhere is not followed"
    _epw(tmp_path / "short" / "inputs" / "weather.epw", hours=8000)
    with pytest.raises(SimError) as short:
        run_year(heat_box, tmp_path / "short", "short-year", {})
    assert "holds 8000 hours" in str(short.value)
    _epw(tmp_path / "gap" / "inputs" / "weather.epw", outside=lambda h: 99.9 if h == 4000 else 3.0)
    with pytest.raises(SimError) as gap:
        run_year(heat_box, tmp_path / "gap", "a-gap", {})
    assert "line 4009 has no dry-bulb temperature" in str(gap.value)


def test_a_kept_run_names_the_commit_it_is_asked_at(project, tmp_path, monkeypatch):
    inputs = {"occupants": [{"space": SPACE, "count": 4}], "duration_s": 60}
    monkeypatch.setattr(runner, "_model_commit", lambda _project: "a" * 40)
    first = run(project, tmp_path, "kept", inputs)
    paths = (Path(first["folder"]) / "people" / "pos-00000.npy.gz").read_bytes()
    assert json.loads((Path(first["folder"]) / "result.json").read_text(encoding="utf-8"))["sim"]["modelCommit"] == "a" * 40
    # The model's next commit changes nothing this run reads: the same run, and it is this commit's.
    monkeypatch.setattr(runner, "_model_commit", lambda _project: "b" * 40)
    again = run(project, tmp_path, "kept", inputs)
    assert again["cached"] and again["folder"] == first["folder"]
    result = json.loads((Path(again["folder"]) / "result.json").read_text(encoding="utf-8"))
    stated = json.loads((Path(again["folder"]).parent / "in" / "run.json").read_text(encoding="utf-8"))
    assert result["sim"]["modelCommit"] == stated["modelCommit"] == "b" * 40
    assert (Path(again["folder"]) / "people" / "pos-00000.npy.gz").read_bytes() == paths, "nothing else is touched"
    # Asked where no commit is known, the run keeps the commit it has: forty zeros are not a newer answer.
    monkeypatch.setattr(runner, "_model_commit", lambda _project: runner.ZERO_COMMIT)
    assert run(project, tmp_path, "kept", inputs)["cached"]
    assert json.loads((Path(first["folder"]) / "result.json").read_text(encoding="utf-8"))["sim"]["modelCommit"] == "b" * 40


def test_a_kept_run_that_cannot_be_stamped_is_still_the_answer(project, tmp_path, monkeypatch, capsys):
    inputs = {"occupants": [{"space": SPACE, "count": 4}], "duration_s": 60}
    monkeypatch.setattr(runner, "_model_commit", lambda _project: "a" * 40)
    first = run(project, tmp_path, "held", inputs)
    monkeypatch.setattr(runner, "_model_commit", lambda _project: "c" * 40)

    def refuse(_folder, _head):
        raise PermissionError("the file is open elsewhere")

    monkeypatch.setattr(runner, "_restamp", refuse)
    again = run(project, tmp_path, "held", inputs)
    assert again["cached"] and again["folder"] == first["folder"], "the result is not thrown away for its stamp"
    said = capsys.readouterr().err
    assert "could not be stamped with cccccccccccc" in said and "open elsewhere" in said, "and it is said, not swallowed"


# --- more than one floor: the stair between them (sim-solver 1.6)

OUT, GALLERY, STAIR, HALL, LOFT = "door:out:wall:south", "door:gallery:wall:south", "stair:up", "space:hall", "space:loft"
STAIR_LENGTH_M, STAIR_WIDTH_M, UPPER_M = 4.0, 1.0, 3.0          # 16 goings of 0.25 m, 1 m wide, 17 risers to 3 m
STAIR_DOWN, STAIR_UP, STAIR_FLOW = 0.77, 0.57, 1.0


def _walked(summary: dict) -> tuple[list[str], np.ndarray, np.ndarray]:
    """A run's people: the names of the means, where everyone is per frame, and by what means."""
    folder = Path(summary["folder"])
    names = json.loads((folder / "result.json").read_text(encoding="utf-8"))["items"][0]["means"]
    pos = np.concatenate([read_npy(f) for f in sorted((folder / "people").glob("pos-*.npy.gz"))])
    means = np.concatenate([read_npy(f) for f in sorted((folder / "people").glob("means-*.npy.gz"))])
    return names, pos, means


def _event(summary: dict, kind: str, has: str = "") -> dict:
    return next(e for e in summary["events"] if e["kind"] == kind and has in e["text"])


def test_two_floors_are_given_as_two_grids_and_the_stair_as_its_heights(two_floors, tmp_path):
    s = run(two_floors, tmp_path, "export", {"occupants": [{"space": LOFT, "count": 1}], "duration_s": 60})
    folder = Path(s["folder"]).parent / "in" / "model"
    record = json.loads((folder / "walkable.json").read_text(encoding="utf-8"))
    assert record["walkable"] == "1.1" and [f["floorM"] for f in record["floors"]] == [0.0, UPPER_M]
    assert record["floorM"] == 0.0 and record["file"] == record["floors"][0]["file"], "the lowest floor is still where 1.0 had it"
    ground, upper = (np.load(folder / f["file"]) for f in record["floors"])
    assert ground.shape == upper.shape == tuple(record["shape"]) and 2 not in ground, "the lowest floor is not tested for a floor"

    def cell(x: float, y: float) -> tuple[int, int]:
        return tuple(int((v - o) // record["cellM"]) for v, o in zip((x, y), record["origin"]))

    assert upper[cell(3.0, 1.5)] == 1, "the upper floor's slab is walked on"
    assert upper[cell(2.5, 3.4)] == 2, "the hole over the stair is no floor"
    assert upper[cell(1.0, -1.5)] == 2 and upper[cell(5.0, -1.5)] == 1, "open air is no floor; the bank outside the upper door is"
    assert upper[cell(3.0, -0.1)] == 0 and ground[cell(3.0, -0.1)] == 0, "the wall stands on both floors"

    assert record["skipped"] == [] and len(record["stairs"]) == 1
    stair = record["stairs"][0]
    assert stair["ref"] == STAIR and stair["ifcClass"] == "IfcStair" and (stair["lowerM"], stair["upperM"]) == (0.0, UPPER_M)
    assert stair["lengthM"] == pytest.approx(STAIR_LENGTH_M, abs=0.11) and stair["widthM"] == pytest.approx(STAIR_WIDTH_M, abs=0.06)
    heights = np.load(folder / stair["file"])
    assert heights.dtype == np.dtype("<f4") and heights.shape == tuple(stair["shape"])
    i, j = cell(0.5 + 0.125, 3.4)
    assert heights[i - stair["at"][0], j - stair["at"][1]] == pytest.approx(3.0 / 17, abs=1e-3), "the first tread, one riser up"
    i, j = cell(4.5 - 0.125, 3.4)
    assert heights[i - stair["at"][0], j - stair["at"][1]] == pytest.approx(16 * 3.0 / 17, abs=1e-3), "the last tread, one riser under the floor"
    along = np.nanmax(heights, axis=1)
    assert (np.diff(along[np.isfinite(along)]) >= 0).all(), "it climbs along +x and never comes down"


def test_people_upstairs_come_down_the_stair_one_a_second_and_leave_by_the_door(two_floors, tmp_path):
    people = 10
    s = run(two_floors, tmp_path, "down", {"occupants": [{"space": LOFT, "count": people}], "closed": [GALLERY], "duration_s": 300})
    names, pos, means = _walked(s)
    assert series(s, "people_out")[-1] == people
    assert _event(s, "stair")["ref"] == STAIR and f"by {people} people" in _event(s, "stair")["text"]
    assert f"by {people} people" in _event(s, "used", OUT)["text"]
    assert names[-2:] == ["stairs_down", "stairs_up"] and names.index("stairs_up") + 1 not in means

    down = means == names.index("stairs_down") + 1
    assert down.any(axis=0).all(), "everyone is shown on the stair"
    z = pos[:, :, 2]
    assert z[0].tolist() == [UPPER_M] * people and np.nanmin(z) == 0.0 and np.nanmax(z) == UPPER_M
    assert ((z[down] > 0.0) & (z[down] < UPPER_M)).all(), "on the stair a person stands between the floors"
    for a in range(people):
        own = z[:, a][np.isfinite(z[:, a])]
        assert (np.diff(own) <= 1e-6).all(), "nobody goes up again on the way down"
    on_stair = down.sum(axis=0) * 0.5
    by_hand = STAIR_LENGTH_M / STAIR_DOWN                      # 5.2 s
    assert by_hand - 1.0 <= on_stair.min() and on_stair.max() <= by_hand + 2.0, f"{on_stair.tolist()} s on a stair of {by_hand:.1f} s"
    x, y = pos[:, :, 0][down], pos[:, :, 1][down]
    assert x.min() >= 0.4 and x.max() <= 4.6 and y.min() >= 2.9 and y.max() <= 3.9, "they are drawn where the stair stands in the model"

    empty = _event(s, "floor")
    by_flow = people / (STAIR_FLOW * STAIR_WIDTH_M)            # 10 s: the stair's head alone
    assert "3 m is empty" in empty["text"] and by_flow - 1.5 <= empty["t"] <= by_flow + 4.0, f"empty after {empty['t']} s"
    assert _event(s, "cleared")["t"] >= empty["t"] + by_hand


def test_people_coming_up_the_other_way_narrow_the_stair_by_the_share_they_take(two_floors, tmp_path):
    """Checked by hand. Fire fighters take half the 1 m stair's width: it lets on 1.0 x 1 x (1 - 0.5) = 0.5 person
    a second, so the 10 people of the upper floor have left it after about 10 / 0.5 = 20 s instead of 10 s."""
    people = 10
    base = {"occupants": [{"space": LOFT, "count": people}], "closed": [GALLERY], "duration_s": 300}
    free = run(two_floors, tmp_path, "free", base)
    narrowed = run(two_floors, tmp_path, "counterflow", {**base, "counterflow": [{"stair": STAIR, "share": 0.5}]})
    by_flow = people / (STAIR_FLOW * STAIR_WIDTH_M * 0.5)          # 20 s
    empty = _event(narrowed, "floor")["t"]
    assert by_flow - 1.5 <= empty <= by_flow + 4.0, f"empty after {empty} s"
    assert empty - _event(free, "floor")["t"] == pytest.approx(people / (STAIR_FLOW * STAIR_WIDTH_M), abs=1.5), "10 s later than with the stair to themselves"
    assert series(narrowed, "people_out")[-1] == people, "everyone still gets out"
    said = _event(narrowed, "assumed")
    assert said["ref"] == STAIR and said["text"] == (f"{STAIR} has people coming the other way on 50 % of its width: it lets on "
                                                     "0.5 person per metre of width per second instead of 1")
    assert not [e for e in free["events"] if e["kind"] == "assumed"], "with nobody coming the other way nothing is assumed"


def test_counterflow_on_what_is_not_a_stair_or_on_one_stair_twice_is_refused_where_it_is_named(two_floors, tmp_path):
    base = {"occupants": [{"space": LOFT, "count": 1}], "duration_s": 60}
    for said, path, why in (([{"stair": OUT, "share": 0.3}], "inputs.counterflow[0].stair", "is not a stair of this model"),
                            ([{"stair": STAIR, "share": 0.3}, {"stair": STAIR, "share": 0.2}], "inputs.counterflow[1].stair", "named twice")):
        with pytest.raises(SimError) as refused:
            run(two_floors, tmp_path, "wrong-counterflow", {**base, "counterflow": said})
        assert refused.value.path == path and why in refused.value.reason
    closed = run(two_floors, tmp_path, "closed-counterflow", {**base, "closed": [STAIR], "counterflow": [{"stair": STAIR, "share": 0.3}]})
    assert not [e for e in closed["events"] if e["kind"] == "assumed"], "a closed stair has nobody on it either way"


def test_a_stair_is_climbed_more_slowly_than_it_is_walked_down(two_floors, tmp_path):
    s = run(two_floors, tmp_path, "up", {"occupants": [{"space": HALL, "count": 4}], "closed": [OUT], "duration_s": 300})
    names, pos, means = _walked(s)
    assert series(s, "people_out")[-1] == 4 and "by 4 people" in _event(s, "used", GALLERY)["text"]
    up = means == names.index("stairs_up") + 1
    assert up.any(axis=0).all() and names.index("stairs_down") + 1 not in means
    on_stair = up.sum(axis=0) * 0.5
    by_hand = STAIR_LENGTH_M / STAIR_UP                        # 7.0 s
    assert by_hand - 1.0 <= on_stair.min() and on_stair.max() <= by_hand + 2.0, f"{on_stair.tolist()} s on a stair of {by_hand:.1f} s"
    for a in range(4):
        own = pos[:, a, 2][np.isfinite(pos[:, a, 2])]
        assert own[0] == 0.0 and own[-1] == UPPER_M and (np.diff(own) >= -1e-6).all()


def test_each_floor_leaves_by_its_own_door_when_it_has_one(two_floors, tmp_path):
    s = run(two_floors, tmp_path, "own", {"occupants": [{"space": LOFT, "count": 4}, {"space": HALL, "count": 4}], "duration_s": 300})
    names, pos, means = _walked(s)
    assert series(s, "people_out")[-1] == 8 and not [e for e in s["events"] if e["kind"] == "stair"]
    assert "by 4 people" in _event(s, "used", OUT)["text"] and "by 4 people" in _event(s, "used", GALLERY)["text"]
    z = pos[:, :, 2]
    assert sorted(set(z[np.isfinite(z)].tolist())) == [0.0, UPPER_M], "nobody is between the floors"


def test_a_closed_stair_leaves_the_upper_floor_with_no_way_out(two_floors, tmp_path):
    s = run(two_floors, tmp_path, "shut-stair", {"occupants": [{"space": LOFT, "count": 3}, {"space": HALL, "count": 2}],
                                                 "closed": [GALLERY, STAIR], "duration_s": 120})
    assert series(s, "people_out")[-1] == 2, "the hall still leaves by its door"
    trapped = _event(s, "trapped")
    assert "3 of 5" in trapped["text"] and LOFT in trapped["text"] and HALL not in trapped["text"]
    assert _event(s, "stair")["text"] == f"{STAIR} is closed: nobody walks it"
    assert not [e for e in s["events"] if e["kind"] == "floor"], "a floor people are still on is not called empty"
    with pytest.raises(SimError) as unknown:
        run(two_floors, tmp_path, "no-such", {"occupants": [{"space": LOFT, "count": 1}], "closed": ["stair:down"], "duration_s": 60})
    assert unknown.value.path == "inputs.closed[0]"


def test_a_stair_that_is_not_walked_is_named_both_ways_and_may_be_closed_by_either(two_floors, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.sim_model, "_stair_run", lambda *_a, **_k: (None, 0))
    s = run(two_floors, tmp_path, "no-stair", {"occupants": [{"space": LOFT, "count": 1}], "closed": [GALLERY], "duration_s": 60})
    record = json.loads((Path(s["folder"]).parent / "in" / "model" / "walkable.json").read_text(encoding="utf-8"))
    assert record["stairs"] == [] and [k["ref"] for k in record["skipped"]] == [STAIR]
    gid = record["skipped"][0]["globalId"]
    assert len(gid) == 22, "a stair left out is named by its GlobalId as a walked one is"
    assert f"{STAIR} is not walked" in _event(s, "stair")["text"]
    for name in (STAIR, gid):
        run(two_floors, tmp_path, f"shut-{len(name)}", {"occupants": [{"space": LOFT, "count": 1}], "closed": [GALLERY, name], "duration_s": 60})


def test_the_cell_limit_is_on_every_floor_and_stair_together():
    limit = runner.sim_model.MAX_CELLS
    runner.sim_model._check_layers((4000, 4000), 1, 0, 0.1)          # one floor at the limit, as before
    runner.sim_model._check_layers((1999, 2000), 3, 1, 0.1)          # four layers of 2000 x 2000 with their blocked columns
    assert 2000 * 2000 * 4 == limit
    with pytest.raises(SimError) as over:
        runner.sim_model._check_layers((2000, 2000), 3, 1, 0.1)
    assert over.value.path == "walkable" and "3 floors and 1 stairs" in over.value.reason and "use a larger cell" in over.value.reason
    with pytest.raises(SimError):
        runner.sim_model._check_layers((4000, 4001), 1, 0, 0.1)


def test_one_floor_is_still_given_as_it_always_was(project, tmp_path):
    s = run(project, tmp_path, "one-floor", {"occupants": [{"space": SPACE, "count": 2}], "duration_s": 60})
    folder = Path(s["folder"]).parent / "in" / "model"
    record = json.loads((folder / "walkable.json").read_text(encoding="utf-8"))
    assert record["walkable"] == "1.0" and set(record) == {"walkable", "origin", "cellM", "shape", "floorM", "bandM", "file", "codes"}
    assert sorted(p.name for p in folder.glob("walkable*")) == ["walkable.json", "walkable.npy"]
    names, _pos, _means = _walked(s)
    assert names == ["walk", "queue", "wait", "door", "window", "out"], "no stair, no stair means"


# ------------------------------------------------------------------- cooling (heat-year 0.6.0, sim-solver 1.8)

def _heat_year_solver() -> dict:
    return json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.heat-year" / "solver.json").read_text(encoding="utf-8"))


def test_an_output_with_when_is_in_a_result_exactly_when_its_input_is_given(tmp_path):
    """The contract's ``heat-year-solver.json`` is the built-in ``solver.json`` word for word, and its
    ``cooling`` output (``when: "cooling_c"``) is checked against the scenario's inputs."""
    from tools.sim.records import check_scenario
    fixture = json.loads((CONTRACT / "heat-year-solver.json").read_text(encoding="utf-8"))
    assert fixture == _heat_year_solver(), "the built-in solver is the contract's fixture"
    solver = check_solver(fixture)
    check_scenario(json.loads((CONTRACT / "heat-year-scenario.json").read_text(encoding="utf-8")), solver)
    cooled = {"weather": "inputs/a.epw", "cooling_c": 26}
    rooms = check_result(CONTRACT / "cool-rooms", solver=solver, inputs=cooled)
    assert [i["id"] for i in rooms["record"]["items"]] == ["air", "heating", "cooling", "weather", "events"]
    assert read_npy(CONTRACT / "cool-rooms" / "cooling" / "frames.npy")[16].tolist() == [300.0, 0.0], "the contract's own value"
    check_result(CONTRACT / "cool-rooms", solver=solver)                    # without the scenario either way is right
    with pytest.raises(SimError) as refused:
        check_result(CONTRACT / "cool-rooms", solver=solver, inputs={"weather": "inputs/a.epw"})
    assert refused.value.path == "items" and "only when 'cooling_c' is given" in refused.value.reason

    shutil.copytree(CONTRACT / "cool-rooms", tmp_path / "r")
    doc = json.loads((tmp_path / "r" / "result.json").read_text(encoding="utf-8"))
    doc["items"] = [i for i in doc["items"] if i["id"] != "cooling"]
    (tmp_path / "r" / "result.json").write_text(json.dumps(doc), encoding="utf-8")
    check_result(tmp_path / "r", solver=solver, inputs={"weather": "inputs/a.epw"})
    with pytest.raises(SimError) as missing:
        check_result(tmp_path / "r", solver=solver, inputs=cooled)
    assert missing.value.path == "items" and "'cooling' (field) when 'cooling_c' is given" in missing.value.reason
    every = {**fixture, "outputs": [{"id": o["id"], "kind": o["kind"]} for o in fixture["outputs"]]}
    with pytest.raises(SimError) as always:
        check_result(tmp_path / "r", solver=check_solver(every))
    assert always.value.path == "items", "an output without when is in every result, as before"


def test_a_closed_box_in_hot_steady_weather_is_cooled_by_its_steady_loss_reversed(heat_box, tmp_path):
    """Checked by hand. The closed concrete box with 35 °C outside and in the ground every hour, no sun, cooled
    to 26 °C: every surface and the air change have 9 K across them, so the cooler takes out
    (50 x 3.704 + 24 x 4.167 + 24 x 3.704 + 0.34 x 0.5 x 60) x 9 = 384.27 W/K x 9 K = 3,458.5 W every hour."""
    _epw(tmp_path / "inputs" / "weather.epw", outside=lambda h: 35.0)
    s = run_year(heat_box, tmp_path, "hot", {"ground_c": 35, "cooling_c": 26})
    refs, cooling = _rooms_over_the_year(s, "cooling")
    _refs, heating = _rooms_over_the_year(s, "heating")
    _refs, air = _rooms_over_the_year(s, "air")
    by_hand = (50 * U_WALL + 24 * U_ROOF + 24 * U_FLOOR_ON_GROUND + 0.34 * 0.5 * 60) * 9
    assert by_hand == pytest.approx(3458.47, abs=0.01)
    assert refs == ["space:room"] and cooling.shape == (8760, 1)
    assert float(cooling.min()) == pytest.approx(by_hand, abs=0.1) and float(cooling.max()) == pytest.approx(by_hand, abs=0.1)
    assert float(heating.max()) == 0.0, "nothing is heated at 35 °C"
    assert float(air.min()) == pytest.approx(26.0) and float(air.max()) == pytest.approx(26.0), "the cooler holds the air where it was asked to"

    record = json.loads((Path(s["folder"]) / "result.json").read_text(encoding="utf-8"))
    assert [i["id"] for i in record["items"]] == ["air", "heating", "cooling", "weather", "events"]
    series = json.loads((Path(s["folder"]) / "weather.json").read_text(encoding="utf-8"))["series"]
    assert [x["id"] for x in series] == ["outside_c", "sun_w_per_m2", "heating_w", "cooling_w"]
    assert series[3]["v"][100] == pytest.approx(by_hand, abs=0.1)
    texts = {e["kind"]: e["text"] for e in s["events"]}
    assert texts["cooling"].startswith(f"space:room is cooled to 26 °C: {by_hand * 8.76:,.0f} kWh over the year and at most 3,458 W")
    assert texts["cooling"].endswith("; 8,760 hour(s) of cooling")
    assert texts["total-cooling"] == f"1 room(s) need {by_hand * 8.76:,.0f} kWh of cooling over the year, {by_hand * 8.76 / 24:,.1f} kWh per m2 of floor, kept at 26 °C or cooler"
    assert texts["worst-cooling"].startswith("the hardest hour of cooling is ") and "1 room(s) need 3,458 W of cooling" in texts["worst-cooling"]
    assert any(e["kind"] == "assumed" and e["text"].startswith("an ideal cooler holds the air of 1 room(s) at 26 °C") for e in s["events"])
    assert not any("have no cooler" in e["text"] for e in s["events"])


def test_a_room_with_gains_and_no_losses_is_cooled_by_its_gains():
    """Checked by hand. No surface and no air change: the air holds C = 240,000 J/K and gets 1,000 W from
    people and equipment. From 20 °C it would float 15 K up in the first hour; held at 26 °C instead, the
    cooler takes out 1,000 - 240,000 x 6 / 3,600 = 600 W, and every hour after it the whole 1,000 W."""
    from tools.sim import heat_year

    none = np.zeros(0)
    net = {"count": 1, "toOutside": np.array([0.0]), "toGround": np.array([0.0]), "sunIn": np.zeros((8760, 1)), "roomOf": np.zeros(0, dtype=np.int64),
           "stored": none, "toAir": none, "toOther": none, "onGround": np.zeros(0, dtype=bool), "share": none,
           "hasStore": np.array([False]), "airStored": np.array([240_000.0]), "gains": np.array([1000.0]),
           "setpoint": np.array([20.0]), "cooled": np.array([True]), "coolSetpoint": np.array([26.0])}
    temps, power, chill, _state = heat_year.run_year(net, np.full(8760, 30.0), 20.0, 10.0, (np.array([20.0]), none))
    assert chill[:3, 0].tolist() == pytest.approx([600.0, 1000.0, 1000.0], abs=1e-3)
    assert float(chill[1:, 0].min()) == pytest.approx(1000.0, abs=1e-3) and float(chill[:, 0].sum(dtype=np.float64)) == pytest.approx(8759 * 1000 + 600, rel=1e-6)
    assert float(temps.max()) == pytest.approx(26.0) and float(power.max()) == 0.0
    net["cooled"] = np.array([False])
    temps, _power, chill, _state = heat_year.run_year(net, np.full(8760, 30.0), 20.0, 10.0, (np.array([20.0]), none))
    assert float(chill.max()) == 0.0 and temps[:2, 0].tolist() == pytest.approx([35.0, 50.0], abs=1e-3), "with no cooler it only warms"


def test_a_cooled_room_behind_a_shaded_window_is_cooled_by_the_sun_its_shade_lets_through(tmp_path):
    """Checked by hand. The room of the shading check: one window, no heat store, 24 °C outside all year
    and cooled to 24 °C. Window and air change have nothing across them, so the cooler takes out exactly
    the sun through the glass, hour by hour; the shade that halves sun and sky halves the cooling but for
    the ground's light, which no shade cuts."""
    from tools.sim import heat_year

    weather = heat_year.read_epw(_epw(tmp_path / "weather.epw", outside=lambda h: 24.0, direct=lambda h: 500.0 if 10 <= h % 24 < 14 else 0.0,
                                      diffuse=lambda h: 100.0 if 8 <= h % 24 < 16 else 0.0))
    inputs = {"air_changes_per_h": 0.5, "gains_w_per_m2": 0.0, "window_g": 0.5, "window_frame_share": 0.25, "inside_c": 20.0, "cooling_c": 24.0}

    def room(shade) -> dict:
        return {"ref": "space:hall", "areaM2": 10.0, "volumeM3": 25.0,
                "surfaces": [{"kind": "window", "ref": "window:south", "areaM2": 2.0, "to": "outside", "uWPerM2K": 1.2,
                              "azimuthDeg": 180.0, "tiltDeg": 90.0, "gValue": 0.6, "glazedShare": 0.7, "shade": shade}]}

    cooled = {}
    for name, shade in (("plain", None), ("half", {"sunlit": [0.5] * 324, "skyView": 0.5}), ("dark", {"sunlit": [0.0] * 324, "skyView": 0.0})):
        net = heat_year.network([room(shade)], inputs, weather)
        assert net["cooled"].tolist() == [True]
        _first, _power, _chill, state = heat_year.run_year(net, weather["outside"], 20.0, 10.0)
        temps, power, chill, _state = heat_year.run_year(net, weather["outside"], 20.0, 10.0, state)
        assert np.allclose(chill[:, 0], net["sunIn"][:, 0], atol=1e-3), f"{name}: the cooler takes out the sun, hour by hour"
        assert float(temps.max()) == pytest.approx(24.0, abs=1e-4) and float(power.max()) == 0.0
        cooled[name] = float(chill.sum(dtype=np.float64))
    assert cooled["half"] == pytest.approx((cooled["plain"] + cooled["dark"]) / 2, rel=1e-5)
    assert cooled["dark"] > 0.0, "the ground's light still comes in"
    plain = heat_year.network([room(None)], {k: v for k, v in inputs.items() if k != "cooling_c"}, weather)
    assert plain["cooled"].tolist() == [False], "no cooling_c, no cooler"


def test_rooms_that_are_not_cooled_say_how_long_they_are_too_warm_and_impossible_cooling_is_refused(two_rooms, tmp_path):
    _epw(tmp_path / "inputs" / "weather.epw", outside=lambda h: 32.0 if h % 24 >= 12 else 26.0)
    s = run_year(two_rooms, tmp_path, "one-cooled", {"cooling_c": 25, "uncooled": ["space:bed"], "ground_c": 20})
    refs, cooling = _rooms_over_the_year(s, "cooling")
    _refs, air = _rooms_over_the_year(s, "air")
    living, bed = refs.index("space:living"), refs.index("space:bed")
    assert float(cooling[:, living].max()) > 0.0 and float(cooling[:, bed].max()) == 0.0
    assert float(air[:, living].max()) == pytest.approx(25.0, abs=1e-4) and float(air[:, bed].max()) > 25.0
    rooms = {e["ref"]: e["text"] for e in s["events"] if e["kind"] == "room"}
    over = int((air[:, bed] > 25.0).sum())
    assert rooms["space:bed"].endswith(f"; {over:,} hour(s) over 25 °C, not cooled") and over > 0
    assert "not cooled" not in rooms["space:living"]
    assert [e["ref"] for e in s["events"] if e["kind"] == "cooling"] == ["space:living"]
    said = [e["text"] for e in s["events"] if e["kind"] == "assumed"]
    assert any(t.startswith("1 heated room(s) have no cooler: space:bed;") for t in said)

    def refused(name: str, inputs: dict) -> SimError:
        with pytest.raises(SimError) as no:
            run_year(two_rooms, tmp_path, name, inputs)
        return no.value

    assert refused("nope", {"cooling_c": 25, "uncooled": ["space:nope"]}).path == "inputs.uncooled[0]"
    assert refused("no-cooling", {"uncooled": ["space:bed"]}).path == "inputs.uncooled"
    assert refused("all-uncooled", {"cooling_c": 25, "uncooled": ["space:bed", "space:living"]}).path == "inputs.uncooled"
    assert refused("below", {"cooling_c": 18}).path == "inputs.cooling_c"
    warm = refused("warm-bath", {"cooling_c": 25, "room_c": [{"room": "space:living", "c": 20}, {"room": "space:bed", "c": 27}]})
    assert warm.path == "inputs.room_c[1].c" and "space:bed" in warm.reason
    kept = run_year(two_rooms, tmp_path, "kept-cool", {"cooling_c": 18, "inside_c": 20, "room_c": [{"room": "space:living", "c": 17},
                                                                                                       {"room": "space:bed", "c": 16}]})
    assert any(e["kind"] == "total-cooling" and "kept at 18 °C or cooler" in e["text"] for e in kept["events"]), \
        "below inside_c is allowed when no cooled room is kept at inside_c"


def test_cooling_that_never_acts_changes_nothing_and_without_cooling_c_there_is_no_cooling(heat_box, tmp_path):
    """Without ``cooling_c`` the result is 0.5.0's: no ``cooling`` item, no ``cooling_w``, no cooling events.
    With a cooler set over every hour's temperature the air and the heating are the same bytes."""
    _epw(tmp_path / "inputs" / "weather.epw", outside=lambda h: 5.0 + 10.0 * math.sin(2 * math.pi * h / 8760),
         direct=lambda h: 600.0 if 10 <= h % 24 < 14 else 0.0)
    plain = run_year(heat_box, tmp_path, "plain", {})
    never = run_year(heat_box, tmp_path, "never", {"cooling_c": 50})
    for item in ("air", "heating"):
        assert (Path(plain["folder"]) / item / "frames.npy").read_bytes() == (Path(never["folder"]) / item / "frames.npy").read_bytes()
    assert float(_rooms_over_the_year(never, "cooling")[1].max()) == 0.0
    record = json.loads((Path(plain["folder"]) / "result.json").read_text(encoding="utf-8"))
    assert [i["id"] for i in record["items"]] == ["air", "heating", "weather", "events"]
    assert not (Path(plain["folder"]) / "cooling").exists()
    series = json.loads((Path(plain["folder"]) / "weather.json").read_text(encoding="utf-8"))["series"]
    assert [x["id"] for x in series] == ["outside_c", "sun_w_per_m2", "heating_w"]
    assert not any(e["kind"] in ("cooling", "worst-cooling", "total-cooling") or "cool" in e["text"] for e in plain["events"])
    texts = {e["kind"]: e["text"] for e in never["events"]}
    assert texts["cooling"] == "space:room is cooled to 50 °C: needs no cooling all year" and "worst-cooling" not in texts


def test_surface_points_are_the_einsum_points_to_the_bit():
    """The walkable grid samples triangles; the multiply-adds must give einsum's exact bytes (run ids hash them)."""
    import numpy as np
    from tools.sim import model as sim_model

    rng = np.random.default_rng(7)
    tris = rng.normal(scale=20.0, size=(3000, 3, 3))
    tris[::7] *= 0.01                                    # small triangles land on low levels
    got = list(sim_model._surface_points(tris, 0.35))
    edges = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
    levels = np.maximum(0, np.ceil(np.log2(np.maximum(1, np.ceil(edges / 0.35))))).astype(np.int64)
    want = []
    for level in np.unique(levels):
        k = int(2 ** level)
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = i + j <= k
        u, v = i[keep] / k, j[keep] / k
        weights = np.stack([1 - u - v, u, v], axis=1)
        group = tris[levels == level]
        per = max(1, sim_model._CHUNK_POINTS // len(weights))
        for start in range(0, len(group), per):
            want.append(np.einsum("pk,nkd->npd", weights, group[start:start + per]).reshape(-1, 3))
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g.tobytes() == w.tobytes()


def test_a_curve_input_is_points_whose_x_rises():
    from tools.sim.records import check_schema, check_value
    curve = {"type": "array", "minItems": 2, "maxItems": 64, "x-ui": "curve",
             "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}}}
    check_schema(curve, "inputs")
    check_value(curve, [[0, 0.0], [60, 500.0], [600, 500.0]], "inputs.fire")
    with pytest.raises(SimError) as e:
        check_value(curve, [[0, 0.0], [60, 500.0], [60, 400.0]], "inputs.fire")
    assert e.value.path == "inputs.fire[2][0]"
    for wrong in ({"type": "number", "x-ui": "curve"},
                  {"type": "array", "x-ui": "curve", "items": {"type": "number"}},
                  {"type": "array", "x-ui": "curve", "items": {"type": "array", "minItems": 2, "maxItems": 3, "items": {"type": "number"}}}):
        with pytest.raises(SimError) as e:
            check_schema(wrong, "inputs")
        assert e.value.path == "inputs.x-ui"
