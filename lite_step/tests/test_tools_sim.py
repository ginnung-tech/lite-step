"""``lite-step sim``: a scenario in, a checked result out (contract ``sim-solver``).

One small model serves every test: a room 6 m x 4 m with one door 0.9 m wide and one window,
compiled once from Lite-STEP. The tests say what a person relies on: how long a room takes to
empty, what a shut door does, that a result is the same every time, that a bad scenario or a bad
result is refused where it is wrong, and that somebody else's solver runs without a token.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.sim import cli, runner  # noqa: E402
from tools.sim.records import SimError, check_result, check_solver, read_npy  # noqa: E402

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
    assert [s.id for s in found] == ["ginnung.egress", "ginnung.frame", "ginnung.leak"], "the built-in solvers are still listed"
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
        else:
            check_scenario(doc, json.loads((CONTRACT / "egress-solver.json").read_text(encoding="utf-8")))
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
    weight = (q * BEAM_L + 2 * RHO_C24 * 0.04 * 9.81 * 3.15) / 1000
    assert carried == pytest.approx(weight, abs=0.06), "what the supports carry is what was put on"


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


def test_a_closed_box_is_tight(tmp_path):
    s = run_leak(_box_project(tmp_path / "whole", "whole"), tmp_path, "tight", {})
    kinds = [e["kind"] for e in s["events"]]
    assert "leak" not in kinds, [e["text"] for e in s["events"]]
    assert kinds.count("tight") == 2, "the room is tight, and so the model"
    record = json.loads((Path(s["folder"]) / "result.json").read_text(encoding="utf-8"))
    assert record["items"][0]["count"] == 0
    assert not (Path(s["folder"]) / "leaks" / "points.npy").exists(), "a test that found nothing writes no arrays"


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
    with pytest.raises(SimError) as refused:
        run_leak(tmp_path / "none", tmp_path, "wrong-room", {"rooms": ["space:nope"]})
    assert refused.value.path == "inputs.rooms[0]"
    assert "space:room" in refused.value.reason


def test_a_doorway_with_no_leaf_is_named_as_the_door_that_does_not_close(tmp_path):
    s = run_leak(_box_project(tmp_path / "doorway", "whole", doorway=True), tmp_path, "doorway", {})
    leaks = [e for e in s["events"] if e["kind"] == "leak"]
    assert len(leaks) == 1, [e["text"] for e in s["events"]]
    assert leaks[0]["ref"].startswith("door:way_out"), leaks[0]
    assert "the door does not close it" in leaks[0]["text"]
    assert "18900 cm2" in leaks[0]["text"], "900 x 2100 mm, counted exactly on a grid it lines up with"
