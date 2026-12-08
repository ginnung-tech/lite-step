"""What a project's solver needs from the computer it runs on (contract ``sim-solver`` 1.7): its
own Python packages, installed by ``uv``, and the outside programs a person installs themselves.

The tests say what a person relies on: a missing or too old program is named with where to get
it before anything runs, another version of it is another run, no path of theirs is written
down, and a solver's packages are installed once and found again.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from lite_step.tests.test_tools_sim import (REPO, WARM, _bend, _frame_project, frame_of, own_solver, project, run_frame, runs,  # noqa: F401  (fixtures)
                                              scenario)
from tools.sim import cli, envs, runner  # noqa: E402
from tools.sim.records import SimError, check_solver, read_npy, version_fits  # noqa: E402

HERE = {"program": "py-here", "version": ">=3.8", "get": "https://www.python.org/downloads/"}
VARIABLE = "LITE_STEP_PROGRAM_PY_HERE"


def _manifest(**changes) -> dict:
    record = json.loads((REPO / "tools" / "sim" / "examples" / "acme.warm-air" / "solver.json").read_text(encoding="utf-8"))
    return {**record, **changes}


def test_what_a_solver_requires_is_checked_where_it_is_wrong():
    assert check_solver(_manifest(requires=[HERE, {"program": "energyplus"}]))["requires"][0] == HERE
    run = {"env": "none", "argv": ["{program:py-here}", "{solver}/solve.py"], "gpu": "none", "timeoutS": 60}
    check_solver(_manifest(requires=[HERE], run=run))
    for requires, at in (
        ("energyplus", "requires"),
        ([{"version": ">=1"}], "requires[0].program"),
        ([{"program": "Energy Plus"}], "requires[0].program"),
        ([HERE, HERE], "requires[1].program"),
        ([{**HERE, "version": "23.1"}], "requires[0].version"),
        ([{**HERE, "version": ">=23.1 <24"}], "requires[0].version"),
        ([{**HERE, "versionArgv": "--version"}], "requires[0].versionArgv"),
        ([{**HERE, "get": "http://example.org/"}], "requires[0].get"),
        ([{**HERE, "path": "C:/EnergyPlus"}], "requires[0].path"),
    ):
        with pytest.raises(SimError) as refused:
            check_solver(_manifest(requires=requires))
        assert refused.value.path == at, f"{requires}: {refused.value}"
    with pytest.raises(SimError) as unlisted:
        check_solver(_manifest(run=run))
    assert unlisted.value.path == "run.argv[0]" and "py-here" in unlisted.value.reason
    egress = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.egress" / "solver.json").read_text(encoding="utf-8"))
    with pytest.raises(SimError) as builtin:
        check_solver({**egress, "requires": [HERE]})
    assert builtin.value.path == "requires"


def test_a_version_fits_when_every_bound_holds():
    for found, spec, fits in (("23.2.0", ">=23.1", True), ("23.1", ">=23.1.0", True), ("23.0.9", ">=23.1", False),
                              ("3.13.1", ">=3.8, <4", True), ("4.0", ">=3.8, <4", False), ("2.10", ">2.9", True),
                              ("2.9", ">2.9", False), ("1.2.0", "==1.2", True), ("1.2.1", "<=1.2", False)):
        assert version_fits(found, spec) is fits, f"{found} {spec}"


def test_a_program_is_found_by_its_variable_and_its_version_read(monkeypatch):
    monkeypatch.setenv(VARIABLE, sys.executable)
    found = envs.find_program(HERE, 0)
    assert found["program"] == "py-here" and found["path"] == sys.executable
    assert found["version"] == ".".join(str(n) for n in sys.version_info[:3]), "the first dotted number of what it prints"
    assert envs.find_program({"program": "py-here"}, 0)["version"] is None, "no version is read when none is asked"


    with pytest.raises(SimError) as old:
        envs.find_program({**HERE, "version": ">=99.1"}, 2)
    assert old.value.path == "requires[2]" and ">=99.1" in old.value.reason and found["version"] in old.value.reason
    assert HERE["get"] in old.value.reason, "and where to get a newer one"

    with pytest.raises(SimError) as silent:
        envs.find_program({**HERE, "versionArgv": ["-c", "print('no number here')"]}, 0)
    assert "names no version" in silent.value.reason and "no number here" in silent.value.reason

    monkeypatch.setenv(VARIABLE, str(Path(sys.executable).parent / "not-there.exe"))
    with pytest.raises(SimError) as gone:
        envs.find_program(HERE, 0)
    assert VARIABLE in gone.value.reason
    monkeypatch.delenv(VARIABLE)
    with pytest.raises(SimError) as missing:
        envs.find_program(HERE, 0)
    assert missing.value.path == "requires[0]" and "'py-here'" in missing.value.reason
    assert HERE["get"] in missing.value.reason and VARIABLE in missing.value.reason


def _requiring(record: dict, _folder: Path) -> None:
    record["requires"] = [HERE]
    record["run"]["argv"][0] = "{program:py-here}"


def test_a_solver_is_started_with_the_program_it_requires_and_names_its_version_not_its_path(project, tmp_path, monkeypatch, capsys):
    own_solver(project, _requiring)
    monkeypatch.delenv(VARIABLE, raising=False)
    with pytest.raises(SimError) as missing:
        runner.run_scenario(scenario(tmp_path, "radiator", WARM, solver="acme.warm-air"), ifc=project / "model" / "output.ifc", project=project)
    assert missing.value.path == "requires[0]"
    assert not list((tmp_path / "runs").glob("run-*")), "nothing is exported for a solver that cannot start"
    assert cli.main(["solvers", "--project", str(project)]) == 0
    assert "cannot run here: requires[0]" in capsys.readouterr().out

    monkeypatch.setenv(VARIABLE, sys.executable)
    s = runner.run_scenario(scenario(tmp_path, "radiator", WARM, solver="acme.warm-air"), ifc=project / "model" / "output.ifc", project=project)
    assert s["solver"] == "acme.warm-air 0.1.0" and s["frames"] == 4
    stated = json.loads((Path(s["folder"]).parent / "in" / "run.json").read_text(encoding="utf-8"))
    version = envs.find_program(HERE, 0)["version"]
    assert stated["programs"] == [{"program": "py-here", "version": version}]
    home = str(Path(sys.executable).parent)
    assert home not in json.dumps(stated) and home.replace("\\", "\\\\") not in json.dumps(stated), "the person's folders are not written down"
    assert cli.main(["solvers", "--project", str(project)]) == 0
    assert "cannot run here" not in capsys.readouterr().out

    # Another version of the program is another run, not the kept one.
    real = envs.find_programs
    monkeypatch.setattr(envs, "find_programs", lambda requires: [{**p, "version": "99.0", "identity": "99.0"} for p in real(requires)])
    other = runner.run_scenario(scenario(tmp_path, "radiator", WARM, solver="acme.warm-air"), ifc=project / "model" / "output.ifc", project=project)
    assert other["folder"] != s["folder"] and not other["cached"]
    monkeypatch.setattr(envs, "find_programs", real)
    again = runner.run_scenario(scenario(tmp_path, "radiator", WARM, solver="acme.warm-air"), ifc=project / "model" / "output.ifc", project=project)
    assert again["cached"] and again["folder"] == s["folder"]


# --- a solver's own packages

needs_uv = pytest.mark.skipif(shutil.which("uv") is None and not os.environ.get("LITE_STEP_UV"), reason="uv is not installed")


def _uv_solver(root: Path, requirements: str = "# nothing beside Python itself\n") -> Path:
    folder = root / "acme.packaged"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "requirements.txt").write_text(requirements, encoding="utf-8")
    return folder


def test_a_program_with_no_version_asked_is_kept_by_the_file_that_was_found(tmp_path, monkeypatch):
    program = tmp_path / "tool.bin"
    program.write_bytes(b"one")
    monkeypatch.setenv(VARIABLE, str(program))
    first = envs.find_program({"program": "py-here"}, 0)
    assert first["version"] is None and first["identity"].startswith("file:3:"), "it is not started to be told apart"
    assert envs.find_program({"program": "py-here"}, 0)["identity"] == first["identity"], "the same file is the same program"
    program.write_bytes(b"another build")
    os.utime(program, ns=(1_800_000_000_000_000_000, 1_800_000_000_000_000_000))
    assert envs.find_program({"program": "py-here"}, 0)["identity"] not in (first["identity"], None), "a replaced program is another one"
    monkeypatch.setenv(VARIABLE, sys.executable)
    asked = envs.find_program(HERE, 0)
    assert asked["identity"] == asked["version"], "with a version asked, the version is what tells it apart"


def test_a_program_asked_for_its_version_sees_no_more_than_a_solver_does(monkeypatch):
    monkeypatch.setenv(VARIABLE, sys.executable)
    monkeypatch.setenv("LITE_STEP_TEST_TOKEN", "a-secret-of-the-caller")
    with pytest.raises(SimError) as said:
        envs.find_program({**HERE, "versionArgv": ["-c", "import os; print(os.environ.get('LITE_STEP_TEST_TOKEN', 'not passed on'))"]}, 0)
    assert "not passed on" in said.value.reason and "a-secret-of-the-caller" not in said.value.reason


def test_a_uv_solver_with_nothing_that_says_its_packages_is_refused(tmp_path):
    folder = tmp_path / "acme.bare"
    folder.mkdir()
    assert envs.env_key(folder) is None
    with pytest.raises(SimError) as bare:
        envs.ensure_env(folder, tmp_path / "envs", runner.ENV_PASSED)
    assert bare.value.path == "run.env" and "pyproject.toml" in bare.value.reason and "requirements.txt" in bare.value.reason
    record = _manifest(run={"env": "uv", "argv": ["python", "{solver}/solve.py"], "gpu": "none", "timeoutS": 60})
    assert "run.env" in envs.ready(record, folder)


def test_without_uv_a_person_is_told_where_to_get_it(tmp_path, monkeypatch):
    monkeypatch.delenv("LITE_STEP_UV", raising=False)
    monkeypatch.setattr(envs.shutil, "which", lambda _name: None)
    with pytest.raises(SimError) as none:
        envs.ensure_env(_uv_solver(tmp_path), tmp_path / "envs", runner.ENV_PASSED)
    assert none.value.path == "run.env" and envs.UV_GET in none.value.reason and "LITE_STEP_UV" in none.value.reason


@needs_uv
def test_a_solvers_environment_is_made_once_and_python_in_argv_is_its_own(tmp_path, monkeypatch):
    folder = _uv_solver(tmp_path)
    env = envs.ensure_env(folder, tmp_path / "envs", runner.ENV_PASSED)
    assert env.parent == tmp_path / "envs" and env.name == envs.env_key(folder)
    assert not list((tmp_path / "envs").glob(".making-*")), "nothing half-made is left"
    assert not (folder / ".venv").exists() and sorted(p.name for p in folder.iterdir()) == ["requirements.txt"], "the solver's folder is left as it was"

    allowed = {k: v for k, v in os.environ.items() if k.upper() in runner.ENV_PASSED}
    argv, environ = envs.in_env(env, ["python", "-c", "import sys; print(sys.prefix)"], allowed)
    said = subprocess.run(argv, env=environ, capture_output=True, text=True, timeout=60)
    assert said.returncode == 0 and Path(said.stdout.strip()).resolve() == env.resolve(), said.stdout + said.stderr
    assert environ["VIRTUAL_ENV"] == str(env) and environ[next(k for k in environ if k.upper() == "PATH")].startswith(str(envs.scripts_dir(env)))
    assert envs.in_env(env, ["node", "solve.js"], allowed)[0] == ["node", "solve.js"], "only python is the environment's own"

    def never(*_a, **_k):
        raise AssertionError("uv was started again for an environment that is already there")

    monkeypatch.setattr(envs, "_uv", never)
    assert envs.ensure_env(folder, tmp_path / "envs", runner.ENV_PASSED) == env
    (folder / "requirements.txt").write_text("# something else\n", encoding="utf-8")
    assert envs.env_key(folder) != env.name, "other packages are another environment"


@needs_uv
def test_an_environment_is_made_where_it_stays_also_from_a_relative_folder_and_after_a_killed_run(tmp_path, monkeypatch):
    folder = _uv_solver(tmp_path)
    monkeypatch.chdir(tmp_path)
    key = envs.env_key(folder)
    # A run that was killed long ago left its mark and half an environment.
    (tmp_path / "envs" / f".making-{key}").mkdir(parents=True)
    long_ago = time.time() - envs.INSTALL_TIMEOUT_S - 600
    os.utime(tmp_path / "envs" / f".making-{key}", (long_ago, long_ago))
    (tmp_path / "envs" / key).mkdir()
    (tmp_path / "envs" / key / "leftover.txt").write_text("half-made", encoding="utf-8")
    env = envs.ensure_env(folder, Path("envs"), runner.ENV_PASSED)
    assert env == (tmp_path / "envs" / key).resolve(), "a relative folder is this process's, not uv's"
    assert not (env / "leftover.txt").exists() and (env / ".ready").is_file() and not list((tmp_path / "envs").glob(".making-*"))
    # Its Python says where it lives: the place it was made in, which is the place it is kept in.
    said = subprocess.run([str(envs.python_of(env)), "-c", "import sys; print(sys.prefix)"], capture_output=True, text=True, timeout=60)
    assert said.returncode == 0 and Path(said.stdout.strip()).resolve() == env, said.stdout + said.stderr
    cfg = (env / "pyvenv.cfg").read_text(encoding="utf-8")
    assert ".making-" not in cfg, "nothing in it names a folder that is gone"


def test_a_run_waits_for_the_one_that_is_making_the_environment(tmp_path, monkeypatch):
    folder = _uv_solver(tmp_path)
    key = envs.env_key(folder)
    monkeypatch.setattr(envs, "find_uv", lambda: Path("uv"))
    (tmp_path / "envs" / f".making-{key}").mkdir(parents=True)
    env = tmp_path / "envs" / key

    def other_run_finishes(_seconds):
        envs.python_of(env).parent.mkdir(parents=True, exist_ok=True)
        envs.python_of(env).write_bytes(b"")
        (env / ".ready").write_text(key, encoding="utf-8")

    monkeypatch.setattr(envs.time, "sleep", other_run_finishes)
    monkeypatch.setattr(envs, "_uv", lambda *_a, **_k: pytest.fail("a second install was started beside the first"))
    assert envs.ensure_env(folder, tmp_path / "envs", runner.ENV_PASSED) == env.resolve()
    assert (tmp_path / "envs" / f".making-{key}").is_dir(), "the other run's mark is its own to take away"


@needs_uv
def test_packages_that_cannot_be_installed_are_refused_with_what_uv_said(tmp_path):
    folder = _uv_solver(tmp_path, "this-package-does-not-exist-anywhere @ file:///nowhere/at/all.whl\n")
    with pytest.raises(SimError) as failed:
        envs.ensure_env(folder, tmp_path / "envs", runner.ENV_PASSED)
    assert failed.value.path == "run.env" and "uv pip install failed" in failed.value.reason
    assert not (tmp_path / "envs" / envs.env_key(folder)).exists() and not list((tmp_path / "envs").glob(".making-*")), \
        "a failed install leaves no environment to be taken for a good one"


@needs_uv
@pytest.mark.skipif(not os.environ.get("LITE_STEP_TEST_NETWORK"), reason="installs NumPy from the package index (set LITE_STEP_TEST_NETWORK=1)")
def test_a_uv_solver_runs_with_the_packages_it_names(project, tmp_path):
    def packaged(record, folder):
        record["run"] = {**record["run"], "env": "uv", "argv": ["python", "{solver}/solve.py"]}
        (folder / "requirements.txt").write_text("numpy\n", encoding="utf-8")

    own_solver(project, packaged)
    s = runner.run_scenario(scenario(tmp_path, "radiator", WARM, solver="acme.warm-air"), ifc=project / "model" / "output.ifc", project=project)
    assert s["solver"] == "acme.warm-air 0.1.0" and s["frames"] == 4
    made = list((tmp_path / "runs" / "envs").iterdir())
    assert len(made) == 1 and (made[0] / ".ready").is_file()


# --- adapters: an outside solver on the same scenario

def test_an_adapter_is_added_to_a_project_as_its_own_solver_once(tmp_path, capsys):
    project_dir = tmp_path / "house"
    (project_dir / "model").mkdir(parents=True)
    assert [a.id for a in runner.adapters()] == ["calculix.frame", "energyplus.heat-year", "fds.fire", "openfoam.air", "opensees.frame", "pynite.frame"]
    assert cli.main(["solvers", "--project", str(project_dir)]) == 0
    assert "can be added (lite-step sim add pynite.frame)" in capsys.readouterr().out
    assert cli.main(["add", "pynite.frame", "--project", str(project_dir)]) == 0
    folder = project_dir / "simulations" / "solvers" / "pynite.frame"
    assert sorted(p.name for p in folder.iterdir()) == ["requirements.txt", "solve.py", "solver.json"]
    found, refused = runner.solvers(project_dir)
    assert "pynite.frame" in [s.id for s in found] and refused == []
    assert cli.main(["solvers", "--project", str(project_dir)]) == 0
    assert "lite-step sim add pynite.frame" not in capsys.readouterr().out, "what the project has is not offered again"
    (folder / "solve.py").write_text("# changed by the person\n", encoding="utf-8")
    assert cli.main(["add", "pynite.frame", "--project", str(project_dir)]) == 1
    assert (folder / "solve.py").read_text(encoding="utf-8") == "# changed by the person\n", "what is theirs is left as it is"
    with pytest.raises(SimError, match="no adapter 'calculix.solid'"):
        runner.add_adapter("calculix.solid", project_dir)


def test_an_adapter_is_not_added_beside_a_solver_that_holds_its_id(tmp_path):
    """A solver is known by the id it states. Added beside one that states the same, the copy would be refused at the next look."""
    project_dir = tmp_path / "house"
    theirs = project_dir / "simulations" / "solvers" / "acme.frame"
    shutil.copytree(REPO / "tools" / "sim" / "adapters" / "pynite.frame", theirs)
    assert [s.id for s in runner.solvers(project_dir)[0] if s.record["source"] == "project"] == ["pynite.frame"]
    with pytest.raises(SimError, match="already has a solver that calls itself 'pynite.frame'"):
        runner.add_adapter("pynite.frame", project_dir)
    assert not (project_dir / "simulations" / "solvers" / "pynite.frame").exists(), "nothing was copied"
    found, refused = runner.solvers(project_dir)
    assert refused == [] and [s.folder.name for s in found if s.id == "pynite.frame"] == ["acme.frame"], "and the project's solvers are as they were"


def test_the_pynite_adapter_takes_the_scenarios_of_the_built_in_frame_solver():
    ours = json.loads((REPO / "tools" / "sim" / "solvers" / "ginnung.frame" / "solver.json").read_text(encoding="utf-8"))
    theirs = check_solver(json.loads((REPO / "tools" / "sim" / "adapters" / "pynite.frame" / "solver.json").read_text(encoding="utf-8")))
    assert theirs["inputs"] == ours["inputs"], "one scenario file serves both: no field renamed or re-typed"
    assert theirs["outputs"] == ours["outputs"] and theirs["needs"] == ours["needs"]
    assert theirs["run"]["env"] == "uv" and theirs["source"] == "project" and theirs["level"] == "experimental"
    assert "PyNite" in theirs["method"]["summary"]


def _all_frames(summary: dict, item: str) -> np.ndarray:
    folder = Path(summary["folder"]) / item
    return np.stack([read_npy(f) for f in sorted(folder.glob("*.npy"))])


@needs_uv
@pytest.mark.skipif(not os.environ.get("LITE_STEP_TEST_NETWORK"), reason="installs PyNite from the package index (set LITE_STEP_TEST_NETWORK=1)")
def test_pynite_and_the_built_in_solver_agree_on_a_portal_frame(tmp_path):
    """Two programs that share no code, on the same frame and the same loads."""
    portal = _frame_project(tmp_path / "portal", portal=True)
    runner.add_adapter("pynite.frame", portal)
    inputs = {"cases": [{"id": "own", "title": "Own weight", "self_weight": True},
                        {"id": "snow", "title": "Snow", "line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]},
                        {"id": "wind", "title": "Wind", "line_loads": [{"member": "column:west", "n_per_m": 900, "direction": [1, 0.2, 0]}],
                         "point_loads": [{"member": "beam:lintel", "at_m": [1.3, 0.0, 3.3], "n": 2500},
                                         {"member": "column:east", "at_m": [4.0, 0.0, 1.7], "n": 800, "direction": [0, 1, 0]}]}],
              "combinations": [{"id": "uls", "title": "1.35 own + 1.5 snow", "factors": [{"case": "own", "factor": 1.35}, {"case": "snow", "factor": 1.5}]}]}
    ours = run_frame(portal, tmp_path, "cases", inputs)
    theirs = runner.run_scenario(scenario(tmp_path, "cases", inputs, solver="pynite.frame"), ifc=portal / "model" / "output.ifc", project=portal)
    assert theirs["solver"] == "pynite.frame 0.4.0" and theirs["frames"] == ours["frames"] == 44 and theirs["items"] == ours["items"]
    for item in ("bend", "reactions", "forces/n", "forces/vy", "forces/vz", "forces/my", "forces/mz"):
        a, b = _all_frames(ours, item), _all_frames(theirs, item)
        assert a.shape == b.shape, item
        assert np.abs(a - b).max() <= 1e-5 * np.abs(a).max() + 1e-9, f"{item}: {np.abs(a - b).max()} of {np.abs(a).max()}"
    assert np.abs(_all_frames(ours, "bend")[..., :3]).max() > 1e-4, "and the frame does move"
    ours_events = [e["text"] for e in ours["events"] if e["kind"] in ("deflection", "reaction", "assumed")]
    assert [e["text"] for e in theirs["events"] if e["kind"] in ("deflection", "reaction", "assumed")] == ours_events
    assert "Wind: the supports hold 3.0 kN sideways" in ours_events and any("17 stations" in text for text in ours_events)


#: A beam balanced on one column, and a second beam on two columns of its own that crosses the first
#: at the very point where the column meets it. Nothing joins the second beam to that point.
#: (Neither beam is cut at its middle by the other: a member's section is measured there.)
CROSSING = 'column("mid", 0, 0), column("north", 0, 2500), column("south", 0, -1500), beam("balanced", (-1500, -100), (2500, 100)), beam("across", (-100, -1600), (100, 2600))'
#: A beam that ends over the middle of each column: its ends rest on the columns' tops, 150 mm under its axis.
ON_TOP = 'column("west", 0, 0), column("east", 4000, 0), beam("lintel", (0, -100), (4000, 100))'
#: The portal frame with its beam lying 40 mm to one side of the columns under it.
OFF_AXIS = 'column("west", 0, 0), column("east", 4000, 0), beam("lintel", (-100, -60), (4100, 140))'


def _built(root: Path, parts: str) -> Path:
    frame_of(root, parts)
    runner.add_adapter("pynite.frame", root)
    return root


def _both(project_dir: Path, tmp_path: Path, inputs: dict) -> tuple[dict, dict, dict]:
    ours = run_frame(project_dir, tmp_path, "both", inputs)
    theirs = runner.run_scenario(scenario(tmp_path, "both", inputs, solver="pynite.frame"), ifc=project_dir / "model" / "output.ifc", project=project_dir)
    frame = json.loads((Path(theirs["folder"]).parent / "in" / "model" / "frame.json").read_text(encoding="utf-8"))
    return ours, theirs, frame


@needs_uv
@pytest.mark.skipif(not os.environ.get("LITE_STEP_TEST_NETWORK"), reason="installs PyNite from the package index (set LITE_STEP_TEST_NETWORK=1)")
def test_pynite_joins_only_what_the_frame_joins(tmp_path):
    """Two beams cross where a column carries one of them. PyNite, left to itself, joins every member
    to a node on its line; the frame joins the column to one beam, and both solvers must read it so."""
    ours, theirs, frame = _both(_built(tmp_path / "crossing", CROSSING), tmp_path,
                                {"line_loads": [{"member": "beam:balanced", "n_per_m": 5000}]})
    by_ref = {m["ref"]: m for m in frame["members"]}
    nodes = np.array(frame["nodes"])
    top = by_ref["column:mid"]["nodes"][-1]
    across = by_ref["beam:across"]
    assert top in by_ref["beam:balanced"]["nodes"] and top not in across["nodes"], "the frame joins the column to the beam it carries only"
    a, b = nodes[across["nodes"][0]], nodes[across["nodes"][-1]]
    t = float((nodes[top] - a) @ (b - a) / ((b - a) @ (b - a)))
    assert 0.1 < t < 0.9 and np.linalg.norm(a + t * (b - a) - nodes[top]) < 1e-9, "though that joint lies on the other beam's line: this test can fail"
    for item in ("bend", "reactions", "forces/vz", "forces/my"):
        x, y = _all_frames(ours, item), _all_frames(theirs, item)
        assert np.abs(x - y).max() <= 1e-5 * np.abs(x).max() + 1e-9, f"{item}: {np.abs(x - y).max()} of {np.abs(x).max()}"
    said = {e["ref"]: e["text"] for e in theirs["events"] if e["kind"] == "reaction" and "ref" in e}
    assert said == {e["ref"]: e["text"] for e in ours["events"] if e["kind"] == "reaction" and "ref" in e}
    assert "column:mid carries 2" in said["column:mid"], f"the loaded beam stands on its own column alone ({said['column:mid']})"


@needs_uv
@pytest.mark.skipif(not os.environ.get("LITE_STEP_TEST_NETWORK"), reason="installs PyNite from the package index (set LITE_STEP_TEST_NETWORK=1)")
def test_pynite_and_the_built_in_solver_agree_where_joints_lie_off_a_members_axis(tmp_path):
    """A beam lying to one side of its columns, and a beam whose end rests on a column's top: in both
    a joint lies off a member's axis. Each solver keeps the member on its axis and ties the joint to
    it by a rigid arm, so they agree, and the load's offset bends the columns sideways in both."""
    ours, theirs, frame = _both(_built(tmp_path / "off-axis", OFF_AXIS), tmp_path,
                                {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]})
    west = next(m for m in frame["members"] if m["ref"] == "column:west")
    top = np.array(frame["nodes"])[west["nodes"][-1]]
    assert abs(top[1] - 0.04) < 1e-6 and west["axis"][1][1] == 0.0, "the column's top joint lies 40 mm beside its axis"
    for item in ("bend", "reactions", "forces/n", "forces/vy", "forces/vz", "forces/my", "forces/mz"):
        x, y = _all_frames(ours, item), _all_frames(theirs, item)
        assert np.abs(x - y).max() <= 2e-5 * np.abs(x).max() + 1e-9, f"{item}: {np.abs(x - y).max()} of {np.abs(x).max()}"
    aside = float(np.abs(_all_frames(ours, "bend")[-1][..., 1]).max())
    assert aside > 1e-4, f"the columns bend sideways under a load beside their axis ({aside * 1000:.2f} mm)"
    assert not any("leans" in e["text"] for e in theirs["events"]), "no member is analysed on a leaning line any more"

    ours, theirs, frame = _both(_built(tmp_path / "on-top", ON_TOP), tmp_path,
                                {"line_loads": [{"member": "beam:lintel", "n_per_m": 4000}]})
    lintel = next(m for m in frame["members"] if m["ref"] == "beam:lintel")
    end = np.array(frame["nodes"])[lintel["nodes"][0]]
    assert end[2] == pytest.approx(3.0) and lintel["axis"][0][2] == pytest.approx(3.15), "the beam's end joint lies 150 mm under its axis"
    for item in ("bend", "reactions", "forces/vz", "forces/my"):
        x, y = _all_frames(ours, item), _all_frames(theirs, item)
        assert np.abs(x - y).max() <= 2e-5 * np.abs(x).max() + 1e-9, f"{item}: {np.abs(x - y).max()} of {np.abs(x).max()}"


@needs_uv
@pytest.mark.skipif(not os.environ.get("LITE_STEP_TEST_NETWORK"), reason="installs PyNite from the package index (set LITE_STEP_TEST_NETWORK=1)")
def test_pynite_and_the_built_in_solver_agree_on_moments_varying_loads_and_a_tapered_lintel(tmp_path):
    """A portal whose lintel narrows from 300 to 100 mm, under its own weight, a drift of snow growing along
    part of the lintel, wind growing up a column, and moments at a point on the lintel and on a column.
    PyNite takes each length of the lintel as a member of its own section, each load as its own linearly
    varying member load and each moment as a moment on a node: the two agree to 1 part in 100,000."""
    from lite_step.tests.test_tools_sim import TAPERED_PORTAL
    inputs = {"cases": [{"id": "own", "title": "Own weight", "self_weight": True},
                        {"id": "drift", "title": "Drift", "line_loads": [
                            {"member": "beam:haunch", "n_per_m": 500, "n_per_m_to": 3000, "from_m": [1.3, 0.0, 3.15], "to_m": [4.1, 0.0, 3.15]}]},
                        {"id": "wind", "title": "Wind", "line_loads": [
                            {"member": "column:west", "n_per_m": 200, "n_per_m_to": 900, "direction": [1, 0, 0]}],
                         "point_moments": [{"member": "beam:haunch", "at_m": [2.6, 0.0, 3.15], "nm": 1500, "about": [0, 1, 0]},
                                           {"member": "column:east", "at_m": [4.0, 0.0, 1.0], "nm": 800, "about": [1, 0, 0.5]}]}],
              "combinations": [{"id": "uls", "title": "1.35 own + 1.5 drift", "factors": [{"case": "own", "factor": 1.35}, {"case": "drift", "factor": 1.5}]}]}
    ours, theirs, frame = _both(_built(tmp_path / "tapered", TAPERED_PORTAL), tmp_path, inputs)
    assert theirs["solver"] == "pynite.frame 0.4.0" and ours["solver"] == "ginnung.frame 0.6.0"
    assert len(next(m for m in frame["members"] if m["ref"] == "beam:haunch")["sections"]) == 8, "the lintel is measured length by length"
    for item in ("bend", "reactions", "forces/n", "forces/vy", "forces/vz", "forces/my", "forces/mz"):
        x, y = _all_frames(ours, item), _all_frames(theirs, item)
        assert x.shape == y.shape, item
        assert np.abs(x - y).max() <= 1e-5 * np.abs(x).max() + 1e-9, f"{item}: {np.abs(x - y).max()} of {np.abs(x).max()}"
    ours_events = [e["text"] for e in ours["events"] if e["kind"] in ("deflection", "reaction", "assumed")]
    assert [e["text"] for e in theirs["events"] if e["kind"] in ("deflection", "reaction", "assumed")] == ours_events
    assert any("point moment between two" in text for text in ours_events) and any("8 lengths" in text for text in ours_events)
