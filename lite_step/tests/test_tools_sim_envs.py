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

import pytest

from lite_step.tests.test_tools_sim import REPO, WARM, own_solver, project, runs, scenario  # noqa: F401  (fixtures)
from tools.sim import cli, envs, runner  # noqa: E402
from tools.sim.records import SimError, check_solver, version_fits  # noqa: E402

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
