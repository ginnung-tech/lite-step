"""``lite-step sim new --lang python|rust|csharp`` (contract ``sim-solver`` 1.10): a starter solver in a
person's own language, and the runner building one (``run.env: "cargo"`` and ``"dotnet"``, ``{bin}`` and
``{dll}`` in ``run.argv``).

Each starter reads the run folder and writes a result the runner checks: a field on the rooms (with
its own ``.npy`` writer) and events. Built and run where its toolchain is; where it is not, the test
skips and says which tool is missing.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from lite_step.tests.test_tools_sim import runs, scenario, two_rooms  # noqa: F401  (fixtures)
from lite_step.tests.test_tools_sim_envs import needs_uv
from tools.sim import cli, envs, runner
from tools.sim.records import SimError, read_npy


def _missing(env_kind: str) -> str:
    try:
        envs.find_build_tool(env_kind)
    except SimError as exc:
        return f"{env_kind} is not here, so the {env_kind} starter is not built: {exc.reason}"
    return ""


needs_cargo = pytest.mark.skipif(bool(_missing("cargo")), reason=_missing("cargo") or "cargo found")
needs_dotnet = pytest.mark.skipif(bool(_missing("dotnet")), reason=_missing("dotnet") or "dotnet found")
crates = pytest.mark.skipif(not os.environ.get("LITE_STEP_TEST_NETWORK"),
                            reason="the Rust starter fetches serde_json from crates.io (set LITE_STEP_TEST_NETWORK=1)")


def _project(tmp_path: Path, two_rooms: Path) -> Path:
    """The two rooms' compiled model, in a project of this test's own (a starter is written into it)."""
    project = tmp_path / "project"
    shutil.copytree(two_rooms / "model", project / "model", ignore=shutil.ignore_patterns("simulations"))
    return project


def _run_starter(tmp_path: Path, two_rooms: Path, lang: str, capsys) -> tuple[dict, Path]:
    project = _project(tmp_path, two_rooms)
    solver_id = f"acme.{lang}-day"
    assert cli.main(["new", "--lang", lang, "--id", solver_id, "--project", str(project)]) == 0
    said = capsys.readouterr().out
    assert f"made {solver_id}" in said and "cannot run here yet" not in said, said
    s = runner.run_scenario(scenario(tmp_path, f"{lang}-day", {"inside_c": 21, "swing_c": 3}, solver=solver_id),
                            ifc=project / "model" / "output.ifc", project=project)
    return s, project / "simulations" / "solvers" / solver_id


def _is_the_starters_day(s: dict, lang: str) -> None:
    """Every room, hour by hour, at 21 + 3 sin(2 pi (h - 9) / 24) °C: the warmest at three in the afternoon."""
    folder = Path(s["folder"])
    rooms = json.loads((folder / "air" / "spaces.json").read_text(encoding="utf-8"))
    air = read_npy(folder / "air" / "frames.npy")
    assert air.dtype == np.dtype("<f4") and air.shape == (24, len(rooms)) and len(rooms) == 2, (air.dtype, air.shape)
    day = np.array([21 + 3 * math.sin(2 * math.pi * (h - 9) / 24) for h in range(24)], dtype=np.float32)
    assert np.array_equal(air, np.repeat(day[:, None], 2, axis=1)), f"the {lang} starter's day"
    assert int(np.argmax(air[:, 0])) == 15
    assert all(r["boxM"]["max"][2] > r["boxM"]["min"][2] for r in rooms), "each room's box from its outline, floor and height"
    assert s["frames"] == 24 and [i["id"] for i in s["items"]] == ["air", "events"] and s["unresolvedRefs"] == []
    assert any(e["kind"] == "assumed" and "starter" in e["text"] for e in s["events"])
    assert {e["t"] for e in s["events"] if e["kind"] == "room"} == {23 * 3600.0}, "an event's t is in seconds, at the last frame"


@needs_uv
def test_the_python_starter_runs_as_it_is_written(tmp_path, two_rooms, capsys):
    s, folder = _run_starter(tmp_path, two_rooms, "python", capsys)
    _is_the_starters_day(s, "python")
    record = json.loads((folder / "solver.json").read_text(encoding="utf-8"))
    assert record["run"] == {"env": "uv", "argv": ["python", "{solver}/solve.py"], "gpu": "none", "timeoutS": 600}


@needs_dotnet
def test_the_csharp_starter_is_built_once_and_runs(tmp_path, two_rooms, capsys, runs):
    s, folder = _run_starter(tmp_path, two_rooms, "csharp", capsys)
    _is_the_starters_day(s, "csharp")
    assert sorted(p.name for p in folder.iterdir()) == ["Program.cs", "StarterSolver.csproj", "solver.json"], \
        "built where builds are kept: nothing is written beside the sources (and the solver's hash stays its own)"
    (build,) = [p for p in (runs / "builds").iterdir() if not p.name.startswith(".")]
    assert (build / ".ready").is_file() and (build / "out" / "StarterSolver.dll").is_file()
    ready = (build / ".ready").stat().st_mtime_ns
    again = runner.run_scenario(scenario(tmp_path, "csharp-again", {"inside_c": 18}, solver="acme.csharp-day"),
                                ifc=tmp_path / "project" / "model" / "output.ifc", project=tmp_path / "project")
    assert float(read_npy(Path(again["folder"]) / "air" / "frames.npy").max()) == pytest.approx(20.0)
    assert (build / ".ready").stat().st_mtime_ns == ready and len(list((runs / "builds").iterdir())) == 1, "built once"


@crates
@needs_cargo
def test_the_rust_starter_is_built_once_and_runs(tmp_path, two_rooms, capsys, runs):
    s, folder = _run_starter(tmp_path, two_rooms, "rust", capsys)
    _is_the_starters_day(s, "rust")
    assert sorted(p.name for p in folder.rglob("*") if p.is_file()) == ["Cargo.lock", "Cargo.toml", "main.rs", "solver.json"]
    (build,) = [p for p in (runs / "builds").iterdir() if not p.name.startswith(".")]
    assert (build / "target" / "release" / ("starter-solver" + (".exe" if os.name == "nt" else ""))).is_file()


def test_a_starter_is_refused_by_name_where_it_cannot_be_made(tmp_path, capsys):
    project = tmp_path / "project"
    (project / "model").mkdir(parents=True)
    assert cli.main(["new", "--lang", "python", "--id", "Not An Id", "--project", str(project)]) == 1
    assert "--id" in capsys.readouterr().err
    assert cli.main(["new", "--lang", "python", "--project", str(project)]) == 0
    capsys.readouterr()
    assert cli.main(["new", "--lang", "rust", "--project", str(project)]) == 1, "project.air-day is there already"
    assert "already there" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["new", "--lang", "fortran", "--project", str(project)])
    capsys.readouterr()
    for lang in runner.STARTERS:
        record = runner.new_solver(project, lang, f"acme.{lang}")
        assert runner.solvers(project)[1] == [], "every starter's solver.json keeps the contract"
        assert (record / "solver.json").is_file()


def test_a_built_solver_without_its_tool_or_its_project_file_says_what_is_missing(tmp_path, monkeypatch):
    folder = tmp_path / "acme.bare"
    folder.mkdir()
    (folder / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    with pytest.raises(SimError) as bare:
        envs.ensure_build(folder, tmp_path / "builds", "cargo", runner.ENV_PASSED)
    assert bare.value.path == "run.env" and "Cargo.toml" in bare.value.reason
    (folder / "Cargo.toml").write_text('[package]\nname = "bare"\nversion = "0.1.0"\n', encoding="utf-8")
    monkeypatch.delenv("LITE_STEP_CARGO", raising=False)
    monkeypatch.setattr(envs.shutil, "which", lambda _name: None)
    with pytest.raises(SimError) as none:
        envs.ensure_build(folder, tmp_path / "builds", "cargo", runner.ENV_PASSED)
    assert "(get it at https://rustup.rs, or name it in LITE_STEP_CARGO)" in none.value.reason
    record = {"run": {"env": "dotnet", "argv": ["dotnet", "{dll}"], "gpu": "none", "timeoutS": 60}}
    assert "*.csproj" in envs.ready(record, folder)


def test_a_build_is_kept_by_its_sources_not_by_what_a_build_left_beside_them(tmp_path):
    folder = tmp_path / "acme.kept"
    (folder / "src").mkdir(parents=True)
    (folder / "Cargo.toml").write_text('[package]\nname = "kept"\nversion = "0.1.0"\n', encoding="utf-8")
    (folder / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
    key = envs.build_key(folder, "cargo")
    (folder / "target" / "release").mkdir(parents=True)
    (folder / "target" / "release" / "kept.exe").write_bytes(b"left by a build the person made here")
    assert envs.build_key(folder, "cargo") == key, "a person's own build output is not a source"
    (folder / "src" / "bin").mkdir()
    (folder / "src" / "bin" / "other.rs").write_text("fn main() {}\n", encoding="utf-8")
    assert envs.build_key(folder, "cargo") != key, "Cargo's src/bin/ holds sources: it is not dotnet's bin/"
    assert envs.build_key(folder, "cargo", "cargo 1.100.1") != envs.build_key(folder, "cargo", "cargo 1.101.0"), "another toolchain, another build"
    (folder / "src" / "main.rs").write_text("fn main() { println!(\"changed\"); }\n", encoding="utf-8")
    assert envs.build_key(folder, "cargo") != key, "a changed source is another build"
    assert envs.build_key(folder, "dotnet") != envs.build_key(folder, "cargo")


def test_a_built_program_is_named_only_where_the_solver_is_built(tmp_path, two_rooms):
    project = _project(tmp_path, two_rooms)
    folder = runner.new_solver(project, "python", "acme.named-bin")
    record = json.loads((folder / "solver.json").read_text(encoding="utf-8"))
    record["run"] = {"env": "none", "argv": ["{bin}"], "gpu": "none", "timeoutS": 60}
    (folder / "solver.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SimError) as said:
        runner.run_scenario(scenario(tmp_path, "named", {}, solver="acme.named-bin"), ifc=project / "model" / "output.ifc", project=project)
    assert said.value.path == "run.argv[0]" and "cargo and dotnet build one" in said.value.reason
