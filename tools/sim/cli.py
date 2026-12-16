"""``lite-step sim``: run a simulation on a model, check the result, keep it in the project.

    lite-step sim solvers [--project DIR]
    lite-step sim run SCENARIO.json [--ifc output.ifc] [--project DIR] [--keep [--name NAME]] [--fresh] [--out RUN_DIR]
                      [--builtin-only] [--runs DIR]
    lite-step sim check RESULT_DIR
    lite-step sim keep RUN_DIR --project DIR [--name NAME]
    lite-step sim ask RUN --value ID --at element:REF [--room REF] [--depth-mm MM] [--time S|YYYY-MM-DDTHH:MM] [--project DIR] [--runs DIR]
    lite-step sim export --ifc output.ifc --out DIR [--needs spaces openings walkable voxels materials] [--cell 0.25] [--floor Z] [--owners]

A scenario is ``model/simulations/<name>.json``; a kept result is ``model/simulations/results/<name>/``,
which the Ginnung native app lists and plays when the project is opened. In a ``project/`` repository
(layout 2) both are under ``project/simulations/`` and the model is ``project/models/main/output.ifc``. Contract: ``sim-solver``.
Every command takes ``--json`` for one JSON object on stdout. Exit codes: 0 done, 1 refused or
failed (stderr says where and why), 2 usage.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from tools.sim import envs  # noqa: E402
from tools.sim import model as sim_model  # noqa: E402
from tools.sim import runner  # noqa: E402
from tools.sim.records import SimError, check_result  # noqa: E402


def _project(given: str | None, near: Path) -> Path | None:
    return Path(given).resolve() if given else runner.find_project(near)


def _ifc(given: str | None, project: Path | None, scenario: Path | None = None) -> Path:
    if given:
        return Path(given).resolve()
    # Beside the simulations/ folder the scenario is in: a clone's model/, or a workspace that is model/ itself.
    if scenario is not None and scenario.parent.name == "simulations" and (scenario.parent.parent / "output.ifc").is_file():
        return scenario.parent.parent / "output.ifc"
    for rel in ("model/output.ifc", "project/models/main/output.ifc"):
        if project is not None and (project / rel).is_file():
            return project / rel
    raise SimError("--ifc", "name the compiled model (--ifc output.ifc): no output.ifc beside the scenario's simulations/ "
                   "folder and no model/output.ifc or project/models/main/output.ifc in the project. Compile first: "
                   "lite-step model/output.py (or project/models/main/output.py)")


def _print_summary(s: dict) -> None:
    print(f"{s['title']}: {s['solver']} [{s['level']}]{' (cached)' if s['cached'] else ''}")
    print(f"  method: {s['method']}")
    print(f"  {s['people']} people, {s['simulatedS']:g} s simulated in {s['frames']} frames, {s['wallS']:g} s to compute")
    for event in s["events"]:
        print(f"  {event['t']:7.1f} s  {event['text']}")
    if s["unresolvedRefs"]:
        print(f"  not in this model: {', '.join(s['unresolvedRefs'])}")
    print(f"  result: {s['folder']}")
    if "kept" in s:
        print(f"  kept:   {s['kept']}")


def _cmd_solvers(a: argparse.Namespace) -> int:
    project = _project(a.project, Path.cwd())
    found, refused = runner.solvers(project)
    if a.json:
        print(json.dumps({"solvers": [{"id": s.id, "version": s.record["version"], "title": s.record["title"],
                                       "source": s.record["source"], "level": s.level, "sha256": s.sha256,
                                       "method": s.record["method"], "folder": str(s.folder),
                                       "requires": s.record.get("requires", []), "env": s.record["run"]["env"],
                                       "cannotRun": envs.ready(s.record, s.folder)} for s in found],
                          "adapters": [{"id": s.id, "title": s.record["title"], "added": any(f.id == s.id for f in found)}
                                       for s in runner.adapters()],
                          "refused": refused}, indent=2))
    else:
        for s in found:
            print(f"{s.id} {s.record['version']} [{s.level}] ({s.record['source']}): {s.record['method']['summary']}")
            print(f"  valid for: {s.record['method']['validFor']}")
            missing = envs.ready(s.record, s.folder)
            if missing:
                print(f"  cannot run here: {missing}")
        for r in refused:
            print(f"refused {r['file']} at {r['at']}: {r['reason']}", file=sys.stderr)
        have = {s.id for s in found}
        for s in runner.adapters():
            if s.id not in have:
                print(f"can be added (lite-step sim add {s.id}): {s.record['title']}")
    return 0


def _cmd_add(a: argparse.Namespace) -> int:
    project = _project(a.project, Path.cwd())
    folder = runner.add_adapter(a.adapter, project)
    solver = next(s for s in runner.adapters() if s.id == a.adapter)
    missing = envs.ready(solver.record, folder)
    if a.json:
        print(json.dumps({"added": solver.id, "folder": str(folder), "cannotRun": missing}))
    else:
        print(f"added {solver.id} to {folder}: {solver.record['method']['summary']}")
        print(f"  cannot run here yet: {missing}" if missing else "  its packages are installed the first time it runs")
    return 0


def _cmd_new(a: argparse.Namespace) -> int:
    project = _project(a.project, Path.cwd())
    folder = runner.new_solver(project, a.lang, a.id)
    solver = next(s for s in runner.solvers(project)[0] if s.id == a.id)
    missing = envs.ready(solver.record, folder)
    if a.json:
        print(json.dumps({"made": solver.id, "folder": str(folder), "cannotRun": missing}))
    else:
        print(f"made {solver.id} in {folder}: a {a.lang} starter; name it in a scenario's \"solver\" and run it")
        print(f"  cannot run here yet: {missing}" if missing else
              ("  it is built the first time it runs" if solver.record["run"]["env"] in envs.BUILD_TOOLS
               else "  its packages are installed the first time it runs"))
    return 0


def _cmd_run(a: argparse.Namespace) -> int:
    scenario = Path(a.scenario).resolve()
    project = _project(a.project, scenario.parent)
    if a.runs:
        os.environ["LITE_STEP_SIM_RUNS"] = str(Path(a.runs).resolve())
    s = runner.run_scenario(scenario, ifc=_ifc(a.ifc, project, scenario), project=project,
                            run_dir=Path(a.out).resolve() if a.out else None, fresh=a.fresh,
                            keep_result=a.keep, keep_as=a.name, builtin_only=a.builtin_only)
    print(json.dumps(s, indent=2)) if a.json else _print_summary(s)
    return 0


def _cmd_check(a: argparse.Namespace) -> int:
    folder = Path(a.result).resolve()
    if (folder / "out" / "result.json").is_file():
        folder = folder / "out"
    refs = sim_model.load(Path(a.ifc).resolve()).refs if a.ifc else None
    s = runner.summary(check_result(folder, known_refs=refs), folder)
    print(json.dumps(s, indent=2)) if a.json else _print_summary(s)
    return 0


def _cmd_keep(a: argparse.Namespace) -> int:
    if a.into:
        into = Path(a.into).resolve()
    else:
        into = runner.results_dir(None, _project(a.project, Path(a.run).resolve()))
    target = runner.keep(Path(a.run).resolve(), into, a.name)
    print(json.dumps({"kept": str(target)}) if a.json else f"kept: {target}")
    return 0


def _seconds(given: str, folder: Path) -> float:
    """``--time``: seconds of the run, or a date where the result has ``time.calendar``."""
    try:
        return float(given)
    except ValueError:
        pass
    from datetime import datetime    # noqa: PLC0415
    record = json.loads((folder / "out" / "result.json").read_text(encoding="utf-8"))
    start = (record["time"].get("calendar") or {}).get("start")
    if start is None:
        raise SimError("question.t", f"'{given}' is a date, and this run has no calendar: give seconds")
    try:
        return (datetime.strptime(given, "%Y-%m-%dT%H:%M") - datetime.strptime(start, "%Y-%m-%dT%H:%M")).total_seconds()
    except ValueError:
        raise SimError("question.t", f"'{given}' is neither seconds nor YYYY-MM-DDTHH:MM") from None


def _cmd_ask(a: argparse.Namespace) -> int:
    if a.runs:
        os.environ["LITE_STEP_SIM_RUNS"] = str(Path(a.runs).resolve())
    kind, _, ref = a.at.partition(":")
    if kind != "element" or not ref:
        raise SimError("question.at", "--at is element:<ref or GlobalId> (a ref may hold ':' itself: element:wall:north)")
    at: dict = {"element": ref}
    if a.room:
        at["room"] = a.room
    if a.depth_mm is not None:
        at["depthMm"] = a.depth_mm
    question: dict = {"ask": "1.0", "value": a.value, "at": at}
    if a.time is not None:
        question["t"] = _seconds(a.time, runner.find_run(a.run))
    project = Path(a.project).resolve() if a.project else None
    answer = runner.ask(a.run, question, project=project)
    if a.json:
        print(json.dumps(answer, indent=2, ensure_ascii=False))
    elif answer["value"] is None:
        print(f"no value: {answer['why']}  ({answer['solver']} {answer['version']}: {answer['method']})\n  {answer['where']}")
    else:
        print(f"{answer['value']:g} {answer['unit']}  ({answer['solver']} {answer['version']}: {answer['method']})\n  {answer['where']}")
    return 0


def _cmd_export(a: argparse.Namespace) -> int:
    model = sim_model.load(Path(a.ifc).resolve())
    needs = [{"export": n, **({"cellM": a.cell} if n in ("walkable", "voxels") and a.cell else {}),
              **({"owners": True} if n == "voxels" and a.owners else {})} for n in a.needs]
    floor = a.floor if a.floor is not None else None
    written = sim_model.write_exports(model, needs, Path(a.out).resolve(), floor_m=floor)
    print(json.dumps({"written": written, "folder": str(Path(a.out).resolve())}) if a.json
          else f"wrote {', '.join(written)} to {Path(a.out).resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lite-step sim", description="Run, check and keep simulations (contract sim-solver).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="one JSON object on stdout")

    p = sub.add_parser("solvers", parents=[common], help="the solvers this project can run")
    p.add_argument("--project")
    p.set_defaults(fn=_cmd_solvers)

    p = sub.add_parser("add", parents=[common], help="add an adapter for an outside solver to the project, as its own solver")
    p.add_argument("adapter", help="the adapter's id (lite-step sim solvers lists them)")
    p.add_argument("--project")
    p.set_defaults(fn=_cmd_add)

    p = sub.add_parser("new", parents=[common], help="make a solver of the project's own from a starter (python, rust, csharp)")
    p.add_argument("--lang", required=True, choices=list(runner.STARTERS))
    p.add_argument("--id", default="project.air-day", help="the solver's id, as a scenario names it (default: project.air-day)")
    p.add_argument("--project")
    p.set_defaults(fn=_cmd_new)

    p = sub.add_parser("run", parents=[common], help="run a scenario and check the result")
    p.add_argument("scenario", help="a scenario file (model/ or project/simulations/<name>.json)")
    p.add_argument("--ifc", help="the compiled model (default: <project>/model/output.ifc, or project/models/main/output.ifc)")
    p.add_argument("--project", help="the project folder (default: found from the scenario's folder)")
    p.add_argument("--out", help="the run folder (default: one per run under the user's cache)")
    p.add_argument("--fresh", action="store_true", help="run again even when this exact run was made before")
    p.add_argument("--keep", action="store_true", help="copy the result into results/<name>/ beside the scenario")
    p.add_argument("--builtin-only", action="store_true", help="run only solvers that ship with this runner, never a project's own")
    p.add_argument("--runs", help="where run folders and the read model are kept (default: the user's cache)")
    p.add_argument("--name", help="the kept result's name (default: the scenario's)")
    p.set_defaults(fn=_cmd_run)

    p = sub.add_parser("check", parents=[common], help="check a result folder against the contract")
    p.add_argument("result")
    p.add_argument("--ifc", help="also list the result's refs this model lacks")
    p.set_defaults(fn=_cmd_check)

    p = sub.add_parser("keep", parents=[common], help="copy a run's result into the project")
    p.add_argument("run")
    p.add_argument("--project", help="keep in this project's simulations/results/ (under model/ or project/)")
    p.add_argument("--into", help="keep in this folder instead")
    p.add_argument("--name")
    p.set_defaults(fn=_cmd_keep)

    p = sub.add_parser("ask", parents=[common], help="ask the solver that made a run for a value at a place (sim-solver 1.17)")
    p.add_argument("run", help="a run folder, a kept result's folder, or a run id")
    p.add_argument("--value", required=True, help="the value's id, as the solver's ask lists it (ginnung.heat-loss: t)")
    p.add_argument("--at", required=True, help="element:<ref or GlobalId>")
    p.add_argument("--room", help="the room whose side is meant, when the element bounds more than one")
    p.add_argument("--depth-mm", type=float, help="how far in from the room's side (default: the room's side itself)")
    p.add_argument("--time", help="seconds of the run, or YYYY-MM-DDTHH:MM on a run with a calendar (default: its start)")
    p.add_argument("--project", help="the project, for a solver of its own")
    p.add_argument("--runs", help="where run folders are kept (default: the user's cache)")
    p.set_defaults(fn=_cmd_ask)

    p = sub.add_parser("export", parents=[common], help="write the model inputs a solver reads (for solver authors)")
    p.add_argument("--ifc", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--needs", nargs="+", default=["spaces", "openings", "walkable"], choices=list(sim_model.BUILT_EXPORTS))
    p.add_argument("--cell", type=float, help="cell size in metres for walkable and voxels")
    p.add_argument("--floor", type=float, help="floor level in metres for walkable (default: the lowest storey)")
    p.add_argument("--owners", action="store_true", help="voxels: also say whose surface each cell is (voxel-owners.npy)")
    p.set_defaults(fn=_cmd_export)

    a = ap.parse_args(argv)
    try:
        return int(a.fn(a))
    except SimError as exc:
        if a.json:
            print(json.dumps({"error": {"at": exc.path, "reason": exc.reason}}))
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
