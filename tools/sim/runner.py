"""The runner of the ``sim-solver`` contract: scenario in, checked result out.

    solver.json + scenario  ->  <run>/in/  ->  the solver  ->  <run>/out/  ->  checked  ->  kept in the project

A built-in solver runs in this process; a project's or a user's solver is a program started in the
run folder, which is all it is given: no token, no path to the project. Either way the solver only
reads ``in/`` and writes ``out/``, and its result is checked before it is offered or kept.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from tools.sim import envs
from tools.sim import model as sim_model
from tools.sim.records import (LEVELS, SimError, canonical_sha256, check_answer, check_question, check_result,
                               check_scenario, check_solver, INPUT_FILES, file_inputs, with_defaults, write_json)

#: A file a scenario names (``x-file``) is at most this large.
MAX_INPUT_FILE_BYTES = 64_000_000

BUILTIN_DIR = Path(__file__).resolve().parent / "solvers"
#: solver folders we write for outside solvers; a person adds one to their project (``lite-step sim add``)
ADAPTER_DIR = Path(__file__).resolve().parent / "adapters"
#: Built-in solvers: the module whose ``solve(run_dir)`` is the solver, and the sources its hash covers.
BUILTINS = {"ginnung.egress": ("tools.sim.egress", ("egress.py",)),
            "ginnung.frame": ("tools.sim.frame", ("frame.py",)),
            "ginnung.leak": ("tools.sim.leak", ("leak.py",)),
            "ginnung.heat-loss": ("tools.sim.heat", ("heat.py", "cloud.py")),
            "ginnung.heat-year": ("tools.sim.heat_year", ("heat_year.py", "heat.py")),
            "ginnung.smoke": ("tools.sim.smoke", ("smoke.py", "cloud.py", "heat.py")),
            "ginnung.physics": ("tools.sim.physics", ("physics.py", "physics_kernels.py"))}
#: Levels above ``experimental`` are granted per solver hash, here. None yet.
GRANTED: dict[str, str] = {}
#: What a started solver inherits from this process's environment. Nothing else: no token reaches it.
ENV_PASSED = envs.ENV_PASSED
ZERO_COMMIT = "0" * 40
KEEP_WARN_BYTES = 50 * 1024 * 1024
#: An outside solver answers a question within this (sim-solver 1.17).
ASK_TIMEOUT_S = 60
#: The exit code of a solver that refuses a question (its reason on its last line of output).
ASK_REFUSED = 2


@dataclass
class Solver:
    record: dict
    folder: Path
    sha256: str

    @property
    def id(self) -> str:
        return self.record["id"]

    @property
    def level(self) -> str:
        """The level this solver runs at: what it claims, lowered to what its hash was granted."""
        granted = GRANTED.get(self.sha256, "experimental")
        return min(self.record["level"], granted, key=LEVELS.index)


def _hash_files(files: list[tuple[str, Path]]) -> str:
    h = hashlib.sha256()
    for name, path in sorted(files):
        h.update(name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def _load_solver(folder: Path) -> Solver:
    path = folder / "solver.json"
    try:
        record = check_solver(json.loads(path.read_text(encoding="utf-8")))
    except ValueError as exc:
        if isinstance(exc, SimError):
            raise SimError(f"{path}: {exc.path}", exc.reason) from exc
        raise SimError(str(path), f"is not JSON ({exc})") from exc
    files = [(p.relative_to(folder).as_posix(), p) for p in folder.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")]
    if record["id"] in BUILTINS and folder.parent == BUILTIN_DIR:
        files += [(f"module/{name}", Path(__file__).resolve().parent / name) for name in BUILTINS[record["id"]][1]]
    return Solver(record=record, folder=folder, sha256=_hash_files(files))


def adapters() -> list[Solver]:
    """The adapters this runner carries, each a solver folder that can be added to a project."""
    return [_load_solver(folder) for folder in sorted(ADAPTER_DIR.iterdir())
            if (folder / "solver.json").is_file()] if ADAPTER_DIR.is_dir() else []


def add_adapter(adapter_id: str, project: Optional[Path]) -> Path:
    """Copies an adapter into the project as its own solver, ``simulations/solvers/<id>/``.
    From then on it is the project's: the person may change it, and it runs where a project's solver may."""
    if project is None:
        raise SimError("--project", "name the project the solver is added to (--project): none was found from here")
    found = next((a for a in adapters() if a.id == adapter_id), None)
    if found is None:
        raise SimError("adapter", f"there is no adapter '{adapter_id}' (there are: {', '.join(a.id for a in adapters()) or 'none'})")
    target = Path(project) / "simulations" / "solvers" / found.id
    if target.exists():
        raise SimError("adapter", f"{target} is already there: the project has this solver, and it is left as it is")
    # A solver is known by the id it states, not by its folder: one of the project's may hold this id already.
    holder = next((s for s in solvers(project)[0] if s.id == found.id), None)
    if holder is not None:
        raise SimError("adapter", f"the project already has a solver that calls itself '{found.id}' ({holder.folder}): nothing was added")
    shutil.copytree(found.folder, target, ignore=shutil.ignore_patterns("__pycache__", ".*"))
    return target


#: The starters ``lite-step sim new`` copies: a solver in each language that reads the run folder and
#: writes a checked result, for a person to make their own (MIT, as this runner).
STARTER_DIR = Path(__file__).resolve().parent / "starters"
STARTERS = {"python": {"env": "uv", "argv": ["python", "{solver}/solve.py"]},
            "rust": {"env": "cargo", "argv": ["{bin}"]},
            "csharp": {"env": "dotnet", "argv": ["dotnet", "{dll}"]}}


def new_solver(project: Optional[Path], lang: str, solver_id: str) -> Path:
    """Writes a starter solver into the project, ``simulations/solvers/<id>/``: the starter's sources and
    a solver.json that names it. It runs as it is; a person replaces what it computes."""
    if project is None:
        raise SimError("--project", "name the project the solver is made in (--project): none was found from here")
    if lang not in STARTERS:
        raise SimError("--lang", f"there is no starter in '{lang}' (there are: {', '.join(STARTERS)})")
    if not re.fullmatch(r"[a-z0-9-]+\.[a-z0-9-]+", solver_id):     # as the contract checks a solver's id
        raise SimError("--id", "a solver id is two parts of lower-case letters, digits and hyphens joined by a dot (acme.air-day)")
    target = Path(project) / "simulations" / "solvers" / solver_id
    if target.exists():
        raise SimError("--id", f"{target} is already there: nothing was written")
    holder = next((s for s in solvers(project)[0] if s.id == solver_id), None)
    if holder is not None:
        raise SimError("--id", f"a solver calls itself '{solver_id}' already ({holder.folder}): nothing was written")
    record = {
        "simSolver": "1.0", "id": solver_id, "version": "0.1.0", "title": "A day of air in every room (starter)",
        "author": "this project", "licence": "MIT", "source": "project",
        "method": {"summary": f"A starter solver in {lang}: every room's air swings around a temperature over one day, an hour a frame",
                   "validFor": "Nothing yet: it shows what a solver reads and writes. Replace what it computes"},
        "level": "experimental", "needs": [{"export": "spaces"}],
        "inputs": {"type": "object", "additionalProperties": False, "required": [], "properties": {
            "inside_c": {"type": "number", "minimum": -50, "maximum": 50, "default": 20, "x-unit": "degC", "title": "The day swings around this temperature"},
            "swing_c": {"type": "number", "minimum": 0, "maximum": 20, "default": 2, "x-unit": "K", "title": "How far it swings each way"}}},
        "outputs": [{"id": "air", "kind": "field"}, {"id": "events", "kind": "events"}],
        "budget": None,
        "run": {**STARTERS[lang], "gpu": "none", "timeoutS": 600}}
    check_solver(record)
    shutil.copytree(STARTER_DIR / lang, target, ignore=shutil.ignore_patterns("__pycache__", ".*", "target", "bin", "obj"))
    (target / "solver.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


def solvers(project: Optional[Path] = None) -> tuple[list[Solver], list[dict]]:
    """The built-in solvers and the project's own. Returns ``(solvers, refused)``; a solver whose
    ``solver.json`` breaks the contract is in ``refused`` with its path and reason, never hidden."""
    found: list[Solver] = []
    refused: list[dict] = []
    roots = [(BUILTIN_DIR, "builtin")] + ([(Path(project) / "simulations" / "solvers", "project")] if project else [])
    for root, source in roots:
        if not root.is_dir():
            continue
        for folder in sorted(p for p in root.iterdir() if (p / "solver.json").is_file()):
            try:
                solver = _load_solver(folder)
                if (solver.record["source"] == "builtin") != (source == "builtin"):
                    raise SimError(f"{folder / 'solver.json'}: source", f"a solver in {root.name}/ of the {source} kind cannot say \"{solver.record['source']}\"")
                if any(s.id == solver.id for s in found):
                    raise SimError(f"{folder / 'solver.json'}: id", f"'{solver.id}' is already taken by another solver")
                found.append(solver)
            except SimError as exc:
                refused.append({"file": str(folder / "solver.json"), "at": exc.path, "reason": exc.reason})
    return found, refused


def find_project(start: Path) -> Optional[Path]:
    """The project ``start`` is in: the folder above ``model/simulations`` (layout 1) or ``project/simulations``
    (layout 2) when ``start`` is in there, else the folder holding ``ginnung.json`` (or ``.git``) at or above it."""
    here = Path(start).resolve()
    for folder in [here, *here.parents]:
        if folder.name == "simulations" and folder.parent.name in ("model", "project"):
            return folder.parent.parent
    for folder in [here, *here.parents]:
        if (folder / "ginnung.json").is_file() or (folder / ".git").exists():
            return folder
    return None


def _model_commit(project: Optional[Path]) -> str:
    if project is None:
        return ZERO_COMMIT
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(project), capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return ZERO_COMMIT
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and len(sha) == 40 else ZERO_COMMIT


def _restamp(folder: Path, head: str) -> None:
    """A kept run answers for the model as it is now: its inputs are the same bytes. So it names
    the commit it is asked at, and a reader does not take it for a result of an older model."""
    for path in (folder / "in" / "run.json", folder / "out" / "result.json"):
        text = path.read_text(encoding="utf-8")
        stamped = re.sub(r'("modelCommit"\s*:\s*")[0-9a-f]{40}(")', lambda m: m.group(1) + head + m.group(2), text, count=1)
        if stamped != text:
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(stamped, encoding="utf-8", newline="")
            tmp.replace(path)


def runs_dir() -> Path:
    base = os.environ.get("LITE_STEP_SIM_RUNS")
    if base:
        return Path(base)
    local = os.environ.get("LOCALAPPDATA")
    return (Path(local) if local else Path.home() / ".cache") / "lite-step" / "sim-runs"


@dataclass
class Run:
    folder: Path
    solver: Solver
    scenario: dict
    level: str
    refs: set[str]
    cached: bool = False
    wall_s: float = 0.0
    #: the outside programs the solver requires, as found here: ``{"program", "path", "version"}``
    programs: tuple = ()


def _copy_files(named: list[tuple[str, str, str]], beside: Path, into: Path) -> list[str]:
    """The files a scenario names (``x-file``), copied from beside the scenario into ``in/files/``."""
    copied = []
    for path, value, rel in named:
        source = beside / value
        if not source.is_file():
            raise SimError(path, f"no file {value} beside the scenario ({source})")
        # The name was checked as text; a link under inputs/ may still point elsewhere. What is copied
        # is the file the name resolves to, and it must lie under the scenario's own inputs/ folder.
        real, home = source.resolve(), (beside / INPUT_FILES).resolve()
        if not real.is_relative_to(home):
            raise SimError(path, f"{value} leads out of {INPUT_FILES}/ beside the scenario: a link to a file elsewhere is not followed")
        source = real
        if source.stat().st_size > MAX_INPUT_FILE_BYTES:
            raise SimError(path, f"{value} is {source.stat().st_size / 1e6:.0f} MB; a file a scenario names is at most "
                                 f"{MAX_INPUT_FILE_BYTES // 1_000_000} MB")
        (into / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, into / rel)
        copied.append(rel)
    return sorted(copied)


def prepare(scenario_path: Path, *, ifc: Path, project: Optional[Path] = None, run_dir: Optional[Path] = None,
            fresh: bool = False, builtin_only: bool = False) -> Run:
    """Validates the scenario, picks its solver and fills ``<run>/in``. With ``builtin_only`` a project's
    own solvers are not looked at: only what ships with this runner may run."""
    scenario_path = Path(scenario_path)
    try:
        doc = json.loads(scenario_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SimError(str(scenario_path), f"cannot be read ({exc})") from exc
    except ValueError as exc:
        raise SimError(str(scenario_path), f"is not JSON ({exc})") from exc
    check_scenario(doc)
    found, refused = solvers(None if builtin_only else project)
    solver = next((s for s in found if s.id == doc["solver"]), None)
    if solver is None:
        why = next((f"; {r['file']} was refused at {r['at']}: {r['reason']}" for r in refused), "")
        only = "; only built-in solvers run here" if builtin_only else ""
        raise SimError("solver", f"no solver '{doc['solver']}' (known: {', '.join(s.id for s in found) or 'none'}){why}{only}")
    check_scenario(doc, solver.record)
    inputs = with_defaults(solver.record["inputs"], doc["inputs"])
    budget = solver.record["budget"] or {}
    if "maxPeople" in budget and isinstance(inputs.get("occupants"), list):
        people = sum(int(o.get("count", 0)) for o in inputs["occupants"] if isinstance(o, dict))
        if people > budget["maxPeople"]:
            raise SimError("inputs.occupants", f"{people} people is over this solver's budget of {int(budget['maxPeople'])}")
    if "maxSimulatedS" in budget and isinstance(inputs.get("duration_s"), (int, float)) and inputs["duration_s"] > budget["maxSimulatedS"]:
        raise SimError("inputs.duration_s", f"{inputs['duration_s']} s is over this solver's budget of {budget['maxSimulatedS']} s")
    # What the solver needs from this computer, before anything is exported.
    programs = envs.find_programs(solver.record.get("requires", []))
    if solver.record["level"] != solver.level:
        print(f"warning: {solver.id} claims level '{solver.record['level']}'; it is not granted for this build, so it runs as '{solver.level}'",
              file=sys.stderr)

    model = sim_model.load(Path(ifc), cache_dir=runs_dir() / "models")
    if "maxMembers" in budget and len(model.structural) > budget["maxMembers"]:
        raise SimError("frame", f"{len(model.structural)} members is over this solver's budget of {int(budget['maxMembers'])}")
    floor = None
    several = any(n["export"] == "walkable" and n.get("floors") == "all" for n in solver.record["needs"]) \
        and len(sim_model.floor_levels(model)) > 1
    if not several and any(n["export"] == "walkable" for n in solver.record["needs"]):
        named = [o["space"] for o in inputs.get("occupants", []) if isinstance(o, dict) and isinstance(o.get("space"), str)] \
            if isinstance(inputs.get("occupants"), list) else []
        floor = sim_model.floor_of(model, named)

    scenario = {**doc, "inputs": inputs}
    scenario_sha = canonical_sha256(doc)
    # Beside the run folder, never in it: a named run folder holds in/, out/ and log.txt and nothing else.
    staging = (Path(run_dir).resolve().parent if run_dir else runs_dir()) / f".staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        written = sim_model.write_exports(model, solver.record["needs"], staging / "in" / "model", floor_m=floor, inputs=inputs)
        copied = _copy_files(file_inputs(solver.record["inputs"], inputs), scenario_path.parent, staging / "in" / "files")
        inputs_sha = _hash_files([(name, staging / "in" / "model" / name) for name in written]
                                 + [(f"files/{name}", staging / "in" / "files" / name) for name in copied])
        # Another version of an outside program is another run.
        with_programs = "".join(f"{p['program']}={p.get('identity') or p['version'] or ''}" for p in programs)
        run_id = "run-" + hashlib.sha256(f"{scenario_sha}{inputs_sha}{solver.sha256}{with_programs}".encode("utf-8")).hexdigest()[:12]
        folder = Path(run_dir) if run_dir else runs_dir() / run_id
        if not fresh and (folder / "out" / "result.json").is_file() and (folder / "in" / "run.json").is_file():
            try:
                if json.loads((folder / "in" / "run.json").read_text(encoding="utf-8")).get("runId") == run_id:
                    head = _model_commit(project)
                    if head != ZERO_COMMIT:      # asked outside a repository: the commit it was made at stays
                        try:
                            _restamp(folder, head)
                        except OSError as exc:   # the kept result is still the answer; only its stamp is old
                            print(f"warning: {run_id} is kept but could not be stamped with {head[:12]}: {exc}", file=sys.stderr)
                    return Run(folder=folder, solver=solver, scenario=scenario, level=solver.level, refs=model.refs, cached=True,
                               programs=tuple(programs))
            except ValueError:
                pass
        if folder.exists():
            _clear_run(folder)
        folder.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging / "in"), str(folder / "in"))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    write_json(folder / "in" / "scenario.json", scenario)
    write_json(folder / "in" / "run.json", {
        "runId": run_id, "level": solver.level, "modelCommit": _model_commit(project), "device": "cpu",
        "timeoutS": solver.record["run"]["timeoutS"],
        "solver": {"id": solver.id, "version": solver.record["version"], "sha256": solver.sha256,
                   "method": solver.record["method"]["summary"]},
        "scenarioSha256": scenario_sha, "inputsSha256": inputs_sha,
        # The versions, never the paths: those name the person's own folders.
        **({"programs": [{"program": p["program"], "version": p["version"]} for p in programs]} if programs else {})})
    (folder / "out").mkdir()
    return Run(folder=folder, solver=solver, scenario=scenario, level=solver.level, refs=model.refs, programs=tuple(programs))


def _clear_run(folder: Path) -> None:
    """Empties a run folder this runner made. Anything else is left alone, and refused."""
    entries = {p.name for p in folder.iterdir()}
    if entries - {"in", "out", "log.txt"}:
        raise SimError(str(folder), "is not an empty folder or a run folder (it holds " + ", ".join(sorted(entries - {'in', 'out', 'log.txt'})) + ")")
    for name in entries:
        target = folder / name
        shutil.rmtree(target) if target.is_dir() else target.unlink()


def _stop(proc: subprocess.Popen) -> None:
    """Stops the process this runner started, and what it started, by its process id."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
        subprocess.run([str(taskkill), "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait(timeout=20)


def execute(run: Run) -> None:
    """Runs the solver in the run folder. Raises :class:`SimError` with the log's tail when it fails."""
    if run.cached:
        return
    started = time.perf_counter()
    log = run.folder / "log.txt"
    spec = run.solver.record["run"]
    if spec["env"] == "builtin":
        if run.solver.id not in BUILTINS:
            raise SimError("run.env", f"this build has no built-in solver '{run.solver.id}'")
        try:
            importlib.import_module(BUILTINS[run.solver.id][0]).solve(run.folder)
        except SimError:
            raise
        except Exception as exc:  # the solver's own failure, reported as a failed run
            log.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            raise SimError("run", f"{run.solver.id} failed: {type(exc).__name__}: {exc}") from exc
    else:
        built = None
        if spec["env"] in envs.BUILD_TOOLS:
            built = envs.ensure_build(run.solver.folder, runs_dir() / "builds", spec["env"], ENV_PASSED)
        argv = []
        for i, arg in enumerate(spec["argv"]):
            if "{bin}" in arg or "{dll}" in arg:
                if built is None:
                    raise SimError(f"run.argv[{i}]", f"names a built program ({{bin}}, {{dll}}); a solver with run.env '{spec['env']}' is not built: "
                                                     "cargo and dotnet build one")
                if "{dll}" in arg and built["dll"] is None:
                    raise SimError(f"run.argv[{i}]", "{dll} is a .NET assembly: a cargo solver has {bin} alone")
                arg = arg.replace("{bin}", str(built["bin"])).replace("{dll}", str(built["dll"]))
            for found in run.programs:
                arg = arg.replace("{program:%s}" % found["program"], found["path"])
            argv.append(arg.replace("{run}", str(run.folder)).replace("{solver}", str(run.solver.folder)))
        env = {k: v for k, v in os.environ.items() if k.upper() in ENV_PASSED}
        if spec["env"] == "uv":
            argv, env = envs.in_env(envs.ensure_env(run.solver.folder, runs_dir() / "envs", ENV_PASSED), argv, env)
        if spec["env"] == "dotnet" and argv[0] == "dotnet":
            argv[0] = str(envs.find_build_tool("dotnet"))      # the dotnet that built it, also when named in LITE_STEP_DOTNET
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        with log.open("wb") as sink:
            try:
                proc = subprocess.Popen(argv, cwd=str(run.folder), env=env, stdout=sink, stderr=subprocess.STDOUT,
                                        stdin=subprocess.DEVNULL, **flags)
            except OSError as exc:
                raise SimError("run.argv", f"could not start {argv[0]} ({exc})") from exc
            try:
                code = proc.wait(timeout=float(spec["timeoutS"]))
            except subprocess.TimeoutExpired:
                _stop(proc)
                raise SimError("run", f"{run.solver.id} was stopped after {spec['timeoutS']} s (run.timeoutS)\n{_tail(log)}") from None
            except KeyboardInterrupt:
                _stop(proc)
                raise
        if code != 0:
            raise SimError("run", f"{run.solver.id} exited with code {code}\n{_tail(log)}")
    run.wall_s = time.perf_counter() - started


def _tail(log: Path, lines: int = 40) -> str:
    try:
        return "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def check(run: Run) -> dict:
    """Checks ``<run>/out`` as the contract says. Returns the summary a person is shown."""
    checked = check_result(run.folder / "out", solver=run.solver.record, solver_sha256=run.solver.sha256,
                           level=run.level, known_refs=run.refs, inputs=run.scenario["inputs"])
    return summary(checked, run.folder / "out", cached=run.cached)


def summary(checked: dict, folder: Path, *, cached: bool = False) -> dict:
    record = checked["record"]
    events = []
    for item in record["items"]:
        if item["kind"] == "events":
            events = [json.loads(line) for line in (folder / item["file"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {"runId": record["runId"], "title": record["title"], "solver": f"{record['sim']['solver']} {record['sim']['version']}",
            "level": record["sim"]["level"], "method": record["sim"]["method"],
            "simulatedS": round(record["time"]["t0"] + (record["time"]["frames"] - 1) * record["time"]["dt"], 3),
            "frames": record["time"]["frames"], "people": checked["people"], "wallS": record["sim"]["wallS"],
            "items": [{"id": i["id"], "kind": i["kind"]} for i in record["items"]], "events": events,
            "unresolvedRefs": checked["unresolvedRefs"], "cached": cached, "folder": str(folder)}


def sim_folder(project: Path) -> Path:
    """A clone's ``simulations/`` folder: ``project/simulations/`` in layout 2 (contract git-workspace "The
    repository layout"), else ``model/simulations/``."""
    return Path(project) / ("project" if (Path(project) / "project").is_dir() else "model") / "simulations"


def results_dir(scenario_path: Optional[Path], project: Optional[Path]) -> Path:
    """Where kept results live: ``results/`` beside the scenario when it lies in a ``simulations`` folder
    (a clone's ``model/simulations/`` or ``project/simulations/``, or a workspace that is the ``model/`` folder
    itself), else the project's ``simulations/results/`` (``sim_folder``)."""
    if scenario_path is not None and Path(scenario_path).resolve().parent.name == "simulations":
        return Path(scenario_path).resolve().parent / "results"
    if project is None:
        raise SimError("project", "a result is kept beside a scenario in a simulations/ folder, or in a project: name the project")
    return sim_folder(project) / "results"


def keep(result_dir: Path, into: Path, name: Optional[str] = None) -> Path:
    """Copies a checked result into ``into/<name>/`` (see :func:`results_dir`)."""
    result_dir = Path(result_dir)
    if (result_dir / "out" / "result.json").is_file():
        result_dir = result_dir / "out"
    checked = check_result(result_dir)
    # The folder's name is a plain name and nothing else, whoever gave it: the caller, or the result's own record.
    plain = re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", str(name or checked["record"]["sim"]["scenario"]))
    if plain is None:
        raise SimError("name", "a kept result's name is of a-z, 0-9 and -, at most 63 long")
    base = Path(into).resolve()
    target = base / plain.group(0)
    if target.parent != base:
        raise SimError("name", "a kept result lies directly in the results folder")
    if target.exists():
        if not (target / "result.json").is_file():
            raise SimError(str(target), "exists and is not a kept result: it is left alone")
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for path in sorted(result_dir.rglob("*")):
        rel = path.relative_to(result_dir)
        if path.is_dir() or rel.as_posix() == "progress.jsonl":
            continue
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target / rel)
        if path.stat().st_size > KEEP_WARN_BYTES:
            print(f"warning: {rel.as_posix()} is {path.stat().st_size // (1024 * 1024)} MB: too large for Git as it is "
                  "(large-file references for results are not built yet)", file=sys.stderr)
    return target


def run_scenario(scenario_path: Path, *, ifc: Path, project: Optional[Path] = None, run_dir: Optional[Path] = None,
                 fresh: bool = False, keep_as: Optional[str] = None, keep_result: bool = False,
                 builtin_only: bool = False) -> dict:
    """Scenario to checked result in one call. Returns :func:`summary`, with ``kept`` when kept."""
    into = results_dir(scenario_path, project) if keep_result else None   # refused before the run, not after
    run = prepare(scenario_path, ifc=ifc, project=project, run_dir=run_dir, fresh=fresh, builtin_only=builtin_only)
    execute(run)
    out: dict[str, Any] = check(run)
    if into is not None:
        out["kept"] = str(keep(run.folder, into, keep_as))
    return out


# ------------------------------------------------------------------------------- asking (1.17)

def find_run(given: str) -> Path:
    """A run's folder from its path, its ``out/``, a kept result (by the run id it names), or a run id."""
    path = Path(given)
    if (path / "in" / "run.json").is_file():
        return path
    if (path / "result.json").is_file():
        if (path.parent / "in" / "run.json").is_file():
            return path.parent
        given = str(json.loads((path / "result.json").read_text(encoding="utf-8")).get("runId", ""))
    if re.fullmatch(r"run-[0-9a-f]{12}", given):
        folder = runs_dir() / given
        if (folder / "in" / "run.json").is_file():
            return folder
        raise SimError("run", f"{given}'s folder is not on this machine ({folder}): run the scenario again; the same "
                              "scenario on the same model with the same solver is the same run")
    raise SimError("run", f"'{given}' is no run folder, kept result or run id")


def _prefixed(exc: SimError, prefix: str) -> SimError:
    return SimError(f"{prefix}.{exc.path}" if exc.path else prefix, exc.reason)


def ask(given: str, question: dict, *, project: Optional[Path] = None) -> dict:
    """Asks the solver that made a run a question about it (sim-solver 1.17). Returns the checked answer,
    with ``solver`` and ``version`` beside it. Refused with the path of the offence, the question's as
    ``question.<path>``; a solver that changed since the run is refused at ``run`` (its answer would be
    another solver's)."""
    folder = find_run(given)
    info = json.loads((folder / "in" / "run.json").read_text(encoding="utf-8"))
    made_by = info["solver"]
    solver = next((s for s in solvers(project)[0] if s.id == made_by["id"]), None)
    if solver is None:
        raise SimError("run", f"the run was made by {made_by['id']}, which is not here"
                              + ("" if project else " (name the project for one of its own)"))
    if solver.sha256 != made_by["sha256"]:
        raise SimError("run", f"the run was made by {made_by['id']} {made_by['version']} ({made_by['sha256'][:12]}); here it is "
                              f"{solver.record['version']} ({solver.sha256[:12]}): run the scenario again to ask this one")
    spec = solver.record.get("ask")
    if spec is None:
        raise SimError("ask", f"{solver.id} answers no questions")
    try:
        q = check_question(question, spec)
    except SimError as exc:
        raise _prefixed(exc, "question") from None
    record = json.loads((folder / "out" / "result.json").read_text(encoding="utf-8"))
    t0, dt, frames = (float(record["time"]["t0"]), float(record["time"]["dt"]), int(record["time"]["frames"]))
    t = float(q.get("t", t0))
    if not t0 - 1e-9 <= t <= t0 + (frames - 1) * dt + 1e-9:
        raise SimError("question.t", f"the run holds {t0:g} to {t0 + (frames - 1) * dt:g} s")
    q = {**q, "t": t}
    asked = folder / "ask"
    asked.mkdir(exist_ok=True)
    write_json(asked / "question.json", q)
    (asked / "answer.json").unlink(missing_ok=True)
    if solver.record["run"]["env"] == "builtin":
        answer = importlib.import_module(BUILTINS[solver.id][0]).ask(folder, q)
    else:
        answer = _ask_outside(solver, folder, asked)
    try:
        answer = check_answer(answer)
    except SimError as exc:
        raise _prefixed(exc, "answer") from None
    value = next(v for v in spec["values"] if v["id"] == q["value"])
    if (answer["unit"], answer["quantity"]) != (value["unit"], value["quantity"]):
        raise SimError("answer.unit", f"{q['value']} is {value['quantity']} in {value['unit']}, the answer {answer['quantity']} in {answer['unit']}")
    write_json(asked / "answer.json", answer)
    return {**answer, "solver": solver.id, "version": solver.record["version"]}


def _ask_outside(solver: Solver, folder: Path, asked: Path) -> dict:
    """Runs an outside solver's ``ask.argv`` in the run folder, as its run was run."""
    spec = solver.record["run"]
    programs = envs.find_programs(solver.record.get("requires", []))
    built = envs.ensure_build(solver.folder, runs_dir() / "builds", spec["env"], ENV_PASSED) if spec["env"] in envs.BUILD_TOOLS else None
    argv = []
    for arg in solver.record["ask"]["argv"]:
        if built is not None:
            arg = arg.replace("{bin}", str(built["bin"])).replace("{dll}", str(built["dll"]))
        for found in programs:
            arg = arg.replace("{program:%s}" % found["program"], found["path"])
        argv.append(arg.replace("{run}", str(folder)).replace("{solver}", str(solver.folder))
                    .replace("{question}", str(asked / "question.json")).replace("{answer}", str(asked / "answer.json")))
    env = {k: v for k, v in os.environ.items() if k.upper() in ENV_PASSED}
    if spec["env"] == "uv":
        argv, env = envs.in_env(envs.ensure_env(solver.folder, runs_dir() / "envs", ENV_PASSED), argv, env)
    log = asked / "log.txt"
    with log.open("wb") as sink:
        try:
            code = subprocess.run(argv, cwd=str(folder), env=env, stdout=sink, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=ASK_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            raise SimError("ask", f"{solver.id} did not answer within {ASK_TIMEOUT_S} s") from None
        except OSError as exc:
            raise SimError("ask.argv", f"could not start {argv[0]} ({exc})") from exc
    if code == ASK_REFUSED:
        said = _tail(log, 1).strip() or "no reason given"
        raise SimError("question", f"{solver.id} refused the question: {said}")
    if code != 0 or not (asked / "answer.json").is_file():
        raise SimError("ask", f"{solver.id} exited with code {code} and {'no' if not (asked / 'answer.json').is_file() else 'an'} answer\n{_tail(log)}")
    try:
        return json.loads((asked / "answer.json").read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SimError("answer", f"is not JSON ({exc})") from exc
