"""``lite-step datum`` and ``lite-step render``: find Ginnung Datum, and render a model's views with it.

    lite-step datum setup [--source DIR --godot FILE | --none]   choose the Datum to use (asks when no flags)
    lite-step datum status                              which Datum is chosen, and whether it works
    lite-step render output.ifc [--out DIR] [--size N] [--sides north south ...]
    lite-step datum open [PROJECT | model.py | model.ifc] [--evidence ID] [--play RUN] [--align QUESTION]

``setup`` looks, in this order, for an installed Datum (the installer is coming), then asks for a local
Datum source (a clone of ``ginnung-tech/datum-source``), then offers to download the headless renderer
or the full app for this platform from ``ginnung-tech/datum``'s releases (coming). The choice is kept in
``~/.ginnung/datum.json``. No Datum is a choice too (``--none``, or Enter to every question): it is
kept, nothing asks again, and the workflows that need Datum refuse with exit 2 and say so.

``open --align QUESTION`` then lays an ``align`` question's picture over the view: the person flies the camera
until the model sits on it and presses Use this camera, which writes their camera into the question (Heimdal
freezes it through its gate: ``python -m tools.survey answer --question QUESTION``).

``open`` puts a model in front of the person, in the Datum window: a project (the Git clone holding
``model/output.py``; the default is the one around this folder) opens with its layers, evidence scenes
and simulation results; a ``.py`` model is compiled and a ``.ifc`` opened as it is. It uses the Datum
already running on the control port (8765, the VS Code extension's ``litestep.nativePort`` default, so
both reach the same window) and starts the chosen one when none is. ``--evidence`` then opens one of
Heimdal's evidence scenes, ``--play`` a simulation result. Agents end a local task with it, so the
person sees what was done.

``render`` writes one PNG per side next to the IFC (``render_<side>.png``; six by default: north, south,
east, west, top, iso) and prints which file is which. Exit codes: 0 rendered, 2 no Datum to render with
(run ``lite-step datum setup``), 3 Datum failed (its message and the end of its log are printed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Optional

_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from tools.datum import locate, stdio_engine  # noqa: E402
from tools.datum.locate import Datum, DatumError  # noqa: E402

SIDES = ("north", "south", "east", "west", "top", "iso")
# What each side's picture shows, for the roster the vision validator reads.
SIDE_LABELS = {
    "north": "from the north, looking south (the north facade)",
    "south": "from the south, looking north (the south facade)",
    "east": "from the east, looking west (the east facade)",
    "west": "from the west, looking east (the west facade)",
    "top": "from above, north up (the roof plan)",
    "iso": "from the south-east and above (a 3D overview)",
}
EXIT_OK, EXIT_UNAVAILABLE, EXIT_FAILED = 0, 2, 3
DRIVER = Path(__file__).resolve().parent / "drive.py"
SLIDES_DRIVER = Path(__file__).resolve().parent / "slides_drive.py"

Ask = Callable[[str], str]


def ask_terminal(prompt: str) -> str:
    """input(), but a closed stdin is a refusal that says what to do, not a traceback."""
    try:
        return input(prompt)
    except EOFError:
        print()
        raise DatumError("no answer (stdin closed): give the choice as flags, "
                         "`lite-step datum setup --source DIR --godot FILE`") from None


def _yes(answer: str, default: bool) -> bool:
    answer = answer.strip().lower()
    return default if not answer else answer in ("y", "yes", "j", "ja")


# ── setup ────────────────────────────────────────────────────────────────────


def setup(ask: Ask, out=print, fetch: locate.Fetch = locate._fetch) -> Datum:
    """The three questions, in order. Returns the chosen Datum, already kept; no answer to any of
    them keeps the choice of no Datum."""
    chosen = _installed_step(ask, out) or _source_step(ask, out)
    return _keep(chosen, out) if chosen else _download_step(ask, out, fetch, None)


def _installed_step(ask: Ask, out) -> Optional[Datum]:
    found = locate.find_installed()
    if not found:
        out("No installed Datum found (the installer is coming).")
    for d in found:
        if _yes(ask(f"Use the {d.kind} Datum at {d.path}? [Y/n] "), True):
            return d
    return None


def _source_step(ask: Ask, out) -> Optional[Datum]:
    guesses = locate.source_guesses(Path(_REPO))
    guess = guesses[0] if guesses else None
    hint = f" [Enter = {guess}, n = skip]" if guess else " [Enter = skip]"
    answer = ask(f"Folder of a local Datum source (a clone of {locate.SOURCE_REPO}){hint}: ").strip()
    if answer.lower() in ("n", "no"):
        return None
    path = Path(answer).expanduser() if answer else guess
    if path is None:
        return None
    problems = locate.source_problems(path)
    if problems:
        out(f"{path} is not a Datum source: {', '.join(problems)}.")
        return None
    godot = locate.godot_guess()
    default = f" [{godot}]" if godot else ""
    g = ask(f"Godot build to run it with (the version its README names){default}: ").strip()
    godot = Path(g).expanduser() if g else godot
    if godot is None or not godot.is_file():
        out(f"No Godot build at {godot or '(none given)'}; see the Datum source's README, 'Get Godot'.")
        return None
    return Datum(kind="source", path=path.resolve(), godot=godot.resolve())


def _download_step(ask: Ask, out, fetch, flavour: Optional[str]) -> Datum:
    # `flavour` None means "ask": h/a, anything else skips.
    if flavour is None:
        choice = ask("Download Datum for this computer? h = the headless renderer, a = the full app, Enter = no: ")
        choice = choice.strip().lower()
        flavour = {"h": "headless", "a": "app"}.get(choice)
    if flavour is None:
        return _keep(Datum(kind="none"), out)
    release = locate.latest_release(fetch)
    if release is None:
        out(f"Datum has no published release yet ({locate.RELEASES_PAGE}); use a local Datum source for now.")
        return _keep(Datum(kind="none"), out)
    asset = locate.pick_asset(release, flavour)
    if asset is None:
        out(f"Release {release.tag} has no {flavour} build for {locate.this_os()} ({locate.RELEASES_PAGE}).")
        return _keep(Datum(kind="none"), out)
    out(f"Downloading {asset.name} ({asset.size / 1e6:.0f} MB) from release {release.tag} ...")
    return _keep(locate.download(asset, release, flavour, fetch), out)


def _keep(d: Datum, out) -> Datum:
    where = locate.write_config(d)
    if d.kind == "none":
        out(f"No Datum; kept in {where}. These do not work without it:")
        for w in locate.WITHOUT_DATUM:
            out(f"  - {w}")
        out("Run `lite-step datum setup` to add one later.")
    else:
        out(f"Datum: {d.kind} at {d.path}{f' (Godot {d.godot})' if d.godot else ''}; kept in {where}")
    return d


def _setup_cmd(a: argparse.Namespace) -> int:
    if a.none:
        _keep(Datum(kind="none"), print)
        return EXIT_OK
    if a.source:
        path = Path(a.source).expanduser().resolve()
        problems = locate.source_problems(path)
        godot = Path(a.godot).expanduser().resolve() if a.godot else locate.godot_guess()
        if problems:
            print(f"error: {path} is not a Datum source: {', '.join(problems)}", file=sys.stderr)
            return EXIT_UNAVAILABLE
        if godot is None or not godot.is_file():
            print("error: give the Godot build with --godot (or set GODOT_BIN)", file=sys.stderr)
            return EXIT_UNAVAILABLE
        _keep(Datum(kind="source", path=path, godot=godot), print)
        return EXIT_OK
    if a.download:
        got = _download_step(ask_terminal, print, locate._fetch, a.download)
        return EXIT_OK if got.kind != "none" else EXIT_UNAVAILABLE
    if not sys.stdin.isatty():
        print("error: `lite-step datum setup` asks questions; with no terminal give --source and --godot, "
              "or --download headless|app", file=sys.stderr)
        return EXIT_UNAVAILABLE
    setup(ask_terminal)
    return EXIT_OK


# ── status ───────────────────────────────────────────────────────────────────


def usable(d: Datum) -> list[str]:
    """Why this Datum cannot render now; empty when it can."""
    if d.kind == "none":
        return ["no Datum was chosen (`lite-step datum setup` adds one); without it these do not work: "
                + "; ".join(locate.WITHOUT_DATUM)]
    if d.kind != "source":
        return [f"an installed or downloaded Datum ({d.kind}) cannot be driven by Lite-STEP yet: its command line "
                f"comes with the first release. Use a local Datum source: lite-step datum setup --source DIR"]
    problems = locate.source_problems(d.path)
    if d.godot is None or not d.godot.is_file():
        problems.append(f"no Godot build at {d.godot}")
    version = locate.source_protocol(d.path)
    if not problems and (version is None or version < stdio_engine.MIN_PROTOCOL):
        want = ".".join(map(str, stdio_engine.MIN_PROTOCOL))
        problems.append(f"the Datum source speaks native-control {_dotted(version)}; Lite-STEP needs {want} or newer: "
                        f"pull it (git -C {d.path} pull)")
    return problems


def _dotted(version) -> str:
    return "an unreadable version" if version is None else ".".join(map(str, version))


def notes(d: Datum) -> list[str]:
    """What an agent's sandbox should know about this Datum; empty when nothing."""
    if d.kind != "source" or d.path is None:
        return []
    out = [f"native-control {_dotted(locate.source_protocol(d.path))}; Lite-STEP talks to the engines it starts "
           "over their standard input and output (no network port)"]
    if not locate.source_imported(d.path):
        out.append(f"not imported yet: the first render imports it, writing {d.path / 'engine' / '.godot'}; a "
                   "sandbox that cannot write there needs `lite-step render` run once outside it")
    return out


def _status_cmd(_a: argparse.Namespace) -> int:
    d = locate.read_config()
    if d is None:
        print(f"No Datum chosen ({locate.config_path()} is missing): run `lite-step datum setup`.")
        return EXIT_UNAVAILABLE
    print(json.dumps(d.to_json(), indent=2))
    problems = usable(d)
    for p in problems:
        print(f"  cannot render: {p}")
    for n in notes(d):
        print(f"  note: {n}")
    if not problems:
        print("  ready to render")
    return EXIT_UNAVAILABLE if problems else EXIT_OK


# ── render ───────────────────────────────────────────────────────────────────


def _render_cmd(a: argparse.Namespace) -> int:
    ifc = Path(a.ifc).expanduser().resolve()
    if not ifc.is_file() or ifc.suffix.lower() != ".ifc":
        print(f"error: {a.ifc} is not an .ifc file (compile the model first: lite-step output.py)", file=sys.stderr)
        return EXIT_UNAVAILABLE
    d = _chosen(a)
    if d is None:
        return EXIT_UNAVAILABLE

    out_dir = Path(a.out).expanduser().resolve() if a.out else ifc.parent
    argv = [sys.executable, str(DRIVER), "--datum", str(d.path), "--godot", str(d.godot), "--ifc", str(ifc),
            "--out", str(out_dir), "--size", str(a.size), "--sides", *a.sides]
    if a.shared:
        # The Datum on the control port, as `datum slides --shared`: started when none runs, unless connect-only.
        try:
            ensure_running(d, a.port, launch=not a.require_running)
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            print(f"error: {e}", file=sys.stderr)
            return EXIT_FAILED
        argv += ["--port", str(a.port)]
    proc = subprocess.run(argv, stdout=subprocess.PIPE, text=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    try:
        report = json.loads(lines[-1])
    except (IndexError, ValueError):
        print(f"error: Datum's renderer stopped without a report (exit {proc.returncode}):\n{proc.stdout[-3000:]}",
              file=sys.stderr)
        return EXIT_FAILED
    if not report.get("ok"):
        print(f"error: Datum failed: {report.get('error')}", file=sys.stderr)
        if report.get("engineLog"):
            print(f"--- end of Datum's log ---\n{report['engineLog']}", file=sys.stderr)
        return EXIT_FAILED
    where = f"the Datum on port {a.port}" if a.shared else "an engine of this command's own"
    print(f"Rendered {ifc.name} with Datum ({report['elements']} elements, {report['triangles']} triangles; {where}):")
    for v in report["views"]:
        # A capture lists at most 100 elements (native-control maxElements), closest first.
        cut = "" if v["elements"] == v["elementsTotal"] else f" (the closest {v['elements']} listed)"
        print(f"  {Path(v['file']).name}: {SIDE_LABELS.get(v['side'], v['side'])}; {v['elementsTotal']} elements "
              f"in view{cut}, in {Path(v['elementsFile']).name}")
    return EXIT_OK


# ── open: show a model to the person ─────────────────────────────────────────

DEFAULT_PORT = 8765  # the VS Code extension's litestep.nativePort default: both reach the same Datum


REQUIRE_RUNNING_ENV = "LITE_STEP_DATUM_REQUIRE_RUNNING"  # 1: connect to the Datum that runs, never start one


def listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def reachable(port: int, tries: int = 3, pause: float = 0.4) -> bool:
    """Whether a Datum answers on ``port``, asked a few times: one refused connection is not "none runs"."""
    for i in range(tries):
        if listening(port):
            return True
        if i + 1 < tries:
            time.sleep(pause)
    return False


def require_running() -> bool:
    """Whether this process may only connect to a Datum (``LITE_STEP_DATUM_REQUIRE_RUNNING=1``)."""
    return os.environ.get(REQUIRE_RUNNING_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def pid_alive(pid: int) -> bool:
    """Whether a process with this pid runs now. Asks the OS about the pid only; stops nothing."""
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes  # noqa: PLC0415
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it runs, as someone else
        try:
            code = wintypes.DWORD()
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def port_holder(port: int) -> Optional[int]:
    """The pid of the Datum that says it holds ``port`` and still runs, or None. A listening Datum writes
    ``~/.ginnung/datum/control-<port>.json`` (``$GINNUNG_CONFIG_DIR`` moves the folder) and removes it when it
    closes; only the pid is read."""
    f = locate.home() / "datum" / f"control-{port}.json"
    try:
        pid = json.loads(f.read_text(encoding="utf-8")).get("pid")
    except (OSError, ValueError, AttributeError):
        return None
    return pid if isinstance(pid, int) and not isinstance(pid, bool) and pid_alive(pid) else None


def project_root(start: Path) -> Optional[Path]:
    """The project around ``start``: the nearest folder, itself or above, that holds ``model/output.py``
    (layout 1) or ``project/scene.json`` (layout 2, the ``project/`` layout Datum reads since native-control
    0.43). Datum refuses a clone with both, so this does not choose between them."""
    for folder in (start, *start.parents):
        if (folder / "model" / "output.py").is_file() or (folder / "project" / "scene.json").is_file():
            return folder
    return None


def datum_env(d: Datum) -> dict[str, str]:
    """What a Datum source's own tools need: its Godot build, the Python that builds a project (this one,
    which has ifcopenshell) and this Lite-STEP checkout for that builder."""
    return {**os.environ, "GODOT_BIN": str(d.godot), "GINNUNG_BUILDER_PYTHON": sys.executable,
            "LITE_STEP_PATH": _REPO, "PYTHONIOENCODING": "utf-8"}


def datum_cli(d: Datum, args: list[str], timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    """One command of the Datum source's own command line, run in the source."""
    return subprocess.run([sys.executable, "-m", "tools.ginnung_native", *args], cwd=d.path, env=datum_env(d),
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def ensure_running(d: Datum, port: int, out=print, launch: bool = True) -> None:
    """The Datum on ``port``, started (with a window, so the person can look) when none runs there.

    Nothing is started when ``launch`` is False (``--require-running``) or ``LITE_STEP_DATUM_REQUIRE_RUNNING=1``,
    nor when a running Datum says it holds the port though this process cannot reach it (a sandbox that blocks
    127.0.0.1 sees exactly that): a second Datum cannot listen there. Both raise a RuntimeError that says so."""
    if reachable(port):
        return
    holder = port_holder(port)
    if holder is not None:
        raise RuntimeError(
            f"No running Datum reachable on port {port} from this process, though a Datum with pid {holder} holds "
            f"that port ({locate.home() / 'datum' / f'control-{port}.json'}). Nothing was started: a second Datum "
            "cannot listen there. This process cannot reach 127.0.0.1 (a sandbox?): run the command where "
            "loopback is allowed.")
    if not launch or require_running():
        raise RuntimeError(
            f"No running Datum reachable on port {port}; none was started (--require-running or "
            f"{REQUIRE_RUNNING_ENV}=1). Start it once where that is allowed (`lite-step datum open`), or run "
            "this command where 127.0.0.1 is reachable.")
    out(f"Starting Datum on port {port} ...")
    started = datum_cli(d, ["run", "--port", str(port), "--detach", "--json"], timeout=300)
    if started.returncode != 0 or not listening(port):
        raise RuntimeError(f"Datum did not start: {started.stderr.strip()[-2000:] or started.stdout.strip()[-2000:]}")


def bundle_for(d: Datum, ifc: Path) -> Path:
    """The IFC bundled the way Datum opens models, kept under ``~/.ginnung/bundles/`` by the IFC's path."""
    key = hashlib.sha256(str(ifc).encode("utf-8")).hexdigest()[:16]
    glb = locate.home() / "bundles" / key / (ifc.stem + ".glb")
    glb.parent.mkdir(parents=True, exist_ok=True)
    made = subprocess.run([sys.executable, "-m", "tools.ifc_bundle", str(ifc), "-o", str(glb)], cwd=d.path,
                          env=datum_env(d), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    if made.returncode != 0:
        raise RuntimeError(f"Datum could not bundle {ifc.name}:\n{made.stdout[-3000:]}")
    return glb


def compile_model(py: Path) -> Path:
    """A model file compiled beside the other bundles (never over the person's own output.ifc)."""
    key = hashlib.sha256(str(py).encode("utf-8")).hexdigest()[:16]
    ifc = locate.home() / "bundles" / key / (py.stem + ".ifc")
    ifc.parent.mkdir(parents=True, exist_ok=True)
    made = subprocess.run([sys.executable, "-m", "lite_step", str(py), "-o", str(ifc)],
                          env={**os.environ, "PYTHONPATH": _REPO}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace")
    if made.returncode != 0:
        raise RuntimeError(f"{py.name} did not compile:\n{made.stdout[-3000:]}")
    return ifc


def _what_to_open(d: Datum, target: Path, port: int, launch: bool = True) -> list[str]:
    """The Datum command that shows ``target``; a ValueError says why there is none."""
    if target.is_file() and target.suffix.lower() in (".py", ".ifc"):
        ifc = compile_model(target) if target.suffix.lower() == ".py" else target
        glb = bundle_for(d, ifc)
        ensure_running(d, port, launch=launch)
        return ["model", "load", str(glb)]
    if target.is_file():
        raise ValueError(f"{target} is not a project folder, a .py model or a .ifc")
    root = project_root(target)
    if root is None:
        raise ValueError(f"no project at or above {target} (a project holds model/output.py or "
                         "project/scene.json); "
                         "name a model file instead: lite-step datum open model.py")
    ensure_running(d, port, launch=launch)
    return ["open", str(root)]


def _open_cmd(a: argparse.Namespace) -> int:
    d = _chosen(a)
    if d is None:
        return EXIT_UNAVAILABLE
    target = Path(a.target).expanduser().resolve() if a.target else Path.cwd()
    try:
        steps = [_what_to_open(d, target, a.port, launch=not a.require_running)]
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_FAILED
    if a.align:
        if steps[0][0] != "open":
            print("error: --align needs a project (the question and its picture are the project's survey/): "
                  "name the project folder, not a model file", file=sys.stderr)
            return EXIT_UNAVAILABLE
        steps.append(["align", "open", a.align])
    if a.evidence:
        steps.append(["evidence", "open", a.evidence])
    if a.play:
        steps.append(["sim", "play", a.play])
    for step in steps:
        r = datum_cli(d, [*step, "--port", str(a.port)])
        if r.stdout.strip():
            print(r.stdout.strip())
        if r.returncode != 0:
            print(f"error: Datum refused `{' '.join(step[:2])}`: {r.stderr.strip()[-2000:]}", file=sys.stderr)
            hint = stale_layout_hint(step, r.stderr, d)
            if hint:
                print(hint, file=sys.stderr)
            return EXIT_FAILED
    print(f"Shown in Datum (port {a.port}).")
    return EXIT_OK


def presentation_slides(root: Path, name: str) -> list[dict]:
    """A project's presentation, slide by slide (``project/presentations/<name>.json``, layout 2;
    ``model/presentations/<name>.json``, layout 1): ``{view, title?, about?}`` as the file has them."""
    for folder in ("project", "model"):
        f = root / folder / "presentations" / f"{name}.json"
        if f.is_file():
            doc = json.loads(f.read_text(encoding="utf-8"))
            slides = [s for s in doc.get("slides", []) if isinstance(s, dict) and isinstance(s.get("view"), str)]
            if not slides:
                raise ValueError(f"{f} has no slides")
            return slides
    raise ValueError(f"no presentation '{name}' in {root} (project/presentations/{name}.json)")


def presentation_views(root: Path, name: str) -> list[str]:
    """The views of a project's presentation, slide by slide."""
    return [s["view"] for s in presentation_slides(root, name)]


# native-control 0.50 `capture {caption}`: `title` 1 to 120 characters, `about` at most 400.
CAPTION_TITLE_MAX, CAPTION_ABOUT_MAX = 120, 400


def slide_caption(root: Path, slide: dict) -> Optional[dict]:
    """The words Datum draws over a slide's picture (native-control 0.50 ``capture {caption}``), as the presentation
    strip shows them: the slide's ``title`` and ``about``, else its view's (``project/views/<view>.json``). None
    when neither has a title: a caption needs one. Words over the contract's lengths are refused, not cut."""
    title, about = slide.get("title"), slide.get("about")
    if not isinstance(title, str) or not title:
        for folder in ("project", "model"):
            f = root / folder / "views" / f"{slide['view']}.json"
            if f.is_file():
                view = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(view, dict):
                    title = view.get("title")
                    if not isinstance(about, str) or not about:
                        about = view.get("about")
                break
    if not isinstance(title, str) or not title:
        return None
    if len(title) > CAPTION_TITLE_MAX:
        raise ValueError(f"slide '{slide['view']}': title has {len(title)} characters; a caption takes at most "
                         f"{CAPTION_TITLE_MAX}")
    caption = {"title": title}
    if isinstance(about, str) and about:
        if len(about) > CAPTION_ABOUT_MAX:
            raise ValueError(f"slide '{slide['view']}': about has {len(about)} characters; a caption takes at most "
                             f"{CAPTION_ABOUT_MAX}")
        caption["about"] = about
    return caption


def _slides_cmd(a: argparse.Namespace) -> int:
    """Every slide of a presentation as Datum draws it: the project opened in this computer's Datum, each slide's
    view shown by name and captured (the model, its layers and the slide's marks, all drawn by Datum)."""
    d = _chosen(a)
    if d is None:
        return EXIT_UNAVAILABLE
    root = project_root(Path(a.target).expanduser().resolve())
    if root is None:
        print(f"error: no project at or above {a.target}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    if a.caption and a.shared:
        print("error: --caption draws with an engine of this command's own: Datum's command line (`capture`, used "
              "by --shared) takes no caption yet. Leave out --shared.", file=sys.stderr)
        return EXIT_FAILED
    try:
        slides = presentation_slides(root, a.name)
        views = [s["view"] for s in slides]
        captions = [slide_caption(root, s) for s in slides] if a.caption else None
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_FAILED
    if captions is not None:
        bare = [v for v, c in zip(views, captions) if c is None]
        if bare:
            print(f"warning: no title on slide(s) {', '.join(bare)} nor on their views: drawn without a caption",
                  file=sys.stderr)
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.shared:
        return _slides_own(d, root, views, out, a, captions)
    try:
        ensure_running(d, a.port, launch=not a.require_running)
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_FAILED
    w, h = (int(v) for v in a.size.lower().split("x"))
    steps = [["open", str(root)]]
    for i, view in enumerate(views):
        steps.append(["view", "set", "--name", view])
        steps.append(["capture", "--w", str(w), "--h", str(h), "--passes", "rgb", "--out", str(out / f"{i + 1:02d}-{view}")])
    for step in steps:
        r = datum_cli(d, [*step, "--port", str(a.port), "--json"], timeout=600)
        if r.returncode != 0:
            print(f"error: Datum refused `{' '.join(step[:3])}`: {r.stderr.strip()[-2000:]}", file=sys.stderr)
            return EXIT_FAILED
        if step[0] == "capture":
            shot = json.loads(r.stdout)
            target = out / (Path(step[-1]).name + ".png")
            shutil.move(shot["files"]["rgb"], target)
            shutil.rmtree(step[-1], ignore_errors=True)
            print(target)
    other = _other_project_shown(d, a.port, root)
    if other is not None:
        print(f"error: the Datum on port {a.port} now shows {other}, not {root}: another client opened it while "
              f"the slides were drawn, so the pictures in {out} may be of the wrong project. One Datum shows one "
              "project at a time: draw them again when the other client is done, or on a Datum of your own "
              "(--port).", file=sys.stderr)
        return EXIT_FAILED
    print(f"{len(views)} slide(s) of '{a.name}' drawn by Datum in {out}")
    return EXIT_OK


def _slides_own(d: Datum, root: Path, views: list[str], out: Path, a: argparse.Namespace,
                captions: Optional[list] = None) -> int:
    """The slides drawn by an engine this command starts and stops itself, over pipes (``slides_drive.py``).
    ``captions``, one per view (None for a slide drawn without one), go to the driver as JSON on its stdin."""
    argv = [sys.executable, str(SLIDES_DRIVER), "--datum", str(d.path), "--godot", str(d.godot), "--project", str(root),
            "--out", str(out), "--size", a.size, "--python", sys.executable]
    if captions is not None:
        argv.append("--captions")
    argv += ["--views", *views]
    proc = subprocess.run(argv, stdout=subprocess.PIPE, text=True, env=datum_env(d),
                          input=json.dumps(captions) if captions is not None else None)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    try:
        report = json.loads(lines[-1])
    except (IndexError, ValueError):
        print(f"error: Datum's engine stopped without a report (exit {proc.returncode}):\n{proc.stdout[-3000:]}",
              file=sys.stderr)
        return EXIT_FAILED
    if not report.get("ok"):
        print(f"error: Datum failed: {report.get('error')}", file=sys.stderr)
        if report.get("engineLog"):
            print(f"--- end of Datum's log ---\n{report['engineLog']}", file=sys.stderr)
        return EXIT_FAILED
    for f in report["files"]:
        print(f)
    print(f"{len(views)} slide(s) of '{a.name}' drawn by an engine of this command's own in {out} (the Datum a "
          "person has open was not used; show them the project with `lite-step datum open`)")
    return EXIT_OK


def _other_project_shown(d: Datum, port: int, root: Path) -> Optional[str]:
    """The project the Datum on ``port`` shows when it is not ``root`` (its ``hello``), else None. A Datum that
    does not say which project it shows is taken at its word: None."""
    r = datum_cli(d, ["hello", "--port", str(port)], timeout=60)
    if r.returncode != 0:
        return None
    try:
        repo = (json.loads(r.stdout).get("project") or {}).get("repo")
    except (ValueError, AttributeError):
        return None
    if not isinstance(repo, str) or not repo:
        return None
    try:
        same = Path(repo).resolve() == root.resolve()
    except OSError:
        return None
    return None if same else repo


def stale_layout_hint(step: list[str], stderr: str, d: Datum) -> Optional[str]:
    """When a Datum older than the ``project/`` layout refuses a project in it, say so: it answers "no
    model/output.py", which reads like a broken project when the Datum is what is old."""
    if step[:1] != ["open"] or "no model/output.py" not in stderr:
        return None
    if not (Path(step[1]) / "project" / "scene.json").is_file():
        return None
    return (f"hint: this project is in the project/ layout, which Datum reads from native-control 0.43; the "
            f"Datum at {d.path} is older. Update it (git fetch, then git merge --ff-only origin/main) and restart it.")


def _chosen(_a: argparse.Namespace) -> Optional[Datum]:
    """The kept Datum, asking for one on a terminal when there is none; None (after saying why) when
    there is no Datum this can drive."""
    d = locate.read_config()
    if d is None:
        if sys.stdin.isatty():
            print("Lite-STEP shows models with Ginnung Datum, and none is chosen yet.")
            d = setup(ask_terminal)
        if d is None:
            print("error: no Datum chosen: run `lite-step datum setup`", file=sys.stderr)
            return None
    problems = usable(d)
    if problems:
        print("error: the chosen Datum cannot be used:\n  " + "\n  ".join(problems), file=sys.stderr)
        return None
    return d


def render_parser(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("ifc", help="the compiled model (.ifc)")
    ap.add_argument("--out", help="folder for the PNGs (default: next to the IFC)")
    ap.add_argument("--size", type=int, default=1024, help="width and height in pixels (default 1024)")
    ap.add_argument("--sides", nargs="+", choices=SIDES, default=list(SIDES), help="the views (default: all six)")
    ap.add_argument("--shared", action="store_true", help="draw them in the Datum on the control port (the window a "
                    "person sees, which then shows this model) instead of an engine of this command's own; then "
                    "--port and --require-running apply")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Datum's control port (default {DEFAULT_PORT})")
    ap.add_argument("--require-running", action="store_true", help=_REQUIRE_RUNNING_HELP)
    ap.set_defaults(fn=_render_cmd)
    return ap


_REQUIRE_RUNNING_HELP = ("connect to the Datum that runs on the port and never start one: fail at once when none "
                         f"is reachable (also {REQUIRE_RUNNING_ENV}=1; for a sandboxed agent on a shared Datum)")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="lite-step datum", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="setup|status|render|open|slides")
    s = sub.add_parser("setup", help="choose the Datum to use")
    s.add_argument("--source", help="a local Datum source (a clone of ginnung-tech/datum-source)")
    s.add_argument("--godot", help="the Godot build the source runs on (default $GODOT_BIN)")
    s.add_argument("--download", choices=["headless", "app"], help="download this build from Datum's releases")
    s.add_argument("--none", action="store_true", help="work without Datum (what needs it then refuses)")
    s.set_defaults(fn=_setup_cmd)
    sub.add_parser("status", help="which Datum is chosen, and whether it can render").set_defaults(fn=_status_cmd)
    render_parser(sub.add_parser("render", help="render a model's views with Datum"))
    o = sub.add_parser("open", help="show a project or a model in the Datum window")
    o.add_argument("target", nargs="?", help="a project folder (default: the one around here), a .py model or a .ifc")
    o.add_argument("--evidence", metavar="ID", help="then open this evidence scene (model/evidence/<ID>)")
    o.add_argument("--align", metavar="QUESTION", help="then lay this align question's picture over the view, for the "
                   "person to fly the camera onto it (survey/questions/<QUESTION>.json; Datum native-control 0.28)")
    o.add_argument("--play", metavar="RUN", help="then play this simulation result (its run id)")
    o.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Datum's control port (default {DEFAULT_PORT})")
    o.add_argument("--require-running", action="store_true", help=_REQUIRE_RUNNING_HELP)
    o.set_defaults(fn=_open_cmd)
    sl = sub.add_parser("slides", help="every slide of a presentation as Datum draws it, as PNGs")
    sl.add_argument("target", nargs="?", default=".", help="the project folder (default: the one around here)")
    sl.add_argument("--name", default="main", help="the presentation (default main)")
    sl.add_argument("--out", required=True, help="the folder for the pictures (01-<view>.png, ...)")
    sl.add_argument("--size", default="1600x1000", help="the pictures' size, WxH (default 1600x1000)")
    sl.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Datum's control port (default {DEFAULT_PORT})")
    sl.add_argument("--require-running", action="store_true", help=_REQUIRE_RUNNING_HELP)
    sl.add_argument("--shared", action="store_true", help="draw them in the Datum on the control port (the window a "
                    "person sees) instead of an engine of this command's own; then --port and --require-running apply")
    sl.add_argument("--caption", action="store_true", help="draw each slide's title and about over its picture, "
                    "as the presentation strip shows them (the view's when the slide has none; Datum native-control "
                    "0.50 `capture {caption}`); not with --shared")
    sl.set_defaults(fn=_slides_cmd)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except DatumError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_UNAVAILABLE
