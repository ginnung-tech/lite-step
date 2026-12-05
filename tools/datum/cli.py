"""``lite-step datum`` and ``lite-step render``: find Ginnung Datum, and render a model's views with it.

    lite-step datum setup [--source DIR --godot FILE | --none]   choose the Datum to use (asks when no flags)
    lite-step datum status                              which Datum is chosen, and whether it works
    lite-step render output.ifc [--out DIR] [--size N] [--sides north south ...]

``setup`` looks, in this order, for an installed Datum (the installer is coming), then asks for a local
Datum source (a clone of ``ginnung-tech/datum-source``), then offers to download the headless renderer
or the full app for this platform from ``ginnung-tech/datum``'s releases (coming). The choice is kept in
``~/.ginnung/datum.json``. No Datum is a choice too (``--none``, or Enter to every question): it is
kept, nothing asks again, and the workflows that need Datum refuse with exit 2 and say so.

``render`` writes one PNG per side next to the IFC (``render_<side>.png``; six by default: north, south,
east, west, top, iso) and prints which file is which. Exit codes: 0 rendered, 2 no Datum to render with
(run ``lite-step datum setup``), 3 Datum failed (its message and the end of its log are printed).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Callable, Optional

_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from tools.datum import locate  # noqa: E402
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
    # 1. installed
    found = locate.find_installed()
    if found:
        for d in found:
            if _yes(ask(f"Use the {d.kind} Datum at {d.path}? [Y/n] "), True):
                return _keep(d, out)
    else:
        out("No installed Datum found (the installer is coming).")

    # 2. a local source
    guesses = locate.source_guesses(Path(_REPO))
    hint = f" [Enter = {guesses[0]}, n = skip]" if guesses else " [Enter = skip]"
    answer = ask(f"Folder of a local Datum source (a clone of {locate.SOURCE_REPO}){hint}: ").strip()
    if answer.lower() in ("n", "no"):
        path = None
    else:
        path = Path(answer).expanduser() if answer else (guesses[0] if guesses else None)
    if path is not None:
        problems = locate.source_problems(path)
        if problems:
            out(f"{path} is not a Datum source: {', '.join(problems)}.")
        else:
            godot = locate.godot_guess()
            g = ask(f"Godot build to run it with (the version its README names){f' [{godot}]' if godot else ''}: ").strip()
            godot = Path(g).expanduser() if g else godot
            if godot is None or not godot.is_file():
                out(f"No Godot build at {godot or '(none given)'}; see the Datum source's README, 'Get Godot'.")
            else:
                return _keep(Datum(kind="source", path=path.resolve(), godot=godot.resolve()), out)

    # 3. a download
    return _download_step(ask, out, fetch, None)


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
    return problems


def _status_cmd(_a: argparse.Namespace) -> int:
    d = locate.read_config()
    if d is None:
        print(f"No Datum chosen ({locate.config_path()} is missing): run `lite-step datum setup`.")
        return EXIT_UNAVAILABLE
    print(json.dumps(d.to_json(), indent=2))
    problems = usable(d)
    for p in problems:
        print(f"  cannot render: {p}")
    if not problems:
        print("  ready to render")
    return EXIT_UNAVAILABLE if problems else EXIT_OK


# ── render ───────────────────────────────────────────────────────────────────


def _render_cmd(a: argparse.Namespace) -> int:
    ifc = Path(a.ifc).expanduser().resolve()
    if not ifc.is_file() or ifc.suffix.lower() != ".ifc":
        print(f"error: {a.ifc} is not an .ifc file (compile the model first: lite-step output.py)", file=sys.stderr)
        return EXIT_UNAVAILABLE
    try:
        d = locate.read_config()
    except DatumError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    if d is None:
        if sys.stdin.isatty():
            print("Lite-STEP renders with Ginnung Datum, and none is chosen yet.")
            d = setup(ask_terminal)
        if d is None:
            print("error: no Datum to render with: run `lite-step datum setup`", file=sys.stderr)
            return EXIT_UNAVAILABLE
    problems = usable(d)
    if problems:
        print("error: the chosen Datum cannot render:\n  " + "\n  ".join(problems), file=sys.stderr)
        return EXIT_UNAVAILABLE

    out_dir = Path(a.out).expanduser().resolve() if a.out else ifc.parent
    argv = [sys.executable, str(DRIVER), "--datum", str(d.path), "--godot", str(d.godot), "--ifc", str(ifc),
            "--out", str(out_dir), "--size", str(a.size), "--sides", *a.sides]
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
    print(f"Rendered {ifc.name} with Datum ({report['elements']} elements, {report['triangles']} triangles):")
    for v in report["views"]:
        # A capture lists at most 100 elements (native-control maxElements), closest first.
        seen = f"{v['elements']}" if v["elements"] < 100 else "100 or more"
        print(f"  {Path(v['file']).name}: {SIDE_LABELS.get(v['side'], v['side'])}; {seen} elements in view")
    return EXIT_OK


def render_parser(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("ifc", help="the compiled model (.ifc)")
    ap.add_argument("--out", help="folder for the PNGs (default: next to the IFC)")
    ap.add_argument("--size", type=int, default=1024, help="width and height in pixels (default 1024)")
    ap.add_argument("--sides", nargs="+", choices=SIDES, default=list(SIDES), help="the views (default: all six)")
    ap.set_defaults(fn=_render_cmd)
    return ap


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="lite-step datum", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="setup|status|render")
    s = sub.add_parser("setup", help="choose the Datum to use")
    s.add_argument("--source", help="a local Datum source (a clone of ginnung-tech/datum-source)")
    s.add_argument("--godot", help="the Godot build the source runs on (default $GODOT_BIN)")
    s.add_argument("--download", choices=["headless", "app"], help="download this build from Datum's releases")
    s.add_argument("--none", action="store_true", help="work without Datum (what needs it then refuses)")
    s.set_defaults(fn=_setup_cmd)
    sub.add_parser("status", help="which Datum is chosen, and whether it can render").set_defaults(fn=_status_cmd)
    render_parser(sub.add_parser("render", help="render a model's views with Datum"))
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except DatumError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_UNAVAILABLE
