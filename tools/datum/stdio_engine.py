"""Start a Datum engine of our own and talk to it over its standard input and output.

Used by ``lite-step render`` (``drive.py``) and the survey's Datum sensor. Both start an engine only they
talk to, so it needs no network port: an agent's sandbox may refuse loopback sockets (a Codex trial on
Windows did, 2026-12-06), and pipes always work. The engine still opens its window (render mode: captures
and ``sense`` need one) and quits when its standard input closes; ``stop`` waits for that, then stops this
process by its own handle, never anything by name.

This file imports nothing from Lite-STEP: ``drive.py`` runs with the Datum source first on ``sys.path``
(Datum has a ``tools`` package of its own) and imports it as a plain module from this folder. The Datum
client (``ginnung_native``) and its ``launch`` module are passed in.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

# The oldest Datum protocol Lite-STEP drives: 0.26 brought `sense` and survey cameras taken exactly.
MIN_PROTOCOL = (0, 26)


def stale_source(gn: Any, source: Path) -> Optional[str]:
    """Why the Datum source's client is too old for Lite-STEP, or None. A source that has not been pulled
    keeps working at its own version, so this is said by name instead of failing later."""
    version = gn.PROTOCOL
    if gn.parse_protocol(version) >= MIN_PROTOCOL:
        return None
    want = ".".join(map(str, MIN_PROTOCOL))
    return (f"the Datum source at {source} speaks native-control {version}; Lite-STEP needs {want} or newer: "
            f"pull it (git -C {source} pull)")


def start(gn: Any, launch: Any, *, out_dir: Path, log_dir: Path, model: Optional[Path] = None,
          renderer: str = "forward_plus", timeout: float = 600.0, extra: Optional[list] = None) -> Any:
    """The engine started windowed with ``-- --control stdio``, its hello done; returns Datum's Client.
    Godot's log goes to ``log_dir/engine.log``, its stderr to ``log_dir/engine-stderr.log``. An engine
    that refuses the hello is stopped before the error is raised."""
    launch.ensure_imported()
    log_dir.mkdir(parents=True, exist_ok=True)
    argv = [launch.godot_bin(), "--path", str(launch.ENGINE_DIR), *launch.RENDERERS[renderer],
            "--log-file", str(log_dir / "engine.log"), "--", "--control", "stdio", "--out", str(out_dir)]
    if model is not None:
        argv += ["--model", str(model)]
    argv += list(extra or [])                                # more engine flags (a project's builder)
    env = engine_env(log_dir / "engine-home")
    with open(log_dir / "engine-stderr.log", "wb") as err:  # the child keeps its own handle
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env)
    try:
        # connect_stdio starts the process itself and loses it when the hello fails; the transport is
        # built here instead so a refused engine can still be stopped by its handle.
        return gn.Client(gn.client._StdioTransport(proc), "script", gn.client.CLIENT_NAME, timeout)
    except BaseException:
        _end(proc)
        raise


def engine_env(home: Path, environ: Optional[dict] = None, windows: bool = os.name == "nt") -> Optional[dict]:
    """The environment for an engine of our own: None (this process's own) when the engine's default places can
    be written, else a copy that moves the unwritable ones under ``home``.

    The engine writes two places outside its work folder: Godot's user folder (``%APPDATA%\\Godot`` on Windows,
    ``$XDG_DATA_HOME/godot`` elsewhere), where the project builder leaves its result and log, and the project
    cache (``GINNUNG_NATIVE_CACHE``, else ``%LOCALAPPDATA%\\ginnung-native`` or ``$XDG_CACHE_HOME/ginnung-native``).
    An agent's sandbox may refuse both (a Codex trial did, 2026-12-12: ``datum slides`` failed with "the project
    builder exited 1 without a result"). The cache moved there is the run's own and is rebuilt next time."""
    env = dict(os.environ if environ is None else environ)
    home_dir = Path(env.get("USERPROFILE" if windows else "HOME") or home)  # no home known: ours
    if windows:
        user = ("APPDATA", Path(env.get("APPDATA") or home_dir / "AppData" / "Roaming"), "Godot")
        cache = ("LOCALAPPDATA", Path(env.get("LOCALAPPDATA") or home_dir / "AppData" / "Local"), "ginnung-native")
    else:
        user = ("XDG_DATA_HOME", Path(env.get("XDG_DATA_HOME") or home_dir / ".local" / "share"), "godot")
        cache = ("XDG_CACHE_HOME", Path(env.get("XDG_CACHE_HOME") or home_dir / ".cache"), "ginnung-native")
    moved = False
    if not _writable(user[1] / user[2]):
        env[user[0]] = str(home / "data")
        moved = True
    if env.get("GINNUNG_NATIVE_CACHE"):
        if not _writable(Path(env["GINNUNG_NATIVE_CACHE"])):
            env["GINNUNG_NATIVE_CACHE"] = str(home / "cache")
            moved = True
    elif not _writable(cache[1] / cache[2]):
        env["GINNUNG_NATIVE_CACHE"] = str(home / "cache")
        moved = True
    return env if moved else None


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        os.rmdir(tempfile.mkdtemp(dir=folder, prefix=".probe-"))
        return True
    except OSError:
        return False


def client(source: Path) -> tuple[Any, Any]:
    """The Datum source's own client and its ``launch`` module, for a driver that runs with that source first
    on ``sys.path``. Raises RuntimeError saying why when the source is too old for Lite-STEP."""
    from tools import ginnung_native as gn  # the Datum source's `tools`, never Lite-STEP's
    from tools.ginnung_native import launch

    stale = stale_source(gn, source)
    if stale:
        raise RuntimeError(stale)
    return gn, launch


def driven(prefix: str, body: Callable[[Path, list], dict]) -> int:
    """Run a driver's ``body(work, engines)`` in a work folder of its own and print its one JSON line.

    ``body`` appends every engine it starts to ``engines`` and returns the fields of its reply. Printed last
    on stdout: ``{"ok": true, ...reply}`` (exit 0), or ``{"ok": false, "error", "engineLog"}`` (exit 3) with
    the end of the engine's log. Either way the engines are stopped and the work folder removed.
    """
    work = Path(tempfile.mkdtemp(prefix=prefix))
    engines: list = []
    try:
        print(json.dumps({"ok": True, **body(work, engines)}), flush=True)
        return 0
    except Exception as e:  # noqa: BLE001
        # Every failure is reported to the caller, by its message.
        log = work / "engine.log"
        tail = log.read_text(encoding="utf-8", errors="replace")[-3000:] if log.is_file() else ""
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}", "engineLog": tail}), flush=True)
        return 3
    finally:
        for engine in engines:
            stop(engine)
        shutil.rmtree(work, ignore_errors=True)


def stop(client: Any) -> None:
    """Close the engine's standard input (it quits on that), then make sure its process is gone."""
    proc = client._t.proc
    try:
        client.close()
    finally:
        _end(proc)


def _end(proc: subprocess.Popen) -> None:
    if proc.stdin and not proc.stdin.closed:
        try:
            proc.stdin.close()
        except OSError:
            pass
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)
