# SPDX-License-Identifier: Apache-2.0
"""What a project's solver needs beside its own files (sim-solver 1.7): the packages of a Python
solver, installed by ``uv`` into an environment kept by their bytes, and the outside programs a
person installs themselves.

Nothing here is used by a built-in solver.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from tools.sim.records import SimError, version_fits

#: the files that say what a solver's environment holds, in the order they are hashed
ENV_FILES = ("pyproject.toml", "uv.lock", "requirements.txt")
UV_GET = "https://docs.astral.sh/uv/getting-started/installation/"
#: what uv itself may read of the caller's environment, beside what a solver gets: where it keeps
#: its cache and its Pythons, and how it reaches the package index
UV_PASSED = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "XDG_CACHE_HOME",
             "XDG_DATA_HOME", "PROGRAMDATA")
INSTALL_TIMEOUT_S = 1800
VERSION_TIMEOUT_S = 20
_DOTTED = re.compile(r"\d+(?:\.\d+)+")


def _tail(text: str, lines: int = 25) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


def find_uv() -> Path:
    named = os.environ.get("LITE_STEP_UV")
    found = named if named and Path(named).is_file() else shutil.which("uv")
    if not found:
        raise SimError("run.env", f"this solver's packages are installed by uv, which is not on PATH (get it at {UV_GET}, "
                                  "or name it in LITE_STEP_UV)")
    return Path(found)


def env_key(solver_folder: Path) -> Optional[str]:
    """What names a solver's environment: the bytes of the files that say what it holds, and the
    platform. None when the folder has neither a ``pyproject.toml`` nor a ``requirements.txt``."""
    held = [name for name in ENV_FILES if (solver_folder / name).is_file()]
    if "pyproject.toml" not in held and "requirements.txt" not in held:
        return None
    h = hashlib.sha256(f"{sys.platform}-{platform.machine()}".encode("utf-8"))
    for name in held:
        h.update(b"\0" + name.encode("utf-8") + b"\0" + (solver_folder / name).read_bytes())
    return h.hexdigest()[:20]


def scripts_dir(env: Path) -> Path:
    return env / ("Scripts" if os.name == "nt" else "bin")


def python_of(env: Path) -> Path:
    return scripts_dir(env) / ("python.exe" if os.name == "nt" else "python")


def _uv_env(passed: tuple[str, ...]) -> dict[str, str]:
    keep = {k.upper() for k in passed + UV_PASSED}
    return {k: v for k, v in os.environ.items() if k.upper() in keep or k.upper().startswith("UV_")}


def _uv(uv: Path, args: list[str], cwd: Path, env: dict[str, str]) -> None:
    try:
        done = subprocess.run([str(uv), *args], cwd=str(cwd), env=env, capture_output=True, text=True, errors="replace",
                              stdin=subprocess.DEVNULL, timeout=INSTALL_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise SimError("run.env", f"uv {args[0]} did not finish in {INSTALL_TIMEOUT_S} s") from None
    except OSError as exc:
        raise SimError("run.env", f"could not start uv ({exc})") from exc
    if done.returncode != 0:
        raise SimError("run.env", f"uv {' '.join(args[:2])} failed:\n{_tail(done.stdout + done.stderr)}")


def ensure_env(solver_folder: Path, envs_dir: Path, passed: tuple[str, ...]) -> Path:
    """The environment of a ``run.env: "uv"`` solver: made the first time, found again after."""
    key = env_key(solver_folder)
    if key is None:
        raise SimError("run.env", "a uv solver keeps a pyproject.toml or a requirements.txt in its folder: neither is there")
    env = envs_dir / key
    if (env / ".ready").is_file() and python_of(env).is_file():
        return env
    uv = find_uv()
    envs_dir.mkdir(parents=True, exist_ok=True)
    making = envs_dir / f".making-{key}-{os.getpid()}"
    shutil.rmtree(making, ignore_errors=True)
    base = _uv_env(passed)
    try:
        if (solver_folder / "pyproject.toml").is_file() and (solver_folder / "uv.lock").is_file():
            # What the lock says and nothing else; the solver's own folder is not installed.
            _uv(uv, ["sync", "--frozen", "--no-install-project", "--no-dev", "--project", str(solver_folder)], solver_folder,
                {**base, "UV_PROJECT_ENVIRONMENT": str(making)})
        else:
            _uv(uv, ["venv", str(making)], solver_folder, base)
            listed = "pyproject.toml" if (solver_folder / "pyproject.toml").is_file() else "requirements.txt"
            _uv(uv, ["pip", "install", "--python", str(python_of(making)), "-r", str(solver_folder / listed)], solver_folder, base)
        if not python_of(making).is_file():
            raise SimError("run.env", "uv made an environment with no Python in it")
        (making / ".ready").write_text(key + "\n", encoding="utf-8")
        if env.exists():                      # half-made before, or made by another run meanwhile
            if (env / ".ready").is_file() and python_of(env).is_file():
                return env
            shutil.rmtree(env, ignore_errors=True)
        try:
            making.rename(env)
        except OSError:
            if not ((env / ".ready").is_file() and python_of(env).is_file()):
                raise
        return env
    finally:
        shutil.rmtree(making, ignore_errors=True)


def in_env(env: Path, argv: list[str], environ: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """``argv`` and the solver's environment, started inside ``env``."""
    path_key = next((k for k in environ if k.upper() == "PATH"), "PATH")
    environ = {**environ, path_key: str(scripts_dir(env)) + os.pathsep + environ.get(path_key, ""), "VIRTUAL_ENV": str(env)}
    if argv and argv[0] in ("python", "python3"):
        argv = [str(python_of(env)), *argv[1:]]
    return argv, environ


# --------------------------------------------------------------------------- outside programs

def program_variable(name: str) -> str:
    return "LITE_STEP_PROGRAM_" + re.sub(r"[.-]", "_", name).upper()


def _where(entry: dict) -> str:
    return f" (get it at {entry['get']})" if entry.get("get") else ""


def find_program(entry: dict, index: int) -> dict:
    """One entry of ``requires``, found on this computer: ``{"program", "path", "version"}``.
    Refused at ``requires[index]`` when it is not there or its version does not fit."""
    name, at = entry["program"], f"requires[{index}]"
    named = os.environ.get(program_variable(name))
    if named:
        if not Path(named).is_file():
            raise SimError(at, f"{program_variable(name)} names a file that is not there")
        found: Optional[str] = named
    else:
        found = shutil.which(name)
    if not found:
        raise SimError(at, f"this solver needs the program '{name}', which is not on PATH; install it{_where(entry)}, "
                           f"or name its full path in {program_variable(name)}")
    version = None
    if "version" in entry or "versionArgv" in entry:
        said = entry.get("versionArgv", ["--version"])
        try:
            done = subprocess.run([found, *said], capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL,
                                  timeout=VERSION_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise SimError(at, f"'{name} {' '.join(said)}' did not answer in {VERSION_TIMEOUT_S} s") from None
        except OSError as exc:
            raise SimError(at, f"could not start '{name}' ({exc})") from exc
        printed = done.stdout + done.stderr
        seen = _DOTTED.search(printed)
        if seen is None:
            raise SimError(at, f"'{name} {' '.join(said)}' names no version; it printed: {_tail(printed, 3)[:200] or 'nothing'}")
        version = seen.group(0)
        if "version" in entry and not version_fits(version, entry["version"]):
            raise SimError(at, f"this solver needs '{name}' {entry['version']}; version {version} is installed{_where(entry)}")
    return {"program": name, "path": found, "version": version}


def find_programs(requires: list[dict]) -> list[dict]:
    return [find_program(entry, i) for i, entry in enumerate(requires)]


def ready(record: dict, solver_folder: Path) -> Optional[str]:
    """Why this solver cannot run here, in one line, or None when it can (as far as is known
    without installing anything)."""
    try:
        find_programs(record.get("requires", []))
        if record["run"]["env"] == "uv":
            if env_key(solver_folder) is None:
                raise SimError("run.env", "a uv solver keeps a pyproject.toml or a requirements.txt in its folder: neither is there")
            find_uv()
    except SimError as exc:
        return f"{exc.path}: {exc.reason}"
    return None
