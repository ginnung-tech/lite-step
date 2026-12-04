# SPDX-License-Identifier: Apache-2.0
"""What a project's solver needs beside its own files (sim-solver 1.7): the packages of a Python
solver, installed by ``uv`` into an environment kept by their bytes; a Rust or C# solver, built by
``cargo`` or ``dotnet`` into a folder kept by its sources' bytes (1.10); and the outside programs a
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
import tempfile
import time
import tomllib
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
#: What a started solver, and a program asked for its version, inherit from this process's
#: environment. Nothing else: no token reaches them.
ENV_PASSED = ("PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME",
              "USERPROFILE", "APPDATA", "LOCALAPPDATA", "LANG", "LC_ALL", "NUMBER_OF_PROCESSORS",
              "PROCESSOR_ARCHITECTURE", "CUDA_VISIBLE_DEVICES")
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
    # uv runs in the solver's folder: a relative path would mean one place to it and another here.
    envs_dir = envs_dir.resolve()
    key = env_key(solver_folder)
    if key is None:
        raise SimError("run.env", "a uv solver keeps a pyproject.toml or a requirements.txt in its folder: neither is there")
    env = envs_dir / key

    def made() -> bool:
        return (env / ".ready").is_file() and python_of(env).is_file()

    if made():
        return env
    uv = find_uv()
    envs_dir.mkdir(parents=True, exist_ok=True)
    # An environment is made where it stays: the commands its packages install name their Python by
    # its full path, and would not start from a folder that was renamed. So one run makes it at a
    # time (a folder is the lock), and it counts only once `.ready` is written.
    lock = envs_dir / f".making-{key}"
    waited_from = time.monotonic()
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if made():
                return env
            try:
                age = time.time() - lock.stat().st_mtime
            except OSError:
                continue                      # it was let go just now
            if age > INSTALL_TIMEOUT_S + 60:  # left by a run that was killed
                shutil.rmtree(lock, ignore_errors=True)
                continue
            if time.monotonic() - waited_from > INSTALL_TIMEOUT_S:
                raise SimError("run.env", f"another run is making this solver's environment and has not finished in {INSTALL_TIMEOUT_S} s") from None
            time.sleep(0.5)
    base = _uv_env(passed)
    try:
        if made():                            # another run finished it while this one waited
            return env
        shutil.rmtree(env, ignore_errors=True)    # half-made before
        try:
            if (solver_folder / "pyproject.toml").is_file() and (solver_folder / "uv.lock").is_file():
                # What the lock says and nothing else; the solver's own folder is not installed.
                _uv(uv, ["sync", "--frozen", "--no-install-project", "--no-dev", "--project", str(solver_folder)], solver_folder,
                    {**base, "UV_PROJECT_ENVIRONMENT": str(env)})
            else:
                _uv(uv, ["venv", str(env)], solver_folder, base)
                listed = "pyproject.toml" if (solver_folder / "pyproject.toml").is_file() else "requirements.txt"
                _uv(uv, ["pip", "install", "--python", str(python_of(env)), "-r", str(solver_folder / listed)], solver_folder, base)
            if not python_of(env).is_file():
                raise SimError("run.env", "uv made an environment with no Python in it")
            (env / ".ready").write_text(key + "\n", encoding="utf-8")
        except BaseException:
            shutil.rmtree(env, ignore_errors=True)
            raise
        return env
    finally:
        shutil.rmtree(lock, ignore_errors=True)


def in_env(env: Path, argv: list[str], environ: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """``argv`` and the solver's environment, started inside ``env``."""
    path_key = next((k for k in environ if k.upper() == "PATH"), "PATH")
    environ = {**environ, path_key: str(scripts_dir(env)) + os.pathsep + environ.get(path_key, ""), "VIRTUAL_ENV": str(env)}
    if argv and argv[0] in ("python", "python3"):
        argv = [str(python_of(env)), *argv[1:]]
    return argv, environ


# --------------------------------------------------------------------------- built solvers

#: The tool that builds a solver of each ``run.env``, where to get it, the variable that may name it,
#: and the file its folder must hold.
BUILD_TOOLS = {"cargo": ("cargo", "https://rustup.rs", "LITE_STEP_CARGO", "Cargo.toml"),
               "dotnet": ("dotnet", "https://dotnet.microsoft.com/download", "LITE_STEP_DOTNET", "*.csproj")}
#: What a build tool may read of the caller's environment beside what a solver gets: its own homes
#: and caches, where it is installed, and how it reaches its package index.
BUILD_PASSED = ("CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "DOTNET_ROOT", "DOTNET_CLI_HOME", "NUGET_PACKAGES",
                "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "HTTP_PROXY", "HTTPS_PROXY",
                "NO_PROXY", "ALL_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "XDG_CACHE_HOME", "XDG_DATA_HOME")
#: The folders each tool's build leaves at the top of a solver's own folder when a person builds it
#: there: never sources (Cargo's ``src/bin/`` is one, and is kept).
BUILD_OUTPUT_DIRS = {"cargo": ("target",), "dotnet": ("bin", "obj")}


def find_build_tool(env_kind: str) -> Path:
    name, get, variable, _marker = BUILD_TOOLS[env_kind]
    named = os.environ.get(variable)
    found = named if named and Path(named).is_file() else shutil.which(name)
    if not found:
        raise SimError("run.env", f"this solver is built by {name}, which is not on PATH (get it at {get}, or name it in {variable})")
    return Path(found)


def _sources(solver_folder: Path, env_kind: str) -> list[tuple[str, Path]]:
    skipped = set(BUILD_OUTPUT_DIRS[env_kind])
    found = []
    for p in solver_folder.rglob("*"):
        rel = p.relative_to(solver_folder)
        if p.is_file() and not p.name.startswith(".") and "__pycache__" not in rel.parts and rel.parts[0] not in skipped:
            found.append((rel.as_posix(), p))
    return sorted(found)


def _build_environ(passed: tuple[str, ...], env_kind: str) -> dict[str, str]:
    """What the build tool is started with: the solver's allow-list and the tool's homes, nothing else
    (no CARGO_PROFILE_* or MSBuild variable changes a build behind its key's back)."""
    keep = {k.upper() for k in passed + BUILD_PASSED}
    environ = {k: v for k, v in os.environ.items() if k.upper() in keep}
    if env_kind == "dotnet":
        environ.update({"DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1"})
    return environ


def build_key(solver_folder: Path, env_kind: str, tool_version: str = "") -> str:
    """What names a solver's build: every source file's path and bytes, the tool and its version, and
    the platform."""
    h = hashlib.sha256(f"{env_kind}-{tool_version}-{sys.platform}-{platform.machine()}".encode("utf-8"))
    for name, path in _sources(solver_folder, env_kind):
        h.update(b"\0" + name.encode("utf-8") + b"\0" + path.read_bytes())
    return h.hexdigest()[:20]


def _tool_version(tool: Path, environ: dict[str, str]) -> str:
    """What ``<tool> --version`` says (Cargo's names its toolchain): another toolchain is another build."""
    try:
        done = subprocess.run([str(tool), "--version"], env=environ, capture_output=True, text=True, errors="replace",
                              stdin=subprocess.DEVNULL, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SimError("run.env", f"could not ask {tool} its version ({exc})") from None
    if done.returncode != 0:
        raise SimError("run.env", f"{tool} --version failed:\n{_tail(done.stdout + done.stderr)}")
    return done.stdout.strip()


def _project_file(solver_folder: Path, env_kind: str) -> Path:
    marker = BUILD_TOOLS[env_kind][3]
    found = sorted(solver_folder.glob(marker))
    if len(found) != 1:
        raise SimError("run.env", f"a {env_kind} solver keeps one {marker} in its folder: {len(found) or 'none'} {'is' if len(found) < 2 else 'are'} there")
    return found[0]


def _program_name(project_file: Path, env_kind: str) -> str:
    """The name the build gives the program: Cargo's package (or its one [[bin]]), the project's AssemblyName."""
    text = project_file.read_text(encoding="utf-8")
    if env_kind == "cargo":
        try:
            doc = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise SimError("Cargo.toml", f"is not TOML ({exc})") from None
        bins = doc.get("bin", [])
        if len(bins) == 1 and bins[0].get("name"):
            return bins[0]["name"]
        name = doc.get("package", {}).get("name")
        if not name:
            raise SimError("Cargo.toml", "names no [package] name")
        return name
    named = re.search(r"<AssemblyName>\s*([^<\s]+)\s*</AssemblyName>", text)
    return named.group(1) if named else project_file.stem


def ensure_build(solver_folder: Path, builds_dir: Path, env_kind: str, passed: tuple[str, ...]) -> dict:
    """The built program of a ``run.env: "cargo"`` or ``"dotnet"`` solver, built the first time and found
    again after: ``{"bin": the program, "dll": the .NET assembly or None}``. The sources are copied
    first, and the build is named by the bytes of that copy and built from it: what is built is what
    its name says, even when a source changes meanwhile. Nothing is written beside the sources."""
    builds_dir = builds_dir.resolve()
    _project_file(solver_folder, env_kind)
    tool = find_build_tool(env_kind)
    environ = _build_environ(passed, env_kind)
    version = _tool_version(tool, environ)
    builds_dir.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".copy-", dir=builds_dir))
    try:
        for rel, path in _sources(solver_folder, env_kind):
            (staged / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, staged / rel)
        project_file = _project_file(staged, env_kind)
        name = _program_name(project_file, env_kind)
        key = build_key(staged, env_kind, version)
        home = builds_dir / key
        exe = ".exe" if os.name == "nt" else ""
        built = ({"bin": home / "target" / "release" / f"{name}{exe}", "dll": None} if env_kind == "cargo"
                 else {"bin": home / "out" / f"{name}{exe}", "dll": home / "out" / f"{name}.dll"})
        product = built["bin" if env_kind == "cargo" else "dll"]

        def made() -> bool:
            return (home / ".ready").is_file() and product.is_file()

        if made():
            return built
        lock = builds_dir / f".making-{key}"
        waited_from = time.monotonic()
        while True:
            try:
                lock.mkdir()
                break
            except FileExistsError:
                if made():
                    return built
                try:
                    age = time.time() - lock.stat().st_mtime
                except OSError:
                    continue
                if age > INSTALL_TIMEOUT_S + 60:
                    shutil.rmtree(lock, ignore_errors=True)
                    continue
                if time.monotonic() - waited_from > INSTALL_TIMEOUT_S:
                    raise SimError("run.env", f"another run is building this solver and has not finished in {INSTALL_TIMEOUT_S} s") from None
                time.sleep(0.5)
        try:
            if made():
                return built
            shutil.rmtree(home, ignore_errors=True)
            try:
                home.mkdir()
                src = home / "src"
                staged.rename(src)
                if env_kind == "cargo":
                    argv = [str(tool), "build", "--release", "--target-dir", str(home / "target")]
                else:
                    argv = [str(tool), "publish", str(src / project_file.name), "-c", "Release", "-o", str(home / "out"), "--nologo"]
                try:
                    done = subprocess.run(argv, cwd=str(src), env=environ, capture_output=True, text=True, errors="replace",
                                          stdin=subprocess.DEVNULL, timeout=INSTALL_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    raise SimError("run.env", f"{env_kind} did not build the solver in {INSTALL_TIMEOUT_S} s") from None
                except OSError as exc:
                    raise SimError("run.env", f"could not start {tool} ({exc})") from exc
                if done.returncode != 0:
                    raise SimError("run.env", f"{' '.join(argv[1:2])} failed for this solver:\n{_tail(done.stdout + done.stderr)}")
                if not product.is_file():
                    raise SimError("run.env", f"{env_kind} built the solver but left no {product.name}: the program is named by "
                                              "Cargo.toml's package (or its one [[bin]]) or the project's AssemblyName")
                (home / ".ready").write_text(key + "\n", encoding="utf-8")
            except BaseException:
                shutil.rmtree(home, ignore_errors=True)
                raise
            return built
        finally:
            shutil.rmtree(lock, ignore_errors=True)
    finally:
        shutil.rmtree(staged, ignore_errors=True)


# --------------------------------------------------------------------------- outside programs

def program_variable(name: str) -> str:
    return "LITE_STEP_PROGRAM_" + re.sub(r"[.-]", "_", name).upper()


def _where(entry: dict) -> str:
    return f" (get it at {entry['get']})" if entry.get("get") else ""


def find_program(entry: dict, index: int) -> dict:
    """One entry of ``requires``, found on this computer: ``{"program", "path", "version", "identity"}``.
    Refused at ``requires[index]`` when it is not there or its version does not fit. ``identity`` is
    what a run is kept by: the version when one is asked for, else the file that was found (its size
    and when it was written), so a program that was replaced is never answered with an old result."""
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
                                  timeout=VERSION_TIMEOUT_S, check=False,
                                  env={k: v for k, v in os.environ.items() if k.upper() in ENV_PASSED})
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
    if version is None:
        try:
            held = os.stat(found)
        except OSError as exc:
            raise SimError(at, f"could not read '{name}' ({exc})") from exc
        identity = f"file:{held.st_size}:{held.st_mtime_ns}"
    else:
        identity = version
    return {"program": name, "path": found, "version": version, "identity": identity}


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
        if record["run"]["env"] in BUILD_TOOLS:
            _program_name(_project_file(solver_folder, record["run"]["env"]), record["run"]["env"])
            find_build_tool(record["run"]["env"])
    except SimError as exc:
        return f"{exc.path}: {exc.reason}"
    return None
