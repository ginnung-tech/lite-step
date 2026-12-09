"""Ginnung from Blender: the computer's sign-in and a project's model, with no web page connected.

No ``bpy`` here, so the tests run it under plain Python (lite_step/tests/test_tools_blender_ginnung.py).

**The sign-in is the computer's**, shared with the terminal and VS Code (spec signed-in-everywhere,
"One sign-in per computer"). Blender's Python has no keychain module, so it never reads the token
store itself: it runs lite-step's auth tool (``tools/auth/cli.py``, by path: ``python -m lite_step`` would first import the
compiler, about 1.2 s) the way VS Code does. Which Python and which
lite-step: ``GINNUNG_AUTH_PYTHON`` / ``GINNUNG_LITE_STEP`` when set, else ``~/.ginnung/lite-step.json``,
which every ``lite-step auth login`` writes.

**A project's model** comes over the Documents API (contract models): the project list, the
project's documents (each with its head version), and the head's download, which the edge streams.
A model of a project is the ``ginnung`` document when there is one (the model Gróa builds), else the
newest IFC document.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

KIND = "blender"
TIMEOUT_S = 30            # one API call; a download gets DOWNLOAD_TIMEOUT_S
DOWNLOAD_TIMEOUT_S = 300
MAX_MODEL_BYTES = 100 * 1024 * 1024   # the models contract's request cap
PROJECT_ID_RE = re.compile(r"^P\d{4,}$")
_CONTROL = re.compile(r"[\x00-\x1f]")


class GinnungError(Exception):
    """Something the person should read; never holds a token."""


class NotSignedIn(GinnungError):
    """No sign-in on this computer, or Ginnung refused it (``refused``: it is forgotten now)."""

    def __init__(self, message: str, refused: bool = False):
        super().__init__(message)
        self.refused = refused


@dataclass(frozen=True)
class Runner:
    python: str
    lite_step_path: str


@dataclass(frozen=True)
class SignedInToken:
    api: str
    token: str
    expires_at: Optional[str]


@dataclass(frozen=True)
class Project:
    project_id: str
    name: str


@dataclass(frozen=True)
class Model:
    project_id: str
    document_id: str
    title: str
    version_index: int
    download_url: str
    size_in_bytes: Optional[int]


def config_dir(env=None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("GINNUNG_CONFIG_DIR") or Path.home() / ".ginnung")


def _valid_runner(python, lite_step_path) -> Optional[Runner]:
    if not isinstance(python, str) or not isinstance(lite_step_path, str):
        return None
    p, l = python.strip(), lite_step_path.strip()
    if not p or not l or _CONTROL.search(p) or _CONTROL.search(l):
        return None
    if not (Path(l) / "tools" / "auth" / "store.py").is_file():
        return None
    return Runner(p, l)


def resolve_runner(env=None) -> Optional[Runner]:
    """How to run ``lite-step auth``; None when this computer has never signed in with lite-step."""
    env = os.environ if env is None else env
    if env.get("GINNUNG_AUTH_PYTHON") or env.get("GINNUNG_LITE_STEP"):
        return _valid_runner(env.get("GINNUNG_AUTH_PYTHON") or "python", env.get("GINNUNG_LITE_STEP"))
    try:
        doc = json.loads((config_dir(env) / "lite-step.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return _valid_runner(doc.get("python"), doc.get("liteStepPath")) if isinstance(doc, dict) else None


NO_RUNNER = ("Lite-STEP is not set up on this computer: run `lite-step auth login` once in a terminal "
             "(it records where lite-step is), or set GINNUNG_LITE_STEP")


def _env(runner: Runner) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = runner.lite_step_path
    env["PYTHONIOENCODING"] = "utf-8"
    # Blender's own Python settings must not reach the child's interpreter.
    for k in ("PYTHONHOME", "PYTHONSTARTUP", "PYTHONNOUSERSITE"):
        env.pop(k, None)
    return env


API_RE = re.compile(r"^(staging|production|https://[A-Za-z0-9.-]+(:\d{1,5})?(/[A-Za-z0-9._~/-]*)?)$")
COMMANDS = ("login", "logout", "status", "token", "refused", "verify")


def check_api(api: Optional[str]) -> Optional[str]:
    """``staging``, ``production`` or an https address; anything else (a flag, a space) is refused."""
    if api is None or api == "":
        return None
    if not API_RE.match(api):
        raise GinnungError(f"not a Ginnung API: {api[:80]!r} (staging, production or an https address)")
    return api


def check_name(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    name = name.strip()
    if not name or len(name) > 64 or _CONTROL.search(name):
        raise GinnungError("the computer's name must be 1 to 64 characters, without control characters")
    return name


def _args(command: str, api: Optional[str], extra=()) -> list:
    """lite-step's arguments. Values go as ``--api=…`` so none can be read as a flag of its own."""
    if command not in COMMANDS:
        raise GinnungError(f"unknown lite-step auth command {command!r}")
    api = check_api(api)
    return [command, *([f"--api={api}"] if api else []), *extra]


def _cli(runner: Runner) -> str:
    """lite-step's auth tool, run by path (``python -m lite_step`` imports the compiler first, about 1.2 s)."""
    return os.path.join(runner.lite_step_path, "tools", "auth", "cli.py")


def _said(stderr: str, fallback: str) -> str:
    lines = [l for l in (stderr or "").strip().splitlines() if l.strip()]
    return re.sub(r"^error:\s*", "", lines[-1]) if lines else fallback


def _run(runner: Runner, args: list, *, stdin: Optional[str] = None, timeout: float = 60):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.run([runner.python, _cli(runner), *args], cwd=runner.lite_step_path, env=_env(runner), input=stdin,
                              capture_output=True, text=True, encoding="utf-8", timeout=timeout,
                              creationflags=flags)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GinnungError(f"lite-step auth could not be run ({runner.python}): {exc}") from None


def signed_in_token(runner: Runner, api: Optional[str] = None) -> SignedInToken:
    """The computer's token (renewed by lite-step once a day old). NotSignedIn when there is none."""
    r = _run(runner, _args("token", api))
    if r.returncode == 3:
        raise NotSignedIn(_said(r.stderr, "not signed in"))
    if r.returncode == 4:
        raise NotSignedIn(_said(r.stderr, "Ginnung refused this computer's sign-in"), refused=True)
    if r.returncode != 0:
        raise GinnungError(f"lite-step auth could not be run ({runner.python}): {_said(r.stderr, f'exit {r.returncode}')}")
    try:
        doc = json.loads(r.stdout)
    except ValueError:
        raise GinnungError("lite-step auth token answered something that is not JSON") from None
    if not isinstance(doc, dict) or not doc.get("token") or not doc.get("api"):
        raise GinnungError("lite-step auth token answered without a token or an API")
    return SignedInToken(doc["api"], doc["token"], doc.get("expiresAt"))


def status(runner: Runner, api: Optional[str] = None) -> dict:
    """``lite-step auth status --json``: ``{api, signedIn, email?, deviceName?, expiresAt?}``."""
    r = _run(runner, _args("status", api, ["--json"]), timeout=30)
    if r.returncode != 0:
        raise GinnungError(_said(r.stderr, f"lite-step auth status failed (exit {r.returncode})"))
    try:
        doc = json.loads(r.stdout)
    except ValueError:
        raise GinnungError("lite-step auth status answered something that is not JSON") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("signedIn"), bool):
        raise GinnungError("lite-step auth status answered without signedIn")
    return doc


def verify_ticket(runner: Runner, api: str, ticket: str, nonce: str, timeout: float = 5.0) -> dict:
    """``lite-step auth verify``: whether a ticket a local program brought to Blender's bridge is this account's, for
    the nonce Blender handed out (local-bridge 2.0). ``{sameUser: True, device: {kind, name}}`` or ``{sameUser: False,
    reason}``. NotSignedIn when this computer is not signed in to ``api`` (or Ginnung refused its sign-in); GinnungError
    when it could not be checked. Values go as ``--name=value``: a URL-safe nonce may begin with "-"."""
    r = _run(runner, _args("verify", api, [f"--ticket={ticket}", f"--nonce={nonce}"]), timeout=timeout)
    if r.returncode in (3, 4):
        raise NotSignedIn(_said(r.stderr, "not signed in"), refused=r.returncode == 4)
    if r.returncode != 0:
        raise GinnungError(_said(r.stderr, f"lite-step auth verify failed (exit {r.returncode})"))
    try:
        doc = json.loads(r.stdout)
    except ValueError:
        raise GinnungError("lite-step auth verify answered something that is not JSON") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("sameUser"), bool):
        raise GinnungError("lite-step auth verify answered without sameUser")
    return doc


def report_refused(runner: Runner, api: str, token: str) -> bool:
    """Ginnung answered 401: lite-step forgets the token when it is this computer's. Never raises."""
    try:
        r = _run(runner, _args("refused", api), stdin=token, timeout=20)
        return r.returncode == 0 and json.loads(r.stdout).get("forgotten") is True
    except (GinnungError, ValueError, AttributeError):
        return False


def sign_out(runner: Runner, api: Optional[str] = None) -> tuple:
    """(was signed in, warning or None)."""
    r = _run(runner, _args("logout", api), timeout=30)
    if r.returncode != 0:
        raise GinnungError(_said(r.stderr, f"lite-step auth logout failed (exit {r.returncode})"))
    warning = next((l[len("warning: "):] for l in r.stderr.splitlines() if l.startswith("warning: ")), None)
    return r.stdout.startswith("Signed out"), warning


class SignIn:
    """``lite-step auth login --kind blender --json`` in the background. Blender polls ``code``/``done``
    from a timer: nothing here touches ``bpy`` from the reading thread."""

    def __init__(self, runner: Runner, api: Optional[str] = None, name: Optional[str] = None, popen=subprocess.Popen):
        name = check_name(name)
        extra = ["--json", "--no-browser", f"--kind={KIND}", *([f"--name={name}"] if name else [])]
        try:
            self._proc = popen([runner.python, _cli(runner), *_args("login", api, extra)], cwd=runner.lite_step_path,
                               env=_env(runner), stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                               text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            raise GinnungError(f"lite-step auth could not be run ({runner.python}): {exc}") from None
        self.code: Optional[tuple] = None          # (userCode, verificationUri)
        self.signed_in: Optional[dict] = None
        self.error: Optional[str] = None
        self.done = False
        self._cancelled = False
        threading.Thread(target=self._read, daemon=True).start()

    def _event(self, line: str) -> None:
        try:
            ev = json.loads(line)
        except ValueError:
            return
        kind = ev.get("event") if isinstance(ev, dict) else None
        if kind == "code" and isinstance(ev.get("userCode"), str) and isinstance(ev.get("verificationUri"), str):
            self.code = (ev["userCode"], ev["verificationUri"])
        elif kind == "signed-in":
            self.signed_in = ev
        elif kind == "error":
            self.error = str(ev.get("message") or "sign-in failed")

    def _read(self) -> None:
        try:
            for line in self._proc.stdout:
                self._event(line)
            stderr = self._proc.stderr.read() if self._proc.stderr else ""
            code = self._proc.wait()
            if self.signed_in is None and self.error is None:
                self.error = "cancelled" if self._cancelled else _said(stderr, f"lite-step auth login ended (exit {code})")
        except Exception as exc:  # the reading thread must always end with done set
            self.error = self.error or f"sign-in failed: {exc}"
        finally:
            self.done = True

    def cancel(self) -> None:
        self._cancelled = True
        if self._proc.poll() is None:
            self._proc.terminate()


# ── The API ──────────────────────────────────────────────────────────────────────────────────────

class Refused(GinnungError):
    """401: the token is expired or revoked."""


def _https(url: str) -> str:
    if urllib.parse.urlsplit(url).scheme != "https":
        raise GinnungError(f"refusing a non-https address: {url[:80]}")
    return url


def _get(url: str, token: str, *, timeout: float = TIMEOUT_S, opener=urllib.request.urlopen):
    req = urllib.request.Request(_https(url), headers={"Authorization": f"Bearer {token}", "Accept": "application/json",
                                                        "User-Agent": "lite-step-blender"})
    try:
        return opener(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise Refused("Ginnung refused this computer's sign-in (expired or revoked in Connected apps)") from None
        try:
            message = json.loads(exc.read().decode("utf-8", "replace")).get("message")
        except Exception:
            message = None
        raise GinnungError(f"Ginnung answered {exc.code}" + (f": {message}" if message else "")) from None
    except OSError as exc:  # URLError is an OSError
        raise GinnungError(f"Ginnung could not be reached: {getattr(exc, 'reason', exc)}") from None


def _get_json(url: str, token: str, opener=urllib.request.urlopen) -> dict:
    with _get(url, token, opener=opener) as resp:
        raw = resp.read()
    if not raw:
        # A token the API does not accept at all is answered with nothing (edge-origin-lock).
        raise Refused("Ginnung answered nothing: this computer's sign-in is not accepted here")
    try:
        doc = json.loads(raw)
    except ValueError:
        raise GinnungError("Ginnung answered something that is not JSON") from None
    if not isinstance(doc, dict):
        raise GinnungError("Ginnung answered JSON that is not an object")
    return doc


def list_projects(api: str, token: str, opener=urllib.request.urlopen) -> list:
    doc = _get_json(f"{api.rstrip('/')}/cde/ginnung/1.0/projects", token, opener)
    rows = doc.get("projects")
    if not isinstance(rows, list):
        raise GinnungError("Ginnung's project list has no projects")
    out = []
    for row in rows:
        pid = row.get("project_id") if isinstance(row, dict) else None
        if isinstance(pid, str) and PROJECT_ID_RE.match(pid):
            name = row.get("name")
            out.append(Project(pid, name if isinstance(name, str) and name.strip() else pid))
    return out


def project_model(api: str, token: str, project_id: str, opener=urllib.request.urlopen) -> Optional[Model]:
    """The project's model: its ``ginnung`` document, else its newest IFC. None: the project has no model yet."""
    if not PROJECT_ID_RE.match(project_id):
        raise GinnungError(f"not a project id: {project_id!r}")
    doc = _get_json(f"{api.rstrip('/')}/cde/ginnung/1.0/projects/{project_id}/documents", token, opener)
    rows = doc.get("documents")
    if not isinstance(rows, list):
        raise GinnungError("Ginnung's document list has no documents")
    docs = [d for d in rows if isinstance(d, dict) and isinstance(d.get("head"), dict)]
    if not docs:
        return None
    ginnung = [d for d in docs if d.get("origin") == "ginnung"]
    pick = ginnung[0] if ginnung else max(docs, key=lambda d: str(d.get("modified_date") or ""))
    head = pick["head"]
    url = ((head.get("links") or {}).get("document_version_download") or {}).get("url")
    index = head.get("version_index", pick.get("head_index"))
    if not isinstance(url, str) or not isinstance(index, int):
        raise GinnungError(f"the model {pick.get('document_id')} has no download link")
    size = (head.get("file_description") or {}).get("size_in_bytes")
    return Model(project_id, str(pick.get("document_id")), str(pick.get("title") or "model"), index,
                 url, size if isinstance(size, int) else None)


def download_model(model: Model, token: str, dest_dir: Path, opener=urllib.request.urlopen) -> Path:
    """Write the model's IFC under ``dest_dir`` (written whole, then renamed) and return its path."""
    if model.size_in_bytes is not None and model.size_in_bytes > MAX_MODEL_BYTES:
        raise GinnungError(f"the model is {model.size_in_bytes // (1024 * 1024)} MB; the limit is 100 MB")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", model.title).strip("-.")[:60] or "model"
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / f"{model.project_id}-{safe}-v{model.version_index}.ifc"
    part = target.with_suffix(".ifc.part")
    total = 0
    with _get(model.download_url, token, timeout=DOWNLOAD_TIMEOUT_S, opener=opener) as resp, open(part, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_MODEL_BYTES:
                f.close()
                part.unlink(missing_ok=True)
                raise GinnungError("the model is over 100 MB")
            f.write(chunk)
    with open(part, "rb") as f:
        head = f.read(64)
    if not head.startswith(b"ISO-10303-21"):
        part.unlink(missing_ok=True)
        raise GinnungError("the download is not an IFC file")
    os.replace(part, target)
    return target


def cache_dir(env=None) -> Path:
    return config_dir(env) / "blender" / "models"


def with_token(runner: Runner, api: Optional[str], call: Callable[[SignedInToken], object]):
    """Run ``call`` with the computer's token; on a refusal let lite-step forget it and say so."""
    tok = signed_in_token(runner, api)
    try:
        return call(tok)
    except Refused:
        forgotten = report_refused(runner, tok.api, tok.token)
        raise NotSignedIn("Ginnung refused this computer's sign-in (revoked in Connected apps, or expired)"
                          + (", so it is forgotten here: sign in again" if forgotten else ""), refused=True) from None


if __name__ == "__main__":  # pragma: no cover - a manual check: python tools/blender/ginnung.py [api]
    r = resolve_runner()
    if r is None:
        sys.exit(NO_RUNNER)
    api_arg = sys.argv[1] if len(sys.argv) > 1 else None
    projects = with_token(r, api_arg, lambda t: (t.api, list_projects(t.api, t.token)))
    print(projects)
