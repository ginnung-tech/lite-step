"""Who a local program is, on Blender's bridge (contract local-bridge 2.0, spec signed-in-everywhere step 7).

A program on this computer (VS Code pushing a compile, ``lite-step blender push``) used to be accepted because it
sent no ``Origin``. Now it proves one of:

- ``ticket``: the same Ginnung account. It asked Ginnung for a ticket naming this computer's device and the nonce in
  Blender's hello; Blender asks Ginnung, with this computer's sign-in, whether it is good (``lite-step auth verify``).
- ``secret``: the same OS user. It read the secret Blender wrote to a file only that user can read.
- ``resume``: it brought a ticket within the last 10 minutes and was handed this.

No ``bpy`` here, and no import of the rest of the add-on, so the tests run it under plain Python and
``lite-step blender push`` (``cli.py``) loads it by path for the client's half.
"""
from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path
from typing import Callable, Optional

#: How long a resume secret is good for.
RESUME_S = 600.0
#: How long a ticket check may take before it counts as not checked.
VERIFY_TIMEOUT_S = 5.0
#: How long this computer's sign-in, read for a hello, is reused (VS Code probes Blender every 8 s).
ACCOUNT_TTL_S = 30.0
#: The close code for a refused proof (as native-control).
REFUSED = 4403
PROOFS = ("ticket", "secret", "resume")
TICKET_RE = re.compile(r"lt_[A-Za-z0-9_-]{43}")
SECRET_RE = re.compile(r"[A-Za-z0-9_-]{43}")
CLIENT_RE = re.compile(r"[\x20-\x7e]{1,64}")
DEVICE_ID_RE = re.compile(r"[A-Za-z0-9_-]{16,64}")


class Refused(Exception):
    """The proof is refused; ``reason`` is the close text (``ticket:<reason>``, ``secret``, ``resume``, ``required``)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Unverified(Exception):
    """A ticket could not be checked (not signed in, no answer): not a judgement on the caller."""


def secret_dir(source: str, home: Optional[Path] = None) -> Path:
    """``~/.ginnung/<source>``; ``GINNUNG_CONFIG_DIR`` in place of ``~/.ginnung`` when set (as ``ginnung.py``)."""
    if home is not None:
        return home / ".ginnung" / source
    return Path(os.environ.get("GINNUNG_CONFIG_DIR") or Path.home() / ".ginnung") / source


def _write_private(path: Path, doc: dict) -> None:
    """Readable by this OS user only: 0600 on POSIX; on Windows the profile's own ACL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f)
    os.replace(tmp, path)


class Listener:
    """The listening side: the secret file, the hello's ``auth`` and ``account``, and checking a client's proof.

    ``account()`` says whether this computer is signed in: ``{"signedIn", "api"?, "deviceId"?}``
    (``lite-step auth status --json``). ``verify(api, ticket, nonce)`` is the verify answer
    (``{"sameUser": True, "device": {...}}`` or ``{"sameUser": False, "reason": ...}``) or raises Unverified.
    Both are slow (a program run, a network call): the server calls them off its event loop.
    """

    def __init__(self, source: str, *, account: Callable[[], dict], verify: Callable[[str, str, str], dict],
                 home: Optional[Path] = None, clock: Callable[[], float] = time.monotonic):
        self.source, self._account, self._verify, self._clock = source, account, verify, clock
        self.dir = secret_dir(source, home)
        self.secret_path: Optional[Path] = None
        self._secret = ""
        self._resumes: dict = {}         # secret -> (until, device)
        self._account_read: Optional[tuple] = None   # (at, account)

    # — the secret file ——————————————————————————————————————————————

    def open(self, port: int) -> Optional[Path]:
        """Write a new secret for this listen. None (and ``required: false``) when it cannot be written."""
        self._secret = secrets.token_urlsafe(32)
        path = self.dir / f"bridge-{port}.json"
        try:
            _write_private(path, {"port": port, "secret": self._secret, "pid": os.getpid()})
        except OSError as exc:
            # Only the reason, never the exception's text: nothing near the secret is logged.
            print(f"Lite-STEP: could not write the local secret file {path} ({exc.strerror or type(exc).__name__}); "
                  "local programs are let in without proof")
            self._secret, self.secret_path = "", None
            return None
        self.secret_path = path
        return path

    def close(self) -> None:
        if self.secret_path is not None:
            try:
                self.secret_path.unlink()
            except OSError:
                pass
        self.secret_path, self._secret = None, ""
        self._resumes.clear()
        self._account_read = None

    @property
    def required(self) -> bool:
        return self.secret_path is not None

    # — the hello ———————————————————————————————————————————————————

    def hello_fields(self) -> tuple:
        """(nonce, the fields a local connection's hello gains). Runs ``account()``: call it off the event loop."""
        nonce = secrets.token_urlsafe(24)
        now = self._clock()
        if self._account_read and now - self._account_read[0] < ACCOUNT_TTL_S:
            acct = self._account_read[1]
        else:
            try:
                acct = self._account() or {}
            except Exception as exc:  # no lite-step on this computer, or it failed: tickets cannot be checked
                print(f"Lite-STEP: this computer's Ginnung sign-in could not be read ({exc}); local programs prove "
                      "themselves with the local secret")
                acct = {}
            self._account_read = (now, acct)
        signed_in = acct.get("signedIn") is True and isinstance(acct.get("api"), str)
        device = acct.get("deviceId") if signed_in and DEVICE_ID_RE.fullmatch(str(acct.get("deviceId", ""))) else None
        account = {"signedIn": bool(signed_in and device)}
        if account["signedIn"]:
            account["api"] = acct["api"]
        auth = {"required": self.required, "nonce": nonce, "device": device,
                "secretFile": str(self.secret_path) if self.secret_path else None}
        return nonce, {"auth": auth, "account": account}

    # — the proof ———————————————————————————————————————————————————

    @staticmethod
    def is_proof_frame(frame) -> bool:
        return isinstance(frame, dict) and frame.get("type") == "status" and frame.get("status") == "connected"

    def check(self, frame, nonce: str, api: Optional[str]) -> dict:
        """The client's ``status: "connected"`` frame → ``verified``; raises Refused. ``api`` is the one the hello
        named (None when not signed in). A ticket check runs ``verify``: call this off the event loop."""
        if not self.is_proof_frame(frame):
            if self.required:
                raise Refused("required")
            return {"by": "none", "device": None, "resume": None}
        given = [k for k in PROOFS if k in frame]
        if len(given) != 1:
            if not given and not self.required:
                return {"by": "none", "device": None, "resume": None}
            raise Refused("required")
        kind, value = given[0], frame[given[0]]
        if not isinstance(value, str):
            raise Refused(kind if kind != "ticket" else "ticket:unknown")
        if kind == "secret":
            if not self._secret or not hmac.compare_digest(value.encode(), self._secret.encode()):
                raise Refused("secret")
            return {"by": "os-user", "device": None, "resume": None}
        if kind == "resume":
            now = self._clock()
            for s, (until, _) in list(self._resumes.items()):
                if until <= now:
                    del self._resumes[s]
            for s, (until, device) in self._resumes.items():
                if hmac.compare_digest(value.encode(), s.encode()):
                    return {"by": "resume", "device": device, "resume": None}
            raise Refused("resume")
        if not TICKET_RE.fullmatch(value):
            raise Refused("ticket:unknown")
        if not api:
            raise Refused("ticket:unverified")
        try:
            answer = self._verify(api, value, nonce)
        except Unverified as exc:
            print(f"Lite-STEP: a local program's Ginnung ticket could not be checked ({exc}); it may use the local secret")
            raise Refused("ticket:unverified") from None
        if answer.get("sameUser") is not True:
            raise Refused(f"ticket:{answer.get('reason') or 'unknown'}")
        d = answer.get("device")
        device = {"kind": d["kind"], "name": d["name"]} if isinstance(d, dict) and isinstance(d.get("kind"), str) \
            and isinstance(d.get("name"), str) else None
        resume = secrets.token_urlsafe(32)
        self._resumes[resume] = (self._clock() + RESUME_S, device)
        return {"by": "ginnung", "device": device, "resume": resume}


def who(verified: dict, client: Optional[str]) -> str:
    """For the log: "VS Code on WORKSTATION-7", "a local program (same OS user)"."""
    d = verified.get("device")
    labels = {"vscode": "VS Code", "blender": "Blender", "cli": "the terminal"}
    if isinstance(d, dict):
        return f"{labels.get(d.get('kind'), d.get('kind'))} on {d.get('name')}"
    name = client if isinstance(client, str) and CLIENT_RE.fullmatch(client) else "a local program"
    return f"{name} ({'same OS user' if verified.get('by') == 'os-user' else 'unverified'})"


# — the client's half (``lite-step blender push``) ——————————————————————————————


def read_secret(hello: dict, source: str, home: Optional[Path] = None) -> Optional[str]:
    """The secret from the file the hello names, only when it is where this source keeps it (a listener cannot point
    a client at another file to read)."""
    auth = hello.get("auth") if isinstance(hello, dict) else None
    path = auth.get("secretFile") if isinstance(auth, dict) else None
    if not isinstance(path, str) or not re.fullmatch(r"bridge-\d{1,5}\.json", Path(path).name):
        return None
    fold = (lambda p: os.path.normcase(os.path.abspath(p)))
    if fold(str(Path(path).parent)) != fold(str(secret_dir(source, home))):
        return None
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    secret = doc.get("secret") if isinstance(doc, dict) else None
    return secret if isinstance(secret, str) and SECRET_RE.fullmatch(secret) else None


def choose_proof(hello: dict, source: str, ticket: Optional[Callable[[str, str, str], Optional[str]]] = None,
                 *, skip_ticket: bool = False, home: Optional[Path] = None, warn=print) -> dict:
    """What to put in ``status: "connected"``: a ticket when both sides are signed in to the same API, else the
    secret, else nothing (a 1.x tool, or one with no secret file). ``ticket(api, device, nonce)`` returns a ticket or
    None (not signed in there)."""
    auth = hello.get("auth") if isinstance(hello, dict) else None
    if not isinstance(auth, dict) or not isinstance(auth.get("nonce"), str):
        return {}
    account = hello.get("account")
    if (ticket and not skip_ticket and isinstance(account, dict) and account.get("signedIn") is True
            and isinstance(account.get("api"), str) and isinstance(auth.get("device"), str)):
        try:
            t = ticket(account["api"], auth["device"], auth["nonce"])
            if t:
                return {"ticket": t}
        except Exception as exc:
            warn(f"no Ginnung ticket for {source} ({exc}); using the local secret")
    secret = read_secret(hello, source, home)
    return {"secret": secret} if secret else {}
