"""Signing in to Ginnung from this computer: one sign-in for the terminal, VS Code and Blender.

Contract: infrastructure ``contracts/device-auth``. The sign-in is WorkOS's device flow, run here: the
person approves a code in the browser, WorkOS hands this program an access token once, and Ginnung
trades it (``POST /auth/device/exchange``) for a **device token**: a client token for this computer
with the kind's scopes, 30 days, renewed while in use. The WorkOS tokens are forgotten at once.

Where things are kept:

- The device token: the OS credential store, one entry per API (service ``ginnung``, account = the
  API base URL). Windows Credential Manager, macOS Keychain, Linux Secret Service (``secret-tool``).
  On Linux without a keyring, only after the person agrees: ``~/.ginnung/client-token.json``
  (``{"token", "apiBaseUrl"}``, mode 0600), the file ``lite-step project``, ``git-credential-ginnung``
  and the BCF MCP server already read.
- ``~/.ginnung/auth.json`` (mode 0600): no secret. This install's device id (made once), and per API
  who is signed in and until when, so ``status`` needs no network.

The token is never printed, logged, put on a command line or written to a project.
No dependency beyond the standard library.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

PRODUCTION_API = "https://api.ginnung.tech"
STAGING_ENV = "GINNUNG_STAGING_API"            # the address `--api staging` means; not kept in this public repo
USER_AGENT = "lite-step-auth/1 (+https://ginnung.tech)"
SERVICE = "ginnung"
KINDS = ("cli", "vscode", "blender")
RENEW_AFTER_S = 24 * 3600          # the contract: tools renew once the token is older than a day
TIMEOUT_S = 20                     # a tarpitted route answers 200 and never sends a body
DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class AuthError(Exception):
    """Something the person must act on; the message says what."""


class SignedOut(AuthError):
    """Ginnung refused the token (revoked, replaced or expired): sign in again."""


# — where the token is kept ————————————————————————————————————————


class Keyring:
    """One secret per API. ``name`` says where, in words a person recognises."""

    name = "?"

    def get(self, api: str) -> str | None: ...
    def set(self, api: str, token: str) -> None: ...
    def delete(self, api: str) -> None: ...


class MemoryKeyring(Keyring):
    """For tests."""

    name = "memory"

    def __init__(self) -> None:
        self.items: dict[str, str] = {}

    def get(self, api: str) -> str | None:
        return self.items.get(api)

    def set(self, api: str, token: str) -> None:
        self.items[api] = token

    def delete(self, api: str) -> None:
        self.items.pop(api, None)


class WindowsKeyring(Keyring):
    """Windows Credential Manager (a generic credential ``ginnung:<api>``), through advapi32."""

    name = "Windows Credential Manager"
    _TYPE_GENERIC = 1
    _PERSIST_LOCAL_MACHINE = 2
    _ERROR_NOT_FOUND = 1168

    def __init__(self) -> None:
        from ctypes import wintypes

        class CREDENTIALW(ctypes.Structure):
            _fields_ = [
                ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD), ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR), ("LastWritten", wintypes.FILETIME),
                ("CredentialBlobSize", wintypes.DWORD), ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
                ("Persist", wintypes.DWORD), ("AttributeCount", wintypes.DWORD), ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR), ("UserName", wintypes.LPWSTR),
            ]

        self._CRED = CREDENTIALW
        adv = ctypes.WinDLL("advapi32", use_last_error=True)
        self._write = adv.CredWriteW
        self._write.argtypes = [ctypes.POINTER(CREDENTIALW), wintypes.DWORD]
        self._write.restype = wintypes.BOOL
        self._read = adv.CredReadW
        self._read.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(CREDENTIALW))]
        self._read.restype = wintypes.BOOL
        self._delete = adv.CredDeleteW
        self._delete.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        self._delete.restype = wintypes.BOOL
        self._free = adv.CredFree
        self._free.argtypes = [ctypes.c_void_p]

    @staticmethod
    def _target(api: str) -> str:
        return f"{SERVICE}:{api}"

    def get(self, api: str) -> str | None:
        p = ctypes.POINTER(self._CRED)()
        if not self._read(self._target(api), self._TYPE_GENERIC, 0, ctypes.byref(p)):
            err = ctypes.get_last_error()
            if err == self._ERROR_NOT_FOUND:
                return None
            raise AuthError(f"Windows Credential Manager could not be read (error {err})")
        try:
            c = p.contents
            return bytes(c.CredentialBlob[: c.CredentialBlobSize]).decode("utf-8")
        finally:
            self._free(p)

    def set(self, api: str, token: str) -> None:
        blob = token.encode("utf-8")
        buf = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
        cred = self._CRED()
        cred.Type = self._TYPE_GENERIC
        cred.TargetName = self._target(api)
        cred.Comment = "Ginnung device token (lite-step auth)"
        cred.CredentialBlobSize = len(blob)
        cred.CredentialBlob = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte))
        cred.Persist = self._PERSIST_LOCAL_MACHINE
        cred.UserName = "ginnung"
        if not self._write(ctypes.byref(cred), 0):
            raise AuthError(f"Windows Credential Manager refused the token (error {ctypes.get_last_error()})")

    def delete(self, api: str) -> None:
        if not self._delete(self._target(api), self._TYPE_GENERIC, 0):
            err = ctypes.get_last_error()
            if err != self._ERROR_NOT_FOUND:
                raise AuthError(f"Windows Credential Manager could not delete the token (error {err})")


class MacKeyring(Keyring):
    """macOS Keychain (a generic password, service ``ginnung``, account = the API), through
    Security.framework: the ``security`` command would put the token on a command line."""

    name = "macOS Keychain"
    _NOT_FOUND = -25300
    _DUPLICATE = -25299

    def __init__(self) -> None:
        sec = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Security.framework/Security")
        cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        u32, vp = ctypes.c_uint32, ctypes.c_void_p
        self._add = sec.SecKeychainAddGenericPassword
        self._add.argtypes = [vp, u32, ctypes.c_char_p, u32, ctypes.c_char_p, u32, ctypes.c_char_p, ctypes.POINTER(vp)]
        self._add.restype = ctypes.c_int32
        self._find = sec.SecKeychainFindGenericPassword
        self._find.argtypes = [vp, u32, ctypes.c_char_p, u32, ctypes.c_char_p,
                               ctypes.POINTER(u32), ctypes.POINTER(vp), ctypes.POINTER(vp)]
        self._find.restype = ctypes.c_int32
        self._modify = sec.SecKeychainItemModifyAttributesAndData
        self._modify.argtypes = [vp, vp, u32, ctypes.c_char_p]
        self._modify.restype = ctypes.c_int32
        self._delete_item = sec.SecKeychainItemDelete
        self._delete_item.argtypes = [vp]
        self._delete_item.restype = ctypes.c_int32
        self._free_content = sec.SecKeychainItemFreeContent
        self._free_content.argtypes = [vp, vp]
        self._release = cf.CFRelease
        self._release.argtypes = [vp]

    def _lookup(self, api: str, want_data: bool):
        s, a = SERVICE.encode(), api.encode()
        n, data, item = ctypes.c_uint32(), ctypes.c_void_p(), ctypes.c_void_p()
        st = self._find(None, len(s), s, len(a), a, ctypes.byref(n) if want_data else None,
                        ctypes.byref(data) if want_data else None, ctypes.byref(item))
        if st == self._NOT_FOUND:
            return None, None
        if st != 0:
            raise AuthError(f"the macOS Keychain could not be read (OSStatus {st})")
        secret = None
        if want_data:
            secret = ctypes.string_at(data, n.value).decode("utf-8")
            self._free_content(None, data)
        return secret, item

    def get(self, api: str) -> str | None:
        secret, item = self._lookup(api, True)
        if item is not None:
            self._release(item)
        return secret

    def set(self, api: str, token: str) -> None:
        s, a, t = SERVICE.encode(), api.encode(), token.encode()
        st = self._add(None, len(s), s, len(a), a, len(t), t, None)
        if st == self._DUPLICATE:
            _, item = self._lookup(api, False)
            try:
                st = self._modify(item, None, len(t), t)
            finally:
                self._release(item)
        if st != 0:
            raise AuthError(f"the macOS Keychain refused the token (OSStatus {st})")

    def delete(self, api: str) -> None:
        _, item = self._lookup(api, False)
        if item is None:
            return
        try:
            st = self._delete_item(item)
        finally:
            self._release(item)
        if st != 0:
            raise AuthError(f"the macOS Keychain could not delete the token (OSStatus {st})")


class SecretToolKeyring(Keyring):
    """Linux Secret Service through ``secret-tool`` (libsecret). The token goes on stdin."""

    name = "the Secret Service keyring"

    def _run(self, args: list[str], secret: str | None = None) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(["secret-tool", *args], input=secret, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AuthError(f"secret-tool could not run ({exc})") from exc

    def get(self, api: str) -> str | None:
        done = self._run(["lookup", "service", SERVICE, "account", api])
        return done.stdout.strip() or None if done.returncode == 0 else None

    def set(self, api: str, token: str) -> None:
        done = self._run(["store", f"--label=Ginnung ({api})", "service", SERVICE, "account", api], token)
        if done.returncode != 0:
            raise AuthError(f"the keyring refused the token: {done.stderr.strip() or 'secret-tool failed'}")

    def delete(self, api: str) -> None:
        self._run(["clear", "service", SERVICE, "account", api])

    @staticmethod
    def usable() -> bool:
        """secret-tool exists and a keyring answers (a headless box has neither D-Bus nor a keyring)."""
        try:
            done = subprocess.run(["secret-tool", "search", "service", SERVICE], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return False
        return done.returncode in (0, 1) and "Cannot autolaunch" not in done.stderr and "not provided by any" not in done.stderr


class FileKeyring(Keyring):
    """The plain file, for a machine with no keyring, only after the person agreed (spec: "named
    plainly as a file"). The same file and shape ``lite-step project`` has always read."""

    name = "a plain file (~/.ginnung/client-token.json)"

    def __init__(self, home: Path) -> None:
        self.path = home / ".ginnung" / "client-token.json"

    def get(self, api: str) -> str | None:
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        same = str(doc.get("apiBaseUrl") or "").rstrip("/") == api
        return str(doc.get("token") or "") or None if same else None

    def set(self, api: str, token: str) -> None:
        _write_private(self.path, {"token": token, "apiBaseUrl": api})

    def delete(self, api: str) -> None:
        if self.get(api) is not None:
            self.path.unlink(missing_ok=True)


def system_keyring() -> Keyring | None:
    """This OS's credential store, or None when it has none that answers."""
    if sys.platform == "win32":
        return WindowsKeyring()
    if sys.platform == "darwin":
        return MacKeyring()
    if SecretToolKeyring.usable():
        return SecretToolKeyring()
    return None


def _write_private(path: Path, doc: dict) -> None:
    """Writes JSON readable by this OS user only, replacing the file in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)
    os.replace(tmp, path)


# — the record (no secret) ————————————————————————————————————————


REPO_ROOT = Path(__file__).resolve().parents[2]      # tools/auth/store.py -> the lite-step checkout


def write_runner(home: Path) -> None:
    """``~/.ginnung/lite-step.json``: how a program (Git's helper, the BCF MCP server) runs `lite-step auth token`
    when VS Code is not there to say. No secret: this Python and this checkout, which the same user already runs."""
    _write_private(home / ".ginnung" / "lite-step.json", {"python": sys.executable, "liteStepPath": str(REPO_ROOT)})



@dataclass
class Session:
    api: str
    email: str
    name: str
    kind: str
    device_name: str
    expires_at: str
    store: str                       # which keyring holds the token, by name


class Record:
    """``~/.ginnung/auth.json``: the device id and who is signed in where. Never a token."""

    def __init__(self, home: Path | None = None) -> None:
        self.home = home or Path.home()
        self.path = self.home / ".ginnung" / "auth.json"
        try:
            self.doc = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(self.doc, dict):
                raise ValueError("not an object")
        except FileNotFoundError:
            self.doc = {}
        except (OSError, ValueError) as exc:
            raise AuthError(f"{self.path} is unreadable ({exc}); delete it and sign in again") from exc

    def device_id(self) -> str:
        did = self.doc.get("deviceId")
        if not isinstance(did, str) or not DEVICE_ID_RE.fullmatch(did):
            did = secrets.token_urlsafe(18)          # 24 characters of [A-Za-z0-9_-]
            self.doc["deviceId"] = did
            self.save()
        return did

    def session(self, api: str) -> Session | None:
        s = (self.doc.get("sessions") or {}).get(api)
        if not isinstance(s, dict):
            return None
        return Session(api=api, email=str(s.get("email", "")), name=str(s.get("name", "")), kind=str(s.get("kind", "")),
                       device_name=str(s.get("deviceName", "")), expires_at=str(s.get("expiresAt", "")),
                       store=str(s.get("store", "")))

    def put(self, s: Session) -> None:
        self.doc.setdefault("sessions", {})[s.api] = {
            "email": s.email, "name": s.name, "kind": s.kind, "deviceName": s.device_name,
            "expiresAt": s.expires_at, "store": s.store}
        self.doc["api"] = s.api
        self.save()

    def drop(self, api: str) -> None:
        (self.doc.get("sessions") or {}).pop(api, None)
        if self.doc.get("api") == api:
            self.doc.pop("api", None)
        self.save()

    def current_api(self) -> str | None:
        api = self.doc.get("api")
        return api if isinstance(api, str) and api else None

    def save(self) -> None:
        _write_private(self.path, self.doc)


# — the API ————————————————————————————————————————————————————————


def normalize_api(api: str) -> str:
    api = api.strip().rstrip("/")
    if api == "production":
        return PRODUCTION_API
    if api == "staging":
        staging = os.environ.get(STAGING_ENV, "").strip()
        if not staging:
            raise AuthError(f"`staging` needs {STAGING_ENV} set to its API address (or give the https:// address itself)")
        return normalize_api(staging)
    if not re.fullmatch(r"https://[a-z0-9.-]+(:\d+)?", api):
        raise AuthError(f"'{api}' is not a Ginnung API address (https://..., or `staging` / `production`)")
    return api


def device_name() -> str:
    """This computer's name as Connected apps shows it: the host name, 1-40 characters."""
    name = CONTROL_RE.sub("", socket.gethostname() or "").strip()[:40]
    return name or "computer"


def _json_request(url: str, *, method: str = "GET", bearer: str | None = None, body: dict | None = None,
                  form: dict | None = None, opener=urllib.request.urlopen) -> tuple[int, dict]:
    """(status, JSON body). An HTTP error is a status, not an exception; no answer is AuthError."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif form is not None:
        data = urllib.parse.urlencode(form).encode("utf-8")
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    if bearer:
        headers["Authorization"] = f"Bearer {bearer}"
    req = urllib.request.Request(url, method=method, data=data, headers=headers)
    try:
        with opener(req, timeout=TIMEOUT_S) as reply:
            status, raw = reply.status if hasattr(reply, "status") else 200, reply.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read() if exc.fp else b""
    except (OSError, ValueError) as exc:          # unreachable, refused, timed out (a tarpit)
        raise AuthError(f"{urllib.parse.urlsplit(url).netloc} did not answer ({exc})") from exc
    if not raw:
        return status, {}
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError:
        return status, {"_raw": raw[:200].decode("utf-8", "replace")}
    return status, doc if isinstance(doc, dict) else {"_value": doc}


def _claims(token: str) -> dict:
    """The token's payload, unverified: only to read our own iat/exp."""
    try:
        part = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (IndexError, ValueError):
        return {}


def _refusal(status: int, doc: dict, what: str) -> AuthError:
    code, msg = doc.get("code"), doc.get("message")
    if code in ("token_revoked", "token_expired") or (status == 401 and what != "exchange"):
        return SignedOut(f"{msg or 'Ginnung refused this device token'}. Run `lite-step auth login`.")
    if isinstance(msg, str) and msg:
        return AuthError(msg)
    return AuthError(f"Ginnung refused the {what} (HTTP {status})")


class Client:
    """The device flow and the device-auth routes against one API."""

    def __init__(self, api: str, *, opener=urllib.request.urlopen, sleep=time.sleep, clock=time.time) -> None:
        self.api, self.opener, self.sleep, self.clock = api, opener, sleep, clock

    def config(self) -> dict:
        status, doc = _json_request(f"{self.api}/auth/device/config", opener=self.opener)
        if status != 200:
            raise _refusal(status, doc, "sign-in configuration")
        for key in ("workosClientId", "workosApiBase", "apiBase"):
            if not isinstance(doc.get(key), str) or not doc[key]:
                raise AuthError(f"{self.api} answered a sign-in configuration without '{key}'")
        if doc["workosApiBase"] != "https://api.workos.com":
            raise AuthError(f"{self.api} names an unexpected sign-in service ({doc['workosApiBase']})")
        return doc

    def start(self, cfg: dict) -> dict:
        """WorkOS's device authorization: the code to show and where to approve it."""
        status, doc = _json_request(f"{cfg['workosApiBase']}/user_management/authorize/device", method="POST",
                                    form={"client_id": cfg["workosClientId"]}, opener=self.opener)
        if status != 200 or not doc.get("device_code") or not doc.get("user_code"):
            raise AuthError(f"WorkOS did not start a sign-in (HTTP {status} {doc.get('error') or doc.get('code') or ''})".strip())
        return doc

    def wait(self, cfg: dict, grant: dict) -> str:
        """Polls until the person approves; returns the WorkOS access token (held only until the exchange)."""
        interval = max(int(grant.get("interval") or 5), 1)
        deadline = self.clock() + int(grant.get("expires_in") or 300)
        form = {"grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "device_code": grant["device_code"], "client_id": cfg["workosClientId"]}
        while True:
            if self.clock() > deadline:
                raise AuthError("the sign-in code expired before it was approved; run `lite-step auth login` again")
            self.sleep(interval)
            status, doc = _json_request(f"{cfg['workosApiBase']}/user_management/authenticate", method="POST",
                                        form=form, opener=self.opener)
            if status == 200 and isinstance(doc.get("access_token"), str):
                return doc["access_token"]
            err = doc.get("error") or doc.get("code")
            if err == "authorization_pending":
                continue
            if err == "slow_down":
                interval += 5
                continue
            if err == "access_denied":
                raise AuthError("the sign-in was declined in the browser")
            if err == "expired_token":
                raise AuthError("the sign-in code expired before it was approved; run `lite-step auth login` again")
            raise AuthError(f"WorkOS refused the sign-in: {doc.get('error_description') or doc.get('message') or err or f'HTTP {status}'}")

    def exchange(self, workos_token: str, kind: str, device_id: str, name: str) -> dict:
        status, doc = _json_request(f"{self.api}/auth/device/exchange", method="POST", bearer=workos_token,
                                    body={"kind": kind, "deviceId": device_id, "deviceName": name}, opener=self.opener)
        if status != 200:
            raise _refusal(status, doc, "exchange")
        return _answer(doc)

    def renew(self, token: str) -> dict | None:
        """A new token, or None when it is too early to renew."""
        status, doc = _json_request(f"{self.api}/auth/device/renew", method="POST", bearer=token, body={}, opener=self.opener)
        if status == 409 and doc.get("code") == "too_early":
            return None
        if status != 200:
            raise _refusal(status, doc, "renew")
        return _answer(doc)

    def ticket(self, token: str, audience_device: str, nonce: str) -> dict:
        """A local ticket (device-auth 0.2): proves to the program listening as ``audience_device`` that this
        computer's sign-in is the same Ginnung account. Good for 60 s and one use, for that nonce only."""
        if not _DEVICE_ID_RE.fullmatch(audience_device or ""):
            raise AuthError("the audience device id is not one (16-64 of A-Z a-z 0-9 _ -)")
        if not _NONCE_RE.fullmatch(nonce or ""):
            raise AuthError("the nonce is not one (22-64 of A-Z a-z 0-9 _ -)")
        status, doc = _json_request(f"{self.api}/auth/local/ticket", method="POST", bearer=token,
                                    body={"audienceDevice": audience_device, "nonce": nonce}, opener=self.opener)
        if status != 200:
            raise _refusal(status, doc, "ticket")
        return _ticket_answer(doc)

    def verify(self, token: str, ticket: str, nonce: str) -> dict:
        """Ask whether a local ticket a program brought is good for this device and this nonce (device-auth 0.2).
        Uses the ticket up. ``{"sameUser": True, "device": {kind, name}}`` or ``{"sameUser": False, "reason": …}``."""
        if not _TICKET_RE.fullmatch(ticket or ""):
            raise AuthError("the ticket is not one (lt_ and 43 of A-Z a-z 0-9 _ -)")
        if not _NONCE_RE.fullmatch(nonce or ""):
            raise AuthError("the nonce is not one (22-64 of A-Z a-z 0-9 _ -)")
        status, doc = _json_request(f"{self.api}/auth/local/verify", method="POST", bearer=token,
                                    body={"ticket": ticket, "nonce": nonce}, opener=self.opener)
        if status != 200:
            raise _refusal(status, doc, "ticket check")
        return _verify_answer(doc)

    def revoke(self, token: str) -> None:
        status, doc = _json_request(f"{self.api}/auth/device/revoke", method="POST", bearer=token, opener=self.opener)
        if status not in (204, 401):           # already revoked or expired: signed out all the same
            raise _refusal(status, doc, "sign-out")


_DEVICE_ID_RE = re.compile(r"[A-Za-z0-9_-]{16,64}")
_NONCE_RE = re.compile(r"[A-Za-z0-9_-]{22,64}")
_TICKET_RE = re.compile(r"lt_[A-Za-z0-9_-]{43}")


def _ticket_answer(doc: dict) -> dict:
    if not isinstance(doc.get("ticket"), str) or not _TICKET_RE.fullmatch(doc["ticket"])             or not isinstance(doc.get("expiresAt"), str) or not doc["expiresAt"]:
        raise AuthError("Ginnung's ticket answer has no ticket or expiresAt")
    return {"ticket": doc["ticket"], "expiresAt": doc["expiresAt"]}


VERIFY_REASONS = ("unknown", "other_user", "other_device", "nonce_mismatch")


def _verify_answer(doc: dict) -> dict:
    """The contract's two shapes, nothing else: a device only when the same user, a reason only when not."""
    if doc.get("sameUser") is True:
        d = doc.get("device")
        if isinstance(d, dict) and isinstance(d.get("kind"), str) and isinstance(d.get("name"), str):
            return {"sameUser": True, "device": {"kind": d["kind"], "name": d["name"]}}
    elif doc.get("sameUser") is False and doc.get("reason") in VERIFY_REASONS:
        return {"sameUser": False, "reason": doc["reason"]}
    raise AuthError("Ginnung's ticket check answer is neither shape of device-auth 0.2")


def _answer(doc: dict) -> dict:
    for key in ("token", "expiresAt", "scope"):
        if not isinstance(doc.get(key), str) or not doc[key]:
            raise AuthError(f"Ginnung's answer has no '{key}'")
    if not isinstance(doc.get("user"), dict) or not isinstance(doc.get("device"), dict):
        raise AuthError("Ginnung's answer has no user or device")
    return doc


# — the one door every tool uses ————————————————————————————————————


class Auth:
    """``lite-step auth``'s state for one OS user: the keyring, the record, the API."""

    def __init__(self, *, home: Path | None = None, keyring: Keyring | None = None, opener=urllib.request.urlopen,
                 sleep=time.sleep, clock=time.time) -> None:
        self.home = home or Path.home()
        self.record = Record(self.home)
        self._keyring = keyring
        self.opener, self.sleep, self.clock = opener, sleep, clock

    def keyring_for(self, session: Session | None) -> Keyring | None:
        """The keyring a session's token is in."""
        if self._keyring is not None:
            return self._keyring
        if session is not None and session.store == FileKeyring.name:
            return FileKeyring(self.home)
        return system_keyring()

    def api(self, given: str | None = None) -> str:
        """The API: given, else GINNUNG_API_BASE_URL, else the last one signed in to, else production."""
        return normalize_api(given or os.environ.get("GINNUNG_API_BASE_URL", "") or self.record.current_api() or PRODUCTION_API)

    def login(self, api: str, *, kind: str = "cli", name: str | None = None, show=print, open_browser=None,
              allow_file: bool = False, announce=None) -> Session:
        """``announce(link, user_code)``, when given, is told the code as data (VS Code shows it in a notification)."""
        if kind not in KINDS:
            raise AuthError(f"kind must be one of {', '.join(KINDS)}")
        name = (name if name is not None else device_name()).strip()
        if not 1 <= len(name) <= 40 or CONTROL_RE.search(name):
            raise AuthError("the device name must be 1-40 characters with no control character")
        keyring = self._keyring or system_keyring()
        if keyring is None:
            if not allow_file:
                raise AuthError("this computer has no keyring that answers (Secret Service). Run again with "
                                "--allow-file to keep the token in ~/.ginnung/client-token.json (readable by your "
                                "OS user only), or set GINNUNG_CLIENT_TOKEN")
            keyring = FileKeyring(self.home)
        client = Client(api, opener=self.opener, sleep=self.sleep, clock=self.clock)
        cfg = client.config()
        grant = client.start(cfg)
        link = grant.get("verification_uri_complete") or grant.get("verification_uri")
        show(f"Sign in to Ginnung ({api}) in your browser:\n\n    {link}\n\n"
             f"Check that the page shows the code  {grant['user_code']}  and approve it. Waiting...")
        if announce is not None:
            announce(link, grant["user_code"])
        if open_browser is not None:
            try:
                open_browser(link)
            except Exception:                    # no browser here (SSH): the link above is enough
                pass
        workos_token = client.wait(cfg, grant)
        try:
            doc = client.exchange(workos_token, kind, self.record.device_id(), name)
        finally:
            del workos_token                     # never kept: the device token replaces it
        keyring.set(api, doc["token"])
        user = doc["user"]
        session = Session(api=api, email=str(user.get("email", "")), name=str(user.get("name", "")), kind=kind,
                          device_name=str(doc["device"].get("name", name)), expires_at=doc["expiresAt"], store=keyring.name)
        self.record.put(session)
        try:
            write_runner(self.home)
        except OSError as exc:                   # the sign-in stands; only programs outside VS Code lose the way
            print(f"lite-step auth: could not write ~/.ginnung/lite-step.json ({exc})", file=sys.stderr)
        return session

    def status(self, api: str) -> Session | None:
        return self.record.session(api)

    def logout(self, api: str) -> tuple[bool, str | None]:
        """(was signed in, a problem to report). The local token goes whatever Ginnung answers."""
        session = self.record.session(api)
        keyring = self.keyring_for(session)
        token = keyring.get(api) if keyring else None
        problem = None
        if token:
            try:
                Client(api, opener=self.opener).revoke(token)
            except AuthError as exc:
                problem = f"Ginnung could not be told ({exc}); remove this device in Connected apps"
            keyring.delete(api)
        self.record.drop(api)
        return session is not None or bool(token), problem

    def refused(self, api: str, token: str) -> bool:
        """Ginnung refused ``token`` (401: revoked in Connected apps, or expired). When it is this computer's
        signed-in token, forget it here, so `status` stops saying signed in. True when it was."""
        session = self.record.session(api)
        keyring = self.keyring_for(session) if session else None
        if not keyring or not token or keyring.get(api) != token:
            return False
        keyring.delete(api)
        self.record.drop(api)
        return True

    def token(self, api: str, *, warn=lambda msg: print(msg, file=sys.stderr)) -> str | None:
        """The signed-in device token for ``api``, renewed when older than a day; None when not signed in.
        Raises SignedOut when Ginnung has revoked it (the local copy is then removed)."""
        session = self.record.session(api)
        if session is None:
            return None
        keyring = self.keyring_for(session)
        token = keyring.get(api) if keyring else None
        if not token:
            return None
        if not self._due(token):
            return token
        # Several programs ask at once (VS Code, Git's helper, an agent's MCP server). A renew denylists the
        # token it replaces, so a second renew of that same token would read as "revoked" and sign this
        # computer out: renew under a lock, and take the token another program just renewed.
        with _renew_lock(self.home):
            token = keyring.get(api) or token
            if self._due(token):
                token = self._renew(api, token, session, keyring, warn)
        return token

    def ticket(self, api: str, audience_device: str, nonce: str, *, warn=lambda msg: print(msg, file=sys.stderr)) -> dict | None:
        """A local ticket for ``audience_device`` and ``nonce`` with the sign-in for ``api``; None when not signed in
        there (so the token only ever goes to an API this computer signed in to). Raises SignedOut when Ginnung
        refuses the device token (the local copy is then removed), AuthError for anything else."""
        token = self.token(api, warn=warn)
        if not token:
            return None
        try:
            return Client(api, opener=self.opener).ticket(token, audience_device, nonce)
        except SignedOut:
            session = self.record.session(api)
            keyring = self.keyring_for(session)
            if keyring:
                keyring.delete(api)
            self.record.drop(api)
            raise

    def verify(self, api: str, ticket: str, nonce: str, *, warn=lambda msg: print(msg, file=sys.stderr)) -> dict | None:
        """Check a ticket a local program brought to a listener on this computer (Blender's or VS Code's bridge,
        local-bridge 2.0) with the sign-in for ``api``. None when not signed in there; SignedOut as ``ticket``."""
        token = self.token(api, warn=warn)
        if not token:
            return None
        try:
            return Client(api, opener=self.opener).verify(token, ticket, nonce)
        except SignedOut:
            session = self.record.session(api)
            keyring = self.keyring_for(session)
            if keyring:
                keyring.delete(api)
            self.record.drop(api)
            raise

    def _due(self, token: str) -> bool:
        iat = _claims(token).get("iat")
        return isinstance(iat, int) and self.clock() - iat > RENEW_AFTER_S

    def _renew(self, api: str, token: str, session: Session, keyring: Keyring, warn) -> str:
        try:
            doc = Client(api, opener=self.opener).renew(token)
        except SignedOut:
            keyring.delete(api)
            self.record.drop(api)
            raise
        except AuthError as exc:             # offline, or Ginnung unavailable: the token still works
            warn(f"lite-step auth: could not renew the sign-in ({exc}); using the current token")
            return token
        if doc is not None:
            keyring.set(api, doc["token"])
            session.expires_at = doc["expiresAt"]
            self.record.put(session)
            token = doc["token"]
        return token


class _renew_lock:
    """A lock file beside auth.json, across processes: O_EXCL create, stale after a minute. Waits at most
    15 s, then goes on unlocked (a renew without the lock is the old behaviour, not a failure)."""

    STALE_S = 60
    WAIT_S = 15

    def __init__(self, home: Path) -> None:
        self.path = home / ".ginnung" / "renew.lock"
        self.held = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.WAIT_S
        while True:
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
                self.held = True
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.STALE_S:
                        self.path.unlink()
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    print("lite-step auth: another program holds the renew lock; renewing without it", file=sys.stderr)
                    return self
                time.sleep(0.1)

    def __exit__(self, *exc) -> None:
        if self.held:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
