"""`lite-step auth`: one sign-in per computer (contract `device-auth`).

The network is a fake that answers as WorkOS's device flow and Ginnung's `/auth/device/*` do. What is
held: the WorkOS tokens are never kept, the device token lives only in the keyring, `lite-step project`
uses it, renewal and revocation behave as the contract says, and every refusal says what to do.
"""
from __future__ import annotations

import base64
import io
import os
import time
import json
import re
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.auth import cli as auth_cli  # noqa: E402
from tools.project import cli as project_cli  # noqa: E402

store = auth_cli._store()

API = "https://api.staging.example.test"
WORKOS = "https://api.workos.com"
CLIENT_ID = "client_01EXAMPLE00000000000000000"
WORKOS_ACCESS = "workos.access.token"
WORKOS_REFRESH = "workos-refresh-token-never-kept"
NOW = 1_800_000_000
IDE_SCOPE = "bcf:read bcf:write documents:read documents:write tasks:run git:read git:write"


def jwt(iat: int, tag: str) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return f"{enc({'alg': 'HS256'})}.{enc({'iat': iat, 'exp': iat + 30 * 86400, 'jti': tag})}.c2ln"


class Clock:
    def __init__(self, t: float = NOW):
        self.t, self.slept = t, []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


class Net:
    """WorkOS + Ginnung. `polls` is what successive authenticate calls answer."""

    def __init__(self, clock: Clock, polls=("authorization_pending", "slow_down", "ok")):
        self.clock, self.polls, self.calls = clock, list(polls), []
        self.issued: list[str] = []
        self.renew_answer = "ok"
        self.revoke_status = 204
        self.config_status = 200
        self.down = False
        self.ticket_answer = "ok"
        self.verify_answer = {"sameUser": True, "device": {"id": "v" * 16, "kind": "vscode", "name": "WS"}}

    def _reply(self, status: int, doc: dict | None, url: str):
        raw = json.dumps(doc).encode() if doc is not None else b""
        if status >= 400:
            raise urllib.error.HTTPError(url, status, "x", {}, io.BytesIO(raw))
        r = io.BytesIO(raw)
        r.status = status
        return r

    def _answer(self, kind="cli", device_id="d" * 16, name="WS") -> dict:
        tok = jwt(int(self.clock()), f"t{len(self.issued)}")
        self.issued.append(tok)
        return {"token": tok, "expiresAt": "2027-01-07T12:00:00Z", "scope": IDE_SCOPE,
                "device": {"id": device_id, "kind": kind, "name": name},
                "user": {"id": "user_01EXAMPLE00000000000000000", "email": "person@example.com", "name": "A Person"}}

    def __call__(self, req, timeout=None):
        if self.down:
            raise urllib.error.URLError("network is unreachable")
        url, body = req.full_url, req.data
        headers = {k.lower(): v for k, v in req.header_items()}
        self.calls.append({"url": url, "method": req.get_method(), "headers": headers,
                           "body": body.decode() if body else None})
        if url == f"{API}/auth/device/config":
            return self._reply(self.config_status, {"workosClientId": CLIENT_ID, "workosApiBase": WORKOS, "apiBase": API}, url)
        if url == f"{WORKOS}/user_management/authorize/device":
            assert urllib.parse.parse_qs(body.decode()) == {"client_id": [CLIENT_ID]}
            return self._reply(200, {"device_code": "dev-code", "user_code": "WXYZ-2345", "verification_uri": "https://x/device",
                                     "verification_uri_complete": "https://x/device?user_code=WXYZ-2345",
                                     "expires_in": 300, "interval": 5}, url)
        if url == f"{WORKOS}/user_management/authenticate":
            form = urllib.parse.parse_qs(body.decode())
            assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:device_code"]
            assert form["device_code"] == ["dev-code"] and form["client_id"] == [CLIENT_ID]
            step = self.polls.pop(0)
            if step == "ok":
                return self._reply(200, {"access_token": WORKOS_ACCESS, "refresh_token": WORKOS_REFRESH,
                                         "user": {"id": "user_01EXAMPLE00000000000000000"}}, url)
            return self._reply(400, {"error": step}, url)
        if url == f"{API}/auth/device/exchange":
            assert headers["authorization"] == f"Bearer {WORKOS_ACCESS}"
            b = json.loads(body)
            return self._reply(200, self._answer(b["kind"], b["deviceId"], b["deviceName"]), url)
        if url == f"{API}/auth/device/renew":
            if self.renew_answer == "too_early":
                return self._reply(409, {"code": "too_early", "message": "renew it later."}, url)
            if self.renew_answer == "revoked":
                return self._reply(401, {"code": "token_revoked", "message": "Signed out by Ginnung: this device was removed in Connected apps"}, url)
            if self.renew_answer == "unavailable":
                return self._reply(503, {"code": "unavailable", "message": "try again"}, url)
            return self._reply(200, self._answer(), url)
        if url == f"{API}/auth/local/ticket":
            if self.ticket_answer == "revoked":
                return self._reply(401, {"code": "token_revoked", "message": "Signed out by Ginnung: this device was removed in Connected apps"}, url)
            if self.ticket_answer == "unavailable":
                return self._reply(503, {"code": "unavailable", "message": "try again"}, url)
            if self.ticket_answer == "broken":
                return self._reply(200, {"ticket": "not-a-ticket", "expiresAt": "2026-12-09T00:01:00Z"}, url)
            return self._reply(200, {"ticket": "lt_" + "K" * 43, "expiresAt": "2026-12-09T00:01:00Z"}, url)
        if url == f"{API}/auth/local/verify":
            if self.verify_answer == "revoked":
                return self._reply(401, {"code": "token_revoked", "message": "Signed out by Ginnung: this device was removed in Connected apps"}, url)
            if self.verify_answer == "unavailable":
                return self._reply(503, {"code": "unavailable", "message": "try again"}, url)
            return self._reply(200, self.verify_answer, url)
        if url == f"{API}/auth/device/revoke":
            return self._reply(self.revoke_status, None if self.revoke_status == 204 else {"code": "token_revoked", "message": "x"}, url)
        raise AssertionError(f"unexpected {url}")


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def net(clock):
    return Net(clock)


@pytest.fixture
def keyring():
    return store.MemoryKeyring()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("GINNUNG_CLIENT_TOKEN", "GINNUNG_API_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GINNUNG_STAGING_API", API + "/")


def make(tmp_path, keyring, net, clock):
    return store.Auth(home=tmp_path, keyring=keyring, opener=net, sleep=clock.sleep, clock=clock)


def login(auth, **kw):
    shown = []
    s = auth.login(API, name=kw.pop("name", "WORKSTATION-7"), show=shown.append, **kw)
    return s, shown


def every_file_text(root: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in root.rglob("*") if p.is_file())


def test_login_shows_the_code_keeps_only_the_device_token_and_in_the_keyring(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    opened = []
    s, shown = login(auth, open_browser=opened.append)
    assert "WXYZ-2345" in shown[0] and opened == ["https://x/device?user_code=WXYZ-2345"]
    assert (s.email, s.device_name, s.store) == ("person@example.com", "WORKSTATION-7", "memory")
    assert keyring.get(API) == net.issued[0]
    # The exchange is the contract's request: kind, a stable random device id, the name. Nothing else.
    ex = next(c for c in net.calls if c["url"].endswith("/exchange"))
    body = json.loads(ex["body"])
    assert set(body) == {"kind", "deviceId", "deviceName"} and body["kind"] == "cli"
    assert re.fullmatch(r"[A-Za-z0-9_-]{16,64}", body["deviceId"])
    # slow_down adds 5 s to the interval (RFC 8628).
    assert clock.slept == [5, 5, 10]
    # No token of any kind on disk; the WorkOS ones nowhere at all.
    disk = every_file_text(tmp_path)
    for secret in (WORKOS_ACCESS, WORKOS_REFRESH, net.issued[0]):
        assert secret not in disk
    assert secret not in repr(s)


def test_login_records_how_programs_run_lite_step_and_no_token(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    runner = json.loads((tmp_path / ".ginnung" / "lite-step.json").read_text(encoding="utf-8"))
    assert runner == {"python": sys.executable, "liteStepPath": str(store.REPO_ROOT)}
    assert (store.REPO_ROOT / "tools" / "auth" / "cli.py").is_file()
    assert keyring.get(API) not in (tmp_path / ".ginnung" / "lite-step.json").read_text(encoding="utf-8")


def test_the_device_id_is_made_once_per_install(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    net.polls = ["ok"]
    login(make(tmp_path, keyring, net, clock))
    ids = [json.loads(c["body"])["deviceId"] for c in net.calls if c["url"].endswith("/exchange")]
    assert len(ids) == 2 and ids[0] == ids[1]
    assert keyring.get(API) == net.issued[1]


@pytest.mark.parametrize("answer, said", [("access_denied", "declined"), ("expired_token", "expired"),
                                          ("invalid_grant", "WorkOS refused")])
def test_a_refused_sign_in_says_so_and_keeps_nothing(tmp_path, keyring, net, clock, answer, said):
    net.polls = ["authorization_pending", answer]
    with pytest.raises(store.AuthError, match=said):
        login(make(tmp_path, keyring, net, clock))
    assert keyring.items == {} and not any(c["url"].endswith("/exchange") for c in net.calls)


def test_a_code_nobody_approves_runs_out(tmp_path, keyring, net, clock):
    net.polls = ["authorization_pending"] * 100
    with pytest.raises(store.AuthError, match="expired"):
        login(make(tmp_path, keyring, net, clock))
    assert sum(clock.slept) <= 305


def test_an_environment_without_device_sign_in_says_so(tmp_path, keyring, net, clock):
    net.config_status = 404
    with pytest.raises(store.AuthError):
        login(make(tmp_path, keyring, net, clock))
    net.down = True
    with pytest.raises(store.AuthError, match="did not answer"):
        login(make(tmp_path, keyring, net, clock))


def test_the_token_is_renewed_after_a_day_and_not_before(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    first = keyring.get(API)
    clock.t += 3600
    assert auth.token(API) == first and not any(c["url"].endswith("/renew") for c in net.calls)
    clock.t += 24 * 3600
    second = auth.token(API)
    assert second != first and keyring.get(API) == second == net.issued[-1]
    net.renew_answer = "too_early"           # a concurrent tool renewed first: keep what we have
    clock.t += 2 * 24 * 3600
    assert auth.token(API) == second


def test_offline_or_unavailable_keeps_the_current_token(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    tok = keyring.get(API)
    clock.t += 2 * 86400
    warned = []
    net.renew_answer = "unavailable"
    assert auth.token(API, warn=warned.append) == tok
    net.down = True
    assert auth.token(API, warn=warned.append) == tok
    assert len(warned) == 2 and keyring.get(API) == tok


def test_a_revoked_device_is_signed_out_here_too(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    clock.t += 2 * 86400
    net.renew_answer = "revoked"
    with pytest.raises(store.SignedOut, match="lite-step auth login"):
        auth.token(API)
    assert keyring.get(API) is None and auth.status(API) is None


def test_logout_revokes_and_forgets_even_offline(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    assert auth.logout(API) == (True, None)
    assert any(c["url"].endswith("/revoke") for c in net.calls)
    assert keyring.get(API) is None and auth.status(API) is None
    net.polls = ["ok"]
    login(auth)
    net.down = True
    was, problem = auth.logout(API)
    assert was and "Connected apps" in problem and keyring.get(API) is None


def test_project_uses_the_signed_in_token_and_the_environment_wins(tmp_path, keyring, net, clock, monkeypatch):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    assert project_cli.client_token(home=tmp_path, auth=auth) == (keyring.get(API), API)
    assert project_cli.client_token(home=tmp_path, api="staging", auth=auth) == (keyring.get(API), API)
    monkeypatch.setenv("GINNUNG_CLIENT_TOKEN", "from-ci")
    assert project_cli.client_token(home=tmp_path, auth=auth)[0] == "from-ci"


def test_a_token_ginnung_refuses_is_forgotten_here_only_when_it_is_the_signed_in_one(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    signed = keyring.get(API)

    def refusing(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(b"{}"))

    with pytest.raises(project_cli.ProjectError) as caught:
        project_cli.git_token("P0001", "read", token=signed, api=API, opener=refusing)
    assert caught.value.refused
    # A token from the environment or the file is not this computer's sign-in: nothing is dropped.
    assert project_cli._forget_refused("from-ci", API, auth=auth) is False
    assert keyring.get(API) == signed and auth.status(API) is not None
    assert project_cli._forget_refused(signed, API, auth=auth) is True
    assert keyring.get(API) is None and auth.status(API) is None
    assert project_cli._forget_refused(signed, API, auth=auth) is False


def test_other_git_token_failures_are_not_a_refusal():
    def forbidden(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(b"{}"))

    with pytest.raises(project_cli.ProjectError) as caught:
        project_cli.git_token("P0001", "write", token="t", api=API, opener=forbidden)
    assert not caught.value.refused


def test_project_without_a_sign_in_says_how(tmp_path, keyring, net, clock):
    with pytest.raises(project_cli.ProjectError, match="lite-step auth login"):
        project_cli.client_token(home=tmp_path, auth=make(tmp_path, keyring, net, clock))


def test_no_keyring_needs_consent_for_the_file(tmp_path, net, clock, monkeypatch):
    monkeypatch.setattr(store, "system_keyring", lambda: None)
    auth = store.Auth(home=tmp_path, opener=net, sleep=clock.sleep, clock=clock)
    with pytest.raises(store.AuthError, match="--allow-file"):
        auth.login(API, name="BOX", show=lambda m: None)
    net.polls = ["ok"]
    s = auth.login(API, name="BOX", show=lambda m: None, allow_file=True)
    path = tmp_path / ".ginnung" / "client-token.json"
    assert json.loads(path.read_text()) == {"token": net.issued[-1], "apiBaseUrl": API}
    if sys.platform != "win32":
        assert path.stat().st_mode & 0o077 == 0
    # A new process finds it through the record, and the project tool through either door.
    again = store.Auth(home=tmp_path, opener=net, sleep=clock.sleep, clock=clock)
    assert again.token(API) == net.issued[-1] and s.store == store.FileKeyring.name
    assert project_cli.client_token(home=tmp_path, auth=again)[0] == net.issued[-1]


def test_names_and_addresses_are_checked(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    for bad in ("", "x" * 41, "A\x07B"):
        with pytest.raises(store.AuthError, match="device name"):
            auth.login(API, name=bad, show=lambda m: None)
    for bad in ("http://example.com", "http://localhost:8080", "ftp://x", "https://x/path"):
        with pytest.raises(store.AuthError):
            store.normalize_api(bad)
    assert store.normalize_api("staging") == API and store.normalize_api("production") == store.PRODUCTION_API


def test_staging_means_only_what_the_environment_names(monkeypatch):
    monkeypatch.delenv("GINNUNG_STAGING_API")
    with pytest.raises(store.AuthError, match="GINNUNG_STAGING_API"):
        store.normalize_api("staging")
    monkeypatch.setenv("GINNUNG_STAGING_API", "not an address")
    with pytest.raises(store.AuthError):
        store.normalize_api("staging")
    assert 1 <= len(store.device_name()) <= 40


def test_the_cli_prints_no_token(tmp_path, keyring, net, clock, capsys):
    auth = make(tmp_path, keyring, net, clock)
    assert auth_cli.main(["login", "--api", "staging", "--name", "WS", "--no-browser"], auth=auth) == 0
    assert auth_cli.main(["status", "--json"], auth=auth) == 0
    out = capsys.readouterr()
    status = json.loads(out.out.strip().splitlines()[-1])
    assert status == {"api": API, "signedIn": True, "deviceId": auth.record.device_id(), "email": "person@example.com",
                      "deviceName": "WS", "expiresAt": "2027-01-07T12:00:00Z", "store": "memory"}
    for secret in (WORKOS_ACCESS, WORKOS_REFRESH, *net.issued):
        assert secret not in out.out + out.err
    assert auth_cli.main(["logout"], auth=auth) == 0
    assert "Signed out" in capsys.readouterr().out


def test_login_json_gives_a_program_the_code_then_who_signed_in(tmp_path, keyring, net, clock, capsys):
    auth = make(tmp_path, keyring, net, clock)
    assert auth_cli.main(["login", "--api", "staging", "--kind", "vscode", "--name", "WS", "--no-browser", "--json"], auth=auth) == 0
    out = capsys.readouterr()
    events = [json.loads(line) for line in out.out.strip().splitlines()]
    assert events[0] == {"event": "code", "userCode": "WXYZ-2345", "verificationUri": "https://x/device?user_code=WXYZ-2345"}
    assert events[1]["event"] == "signed-in" and events[1]["deviceName"] == "WS" and events[1]["api"] == API
    assert json.loads(net.calls[-1]["body"])["kind"] == "vscode"
    for secret in (WORKOS_ACCESS, WORKOS_REFRESH, *net.issued):
        assert secret not in out.out + out.err


def test_login_json_reports_a_failure_as_an_event(tmp_path, keyring, net, clock, capsys):
    net.config_status = 404
    auth = make(tmp_path, keyring, net, clock)
    assert auth_cli.main(["login", "--api", "staging", "--no-browser", "--json"], auth=auth) == 1
    events = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert events[-1]["event"] == "error" and events[-1]["message"]


def test_token_for_programs_and_its_exit_codes(tmp_path, keyring, net, clock, capsys):
    auth = make(tmp_path, keyring, net, clock)
    assert auth_cli.main(["token", "--api", "staging"], auth=auth) == 3
    assert "lite-step auth login" in capsys.readouterr().err
    login(auth)
    assert auth_cli.main(["token"], auth=auth) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc == {"api": API, "token": keyring.get(API), "expiresAt": "2027-01-07T12:00:00Z"}
    clock.t += 2 * 86400
    net.renew_answer = "revoked"
    assert auth_cli.main(["token"], auth=auth) == 4
    assert keyring.get(API) is None


def test_refused_reads_the_token_on_stdin_and_forgets_only_its_own(tmp_path, keyring, net, clock, capsys, monkeypatch):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    signed = keyring.get(API)
    monkeypatch.setattr(sys, "stdin", io.StringIO("someone-else"))
    assert auth_cli.main(["refused"], auth=auth) == 0
    assert json.loads(capsys.readouterr().out) == {"forgotten": False} and keyring.get(API) == signed
    monkeypatch.setattr(sys, "stdin", io.StringIO(signed))
    assert auth_cli.main(["refused"], auth=auth) == 0
    assert json.loads(capsys.readouterr().out) == {"forgotten": True} and keyring.get(API) is None


def test_a_token_another_program_just_renewed_is_taken_not_renewed_again(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    clock.t += 2 * 86400
    other = make(tmp_path, keyring, net, clock)      # a second program on this computer
    renewed = other.token(API)
    renews = sum(c["url"].endswith("/renew") for c in net.calls)
    # The first program read the old token before the other renewed; under the lock it sees the new one.
    assert auth.token(API) == renewed
    assert sum(c["url"].endswith("/renew") for c in net.calls) == renews == 1
    assert not (tmp_path / ".ginnung" / "renew.lock").exists()


def test_a_stale_renew_lock_is_cleared(tmp_path, keyring, net, clock):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    lock = tmp_path / ".ginnung" / "renew.lock"
    lock.write_text("")
    old = time.time() - 120
    os.utime(lock, (old, old))
    clock.t += 2 * 86400
    assert auth.token(API) == net.issued[-1] and len(net.issued) == 2
    assert not lock.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Credential Manager")
def test_windows_credential_manager_round_trip():
    k = store.WindowsKeyring()
    api = "https://lite-step-auth-test.invalid"
    try:
        assert k.get(api) is None
        k.set(api, "first")
        k.set(api, "second" * 100)
        assert k.get(api) == "second" * 100
    finally:
        k.delete(api)
    assert k.get(api) is None
    k.delete(api)                          # deleting what is not there is not an error


# — the local ticket (device-auth 0.2) ————————————————————————————————————

AUDIENCE = "datum_device_00000001"
NONCE = "n" * 24


def test_ticket_for_programs_asks_with_the_device_token_and_prints_the_ticket(tmp_path, keyring, net, clock, capsys):
    auth = make(tmp_path, keyring, net, clock)
    assert auth_cli.main(["ticket", "--api", "staging", "--audience", AUDIENCE, "--nonce", NONCE], auth=auth) == 3
    assert "lite-step auth login" in capsys.readouterr().err
    assert not [c for c in net.calls if c["url"].endswith("/auth/local/ticket")], "nothing is asked without a sign-in"
    login(auth)
    assert auth_cli.main(["ticket", "--audience", AUDIENCE, "--nonce", NONCE], auth=auth) == 0
    out = capsys.readouterr()
    assert json.loads(out.out) == {"api": API, "ticket": "lt_" + "K" * 43, "expiresAt": "2026-12-09T00:01:00Z"}
    call = net.calls[-1]
    assert call["url"] == f"{API}/auth/local/ticket" and call["method"] == "POST"
    assert call["headers"]["authorization"] == f"Bearer {keyring.get(API)}"
    assert json.loads(call["body"]) == {"audienceDevice": AUDIENCE, "nonce": NONCE}
    assert keyring.get(API) not in out.out + out.err, "the device token is never printed"


def test_a_nonce_or_device_id_beginning_with_a_dash_goes_as_name_equals_value(tmp_path, keyring, net, clock, capsys):
    # URL-safe base64 may begin with "-": "--nonce -x" is a missing value to argparse, "--nonce=-x" is not.
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    dashed_device, dashed_nonce = "-" + AUDIENCE[1:], "-" + NONCE[1:]
    assert auth_cli.main(["ticket", f"--audience={dashed_device}", f"--nonce={dashed_nonce}"], auth=auth) == 0
    assert json.loads(net.calls[-1]["body"]) == {"audienceDevice": dashed_device, "nonce": dashed_nonce}
    capsys.readouterr()


def test_a_ticket_goes_only_to_an_api_this_computer_signed_in_to(tmp_path, keyring, net, clock, capsys):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    # A local program names the API in its hello; one this computer is not signed in to gets nothing.
    assert auth_cli.main(["ticket", "--api", "https://elsewhere.example.test", "--audience", AUDIENCE, "--nonce", NONCE], auth=auth) == 3
    assert all(urllib.parse.urlsplit(c["url"]).netloc != "elsewhere.example.test" for c in net.calls)


def test_a_ticket_refusal_bad_arguments_and_a_broken_answer(tmp_path, keyring, net, clock, capsys):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    asked = len(net.calls)
    for audience, nonce in (("short", NONCE), (AUDIENCE, "short"), (AUDIENCE, "n" * 23 + "!")):
        assert auth_cli.main(["ticket", "--audience", audience, "--nonce", nonce], auth=auth) == 1
        assert "is not one" in capsys.readouterr().err
    assert len(net.calls) == asked, "a malformed audience or nonce is refused before Ginnung is asked"
    net.ticket_answer = "broken"
    assert auth_cli.main(["ticket", "--audience", AUDIENCE, "--nonce", NONCE], auth=auth) == 1
    assert "no ticket" in capsys.readouterr().err
    net.ticket_answer = "unavailable"
    assert auth_cli.main(["ticket", "--audience", AUDIENCE, "--nonce", NONCE], auth=auth) == 1
    assert keyring.get(API), "Ginnung unavailable keeps the sign-in"
    net.ticket_answer = "revoked"
    assert auth_cli.main(["ticket", "--audience", AUDIENCE, "--nonce", NONCE], auth=auth) == 4
    assert "Connected apps" in capsys.readouterr().err
    assert keyring.get(API) is None and auth.status(API) is None, "a revoked device is signed out here too"


# — checking a ticket a local program brought (local-bridge 2.0) ————————————————————————

TICKET = "lt_" + "T" * 43


def test_verify_asks_ginnung_with_this_computers_token_and_prints_only_the_contract_shape(tmp_path, keyring, net, clock, capsys):
    auth = make(tmp_path, keyring, net, clock)
    assert auth_cli.main(["verify", "--api", "staging", f"--ticket={TICKET}", f"--nonce={NONCE}"], auth=auth) == 3
    assert not [c for c in net.calls if c["url"].endswith("/auth/local/verify")], "nothing is asked without a sign-in"
    capsys.readouterr()
    login(auth)
    assert auth_cli.main(["verify", f"--ticket={TICKET}", f"--nonce=-{NONCE[1:]}"], auth=auth) == 0
    out = capsys.readouterr()
    # The device id Ginnung sends is not passed on: the listener needs the kind and name to say who is connected.
    assert json.loads(out.out) == {"api": API, "sameUser": True, "device": {"kind": "vscode", "name": "WS"}}
    call = net.calls[-1]
    assert call["url"] == f"{API}/auth/local/verify" and call["headers"]["authorization"] == f"Bearer {keyring.get(API)}"
    assert json.loads(call["body"]) == {"ticket": TICKET, "nonce": "-" + NONCE[1:]}
    assert keyring.get(API) not in out.out + out.err


def test_verify_a_refused_ticket_is_an_answer_and_anything_else_is_an_error(tmp_path, keyring, net, clock, capsys):
    auth = make(tmp_path, keyring, net, clock)
    login(auth)
    for reason in ("unknown", "other_user", "other_device", "nonce_mismatch"):
        net.verify_answer = {"sameUser": False, "reason": reason}
        assert auth_cli.main(["verify", f"--ticket={TICKET}", f"--nonce={NONCE}"], auth=auth) == 0
        assert json.loads(capsys.readouterr().out) == {"api": API, "sameUser": False, "reason": reason}
    asked = len(net.calls)
    for ticket in ("lt_short", "lx_" + "T" * 43, "lt_" + "T" * 42 + "!"):
        assert auth_cli.main(["verify", f"--ticket={ticket}", f"--nonce={NONCE}"], auth=auth) == 1
        assert "is not one" in capsys.readouterr().err
    assert len(net.calls) == asked, "a malformed ticket is refused before Ginnung is asked"
    for broken in ({"sameUser": True}, {"sameUser": False, "reason": "because"}, {"sameUser": "yes"}):
        net.verify_answer = broken
        assert auth_cli.main(["verify", f"--ticket={TICKET}", f"--nonce={NONCE}"], auth=auth) == 1
        assert "neither shape" in capsys.readouterr().err
    net.verify_answer = "unavailable"
    assert auth_cli.main(["verify", f"--ticket={TICKET}", f"--nonce={NONCE}"], auth=auth) == 1
    assert keyring.get(API), "Ginnung unavailable keeps the sign-in"
    net.verify_answer = "revoked"
    assert auth_cli.main(["verify", f"--ticket={TICKET}", f"--nonce={NONCE}"], auth=auth) == 4
    assert keyring.get(API) is None and auth.status(API) is None, "a revoked device is signed out here too"
