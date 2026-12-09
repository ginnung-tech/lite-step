"""Blender's Ginnung sign-in and project download (tools/blender/ginnung.py).

The module has no ``bpy``; it is loaded on its own. ``lite-step auth`` is played by a stand-in
package run as a real child process (the add-on only ever reaches the keychain that way), and
the API by a fake ``urlopen``.
"""
import importlib.util
import io
import json
import sys
import textwrap
import time
import urllib.error
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / "tools" / "blender" / "ginnung.py"
_spec = importlib.util.spec_from_file_location("litestep_blender_ginnung_under_test", MODULE)
g = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = g
_spec.loader.exec_module(g)

API = "https://api.example.test"

# A stand-in `tools/auth/cli.py …`: what it answers is FAKE_AUTH (a JSON scenario).
FAKE_MAIN = textwrap.dedent('''
    import json, os, sys, time
    sc = json.loads(os.environ["FAKE_AUTH"])
    args = sys.argv[1:]
    cmd = args[0]
    log = os.environ.get("FAKE_AUTH_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"args": args, "stdin": sys.stdin.read() if cmd == "refused" else None}) + "\\n")
    if cmd == "token":
        if sc.get("token_exit"):
            print("error: " + sc.get("token_err", "nope"), file=sys.stderr); sys.exit(sc["token_exit"])
        print(json.dumps({"api": sc.get("api", "https://api.example.test"), "token": sc.get("token", "tok-1"),
                          "expiresAt": "2027-01-01T00:00:00Z"}))
    elif cmd == "refused":
        print(json.dumps({"forgotten": sc.get("forgotten", True)}))
    elif cmd == "verify":
        if sc.get("verify_exit"):
            print("error: " + sc.get("verify_err", "nope"), file=sys.stderr); sys.exit(sc["verify_exit"])
        print(sc.get("verify_out") or json.dumps({"api": "https://api.example.test", "sameUser": True,
                                                  "device": {"kind": "vscode", "name": "WS"}}))
    elif cmd == "status":
        print(json.dumps({"api": "https://api.example.test", "signedIn": sc.get("signedIn", True), "email": "ü@example.test"}))
    elif cmd == "logout":
        print("Signed out of https://api.example.test.")
    elif cmd == "login":
        assert "--kind=blender" in args, args
        assert "--json" in args, args
        assert "--no-browser" in args, args
        print(json.dumps({"event": "code", "userCode": "ABCD-EFGH", "verificationUri": "https://auth.example.test/device?user_code=ABCD-EFGH"}), flush=True)
        if sc.get("login") == "hang":
            time.sleep(60)
        elif sc.get("login") == "error":
            print(json.dumps({"event": "error", "message": "the code expired"}), flush=True); sys.exit(1)
        else:
            print(json.dumps({"event": "signed-in", "api": "https://api.example.test", "email": "ü@example.test",
                              "deviceName": "Blender on HOST", "expiresAt": "2027-01-01T00:00:00Z", "store": "keychain"}), flush=True)
''')


@pytest.fixture
def lite_step(tmp_path, monkeypatch):
    root = tmp_path / "lite-step"
    (root / "tools" / "auth").mkdir(parents=True)
    (root / "tools" / "auth" / "store.py").write_text("", encoding="utf-8")
    (root / "tools" / "auth" / "cli.py").write_text(FAKE_MAIN, encoding="utf-8")
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_AUTH_LOG", str(log))
    monkeypatch.setenv("FAKE_AUTH", "{}")

    def scenario(**kw):
        monkeypatch.setenv("FAKE_AUTH", json.dumps(kw))

    def calls():
        return [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    return g.Runner(sys.executable, str(root)), scenario, calls


# ── which lite-step ────────────────────────────────────────────────────────────────────────────

def test_runner_comes_from_the_file_login_wrote_and_env_overrides_it(tmp_path, lite_step):
    runner, _, _ = lite_step
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "lite-step.json").write_text(json.dumps({"python": "py-from-file", "liteStepPath": runner.lite_step_path}),
                                        encoding="utf-8")
    assert g.resolve_runner({"GINNUNG_CONFIG_DIR": str(cfg)}) == g.Runner("py-from-file", runner.lite_step_path)
    env = {"GINNUNG_CONFIG_DIR": str(cfg), "GINNUNG_LITE_STEP": runner.lite_step_path, "GINNUNG_AUTH_PYTHON": "py-env"}
    assert g.resolve_runner(env) == g.Runner("py-env", runner.lite_step_path)


def test_no_runner_when_never_signed_in_or_the_path_has_no_auth_tool(tmp_path):
    assert g.resolve_runner({"GINNUNG_CONFIG_DIR": str(tmp_path)}) is None
    (tmp_path / "lite-step.json").write_text(json.dumps({"python": "py", "liteStepPath": str(tmp_path)}), encoding="utf-8")
    assert g.resolve_runner({"GINNUNG_CONFIG_DIR": str(tmp_path)}) is None
    (tmp_path / "lite-step.json").write_text("not json", encoding="utf-8")
    assert g.resolve_runner({"GINNUNG_CONFIG_DIR": str(tmp_path)}) is None


# ── lite-step auth, as a real child process ──────────────────────────────────────────────────

def test_token_and_the_two_ways_of_not_having_one(lite_step):
    runner, scenario, calls = lite_step
    tok = g.signed_in_token(runner, "staging")
    assert (tok.api, tok.token) == (API, "tok-1")
    assert calls()[-1]["args"][:2] == ["token", "--api=staging"]

    scenario(token_exit=3, token_err="not signed in to https://api.example.test: run `lite-step auth login`")
    with pytest.raises(g.NotSignedIn) as e:
        g.signed_in_token(runner)
    assert not e.value.refused
    assert "lite-step auth login" in str(e.value)

    scenario(token_exit=4, token_err="Ginnung refused this computer's sign-in")
    with pytest.raises(g.NotSignedIn) as e:
        g.signed_in_token(runner)
    assert e.value.refused


def test_a_missing_python_is_said_not_crashed(lite_step):
    runner, _, _ = lite_step
    missing = g.Runner(str(Path(runner.lite_step_path) / "no-such-python"), runner.lite_step_path)
    with pytest.raises(g.GinnungError, match="could not be run"):
        g.signed_in_token(missing)


def _wait(sign_in, seconds=20):
    end = time.time() + seconds
    while not sign_in.done and time.time() < end:
        time.sleep(0.05)
    assert sign_in.done


def test_sign_in_shows_the_code_then_the_account(lite_step):
    runner, _, calls = lite_step
    s = g.SignIn(runner, "staging", name="Blender på HOST")
    _wait(s)
    assert s.code == ("ABCD-EFGH", "https://auth.example.test/device?user_code=ABCD-EFGH")
    assert s.signed_in["email"] == "ü@example.test"
    assert s.error is None
    assert "--name=Blender på HOST" in calls()[-1]["args"]


def test_sign_in_error_and_cancel(lite_step):
    runner, scenario, _ = lite_step
    scenario(login="error")
    s = g.SignIn(runner)
    _wait(s)
    assert s.signed_in is None
    assert s.error == "the code expired"

    scenario(login="hang")
    s = g.SignIn(runner)
    end = time.time() + 20
    while s.code is None and time.time() < end:
        time.sleep(0.05)
    assert s.code is not None
    s.cancel()
    _wait(s)
    assert s.signed_in is None
    assert s.error == "cancelled"


def test_a_ticket_check_passes_dashed_values_as_name_equals_value_and_reads_the_exits(lite_step):
    runner, scenario, calls = lite_step
    ticket, nonce = "lt_" + "-" * 43, "-" + "n" * 23
    assert g.verify_ticket(runner, "https://api.example.test", ticket, nonce)["device"] == {"kind": "vscode", "name": "WS"}
    assert calls()[-1]["args"] == ["verify", "--api=https://api.example.test", f"--ticket={ticket}", f"--nonce={nonce}"]
    scenario(verify_exit=3, verify_err="not signed in")
    with pytest.raises(g.NotSignedIn) as e:
        g.verify_ticket(runner, "https://api.example.test", ticket, nonce)
    assert not e.value.refused
    scenario(verify_exit=4)
    with pytest.raises(g.NotSignedIn) as e:
        g.verify_ticket(runner, "https://api.example.test", ticket, nonce)
    assert e.value.refused
    scenario(verify_exit=1, verify_err="api.example.test did not answer")
    with pytest.raises(g.GinnungError, match="did not answer"):
        g.verify_ticket(runner, "https://api.example.test", ticket, nonce)
    scenario(verify_out="{}")
    with pytest.raises(g.GinnungError, match="without sameUser"):
        g.verify_ticket(runner, "https://api.example.test", ticket, nonce)


def test_status_and_sign_out(lite_step):
    runner, _, _ = lite_step
    assert g.status(runner)["signedIn"] is True
    assert g.sign_out(runner) == (True, None)


# ── the API ─────────────────────────────────────────────────────────────────────────────────

class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def _opener(routes, seen=None):
    def urlopen(req, timeout=None):
        if seen is not None:
            seen.append((req.full_url, req.get_header("Authorization")))
        answer = routes[req.full_url]
        if isinstance(answer, int):
            raise urllib.error.HTTPError(req.full_url, answer, "x", {}, io.BytesIO(b'{"message":"token revoked"}'))
        return _Resp(answer if isinstance(answer, bytes) else json.dumps(answer).encode())
    return urlopen


def _doc(doc_id, origin, index, modified, size=1234):
    return {"document_id": doc_id, "title": f"Title {doc_id}", "origin": origin, "head_index": index,
            "modified_date": modified,
            "head": {"version_index": index, "file_description": {"name": "m.ifc", "size_in_bytes": size},
                     "links": {"document_version_download": {"url": f"{API}/cde/documents/1.0/documents/{doc_id}/versions/{index}/download"}}}}


def test_projects_are_listed_and_bad_rows_dropped():
    seen = []
    opener = _opener({f"{API}/cde/ginnung/1.0/projects": {"projects": [
        {"project_id": "P0001", "name": "My project"}, {"project_id": "../x", "name": "evil"}, {"project_id": "P0002", "name": " "}]}}, seen)
    assert g.list_projects(API + "/", "tok", opener) == [g.Project("P0001", "My project"), g.Project("P0002", "P0002")]
    assert seen == [(f"{API}/cde/ginnung/1.0/projects", "Bearer tok")]


def test_the_model_is_the_ginnung_document_even_when_an_upload_is_newer():
    docs = {"project_id": "P0002", "documents": [_doc("up", "upload", 7, "2026-12-09"), _doc("gm", "ginnung", 3, "2026-12-01")]}
    m = g.project_model(API, "tok", "P0002", _opener({f"{API}/cde/ginnung/1.0/projects/P0002/documents": docs}))
    assert (m.document_id, m.version_index) == ("gm", 3)
    only_uploads = {"documents": [_doc("a", "upload", 1, "2026-12-01"), _doc("b", "upload", 2, "2026-12-08")]}
    m = g.project_model(API, "tok", "P0002", _opener({f"{API}/cde/ginnung/1.0/projects/P0002/documents": only_uploads}))
    assert m.document_id == "b"
    assert g.project_model(API, "tok", "P0002", _opener({f"{API}/cde/ginnung/1.0/projects/P0002/documents": {"documents": []}})) is None
    nothing = _opener({})
    with pytest.raises(g.GinnungError, match="not a project id"):
        g.project_model(API, "tok", "P0002/../x", nothing)


def test_download_writes_an_ifc_and_refuses_what_is_not_one(tmp_path):
    m = g.Model("P0002", "gm", "Hus / ø", 3, f"{API}/dl", 20)
    path = g.download_model(m, "tok", tmp_path, _opener({f"{API}/dl": b"ISO-10303-21;\nHEADER;"}))
    assert path.name == "P0002-Hus-v3.ifc"
    assert path.read_bytes().startswith(b"ISO-10303-21")
    html = _opener({f"{API}/dl": b"<html>sign in</html>"})
    with pytest.raises(g.GinnungError, match="not an IFC"):
        g.download_model(m, "tok", tmp_path, html)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["P0002-Hus-v3.ifc"]  # no .part left behind
    huge = g.Model("P0002", "gm", "x", 1, f"{API}/dl", 200 * 1024 * 1024)
    nothing = _opener({})
    with pytest.raises(g.GinnungError, match="100 MB"):
        g.download_model(huge, "tok", tmp_path, nothing)


def test_only_https_is_called():
    nothing = _opener({})
    with pytest.raises(g.GinnungError, match="non-https"):
        g.list_projects("http://api.example.test", "tok", nothing)


def test_a_refusal_is_reported_to_lite_step_which_forgets_the_token(lite_step):
    runner, scenario, calls = lite_step
    opener = _opener({f"{API}/cde/ginnung/1.0/projects": 401})
    with pytest.raises(g.NotSignedIn) as e:
        g.with_token(runner, None, lambda t: g.list_projects(t.api, t.token, opener))
    assert e.value.refused
    assert "forgotten here" in str(e.value)
    refused = [c for c in calls() if c["args"][0] == "refused"]
    assert refused[-1]["stdin"] == "tok-1"
    assert refused[-1]["args"][1] == f"--api={API}"


def test_an_empty_answer_is_a_refusal_not_an_empty_list(lite_step):
    runner, _, _ = lite_step
    opener = _opener({f"{API}/cde/ginnung/1.0/projects": b""})
    with pytest.raises(g.NotSignedIn):
        g.with_token(runner, None, lambda t: g.list_projects(t.api, t.token, opener))


def test_other_http_errors_name_the_status_and_keep_the_sign_in(lite_step):
    runner, _, calls = lite_step
    opener = _opener({f"{API}/cde/ginnung/1.0/projects": 503})
    with pytest.raises(g.GinnungError, match="503") as e:
        g.with_token(runner, None, lambda t: g.list_projects(t.api, t.token, opener))
    assert not isinstance(e.value, g.NotSignedIn)
    assert not [c for c in calls() if c["args"][0] == "refused"]


@pytest.mark.parametrize("api", ["--allow-file", "staging --allow-file", "http://api.example.test", "https://a b", "ftp://x"])
def test_an_api_that_is_not_one_never_reaches_lite_step(lite_step, api):
    runner, _, calls = lite_step
    with pytest.raises(g.GinnungError, match="not a Ginnung API"):
        g.signed_in_token(runner, api)
    assert calls() == []


@pytest.mark.parametrize("name", ["", "x" * 65, "evil\n--allow-file"])
def test_a_bad_computer_name_is_refused_before_lite_step_runs(lite_step, name):
    runner, _, calls = lite_step
    with pytest.raises(g.GinnungError, match="1 to 64 characters"):
        g.SignIn(runner, name=name)
    assert calls() == []


def test_a_name_starting_with_a_dash_stays_a_value(lite_step):
    runner, _, calls = lite_step
    s = g.SignIn(runner, name="--allow-file")
    _wait(s)
    assert s.signed_in is not None
    assert "--name=--allow-file" in calls()[-1]["args"]
