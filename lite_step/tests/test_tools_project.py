"""`lite-step project`: a Ginnung project cloned, pushed and pulled through Ginnung's token API.

The API is a fake that answers as the contract `git-workspace` says (`POST /git/tokens`); the remote
is a bare repository on disk. What is held: the request is the contract's, the Git secret is in no
argument and in no file, and a refusal says what to do.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.project import cli  # noqa: E402

API = "http://127.0.0.1:1"
SECRET = "art_v1_abcdef0123456789?expires=1790000000"


class FakeApi:
    """Answers POST /git/tokens with a token for the bare repository, and keeps what it was asked."""

    def __init__(self, remote: Path, status: int = 200):
        self.remote, self.status, self.asked = remote, status, []

    def __call__(self, request, timeout=30):
        self.asked.append({"url": request.full_url, "body": json.loads(request.data), "headers": dict(request.header_items())})
        if self.status != 200:
            raise urllib.error.HTTPError(request.full_url, self.status, "refused", {}, io.BytesIO(b""))
        scope = self.asked[-1]["body"]["scope"]
        return io.BytesIO(json.dumps({"remote": str(self.remote), "repoName": "user.P0001", "scope": scope, "token": SECRET,
                                      "expiresAt": "2026-12-02T12:00:00Z"}).encode("utf-8"))


@pytest.fixture
def bare(tmp_path) -> Path:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--quiet", "--bare", "--initial-branch=main", str(remote)], check=True)
    return remote


@pytest.fixture(autouse=True)
def identity(monkeypatch):
    for key, value in (("GIT_AUTHOR_NAME", "Test"), ("GIT_AUTHOR_EMAIL", "test@example.invalid"),
                       ("GIT_COMMITTER_NAME", "Test"), ("GIT_COMMITTER_EMAIL", "test@example.invalid")):
        monkeypatch.setenv(key, value)


def _project(folder: Path) -> None:
    (folder / "model").mkdir(parents=True, exist_ok=True)
    (folder / "ginnung.json").write_text(json.dumps({"schemaVersion": 1, "projectId": "P0001"}), encoding="utf-8")
    (folder / "model" / "output.py").write_text("result = None\n", encoding="utf-8")


def test_a_model_made_here_reaches_the_project_and_comes_back(bare, tmp_path):
    api = FakeApi(bare)
    here = tmp_path / "here"
    cloned = cli.clone("P0001", here, token="client", api=API, opener=api)
    assert cloned["empty"] is True, "a new project has no commit yet"
    _project(here)
    pushed = cli.push(here, "feat(model): a first model", token="client", api=API, opener=api)
    assert pushed["committed"] is True
    seen = subprocess.run(["git", "--git-dir", str(bare), "log", "--format=%H %s", "main"], capture_output=True, text=True).stdout
    assert seen.startswith(pushed["commit"]), "the commit is on the project's main"
    assert "a first model" in seen
    there = tmp_path / "there"
    assert cli.clone("P0001", there, token="client", api=API, opener=api)["commit"] == pushed["commit"]
    (here / "model" / "output.py").write_text("result = 1\n", encoding="utf-8")
    again = cli.push(here, None, token="client", api=API, opener=api)
    assert cli.pull(there, token="client", api=API, opener=api)["commit"] == again["commit"]
    assert (there / "model" / "output.py").read_text(encoding="utf-8") == "result = 1\n"
    assert cli.push(here, None, token="client", api=API, opener=api)["committed"] is False, "nothing changed, nothing committed"


def test_the_request_is_the_contracts_and_asks_for_no_more_than_it_needs(bare, tmp_path):
    api = FakeApi(bare)
    here = tmp_path / "here"
    cli.clone("P0001", here, token="client", api=API, opener=api)
    _project(here)
    cli.push(here, None, token="client", api=API, opener=api)
    assert [a["body"] for a in api.asked] == [{"target": "project", "projectId": "P0001", "scope": "read"},
                                             {"target": "project", "projectId": "P0001", "scope": "write"}]
    assert all(a["url"] == API + "/git/tokens" for a in api.asked)
    assert all(a["headers"]["Authorization"] == "Bearer client" for a in api.asked)
    assert all(a["headers"]["User-agent"].startswith("lite-step-project/") for a in api.asked), "the edge turns away a client that does not say who it is"


def test_the_git_secret_is_in_no_argument_and_in_no_file(bare, tmp_path, monkeypatch):
    seen: list[tuple[list[str], dict]] = []
    real = subprocess.run

    def spy(cmd, **kw):
        seen.append((list(cmd), dict(kw.get("env") or {})))
        return real(cmd, **kw)

    monkeypatch.setattr(cli.subprocess, "run", spy)
    here = tmp_path / "here"
    cli.clone("P0001", here, token="client", api=API, opener=FakeApi(bare))
    _project(here)
    cli.push(here, None, token="client", api=API, opener=FakeApi(bare))
    secret = SECRET.split("?")[0]
    assert all(secret not in arg for cmd, _env in seen for arg in cmd), "never on a command line"
    assert any(env.get(cli.SECRET_ENV) == secret for _cmd, env in seen), "handed over in the environment of the one command, without its ?expires"
    kept = "".join(f.read_text(encoding="utf-8", errors="replace") for f in (here / ".git").rglob("*") if f.is_file() and f.stat().st_size < 100_000)
    assert secret not in kept, "never in the clone"


def test_refusals_say_what_to_do(bare, tmp_path, monkeypatch):
    monkeypatch.delenv("GINNUNG_CLIENT_TOKEN", raising=False)
    with pytest.raises(cli.ProjectError, match="not signed in"):
        cli.client_token(home=tmp_path)
    with pytest.raises(cli.ProjectError, match="not a project id"):
        cli.git_token("my project", "read", token="t", api=API, opener=FakeApi(bare))
    with pytest.raises(cli.ProjectError, match="must be https"):
        cli.git_token("P0001", "read", token="t", api="http://example.org", opener=FakeApi(bare))
    with pytest.raises(cli.ProjectError, match="may not write P0001"):
        cli.git_token("P0001", "write", token="t", api=API, opener=FakeApi(bare, status=403))
    with pytest.raises(cli.ProjectError, match="sign in again"):
        cli.git_token("P0001", "read", token="t", api=API, opener=FakeApi(bare, status=401))
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(cli.ProjectError, match="no ginnung.json"):
        cli.push(plain, None, token="t", api=API, opener=FakeApi(bare))
