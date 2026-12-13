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

    def __init__(self, remote: Path, status: int = 200, project: object = None):
        self.remote, self.status, self.asked, self.project = remote, status, [], project

    def __call__(self, request, timeout=30):
        self.asked.append({"url": request.full_url, "body": json.loads(request.data), "headers": dict(request.header_items())})
        if self.status != 200:
            raise urllib.error.HTTPError(request.full_url, self.status, "refused", {}, io.BytesIO(b""))
        scope = self.asked[-1]["body"]["scope"]
        reply = {"remote": str(self.remote), "repoName": "user.P0001", "scope": scope, "token": SECRET,
                 "expiresAt": "2026-12-02T12:00:00Z"}
        if self.project is not None:
            reply["project"] = self.project
        return io.BytesIO(json.dumps(reply).encode("utf-8"))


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


DESCRIPTOR = {"schemaVersion": 1, "projectId": "P0001", "name": "Blåbær & co", "ifcSchema": "IFC4X3_ADD2",
              "bcf": {"baseUrl": "https://api.example.invalid/bcf/2.1", "projectId": "P0001"},
              "files": {"origin": "https://example.invalid"}, "git": {"hub": "ginnung", "upstreams": []},
              "resolver": "ginnung"}


def test_a_project_cloned_before_its_first_build_gets_its_descriptor_and_can_be_pushed(bare, tmp_path):
    """Found 2026-12-02: a project made in the app and cloned before any build had no ginnung.json (nothing had
    run that could commit one), and the push from that clone was refused. Ginnung's token reply names the
    descriptor; the clone writes it as given and the first push commits it."""
    api = FakeApi(bare, project=DESCRIPTOR)
    here = tmp_path / "here"
    assert cli.clone("P0001", here, token="client", api=API, opener=api)["descriptor"] == "written"
    written = (here / "ginnung.json").read_bytes()
    assert written == (json.dumps(DESCRIPTOR, indent=2, ensure_ascii=False) + "\n").encode("utf-8"), "as given, LF, UTF-8"
    assert b"\r" not in written and "Blåbær & co".encode("utf-8") in written
    (here / "model").mkdir()
    (here / "model" / "output.py").write_text("result = None\n", encoding="utf-8")
    pushed = cli.push(here, "feat(model): a first model", token="client", api=API, opener=api)
    tree = subprocess.run(["git", "--git-dir", str(bare), "ls-tree", "-r", "--name-only", pushed["commit"]],
                          capture_output=True, text=True).stdout.split()
    assert "ginnung.json" in tree, "the first push commits the descriptor"
    # A clone of a repository that carries one keeps it, whatever the reply says.
    there = tmp_path / "there"
    other = FakeApi(bare, project={**DESCRIPTOR, "name": "Renamed since"})
    assert cli.clone("P0001", there, token="client", api=API, opener=other)["descriptor"] == "present"
    assert json.loads((there / "ginnung.json").read_text(encoding="utf-8")) == DESCRIPTOR, "the committed one, not the reply's"


def test_a_descriptor_is_never_made_up_and_never_another_projects(bare, tmp_path):
    none_named = tmp_path / "none"
    assert cli.clone("P0001", none_named, token="client", api=API, opener=FakeApi(bare))["descriptor"] == "missing"
    assert not (none_named / "ginnung.json").exists(), "no reply, no file"
    for i, wrong in enumerate(({**DESCRIPTOR, "projectId": "P0002"}, {**DESCRIPTOR, "schemaVersion": 2}, "P0001", [DESCRIPTOR])):
        folder = tmp_path / f"wrong-{i}"
        with pytest.raises(cli.ProjectError, match="nothing was written"):
            cli.clone("P0001", folder, token="client", api=API, opener=FakeApi(bare, project=wrong))
        assert not (folder / "ginnung.json").exists()


def test_a_descriptor_is_never_written_through_what_the_repository_put_in_its_place(bare, tmp_path):
    """A repository may carry anything under the name ginnung.json: a link that points out of the clone (even at
    nothing), or a folder. Writing there could create a file outside the clone."""
    seed = tmp_path / "seed"
    subprocess.run(["git", "clone", "--quiet", str(bare), str(seed)], check=True, capture_output=True)
    (seed / "ginnung.json").mkdir()
    (seed / "ginnung.json" / "keep").write_text("x", encoding="utf-8")
    subprocess.run(["git", "add", "--all"], cwd=seed, check=True)
    subprocess.run(["git", "commit", "--quiet", "-m", "chore: a folder where the file belongs"], cwd=seed, check=True)
    subprocess.run(["git", "push", "--quiet", "origin", "HEAD:refs/heads/main"], cwd=seed, check=True, capture_output=True)
    with pytest.raises(cli.ProjectError, match="not a plain file"):
        cli.clone("P0001", tmp_path / "here", token="client", api=API, opener=FakeApi(bare, project=DESCRIPTOR))


def test_a_descriptor_is_never_written_through_a_link(tmp_path):
    """The link itself, on the function: a checkout makes a real link only where the system allows one."""
    folder, outside = tmp_path / "linked", tmp_path / "outside.json"
    folder.mkdir()
    try:
        (folder / "ginnung.json").symlink_to(outside)
    except OSError:
        pytest.skip("this system does not let the test make a symbolic link")
    with pytest.raises(cli.ProjectError, match="not a plain file"):
        cli._descriptor(folder, "P0001", DESCRIPTOR)
    assert not outside.exists(), "nothing was written through the link"



def test_a_new_project_gets_the_attributes_line_and_its_first_push_commits_it(bare, tmp_path):
    """A new repository starts with ``project/** -text`` (contract ginnung-folder): Git never rewrites the line
    endings of the model's files, so their bytes and hashes are the same on every computer."""
    api = FakeApi(bare)
    here = tmp_path / "here"
    cloned = cli.clone("P0001", here, token="client", api=API, opener=api)
    assert cloned["empty"] is True and cloned["attributes"] == "written"
    assert (here / ".gitattributes").read_bytes() == b"project/** -text\n", "the line alone, LF"
    _project(here)
    pushed = cli.push(here, "feat(model): a first model", token="client", api=API, opener=api)
    shown = subprocess.run(["git", "--git-dir", str(bare), "show", f"{pushed['commit']}:.gitattributes"],
                           capture_output=True, text=True).stdout
    assert shown == "project/** -text\n", "the first push commits it"
    there = tmp_path / "there"
    assert cli.clone("P0001", there, token="client", api=API, opener=api)["attributes"] == "present"


def test_a_repository_with_history_keeps_its_attributes_as_committed(bare, tmp_path):
    api = FakeApi(bare)
    here = tmp_path / "here"
    cli.clone("P0001", here, token="client", api=API, opener=api)
    (here / ".gitattributes").write_bytes(b"*.ifc binary\n")
    _project(here)
    _git = lambda *args: subprocess.run(["git", *args], cwd=here, check=True, capture_output=True)
    _git("add", "--all")
    _git("commit", "--quiet", "-m", "an older project")
    _git("push", "--quiet", str(bare), "HEAD:refs/heads/main")
    there = tmp_path / "there"
    out = cli.clone("P0001", there, token="client", api=API, opener=api)
    assert out["attributes"] == "absent", "a project with history is not changed by a clone"
    assert (there / ".gitattributes").read_text(encoding="utf-8").splitlines() == ["*.ifc binary"], "as committed"
    assert subprocess.run(["git", "status", "--porcelain"], cwd=there, capture_output=True, text=True).stdout == ""


def test_the_attributes_are_never_written_through_what_the_repository_put_in_their_place(tmp_path):
    folder = tmp_path / "clone"
    (folder / ".gitattributes").mkdir(parents=True)
    with pytest.raises(cli.ProjectError, match="not a plain file"):
        cli._attributes(folder, True)
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / ".gitattributes").write_bytes(b"*.png binary")
    assert cli._attributes(plain, True) == "written"
    assert (plain / ".gitattributes").read_bytes() == b"*.png binary\nproject/** -text\n", "kept, the line added after"


# ── ginnung.json checked against its schema before it is written (contract repo-files 1.8) ──────────

GINNUNG_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "repo-files" / "ginnung"


def test_the_contracts_descriptors_are_read_as_the_schema_reads_them():
    """Every valid fixture passes; every invalid one is refused at exactly the path the contract names."""
    valid = sorted((GINNUNG_FIXTURES / "valid").glob("*.json"))
    assert valid, "the vendored fixtures are missing"
    for f in valid:
        assert cli.descriptor_problems(json.loads(f.read_text(encoding="utf-8"))) == [], f.name
    expected = json.loads((GINNUNG_FIXTURES / "expected.json").read_text(encoding="utf-8"))["invalid"]
    assert sorted(expected) == sorted(p.name for p in (GINNUNG_FIXTURES / "invalid").glob("*.json"))
    for name, path in expected.items():
        problems = cli.descriptor_problems(json.loads((GINNUNG_FIXTURES / "invalid" / name).read_text(encoding="utf-8")))
        assert [p for p, _ in problems] == [path], f"{name}: {problems}"


def test_a_reply_that_breaks_the_schema_is_refused_and_nothing_is_written(bare, tmp_path):
    for i, (wrong, path) in enumerate((({**DESCRIPTOR, "title": "x"}, "title"),
                                       ({**DESCRIPTOR, "ifcSchema": "IFC5"}, "ifcSchema"),
                                       ({**DESCRIPTOR, "files": {"origin": "https://ginnung.tech/f"}}, "files.origin"),
                                       ({**DESCRIPTOR, "upstream": {"tag": "v1.2.3"}}, "upstream.commit"))):
        folder = tmp_path / f"broken-{i}"
        with pytest.raises(cli.ProjectError, match="breaks its schema") as refused:
            cli.clone("P0001", folder, token="client", api=API, opener=FakeApi(bare, project=wrong))
        assert path in str(refused.value) and "Nothing was written" in str(refused.value)
        assert not (folder / "ginnung.json").exists()


def test_the_vendored_descriptor_fixtures_are_the_contracts():
    """With an ``infrastructure`` checkout beside this repository, the copy here must equal it."""
    import os
    given = os.environ.get("GINNUNG_CONTRACTS_DIR")
    live = next((b / "repo-files" / "fixtures" / "ginnung" for b in
                 ([Path(given)] if given else [REPO.parent / "infrastructure" / "contracts",
                                                REPO.parent.parent / "infrastructure" / "contracts"])
                 if (b / "repo-files" / "fixtures" / "ginnung" / "expected.json").is_file()), None)
    if live is None:
        pytest.skip("no infrastructure checkout here: the vendored copy is what is tested")
    drift = [str(p.relative_to(GINNUNG_FIXTURES)) for p in sorted(GINNUNG_FIXTURES.rglob("*")) if p.is_file() and (
        not (live / p.relative_to(GINNUNG_FIXTURES)).is_file()
        or (live / p.relative_to(GINNUNG_FIXTURES)).read_bytes().replace(b"\r\n", b"\n") != p.read_bytes().replace(b"\r\n", b"\n"))]
    drift += [str(p.relative_to(live)) for p in sorted(live.rglob("*.json"))
              if not (GINNUNG_FIXTURES / p.relative_to(live)).is_file()]
    assert drift == [], "copy these again from infrastructure/contracts/repo-files/fixtures/ginnung"
