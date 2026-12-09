"""The move from model/ to project/ (contract git-workspace, "The repository layout"): the contract's cases, a real
clone moved by `lite-step project migrate`, and a layout-2 model importing the shared `modules` package."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from lite_step import project_layout as L

HERE = Path(__file__).resolve().parent
CASES = HERE / "fixtures" / "git-workspace" / "project-layout-cases.json"
REPO_ROOT = HERE.parents[1]
CLI = REPO_ROOT / "tools" / "project" / "cli.py"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not on PATH")


@pytest.mark.parametrize("case", json.loads(CASES.read_text(encoding="utf-8"))["cases"], ids=lambda c: c["name"])
def test_the_contracts_cases(case):
    try:
        got = L.plan(case["paths"], case.get("title"), case.get("gitattributes"))
    except L.LayoutError as e:
        got = {"refused": str(e)}
    want = case["expect"]
    if "refused" in want:
        assert "refused" in got and want["refused"] in got["refused"], got
    else:
        for k, v in want.items():
            assert got[k] == v, k


def test_vendored_cases_match_the_contract():
    here = os.environ.get("GINNUNG_CONTRACTS_DIR")
    theirs = (Path(here) if here else REPO_ROOT.parent / "infrastructure" / "contracts") \
        / "git-workspace" / "project-layout-cases.json"
    if not theirs.is_file():
        pytest.skip("the git-workspace contract is not on this machine (set GINNUNG_CONTRACTS_DIR)")
    assert CASES.read_bytes().replace(b"\r\n", b"\n") == theirs.read_bytes().replace(b"\r\n", b"\n")


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "clone"
    repo.mkdir()
    _git(repo, "init", "--quiet")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "core.autocrlf", "false")
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "add", "--all")
    _git(repo, "commit", "--quiet", "-m", "layout 1")
    return repo


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(CLI), *args], capture_output=True, text=True, encoding="utf-8")


@needs_git
def test_migrate_moves_a_clone_with_its_history(tmp_path):
    repo = _repo(tmp_path, {
        "ginnung.json": json.dumps({"schemaVersion": 1, "projectId": "P0003", "name": "Carport"}),
        ".gitattributes": "model/** -text\n",
        ".gitignore": "model/output.ifc\n",
        "model/output.py": "# the model\n",
        "model/site.py": "# the site\n",
        "model/views/plan.json": "{}\n",
        "model/evidence/sill/scene.json": "{}\n",
        "survey/index.json": "{}\n",
    })
    (repo / "model" / "output.ifc").write_text("ISO-10303-21;\n", encoding="utf-8")  # ignored: compiled
    done = _cli("--json", "migrate", str(repo))
    assert done.returncode == 0, done.stdout + done.stderr
    out = json.loads(done.stdout)
    assert out["moved"] == 4 and out["untracked"] == ["output.ifc"]
    assert not (repo / "model").exists()
    assert (repo / "project/models/main/output.ifc").is_file()
    assert json.loads((repo / "project/scene.json").read_text(encoding="utf-8")) == {
        "scene": "1.0", "active": "main", "items": [
            {"id": "main", "kind": "model", "title": "Carport", "source": {"kind": "lite-step"}},
            {"id": "site", "kind": "model", "title": "Site", "source": {"kind": "lite-step"}}]}
    assert (repo / ".gitattributes").read_text(encoding="utf-8") == "project/** -text\n"
    assert out["reignored"] == ["project/models/main/output.ifc"]
    assert (repo / ".gitignore").read_text(encoding="utf-8").endswith("/project/models/main/output.ifc\n")
    staged = _git(repo, "status", "--porcelain").splitlines()
    assert not any(line.startswith("??") for line in staged), "the compiled output.ifc stays ignored"
    assert "R  model/site.py -> project/models/site/output.py" in staged
    assert "R  model/evidence/sill/scene.json -> project/evidence/sill/evidence.json" in staged
    assert "A  project/scene.json" in staged
    _git(repo, "commit", "--quiet", "-m", "move")
    log = _git(repo, "log", "--follow", "--format=%s", "--", "project/models/main/output.py").splitlines()
    assert log == ["move", "layout 1"], "history follows the rename"
    again = _cli("migrate", str(repo))
    assert again.returncode == 1 and "already moved" in again.stderr


def test_plan_refuses_a_file_that_another_move_needs_as_a_folder():
    paths = ["model/uploads/hall.ifc", "model/hall.ifc/notes.txt"]
    with pytest.raises(L.LayoutError, match="a folder"):
        L.plan(paths)


@needs_git
def test_migrate_checks_untracked_files_and_links_before_moving_anything(tmp_path):
    repo = _repo(tmp_path, {"model/output.py": "# v1\n", "model/views/plan.json": "{}\n"})
    (repo / "model" / "views" / "draft.json").write_text("{}", encoding="utf-8")  # untracked, would move fine
    # a collision among untracked files is found before any git mv runs
    (repo / "model" / "evidence" / "s").mkdir(parents=True)
    (repo / "model" / "evidence" / "s" / "scene.json").write_text("{}", encoding="utf-8")
    (repo / "model" / "evidence" / "s" / "evidence.json").write_text("{}", encoding="utf-8")
    done = _cli("migrate", str(repo))
    assert done.returncode == 1 and "is taken" in done.stderr, done.stderr
    assert (repo / "model" / "output.py").is_file() and not (repo / "project").exists(), "nothing moved"
    assert _git(repo, "status", "--porcelain", "--untracked-files=no") == ""


@needs_git
def test_migrate_refuses_a_linked_gitattributes(tmp_path):
    repo = _repo(tmp_path, {"model/output.py": "# v1\n", "elsewhere.txt": "model/** -text\n"})
    try:
        (repo / ".gitattributes").symlink_to(repo / "elsewhere.txt")
    except OSError:
        pytest.skip("this machine cannot make symbolic links")
    done = _cli("migrate", str(repo))
    assert done.returncode == 1 and "symbolic link" in done.stderr
    assert (repo / "elsewhere.txt").read_text(encoding="utf-8") == "model/** -text\n"
    assert (repo / "model" / "output.py").is_file()


@needs_git
def test_migrate_refuses_uncommitted_changes_and_both_folders(tmp_path):
    repo = _repo(tmp_path, {"model/output.py": "# v1\n"})
    (repo / "model" / "output.py").write_text("# v2\n", encoding="utf-8")
    done = _cli("migrate", str(repo))
    assert done.returncode == 1 and "uncommitted" in done.stderr
    assert (repo / "model" / "output.py").read_text(encoding="utf-8") == "# v2\n", "nothing was touched"
    _git(repo, "checkout", "--", "model/output.py")
    (repo / "project").mkdir()
    (repo / "project" / "notes.txt").write_text("x", encoding="utf-8")  # untracked, still a second folder
    done = _cli("migrate", str(repo))
    assert done.returncode == 1 and "both model/ and project/" in done.stderr
    assert (repo / "model" / "output.py").is_file()


def test_a_layout_2_model_imports_the_shared_modules(tmp_path):
    proj = tmp_path / "project"
    (proj / "modules").mkdir(parents=True)
    (proj / "modules" / "__init__.py").write_text("", encoding="utf-8")
    (proj / "modules" / "sizes.py").write_text("WALL_MM = 180\n", encoding="utf-8")
    model = proj / "models" / "main" / "output.py"
    model.parent.mkdir(parents=True)
    model.write_text("import lite_step\nimport modules.sizes\nprint('wall', modules.sizes.WALL_MM)\n",
                     encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    done = subprocess.run([sys.executable, str(model)], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "wall 180"


def test_project_root_only_for_a_model_folder(tmp_path):
    assert L.project_root(tmp_path / "project" / "models" / "main" / "output.py") == (tmp_path / "project").resolve()
    assert L.project_root(tmp_path / "model" / "output.py") is None
    assert L.project_root(tmp_path / "project" / "models" / "Main" / "output.py") is None
    assert L.project_root(tmp_path / "project" / "views" / "x" / "a.py") is None
