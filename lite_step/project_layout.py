"""A project repository's layout (contract ``git-workspace``, "The repository layout"): layout 1 is ``model/``,
layout 2 is ``project/`` (one ``scene.json``, a folder per model). This module tells them apart, puts
``project/`` on ``sys.path`` so a model imports the shared ``modules`` package, and moves a layout-1 repository to
layout 2 (``lite-step project migrate``).

``plan`` is a port of the contract's reference ``layout.py``; ``lite_step/tests/fixtures/git-workspace/
project-layout-cases.json`` is the contract's set of cases, vendored, and the tests hold ``plan`` to every one.
Standard library only.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

OLD, NEW = "model/", "project/"
#: folders of model/ that have their own folder under project/ (the rest is the model's working folder)
OWN_FOLDERS = ("modules", "layers", "evidence", "views", "presentations", "simulations")
IFC = re.compile(r"\.ifc(\.ginnung-ref)?$", re.IGNORECASE)
ATTR_OLD, ATTR_NEW = "model/** -text", "project/** -text"
MODEL_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")


def model_id_of(source: str | Path) -> str | None:
    """The model id of a script at ``project/models/<id>/output.py`` (contract repo-files 1.5); None elsewhere."""
    p = Path(source)
    parts = p.parts
    if len(parts) >= 4 and p.name == "output.py" and parts[-3] == "models" and parts[-4] == "project" \
            and MODEL_ID.match(parts[-2]):
        return parts[-2]
    return None


class LayoutError(Exception):
    """The repository is not one the move may touch; the message names why."""


def layout(paths: list[str]) -> str:
    """``model`` (layout 1), ``project`` (layout 2) or ``empty``. Both folders is refused: a half-finished move."""
    old = any(p.startswith(OLD) for p in paths)
    new = any(p.startswith(NEW) for p in paths)
    if old and new:
        raise LayoutError("the repository has both model/ and project/: finish or undo the move by hand")
    return "model" if old else "project" if new else "empty"


def _ifc_model(rels: list[str]) -> str | None:
    if "output.py" in rels:
        return None
    found = [r for r in rels if IFC.search(r) and r.split("/")[0] not in OWN_FOLDERS
             and not r.startswith(".ginnung/")]
    if len(found) > 1:
        raise LayoutError(f"model/ holds {len(found)} IFC files and no output.py ({', '.join(sorted(found))}): "
                          "which one is the model is not guessed")
    return found[0] if found else None


def target(rel: str, ifc: str | None) -> str:
    """Where ``model/<rel>`` goes."""
    top = rel.split("/")[0]
    if rel == "site.py":
        return NEW + "models/site/output.py"
    if rel.startswith(".ginnung/site/"):
        return NEW + "models/site/.ginnung/output/" + rel[len(".ginnung/site/"):]
    if top == "evidence":
        parts = rel.split("/")
        if len(parts) == 3 and parts[2] == "scene.json":
            return f"{NEW}evidence/{parts[1]}/evidence.json"
    if top in OWN_FOLDERS:
        return NEW + rel
    if ifc is not None and rel == ifc:
        return NEW + "models/main/" + rel.split("/")[-1]
    return NEW + "models/main/" + rel


def scene(rels: list[str], ifc: str | None, title: str | None) -> dict:
    items = [{"id": "main", "kind": "model", "title": title or "Model",
              "source": {"kind": "ifc" if ifc is not None else "lite-step"}}]
    if "site.py" in rels:
        items.append({"id": "site", "kind": "model", "title": "Site", "source": {"kind": "lite-step"}})
    return {"scene": "1.0", "active": "main", "items": items}


def plan(paths: list[str], title: str | None = None, gitattributes: str | None = None) -> dict:
    """``{moves: {old: new}, scene, gitattributes}`` for a layout-1 repository's committed ``paths``; LayoutError
    otherwise. ``title`` is ``ginnung.json``'s ``name``; ``gitattributes`` the root file's text (None: none)."""
    kind = layout(paths)
    if kind != "model":
        raise LayoutError("nothing to move: the repository has no model/" if kind == "empty"
                          else "already moved: the repository has project/")
    rels = sorted(p[len(OLD):] for p in paths if p.startswith(OLD))
    ifc = _ifc_model(rels)
    if "output.py" not in rels and ifc is None:
        raise LayoutError("model/ holds neither output.py nor an IFC: there is no model to move")
    moves = {OLD + r: target(r, ifc) for r in rels}
    seen: dict[str, str] = {}
    for old, new in moves.items():
        if new in seen:
            raise LayoutError(f"{seen[new]} and {old} would both become {new}")
        seen[new] = old
    for new, old in seen.items():  # a file cannot also be a folder: model/a.ifc -> models/main/a.ifc vs a.ifc/x
        parts = new.split("/")
        for i in range(1, len(parts)):
            if "/".join(parts[:i]) in seen:
                raise LayoutError(f"{seen['/'.join(parts[:i])]} would become {'/'.join(parts[:i])}, "
                                  f"a folder {old} needs")
    attrs = gitattributes
    if attrs is not None and ATTR_OLD in attrs.splitlines():
        attrs = "\n".join(ATTR_NEW if line == ATTR_OLD else line for line in attrs.splitlines()) + "\n"
    elif attrs is None or ATTR_NEW not in attrs.splitlines():
        attrs = (attrs or "") + ("" if not attrs or attrs.endswith("\n") else "\n") + ATTR_NEW + "\n"
    elif not attrs.endswith("\n"):
        attrs += "\n"
    return {"moves": moves, "scene": scene(rels, ifc, title), "gitattributes": attrs}


def _git(args: list[str], cwd: Path) -> str:
    done = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, encoding="utf-8")
    if done.returncode != 0:
        raise LayoutError(f"git {args[0]} failed: {(done.stderr or done.stdout).strip() or done.returncode}")
    return done.stdout


def migrate(folder: Path) -> dict:
    """Moves a clone from ``model/`` to ``project/`` in its working tree, with ``git mv`` so history follows, and
    writes ``project/scene.json`` and the ``.gitattributes`` line, staged. No commit. Refused with uncommitted
    changes under ``model/`` (they would move half-staged). Files Git does not track under ``model/`` (the
    compiled ``output.ifc``, caches) move by the same rules, so ``model/`` is gone afterwards and the clone is
    not read as both layouts. Returns ``{moved, untracked, scene}``."""
    folder = Path(folder)
    tracked = [p for p in _git(["ls-files", "-z"], folder).split("\0") if p]
    descriptor = folder / "ginnung.json"
    title = None
    if descriptor.is_file():
        try:
            name = json.loads(descriptor.read_text(encoding="utf-8")).get("name")
            title = name if isinstance(name, str) and name.strip() else None
        except ValueError:
            pass
    attrs_path = folder / ".gitattributes"
    ignore_path = folder / ".gitignore"
    for f in (attrs_path, ignore_path):
        if f.is_symlink():  # writing would follow the link out of the clone
            raise LayoutError(f"{f.name} is a symbolic link: the move rewrites it, so make it a plain file first")
    attrs = attrs_path.read_text(encoding="utf-8") if attrs_path.is_file() else None
    if (folder / "project").exists():  # on disk, tracked or not: a reader would see both folders
        layout(tracked + ["project/"])
    out = plan(tracked, title, attrs)
    changed = _git(["status", "--porcelain", "--untracked-files=no", "--", "model"], folder).splitlines()
    if changed:
        raise LayoutError(f"model/ has {len(changed)} uncommitted change(s): commit or stash them first")
    ifc_rels = [o[len(OLD):] for o, n in out["moves"].items() if n.startswith(NEW + "models/main/")
                and IFC.search(o) and "/" not in n[len(NEW + "models/main/"):]]
    ifc = ifc_rels[0] if ifc_rels else None
    # Untracked files are planned in full before anything moves, so a refusal leaves the clone as it was.
    tracked_set = set(tracked)
    extra: dict[str, str] = {}
    model_dir = folder / "model"
    if model_dir.is_dir():
        for p in sorted(model_dir.rglob("*")):
            rel = p.relative_to(model_dir).as_posix()
            if OLD + rel in tracked_set:
                continue
            if p.is_symlink():
                raise LayoutError(f"model/{rel} is an untracked symbolic link: move or remove it by hand first")
            if p.is_file():
                extra[rel] = target(rel, ifc)
    taken = set(out["moves"].values())
    for rel, new in extra.items():
        if new in taken or (folder / new).exists() or any(t.startswith(new + "/") for t in taken):
            raise LayoutError(f"model/{rel} is not tracked and {new} is taken: move or remove it by hand first")
        taken.add(new)
    ignored = set()
    if extra:
        done = subprocess.run(["git", "check-ignore", "--no-index", "--stdin", "-z"], cwd=str(folder),
                              input="\0".join(OLD + r for r in extra) + "\0", capture_output=True, text=True,
                              encoding="utf-8")
        ignored = {p[len(OLD):] for p in done.stdout.split("\0") if p}
    for old, new in out["moves"].items():
        (folder / new).parent.mkdir(parents=True, exist_ok=True)
        _git(["mv", "--", old, new], folder)
    untracked = []
    for rel, new in extra.items():
        dest = folder / new
        dest.parent.mkdir(parents=True, exist_ok=True)
        (model_dir / rel).replace(dest)
        untracked.append(rel)
    if model_dir.is_dir():
        for d in sorted((q for q in model_dir.rglob("*") if q.is_dir()), key=lambda q: -len(q.parts)):
            d.rmdir()
        model_dir.rmdir()
    # Files the old rules ignored (the compiled output.ifc, caches) stay ignored where they land.
    reignore = []
    if ignored:
        news = [extra[r] for r in sorted(ignored)]
        done = subprocess.run(["git", "check-ignore", "--no-index", "--stdin", "-z"], cwd=str(folder),
                              input="\0".join(news) + "\0", capture_output=True, text=True, encoding="utf-8")
        still = {p for p in done.stdout.split("\0") if p}
        reignore = [n for n in news if n not in still]
    if reignore:
        text = ignore_path.read_text(encoding="utf-8") if ignore_path.is_file() else ""
        text += ("" if not text or text.endswith("\n") else "\n") + \
            "# moved from model/ by lite-step project migrate\n" + "".join(f"/{n}\n" for n in reignore)
        ignore_path.write_text(text, encoding="utf-8", newline="\n")
    scene_path = folder / "project" / "scene.json"
    scene_path.write_text(json.dumps(out["scene"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
                          newline="\n")
    attrs_path.write_text(out["gitattributes"], encoding="utf-8", newline="\n")
    _git(["add", "--", "project/scene.json", ".gitattributes"] + ([".gitignore"] if reignore else []), folder)
    return {"moved": len(out["moves"]), "untracked": untracked, "reignored": reignore, "scene": out["scene"]}


def project_root(script: str | Path) -> Path | None:
    """``project/`` when ``script`` is a model's file in layout 2 (``project/models/<id>/<file>``), else None."""
    p = Path(script).resolve()
    if len(p.parts) >= 4 and p.parent.parent.name == "models" and p.parent.parent.parent.name == "project" \
            and MODEL_ID.fullmatch(p.parent.name):
        return p.parent.parent.parent
    return None


def add_project_modules(script: str | Path | None) -> Path | None:
    """Puts ``project/`` on ``sys.path`` (once, after the script's own folder) when ``script`` is a layout-2 model,
    so ``import modules.<name>`` finds ``project/modules/``. Returns the folder added, or None."""
    if not script:
        return None
    root = project_root(script)
    if root is None or not (root / "modules").is_dir():
        return None
    s = str(root)
    if s not in sys.path:
        sys.path.insert(1 if sys.path else 0, s)
    return root
