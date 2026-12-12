"""A copy of Lite-STEP for a blind test run (README "Review: the rubber-ducky flow"; the L<x> tests an outside
agent runs): the committed tree at a commit, less the test-scene generator, as one commit with no history.

What is left out, so the copy holds nothing of the answer:

- ``tools/factortest/`` (the scenes, their specs, the renderer's jobs, this script), all but a README cut to the
  sections that teach the method (``KEEP``): the setting up, a run, the figure and the sun, a graph from named
  points, the review, and the frames. The sections that describe a scene (L1, L3, L4, ...) go.
- every test file that imports ``tools.factortest``.

Usage (from the repository root)::

    python tools/factortest/blind_copy.py <empty folder> [--ref HEAD] [--handoff <folder> --level L5]

``--handoff`` copies a handoff folder (``cli.py handoff``) into ``handoff/<level>/`` of the copy, uncommitted.
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEEP = ("Setting up", "A run", "The resulting model", 'The figure "1" and the sun', "A graph from named points",
        "Review: the rubber-ducky flow", "Frames and conventions")


def blind_readme(text: str) -> str:
    """The harness README with only the ``KEEP`` sections (a section runs to the next heading of its level or
    higher), its opening kept up to the line that lists what is built (that names the scenes)."""
    lines = text.splitlines()
    out, keep, level = [], True, 1
    for ln in lines:
        m = re.match(r"^(#+) (.*)", ln)
        if m:
            lvl, title = len(m.group(1)), m.group(2)
            if lvl == 1:
                keep, level = True, 1
            elif keep and level > 1 and lvl > level:
                pass                                          # a subsection of a kept section
            else:
                keep, level = any(title.startswith(k) for k in KEEP), lvl
        elif keep and level == 1 and ln.startswith("Built so far"):
            keep = False
        if keep:
            out.append(ln)
    return "\n".join(out).rstrip() + "\n"


def _imports_factortest(path: Path) -> bool:
    return "tools.factortest" in path.read_text(encoding="utf-8", errors="replace")


def _commit(ref: str) -> str:
    """The full commit a ref names in this repository. A ref is a name (letters, digits, ``._/-~^``), never an
    option: anything else is refused before git sees it."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/~^-]{0,199}", ref):
        raise SystemExit(f"not a git ref: {ref!r}")
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"],
                         check=True, capture_output=True, text=True).stdout.strip()
    if not re.fullmatch(r"[0-9a-f]{40,64}", sha):
        raise SystemExit(f"git gave no commit for {ref!r}")
    return sha


def make(dest: Path, ref: str = "HEAD") -> str:
    """Writes the copy into ``dest`` (empty or absent; outside this repository) and commits it. Returns the
    commit."""
    dest = Path(dest).resolve()
    if dest == ROOT or ROOT in dest.parents:
        raise SystemExit(f"{dest} is inside the repository: the copy goes beside it")
    if dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} is not empty")
    commit = _commit(ref)
    sha = commit[:7]
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", commit], check=True,
                         capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(dest, filter="data")
    harness = dest / "tools" / "factortest"
    readme = blind_readme((harness / "README.md").read_text(encoding="utf-8"))
    shutil.rmtree(harness)
    harness.mkdir()
    (harness / "README.md").write_text(readme, encoding="utf-8", newline="\n")
    dropped = [p for p in sorted((dest / "lite_step" / "tests").glob("test_*.py")) if _imports_factortest(p)]
    for p in dropped:
        p.unlink()
    left = [str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".md")
            and "factortest" in p.read_text(encoding="utf-8", errors="replace")
            and re.search(r"scenes/L\d|scene\.py|worm\.py|render\.py", p.read_text(encoding="utf-8", errors="replace"))
            and "factortest/README.md" not in str(p).replace("\\", "/")]
    git = ["git", "-C", str(dest)]
    subprocess.run(git + ["init", "-q", "-b", "main"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    msg = f"Lite-STEP at {sha}, without the test-scene generator"
    # git's own identity (the copy stays local); a neutral one where git has none (a CI runner)
    who = subprocess.run(git + ["config", "user.email"], capture_output=True, text=True).stdout.strip()
    ident = [] if who else ["-c", "user.name=lite-step", "-c", "user.email=lite-step@localhost"]
    subprocess.run(["git", "-C", str(dest), *ident, "commit", "-q", "-m", msg], check=True)
    print(f"{dest}: {msg}; dropped {len(dropped)} test file(s): {', '.join(p.name for p in dropped)}")
    if left:
        print("files that still name the harness's insides (check they hold no answer):\n  " + "\n  ".join(left))
    return subprocess.run(git + ["rev-parse", "--short", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dest", type=Path)
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--handoff", type=Path)
    ap.add_argument("--level")
    a = ap.parse_args(argv)
    make(a.dest, a.ref)
    if a.handoff:
        if not a.level:
            raise SystemExit("--handoff needs --level")
        shutil.copytree(a.handoff, a.dest / "handoff" / a.level)
        print(f"handoff -> {a.dest / 'handoff' / a.level} (uncommitted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
