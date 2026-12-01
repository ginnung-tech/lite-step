#!/usr/bin/env python3
"""Leak guard: refuse text that must never reach this public repository.

Three kinds of text are refused:

* the staging domain (and any subdomain of it);
* personal names and handles (the owner's handle, which also matches the
  surname in the owner's real name, the bot account's handle, and one
  private machine name);
* secrets: API keys, access tokens, JWTs, private keys and connection
  strings that carry a password.

Product and agent names are NOT leaks: ginnung, ginnung-tech, ginnung.tech,
Freja/Freya, Heimdal, Gróa (also spelled Groa), minions, lite-step. The
tools work with Ginnung out of the box.

The one allow-list entry: the copyright line of the MIT licence, in the three
licence files that carry it. It is matched by file AND by the exact line
shape, so nothing else in those files is exempt.

Two scans, both run in CI:

    python .github/leak_guard/leak_guard.py tree
        every tracked file at HEAD (content and path), so an old leak
        cannot sit in the tree while new pull requests pass;

    python .github/leak_guard/leak_guard.py diff <base-sha>
        the lines a pull request adds, its file paths and the messages
        of its commits (a commit message is history; once merged it is
        public for good).

A hit prints file, line and the KIND of leak, never the matched text, so a
real secret is not copied into a public CI log (a hit in a file path prints
the path with the refused span replaced by ``***``). Exit 1 on any hit, 2 when
nothing was scanned (that is not a pass), 0 when clean.

Every pattern below is assembled from split strings so this file never
spells what it refuses. That is why this file needs no exemption.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# What is refused
# --------------------------------------------------------------------------

_I = re.IGNORECASE

#: (kind, pattern). The kind is what gets printed; the match never is.
_PERSONAL = "personal name or handle"

RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # The staging domain and every subdomain of it.
    ("staging domain", re.compile(r"gr" + r"ab\.techno" + r"logy", _I)),
    # Personal handles. The owner's handle is also the surname in the
    # owner's real name, so this one rule refuses both.
    (_PERSONAL, re.compile(r"ar" + r"birk", _I)),
    (_PERSONAL, re.compile(r"mr" + r"claude" + r"anderson", _I)),
    (_PERSONAL, re.compile(r"bif" + r"rost", _I)),
    # Secrets. Shapes from the providers' published token formats.
    ("private key", re.compile(r"-----BEGIN ([A-Z0-9]+ )*PRIVATE" + r" KEY-----")),
    ("AWS access key", re.compile(r"\b(?:AK" + r"IA|AS" + r"IA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]" + r"_[A-Za-z0-9]{36,}\b")),
    ("GitHub token", re.compile(r"\bgithub" + r"_pat_[A-Za-z0-9_]{22,}")),
    ("LLM provider API key", re.compile(r"\bsk" + r"-(?:ant-|or-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("Google API key", re.compile(r"\bAI" + r"za[0-9A-Za-z_-]{35}")),
    ("Slack token", re.compile(r"\bxo" + r"x[abprs]-[A-Za-z0-9-]{10,}")),
    ("Stripe key", re.compile(r"\b[rs]k" + r"_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("Hugging Face token", re.compile(r"\bh" + r"f_[A-Za-z0-9]{30,}")),
    ("Fly.io token", re.compile(r"\bFly" + r"V1 fm\d_")),
    ("JWT", re.compile(r"\bey" + r"J[A-Za-z0-9_-]{8,}\.ey" + r"J[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}")),
    # scheme://user:password@host. A bare scheme://host is fine, and so is
    # a password that is plainly a placeholder: <...>, ${...}, $VAR, ***,
    # or the word itself (user:pass@, user:password@, x:changeme@).
    ("connection string with a password", re.compile(
        r"\b[a-z][a-z0-9+.-]*://[^\s/:@'\"<>]+:"
        r"(?![<$*{])(?!(?:pass(?:word)?|pwd?|secret|changeme|x+)@)"
        r"[^\s/@'\"<>]{3,}@[^\s'\"<>]+", _I)),
    # key = "long-opaque-value". Catches a provider whose token shape is not
    # listed above, so long as it is assigned to something named like one.
    # Opaque = 24+ token characters with a digit and no dot, so a NAME such
    # as "tool.storageKeyName" kept under a *_SECRET_KEY constant is not hit.
    ("hard-coded secret", re.compile(
        r"(?:api[_-]?key|secret[_-]?key|client[_-]?secret|access[_-]?token|auth[_-]?token|pass"
        r"word)[\"']?\s*[:=]\s*[\"'](?=[^\"']*\d)[A-Za-z0-9/+_=-]{24,}[\"']", _I)),
)

# --------------------------------------------------------------------------
# What is allowed
# --------------------------------------------------------------------------

#: The licence files whose copyright line names the owner, as MIT requires.
LICENSE_FILES = frozenset({"LICENSE", "tools/blender/LICENSE", "tools/vscode/LICENSE"})
#: The exact copyright line. Any other line in those files is still scanned.
_COPYRIGHT = re.compile(r"Copyright \(c\) \d{4}(?:-\d{4})? [A-Z][a-z]+ [A-Z][a-z]+")

#: An IFC GlobalId: 22 characters of IFC's base64 alphabet in a quoted STEP
#: string. A random token the compiler rolls, not text anybody wrote, so it
#: is blanked in .ifc files before the scan (a GlobalId can spell a handle by
#: chance under IGNORECASE). Every other string in an IFC is still scanned.
_IFC_GUID = re.compile(r"'[0-9A-Za-z_$]{22}'")


def is_allowed_line(path: str, line: str) -> bool:
    return path in LICENSE_FILES and _COPYRIGHT.fullmatch(line.strip()) is not None


@dataclass(frozen=True)
class Hit:
    where: str   # file path, or "commit <sha>"
    line: int    # 0 = the path itself
    kind: str


def scan_lines(where: str, lines: Iterable[tuple[int, str]]) -> list[Hit]:
    """Scan numbered lines of one file (or message). ``where`` decides the
    allow-list and whether IFC GlobalIds are blanked."""
    hits: list[Hit] = []
    strip_guids = where.endswith(".ifc")
    for lineno, line in lines:
        if is_allowed_line(where, line):
            continue
        if strip_guids:
            line = _IFC_GUID.sub("''", line)
        # One hit per kind per line: two shapes of the same kind on one
        # line are one leak.
        kinds = dict.fromkeys(kind for kind, p in RULES if p.search(line))
        hits += [Hit(where, lineno, kind) for kind in kinds]
    return hits


def scan_text(where: str, text: str) -> list[Hit]:
    return scan_lines(where, enumerate(text.splitlines(), start=1))


def redact(text: str) -> str:
    """``text`` with every refused span replaced by ``***``."""
    for _, pattern in RULES:
        text = pattern.sub("***", text)
    return text


def scan_path_name(path: str) -> list[Hit]:
    """A refused name in a file path. The hit carries the path REDACTED,
    because the report prints it and must not print the matched text."""
    kinds = dict.fromkeys(kind for kind, p in RULES if p.search(path))
    return [Hit(redact(path), 0, kind) for kind in kinds]


# --------------------------------------------------------------------------
# Git plumbing
# --------------------------------------------------------------------------

def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True,
        encoding="utf-8", errors="replace",
    ).stdout


def _is_text(data: bytes) -> bool:
    return b"\x00" not in data[:8192]


def scan_tree() -> tuple[int, list[Hit]]:
    """Every tracked file at HEAD. Returns (files scanned, hits)."""
    paths = [p for p in _git("ls-files", "-z").split("\0") if p]
    hits: list[Hit] = []
    scanned = 0
    for rel in paths:
        hits += scan_path_name(rel)
        p = Path(rel)
        if not p.is_file():
            continue
        data = p.read_bytes()
        if not _is_text(data):
            continue
        scanned += 1
        hits += scan_text(rel, data.decode("utf-8", errors="replace"))
    return scanned, hits


def _target_path(header: str) -> str | None:
    """The new path from a ``+++ `` header; None for a deleted file."""
    target = header[4:]
    if target == "/dev/null":
        return None
    return target[2:] if target.startswith("b/") else target


def parse_added_lines(diff: str) -> dict[str, list[tuple[int, str]]]:
    """``git diff -U0`` output -> {path: [(new line number, text), ...]}.

    A ``+++ `` line is a file header only between ``diff --git`` and the
    first ``@@``. Inside a hunk it is an ADDED line that starts with ``++``,
    and reading it as a header would skip the lines after it.
    """
    added: dict[str, list[tuple[int, str]]] = {}
    path: str | None = None
    in_header = False
    lineno = 0
    for raw in diff.splitlines():
        if raw.startswith("diff --git "):
            in_header, path = True, None
        elif in_header and raw.startswith("+++ "):
            path = _target_path(raw)
            if path is not None:
                added.setdefault(path, [])
        elif raw.startswith("@@"):
            in_header = False
            m = re.search(r"\+(\d+)", raw)
            lineno = int(m.group(1)) if m else 0
        elif not in_header and raw.startswith("+") and path is not None:
            added[path].append((lineno, raw[1:]))
            lineno += 1
    return added


def scan_diff(base: str) -> tuple[int, list[Hit]]:
    """What the pull request adds since ``base``: lines, paths, commit messages."""
    diff = _git("diff", "-U0", "--no-color", "--no-ext-diff", "--text", f"{base}...HEAD")
    hits: list[Hit] = []
    scanned = 0
    for path, lines in parse_added_lines(diff).items():
        scanned += 1
        hits += scan_lines(path, lines)
    # Every path the PR adds or renames to, read on its own: a pure rename
    # (or a mode change, or an empty file) adds no lines, so the parse above
    # never sees its name.
    names = _git("diff", "--name-only", "-z", "--diff-filter=d", f"{base}...HEAD")
    for path in filter(None, names.split("\0")):
        scanned += 1
        hits += scan_path_name(path)
    log = _git("log", "--no-merges", "--format=%H%x00%B%x01", f"{base}..HEAD")
    for entry in log.split("\x01"):
        sha, _, message = entry.strip().partition("\x00")
        if sha:
            scanned += 1
            hits += scan_text(f"commit {sha[:12]}", message)
    return scanned, hits


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

USAGE = "usage: leak_guard.py tree | leak_guard.py diff <base-sha>"


def report(mode: str, scanned: int, hits: list[Hit]) -> int:
    if scanned == 0:
        # Zero files scanned is "nothing was checked", not "clean".
        sys.stderr.write(f"Leak guard ({mode}): NOTHING was scanned. This is not a pass.\n")
        return 2
    if not hits:
        print(f"Leak guard ({mode}): {scanned} scanned, clean.")
        return 0
    sys.stderr.write(
        f"Leak guard ({mode}): {len(hits)} hit(s). This repository is public: the staging\n"
        "domain, personal names and handles, and secrets must not be in it. Product\n"
        "names (ginnung, Freja, Heimdal, Groa, minions, lite-step) are fine.\n"
        "Matched text is not printed, so a real secret is not copied into this log.\n\n"
    )
    for h in hits[:100]:
        if h.line == 0:  # a path hit; the path is already redacted
            sys.stderr.write(f"  {h.where}: {h.kind} (in the file path)\n")
        else:
            sys.stderr.write(f"  {h.where}:{h.line}: {h.kind}\n")
    if len(hits) > 100:
        sys.stderr.write(f"  ... and {len(hits) - 100} more\n")
    sys.stderr.write(
        "\nA secret that reached a pushed commit is burnt: rotate it, then remove it.\n"
    )
    return 1


def main(argv: list[str]) -> int:
    if argv[:1] == ["tree"] and len(argv) == 1:
        return report("tree", *scan_tree())
    if argv[:1] == ["diff"] and len(argv) == 2 and argv[1].strip():
        return report("diff", *scan_diff(argv[1]))
    sys.stderr.write(USAGE + "\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
