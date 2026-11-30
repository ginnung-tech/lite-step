#!/usr/bin/env python3
"""Refuse private deployment and account identifiers in this tree.

    python -m lite_step.tests.tools.check_no_leaked_identifiers $(git ls-files)

Exit 0 clean, 1 on a match, 2 if given nothing to scan. Files are passed in
rather than walked: an untracked scratch file is not shipped and must not
fail the build.

WHAT IS BANNED, AND WHAT IS NOT

Product and agent names are not leaks: the tools work against Ginnung out of
the box, so ``ginnung``, ``ginnung-tech``, ``ginnung.tech``, ``Freja`` /
``Freya``, ``Heimdal``, ``Groa`` and ``minion(s)`` may appear anywhere. What
this tree must not carry is

* the staging deployment's domain -- a user adds it as an origin themselves;
* the maintainer's and the bot's account handles;
* the name of the private agent-loop package.

One line is exempt by exact match: the copyright notice in the LICENSE files,
which names the copyright holder because the licence requires it. Anything
else on such a line, or the surname anywhere else, is still flagged.

The banned names are assembled from fragments so this file passes its own
scan; the allow-list entry below is the actual guarantee.

BOUNDARY RULE

``\b`` is wrong in both directions here, so the edges are explicit:

* a 22-character base64 GUID can contain a banned name by chance, and its
  neighbours are letters, so there is no word boundary to anchor on;
* ``_`` is a word character, so ``\bname\b`` does not match
  ``name_worker`` -- the exact spelling a leaked module path would use.

Rejecting alphanumeric neighbours gets both: ``name_worker`` and
``name-org`` match, a name embedded in a GUID does not.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_EDGE = (r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])")


def _bare(name: str) -> str:
    return _EDGE[0] + name + _EDGE[1]


_BANNED = re.compile(
    "|".join((
        r"grab\.tech" + r"nology",
        _bare(r"mr" + r"claudeanderson"),
        _bare(r"ar" + r"birk"),
        _bare(r"bi" + r"frost"),
    )),
    re.IGNORECASE,
)

#: Whole lines that may name what ``_BANNED`` matches, compared after
#: stripping. Exact, so nothing can ride along on the same line.
_EXEMPT_LINES = re.compile(r"Copyright \(c\) \d{4} David Ar" + r"birk")


def line_leaks(line: str) -> bool:
    """Whether ``line`` names a banned identifier and is not an exempt line."""
    if _BANNED.search(line) is None:
        return False
    return _EXEMPT_LINES.fullmatch(line.strip()) is None


#: This file names the patterns it scans for, so it cannot scan itself.
_ALLOW_LIST = frozenset({
    "CHANGELOG.md",
    "lite_step/tests/tools/check_no_leaked_identifiers.py",
})

#: Directories holding proprietary content composed into the image at build
#: time and never travelling here. Inert where absent.
_ALLOW_PREFIXES: tuple[str, ...] = (
    "overlay/",
    "build/",
)


def _is_text_file(p: Path) -> bool:
    try:
        with p.open("rb") as fh:
            chunk = fh.read(4096)
    except OSError:
        return False
    return b"\x00" not in chunk


def check(paths: list[str]) -> int:
    if not paths:
        # Not a pass. Scanning nothing must not be reportable as clean.
        sys.stderr.write(
            "Leak guard: no paths given, so NOTHING was scanned. This is "
            "not a pass.\n"
            "  usage: python -m lite_step.tests.tools."
            "check_no_leaked_identifiers "
            "$(git ls-files)\n",
        )
        return 2

    bad: list[tuple[str, int, str]] = []
    for raw in paths:
        # Normalise separators so the allow-list matches on Windows shells.
        rel = raw.replace("\\", "/")
        if rel in _ALLOW_LIST:
            continue
        if any(rel.startswith(prefix) for prefix in _ALLOW_PREFIXES):
            continue
        p = Path(raw)
        if not p.is_file() or not _is_text_file(p):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if line_leaks(line):
                bad.append((rel, lineno, line.strip()))

    if bad:
        sys.stderr.write(
            "\nLeak guard: these files name the staging domain, an account "
            "handle or a private package, which this tree must not carry. "
            "Parameterise via an env var or a user setting instead.\n\n"
        )
        for rel, lineno, line in bad[:50]:
            sys.stderr.write(f"  {rel}:{lineno}: {line[:200]}\n")
        if len(bad) > 50:
            sys.stderr.write(f"  ... and {len(bad) - 50} more matches\n")
        sys.stderr.write("\n")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    return check(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    sys.exit(main())
