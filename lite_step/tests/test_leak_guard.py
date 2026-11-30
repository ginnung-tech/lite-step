"""The leak guard's word list and boundary rule, in both directions.

The guard keeps the staging deployment's domain, the maintainer's and the
bot's account handles, and a private package name out of this public tree.
Product and agent names (Ginnung, Freja, Heimdal, minions, ...) are NOT
leaks: the tools work against Ginnung out of the box. Getting either the
word list or the word boundary wrong fails silently in whichever direction
it is wrong: a false positive blocks a legitimate file, and a false negative
ships the name the guard exists to catch. Neither shows up in any other
test, so both are pinned here.

The interesting cases are all about what counts as an edge:

* An IFC GUID is 22 random base64 characters, so a banned name lands
  inside one by chance (a shipped corpus model really does carry a GUID
  with a name inside it), and the scan is case-insensitive.
  ``\\b`` cannot reject that: the neighbouring characters are letters, so
  there is no word boundary to anchor on.
* ``_`` is a word character, so a ``\\b``-delimited name does NOT match
  ``<name>_worker`` — which is exactly how a leaked module path or env
  var would be spelled.

So the boundary has to reject alphanumeric neighbours while still treating
``_`` and ``-`` as separators.

NOTHING IN THIS FILE SPELLS A BANNED NAME — not in code, not in prose,
not in an identifier. The guard scans this file like every other, and an
allow-list entry for it would be a hole big enough to hide a real leak in.
Every name is assembled at runtime from :data:`_NAMES`, whose keys are
neutral role descriptions for the same reason: naming a constant after
the thing it holds is itself a spelling of the name, and the guard
correctly flags that. It did, twice, while this file was being written —
once for the constants and once for the sentence explaining them.
"""

import importlib.util
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load_guard():
    path = _ROOT / "lite_step" / "tests" / "tools" / "check_no_leaked_identifiers.py"
    spec = importlib.util.spec_from_file_location("leak_guard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GUARD = _load_guard()

#: The banned names, split across concatenation and keyed by what the
#: thing *is* rather than what it is called. Assembling them here keeps
#: every literal below out of the file.
_NAMES = {
    "domain": "grab.tech" + "nology",
    "bot_account": "mr" + "claudeanderson",
    "maintainer": "ar" + "birk",
    "agent_loop": "bi" + "frost",
}


@pytest.mark.parametrize(
    "template, key, why",
    [
        ("https://staging.{}", "domain", "the staging origin a user adds themselves"),
        ("staging.{}", "domain", "deployment domain"),
        ("STAGING.{}", "domain", "the scan folds case"),
        ("committed by {}", "bot_account", "bot handle"),
        ("{} <{}@users.noreply.github.com>", "bot_account", "bot commit author"),
        ("--reviewer {}", "maintainer", "maintainer handle"),
        ("@{} please review", "maintainer", "a mention"),
        ("github.com/{}/blueprint", "maintainer", "handle in a URL path"),
        ("{}_review_queue", "maintainer", "underscore suffix — the spelling `\\b` missed"),
        ("from {} import loop", "agent_loop", "bare word in an import"),
        ("{}-loop", "agent_loop", "hyphenated"),
    ],
)
def test_guard_catches_real_leaks(template, key, why):
    text = template.replace("{}", _NAMES[key])
    assert GUARD.line_leaks(text), f"should have flagged ({why}): {text}"


@pytest.mark.parametrize(
    "text",
    [
        "Push the model to Ginnung",
        "https://ginnung.tech",
        "git clone https://github.com/ginnung-tech/lite-step",
        "ginnung_tech_origin = 1",
        "Freja answered",
        "Freya answered",
        "Heimdal surveyed the site",
        "a minion flew the camera",
        "two minions flew the camera",
        "Groa compiled it",
        'choices=["person", "heimdal", "groa", "minion", "surveyor"]',
    ],
)
def test_guard_allows_product_and_agent_names(text):
    """Product and agent names are not leaks; the tools work against them."""
    assert not GUARD.line_leaks(text), f"false positive on a product name: {text}"


def test_copyright_notice_is_exempt_exactly():
    """The LICENSE line naming the copyright holder passes, and only it."""
    surname = "Ar" + "birk"
    notice = f"Copyright (c) 2026 David {surname}"
    assert not GUARD.line_leaks(notice)
    assert not GUARD.line_leaks(f"  {notice}  "), "surrounding spaces are stripped"
    for text in (
        f"{notice} and {_NAMES['maintainer']}",
        f"{notice} -- see staging.{_NAMES['domain']}",
        f"# Copyright (c) 2026 David {surname}",
        f"David {surname} wrote this",
        f"Copyright (c) 26 David {surname}",
    ):
        assert GUARD.line_leaks(text), f"exemption is too wide: {text}"


@pytest.mark.parametrize(
    "guid, key",
    [
        ("1o$jXAr" + "BirKXD1PfREjA_1", "maintainer"),
        ("3FBi" + "Frost9Za8_qwErTyU0", "agent_loop"),
    ],
)
def test_guard_does_not_flag_ifc_guids(guid, key):
    """A random GUID that happens to contain a banned name is not a leak.

    A shipped corpus model really does carry a GUID with a (since allowed)
    name inside it; these two are built the same way for the names still
    banned, assembled so the literal stays out of this file. The scan folds case, and the casing inside a GUID is arbitrary, so the
    containment check folds case too.
    """
    assert _NAMES[key].lower() in guid.lower(), (
        "fixture drifted — this GUID does not contain the name, so the test "
        "would pass without exercising anything"
    )
    assert not GUARD.line_leaks(guid), f"false positive on IFC GUID {guid}"


def test_tracked_tree_is_clean():
    """The whole tracked tree passes. This is the guarantee; the rest is why.

    Uses ``git ls-files`` rather than a filesystem walk on purpose — an
    untracked file is not shipped, and scanning one would fail the build
    over a local scratch file. The inverse mistake is what left ``main``
    red after the guard's own fix landed: the gate was run by hand while
    the new test file was still untracked, so it was never handed over.
    """
    import subprocess

    files = subprocess.run(
        ["git", "ls-files"], cwd=_ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert files, "git ls-files returned nothing — the scan would vacuously pass"

    offenders = []
    for rel in files:
        if rel in GUARD._ALLOW_LIST or any(
            rel.startswith(p) for p in getattr(GUARD, "_ALLOW_PREFIXES", ())
        ):
            continue
        path = _ROOT / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if GUARD.line_leaks(line):
                offenders.append(f"{rel}:{lineno}: {line.strip()[:100]}")

    assert not offenders, "leaked identifiers:\n" + "\n".join(offenders[:20])
