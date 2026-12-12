"""The blind copy an outside agent runs a test in (tools/factortest/blind_copy.py): nothing of the answer in it."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from tools.factortest import blind_copy as B

README = """# The harness

Intro that teaches.

Built so far: L0, L1 and the scene of this test.

## Setting up

Install.

## L5: the answer

The true shape.

### Its sizes

The true sizes.

## Review: the rubber-ducky flow

How to review.

### A deck

The deck.

## Files

scene.py
"""


def test_the_readme_keeps_the_method_and_drops_every_scene():
    out = B.blind_readme(README)
    assert "Intro that teaches." in out and "Install." in out and "How to review." in out and "The deck." in out
    for leak in ("Built so far", "the answer", "The true shape.", "The true sizes.", "scene.py"):
        assert leak not in out, leak


@pytest.mark.parametrize("ref", ["--output=/tmp/x", "-c", "a b", "HEAD;rm", ""])
def test_a_ref_that_is_not_a_name_is_refused_before_git_sees_it(ref):
    with pytest.raises(SystemExit, match="not a git ref"):
        B._commit(ref)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_copy_has_no_generator_no_tests_of_it_and_no_history(tmp_path):
    dest = tmp_path / "copy"
    B.make(dest, "HEAD")
    assert sorted(p.name for p in (dest / "tools" / "factortest").iterdir()) == ["README.md"]
    tests = dest / "lite_step" / "tests"
    assert not [p for p in tests.glob("test_*.py") if "tools.factortest" in p.read_text(encoding="utf-8")]
    assert not (tests / "test_tools_factortest_blind_copy.py").exists()
    log = subprocess.run(["git", "-C", str(dest), "log", "--oneline"], capture_output=True, text=True, check=True)
    assert len(log.stdout.strip().splitlines()) == 1, "one commit, no history"
    with pytest.raises(SystemExit, match="not empty"):
        B.make(dest, "HEAD")
