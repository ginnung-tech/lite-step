"""tools/results: the factortest-result check a blind copy keeps (it has no scorer)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).resolve().parent / "fixtures" / "factortest-result"


def _run(path: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "tools.results", "check", str(path)], check=False, cwd=ROOT,
                          capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})


def test_check_says_ok_for_the_contracts_examples_and_exits_0():
    for name in ("result_boxes.json",):
        r = _run(FIX / name)
        assert r.returncode == 0 and r.stdout.strip() == "ok", r.stdout


def test_check_lists_what_the_scorer_would_refuse_and_exits_1(tmp_path):
    """The shape of the run-5 L1 result (2026-12-16): 1.2 fields in a 1.0 file, a status off the list."""
    doc = json.loads((FIX / "result_boxes.json").read_text(encoding="utf-8"))
    doc["version"] = "1.0"
    doc["status"] = "candidate"
    p = tmp_path / "result.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    r = _run(p)
    assert r.returncode == 1
    assert "status: a field of 1.2, not of 1.0" in r.stdout and "the scorer refuses this file" in r.stdout


def test_the_scorer_reads_results_through_the_same_check():
    from tools.factortest import score
    from tools.results import contract
    assert score.validate is contract.validate and score.ResultError is contract.ResultError


def test_a_blind_copy_keeps_the_check_and_alignment_no_longer_needs_the_scorer():
    """A blind copy drops tools/factortest; the check and ``alignment.add_to_result`` (which validates the result
    it writes) must not import from there."""
    for f in (ROOT / "tools" / "results").glob("*.py"):
        assert "tools.factortest" not in f.read_text(encoding="utf-8"), f
    src = (ROOT / "tools" / "factorgraph" / "alignment.py").read_text(encoding="utf-8")
    assert "from tools.factortest" not in src


def test_the_check_refuses_a_boxs_corners_as_a_flat_list():
    """DeepSeek's L1 seed-4 and seed-6 runs (2026-12-16) wrote the 8 corners as 24 numbers: the check said ok and
    the scorer refused the file (8 x 3, not 24)."""
    from tools.results import contract
    doc = json.loads((FIX / "result_boxes.json").read_text(encoding="utf-8"))
    name = next(k for k in doc["shape"] if k.endswith(".corners"))
    assert contract.check(doc) == []
    doc["shape"][name]["value"] = [x for row in doc["shape"][name]["value"] for x in row]
    problems = contract.check(doc)
    assert any(name in p and "rows" in p for p in problems), problems
