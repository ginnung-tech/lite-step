"""Smoke-test the instructions available to a local or blind agent."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "agents" / "heimdal"


def test_references_reachable_and_contained():
    pending = [GUIDE / "SKILL.md"]
    seen = set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for link in re.findall(r"\]\(([^)#]+\.md)\)", path.read_text(encoding="utf-8")):
            target = (path.parent / link).resolve()
            assert target.is_relative_to(GUIDE) and target.is_file()
            pending.append(target)
    assert set(GUIDE.rglob("*.md")) == seen


def test_repair_does_not_require_the_solver_manual():
    repair = (GUIDE / "references/repair.md").read_text(encoding="utf-8")
    assert "survey/plan.json" in repair and "checkSpec" in repair
    assert "fields.md" in repair and "solve.md" not in repair


def test_blind_entry_exposes_scale_and_result_gate():
    blind = (GUIDE / "references/blind.md").read_text(encoding="utf-8")
    assert "relative_scale" in blind and "tools.results check" in blind
    assert "alignment.add_to_result" in blind
    assert "plan begin" not in blind


def test_startup_is_smaller_than_one_tenth_of_old_guide():
    assert (GUIDE / "SKILL.md").stat().st_size < 6900
    assert (ROOT / "AGENTS.md").stat().st_size < 5500
