"""Heimdal's plan across rounds (tools/survey/plan.py, contract survey 1.5).

The fixtures are a real carport plan (2026-11-26/27): round 3 there moved the post height from 2465 (+/- 85) to
2060 (+/- 198) mm without saying so and dropped round 1's open items. Each rule below is what would have caught it.
The same checker runs when a host runs Heimdal; these tests hold the copy here to the same fixtures.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.survey import plan as sp  # noqa: E402
from tools.survey.__main__ import main  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "survey_plan"
REQ = "9f1c2e4a-0b7d-4c55-9f0e-2a1d6c3b8e71"


def _load(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))




# -- the checker agrees with the contract ------------------------------------------------------------------


@pytest.mark.parametrize("name", ["plan_1_5.json", "plan_round2_1_5.json", "plan_round3_ask_1_5.json"])
def test_valid_plans_pass_the_checker(name):
    plan = _load(name)
    assert sp.check_shape(plan) == []


@pytest.mark.parametrize("path", sorted((FIX / "invalid").glob("plan-*.json")), ids=lambda p: p.name)
def test_invalid_plans_fail_the_checker(path):
    plan = json.loads(path.read_text(encoding="utf-8"))
    assert sp.check_shape(plan), f"{path.name} passed the checker but breaks the contract"


# -- the rules across rounds -------------------------------------------------------------------------------


def test_round_two_as_written_keeps_every_rule():
    assert sp.check_rounds(_load("plan_1_5.json"), _load("plan_round2_1_5.json"), round_n=2, request=REQ) == []


def test_a_value_moved_beyond_its_uncertainty_without_a_change_is_refused():
    new = _load("plan_round2_1_5.json")
    new["changes"] = []
    bad = sp.check_rounds(_load("plan_1_5.json"), new, round_n=2, request=REQ)
    assert any("post-height" in b and "2465" in b and "2060" in b for b in bad), bad


def test_a_change_recorded_for_an_earlier_round_does_not_cover_this_one():
    new = _load("plan_round2_1_5.json")
    new["changes"][0]["round"] = 1
    assert any("post-height" in b for b in sp.check_rounds(_load("plan_1_5.json"), new, round_n=2, request=REQ))


def test_a_move_inside_the_two_readings_uncertainty_is_not_a_change():
    prev = _load("plan_1_5.json")
    new = _load("plan_round2_1_5.json")
    new["changes"] = []
    for i in new["items"]:
        if i["id"] == "post-height":
            i.update(value=2465 + 200, uncertainty=198)  # hypot(85, 198) = 215 > 200
    assert sp.check_rounds(prev, new, round_n=2, request=REQ) == []
    for i in new["items"]:
        if i["id"] == "post-height":
            i["value"] = 2465 + 220
    assert sp.check_rounds(prev, new, round_n=2, request=REQ)


def test_a_layout_whose_text_changes_is_a_change():
    new = _load("plan_round2_1_5.json")
    new["items"][0]["value"] = "4 rows of 3 posts"
    assert any("layout" in b for b in sp.check_rounds(_load("plan_1_5.json"), new, round_n=2, request=REQ))


def test_an_open_entry_that_vanishes_without_a_reason_is_refused():
    new = _load("plan_round2_1_5.json")
    new["closed"] = []  # photo-b dropped silently, as round 3 of the carport did
    bad = sp.check_rounds(_load("plan_1_5.json"), new, round_n=2, request=REQ)
    assert any("photo-b" in b for b in bad), bad


def test_an_item_that_vanishes_without_a_reason_is_refused_and_closing_it_is_enough():
    prev = _load("plan_1_5.json")
    new = _load("plan_round2_1_5.json")
    new["items"] = [i for i in new["items"] if i["id"] != "post"]
    assert any("item post " in b for b in sp.check_rounds(prev, new, round_n=2, request=REQ))
    new["closed"].append({"id": "post", "reason": "Merged into the post height item.", "round": 2})
    assert sp.check_rounds(prev, new, round_n=2, request=REQ) == []


def test_the_last_round_cannot_instruct_but_may_ask_with_the_instruction():
    prev = _load("plan_round2_1_5.json")
    ask = _load("plan_round3_ask_1_5.json")
    assert sp.check_rounds(prev, ask, round_n=3, request=REQ) == []
    instruct = copy.deepcopy(ask)
    instruct["decision"].update(kind="instruct", checkSpec=_load("plan_1_5.json")["decision"]["checkSpec"])
    instruct["decision"].pop("question")
    assert any("last of 3" in b for b in sp.check_rounds(prev, instruct, round_n=3, request=REQ))


def test_round_count_and_request_are_checked():
    plan = _load("plan_round2_1_5.json")
    assert any("decision.round must be 3" in b for b in sp.check_rounds(None, plan, round_n=3, request=REQ))
    assert any("decision.request" in b for b in sp.check_rounds(None, plan, round_n=2, request="another"))
    plan["decision"]["maxRounds"] = 9
    assert any("maxRounds" in b for b in sp.check_rounds(None, plan, round_n=2, request=REQ))


def test_a_plan_that_is_not_json_is_an_error_never_no_plan(tmp_path):
    (tmp_path / "survey").mkdir()
    assert sp.read_plan(tmp_path) is None
    (tmp_path / "survey" / "plan.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(sp.PlanError):
        sp.read_plan(tmp_path)


# -- rounds and what the request shows ---------------------------------------------------------------------


def test_rounds_are_counted_per_request(tmp_path):
    assert sp.next_round(tmp_path, REQ) == 1
    row = sp.append_iteration(tmp_path, _load("plan_1_5.json"), "2026-11-27T10:00:00Z", "a" * 64)
    assert (row["met"], row["total"], row["open"], row["contradictions"]) == (3, 4, 2, 0)
    other = _load("plan_1_5.json")
    other["decision"]["request"] = "another-request"
    sp.append_iteration(tmp_path, other, "2026-11-27T10:05:00Z")
    assert sp.next_round(tmp_path, REQ) == 2
    assert sp.next_round(tmp_path, "another-request") == 2
    assert sp.next_round(tmp_path, "a-third") == 1


def test_the_round_summary_is_what_the_request_shows():
    out = sp.round_summary(_load("plan_1_5.json"), _load("plan_round2_1_5.json"))
    assert out["changed"] == [{"item": "Post height, slab to beam", "from": "2465 mm", "to": "2060 mm",
                               "reason": _load("plan_round2_1_5.json")["changes"][0]["reason"]}]
    assert out["closed"] == [{"text": "Photo b (inside) is not labelled yet.",
                              "reason": "Labelled in round 2; its points agree with photos a and c."}]
    assert (out["round"], out["maxRounds"], out["decision"], out["met"], out["total"]) == (2, 3, "instruct", 4, 5)
    ask = sp.round_summary(_load("plan_round2_1_5.json"), _load("plan_round3_ask_1_5.json"))
    assert ask["question"] and ask["instruction"] and ask["changed"] == []


def test_a_unit_outside_the_contract_is_refused_on_text_items_too():
    # 2026-11-27: Heimdal wrote "unit": "layout" on text items; the schema refuses it, so must the checker
    plan = _load("plan_1_5.json")
    plan["items"][0]["unit"] = "layout"
    assert any("item layout: `unit` is \"layout\"; it is one of mm, deg, count, ratio" in b for b in sp.check_shape(plan))


def test_a_requests_first_round_reports_no_check():
    # 2026-11-27: round 1 of a new request said the last step's check failed (another request's step)
    plan = _load("plan_1_5.json")
    assert sp.check_rounds(None, plan, round_n=1, request=REQ) == []
    plan["decision"]["previousCheck"] = "failed"
    plan["decision"]["checkResult"] = {"sources": ["photo-a-outside-wide"], "measured": 40, "expected": 0,
                                       "tolerance": 15, "unit": "px", "output": "measure/round-1.json"}
    assert any("first round" in b for b in sp.check_rounds(None, plan, round_n=1, request=REQ))



def test_a_model_that_already_meets_the_plan_converges_at_once_on_the_same_model():
    # the docs said "not_checked" on an unchanged model while converged needs "passed": no unchanged model could
    # converge. converged reports passed in round 1 and on the same model; any other kind still reports not_checked
    conv = _load("plan_converged_1_5.json")
    n, req = conv["decision"]["round"], conv["decision"]["request"]
    assert conv["decision"]["previousCheck"] == "passed"
    assert not any("model is the one" in b for b in sp.check_rounds(None, conv, round_n=n, request=req,
                                                                       model_unchanged=True))
    plan = _load("plan_1_5.json")
    plan["decision"].update(round=n, request=req, previousCheck="failed",
                            checkResult={"sources": ["photo-a-outside-wide"], "measured": 40, "expected": 0,
                                         "tolerance": 15, "unit": "px", "output": "measure/round-1.json"})
    assert any("model is the one" in b for b in sp.check_rounds(None, plan, round_n=n, request=req,
                                                                 model_unchanged=True))
    rules = " ".join(sp.round_rules(n, request=req, has_plan=True, model_unchanged=True))
    assert "converged reports decision.previousCheck passed" in rules

# -- survey 1.5: a check is a measurement on the person's pictures, with its evidence -------------------------
#
# 2026-11-27: a round converged on "the top beams are present in the model" while the person's photo had
# never been lined up, and the beams it built ran the wrong way. The model is what is checked; it cannot be the
# evidence.

def _evidence_dir(tmp_path, *, fit="passed", kind="photo", output=b"measured"):
    s = tmp_path / "survey"
    (s / "measure").mkdir(parents=True)
    (s / "sources.json").write_text(json.dumps({"sources": [{"id": "photo-a-outside-wide", "kind": kind}]}))
    (s / "cameras.json").write_text(json.dumps({"cameras": [{"source": "photo-a-outside-wide", "gate": fit}]}))
    (s / "measure" / "round-2.json").write_bytes(output)
    return tmp_path


def test_a_converged_round_needs_a_passed_measurement():
    plan = _load("plan_converged_1_5.json")
    assert sp.check_shape(plan) == []
    plan["decision"].pop("checkResult")
    assert any("converged needs a passed check" in b for b in sp.check_shape(plan))


def test_a_check_measured_on_the_persons_aligned_picture_and_written_this_round_is_evidence(tmp_path):
    wd = _evidence_dir(tmp_path)
    assert sp.check_evidence(wd, _load("plan_converged_1_5.json"), written_before={}) == []


def test_an_unaligned_picture_measures_nothing(tmp_path):
    wd = _evidence_dir(tmp_path, fit="failed")
    bad = sp.check_evidence(wd, _load("plan_converged_1_5.json"), written_before={})
    assert any("no lined-up camera" in b for b in bad), bad


def test_the_apps_own_screenshot_is_not_the_persons_picture(tmp_path):
    wd = _evidence_dir(tmp_path, kind="viewer_screenshot")
    assert any("not the person's picture" in b for b in sp.check_evidence(wd, _load("plan_converged_1_5.json"), {}))


def test_a_measurement_not_written_this_round_is_refused(tmp_path):
    import hashlib

    wd = _evidence_dir(tmp_path, output=b"from an earlier round")
    before = {"measure/round-2.json": hashlib.sha256(b"from an earlier round").hexdigest()}
    assert any("not written this round" in b for b in sp.check_evidence(wd, _load("plan_converged_1_5.json"), before))


def test_a_measurement_outside_the_survey_is_refused(tmp_path):
    wd = _evidence_dir(tmp_path)
    plan = _load("plan_converged_1_5.json")
    plan["decision"]["checkResult"]["output"] = "../output.ifc"
    assert any("not a file in survey/" in b for b in sp.check_evidence(wd, plan, {}))


def test_a_verdict_must_agree_with_its_number():
    plan = _load("plan_round2_1_5.json")
    plan["decision"]["checkResult"]["measured"] = 40  # outside 0 +/- 15, yet "passed"
    assert any("disagrees with checkResult" in b for b in sp.check_shape(plan))


# -- by hand: plan begin / check / record ------------------------------------------------------------------


def _survey(tmp_path: Path, plan: dict | None = None) -> Path:
    (tmp_path / "survey").mkdir()
    (tmp_path / "output.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    photos = [{"id": s, "kind": "photo"} for s in _load("plan_1_5.json")["decision"]["checkSpec"]["sources"]]
    (tmp_path / "survey" / "sources.json").write_text(json.dumps({"sources": photos}), encoding="utf-8")
    if plan is not None:
        (tmp_path / "survey" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    return tmp_path


def _first_round(request: str) -> dict:
    p = _load("plan_1_5.json")
    p["decision"].update(round=1, request=request, previousCheck="not_checked")
    return p


def test_begin_check_record_runs_a_round_by_hand(tmp_path, capsys):
    wd = _survey(tmp_path)
    assert main(["plan", "begin", "--workdir", str(wd), "--request", REQ]) == 0
    began = json.loads(capsys.readouterr().out)
    assert (began["round"], began["maxRounds"]) == (1, sp.MAX_ROUNDS)
    assert any("first round" in r for r in began["rules"])
    (wd / "survey" / "plan.json").write_text(json.dumps(_first_round(REQ)), encoding="utf-8")
    assert main(["plan", "check", "--workdir", str(wd)]) == 0, capsys.readouterr().out
    capsys.readouterr()
    assert main(["plan", "record", "--workdir", str(wd)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["iteration"]["round"] == 1 and out["round"]["decision"] == "instruct"
    assert not (wd / "survey" / sp.ROUND_FILE).exists()
    assert sp.next_round(wd, REQ) == 2


def test_record_refuses_a_plan_that_breaks_a_rule_and_keeps_the_round_open(tmp_path, capsys):
    wd = _survey(tmp_path)
    sp.begin_round(wd, REQ)
    bad = _first_round(REQ)
    bad["decision"]["round"] = 2
    (wd / "survey" / "plan.json").write_text(json.dumps(bad), encoding="utf-8")
    assert main(["plan", "record", "--workdir", str(wd)]) == 1
    assert any("decision.round must be 1" in p for p in json.loads(capsys.readouterr().out)["problems"])
    assert (wd / "survey" / sp.ROUND_FILE).exists() and sp.iterations(wd) == []


def test_check_compares_with_the_plan_the_round_began_from(tmp_path):
    """A vanished open entry is caught against what begin kept, not against whatever is on disk later."""
    wd = _survey(tmp_path, _first_round(REQ))
    sp.append_iteration(wd, _first_round(REQ), "2026-11-27T10:00:00Z", "0" * 64)  # round 1 measured another model
    sp.begin_round(wd, REQ)
    nxt = _load("plan_round2_1_5.json")
    nxt["decision"]["request"] = REQ
    nxt["open"] = []
    (wd / "survey" / "plan.json").write_text(json.dumps(nxt), encoding="utf-8")
    assert any("is gone" in p for p in sp.check_round(wd))


def test_an_unchanged_model_is_noticed(tmp_path):
    wd = _survey(tmp_path, _first_round(REQ))
    sha = sp._sha256((wd / "output.ifc").read_bytes())
    sp.append_iteration(wd, _first_round(REQ), "2026-11-27T10:00:00Z", sha)
    assert sp.begin_round(wd, REQ)["modelUnchanged"] is True


def test_check_without_begin_says_how_to_start(tmp_path, capsys):
    wd = _survey(tmp_path, _first_round(REQ))
    assert main(["plan", "check", "--workdir", str(wd)]) == 1
    assert "plan begin" in json.loads(capsys.readouterr().out)["problems"][0]


# -- the fields Heimdal is told are the fields the checker refuses on (2026-12-01) --------------------------
#
# 2026-12-01 (and 2026-11-27): Heimdal's plan carried a `unit` on text items and open entries without a `kind`; the
# repair run was told "unit is one of mm, deg, count, ratio, or no unit for text" and "needs kind (...) and text",
# never what it had written, and fixed none of them. The skill never named an open entry's `kind` and `text`.
# The plan itself was not kept; this is its shape rebuilt from the four problems the round failed with.

SKILL = Path(__file__).resolve().parents[2] / "agents" / "heimdal" / "references" / "fields.md"


def _plan_2026_12_01() -> dict:
    plan = _load("plan_1_5.json")
    plan["items"] += [
        {"id": "post-grid", "name": "Post grid", "value": "3 rows of 3 posts", "unit": None,
         "source": "photos a and c", "sure": "sure", "model": "unknown"},
        {"id": "context-slab-and-garage", "name": "Slab and garage behind", "value": "slab under the posts, garage "
         "door behind row 3", "unit": "layout", "source": "photo a", "sure": "guess", "model": "unknown"},
    ]
    plan["open"] += [
        {"id": "overall-scale-dimensions", "type": "missing", "text": "No size on hand gives the scale twice.",
         "since": 1},
        {"id": "camera-alignment", "status": "open", "description": "There is no model, so no camera is fitted.",
         "since": 1},
    ]
    return plan


def test_the_skill_carries_the_checkers_field_list_verbatim():
    text = SKILL.read_text(encoding="utf-8")
    begin = text.index("<!-- plan-fields:begin")
    body = text[text.index("\n", begin) + 1:text.index("<!-- plan-fields:end -->")].rstrip("\n").split("\n")
    assert body == sp.field_rules(), "regenerate the block in agents/heimdal/references/fields.md: python -m tools.survey plan fields"


def test_the_field_list_names_every_allowed_value():
    rules = "\n".join(sp.field_rules())
    for values in (sp.UNITS, sp.OPEN_KINDS, sp.SURE, sp.MODEL_STATES, sp.DECISIONS, sp.PREVIOUS, sp.PURPOSES):
        assert all(v in rules for v in values), values
    for named in ("`kind`", "`text`", "leave the `unit` key out"):
        assert named in rules


def test_the_plan_of_2026_12_01_names_each_entry_what_it_wrote_and_what_is_allowed():
    bad = sp.check_shape(_plan_2026_12_01())
    assert 'item post-grid: `unit` is null; it is one of mm, deg, count, ratio, and this value is text, so leave the ' \
           '`unit` key out (not null, not "")' in bad
    assert any(b.startswith('item context-slab-and-garage: `unit` is "layout"') for b in bad)
    assert "open entry overall-scale-dimensions: `kind` is missing; it is one of contradiction, question, missing; " \
           "the entry has id, type, text, since" in bad
    assert any(b.startswith("open entry camera-alignment: `text` is missing") and "description" in b for b in bad)
    assert len(bad) == 5, bad


def test_spellings_are_rewritten_and_said_and_nothing_else_is():
    plan = _plan_2026_12_01()
    plan["items"][1]["unit"] = " Millimetres "
    plan["open"][0]["kind"] = "Missing"
    plan["open"][1]["kind"] = "questions"
    notes = sp.normalize(plan)
    assert [i.get("unit") for i in plan["items"]] == [None, "mm", "mm", "mm", None, None]
    assert [("unit" in i) for i in plan["items"][4:]] == [False, False]
    assert (plan["open"][0]["kind"], plan["open"][1]["kind"]) == ("missing", "question")
    assert len(notes) == 5
    assert any("post-grid" in n and "dropped" in n for n in notes)
    # what is left is what no spelling can settle: the kinds and the text nobody wrote
    assert {b.split(":")[0] for b in sp.check_shape(plan)} == {"open entry overall-scale-dimensions",
                                                               "open entry camera-alignment"}
    assert sp.normalize(plan) == [], "a normalised plan stays as it is"


def test_a_unit_that_carries_a_measurement_is_never_dropped():
    plan = _load("plan_1_5.json")
    plan["items"][0].update(value="about 3", unit="metres")  # any word not known as a placeholder is kept
    plan["items"][1]["unit"] = None  # a number without a unit: nothing to rewrite it to
    assert sp.normalize(plan) == []
    bad = sp.check_shape(plan)
    assert any(b.startswith('item layout: `unit` is "metres"') for b in bad)
    assert any(b.startswith("item bay: `unit` is null; a number's unit is one of mm, deg, count, ratio") for b in bad)


def test_plan_fields_prints_the_list_and_check_rewrites_spellings(tmp_path, capsys):
    assert main(["plan", "fields"]) == 0
    assert capsys.readouterr().out.rstrip("\n").split("\n") == sp.field_rules()
    wd = _survey(tmp_path)
    sp.begin_round(wd, REQ)
    plan = _first_round(REQ)
    plan["items"][0]["unit"] = "layout"
    plan["items"][1]["unit"] = "MM"
    (wd / "survey" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    assert main(["plan", "check", "--workdir", str(wd)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (len(out["normalised"]), out["problems"]) == (2, [])
    on_disk = sp.read_plan(wd)
    assert "unit" not in on_disk["items"][0]
    assert on_disk["items"][1]["unit"] == "mm"


def test_a_plan_that_is_a_link_is_never_written_through(tmp_path):
    """The agent writes survey/; a plan.json linked out of it is read, never written back."""
    import os

    outside = tmp_path / "outside.json"
    plan = _load("plan_1_5.json")
    plan["items"][1]["unit"] = "MM"
    outside.write_text(json.dumps(plan), encoding="utf-8")
    (tmp_path / "survey").mkdir()
    try:
        os.symlink(outside, tmp_path / "survey" / "plan.json")
    except OSError:
        pytest.skip("this system cannot create a symlink")
    assert sp.normalize_file(tmp_path) == []
    assert json.loads(outside.read_text(encoding="utf-8"))["items"][1]["unit"] == "MM"


def test_a_plan_outside_the_survey_is_never_written_through(tmp_path, monkeypatch):
    outside = tmp_path / "elsewhere" / "plan.json"
    outside.parent.mkdir()
    plan = _load("plan_1_5.json")
    plan["items"][1]["unit"] = "MM"
    outside.write_text(json.dumps(plan), encoding="utf-8")
    (tmp_path / "survey").mkdir()
    monkeypatch.setattr(sp, "plan_path", lambda wd: outside)
    assert sp.normalize_file(tmp_path) == []
    assert json.loads(outside.read_text(encoding="utf-8"))["items"][1]["unit"] == "MM"


def test_a_length_over_the_bound_is_reported_as_written():
    plan = _load("plan_1_5.json")
    plan["items"][0]["name"] = "abc" + " " * 118
    assert "item layout: `name` is 121 characters; it is 3 to 120" in sp.check_shape(plan)


# -- what `met` and "measured" rest on (E6 runs 5 and 6, 2026-12-01; groa-worker#983) ----------------------
#
# Run 5: round 3 wrote "the model meets 15 of the plan's 15 parts" while every photo's camera fit had failed that
# round. Run 6: the round-2 instruction called a post height of 2683 and a 3839 x 4103 grid "measured" while no
# photo had a camera at all; the sizes came from `survey measure`'s own joint fit. fixtures/survey_plan/
# e6_2026_12_01/ is the survey as those rounds left it (its README says what was rebuilt and from what).

E6 = FIX / "e6_2026_12_01"


def _e6(tmp_path: Path, run: str) -> Path:
    import shutil

    shutil.copytree(E6 / run, tmp_path, dirs_exist_ok=True)
    return tmp_path


def test_run5_round3_counts_no_part_met_that_rests_on_a_photo_whose_fit_failed(tmp_path):
    wd = _e6(tmp_path, "run5-round3")
    plan, found = sp.mark_unverified_file(wd)
    out = sp.round_summary(None, plan, sp.evidence_open(wd, found, has_model=True))
    # the rafter width is a guess no photo shows: it is the one part that does not rest on a failed fit
    assert (out["met"], out["total"]) == (1, 15)
    assert {u["id"] for u in found} == {i["id"] for i in plan["items"]} - {"rafter-width"}
    assert sp.read_plan(wd)["items"][2]["model"] == "unverified"  # written back, so the next round starts from it
    assert sp.check_shape(sp.read_plan(wd)) == []
    bay = next(u for u in found if u["id"] == "bay-along")  # through the measure file it names: all three photos
    assert bay["pictures"] == ["carport-a-outside", "carport-b-inside", "carport-c-corner"]
    assert bay["named"]
    texts = [o["text"] for o in out["open"]]
    assert "carport-a-outside did not line up with the model (camera v1): 8 control points, PnP; mean 7.4 px" in texts
    assert any(t.startswith("Post spacing along each beam row: unverified on this model.") for t in texts)


def test_a_part_resting_on_lined_up_photos_stays_met(tmp_path):
    wd = _e6(tmp_path, "run5-round3")
    cams = json.loads((wd / "survey" / "cameras.json").read_text(encoding="utf-8"))
    for c in cams["cameras"]:
        c.update(gate="passed", reason="8 control points, PnP; mean 2.1 px")
    (wd / "survey" / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
    plan, found = sp.mark_unverified_file(wd)
    assert found == []
    assert sp.round_summary(None, plan)["met"] == 15
    assert sp.evidence_open(wd, found, has_model=True) == []


def test_the_latest_camera_decides_and_only_the_pictures_an_item_names_count(tmp_path):
    wd = _e6(tmp_path, "run5-round3")
    cams = json.loads((wd / "survey" / "cameras.json").read_text(encoding="utf-8"))
    cams["cameras"] = [dict(c, gate="passed") for c in cams["cameras"]] + [
        {"source": "carport-c-corner", "version": 2, "method": "control_points", "gate": "failed", "residualMm": 50.0,
         "reason": "a refit on this model that failed"}]
    (wd / "survey" / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
    found = {u["id"]: u for u in sp.mark_unverified(wd, sp.read_plan(wd))}
    assert "slab" not in found  # carport-a only: lined up
    assert "rafter-count" not in found  # carport-b only: lined up
    assert found["shed"]["pictures"] == ["carport-c-corner"]  # its v1 passed, its latest (v2) failed
    assert found["bay-along"]["pictures"] == ["carport-c-corner"]


def test_a_measured_part_that_names_no_picture_rests_on_all_of_them(tmp_path):
    wd = _e6(tmp_path, "run5-round3")
    plan = sp.read_plan(wd)
    plan["items"][4]["source"] = "joint measurement over the round-1 estimate"  # post height: names nothing
    found = {u["id"]: u for u in sp.mark_unverified(wd, plan)}
    assert found["post-height"]["named"] is False
    assert len(found["post-height"]["pictures"]) == 3
    assert "its source names no picture" in sp.evidence_open(wd, [found["post-height"]], has_model=True)[-1]["text"]


def test_run6_a_photo_never_fitted_is_said_and_no_model_says_nothing_about_fits(tmp_path):
    wd = _e6(tmp_path, "run6-round3")
    texts = [o["text"] for o in sp.evidence_open(wd, [], has_model=True)]
    assert "carport-c-corner is not lined up with the model: no camera was fitted to it." in texts
    assert sum("did not line up" in t for t in texts) == 2
    assert sp.evidence_open(wd, [], has_model=False) == []  # round 1: nothing to line up with yet


def test_run6_round2_instruction_may_not_call_sizes_measured_without_saying_on_what(tmp_path):
    wd = _e6(tmp_path, "run6-round2")
    plan = sp.read_plan(wd)
    bad = sp.check_evidence(wd, plan, {})
    assert any("calls values measured but does not say what they were measured on" in b for b in bad), bad
    # naming the run's file states the source
    plan["decision"]["instruction"] = plan["decision"]["instruction"].replace(
        "from round 2", "from round 2 (survey/measure/round2-measure.json)")
    assert sp.check_evidence(wd, plan, {}) == []
    # naming photos that have no camera does not
    plan["decision"]["instruction"] = "Apply the sizes measured on carport-a-outside and carport-b-inside."
    bad = sp.check_evidence(wd, plan, {})
    assert any("measured on carport-a-outside, carport-b-inside, which have no lined-up camera" in b for b in bad), bad
    # a file that is not there is no source
    plan["decision"]["instruction"] = "Apply the sizes measured in survey/measure/round9.json."
    assert sp.check_evidence(wd, plan, {})


def test_run5_round2_instruction_is_refused_and_one_without_the_word_is_not(tmp_path):
    wd = _e6(tmp_path, "run6-round2")
    plan = sp.read_plan(wd)
    plan["decision"]["instruction"] = (
        "Update the carport structural param() constants in output.py to the dimensions measured jointly across all "
        "three photos (with POST_SIZE=190 mm held fixed): set POST_HEIGHT=2554, BAY_ALONG=3519, BAY_ACROSS=3855.")
    assert any("does not say what they were measured on" in b for b in sp.check_evidence(wd, plan, {}))
    plan["decision"]["instruction"] = "Set POST_HEIGHT=2554 as the person stated it."
    assert sp.check_evidence(wd, plan, {}) == []


def test_recording_a_round_by_hand_marks_unverified_and_counts_it(tmp_path, capsys):
    wd = _e6(tmp_path, "run5-round3")
    (wd / "output.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    plan = sp.read_plan(wd)
    (wd / "survey" / "plan.json").unlink()
    sp.begin_round(wd, plan["decision"]["request"])
    plan["decision"]["round"] = 1
    (wd / "survey" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    assert main(["plan", "record", "--workdir", str(wd)]) == 0, capsys.readouterr().out
    out = json.loads(capsys.readouterr().out)
    assert out["iteration"]["met"] == 1
    assert out["round"]["met"] == 1
    assert any("did not line up" in o["text"] for o in out["round"]["open"])


def test_a_longer_id_is_not_also_the_shorter_one_it_starts_with():
    # CodeRabbit on lite-step#81: naming carport-a-outside must not name a picture called carport-a
    ids = ["carport-a", "carport-a-outside"]
    assert sp._named("measured on carport-a-outside", ids) == ["carport-a-outside"]
    assert sp._named("survey/scripts/carport-a-points.json", ids) == ["carport-a"]
    assert sp._named("survey/scripts/carport-a-outside-points.json", ids) == ["carport-a-outside"]
    assert sp._named("carport-a and carport-a-outside", ids) == ids


def test_an_item_kept_unverified_from_an_earlier_round_is_still_reported(tmp_path):
    # CodeRabbit on lite-step#81: the second round finds nothing new to mark, and still says what is unverified
    wd = _e6(tmp_path, "run5-round3")
    _, first = sp.mark_unverified_file(wd)
    plan, again = sp.mark_unverified_file(wd)
    assert len(first) == 14
    assert again == []
    report = sp.unverified_report(wd, plan)
    assert [u["id"] for u in report] == [u["id"] for u in first]
    texts = [o["text"] for o in sp.evidence_open(wd, report, has_model=True)]
    assert sum("unverified on this model" in t for t in texts) == 14


def test_an_item_heimdal_wrote_unverified_is_reported_without_inventing_pictures(tmp_path):
    wd = _e6(tmp_path, "run5-round3")
    plan = sp.read_plan(wd)
    plan["items"][11]["model"] = "unverified"  # rafter width: rests on no picture
    report = sp.unverified_report(wd, plan)
    assert report == [{"id": "rafter-width", "name": "Rafter width", "pictures": [], "named": True}]
    assert sp.evidence_open(wd, report, has_model=False) == [
        {"kind": "missing", "text": "Rafter width: unverified on this model (so marked in the plan)."}]


def test_matching_ids_is_one_pass_over_a_large_evidence_file():
    # CodeRabbit on lite-step#81: 10,000 references to each of two ids, one inside the other, stay cheap
    import time

    ids = ["carport-a", "carport-a-outside"]
    text = "carport-a-outside carport-a " * 10_000
    t0 = time.perf_counter()
    assert sp._named(text, ids) == ids
    assert time.perf_counter() - t0 < 1.0


def test_an_unreadable_evidence_file_is_said_and_not_fatal(tmp_path, monkeypatch, caplog):
    wd = _e6(tmp_path, "run5-round3")
    real_open = Path.open

    def refuse(self, *a, **kw):
        if self.name == "round2-measure.json":
            raise PermissionError("denied")
        return real_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", refuse)
    with caplog.at_level("WARNING"):
        found = {u["id"]: u for u in sp.mark_unverified(wd, sp.read_plan(wd))}
    assert "could not be read" in caplog.text
    # bay-along names only the file, so it may name any picture: it rests on all three
    assert found["bay-along"]["pictures"] == ["carport-a-outside", "carport-b-inside", "carport-c-corner"]


def test_an_unreadable_file_never_narrows_what_an_item_rests_on(tmp_path, monkeypatch):
    # CodeRabbit on lite-step#81: an item naming a lined-up photo and an unreadable file stays unverified
    wd = _e6(tmp_path, "run5-round3")
    cams = json.loads((wd / "survey" / "cameras.json").read_text(encoding="utf-8"))
    cams["cameras"][0]["gate"] = "passed"  # carport-a-outside lined up; the file names b and c, which did not
    (wd / "survey" / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
    plan = sp.read_plan(wd)
    plan["items"][2]["source"] = "carport-a-outside and survey/measure/round2-measure.json"
    real_open = Path.open

    def refuse(self, *a, **kw):
        if self.name == "round2-measure.json":
            raise PermissionError("denied")
        return real_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", refuse)
    found = {u["id"]: u for u in sp.mark_unverified(wd, plan)}
    assert found["bay-along"]["pictures"] == ["carport-b-inside", "carport-c-corner"]


def test_a_report_that_fails_leaves_the_round_open(tmp_path, monkeypatch):
    # CodeRabbit on lite-step#81: the round is counted only once its report is built
    wd = _e6(tmp_path, "run5-round3")
    (wd / "output.ifc").write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="utf-8")
    plan = sp.read_plan(wd)
    (wd / "survey" / "plan.json").unlink()
    sp.begin_round(wd, plan["decision"]["request"])
    plan["decision"]["round"] = 1
    (wd / "survey" / "plan.json").write_text(json.dumps(plan), encoding="utf-8")

    def broken(*a, **kw):
        raise RuntimeError("report failed")

    monkeypatch.setattr(sp, "evidence_open", broken)
    with pytest.raises(RuntimeError):
        sp.record_round(wd, "2026-12-01T11:00:00Z")
    assert (wd / "survey" / sp.ROUND_FILE).exists()
    assert sp.iterations(wd) == []


# -- groa-worker#987: the person's only picture is the viewer screenshot on the request -------------------------
#
# Staging 2026-12-01 (task 6f6fe492, issue 5a79604b): a request made from the viewer ("lower the terrain at the
# north edge") carried one picture, the viewer screenshot `snapshot`. Round 1 cited it in checkSpec and was refused
# with "source snapshot is not the person's picture; a check is measured on what the person gave"; the repair then
# removed checkSpec and broke "decision instruct needs checkSpec". The message said what was wrong, not what to do.

def _viewer_only(tmp_path: Path, *, photo: bool = False) -> Path:
    s = tmp_path / "survey"
    s.mkdir()
    sources = [{"id": "snapshot", "kind": "viewer_screenshot"}] + ([{"id": "site-photo", "kind": "photo"}] if photo else [])
    (s / "sources.json").write_text(json.dumps({"sources": sources}), encoding="utf-8")
    (s / "cameras.json").write_text(json.dumps({"cameras": [{"source": "snapshot", "gate": "passed"}]}), encoding="utf-8")
    return tmp_path


def _round1_citing_the_snapshot() -> dict:
    p = _first_round(REQ)
    p["decision"]["checkSpec"]["sources"] = ["snapshot"]
    return p


def test_987_citing_the_viewer_screenshot_says_to_cite_the_request_when_the_person_gave_no_picture(tmp_path):
    wd = _viewer_only(tmp_path)
    bad = sp.check_evidence(wd, _round1_citing_the_snapshot(), {})
    assert len(bad) == 1, bad
    assert "source snapshot is a viewer screenshot" in bad[0]
    assert "cite `request`" in bad[0] and "never remove the check" in bad[0], bad[0]


def test_987_citing_the_viewer_screenshot_names_the_persons_pictures_to_cite_instead(tmp_path):
    wd = _viewer_only(tmp_path, photo=True)
    bad = sp.check_evidence(wd, _round1_citing_the_snapshot(), {})
    assert any("cite one of the person's pictures instead (site-photo)" in b for b in bad), bad


# groa-worker#988 (2026-12-01): "Heimdal needs to be able to handle any context." With no picture of the
# person's own, the request itself is the check's source and the check is measured on the model.

def _round1_citing_the_request() -> dict:
    p = _first_round(REQ)
    p["decision"].update(
        instruction="Lower the terrain at the north edge by 1000 mm, falling to it from the middle of the site. "
                    "Keep everything else.",
        check="The terrain's north edge is 1000 mm below where it stood in the version the person saw.",
        checkSpec={"sources": [sp.REQUEST_SOURCE], "quantity": "drop of the terrain's north edge against the "
                   "version the person saw", "expected": 1000, "tolerance": 100, "unit": "mm"})
    return p


def test_988_the_viewer_request_instructs_with_the_request_as_its_source(tmp_path):
    """The regression case: "Lower the terrain at the north edge ... by about a metre", only the screenshot."""
    wd = _viewer_only(tmp_path)
    plan = _round1_citing_the_request()
    assert sp.check_rounds(None, plan, round_n=1, request=REQ) == []
    assert sp.check_evidence(wd, plan, {}) == []


def test_988_a_words_only_request_instructs_too(tmp_path):
    (tmp_path / "survey").mkdir()
    (tmp_path / "survey" / "sources.json").write_text(json.dumps({"sources": [{"id": "brief", "kind": "text"}]}))
    assert sp.check_evidence(tmp_path, _round1_citing_the_request(), {}) == []


def test_988_with_a_photo_of_the_persons_the_request_is_refused(tmp_path):
    wd = _viewer_only(tmp_path, photo=True)
    bad = sp.check_evidence(wd, _round1_citing_the_request(), {})
    assert len(bad) == 1 and "source request is the request itself" in bad[0] and "site-photo" in bad[0], bad


def test_988_a_reported_result_on_the_request_needs_no_camera_but_its_file(tmp_path):
    wd = _viewer_only(tmp_path)
    (wd / "survey" / "measure").mkdir()
    (wd / "survey" / "measure" / "round-2.json").write_text("{}")
    plan = _round1_citing_the_request()
    plan["decision"]["checkResult"] = {**plan["decision"]["checkSpec"], "measured": 980, "output": "measure/round-2.json"}
    assert sp.check_evidence(wd, plan, {}) == []
    import hashlib

    assert any("not written this round" in b for b in sp.check_evidence(
        wd, plan, {"measure/round-2.json": hashlib.sha256(b"{}").hexdigest()}))


def test_a_result_file_named_from_the_workdir_as_the_skill_writes_it_is_the_same_file(tmp_path):
    """The skill says survey/measure/<run>.json; the checker read it under survey/ again and refused it."""
    import hashlib

    wd = _viewer_only(tmp_path)
    (wd / "survey" / "measure").mkdir()
    (wd / "survey" / "measure" / "outline.json").write_text("{}")
    plan = _round1_citing_the_request()
    plan["decision"]["checkResult"] = {**plan["decision"]["checkSpec"], "measured": 980,
                                       "output": "survey/measure/outline.json"}
    assert sp.check_evidence(wd, plan, {}) == []
    assert any("not written this round" in b for b in sp.check_evidence(
        wd, plan, {"measure/outline.json": hashlib.sha256(b"{}").hexdigest()})), "and it is still the round's file"
    plan["decision"]["checkResult"]["output"] = "survey/../output.ifc"
    assert any("is not a file in survey/" in b for b in sp.check_evidence(wd, plan, {}))


def test_987_dropping_checkspec_still_breaks_the_rules(tmp_path):
    dropped = _round1_citing_the_request()
    dropped["decision"].pop("checkSpec")
    assert any("decision instruct needs checkSpec" in b for b in sp.check_rounds(None, dropped, round_n=1, request=REQ))


def test_987_a_round_begun_by_hand_says_which_pictures_a_check_may_cite(tmp_path, capsys):
    wd = _viewer_only(tmp_path)
    assert main(["plan", "begin", "--workdir", str(wd), "--request", REQ]) == 0
    rules = json.loads(capsys.readouterr().out)["rules"]
    assert any("no picture of the person's own" in r and "`request`" in r for r in rules), rules
    assert sp.check_sources_rule(["site-photo"]).startswith("A check's sources are the person's own pictures: site-photo")


def test_987_the_field_list_says_a_viewer_screenshot_is_never_a_checks_source():
    rules = "\n".join(sp.field_rules())
    assert "never a `viewer_screenshot`" in rules and "`instruct` always carries `checkSpec`" in rules
    assert "the source is `request`" in rules


# lite-step#83 review: a `text` source with the id `request` turned the words-only exception into a refusal that
# cited `request` again. Intake reserves the id; a text entry written before that is the request itself.

def test_988_intake_reserves_the_request_id(tmp_path):
    from tools.survey.intake import IntakeError, add_source

    words = tmp_path / "request.txt"
    words.write_text("Lower the terrain at the north edge by about a metre.", encoding="utf-8")
    with pytest.raises(IntakeError, match="'request' is reserved"):
        add_source(tmp_path, words, kind="text", title="The request", now="2026-12-01T15:05:00Z", source_id="request")
    entry = add_source(tmp_path, words, kind="text", title="The request", now="2026-12-01T15:05:00Z")
    assert entry["id"] == "request-2", "a file named request.txt does not take the reserved id"


def test_988_a_text_entry_named_request_is_the_request_itself(tmp_path):
    (tmp_path / "survey").mkdir()
    (tmp_path / "survey" / "sources.json").write_text(json.dumps({"sources": [{"id": "request", "kind": "text"}]}))
    assert sp.check_evidence(tmp_path, _round1_citing_the_request(), {}) == []


def test_heimdal_may_call_a_pressure_test_and_is_told_when_not_to():
    """Decided 2026-12-02: the pressure test runs on command or by Heimdal's judgement, never by itself."""
    text = SKILL.with_name("round.md").read_text(encoding="utf-8")
    assert "A pressure test is yours to call, by judgement" in text
    assert "Then pressure-test the model and report every hole." in text, "the words Gróa's instructions send to the solver"
    assert "never run by itself" in text
    assert "nor every round" in text
