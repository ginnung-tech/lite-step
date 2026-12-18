"""Heimdal's plan across rounds (contract survey 1.5: ``survey/plan.json``, ``survey/iterations.jsonl``).

A round is one run of Heimdal on a request. Heimdal writes ``plan.json``; this module checks it against the plan
it started from, counts the rounds and appends the round to ``iterations.jsonl``. The same checks run when a host
runs Heimdal for you, and by hand through ``python -m tools.survey plan begin|check|record`` (the bottom of this file).

The rules that span two versions of the plan are checked here, in code, not asked of the model:

- ids are stable: every id of the previous ``items`` and ``open`` is still there or has a ``closed`` entry with
  its reason;
- a value that moves by more than ``sqrt(a^2 + b^2)`` of the two readings' uncertainties, or text that changes,
  is a ``changes`` entry for this round with ``from``, ``to`` and a reason;
- the round is counted per request; at ``MAX_ROUNDS`` the decision is ``converged`` or ``ask``;
- a check is a number measured on the person's own pictures, with its file written this round (survey 1.5).
  With no picture of the person's own, its source is the request itself, measured on the model (groa-worker#988).
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

MAX_ROUNDS = 3
PLAN_VERSION = "1.5"
MAX_PLAN_BYTES = 512 * 1024

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
# The allowed values (contract survey 1.4/1.5). The one place they are written: the checker, the field list Heimdal
# is given (field_rules) and the normalisation read these.
DECISIONS = ("converged", "instruct", "ask")
PREVIOUS = ("passed", "failed", "not_checked")
PURPOSES = ("capture", "design", "mix")
SURE = ("sure", "measured", "guess", "unreliable")
MODEL_STATES = ("met", "not_met", "unverified", "unknown")
UNITS = ("mm", "deg", "count", "ratio")
OPEN_KINDS = ("contradiction", "question", "missing")
#: the check source that is the request itself (survey 1.6): allowed only while the survey holds no picture of the
#: person's own, the check then measured on the model (what must differ between the version seen and the next)
REQUEST_SOURCE = "request"

Plan = dict[str, Any]


class PlanError(Exception):
    """plan.json breaks a rule. ``problems`` are sentences Heimdal can act on."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def plan_path(workdir: Path) -> Path:
    return workdir / "survey" / "plan.json"


def read_plan(workdir: Path) -> Plan | None:
    """The plan on disk; None when there is none. A plan that is not JSON is an error, never "no plan"."""
    p = plan_path(workdir)
    if not p.is_file():
        return None
    data = p.read_bytes()
    if len(data) > MAX_PLAN_BYTES:
        raise PlanError([f"survey/plan.json is {len(data)} bytes, over {MAX_PLAN_BYTES}"])
    try:
        plan = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise PlanError([f"survey/plan.json is not valid JSON: {exc}"]) from exc
    if not isinstance(plan, dict):
        raise PlanError(["survey/plan.json is not a JSON object"])
    return plan


# -- rounds ------------------------------------------------------------------------------------------------


def iterations(workdir: Path) -> list[dict[str, Any]]:
    """``iterations.jsonl`` as rows. A line that is not an object is skipped, logged (the file is append-only and
    written only through append_iteration, so a bad line is a bug to see, not a reason to stop the round)."""
    p = workdir / "survey" / "iterations.jsonl"
    if not p.is_file():
        return []
    rows = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            logger.warning("survey plan: iterations.jsonl line %d is not JSON; skipped", n)
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def last_model_sha(workdir: Path, request: str) -> str | None:
    """The model the request's last round measured (its ``modelSha256``); None when no round recorded one."""
    rows = [r for r in iterations(workdir) if r.get("request") == request]
    return rows[-1].get("modelSha256") if rows else None


def next_round(workdir: Path, request: str) -> int:
    """This request's next round: one more than the rounds already recorded for it."""
    return 1 + sum(1 for r in iterations(workdir) if r.get("request") == request)


def append_iteration(workdir: Path, plan: Plan, at: str, model_sha256: str | None = None) -> dict[str, Any]:
    d = plan["decision"]
    row: dict[str, Any] = {"round": d["round"], "request": d["request"], "at": at}
    if model_sha256:
        row["modelSha256"] = model_sha256
    row["decision"] = d["kind"]
    for k in ("instruction", "check"):
        if d.get(k):
            row[k] = d[k]
    row["previousCheck"] = d["previousCheck"]
    row["met"] = sum(1 for i in plan["items"] if i.get("model") == "met")
    row["total"] = len(plan["items"])
    row["open"] = len(plan["open"])
    row["contradictions"] = sum(1 for o in plan["open"] if o.get("kind") == "contradiction")
    p = workdir / "survey" / "iterations.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


# -- one plan on its own (the schema's rules) ---------------------------------------------------------------
#
# The allowed values live in the tuples at the top of this file and nowhere else: the checker's messages, the
# field list Heimdal is given (``field_rules``, embedded verbatim in agents/heimdal/references/fields.md) and the
# normalisation below all read them. 2026-11-27 and 2026-12-01: a plan carried units outside the set and open
# entries without a kind, the repair run was told only "needs kind and text", and fixed none of them.


def _text(v: Any, lo: int, hi: int) -> bool:
    return isinstance(v, str) and lo <= len(v.strip()) and len(v) <= hi


def _value_ok(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)) or _text(v, 1, 200)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _one_of(values: tuple[str, ...]) -> str:
    return ", ".join(values)


def field_rules() -> list[str]:
    """The fields of plan.json and their allowed values, as Heimdal is told them. Generated from the same tuples the
    checker refuses on; agents/heimdal/references/fields.md carries this text verbatim (a test holds them equal)."""
    return [
        f'- `version` is "{PLAN_VERSION}"; `purpose` is one of {_one_of(PURPOSES)}.',
        "- `items[]`: `id` (lowercase letters, digits, - or _), `name` (3 to 120 characters), `value`, `source` "
        f"(3 to 300 characters), `sure` (one of {_one_of(SURE)}), `model` (one of {_one_of(MODEL_STATES)}).",
        f"- An item's `value` is a number with `unit` one of {_one_of(UNITS)} (mm in whole numbers), or short text "
        "(1 to 200 characters) for a layout or a direction, which needs no unit: leave the `unit` key out (null and "
        "\"\" are not units). "
        "`uncertainty`, when given, is a number of at least 0 in the item's unit.",
        f"- `open[]`: `id`, `kind` (one of {_one_of(OPEN_KINDS)}), `text` (3 to 600 characters), `since` (the round "
        "it was opened). A `contradiction` also has `readings`: at least two, each with `value` and `source`.",
        "- `closed[]`: `id`, `reason` (3 to 600 characters), `round`. `changes[]`: `item`, `from`, `to`, `reason`, "
        "`round`.",
        f"- `decision.kind` is one of {_one_of(DECISIONS)}; `decision.previousCheck` is one of {_one_of(PREVIOUS)}.",
        "- `model` is `met` only on what stands on this model: an item whose `source` names a picture (or a survey/ "
        "file that does), and a `measured` item, need each such picture lined up (its latest camera passed); the "
        "checker marks any other `met` item `unverified`. An instruction that calls a value measured names where "
        "it was measured: lined-up pictures, or the survey/ file of the run that gave it.",
        "- A check's `sources` (`checkSpec`, `checkResult`) are ids of the person's own pictures in sources.json, "
        "never a `viewer_screenshot` (the model as the person saw it), a `text` source or a picture you made. "
        f"When sources.json holds no picture of the person's own (only a viewer screenshot, or words), the source is "
        f"`{REQUEST_SOURCE}`, the request itself, and the check is measured on the model: what must differ between "
        "the version the person saw and the next one. `instruct` always carries `checkSpec`.",
    ]


# Spellings of an allowed unit that say exactly the same thing (lowercased, trimmed): rewritten, never refused.
_UNIT_SPELLINGS = {
    "mm": "mm", "millimetre": "mm", "millimetres": "mm", "millimeter": "mm", "millimeters": "mm",
    "deg": "deg", "degree": "deg", "degrees": "deg", "°": "deg",
    "count": "count", "counts": "count",
    "ratio": "ratio",
}
# What is written where a unit goes but names none: dropped from a text item (text needs no unit). Any other word
# is kept, since it may carry a measurement the text leans on ("about 3" in metres); the checker refuses it.
_NOT_A_UNIT = ("", "none", "null", "n/a", "na", "-", "text", "layout", "string", "label", "description", "direction")
_OPEN_KIND_SPELLINGS = {k: k for k in OPEN_KINDS} | {k + "s": k for k in OPEN_KINDS if not k.endswith("s")}


def _normalize_unit(i: dict[str, Any]) -> str | None:
    """One item's unit: rewritten to the contract's spelling, or dropped from a text value. The note, or None."""
    iid, unit = i.get("id"), i["unit"]
    word = unit.strip().lower() if isinstance(unit, str) else None
    spelled = _UNIT_SPELLINGS.get(word) if word is not None else None
    if spelled is not None:
        if spelled == unit:
            return None
        i["unit"] = spelled
        return f"item {iid}: unit {json.dumps(unit, ensure_ascii=False)} written as \"{spelled}\""
    text_value = isinstance(i.get("value"), str)
    if text_value and (unit is None or word in _NOT_A_UNIT):
        del i["unit"]
        return f"item {iid}: unit {json.dumps(unit, ensure_ascii=False)} dropped (a text value has no unit)"
    return None


def _normalize_kind(o: dict[str, Any]) -> str | None:
    """One open entry's kind, lowercased and singular. The note, or None."""
    kind = o["kind"]
    spelled = _OPEN_KIND_SPELLINGS.get(kind.strip().lower())
    if spelled is None or spelled == kind:
        return None
    o["kind"] = spelled
    return f"open entry {o.get('id')}: kind {json.dumps(kind, ensure_ascii=False)} written as \"{spelled}\""


def _rows_of(plan: Plan, key: str) -> list[dict[str, Any]]:
    rows = plan.get(key)
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def normalize(plan: Plan) -> list[str]:
    """Rewrite what is a pure spelling of an allowed value, in place, before the checker; returns one note per
    rewrite (said, never silent). A unit is lowercased and spelled as the contract spells it; a text item's
    null, empty or placeholder `unit` ("layout", ``_NOT_A_UNIT``) is dropped, since text needs none; an open entry's kind is
    lowercased and singular. Nothing that changes a value or guesses a missing field is done here."""
    notes = [_normalize_unit(i) for i in _rows_of(plan, "items") if "unit" in i]
    notes += [_normalize_kind(o) for o in _rows_of(plan, "open") if isinstance(o.get("kind"), str)]
    return [n for n in notes if n is not None]


def normalize_file(workdir: Path) -> list[str]:
    """``normalize`` survey/plan.json on disk, writing it back only when something was rewritten. A plan that cannot
    be read is left for ``read_plan``'s error. The file is written only where it is: a plan.json that is a link, or
    that resolves outside the survey folder, is never written through (the agent writes survey/, the host does not
    follow it out)."""
    try:
        plan = read_plan(workdir)
    except PlanError:
        return []
    if plan is None:
        return []
    notes = normalize(plan)
    if not notes:
        return notes
    if not _write_plan(Path(workdir), plan):
        # the notes quote the agent's text, so the log says how many; the caller has them
        logger.warning("survey plan: plan.json is a link or outside survey/; %d spelling(s) not written back",
                       len(notes))
        return []
    logger.warning("survey plan: normalised %d spelling(s) in plan.json", len(notes))  # the caller has the notes
    return notes


def _write_plan(workdir: Path, plan: Plan) -> bool:
    """Write `plan` to survey/plan.json only where it is: never through a link, never outside survey/."""
    survey = (Path(workdir) / "survey").resolve()
    p = plan_path(Path(workdir))
    target = p.resolve()
    if p.is_symlink() or target.parent != survey:
        return False
    target.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return True


def _got(v: Any) -> str:
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= 60 else s[:57] + "..."


def _has(e: dict[str, Any]) -> str:
    return f"the entry has {', '.join(map(str, e)) or 'no fields'}"


def _field(where: str, e: dict[str, Any], key: str, lo: int, hi: int) -> list[str]:
    """One text field's problem, naming what is there: missing, not text, or its length out of range."""
    v = e.get(key)
    if key not in e:
        return [f"{where}: `{key}` is missing ({lo} to {hi} characters); {_has(e)}"]
    if not isinstance(v, str):
        return [f"{where}: `{key}` is {_got(v)}, not text ({lo} to {hi} characters)"]
    if not _text(v, lo, hi):
        n = len(v) if len(v) > hi else len(v.strip())  # the length that broke the bound
        return [f"{where}: `{key}` is {n} characters; it is {lo} to {hi}"]
    return []


def _enum(where: str, e: dict[str, Any], key: str, allowed: tuple[str, ...]) -> list[str]:
    if key not in e:
        return [f"{where}: `{key}` is missing; it is one of {_one_of(allowed)}; {_has(e)}"]
    if e[key] not in allowed:
        return [f"{where}: `{key}` is {_got(e[key])}; it is one of {_one_of(allowed)}"]
    return []


def _round(where: str, e: dict[str, Any], key: str) -> list[str]:
    v = e.get(key)
    if isinstance(v, int) and not isinstance(v, bool) and v >= 1:
        return []
    return [f"{where}: `{key}` is {'missing' if key not in e else _got(v)}; it is a round number (1 or more)"]


def check_shape(plan: Plan) -> list[str]:
    """The rules one plan.json must keep on its own (contract survey 1.4, definition ``plan``). Each problem names
    the entry, the field, what is there and what is allowed: it is all the repair run is shown."""
    bad: list[str] = []
    if plan.get("version") != PLAN_VERSION:
        bad.append(f'version is {_got(plan.get("version"))}; it must be "{PLAN_VERSION}"')
    if plan.get("purpose") not in PURPOSES:
        bad.append(f"purpose is {_got(plan.get('purpose'))}; it is one of {_one_of(PURPOSES)}")
    for key in ("items", "open", "closed", "changes"):
        if not isinstance(plan.get(key), list):
            bad.append(f"{key} must be a list")
    if bad:
        return bad
    seen: set[str] = set()
    for i in plan["items"]:
        iid = i.get("id") if isinstance(i, dict) else None
        if not isinstance(iid, str) or not _ID.match(iid):
            bad.append(f"item {iid!r}: id must be lowercase letters, digits, - or _")
            continue
        if iid in seen:
            bad.append(f"item {iid}: the id is used twice")
        seen.add(iid)
        w = f"item {iid}"
        bad += _field(w, i, "name", 3, 120)
        if not _value_ok(i.get("value")):
            bad.append(f"{w}: `value` is {'missing' if 'value' not in i else _got(i['value'])}; it is a number or "
                       "text of 1 to 200 characters")
        bad += _field(w, i, "source", 3, 300)
        bad += _enum(w, i, "sure", SURE)
        bad += _enum(w, i, "model", MODEL_STATES)
        if "unit" in i and i["unit"] not in UNITS:
            # 2026-11-27: Heimdal wrote "unit": "layout" on text items; the contract refuses it
            if _is_number(i.get("value")):
                bad.append(f"{w}: `unit` is {_got(i['unit'])}; a number's unit is one of {_one_of(UNITS)}")
            else:
                bad.append(f"{w}: `unit` is {_got(i['unit'])}; it is one of {_one_of(UNITS)}, and this value is "
                           "text, so leave the `unit` key out (not null, not \"\")")
        elif _is_number(i.get("value")):
            if i.get("unit") not in UNITS:
                bad.append(f"{w}: `value` is a number, so `unit` is one of {_one_of(UNITS)}; it is missing")
            elif i["unit"] == "mm" and not float(i["value"]).is_integer():
                bad.append(f"{w}: millimetres are whole numbers; `value` is {_got(i['value'])}")
        u = i.get("uncertainty")
        if u is not None and (not _is_number(u) or u < 0):
            bad.append(f"{w}: `uncertainty` is {_got(u)}; it is a number of at least 0")
    for o in plan["open"]:
        oid = o.get("id") if isinstance(o, dict) else None
        if not isinstance(oid, str) or not _ID.match(oid):
            bad.append(f"open entry {oid!r}: id must be lowercase letters, digits, - or _")
            continue
        if oid in seen:
            bad.append(f"open entry {oid}: the id is used twice")
        seen.add(oid)
        w = f"open entry {oid}"
        bad += _enum(w, o, "kind", OPEN_KINDS)
        bad += _field(w, o, "text", 3, 600)
        bad += _round(w, o, "since")
        if o.get("kind") == "contradiction":
            r = o.get("readings")
            if not isinstance(r, list) or len(r) < 2 or not all(
                    isinstance(x, dict) and _value_ok(x.get("value")) and _text(x.get("source"), 3, 300) for x in r):
                bad.append(f"{w}: a contradiction names at least two `readings`, each with `value` and `source`")
    for c in plan["closed"]:
        if not isinstance(c, dict) or not isinstance(c.get("id"), str):
            bad.append(f"closed entry {_got(c)}: needs `id`, `reason` and `round`")
            continue
        w = f"closed entry {c['id']}"
        bad += _field(w, c, "reason", 3, 600)
        bad += _round(w, c, "round")
    for c in plan["changes"]:
        if not isinstance(c, dict) or not isinstance(c.get("item"), str):
            bad.append(f"change {_got(c)}: needs `item`, `from`, `to`, `reason` and `round`")
            continue
        w = f"change {c['item']}"
        for k in ("from", "to"):
            if not _value_ok(c.get(k)):
                bad.append(f"{w}: `{k}` is {'missing' if k not in c else _got(c[k])}; it is a number or text of 1 to "
                           "200 characters")
        bad += _field(w, c, "reason", 3, 600)
        bad += _round(w, c, "round")
    d = plan.get("decision")
    if not isinstance(d, dict):
        return bad + ["decision is missing"]
    if d.get("kind") not in DECISIONS:
        bad.append(f"decision.kind is {_got(d.get('kind'))}; it is one of {_one_of(DECISIONS)}")
    if d.get("previousCheck") not in PREVIOUS:
        bad.append(f"decision.previousCheck is {_got(d.get('previousCheck'))}; it is one of {_one_of(PREVIOUS)}")
    if d.get("kind") == "instruct" and not (_text(d.get("instruction"), 3, 2000) and _text(d.get("check"), 3, 600)):
        bad.append("decision instruct needs instruction and check")
    if d.get("kind") == "ask" and not _text(d.get("question"), 3, 600):
        bad.append("decision ask needs question")
    bad += _check_shapes(d)
    return bad


_CHECK_UNITS = UNITS + ("px",)


def _num(v: Any) -> bool:
    return _is_number(v) and math.isfinite(float(v))


def _check_shapes(d: dict[str, Any]) -> list[str]:
    """Survey 1.5: a check is a MEASUREMENT on the person's pictures, with its evidence (the shapes; the files are
    checked by ``check_evidence``). 2026-11-27: a round converged on "the beams are present in the model"."""
    bad: list[str] = []
    spec, res = d.get("checkSpec"), d.get("checkResult")
    kind, prev = d.get("kind"), d.get("previousCheck")
    for name, c in (("checkSpec", spec), ("checkResult", res)):
        if c is None:
            continue
        if not isinstance(c, dict) or not isinstance(c.get("sources"), list) or not c["sources"] \
                or not all(isinstance(s, str) and _ID.match(s) for s in c["sources"]):
            bad.append(f"decision.{name}.sources names the person's pictures it is measured on (at least one source id)")
            continue
        if not _num(c.get("expected")) or not _num(c.get("tolerance")) or float(c["tolerance"]) <= 0 \
                or c.get("unit") not in _CHECK_UNITS:
            bad.append(f"decision.{name} needs a numeric expected, a tolerance above 0 and a unit ({', '.join(_CHECK_UNITS)})")
        if name == "checkSpec" and not _text(c.get("quantity"), 3, 300):
            bad.append("decision.checkSpec.quantity says what is measured on the pictures")
        if name == "checkResult" and (not _num(c.get("measured")) or not isinstance(c.get("output"), str) or not c["output"]):
            bad.append("decision.checkResult needs the measured number and the measurement's output file")
    if kind == "instruct" and spec is None:
        bad.append("decision instruct needs checkSpec: what you will MEASURE on the person's pictures, with its tolerance "
                   "(that a part is present in the model is not a check)")
    if prev in ("passed", "failed") and res is None:
        bad.append(f"previousCheck {prev} needs checkResult: the number measured on the person's pictures and its file")
    if kind == "converged" and (res is None or prev != "passed"):
        bad.append("converged needs a passed check measured this round (checkResult): the model meets the plan as the "
                   "person's pictures show it, or it has not converged")
    if isinstance(res, dict) and _num(res.get("measured")) and _num(res.get("expected")) and _num(res.get("tolerance")) \
            and prev in ("passed", "failed"):
        within = abs(float(res["measured"]) - float(res["expected"])) <= float(res["tolerance"])
        if within != (prev == "passed"):
            bad.append(f"previousCheck {prev} disagrees with checkResult: measured {res['measured']} against "
                       f"{res['expected']} +/- {res['tolerance']}")
    return bad


def _rows(workdir: Path, name: str, key: str) -> list[dict[str, Any]]:
    p = workdir / "survey" / name
    if not p.is_file():
        return []
    try:
        rows = json.loads(p.read_text(encoding="utf-8")).get(key) or []
    except (ValueError, AttributeError):
        return []
    return [r for r in rows if isinstance(r, dict)]


def _not_a_picture(source: dict[str, Any]) -> str:
    if source.get("illustrative"):
        return "a picture you made to ask something"
    if source.get("kind") == "viewer_screenshot":
        return "a viewer screenshot (the model as the person saw it, so it cannot check the model)"
    return "text"


def persons_pictures(workdir: Path) -> list[str]:
    """The source ids a check may cite: the person's own pictures in ``sources.json`` (not text, not a viewer
    screenshot, not illustrative), lined up or not."""
    return sorted(picture_fits(workdir))


def check_sources_rule(pictures: list[str]) -> str:
    """What a check may cite on this survey, in the words a host gives Heimdal (``pictures``: ``persons_pictures``)."""
    if pictures:
        return (f"A check's sources are the person's own pictures: {', '.join(pictures[:20])}"
                f"{' and more' if len(pictures) > 20 else ''}, and any picture of theirs you take in this round. "
                "A viewer screenshot is the model as the person saw it, so it never checks the model.")
    return ("survey/sources.json holds no picture of the person's own (a viewer screenshot is the model as the person "
            f"saw it, so it never checks the model). Instruct anyway: the check's source is `{REQUEST_SOURCE}`, the "
            "request itself, and the check is measured on the model: what must differ between the version the person "
            "saw and the next one (a size, a height, a count), with its tolerance. If you take in a picture of theirs "
            "this round, measure on it instead.")


def _cite_instead(workdir: Path) -> str:
    pics = persons_pictures(workdir)
    if pics:
        return (f"cite one of the person's pictures instead ({', '.join(pics[:12])}{' ...' if len(pics) > 12 else ''})"
                "; never remove the check")
    return (f"survey/sources.json holds no picture of the person's own, so cite `{REQUEST_SOURCE}` (the request "
            "itself) and state the check on the model: what must differ between the version the person saw and the "
            "next one; never remove the check from an instruction")


def check_evidence(workdir: Path, plan: Plan, written_before: dict[str, str]) -> list[str]:
    """The files behind a check (survey 1.5): the sources are the person's pictures, a reported result's pictures
    have a passed camera, and its output file was written this round. ``written_before`` is every survey file's
    sha256 just before Heimdal ran."""
    import hashlib

    d = plan.get("decision") if isinstance(plan.get("decision"), dict) else {}
    srcs = {s["id"]: s for s in _rows(workdir, "sources.json", "sources") if isinstance(s.get("id"), str)}
    passed = {c.get("source") for c in _rows(workdir, "cameras.json", "cameras") if c.get("gate") == "passed"}
    bad: list[str] = []
    pictures: list[str] | None = None  # read once, only when a check cites the request
    for name in ("checkSpec", "checkResult"):
        c = d.get(name)
        if not isinstance(c, dict):
            continue
        for sid in c.get("sources") or []:
            s = srcs.get(sid)
            # a `text` entry named `request` (written before intake reserved the id) is the request too
            if sid == REQUEST_SOURCE and (s is None or s.get("kind") == "text"):
                # groa-worker#988 (2026-12-01: "Heimdal needs to be able to handle any context"): with no
                # picture of the person's own, the request itself is the check's source, measured on the model.
                # With their pictures on hand the 1.5 rule stands: a check is measured on them.
                pictures = persons_pictures(workdir) if pictures is None else pictures
                if pictures:
                    bad.append(f"decision.{name}: source {REQUEST_SOURCE} is the request itself, which a check may "
                               "cite only while the survey holds no picture of the person's own; it holds "
                               f"{', '.join(pictures[:12])}{' ...' if len(pictures) > 12 else ''}: measure on those")
                continue
            if s is None:
                bad.append(f"decision.{name}: source {sid} is not in survey/sources.json")
            elif s.get("illustrative") or s.get("kind") in _NOT_PICTURES:
                # groa-worker#987 (staging 2026-12-01): the person's only picture was the viewer screenshot; the
                # message said only "not the person's picture", and the repair dropped checkSpec altogether
                bad.append(f"decision.{name}: source {sid} is {_not_a_picture(s)}, not the person's picture; "
                           f"{_cite_instead(workdir)}")
            elif name == "checkResult" and sid not in passed:
                bad.append(f"decision.checkResult: {sid} has no lined-up camera, so nothing was measured on it; line it "
                           "up or ask the person to, and do not report or converge on it")
    res = d.get("checkResult")
    if isinstance(res, dict) and isinstance(res.get("output"), str) and res["output"]:
        rel = res["output"].lstrip("/")
        if rel.startswith("survey/"):  # named from the workdir, as the skill writes it: survey/measure/x.json
            rel = rel[len("survey/"):]
        base = (workdir / "survey").resolve()
        f = (base / rel).resolve()
        if ".." in rel.split("/") or base not in f.parents or not f.is_file():
            bad.append(f"decision.checkResult.output {res['output']} is not a file in survey/")
        elif written_before.get(rel) == hashlib.sha256(f.read_bytes()).hexdigest():
            bad.append(f"decision.checkResult.output {res['output']} was not written this round: measure this model")
    bad += _measured_instruction(workdir, d.get("instruction"))
    return bad


# -- what a `met` item and a "measured" value rest on ---------------------------------------------------------
#
# Staging 2026-12-01 (E6 runs 5 and 6, groa-worker#983): round 3 said "the model meets 15 of the plan's 15 parts"
# while the camera fit had failed on every photo that round, and a round-2 instruction called sizes "measured" that
# came from `survey measure`'s own joint fit (cameras and sizes solved together, verdict ok up to 15 px) while no
# photo had a lined-up camera (`add`'s gate: 4 px mean, outline 85 %). An item's `model` is Heimdal's word; what it
# rests on is read here from the survey's own files.

#: kinds that are not a picture of the building the person gave (a viewer screenshot lines up by construction)
_NOT_PICTURES = ("text", "viewer_screenshot")
_MEASURED = re.compile(r"\bmeasur(?:ed|ements?)\b", re.IGNORECASE)
_SURVEY_FILE = re.compile(r"(?:survey/)?((?:measure|shape|depth|rounds|scripts)/[A-Za-z0-9_][A-Za-z0-9_./-]*)")
#: a survey file named as evidence is read up to this many bytes for the pictures it names
MAX_EVIDENCE_BYTES = 1024 * 1024


def picture_fits(workdir: Path) -> dict[str, dict[str, Any]]:
    """The person's pictures (``sources.json``: not text, not a viewer screenshot, not illustrative) and each one's
    latest camera: ``{id: {"gate": "passed" | "failed" | "none", "version": int | None, "reason": str}}``."""
    cams = _rows(workdir, "cameras.json", "cameras")
    out: dict[str, dict[str, Any]] = {}
    for s in _rows(workdir, "sources.json", "sources"):
        sid = s.get("id")
        if not isinstance(sid, str) or not _ID.match(sid) or s.get("illustrative") or s.get("kind") in _NOT_PICTURES:
            continue
        mine = [(c["version"] if isinstance(c.get("version"), int) else 0, n, c)
                for n, c in enumerate(cams) if c.get("source") == sid]
        if not mine:
            out[sid] = {"gate": "none", "version": None, "reason": "no camera was fitted to it"}
            continue
        v, _, c = max(mine, key=lambda t: (t[0], t[1]))
        reason = c["reason"].strip() if isinstance(c.get("reason"), str) and c["reason"].strip() else \
            "cameras.json records no reason"
        out[sid] = {"gate": "passed" if c.get("gate") == "passed" else "failed", "version": v or None,
                    "reason": reason}
    return out


def _named(text: str, ids: Iterable[str]) -> list[str]:
    """The ids `text` names, each as a whole id; one inside a file name counts (``carport-a-points.json``). A match
    inside a longer id's match is that id, not the shorter one: ``carport-a-outside`` does not name ``carport-a``."""
    alts = sorted(set(ids), key=lambda x: (-len(x), x))
    if not alts:
        return []
    # one left-to-right pass, longest alternative first at each position: a match consumes its text, so a
    # shorter id inside it is never seen, while a separate occurrence of the shorter one still is
    pattern = re.compile(rf"(?<![a-z0-9_])(?:{'|'.join(re.escape(i) for i in alts)})(?![a-z0-9_])")
    return sorted({m.group(0) for m in pattern.finditer(text)})


def _survey_files(workdir: Path, text: str) -> list[Path]:
    """The survey files `text` names (``survey/measure/round2.json`` or ``measure/round2.json``) that exist inside
    survey/; a name that escapes it, or names no file, is not one."""
    base = (Path(workdir) / "survey").resolve()
    out: list[Path] = []
    for m in _SURVEY_FILE.finditer(text):
        rel = m.group(1).rstrip(".")
        f = (base / rel).resolve()
        if ".." not in rel.split("/") and base in f.parents and f.is_file() and f not in out:
            out.append(f)
    return out


def rests_on(workdir: Path, item: dict[str, Any], fits: dict[str, dict[str, Any]]) -> tuple[list[str], bool]:
    """The pictures an item rests on, and whether its source names them: those its ``source`` names, directly or
    through a survey file it names. A ``measured`` item that names none rests on every picture: it does not say
    which it was measured on."""
    text = str(item.get("source") or "")
    pics = set(_named(text, fits))
    for f in _survey_files(workdir, text):
        try:
            with f.open("rb") as fh:
                pics.update(_named(fh.read(MAX_EVIDENCE_BYTES).decode("utf-8", errors="replace"), fits))
        except OSError as exc:
            # which pictures it names is unknown, so it may name any of them: the item rests on all, never fewer
            logger.warning("survey plan: evidence file %s could not be read (%s); the item rests on every picture",
                           _log_id(f.name), type(exc).__name__)
            pics.update(fits)
    if pics:
        return sorted(pics), True
    return (sorted(fits), False) if item.get("sure") == "measured" else ([], True)


def unverified_items(workdir: Path, plan: Plan) -> list[dict[str, Any]]:
    """The items the plan calls ``met`` that rest on a picture with no lined-up camera (its latest camera failed, or
    it has none): ``[{"id", "name", "pictures", "named"}]``. Such an item is ``unverified``, never met: the picture
    that would show it was not lined up with this model."""
    fits = picture_fits(Path(workdir))
    if not fits:
        return []
    out = []
    for i in _rows_of(plan, "items"):
        if i.get("model") != "met":
            continue
        pics, named = rests_on(Path(workdir), i, fits)
        down = [p for p in pics if fits[p]["gate"] != "passed"]
        if down:
            out.append({"id": i.get("id"), "name": str(i.get("name") or i.get("id")), "pictures": down,
                        "named": named})
    return out


def unverified_report(workdir: Path, plan: Plan) -> list[dict[str, Any]]:
    """Every item whose ``model`` is ``unverified`` now (marked this round, kept from an earlier one, or written so
    by Heimdal), with the pictures it rests on that have no lined-up camera: what the request shows."""
    fits = picture_fits(Path(workdir))
    out = []
    for i in _rows_of(plan, "items"):
        if i.get("model") != "unverified":
            continue
        pics, named = rests_on(Path(workdir), i, fits) if fits else ([], True)
        out.append({"id": i.get("id"), "name": str(i.get("name") or i.get("id")),
                    "pictures": [x for x in pics if fits[x]["gate"] != "passed"], "named": named})
    return out


def mark_unverified(workdir: Path, plan: Plan) -> list[dict[str, Any]]:
    """``unverified_items``, each one's ``model`` set to ``unverified`` in `plan` (in place). Returns them."""
    found = unverified_items(workdir, plan)
    ids = {u["id"] for u in found}
    for i in _rows_of(plan, "items"):
        if i.get("id") in ids and i.get("model") == "met":
            i["model"] = "unverified"
    return found


def mark_unverified_file(workdir: Path) -> tuple[Plan | None, list[dict[str, Any]]]:
    """``mark_unverified`` on survey/plan.json, written back (never through a link). Returns the plan as marked and
    what was marked, each said at warning: the request shows fewer parts met than Heimdal wrote."""
    plan = read_plan(Path(workdir))
    if plan is None:
        return None, []
    found = mark_unverified(Path(workdir), plan)
    for u in found:
        logger.warning("survey plan: item %s is met in plan.json but rests on %s with no lined-up camera; marked "
                       "unverified", _log_id(u["id"]), ", ".join(_log_id(x) for x in u["pictures"]))
    if found and not _write_plan(Path(workdir), plan):
        logger.warning("survey plan: plan.json is a link or outside survey/; %d unverified item(s) not written back "
                       "(the round still reports them)", len(found))
    return plan, found


def _log_id(v: Any) -> str:
    """An id from the agent's files, as a log may carry it: the id characters only (no line breaks, no markup)."""
    return re.sub(r"[^a-z0-9_-]", "?", str(v))[:64]


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n - 3].rstrip() + "..."


def evidence_open(workdir: Path, unverified: list[dict[str, Any]], *, has_model: bool) -> list[dict[str, str]]:
    """What the request shows as open besides the plan's own entries (kind ``missing``): each of the person's
    pictures not lined up with the model, with the reason its fit failed, and each ``unverified`` item
    (``unverified_report``: all of them, not only this round's new ones)."""
    out: list[dict[str, str]] = []
    if has_model:
        for sid, f in sorted(picture_fits(Path(workdir)).items()):
            if f["gate"] == "failed":
                out.append({"kind": "missing", "text": _clip(
                    f"{sid} did not line up with the model (camera v{f['version']}): {f['reason']}", 600)})
            elif f["gate"] == "none":
                out.append({"kind": "missing",
                            "text": f"{sid} is not lined up with the model: no camera was fitted to it."})
    for u in unverified:
        if not u["pictures"]:
            out.append({"kind": "missing", "text": _clip(f"{u['name']}: unverified on this model (so marked in the "
                                                         "plan).", 600)})
            continue
        verb = "has" if len(u["pictures"]) == 1 else "have"
        how = "" if u["named"] else " (its source names no picture, so a measured value rests on all of them)"
        out.append({"kind": "missing", "text": _clip(
            f"{u['name']}: unverified on this model. It rests on {', '.join(u['pictures'])}, which {verb} no "
            f"lined-up camera{how}, so nothing on them was measured.", 600)})
    return out


def _measured_instruction(workdir: Path, instruction: Any) -> list[str]:
    """An instruction may call a value measured only when it says what it was measured on: pictures with a lined-up
    camera, or the survey/ file of the run that gave it. E6 run 6 (2026-12-01): "apply the measured grid and post
    dimensions from round 2", with no picture lined up."""
    if not isinstance(instruction, str) or not _MEASURED.search(instruction):
        return []
    if _survey_files(workdir, instruction):
        return []
    fits = picture_fits(Path(workdir))
    named = _named(instruction, fits)
    down = [p for p in named if fits[p]["gate"] != "passed"]
    if named and not down:
        return []
    if down:
        return [f"decision.instruction calls values measured on {', '.join(down)}, which "
                f"{'has' if len(down) == 1 else 'have'} no lined-up camera: say where the values come from (the "
                "survey/ file of the run that gave them, such as survey/measure/<run>.json), or line the picture up "
                "first; `survey measure` fits its own cameras with the sizes free, which is not a lined-up camera"]
    return ["decision.instruction calls values measured but does not say what they were measured on: name in it the "
            "pictures with a lined-up camera, or the survey/ file of the run that gave them "
            "(survey/measure/<run>.json)"]


# -- two plans (the rules across rounds) --------------------------------------------------------------------


def _moved(old: dict[str, Any], new: dict[str, Any]) -> bool:
    a, b = old.get("value"), new.get("value")
    if _is_number(a) and _is_number(b) and old.get("unit") == new.get("unit"):
        tol = math.hypot(float(old.get("uncertainty") or 0), float(new.get("uncertainty") or 0))
        return abs(float(b) - float(a)) > tol
    return a != b


def check_rounds(prev: Plan | None, plan: Plan, *, round_n: int, request: str, max_rounds: int = MAX_ROUNDS,
                 model_unchanged: bool = False) -> list[str]:
    """``check_shape`` and the rules across two plans. ``prev`` is the plan this round started from."""
    bad = check_shape(plan)
    if bad:
        return bad
    d = plan["decision"]
    if d.get("round") != round_n:
        bad.append(f"decision.round must be {round_n} (this request's round)")
    if d.get("maxRounds") != max_rounds:
        bad.append(f"decision.maxRounds must be {max_rounds}")
    if d.get("request") != request:
        bad.append(f"decision.request must be {request}")
    if round_n == 1 and d.get("previousCheck") != "not_checked" and d.get("kind") != "converged":
        # 2026-11-27: a new request's round 1 said "the last step's check failed"; the step it meant was
        # another request's, and the person on this one never asked for it
        bad.append("this is the request's first round: no step of it has been built, so decision.previousCheck is "
                   "not_checked (converged reports passed, with the check measured this round)")
    if model_unchanged and d.get("previousCheck") != "not_checked" and d.get("kind") != "converged":
        # 2026-11-27: round 2 said the last check "failed" when Gróa had built nothing since round 1.
        # converged is the exception here as in round 1: it reports passed with the check measured this round
        bad.append("the model is the one the last round measured (no new version since), so decision.previousCheck "
                   "is not_checked (converged reports passed, with the check measured this round)")
    if round_n >= max_rounds and d.get("kind") == "instruct":
        bad.append(f"round {round_n} is the last of {max_rounds}: decide converged or ask (you may still write the "
                   "instruction you would give, for the person to decide)")
    if prev is None:
        return bad
    closed = {c["id"]: c for c in plan["closed"]}
    items = {i["id"]: i for i in plan["items"]}
    open_now = {o["id"] for o in plan["open"]}
    for o in prev.get("open") or []:
        oid = o.get("id")
        if isinstance(oid, str) and oid not in open_now and oid not in closed:
            bad.append(f"open entry {oid} ({str(o.get('text', ''))[:80]}) is gone: keep it open or close it "
                       "with a reason")
    changed_now = {c["item"] for c in plan["changes"] if c.get("round") == round_n}
    for old in prev.get("items") or []:
        iid = old.get("id")
        if not isinstance(iid, str):
            continue
        new = items.get(iid)
        if new is None:
            if iid not in closed:
                bad.append(f"item {iid} ({old.get('name')}) is gone: keep it or close it with a reason")
            continue
        if _moved(old, new) and iid not in changed_now:
            bad.append(f"item {iid} ({old.get('name')}) moved from {old.get('value')} to {new.get('value')}"
                       f"{' ' + str(new.get('unit')) if new.get('unit') else ''}, beyond the two readings' "
                       f"uncertainty: add a change for round {round_n} with its reason, or open a contradiction")
    return bad


# -- what the request shows ---------------------------------------------------------------------------------


def _shown(v: Any, unit: Any) -> str:
    if _is_number(v):
        n = int(v) if float(v).is_integer() else v
        return f"{n} {unit}" if unit and unit != "count" else str(n)
    return str(v)


def round_summary(prev: Plan | None, plan: Plan, evidence: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """This round as the request shows it: the decision, what changed, what is settled, what is open."""
    d = plan["decision"]
    r = d["round"]
    items = {i["id"]: i for i in plan["items"]}
    old_items = {i.get("id"): i for i in (prev or {}).get("items") or [] if isinstance(i, dict)}
    old_open = {o.get("id"): o for o in (prev or {}).get("open") or [] if isinstance(o, dict)}
    out: dict[str, Any] = {"round": r, "maxRounds": d["maxRounds"], "decision": d["kind"],
                           "previousCheck": d["previousCheck"],
                           "met": sum(1 for i in plan["items"] if i.get("model") == "met"), "total": len(plan["items"])}
    for k in ("instruction", "check", "question"):
        if d.get(k):
            out[k] = d[k]
    res = d.get("checkResult")
    if isinstance(res, dict) and _num(res.get("measured")):
        # survey 1.5: what the check measured, so the request shows the number and the pictures, not a verdict
        out["checked"] = {k: res[k] for k in ("sources", "measured", "expected", "tolerance", "unit") if k in res}
    changed = []
    for c in plan["changes"]:
        if c.get("round") != r:
            continue
        unit = (items.get(c["item"]) or old_items.get(c["item"]) or {}).get("unit")
        name = (items.get(c["item"]) or old_items.get(c["item"]) or {}).get("name") or c["item"]
        changed.append({"item": name, "from": _shown(c["from"], unit), "to": _shown(c["to"], unit), "reason": c["reason"]})
    out["changed"] = changed
    # `evidence` (evidence_open): the pictures not lined up and the items marked unverified, after Heimdal's own
    out["open"] = [{"kind": o["kind"], "text": o["text"]} for o in plan["open"]] + list(evidence or [])
    closed = []
    for c in plan["closed"]:
        if c.get("round") != r:
            continue
        was = old_open.get(c["id"]) or old_items.get(c["id"]) or {}
        closed.append({"text": str(was.get("text") or was.get("name") or c["id"]), "reason": c["reason"]})
    out["closed"] = closed
    return out


# -- by hand: begin, check, record --------------------------------------------------------------------------
#
# A host that runs Heimdal snapshots the survey before the run and checks the plan after it. Run by hand (any
# coding agent with agents/heimdal/SKILL.md), the same three steps are commands:
#
#   python -m tools.survey plan begin  --workdir . --request R [--model output.ifc]   # before you read anything
#   python -m tools.survey plan check  --workdir .                                     # after you wrote plan.json
#   python -m tools.survey plan record --workdir .                                     # when check is clean
#
# ``begin`` keeps what the round started from in ``survey/.plan-round.json`` (a dot-file: not part of the survey).

ROUND_FILE = ".plan-round.json"


def _sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def survey_shas(workdir: Path) -> dict[str, str]:
    """Every survey/ file's sha256 now, by path inside survey/ (what "written this round" is measured against)."""
    base = workdir / "survey"
    if not base.is_dir():
        return {}
    return {p.relative_to(base).as_posix(): _sha256(p.read_bytes()) for p in base.rglob("*")
            if p.is_file() and p.name != ROUND_FILE}


def round_rules(round_n: int, *, request: str, has_plan: bool, model_unchanged: bool,
                max_rounds: int = MAX_ROUNDS, pictures: list[str] | None = None) -> list[str]:
    """The round's facts, in the words a host gives Heimdal in its prompt."""
    last = round_n >= max_rounds
    return [
        f"This is round {round_n} of {max_rounds} on request {request}. In plan.json set decision.round {round_n}, "
        f"decision.maxRounds {max_rounds} and decision.request {request}.",
        ("survey/plan.json holds the plan as the last round left it. Keep every item's and open entry's id; nothing "
         "leaves without a closed entry and its reason; a value that moves beyond the two readings' uncertainty is a "
         "change for this round, or an open contradiction. Report the last instruction's check as "
         "decision.previousCheck." if has_plan else
         "There is no plan yet: write the first one. decision.previousCheck is not_checked."),
        ("This is the last round: decide converged or ask." if last else
         "Decide converged, instruct (one instruction and its check) or ask (one question)."),
        *(["The model is the one the last round measured: nothing was built since, so decision.previousCheck is "
           "not_checked, unless you decide converged."] if model_unchanged and round_n > 1 else []),
        *(["This is the request's first round: decision.previousCheck is not_checked, unless you decide converged."]
          if round_n == 1 else []),
        ("converged reports decision.previousCheck passed, with the check measured this round (checkResult), in any "
         "round: a model that already meets the plan converges at once."),
        "A check is a number measured on the person's own pictures, with checkSpec on an instruction and checkResult "
        "(the number, its lined-up sources, its file under survey/measure/ written this round) on a reported check "
        "and on converged.",
        check_sources_rule(pictures or []),
    ]


def begin_round(workdir: Path, request: str, model: str = "output.ifc") -> dict[str, Any]:
    """Snapshot what this round starts from. Returns the round's facts and rules."""
    if not _text(request, 1, 200):
        raise PlanError(["--request names the request this round is on (any stable id)"])
    workdir = Path(workdir)
    prev = read_plan(workdir)
    m = workdir / model
    sha = _sha256(m.read_bytes()) if m.is_file() else None
    round_n = next_round(workdir, request)
    unchanged = sha is not None and sha == last_model_sha(workdir, request)
    state = {"request": request, "round": round_n, "maxRounds": MAX_ROUNDS, "model": model, "modelSha256": sha,
             "modelUnchanged": unchanged, "plan": prev, "shas": survey_shas(workdir)}
    p = workdir / "survey" / ROUND_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    return {"request": request, "round": round_n, "maxRounds": MAX_ROUNDS, "modelUnchanged": unchanged,
            "rules": round_rules(round_n, request=request, has_plan=prev is not None, model_unchanged=unchanged,
                                pictures=persons_pictures(workdir))}


def _round_state(workdir: Path) -> dict[str, Any]:
    p = Path(workdir) / "survey" / ROUND_FILE
    if not p.is_file():
        raise PlanError([f"no round is open: run `python -m tools.survey plan begin --request R` first ({p.name})"])
    return json.loads(p.read_text(encoding="utf-8"))


def check_round(workdir: Path) -> list[str]:
    """Every rule a host checks after Heimdal's run, against what ``begin_round`` kept. Empty is clean."""
    workdir = Path(workdir)
    st = _round_state(workdir)
    normalize_file(workdir)  # a pure spelling of an allowed value is rewritten, not refused
    plan = read_plan(workdir)
    if plan is None:
        return ["survey/plan.json is missing: write the plan"]
    return (check_rounds(st["plan"], plan, round_n=st["round"], request=st["request"],
                         max_rounds=st.get("maxRounds", MAX_ROUNDS), model_unchanged=bool(st.get("modelUnchanged")))
            + check_evidence(workdir, plan, st.get("shas") or {}))


def record_round(workdir: Path, at: str) -> dict[str, Any]:
    """Append the round to iterations.jsonl once it checks clean; returns the round as the request shows it."""
    workdir = Path(workdir)
    problems = check_round(workdir)
    if problems:
        raise PlanError(problems)
    st = _round_state(workdir)
    # a met item whose pictures are not lined up is unverified, written back before the round is counted
    plan, _ = mark_unverified_file(workdir)
    assert plan is not None
    # the report first: a failure here leaves the round open to fix and record again
    evidence = evidence_open(workdir, unverified_report(workdir, plan), has_model=st.get("modelSha256") is not None)
    row = append_iteration(workdir, plan, at, st.get("modelSha256"))
    (workdir / "survey" / ROUND_FILE).unlink()
    return {"iteration": row, "round": round_summary(st["plan"], plan, evidence)}
