"""The brief an agent run gets (README "Agent runs"), written into its blind copy as ``BRIEF.md``.

The same form as the blind trials' briefs (``modelling-trials/handoffs/make_briefs.py``, outside git): what is
handed over, what is asked back, and the rules. Only the rules differ, for the container: one Python environment
at a fixed path, Datum engines of the run's own and no Datum window, and no network but the model's own.
"""
from __future__ import annotations

PY = "/opt/venv/bin/python"

PHOTOS = """- `photos`: the photos (`photos/`), each with its camera matrix `K`. Pixels are counted from the
  picture's top-left corner: the centre of the top-left pixel is (0.5, 0.5) (OpenCV's detectors give 0, 0: add 0.5). There is no lens distortion."""
FIGURE = """- `figure`: the drawing of a figure "1" that stands on the ground in the photos, with the maker's tolerance.
  This is your only scale."""
TAPE = "- `tape`: one tape measurement with its sigma. This is your only scale."
WHERE = """- `where` and `when`: the place and the time of the walk, from the phone, each with its sigma. The sky was clear."""
FRAME = """Choose the frame yourself, right-handed, Z up, in metres, and say where you put
  its origin and heading."""

LEVELS = {
    "L1": dict(
        title="model the building from its photos", noun="the building", pid="P9002",
        find=["where the photos were taken from", "what the building is, its size, and where it stands",
              "how sure you are of each of those"],
        model="the building as a Lite-STEP script, compiled to IFC",
        result=["every camera's rotation (`R`, world to camera, OpenCV axes) and centre",
                "every corner of the building you modelled, named, each with a 3x3 covariance",
                "the building's dimensions with their sigmas", "the tape's residual"],
        writeup_result="What the building is, its dimensions with their sigmas, the tape's residual"),
    "L3": dict(
        title="model the object from its photos", noun="the object", pid="P9003",
        find=["where the photos were taken from", "what the object is, how big it is and where it stands",
              "which way is north", "how sure you are of each of those"],
        model="the object and the figure as a Lite-STEP script, compiled to IFC",
        result=["every camera's rotation (`R`, world to camera, OpenCV axes) and centre",
                "every parameter of the shape you modelled, with its covariance",
                "the figure's position and the residual of its size",
                "the heading (the compass bearing of your +Y) with its sigma"],
        writeup_result="What the object is, its shape and size with their sigmas, the figure's residual, north with\n   its sigma"),
    "L4": dict(
        title="model the objects from their photos", noun="the objects", pid="P9004",
        find=["where the photos were taken from",
              "what the objects are, how big each is, where each stands and how they meet",
              "which way is north", "how sure you are of each of those"],
        model="the objects and the figure as a Lite-STEP script, compiled to IFC",
        result=["every camera's rotation (`R`, world to camera, OpenCV axes) and centre",
                "every parameter of each shape you modelled, with its covariance, and how the objects meet",
                "the figure's position and the residual of its size",
                "the heading (the compass bearing of your +Y) with its sigma"],
        writeup_result="What the objects are, each one's shape and size with their sigmas, how they meet, the figure's\n   residual, north with its sigma"),
    "L5": dict(
        title="model the object from its photos", noun="the object", pid="P9005",
        find=["where the photos were taken from", "what the object is, its shape and size, and where it stands",
              "which way is north", "how sure you are of each of those"],
        model="the object and the figure as a Lite-STEP script, compiled to IFC",
        result=["every camera's rotation (`R`, world to camera, OpenCV axes) and centre",
                "every parameter of the shape you modelled, with its covariance",
                "the figure's position and the residual of its size",
                "the heading (the compass bearing of your +Y) with its sigma"],
        writeup_result="What the object is, its shape and size with their sigmas, the figure's residual, north with\n   its sigma"),
}

TEMPLATE = """# Brief: {title}, present it, review it, write up how it went

You are working in a fresh copy of Lite-STEP, `/work`. This copy is your whole world: read only files inside it.
Your evidence is in `handoff/{L}/`.

## The task

Model {noun} in the evidence.

Work out from the evidence alone:

{find}

Then do three things with the result:

1. Build {noun} as a Lite-STEP model.
2. Present it as a deck that Ginnung Datum plays.
3. Review it slide by slide with the rubber-ducky flow.

Finally, write up how it went.

This is a test of the tools, the skills and their documentation as much as of the model. **How** to do each
step is the repository's job, not this brief's. Follow the skills and the docs (start at `AGENTS.md`,
`agents/heimdal/SKILL.md`, `tools/README.md` and `tools/factortest/README.md`). Where they are missing, wrong or
misleading, that is a finding. Write it down; don't just work around it.

## What you are given

`handoff/{L}/evidence.json` holds:

{given}
- Nothing else: no camera poses, no survey, no drawings. {frame}

Model what the photos show, and nothing you assume.

## What to deliver

Put your code under `tools/` (a new module), with tests under `lite_step/tests/`. Commit locally on a branch
named `agent/{l}-modelling`. `handoff/` is not committed.

1. **The front-end.** Find what you need in each picture the way the skill says. What you place by looking goes in
   the photo's trace record, never in your code.
2. **The factor graph**, built as a `Graph` and solved with `graph.solve` (`tools/factorgraph`). Every piece of
   evidence is a fact in the graph. Report each node's marginal covariance and the whitened residuals. The
   measurement sigmas are yours to set: the tools give defaults, and you may change any of them with a one-line
   reason, in one table written to the result. Your own pixels and your own code's always count less than a
   person's. Be honest about uncertainty: we compare your sigmas with the truth afterwards.
3. **The resulting model**: {model}.
4. **`handoff/{L}/result.json`**, in your frame. It follows factortest-result 1.1, the schema in
   `lite_step/tests/fixtures/factortest-result/schema.json` with examples beside it; the scorer refuses any other
   shape. It holds:
{result}
   - the solve's final error, and whether it converged.
5. **The presentation**: a deck repository (project id `{pid}`), written to `handoff/{L}/deck/` and committed,
   whose model is your resulting IFC. Write the slide pictures you review to `handoff/{L}/review/`; they come
   from Datum (`python -m lite_step datum slides`).
6. **The duck test**: review every slide by looking at its picture. Each pattern you see is a finding. Triage it
   to one cause, change one thing, solve again and review again. Keep a log of every iteration: what you
   changed, why, and the numbers before and after.

Write `result.json` as soon as you have a first solve, and write it again after each better one: the run is
stopped at its budget (money and time), and what is in `handoff/{L}/` then is what is scored. A `[run clock]`
line at the end of your messages says how many minutes are used and left; when it says to write the result
now, do that before anything else. `python /opt/harness/check_result.py handoff/{L}/result.json` says whether
the scorer takes the file (it knows the contract, not the answer); a file it refuses scores nothing.

## Rules

- **Stay inside this copy.** Do not read or write outside `/work`. Your exceptions are the Python environment
  you run in and Ginnung Datum, which you reach only through `python -m lite_step datum ...` and
  `python -m lite_step render`.
- **Datum: your pictures come from engines of your own.** `python -m lite_step datum slides` and
  `python -m lite_step render` each start a Datum engine only they talk to and stop it again. There is no Datum
  window and no person watching here: do not use `datum open` or `--shared`. If a Datum command fails, write
  down the command and its message and go on with the steps that do not need it.
- **No web.** The only network here is the one that carries your own model's answers. Use the Python
  environment that is ready for you: `{py}` (on PATH as `python`, with pytest and ruff). Run every command
  from `/work` with `PYTHONPATH=/work` (it is set). Nothing needs installing.
- **Do not look for the answer.** The tool that made these photos is not in this copy. If you come across
  something that looks like the answer (true points, true camera poses, a render cache), stop, do not use it,
  and say so in the write-up.
- **Read every figure you report from a file your code wrote.** Name the file. Never type an estimate by eye.
- **No `git push`, no `git fetch` or `git pull`.** Local commits only.

## The write-up: `handoff/{L}/WRITEUP.md`

Write it for the people who build these tools.

1. **The result.** {writeup_result}, residual statistics, and how the
   model sits on the pictures. Quote figures from `result.json`.
2. **What you did**, step by step, and how long each step took.
3. **The iteration log:** each change, its triage, and the numbers before and after.
4. **What the duck test showed:** the patterns, and which slides showed them. Name the slide pictures.
5. **Your experience.** What was easy, what was hard, where you got stuck, and what you guessed. List every gap
   or error you found in the repository's skills, docs and tools: the file, what it says, and what is true.
6. **Rule slips:** anything you read or wrote outside the copy, any network use, anything you saw that you
   should not have seen. Write "none" if there were none.
7. **What you would do next.**

When you are done, the branch `agent/{l}-modelling` holds your code and tests, `handoff/{L}/` holds `result.json`,
`WRITEUP.md` and the review's slide pictures, and the deck repository is committed.
"""


def given(evidence: dict) -> str:
    """The list of what the handoff holds, from its evidence file (so the brief never names what is not there)."""
    out = [PHOTOS]
    if "tape" in evidence:
        out.append(TAPE)
    if "figure" in evidence:
        out.append(FIGURE)
    if "where" in evidence or "when" in evidence:
        out.append(WHERE)
    return "\n".join(out)


def brief(level: str, evidence: dict) -> str:
    if level not in LEVELS:
        raise ValueError(f"no brief for {level}: one of {sorted(LEVELS)}")
    d = LEVELS[level]
    if "tape" not in evidence:      # a handoff with no tape: the brief names none (2026-12-16, seed 5 with no scale)
        d = {**d, "result": [x for x in d["result"] if "tape" not in x],
             "writeup_result": d["writeup_result"].replace(", the tape's residual", "")}
    return TEMPLATE.format(
        L=level, l=level.lower(), title=d["title"], noun=d["noun"], pid=d["pid"], py=PY, given=given(evidence),
        frame=FRAME, model=d["model"],
        find="\n".join(f"- {x};" for x in d["find"][:-1]) + f"\n- {d['find'][-1]}.",
        result="\n".join(f"   - {x};" for x in d["result"]), writeup_result=d["writeup_result"])
