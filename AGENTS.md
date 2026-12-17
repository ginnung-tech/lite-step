# Lite-STEP agent instructions

Choose the role from the request before editing. Work from the repository root.
A single agent handling multiple roles keeps their writes separate.

- Model source change → [builder instructions](agents/build.md). Locate the controlling definition and protected neighbours. Look up unfamiliar symbols in [the DSL](agents/dsl-reference.md) by heading. Check the requested effect and the compile result.
- Evidence handoff → [Heimdal](agents/heimdal/SKILL.md), starting with its blind workflow. The brief defines allowed files and deliverables. Return to the builder guide for the modelling step.
- For a question alone, inspect only the relevant reference and leave project files alone.

## Survey, reconstruction and validation

These roles leave model editing to the builder. None edits `output.py`.

| Skill | Use it when | Writes |
| --- | --- | --- |
| [`agents/heimdal/SKILL.md`](agents/heimdal/SKILL.md) | someone gives pictures, drawings or notes the model should match, or asks how well it does | `survey/` only |
| [`agents/reconstruction/SKILL.md`](agents/reconstruction/SKILL.md) | someone brings video, drone footage, a photo set or a scan of the real thing | suggestions only: what to do outside Lite-STEP, and how cameras and clean meshes come back in |
| [`agents/validation/ifc/SKILL.md`](agents/validation/ifc/SKILL.md) | a build is done and there is a `spec.md` to hold it to | `validation-errors.md`, `summary.txt` |
| [`agents/validation/vision/SKILL.md`](agents/validation/vision/SKILL.md) | the same, by looking: six rendered views against the spec | `render_*.png`, `validation-errors.md`, `summary.txt` |

A `spec.md` follows [`agents/spec-template.md`](agents/spec-template.md).

**Pictures come from Ginnung Datum.** Renders of the model (`lite-step render`), a presentation's slides
(`lite-step datum slides <project> --out <folder>`, the rubber-duck review's duckies included) and test photos are all
drawn by this computer's Datum, so what you look at is what the person sees in the app. See
[`tools/README.md`](tools/README.md#3f-ginnung-datum-toolsdatum).

**Running as Heimdal.** Start at the skill entry and follow the relevant links. The library is `tools/survey`, run from this repo's root
with `--workdir` at the project (`python -m tools.survey …`; `tools/` is not installed by `pip install -e .`).
Install its extras once: `pip install -r tools/survey/requirements.txt`. One round on a request:

1. `python -m tools.survey plan begin --workdir P --request R`: prints the round, `maxRounds` and the rules
   for this round, and keeps the plan and the survey as they were.
2. Take pictures in (`add`), fit, measure (`measure`, `shape`), present the duckies, as the skill says. Write `survey/plan.json`.
3. `python -m tools.survey plan check --workdir P`: the same checks a host runs. Exit 1 lists what breaks a
   rule; fix the plan and check again.
4. `python -m tools.survey plan record --workdir P` appends the round to `iterations.jsonl` (refused while a
   rule is broken), then `python -m tools.survey index --workdir P` last.

Then the decision: `instruct` is one change for whoever builds the model (`plan.json` → `decision.instruction`,
with its `checkSpec`); build it, compile, and start the next round with `plan begin` again. `ask` is a question
for the person; `converged` needs a passed check measured on the person's own pictures this round.

The traps: a picture that is not lined up measures nothing (ask, do not converge); "left to right" in a photo
is not an axis until its camera is fitted; counts and sizes come from geometry, never from looking.

**Building something from pictures of it is a Heimdal job from the first round, not after.** A sculpture, a
vault, a facade: take the pictures in, fit them (drawings with `--view`), and measure each version with
`python -m tools.survey shape`, which gives the outline's error per height and side in millimetres and the
elements at fault. Comparing your own renders with the photos by eye does not converge: a statue built that way
looked roughly right in perspective and measured IoU 0.69 against its elevation drawings; measured and
corrected (lean, datums, and a scan for the skin) it reached 0.87-0.89 on all four.

MIT licensed.
