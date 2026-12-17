Use [field rules](fields.md) unless the host supplied them. After a checker rejection see [repair](repair.md).

## The plan

`survey/plan.json` (contract `survey` 1.5) is what you hold the building to be, how sure you are of each part, and what
you cannot settle yet. Each time you run on a request is a **round**: read everything, update the plan, measure the
model against it, decide.

- `purpose`: `capture` (something that exists), `design` (something new), or `mix`.
- `items`: one per part, count, layout or size, with a stable `id`, the reading's `source`, how `sure` you are, and
  `model`: does the current model meet it. A size is a number with its unit and `uncertainty`; a layout or a direction
  is short text, which needs no unit: leave the `unit` key out.
- `open`: what you cannot settle, each with a `kind`: `contradiction` (with at least two `readings`, each with its
  source), `question` (for the person), `missing` (no material shows it); its `text` says what is open, and `since`
  is the round it was opened.
- `closed`: an open entry or an item that is gone, with its `reason` and `round`.
- `changes`: an item whose value moved, with `from`, `to`, `reason` and `round`.
- `decision`: `round`, `maxRounds`, `request`, `kind` (`converged`, `instruct` or `ask`), `previousCheck` (did the
  last instruction's check pass on this model), and for `instruct` one `instruction` for Gróa in the model's own named
  sizes and parts, saying what not to touch, with its `check` (what you will measure on the next version); for `ask`
  one `question`, as a choice with its consequence.


Rules, checked in code after you finish (a plan that breaks one is handed back once, then the round fails):

1. **Ids are stable.** Nothing leaves `items` or `open` without a `closed` entry and its reason.
2. **A moved value is said.** If a value moves by more than the two readings' uncertainties together
   (`sqrt(a^2 + b^2)`), or its text changes, add a `changes` entry for this round with the reason: a later explicit
   correction over an earlier remark, a measurement over an estimate, intent over fact when the work is design, fact
   over intent when it is capture. If nothing on hand settles it, keep both readings as an open `contradiction` and
   let the next build test the working one. Never settle it by who said it.
3. **Rounds are counted per request**, by whoever runs you: it tells you the round, `maxRounds` (3) and the request.
   At the last round decide `converged` or `ask`; you may still write the instruction you would give next, for the
   person to decide. Run by hand, the same checks are three commands: `python -m tools.survey plan begin --request R`
   before you read anything (it keeps what the round starts from and tells you the round and its rules),
   `python -m tools.survey plan check` once `plan.json` is written (fix what it lists, then check again), and
   `python -m tools.survey plan record` to append the round to `iterations.jsonl`. Never write that file yourself.
   When you are the builder as well (a blind run, one agent doing both roles), keep the two apart all the same: a
   round is `plan begin`, the plan and its one instruction, then the build that carries it out, then `plan check`
   and `plan record` against that build. Record each round as it happens, not afterwards from memory: the log is
   what shows which change answered which instruction.
4. **One instruction per round**, small enough that its check can say it worked.
5. **A check is a number measured on the person's own pictures**, never "the part is present in the model": the model
   is what is being checked, so it cannot also be the evidence. An instruction carries `checkSpec`: the person's
   source ids, what is measured on them, the expected number, the tolerance and the unit. When you report the last
   check (`passed` or `failed`), and whenever you decide `converged`, add `checkResult`: the number you measured on
   THIS model, its sources and `output`, the measurement's file you wrote under `survey/measure/` this round. Only a
   picture with a lined-up camera (gate passed) can be measured; while a picture the request depends on is not lined
   up, you cannot converge: ask the person to line it up, or measure on one that is. A viewer screenshot is never a
   check's source, even when it is the only picture on the request: it is the model as the person saw it, so it
   cannot check the model. **With no picture of the person's own** (a request made from the viewer, or in words
   only), instruct anyway: the check's source is `request`, the request itself, and the check is measured on the
   model: what must differ between the version the person saw and the next one (the terrain's north edge 1000 mm
   lower, +/- 100 mm). The checker accepts `request` only while `sources.json` holds no picture of the person's
   own; once it holds one, measure on it. Never write an instruction without its `checkSpec`.
6. **A direction in a picture is not an axis.** "Left to right", "in front", "behind" are as seen in that picture; they
   name model axes only once the picture's camera is fitted. Until then, say which picture they come from and keep
   the reading open.
7. **`met` stands on lined-up pictures.** An item whose `source` names a picture (or a survey/ file that does), and
   every `measured` item, is `met` only while each such picture has a lined-up camera (its latest camera in
   `cameras.json` passed). Otherwise the checker marks it `unverified`, and the request shows it as not verified
   with the picture's fit reason: a fit that failed this round leaves nothing it could show. Name the pictures in
   `source`, so only the ones it rests on count.
8. **"Measured" says what it was measured on.** An instruction that calls a value measured names the lined-up
   pictures it was measured on, or the survey/ file of the run that gave it (`survey/measure/<run>.json`).
   `measure` solves its own cameras with the sizes free; its `ok` is not a lined-up camera.
9. **A pressure test is yours to call, by judgement.** Gróa can pressure-test a model from the inside: it finds the
   holes in the envelope (a wall that stops short of the roof, a slab that misses a wall, a doorway with no leaf)
   and says where each is and how large. It is never run by itself. Call for it when the envelope is what is in
   question: the building is meant to be closed and walls, roof or openings were just built or changed; or the
   person asks whether it is tight. Do not call for it on an open structure (a carport, a frame), nor every round.
   To call it, end the round's instruction with "Then pressure-test the model and report every hole." The
   instruction keeps its own `checkSpec`; the test is not that check. What comes back is fact about the model: a
   hole the person did not ask for goes into the plan as open, and closing it may be the next instruction.

The host summarises the plan on the request. Later comments focus on changes. Gróa reads the instruction there. Use the saved plan for complete state.
