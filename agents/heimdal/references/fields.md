# Plan field rules

The fields and the values they take, exactly as the checker refuses them (generated from `tools/survey/plan.py`,
`field_rules`; spelling only, such as `millimetres` for `mm` or a `unit` on a text item, is rewritten and said, not
refused):

<!-- plan-fields:begin (generated: python -m tools.survey plan fields) -->
- `version` is "1.5"; `purpose` is one of capture, design, mix.
- `items[]`: `id` (lowercase letters, digits, - or _), `name` (3 to 120 characters), `value`, `source` (3 to 300 characters), `sure` (one of sure, measured, guess, unreliable), `model` (one of met, not_met, unverified, unknown).
- An item's `value` is a number with `unit` one of mm, deg, count, ratio (mm in whole numbers), or short text (1 to 200 characters) for a layout or a direction, which needs no unit: leave the `unit` key out (null and "" are not units). `uncertainty`, when given, is a number of at least 0 in the item's unit.
- `open[]`: `id`, `kind` (one of contradiction, question, missing), `text` (3 to 600 characters), `since` (the round it was opened). A `contradiction` also has `readings`: at least two, each with `value` and `source`.
- `closed[]`: `id`, `reason` (3 to 600 characters), `round`. `changes[]`: `item`, `from`, `to`, `reason`, `round`.
- `decision.kind` is one of converged, instruct, ask; `decision.previousCheck` is one of passed, failed, not_checked.
- `model` is `met` only on what stands on this model: an item whose `source` names a picture (or a survey/ file that does), and a `measured` item, need each such picture lined up (its latest camera passed); the checker marks any other `met` item `unverified`. An instruction that calls a value measured names where it was measured: lined-up pictures, or the survey/ file of the run that gave it.
- A check's `sources` (`checkSpec`, `checkResult`) are ids of the person's own pictures in sources.json, never a `viewer_screenshot` (the model as the person saw it), a `text` source or a picture you made. When sources.json holds no picture of the person's own (only a viewer screenshot, or words), the source is `request`, the request itself, and the check is measured on the model: what must differ between the version the person saw and the next one. `instruct` always carries `checkSpec`.
<!-- plan-fields:end -->
