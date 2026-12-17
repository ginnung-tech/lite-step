For a mismatch revisit [fit](fit.md) and [measurement choices](measure.md).

## Show the person

**A model over a picture must be seen.** Name the deck's subject once (`deck.subject([...])`): every step that
shows the model over a photo then draws its outline in a contrasting tone. A pale model over a pale building,
left as it is, hides every error. Video evidence gets a step per chosen frame, through that frame's solved
camera (`deck.run_frames`), frames chosen by new direction.

**Measured marks stand in 3D; only words and figures stand on the screen.** On a slide (`tools/duck`), what you
measured is drawn as places of the world: the model's outline is `outline(["tube:main"])`, which Datum draws itself
from the compiled elements through the slide's camera; the photo's edge is `trace(points, values=…)` from
`outline.json`'s `trace` (its points are world places, its values the offsets in px, coloured from the tone at
1.5 px to `warning` at 3); a measured point is `circle(world=…)`. Never a ring or a line on a picture's pixels
for a measurement (`circle(px=…)`, `polyline`): a mark on a pixel says only where you put it. Callouts and a box
plot of the offsets stand on the screen, with a leader to each place they speak of (`labels`). Datum dashes a trace
where the model stands in front of it.

Numbers alone are hard to check. When you run on a person's own computer (an IDE, a terminal), end a round
by putting what you measured in front of them in Ginnung Datum, the app that shows the project:

```bash
lite-step datum open                          # the project around this folder: model, layers, evidence scenes
lite-step datum open --evidence <scene id>    # and open the scene that shows how a finding was measured
```

It uses the Datum already open, or starts the one chosen with `lite-step datum setup`. When the Datum is not
yours to start (the person's, another agent's, or you run in a sandbox), set `LITE_STEP_DATUM_REQUIRE_RUNNING=1` or
pass `--require-running`: the command then only connects, and fails at once with
`No running Datum reachable on port N` when it cannot; report that instead of starting one. **Your own review
never needs that window**: `lite-step datum slides <project> --out <folder>` draws every slide with an engine it
starts and stops itself, over pipes, whether or not a Datum is open anywhere (`--caption` draws each slide's
title and about over it, so a picture sent on its own still says what it shows). Exit code 2 means no
Datum can be used here (the person chose none, or has not set one up): say so in your reply and go on; the
files in `survey/` are the result either way. On Gróa nothing is opened: the person sees the project in
Ginnung.

When the person asks for the factor graph's numbers (what each family weighs, where the misfit sits, how sure each
value is), write the graph as a page: `python -m tools.factorgraph.report <graph.json or its folder> --photos
<frames> --out <page.html>`. If it exits 1, the page says why the graph cannot be read; tell the person that instead
of a page. Findings listed at the top of the page are yours to answer before you send it.
