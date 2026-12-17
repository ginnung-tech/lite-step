Blind handoff only. Start with [trace](trace.md), then [measurement choices](measure.md), [solve](solve.md) and [review](review.md). Use the filtered tools/factortest/README.md for frames, handoff and deck conventions. Follow the brief for required deliverables and permitted paths.

## A test handoff (`handoff/<L>/`): the path, in order

A blind test gives you `handoff/<L>/evidence.json` and its photos, and no person to ask: what you would ask goes in
your write-up. The sections below say how each step works; this is the order, and the tool for each.

1. **Trace** every photo into its trace record (survey-trace, [tracing an outline](trace.md)): a stretch along each
   visible edge, and for a box a `corner` feature per corner you see (the model's corner name, its two stretches).
   Name each corner by its block and the faces that meet there before you measure it, and keep that name for
   that one physical corner in every photo: a name used for two corners ties two places into one.
   No pixel in your code, ever.
2. **Measure** with the tools, not by eye. A box: `python -m tools.survey corners --image <photo> --trace <trace>
   --out <dir>` per photo (crossed edge lines, one joint covariance). A curved part: `parts.add_snapped` on the
   snapped trace, and surface ties (`tools/survey/ties.py`) between neighbouring photos.
3. **Graph and solve.** A box: `tools/factorgraph/observed.py`, each photo's corners one group
   (`corners.as_group`), the tape or the figure as the scale. A curved part: `tools/survey/parts.py`. Report
   covariances and residuals from the solve, never typed ones.
   - Every size, every placement and every camera is an unknown in the graph: start it from a guess and let the
     solve move it. A size still equal to its starting guess was not measured: say so, and give it a wide sigma.
   - A face no photo sees is unknown: the sizes only it would fix get sigmas that say so.
   - No tape and no figure in the handoff: do not invent a scale. `alignment.relative_scale(graph)`
     (`tools/factorgraph/alignment.py`) fixes the unit by a gauge (a `scale_gauge`: the baseline between two
     cameras is 1) and returns the scale as `unobservable`. Report ratios (height over length), never metres.
4. **Write `result.json`** (factortest-result). 1.0 is enough: cameras, shape, families. A box's `corners` is 8
   rows of `[x, y, z]`. With no scale in the handoff, `scale` is `{"reference": "none", "gauge": "<what fixes
   the unit, in words>"}`, with no residual and no unit. The 1.2 fields (status,
   hypotheses, each camera's solution) come only from `alignment.add_to_result`; never write them by hand. Then
   `python -m tools.results check handoff/<L>/result.json` until it prints `ok`: the scorer refuses anything else.
5. **Build, present, look** (the duck run, "Show the person"): on every slide the model must lie on the photo's
   building. If it does not, the solve is wrong, whatever its numbers say: go back to 2.
