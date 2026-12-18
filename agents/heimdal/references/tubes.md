# Tubes and shells

Start with [trace](trace.md) and the [joint fit](curves.md).

**One long body followed under the ground** (a pipe, a cable, a duct whose hidden run matters and is asked for):
the tube tools. `tools.survey seed` makes a tube from the visual hull of the traces, `tools.survey wriggle` fits
it with the cameras held (its stop rule adds a control point where the residual is worst and keeps it only when
the chi-squared falls by more than twice the parameters added), `tools.survey.tube.lite_step_mesh` builds it and
`tools.survey wriggle-deck` presents it (`tools/README.md` "Curved bodies"). A photo it flags `suspectCamera`
goes back to the camera evidence; do not bend the shape to it.

**A freeform shell** (one skin that folds, peels off the ground and rises, where no row of balls will do):
the model is a surface you write yourself, and its named numbers are the unknowns.

- **Build it from raw geometry in `output.py`**: a function from a few named numbers to vertices and faces, as a
  `Mesh`. `examples/12_stellarator.py` to `14_stellarator.py` build closed surfaces from a formula;
  `examples/15_hoyt_facade_process.py` builds a sculpted block step by step from what a person described. Declare
  each number with `lite_step.param(value, unit, label)`, so the fit, the person and the next round all name
  the same thing.
- **Put the numbers where the shape bends**: a crest line, a fold, the edge where the skin meets the ground, a
  section at each place the profile changes. A regular grid of control points spends most of its numbers on
  flat stretches and has too few at the folds. Start with few; add one where the residual is worst and keep it
  only when chi-squared falls by more than twice what was added.
- **Measure it in the picture**: the compiled model's outline against each photo's edge (`tools.survey outline`,
  next), cameras and shape in one graph where you can: build it as a `Graph` and solve it with `graph.solve`
  (that gives every fact its residual, its gate and the evidence hash). `register_factor_type` takes a factor of
  your own, and `graph.numeric_factor(err, node_types)` gives its Jacobians, each node stepped by its type (a
  clock by 1 s; your own differences on a clock come out zero). A body with corners is
  `tools/factorgraph/observed.py`.
- A part no picture shows stays plain, is named as not determined, and is not smoothed into a guess.
