# Fitting curved parts

Use the [trace record](trace.md) for each observation. See [tubes and shells](tubes.md) for seeds and [review](review.md) for the visual check.

**A curved body: what you owe, and a recipe.** How you get there is yours. Three things are not:

- **The outputs**: `output.py` (it compiles; each part an element of its own, named), the solved cameras and
  the fit's own account (the graph's solution: residuals per factor, chi-squared per family, what is not
  determined), and a Datum presentation of the result.
- **At least one duck run**: present the duckies (the duck method's slides) in Datum, look at every one yourself, say what you see, change the model
  or the evidence where a slide shows a fault, and present again. The first deck of the L6 test showed one photo
  16 px out; the cause (a crest given to the wrong part) was found by looking, and was the largest gain of the run.
- **Sigmas are yours to set, in one place.** Keep one table of the sigmas you use, a reason with each, and write
  it to the result (`sigmas`, factortest-result 1.1): `source` (`person`, `agent`, `detector`, `snap`), `kind`
  (an edge kind, `point` or `any`), optional `photos`, `sigmaLinePx` and/or `sigmaPointPx`, `from` (`calibration`
  when you took the default, `agent` when you set it) and a one-line `reason` for each you set. The defaults are
  `tools/survey/source_calibration.json` and `snap_calibration.json`; give the same table to the builders
  (`parts.add_snapped(..., sigmas=table)`, or `sigma=` and `sigma_reason=` on `parts.add_line`). A sigma may differ
  by kind of photo or of edge, and may change between solves when its reason says why (whitened residuals near 2
  on the shadows of backlit photos, say). Two rules the builder holds you to: a sigma you set without a reason is
  refused, and pixels you placed or your own code found (`agent`, `detector`) get a larger sigma than a person's
  line of the same kind. A factor with a sigma you set is `kind="uncalibrated"`, and says so (`sigmaFrom`).
  Sigmas the handoff's evidence states (a figure's size, a phone's place and clock) stay as given. A regulariser
  is `kind="regulariser"` and is never reported as agreement; a residual figure comes from
  `tools.factorgraph.review.residual_figure`, never drawn by hand.

**An edge a detector found is a measurement with an error that depends on the edge.** Before any solve, look at
each stretch and say two things in its trace: `definition` (`clear`: dark body on bright sky; `soft`: haze, dusk,
low contrast; `camouflaged`: body and background alike) and `form` (`angled` or `smooth`). `tools.survey trace`
widens the snap's sigma by them (heuristics, marked so, `kind="uncalibrated"` in the graph). On a camouflaged or
smooth body a detector tends to land inside, on a stripe or a shadow line: check its edge from the outside in
(the first change from the background, not the strongest line), and where you cannot tell, ask the person for
a few points on that photo (Datum's correction workspace) instead of trusting the detector.

Model what the photos show: one part per visible stretch (a back out of the sand, a raised neck). What is buried
or hidden is unknown; say so, and do not join parts through the ground on a guess. Give each part one name used in
every photo, and their order along the body.

**The recipe** (it took a blind run's raw start, cameras 56 m off, to cameras 1.6 m and 0.4 degrees and a skin
0.4 m (median) from the truth, in two solves; `tools/README.md` "Visible parts" has the calls):

1. **The parts and the cameras are nodes of one factor graph** (`tools.factorgraph.graph`; `tools.survey.parts`
   registers `arc_part`: three centreline points and two radii, the union of balls along them, cut at the ground).
   Start each part roughly where it stands, each camera roughly where it stood.
2. **Hold the cameras by their own evidence, in the same graph.** A smooth outline alone cannot place a camera
   (a camera moved 2 m sideways at 200 m shifts the outline almost as one turned 0.6 degrees does), so give each
   what it has: control points and markers (`reprojection`), a thing of known shape on the ground
   (`object_support`: the scale figure; start it at several yaws and keep the solve with the lowest chi-squared
   per row, or it can settle turned round and take the scale with it), the horizon, a surveyed `station`, a
   known eye height, shadows. **The scale figure is traced, not detected:** trace its outline in each photo's
   trace record like any part (its own `owner`), snap it, and give the snapped pixels to
   `parts.observed_support` for the `object_support` factor's `reach`. Write no finder for it (dark flat blobs
   work on one figure in one renderer). **The horizon** comes from `python -m tools.survey horizon --image P
   --out DIR` (`tools/survey/horizon.py`: where the ground begins at the picture's left and right margins);
   `horizon.add(graph, found, camera=..., K=..., photo=..., ground=...)` puts it in as an offset and a tilt with
   their calibrated bias and sigma. Say which ground the photo shows: `endless` (the line is the horizon) or
   `ends` (the ground stops short of it: the L1 and L3 scenes, about 28 px below; there the tilt holds, the
   offset is loose). Edge points of several parts go to their part with `parts.assign_points` (nearest predicted
   edge within 26 px for snapped points, 40 px for a drawn line; a stretch's `owner` overrides it; beyond the
   gate a point is unused, with its distance), never with a branch per photo. The shape is only as good as the cameras: true cameras gave a median 0.18 m on the
   test scene, cameras 0.3 degrees and 1.5 m off left it at 1 m.
3. **First fit, from blobs** (`part_support`): for each photo, the pixels of each part's blob (a mask, a rough
   contour) and how far they reach in 16 directions. It needs no outline and pulls from far away. Solve with
   `marquardt=True`.
4. **Check which blob is which part** on every photo: `parts.assign` scores every ordering with the photo's
   camera fitted again. Take a best that stands clear of the second; where they are close, the mask is poor or
   the view is ambiguous: fix it or ask. No solve recovers from a wrong assignment.
5. **Trace the outlines** for the fine fit ([`tools.survey trace`](trace.md); a person's drawings through
   `tools.survey person`), each stretch with its owner and kind. Each stretch enters as one line
   (`parts.add_snapped`): the source that measured it, that source's sigma, one row per correlation length and an
   offset the whole line shares, so a long line does not count as many independent points. Solve again.
6. **Read the solution before you believe it**: chi-squared per row of each family (far from 1: a wrong sigma or
   a wrong model, and it says which), the rows outside their gate, `notDetermined` (a buried end no photo holds:
   say it is unknown, keep the regulariser that tames it out of the evidence), and the cameras' own residuals.
   The solver's "no step lowers the error" at an outline's kink is the minimum, not a failure.
7. **Build**: `parts.lite_step_mesh(values)` is a part's Lite-STEP `Mesh`, one named element each.
8. **Present and look** (the duck run): each photo with the model's own outline (`outline([...])`, Datum draws
   it), the traced edges in 3D coloured by their residual, and `residual_figure` with leaders to the worst places.
   Then the whole graph, every kind of evidence at once: `tools.factorgraph.review.contributions(solution)` lists
   each factor type's count, its share of the chi-squared, its chi-squared per degree of freedom and the rows outside
   the gate (`review.review(...)` draws it as `slides/contributions.png` and a deck frame). A type far above 1 per
   degree of freedom says its sigma or its model is wrong; a type with a large share and few factors says it alone
   decides the fit. Change one thing, solve, present again; say in your reply what the slide showed and what you changed.
