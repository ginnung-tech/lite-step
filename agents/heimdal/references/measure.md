Choose the observable first. Use [trace](trace.md) for outlines, [curves](curves.md) for curved surfaces, [tubes and shells](tubes.md) for a buried or folding body, [shape and depth](shape.md) for compiled geometry and [solve](solve.md) for camera alternatives.

## Measuring

**What each frame shows: `*.elements.json`.** Every frame the tools measure through (a `shape`, a `depth`) gets a
list next to its report: `shape/{source}-v{camera}.elements.json`, `depth/{source}-v{camera}.elements.json`. It lists the model's
elements seen in that frame, closest first: `name`, `globalId`, `ifcClass`, `label` (the name the findings
use), `depthM` (nearest pixel: from the eye, or for a drawing from the plane through the origin), `visibleShare`
(of the picture) and `screenBox` [x0, y0, x1, y1] in the picture's pixels; `elementsTotal` and
`elementsTruncated` (the first 100 are kept). Read it before you name an element: what a finding's element
looks like from that camera, what stands in front of it, and whether something the picture shows has no
element at all (it is in the picture and not in the list: missing, or hidden behind what is listed first).
Hidden elements are not listed; a frame shows only what it sees.

**How a shape is measured depends on its outline** (after the L4 factor test, 2026-12-12).

- **Right angles and a simple outline** (a box, a slab, a flag on a pole): its corners are enough. Name the corners
  in each photo's trace (a `corner` feature: the model's corner name, a rough place, the two stretches that meet
  there) and let the corner tool measure them: `python -m tools.survey corners --image P --trace T --out DIR`
  crosses the two fitted edge lines (`tools/survey/corners.py`, about 0.2 px on the L1 renders) and gives the
  photo's corners one joint covariance (corners that share an edge share its error). It refuses a corner whose
  edges are nearly parallel or too short, and says why; a refused corner enters as your typed point, with your
  sigma. The graph for this case is `tools/factorgraph/observed.py` (`corners.as_group` writes a photo's corners
  as one `groups` entry; a refused corner is an ordinary `observations` entry); fit the shape to the corners
  there.
- **Curved or freeform** (a sphere, a dome, a vault, a tube, a body that dives into the ground and out again):
  points are not enough. An outline point is not a place on the body: each camera sees a different rim, so a 3D
  "point" lifted from an outline means nothing in another photo, and points you place on your own fitted curve
  measure nothing (L4: an agent's marks on its fitted circle all read about 1 px while the model sat 10 to 15 px
  inside the photo's ball). Fit a shape of few numbers to the outlines themselves, in the picture.
  A curved part (`tools/survey/parts.py`, `arc_part`) meets each photo three ways, every one through its own
  balls, so they work on a tube, a dome or a hill alike: its limb (a `sky`, `ground` or `body` stretch: an
  `outline_line`), where it meets the ground (a `contact` stretch: a `ground_line`, read on z = 0) and the edge of
  the shadow it casts on the ground (a `cast` stretch, survey-trace 2.1: a `shadow_line`, on the heading, clock
  and place nodes, so the shadow gives north). `parts.add_line` picks the factor from the stretch's kind. A sphere
  is the one-ball case: `parts.sphere(centre, radius)` and `parts.add_one_ball(graph, part)`; there is no sphere
  type. A seed: `parts.cone_from_points(K, limb pixels)` per photo, then `parts.ball_seed(cones, cameras)`.
  Outlines hold a camera's distance and height round a body that looks the same from every side, never where round
  it the camera stands (L3's cameras slid 0.76 degrees). Its texture does: `tools/survey/ties.py` matches
  neighbouring photos (`ties.match`, with the part's mask), screens the matches with the outline fit's cameras
  (`ties.screen`: what is over 10 px off is another spot) and adds one `surface_tie` per pair (`ties.add_ties`).
  On L3's truth set ties fit to 0.78 px per axis: 0.8 px is a sigma with that reason.
