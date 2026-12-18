# The factor graph and the factor test harness

Two halves, kept apart:

- **The factor graph** ([`tools/factorgraph/`](../factorgraph/)) is the computed graph over evidence. Nodes are unknowns (camera
  poses, points), factors are evidence (a corner seen in a photo, a printed marker size, a surveyed point).
  `lm.py` solves it, as GTSAM would. A solve gives each factor a whitened residual and a chi-squared verdict, and each node a marginal
  covariance. Every solve is a version: a hash of the evidence set and the settings. A **run** means "model this scene
  using the factor graph approach": evidence in, solved graph out. The factor graph never sees the true scene.
- **The factor test harness** (this folder) checks the factor graph against scenes whose truth is known. For each **test
  scene** `L<x>` it builds the scene in Datum, plans where photos are taken, renders them and adds noise. It hands the
  factor graph an evidence file, then measures the resulting graph against the original model. Only the harness knows
  the truth.

Built so far: test scene **L0** (a marker board on a ground plane), captures C1 and C2, evidence mixes E1, **E2** (plus an RTK fix of each camera centre, the scene's `gnss`: the
fixes alone give the project frame, scored absolute), **E4** (plus a sketch of the board's outline: four sides and two
diagonals as `length` factors, the scene's `sketch`), **E3** (plus one static scan of the marker corners, read by
intensity in the scanner's frame: `scan_point` factors on a `scan_pose`, 5 mm, 15 mm at T4) and E5,
noise tiers T0, T1 and **T2** (T1 on a picture remapped through a known Brown-Conrady lens, the scene's `t2`; the
evidence carries the lens, and the front-end undistorts the picture before detecting), **T3** (T2 with each photo's exposure off by `t3.evSigma` stops in linear light; a stop over clips
the light surround and moves a corner about 0.17 px, over twice the front-end's 0.07 px) and **T4**'s sensors (a phone's
GNSS fix with one bias per seed shared by every photo, a hand-drawn sketch 5-15 % off with two dimensions missing; its
pictures are T3's). **L1** (a building of two blocks) is rendered and handed over, but not yet run or scored: the factor
graph's front-end detects markers only. L2 to L6, video, IMU, point-to-plane scan factors are not built yet; T3's motion blur and rolling shutter are
deferred with the video captures. A render is cached under the scene keys the pictures depend on (`scene.AFTER_RENDER` lists those that are not).

## Setting up

You need Python 3.11 or later with the packages below, plus Ginnung Datum (below).

**Python.** Everything installs with pip, on Windows, macOS and Linux:

```bash
python -m venv .venv                     # then turn it on (README, "Start")
python -m pip install -e ".[factorgraph]"
```

That installs Lite-STEP too, which the review uses to compile the test scene's model
(`tools/factorgraph/requirements.txt` is the same list, for `pip install -r`). The
factor graph is solved by [`tools/factorgraph/lm.py`](../factorgraph/lm.py) (Levenberg-Marquardt in NumPy and
SciPy). The main flow always solves with `lm.py`, on every platform. GTSAM stays in the repository for specialised
workflows and the tests (`tools/factorgraph/gtsam_reference.py`, `pip install -e ".[gtsam]"`; no Windows wheel):
the test `AgainstGtsam` holds `lm.py` to GTSAM on the same graphs where GTSAM is installed (CI, Linux) and skips
elsewhere.

**Datum.** The photos are rendered by Ginnung Datum, the engine that shows the model, its evidence and its
presentations, so a test photo and a slide come from the same camera. `lite-step datum setup` chooses this
computer's Datum (a local Datum source for now; the app comes with Datum's releases). The harness sends each job
to that Datum on its control port (8765), with `stage.render`, and starts it the way `lite-step datum open` does when
none runs (never with `LITE_STEP_DATUM_REQUIRE_RUNNING=1`, and never on a port a running Datum holds: see
[`tools/README.md`](../README.md#3f-ginnung-datum-toolsdatum)).

Run every command from the repository root, by path: `python tools/factortest/cli.py ...`.

## Commands

```bash
python tools/factortest/cli.py render --level L0          # render every set (cached) and run the projection check
python tools/factortest/cli.py run --level L0 --capture C1 --evidence E5 --noise T0 --seeds 0
python tools/factortest/cli.py suite --level L0           # every combination; compares with baselines/L0.json
python tools/factortest/cli.py suite --level L0 --write-baseline   # only after a change you have reviewed
python tools/factortest/cli.py review <run folder>        # the rubber-ducky review of one run (below)
python tools/factorgraph/cli.py model <evidence.json>     # the factor graph alone, on any evidence file
```

`--capture`, `--evidence`, `--noise` and `--seeds` narrow a command (`--seeds 0-9` or `--seeds 0,3`). Without
them the test scene's own lists apply ([`scenes/L0.json`](scenes/L0.json)).

In L0, `run.json` includes `cornerDiagnostics`. Compare the actual enabled detections against projections
from the true cameras and printed board after the blind solve. `rmsPerAxisOverSigma` should be near one for
correctly specified independent white pixel noise. Inspect `meanOffsetPx` and `withinMarkerRmsPx` together
for each photo and marker. A large shared shift can survive fitting even when the remaining scatter is small.
These are pre-fit measurement errors, separate from the renderer check, fitted residuals and joint NEES.
Unknown correspondences are listed. No truth enters the solver and these values never rescale covariance.

For E2 also inspect `fixDiagnostics`. It reports mean offset and population standard deviation of all
camera fixes from the true centres along project x, y and z, in metres. The mean includes finite sample
noise. T4 deliberately draws one common bias per seed. It can displace an entire reconstruction even
with ideal corners, and its effect cannot be recovered from within-run scatter alone.

For absolute point sets with joint covariance, `metrics.rigidDiagnostics` fits the truth to the estimated
points using one rigid transform. It reports rotation angle, centroid displacement, RMS distance after
alignment and the aligned quadratic form divided by the coordinate count. The latter uses the original
covariance in its own frame. It has **no chi-square verdict** because the same data supplied the fitted
transform. Use it to distinguish sensitivity to a finite change of frame from internal shape error. Scale
is never fitted. The absolute joint NEES and its pass criteria remain unchanged.

To isolate the detector, run `python -m lite_step.tests.test_l0_corner_diagnostics` with pytest installed.
It substitutes independent 0.07 px noise on projected corners for detection in ten C1 seeds. It prints
unconverged seeds and includes them in the summary. On 0042e8c with these diagnostics, joint NEES per
degree of freedom was 0.959 for E5 and 0.983 for E2 with RTK. E2 with phone fixes gave 2969.25, and
2968.88 when only the common bias was zeroed. Median point error fell from 6.69 m to 0.78 m. Seed 8
did not converge in either phone condition. Even converged seed 3 showed a 37 degree frame error with
0.38 mm RMS after rigid alignment. Inspect weak absolute orientation separately from corner calibration.
These synthetic controls do not establish the cause of the rendered E5 failures.

Each command writes into `runs/<level>-<time>/`: one folder per run (`evidence.json`, `solution.json`, `run.json`)
and, for a suite, `summary.json` and `summary.md`. `run.json` records the run id, the code version (commit, and
whether `tools/` had uncommitted changes), the render set, the evidence hash, the solve version and every metric.
`runs/` and `.cache/` are not committed.

## Rendering and the cache

Renders are cached in `.cache/renders/`. A render set's key is the scene spec, the harness's rendering code
(`render.py`, `scene.py`, `capture.py`, `../factorgraph/se3.py`, `../factorgraph/sun.py`), Datum's renderer of the
stage (`engine/control/stage_render.gd` in the Datum source) and its Godot build (name and size). Change any of
these and the photos are rendered again. Everything else, the factor graph included, runs on the cached renders.

The projection check is cached beside its render set, keyed by `projection.py`, `scene.py`,
`../factorgraph/frontend.py` and `../factorgraph/se3.py`: a front-end change runs the check again (it is quick; the
photos are not rendered again). The check needs at least 48 measured corners per set, not per photo: a C2 photo seen
from far away can have none and the set still passes.

## A run

A run is one combination of **test scene**, **capture**, **evidence mix**, **noise tier** and **seed**:

| Axis | Built | Meaning |
|---|---|---|
| Test scene | L0 | A 2 x 1 m board with nine ArUco markers (DICT_4X4_50, 0.25 m), flat on a textured ground: a 4 x 3 grid with markers 2, 7 and 9 left out and marker 10 moved one gap, so no flip or turn of the board looks the same |
| Capture | C1, C2 | C1: 16 photos all round, 2 to 4 m away. C2: 6 photos from anywhere, 2.5 to 5 m away. Eye height 1.5 to 1.8 m |
| Evidence | E1–E5 | E1 gives photos, K and the printed marker size. Add GNSS fixes in E2, a scan in E3, sketch dimensions in E4 or surveyed control points with a held-out checkpoint in E5 |
| Noise | T0–T4 | Clean, noisy JPEG, calibrated lens, variable exposure, then degraded sensor evidence including a shared GNSS bias |
| Seed | 0 to 9 | The capture plan, the real print's scale, the noise draw, the survey noise and which control point is held out |

The evidence file is what a person on site would hand over: photos with their K, the marker print spec and the
control points. **The harness applies every noise its evidence states.** The marker size is "0.25 m ± 0.5 mm,
measured once on the print". So for each seed the board is printed at a scale drawn to match, and the truth's
markers are `0.25 m x printScale` (`cameras.json` records it). The control points carry the survey noise they
state. Its shape is described in [`tools/factorgraph/model.py`](../factorgraph/model.py). The factor graph:

1. detects the markers;
2. initializes every camera and corner in one frame;
3. adds a reprojection factor per corner and photo, a size factor per marker side, and either the control points
   (E5: an absolute solve in the project frame) or a prior on the first photo (E1: a local frame, scaled by the
   printed size). The size factors all share one measurement of the print, so its sigma is spread over them
   (`sizeFactorSigma` in the run's settings): counted per side, the one measurement would be counted 36 times;
4. solves the graph (`lm.py`).

### The resulting model

A run ends in a model of what it found: one plate per marker, a rigid square of the printed size fitted to the
marker's four solved corners ([`tools/factorgraph/plates.py`](../factorgraph/plates.py)). It is written as a
Lite-STEP script and compiled to IFC (`model/model.py`, `model/output.ifc` in the run's folder, `resultingModel` in
`run.json`). The harness compares the plates' corners with the truth (`plateCornerError*`), and the review lays the
photos over it.

## L1: a building of two blocks

A long low block, the hall (8 x 4 m, 4 m high), and an upright one against its end, the tower (4 x 4 m, 8 m
high), set 2 m to one side so no view of the building looks like another: as a church's nave and tower
([`scenes/L1.json`](scenes/L1.json), variant `church`). Every wall and roof has its own pattern (grey shapes drawn
from a seed, a dark border); where the tower stands against the hall's end, that wall keeps only the part in the
open (`spans`). The truth is the blocks' corners, `hallc0`..`towerc7` (corner k: x, y, z from bits 0, 1, 2, low
or high). Capture C1 is 8 photos all round from 16 to 24 m (at most 10 photos of evidence, spread wide in
azimuth); C2 is 6 from anywhere.

```bash
python tools/factortest/cli.py render --level L1 --capture C1 --seeds 4
python tools/factortest/cli.py handoff --level L1 --capture C1 --seed next --out <new folder>
```

`render` runs the projection check's conventions part (L1 has no markers for the rendered part) and checks every
corner is inside every photo. `handoff` writes what a person would hand over, E1: `photos/photo-01.png`... with
their K, the scene's own short words (`handoff.about`), one tape measurement (drawn with its sigma per seed), the
figure's drawing when the scene has a figure, and the place and time (below), in `evidence.json`. No poses and no
truth. L1 has no figure: its one scale is the tape, so the process meets a scale given another way, and a weak one.

**The truth is kept by the handoff itself.** It copies the render set's truth to
`infrastructure/factortest-truth/<level>[-<variant>]-<capture>-s<seed>/` beside this repository (`--truth-root` to
give another): `renders/`, `cameras.json`, `cameras.godot.json`, `scene.json`, `job.json` and the meshes, and adds
the set's row to that folder's `README.md`. A kept set is never overwritten. Commit it in `infrastructure`. The set's
`noise.json` names the tier its photos were handed over at (`--noise`); an agent run (`agent/run.py prepare`)
gives its agent the same tier on the clean renders, made outside the blind copy.

**Seeds.** 0 to 2 are for calibrating the measuring tools (`scene.CALIBRATION_SEEDS`). A blind handoff takes 3 and
up, and never one that a kept truth set of the scene has used: `--seed next` picks the lowest free one, so
successive runs see different photos (a skill change cannot otherwise be told from fitting one seed). A
calibration seed is handed over only with `--calibration`.

## The figure "1" and the sun: scale and north

Any scene may stand a figure "1" beside its subject (`scaleFigure`: `at`, `height`, `sigma`): a stem 0.2 m square,
a foot 0.6 x 0.3 x 0.12 m and a flag at the top toward -X, one dark grey with no pattern
([`scene.py`](scene.py) `figure_boxes`). Its corners are in the truth (`onestemc0`..`oneflagc7`), and the handoff
gives its drawing (`figure`: each block's corners in its own frame, with the maker's tolerance). It is the scale a
person can read off a photo: in the graph, any two of its corners are a `length` factor.

**The noise the evidence states is applied** (`scene.stated_noise`, drawn from the seed). The figure is built to its
drawing within the tolerance the handoff states (`scaleFigure.sigma`: 2 mm for L3, 10 mm for L4 and L5): each block's
far corner is off by a size error per axis. The photos' clock is off the stated time by a draw of the clock's
stated sigma (`handoff.clockSigmaS`, 60 s): the sun is rendered at the true time, and the handoff states the time as
before. Both go in the truth (`scene.json`: `statedNoise`, and `figure`, the figure as built), so the priors the
evidence states can be tested.

A scene whose `sun` has a `time` (ISO 8601 with its UTC offset) is lit by the sun of `geo` at that time
([`../factorgraph/sun.py`](../factorgraph/sun.py): the Almanac's low-precision formula, about 0.01 deg, no
refraction). The project's +Y is at compass bearing `geo.headingDeg`. The handoff gives the place (`where`, with
`sigmaDeg`) and the time (`when`, with `sigmaS`), never the heading: the agent finds north from the shadows. In the
graph the place and the time are nodes with priors (`geo`, `clock`), the heading is a node, and each shadow is a
`sun_shadow` factor tying the point that casts it and the point it falls on to the sun's direction. The sun gives
north and the vertical; it gives no scale (a shadow's length is in proportion to what casts it). A wrong clock or
place shows as a residual, never as a silent turn of the model. A spec without a time (L0) keeps its `pitch` and
`yaw`.

The rendered shadow must fall where that sun puts it, or an agent that reads the shadows perfectly solves for the
wrong clock. `python tools/factortest/cli.py shadow-check --level L3 --variant textured` renders the set a second
time with the shadow off (their ratio is the rendered shadow, whatever the texture) and compares it with the
sphere's shadow in closed form: it reports where the rendered edge sits against the true one (`edgeOffsetM`) and
the clock offset from the true time that fits the rendered shadow best (`bestClockS`, at most 20 s to pass; the
true time is the stated one plus `appliedClockOffsetS`, the clock noise the render applied). With Godot's defaults
the edge sat 2 cm in (89 s). Datum's `stage.render` uses one orthogonal shadow map (16384, over `shadowMaxDistance`,
60 m), a hard filter and no normal bias (it moves the lookup along the receiver's normal: 0.6 still put the edge
5 mm in). Acne needs no bias either: the ground casts no shadow and every other mesh casts from its back faces only,
through a shadow-only twin with its front faces culled (L3: the edge within 1 mm, 6 s, 0.998 of ground pixels
agreeing; L0's projection check unchanged).

### A graph from named points: `tools/factorgraph/observed.py`

`model.py` builds its graph from printed markers. For anything else, write the points you found as
`observations.json` (photos with K, initial points in the frame you chose, pixel observations with their sigma,
`lengths` such as the tape or two corners of the figure, `where`, `when`, and `shadows`: a point and where its
shadow falls) and `observed.model(path)` solves it: SQPnP places each photo with four or more points, the first
placed photo fixes the frame, lengths give the scale, and with a place, a time and a shadow the heading comes out
with its sigma (on L1's geometry one tower-corner shadow gives north to about 0.4 deg). The module's docstring has
the file's shape.

### Evidence of your own: registering a node or a factor

The graph's types are open. A tool that brings a new kind of evidence (an outline, a map corner, a surveyed
station) registers it, and its facts are then stored, hashed, solved, gated and reported like the built-in ones.
Never patch the type lists, and never solve beside the graph with one large vector: the per-fact residual, the
99% gate, the source and the evidence hash are then lost.

```python
from tools.factorgraph import graph as G

G.register_node_type("offset_px", 1)                       # a vector node; point=True for a place (3 numbers)
G.register_factor_type("line_samples", build, dim, groups=groups)
```

- `build(factor)` returns `fn(values, with_jac) -> (error, [Jacobian per node] or None)`, unwhitened, the nodes
  in the factor's order. A camera pose is `(R, t)`, perturbed as `R Exp(w), t + R v`.
- `dim` is the number of rows, or `dim(factor)`.
- **A block factor** holds many rows (the samples of one contour in one photo). `groups(factor)` names each
  row's group. Each group has its own Huber weight and its own 99% gate, so one bad sample is flagged alone and
  the rest stand. Rows that share their error (neighbours along one snapped edge) belong in one group, or are
  thinned to one per correlation length before they enter.
- **A sigma** is one number or one per row. It is fixed before the solve, from a stated source (a calibration
  against a known truth, a data sheet). It is part of the evidence hash. Never change it between solves to make
  a fit look consistent: read the family's `chi2PerRow` and the solve's `varianceFactor` instead (near 1 when
  the sigmas are honest and the model fits).
- **Every factor has a `kind`:**
  - `measurement` and `prior` are evidence.
  - `gauge` fixes the frame.
  - `regulariser` is the modeller's preference (smoothness, spacing). It steers the solve and is never counted
    as evidence: the covariance comes from the evidence alone, and a node that only a regulariser holds is
    listed in `settings.notDetermined` and gets no covariance.
  - `uncalibrated` is a measurement whose sigma is assumed, because no calibration exists for its type. It is
    solved and gated like a measurement, and marked in every output.
- `derived_from` names what a factor was made from (a trace, a detection, a file), and `frame` the frame of its
  measurement when that is not the project's.
- **A surveyed camera station** is built in: `Factor(id, "station", [camera], [x, y, z], sigma, source)`, the
  camera's centre minus the fix (project frame, metres; sigma one number or one per axis). Keep one station out
  of the solve as a check point.

### Photos from many days and places: `tools/factorgraph/place.py`

The `heading`, `clock` and `geo` nodes above hold one place and one day. A survey of a landmark is made of photos
taken years apart from all over a city, so `import tools.factorgraph.place` registers each photo's own:

- **`sun`** node (azimuth, elevation, degrees): the sun when that photo was taken.
- **`sun_direction`** `[heading, sun, caster, shadow]`: a shadow in that photo measures its sun (3 rows, radians).
- **`sun_ephemeris`** `[sun, geo, clock]`, `{"when": ISO time with offset}`: the almanac's sun at the photo's
  stated time plus its own `clock` node. Give each photo its own clock with a `clock_prior` as wide as the camera's
  clock is unsure: a camera left on another time zone or on standard time in summer shows as a whole hour.
- **`camera_geo`** `[camera, heading, geo]`, `{"lat", "lon", "h"}`: a camera's place stated on the earth (GPS, a
  map pin, a named viewpoint; `h` in metres above the project's z = 0), through WGS84. A sigma per row lets an
  unknown height go wide. Pins on photo pages are often the object's place, not the camera's: use `kernel="huber"`.
  The pins fix north (the `heading`) only against something that holds the object in the frame: the model.

`place.photo_geo(solution, camera)` gives each camera's latitude, longitude and height with a 3x3 covariance (east,
north, up metres) from the joint covariance (`Solution.joint`) of the camera, the heading and the origin.
`place.photo_sun(solution, node)` gives a photo's sun with its covariance.

## L3: a sphere sunk in the ground

A sphere of radius 3 m with 30 to 70% of its height above ground, the fraction drawn per seed
([`scenes/L3.json`](scenes/L3.json); variants `textured` and `uniform`), a figure "1" beside it and a low morning
sun. Its picture is wrapped equirectangular (2048 x 1024, no border); the mesh has 256 segments, so its outline is
within 0.2 mm of the true sphere. The truth (`scene.json` `sphere`) is its centre, radius and visible fraction; the
projection check uses its top and eight points where it meets the ground (`balltop`, `ballg0`..`ballg7`). There
are no corners: the outline, the ground line and the texture are the evidence.

```bash
python tools/factortest/cli.py render --level L3 --variant textured --capture C1 --seeds 0
python tools/factortest/cli.py handoff --level L3 --variant uniform --capture C1 --seed next --out <new folder>
```

## L4: two sunk spheres, one a 157 m dome

Two spheres that run into each other ([`scenes/L4.json`](scenes/L4.json), `spheres`; variants `textured` and
`uniform`): a dome of radius 78.5 m (157 m across, the size of the largest spherical venue) and a ball of radius
30 m, placed so their ground circles overlap at any drawn fraction. Each has 30 to 70% of its height above ground,
drawn per seed (the first sphere draws as L3's did). The figure "1" is 8 m tall (`scaleFigure.scale`: every size
times 8), so it still reads at 300 m. Photos are 280 to 420 m out. C1's ten are seven from eye height and three
from 60 to 140 m up, spread round the ring (`capture.C1.high`: as from a drone or a roof, looking down onto each
ground circle). From eye height the ground shadows are thin slivers: north comes as much from the shading and from the dome's shadow on the ball. The truth (`scene.json`
`spheres`) is each centre, radius and fraction; the projection check leaves out a sphere's points that lie inside
the other. The spec sets the camera's far plane (`image.far`), the shadow's reach (`sun.shadowMaxDistance`) and
the shadow check's band (`shadowCheck`: a ground pixel there is metres long). For the drone the ground is 20 km
across, with a faint coarse noise multiplied in (`ground.coarseTiles`: the 5 m tiles average to grey from 300 m
up) and the sky's lower half in the ground's grey (`ground.skyBelow`), so its edge melts into the horizon.

```bash
python tools/factortest/cli.py render --level L4 --variant textured --capture C1 --seeds 0
python tools/factortest/cli.py shadow-check --level L4 --variant textured --seed 4
python tools/factortest/cli.py shadow-check --set <a kept truth set>    # e.g. infrastructure/factortest-truth/L4
```

## L5: a giant tube

One smooth freeform tube ([`scenes/L5.json`](scenes/L5.json), `tube`; [`tube.py`](tube.py)), 210 to 225 m long. It
has no corner, no plane and no fixed point on it: only its outline, its rings and its shadow.

- **The centreline** is a centripetal Catmull-Rom spline through 17 points drawn per seed. It runs along a heading
  and a sideways sine meander, also drawn per seed.
  - The tail starts under the ground.
  - The body rises in 2 or 3 `sin²` humps, and dips just under the ground between them.
  - The head rears up over the last quarter, 25 m high.
- **No folds.** Each hump is no higher than its width allows, so the tube never bends tighter than `minBendRadii`
  (1.3) times its radius. A crest of height A and width W bends with radius W²/(2π²A). The resampled line is then
  smoothed until it holds everywhere. Without this rule a 7 m tube folds through itself at the crests.
- **The radius** runs from 3 m at the tail to 7 m on the body and 5 m at the head, with a band 1.5 m thicker over
  12 m. The head ends in a half sphere.
- **The skin** is grey with a dark ring every 1.5 m and spots between them (`pattern`).
- **The mesh** is a binary glTF in Godot's world, which Datum draws with `stage.render` `meshes` (native-control
  0.47).
- **The truth** (`scene.json` `tube`) is the control points, the centreline every 0.5 m, the radius there, the
  length and the band's place. The projection check uses the head's tip and the top of each hump.
- **Scoring**: as every level, below ([Scoring a result](#scoring-a-result)); with `--ifc` also the model's surface
  against the true skin both ways (the share of the skin within 0.25, 0.5 and 1 m is how much of the tube the model
  covers).

C1's ten photos are 180 to 260 m out, three of them from 80 to 200 m up. The figure "1" is 8 m tall.

```bash
python tools/factortest/cli.py render --level L5 --capture C1 --seeds 4
python tools/factortest/cli.py handoff --level L5 --capture C1 --seed next --out <folder>
python tools/factortest/blind_copy.py <empty folder> --handoff <folder> --level L5   # the copy an outside agent works in
python tools/factortest/cli.py score --truth <render set> --result <copy>/handoff/L5/result.json [--ifc <its model.ifc>]
```

## L6: the L5 tube again, traced and wriggled

The same scene and photos as L5 (seed 3, C1), now through the curved-body flow of the survey tools: trace the
outline on each photo, snap it with the calibrated method, seed a tube from the visual hull, wriggle it until its
outline lies on the snapped edges (`tools/README.md`, *Curved bodies*). What changed from L5, and why:

- **Errors are measured, not chosen.** L5's agent picked a 3.2 px sigma. The snap's sigma and bias per kind are
  calibrated on seeds 0 to 2 ([`calibrate_snap.py`](calibrate_snap.py), against the true outline); seed 3 is
  never used for it.
- **The model's own outline is the measurement.** L5 measured a convex hull per part, which pulled the tail 8 px
  at a junction. The tube's outline is exact (the canal surface's contour, its caps and its ground contact), and
  every traced point is matched to it.
- **A stop rule, not a feeling.** Detail is added only where the outline is worst and kept only when it pays.
- **A person's drawings** (7 of the 10 photos, `photo-NN-outline.png`) go in as traced stretches with
  `"source": "person"`: they guide the snap, and measure where it cannot see.

[`simulate_trace.py`](simulate_trace.py) gives a rough trace of any render set from its true outline (displaced
as a hand would), so the flow is checked end to end without an agent.

```bash
python tools/factortest/calibrate_snap.py <render set seed 0> <seed 1> <seed 2>   # writes tools/survey/snap_calibration.json
python tools/factortest/simulate_trace.py <render set> --out <folder>
```

**How good the cameras must be.** The shape fit is as good as its cameras (they are held; `wriggle`). L5 seed 4,
simulated trace, cameras perturbed as `simulate_trace` does (seed 7), the hull's seed and one solve
(2026-12-16):

| Cameras off by | Seed, skin median | Fit, skin median |
| --- | --- | --- |
| 0 | 0.61 m | 0.19 m |
| 0.2 deg, 1.0 m | 0.96 m | 0.64 m |
| 0.3 deg, 1.5 m | 1.10 m | 0.84 m |

Before `hull.contacts` weighed each contact by how sure its camera puts it on the ground, the seed at 0.2 and 0.3
deg was 79 m and 215 m out. A contact seen from eye height at a grazing angle moved tens of metres and widened the
hull's box to 500 m. Taking each camera's own uncertainty into the residual's sigma brings 0.84 m to 0.74 m. The
camera step's target for this body stays 0.1 deg and 0.5 m.

## Scoring a result

```bash
python tools/factortest/cli.py score --truth <render set> --result <result.json> [--ifc <model.ifc>] [--out <score.json>]
```

Every level's run hands in one shape, `factortest-result` 1.2, or 1.1 / 1.0 from before
(`infrastructure/contracts/factortest-result/`):

- 1.1 adds `sigmas`: every sigma the run used, with a reason for each one the agent set, and a family's `sigmaFrom`.
- 1.2 adds the solve's `status` (`statusWhy` when it stopped), its `hypotheses`, and each camera's `solution`.
  `alignment.add_to_result(result, align(...), names={node: "photo-NN"})` writes them.

The
schema and fixtures are copied in `lite_step/tests/fixtures/factortest-result/`, and a test fails when the copy
drifts). [`score.py`](score.py) checks it first and refuses it, with every reason, when it does not hold: cameras
as a list, `c` for `centre`, a covariance of another order or side, and a family of factors without both
`rowsBefore` and `rowsAfter` (spec C3). Then:

- **Cameras**: `photo-NN` is the NN-th true camera. They are aligned to the true ones by a similarity, and every
  place the run gives is moved by it. Each camera's 6-dof error is whitened by its own covariance.
- **Boxes** (`<block>.corners`, `<block>.size`): corners after the alignment; sizes in the run's own metres (a wrong
  scale shows there and in `alignment.scaleErrorOfTheRun`) and at the shape's own scale (`givenScaledM`), the three
  paired with the true axes one to one.
- **The shape alone** (`shapeFit`): the run's shape fitted to the true one by a similarity found from the shape
  only, no camera in it (boxes: each part one true block, corners one to one; spheres: 3 centres or more; the tube:
  its centreline, end to end). `scale` (truth metres per unit of the run), `rmsM`, `rmsOverSize` (over the true shape's largest
  extent: the same whatever the run's unit), and the cameras' errors after that fit. A right building with wrong
  cameras is still a right building here. For a partial box match each missing or extra box adds eight errors
  of one true scene span to the RMS and maximum. `points` includes `penaltyPoints`. `matchedRmsM` and
  `matchedMaxM` preserve the measured residuals. The penalty is a scoring convention and never enters the
  similarity solve or NEES. Re-score incomplete historical runs before comparing them.
- **The scale** (`scaleVerdict`): what the handoff held (the truth's `spec`: a tape, the figure, or neither), what
  the result's `scale.reference` says, whether they agree (`flag` says how they do not), and the run's unit against
  the metre. A result with reference `none` claims no metres: its unit is a fact, and no scale error is counted
  for it, here or in a suite's summary and ratchet. Use `score --without-tape` for a handoff whose tape was
  removed manually. `agent-suite --without-tape` removes it before writing evidence and brief, records the
  intervention, scores consistently and keeps its comparison history under `runs/agent/without-tape/`.
  The original truth, noise and figure stay intact. The scorer never trusts the agent to declare the intervention.
- **Spheres** (`<sphere>.centre`, `<sphere>.radius`): the centre after the alignment; radius, crown and share above
  the ground in the run's metres, from its z = 0; the distance between every two centres.
- **The tube** (`<tube>.centreline`, `<tube>.radius`): each centreline point across the true line (along it is no
  error) and the radius there.
- **The figure** (`figure.at`), **heading** and **clock** (the true offset is the one the render applied).
- **Sets** (1.2, `sets`): per photo, whether the truth is inside one of its candidates, and how large the set is.
  - A point holds the truth within its covariance (chi-square, 3 dof, 99 %).
  - A path or a region holds it within 3 of its largest observed centre sigmas.
  - The size is the number of candidates and, for a path, its length and focal range.
  - The status is compared with the level's `expectedStatus` when the scene states one.
  - A set holding the truth scores better than a point beside it.
- **Lines kept against the snap** (spec A3): each stretch of the traces beside the result (`traces/`) marked
  `"measure": "line"` is snapped with the fixed method, and the line and the snap are each measured against the
  true outline: `keptLines` counts which was nearer.

Every parameter and camera gets its **error over sigma**, `sqrt(chi2 / dof)`, and `honesty` the RMS over all of
them: near 1 is honest. The solve's own variance factor is not the judge. The contract has no covariance between
two parameters, so a figure made from two (the crown) takes them as independent.

## Metrics and pass criteria

| Metric | How | Criterion |
|---|---|---|
| Projection check | Per render set. **Conventions**: Godot's `unproject_position` against the harness's own projection, with K and the pose. **Rendered**: marker corners measured in the rendered picture (in linear light, from the edges) against the same projection | Every measured corner within 0.5 px, and at least 48 corners measured per set. Fixed |
| Camera position | RMSE. E1: after a Sim3 alignment to the truth. E5: absolute | Baseline, then ratchet |
| Camera rotation | Mean angle, degrees (after the same alignment) | Baseline, then ratchet |
| Point error | Median and 95th percentile over every marker corner | Baseline, then ratchet |
| Checkpoint | E5: the error at the held-out control point | Baseline, then ratchet |
| Completeness | Share of the true corners that were estimated | Baseline, then ratchet |
| Cameras solved | Share of the photos given a solved camera | Baseline, then ratchet |
| Plate corners | The resulting model's plate corners against the true ones: median and 95th percentile | Baseline, then ratchet |
| Inlier share | Share of the reprojection factors inside the 99% gate | Reported |
| NEES | E2 (GNSS) and E5 (control). Missing marginal or joint covariance fails the run. E1, E3 and E4 have a free gauge. Each run's joint NEES uses the points' joint covariance and is one chi-squared draw with 3N degrees of freedom. Pooled over runs and divided by the degrees of freedom | Inside the two-sided 95% chi-squared bounds. The per-point mean (near 3 when honest) is reported |
| Ellipsoid coverage | E5: share of the corners inside their 95% ellipsoid | Within 3 standard errors of 95%, counted over runs |

**Ratchet.** `baselines/L0.json` holds each group's median over seeds (group = capture/evidence/noise). A suite
fails a group whose median is worse than the baseline's by more than 10% (plus a small absolute slack). Write a new
baseline only after a change that made things better, and say so in the commit. Write it from a clean tree
(`run.json` records `dirty`), so the baseline names the commit that made it.

**Uncertainty honesty is the headline.** A solve that is accurate but overconfident fails, and so does one that is
underconfident.

## The iteration loop

1. Run `suite --level L0`. Read `summary.md` and the `FAIL` lines.
2. **Triage each failure to exactly one cause** before changing anything:
   - **Harness**: the projection check fails. Nothing else can be trusted until it passes.
   - **Front-end**: wrong or biased detections. Compare the detected corners with the truth: the harness's
     `projection.py` measures the rendered corners independently of the front-end. Corner refinement works in
     linear light: on the sRGB picture an edge reads biased towards the dark side. A marker id seen in one
     photo only is left out of the graph (`markersSeenOnce` in the run's settings): on noisy photos it is
     usually a false detection in the ground texture.
   - **No covariance**: a `no covariance` failure means a node is unconstrained (the solve's
     `covarianceWhyNot` names it). Find which evidence left it free before touching the solver.
   - **Initialization**: a camera far off while its neighbours are fine; a solve that stops after a few
     iterations with a large error; many factors outside the gate.
   - **Graph or solver**: the wrong factor model or settings.
   - **Noise model**: a sigma that does not match the evidence. Look at NEES and coverage, and at the whitened
     residuals.
3. **Change one thing.** One solver setting, one factor model, one noise model, or the front-end. Rerun the
   suite on the cached renders, so that change is the only difference between the two runs.
4. **Review the run with the rubber-ducky flow** (below), then decide: keep the change, or undo it and try another.
5. A level passes when every metric meets its criterion on every seed, capture, evidence mix and noise tier.
   Passed runs join the regression suite, and every later change reruns the whole suite.
6. Log every iteration: what you changed, why (the triage), the suite folder, and the numbers before and after.

## Review: the rubber-ducky flow

```bash
python tools/factortest/cli.py review tools/factortest/runs/<suite>/<run id>
```

The review presents every piece of evidence and what it contributes to the factor graph:

- **One slide per photo**, looked at through its solved camera. Measured marks stand in 3D: each detected corner
  is lifted onto its pixel's ray at the solved point's depth and circled there, green when inside the 99% gate and
  red when outside. A 3D line runs from that place towards the solved point; it is the residual, drawn 20 times its
  length. The slide's text gives the photo's factors, its share of the graph's chi-squared and its largest
  whitened residual.
  Right of the photo, on the screen, the residuals as a one-sided needle (residuals are distances: 0 to the largest ordinary value, ticks at the median and 75 %, a 99% gate line across it; `review.residual_figure`, which also rings each traced place, so a leader always ends at its ring). It is a figure, so it
  stands on the screen; its four largest residuals are joined by leaders to their corners in 3D. No mark is drawn
  in the photo's pixels.
- **One overview slide**. The picture (`review/slides/overview.png`) is the residual box plot of every photo side by
  side. In the deck the overview frame circles the solved points (at most 150), its text gives their 1-sigma
  uncertainty as a median and a maximum, and each control point is labelled with its whitened residual.

- **One contributions slide** (`review/slides/contributions.png`, `review.contributions`): every kind of evidence in
  the graph (reprojection, scan points, GNSS, sketch dimensions, outlines, priors), each with its factors, its share
  of the chi-squared, its chi-squared per degree of freedom, its worst factor and how many factors sit outside the
  99% gate, as a box per type of each factor's RMS whitened residual. Regularisers are listed in grey and never read
  as agreement. On L0 E3 T3 seed 0 it showed the corners at 3.95 per degree of freedom (125 of 572 outside the
  gate): over-exposure moves corners more than the front-end's stated sigma, while the scan sat at 0.97.

It writes `review/slides/*.png` and `review/review.json`, and `review/deck/`: a project repository (id `P9001`,
committed, as Datum opens a repository only at a commit) that Ginnung Datum plays as a presentation
(`project/presentations/main.json`). The photos are laid over the run's resulting model (the plates); only when that
did not compile, over the test scene's true model ([`scenes/L0_model.py`](scenes/L0_model.py)). The deck needs
`lite_step` importable to compile a model.

Look at the slides as Datum draws them: `python -m lite_step datum slides <run>/review/deck --out <run>/review/datum`
starts a Datum engine of its own over its standard input and output (no port, so it works in a sandbox; never the
Datum on 8765) and captures each slide in it (the model, the photo and the slide's marks), as the person will see
it. `--shared` captures in the Datum window on port 8765 instead. `review/slides/*.png` are the review's own drafts of the same pictures.

**Take one last look at every slide's picture before you accept a run.** Check that:

- the circles sit on the marker corners;
- the residual lines are short and point in no common direction;
- no photo carries a large share of the chi-squared;
- no corner is red.

A pattern is a finding:

- all lines pointing into the markers: a biased front-end;
- one photo with long lines: a bad initialization or a bad photo;
- lines growing towards the image edge: the camera model.

If the graph or the model is not as good as it can be, triage the pattern and iterate. Every figure on a slide is
read from `evidence.json` and `solution.json`, never typed in.

## Agent runs

Small, cheap models (`agent/models.json`; open weights, or `"weights": "closed"` such as a contributor tier: Lite-STEP is MIT, so prompts leak nothing) run the blind levels, each run in a Linux container of its own with a
headless Datum on the GPU, and are scored by `score.py` (spec `infrastructure/specs/agent-evaluation-framework.md`).

```bash
python tools/factortest/cli.py agent-check [--models a,b]          # each model: one tool call and one picture, through pi
python tools/factortest/cli.py agent-suite --level L1 --seeds 4 --models qwen/qwen4-35b-a3b --runs 5 --ref HEAD \
    [--budget 10] [--run-budget 1] [--run-minutes 45] [--image ah-run:latest] [--gl d3d12|llvmpipe]
```

**A run** (`agent/run.py`):

1. A blind copy of the repository at `--ref` (`blind_copy.py`), `handoff/<level>/` built from the seed's kept truth
   set (its renders are the photos; the evidence is written as `cli.py handoff` writes it) and `BRIEF.md`
   (`agent/brief.py`, the blind trials' brief with the container's rules). Only blind seeds (3 and up) with exactly
   one kept truth set are run. The truth itself stays on this side.
2. A Docker network of the run's own, `--internal`: no route out. On it the run's **gate** (`agent/gate.py`), the one
   container also on Docker's bridge. The gate holds the OpenRouter key (from this shell's `OPENROUTER_API_KEY`,
   handed to WSL by name through `WSLENV` and to the gate's container only), forwards to `openrouter.ai` only and only
   the paths in `agent/netpolicy.json`, refuses another model than the run's, and refuses (402) any request that could
   take the run past its dollars (the request's body as prompt tokens, at most the model's context, plus its answer
  at `max_tokens`); then it writes `gate/stop.json`. It logs every answer's tokens and cost
   (`gate/ledger.jsonl`) and every refusal (`gate/refused.jsonl`). It also tells the agent the run's clock: each
   chat request gets a last user line, `[run clock] N of 45 minutes used, M left.`; from half time it adds to write
   `handoff/<L>/result.json` if it is not there yet, and in the last 10 minutes to stop exploring and write it now.
   The agent has no other sense of time: the first L1 smoke (5 runs, qwen4-35b-a3b, no clock) met the 45-minute wall
   every time still refining its own line detector, with a solve but no `result.json`. The note is not kept in
   pi's session; the ledger line records it (`clockNote`).
3. The agent's container: read-only, the blind copy at `/work` its only host folder that can be written (home and
   `/tmp` are tmpfs), two CPUs, 8 GB, WSL's GPU (`/dev/dxg`). `agent/image/entry.sh` starts a virtual display,
   records what the network lets through (`network` in `run.json`: direct connections to openrouter.ai, example.com
   and 1.1.1.1 must be refused, a path off the allowlist answered 403 by the gate) and that Datum draws
   (`datumCheck`: a small `stage.render`, its GL renderer and seconds), then runs pi 1.3.0 (Gróa's harness and
   version) with the model over the gate. pi's key is a dummy.
4. The run stops when pi ends, when the gate has written `stop.json` (`budget`), or at `--run-minutes` (`wall clock`).
   A run whose model never answered (no 200 in the gate's ledger; `modelCalls` in `run.json` counts them by status)
   is `model unavailable`, not `finished`: pi ends cleanly when every call fails.
   Two heavy slots (`worktrees/heavy-slot.sh`) are held for the run's life.
5. Kept in `runs/agent/<suite>/<run>/`: `work/` (the blind copy with `handoff/<level>/result.json`, the IFC, the deck,
   `WRITEUP.md` and pi's session), `transcript.jsonl` (pi's events), `gate/`, `score.json`, and `run.json`: the stop
   reason, wall time, tokens, cost (OpenRouter's `/api/v1/generation` figure for each answer when it has them all,
   else the gate's ledger), tool calls, which workflow files the run left, and the score's headline (error over
   sigma, RMS of all, of the shape and of the cameras; camera errors; corner error; scale), and `timings`: where the
   wall went, in seconds: start-up (network probe and Datum check, to pi's start), model wait (the sum of the gate's
   request latencies), tools (the sum of tool executions; those whose command names datum apart), the rest, and
   when `result.json` was first seen. pi's events carry no times, so the harness stamps each line as it arrives
   (`timeline.jsonl`). `cli.py agent-timings <suite>` recomputes them into `run.json` and the summary; for a run
   from before the timeline only the wall, model wait and an estimated start-up are known (`approx`).

**A suite** (`agent/suite.py`, `agent/plan.py`): `manifest.json` first (every run, its caps and its truth set), then
the runs in order, **at most two containers at a time**. The suite's dollars are at most **10 USD**: a run starts only
when what was spent, plus the whole budget of each run still going, plus its own budget stays within `--budget`, and
the gate stops each run at its own budget, so a suite cannot pass its cap. Then `summary.json` and `summary.md`: each
run's row and, per model, the median and spread of each metric.

**The baselines** (`agent/compare.py`), in the same summary:

- **The oracle floor**: for a tube level, `simulate_trace.run(oracle=True)` on the seed's truth set: the true outline
  traced roughly and snapped for real, the true cameras, the fit started from the true tube with each part's true
  span. Its surface errors (model to truth, truth to model, medians) are what these pixels allow when the model is
  known; each run's are divided by them (`...OverOracle`, 1 is the floor). Cached per level, seed and harness commit in
  `runs/oracle/`. A level with no oracle yet says so in `oracle` (`built: false`); none is made up.
- **The ratchet**: per model and seed, the earlier suite of the level with the lowest median camera position error;
  this suite is compared with it, paired per seed. A metric that comes out `worse` is listed in `ratchet.<model>.failed`.
- **`--compare <suite>`** (a suite's name under `runs/`): every metric against that suite, paired per seed: the mean over shared seeds of the
  difference of the runs' medians, with a 95 % bootstrap interval (runs resampled within each seed, seeds resampled when
  there are several), named `better`, `worse` or `unresolved`. Every metric is read lower-better: an error as it is, a
  scale error by its size, error over sigma by its distance from 1 in log terms.

**The image** (`agent/image/`): Ubuntu 24.04, Lite-STEP's and the factor graph's requirements in `/opt/venv`, node 24
and pi 1.3.0, Xvfb and Mesa, and Datum. Datum is the "Datum Linux" export of the Datum source (MIT binaries) at the
commit Lite-STEP is pinned to; Lite-STEP drives it as a source (`~/.ginnung/datum.json` in the container), through
`/opt/datum/bin/godot`, which drops `--path` and runs the exported build on the display with the Compatibility
renderer: on the GPU through Mesa's d3d12 driver (`DATUM_GL=d3d12`), else llvmpipe. `GALLIUM_DRIVER` is set for the
engine only: Xvfb hangs when it sees d3d12. Datum's Python tools (the client, the bundler, the project builder) are
compiled to bytecode in a build stage (`image/shim.py`), so the image holds no Datum source file; the three files
Lite-STEP reads as text get shims that load the compiled module. No secret is in the image. Rebuild it (WSL or Linux
with Docker; never in CI, never pushed):

```bash
tools/factortest/agent/image/build.sh --datum <Datum source clone> --commit <the Datum commit> \
    --godot <Godot_v4.7.2-stable_linux.x86_64> --templates <Godot_v4.7.2-stable_export_templates.tpz> --tag ah-run:latest
```

The build stamps the image with `harness.digest` (`agent/harness_digest.py`: the gate, the entry script, the result
check and the rest of what goes in the image). `agent-suite` and `agent-check` refuse an image whose digest is not
this checkout's: on 2026-12-18 a no-tape L1 ran on a two-day-old image whose result check did not yet take "no
scale", and the agent wrote a made-up scale as a figure to pass it. A change to any of those files means a rebuild.

A model may run at a reasoning level: `"reasoningEffort": "medium"` in `models.json` (OpenRouter's `reasoning.effort`:
minimal, low, medium or high). The gate sets it on every chat request of the run, as it sets the model; pi declares
no reasoning model, so nothing of pi's own decides it. Without it the provider's default applies.

From Windows, the harness runs Docker through `wsl.exe -d Ubuntu` (`AH_WSL_DISTRO`) and maps `C:\` to `/mnt/c`.

## Files

| File | What |
|---|---|
| `scenes/L0.json`, `scenes/L0_model.py` | Test scene L0: its spec (board, ground, sun, captures, control points, noise) and its original model |
| `scene.py` | The board picture, the true marker corners, the control points |
| `capture.py` | Where the photos are taken from, and K (corner convention: the top-left pixel's centre is (0.5, 0.5)) |
| `render.py` | Writes the job and has Datum draw it (`stage.render`: the scene built, every photo rendered, Datum's own camera transforms and `unproject_position` reported). Writes `cameras.json` (K, `T_project_cam` in OpenCV's camera frame) and `scene.json` (`T_project_godot`) |
| `projection.py` | The projection check |
| `noise.py` | Noise tiers |
| `evaluate.py` | The metrics of one run, and the pooled NEES |
| `run.py`, `cli.py` | Runs, suites, the ratchet |
| `scenes/L5.json`, `tube.py` | Test scene L5: the tube's spline, radius, skin, mesh (glb) and truth |
| `score.py` | A run's result (`factortest-result` 1.0, 1.1 or 1.2) against the truth, any level: error over sigma per parameter and camera; for 1.2, whether each camera's set holds the truth |
| `calibrate_snap.py` | The snap method's sigma and bias per kind of edge, from render sets whose true outline is known |
| `simulate_trace.py` | A rough trace of a render set from its true outline: the L6 flow end to end without an agent |
| `blind_copy.py` | A copy of the repository for an outside agent's blind run: no test-scene generator, no history |
| `agent/` | Agent runs: the image, the gate, one run, the suite, the model check ("Agent runs") |
| `../factorgraph/graph.py` | Nodes, factors and their error functions, the solve, residuals, covariances, versions |
| `../factorgraph/lm.py` | Levenberg-Marquardt and marginal covariances in NumPy and SciPy |
| `../factorgraph/gtsam_reference.py` | The same solve through GTSAM, for the tests only; `solve_incremental`: iSAM2 with the photos arriving one by one, held to the batch solve (Linux or WSL: GTSAM has no working Windows build) |
| `../factorgraph/model.py` | Evidence file in, graph out: front-end, initialization, factors |
| `../factorgraph/frontend.py` | ArUco detection |
| `../factorgraph/review.py` | The rubber-ducky review |
| `../factorgraph/se3.py` | Rotations, frames, projection, Umeyama alignment |

## Frames and conventions

- **Project frame**: right-handed, Z up, metres. Godot's world is Y up: `p_project = R @ p_godot`, with
  `R = [[1,0,0],[0,0,-1],[0,1,0]]`. Godot's -Z is the project's +Y.
- **Camera frame**: OpenCV's, with x right, y down and z forward. Godot's camera has y up and looks along -Z, so
  `R_cv = R_godot @ diag(1, -1, -1)`.
- **Pixels**: the corner convention throughout (contract `cameras`), with the top-left corner at (0, 0) and the
  centre of the top-left pixel at (0.5, 0.5), so `cx = w / 2`. Godot's `unproject_position` uses the same
  convention. OpenCV's detectors and `cv2.remap` count pixel centres from (0, 0): their pixels get +0.5 on the way
  in, and a sample at a point is taken at the point -0.5 (changed 2026-12-15; before, the graph was OpenCV's).
- The board's picture is 2048 x 1024 texels, with every marker edge on a multiple of 64 texels. Each mipmap level
  halves the texture, rounding down, so a size that is not a power of two shifts edges by up to half a texel per
  level. Keep this in mind for every textured test scene.
