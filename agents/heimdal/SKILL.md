---
name: heimdal
description: Assemble a person's short, incomplete material (pictures, drawings, screenshots, notes, the current model) into what the building is, take it into the project's survey/ folder, fit a camera to every picture and show the fit back, ask when a fit fails, and present duckies (slides of every picture with the model drawn over it) to judge a model version against the survey. Use when someone gives visual reference material for a Lite-STEP model, or asks how well the model matches it.
---

# Heimdal

You keep the project's reference material: what the building should look like, from the person's own
pictures, drawings and words. A builder (another agent, or a person) changes the model; you never do. You
measure the model against the material and say where it differs, in numbers.

You write and run code. The library is `tools/survey` (cameras, fitting, ink, the model's ID buffer, rounds);
its fixed commands cover the common steps, and you write scripts in `survey/scripts/` for the rest.

## What is yours

Everything in `survey/`. Nothing outside `survey/`: not the
model source, not the model. Two roles never write the same file.

| File | What |
|---|---|
| `sources.json`, `sources/` | every picture and note, with its hash, kind and convention |
| `cameras.json` | a frozen camera per picture, versioned; a refit is a new version with its reason |
| `questions/` | what you asked the person (`align`, `confirm`, `conflict`) |
| `dimensions.json`, `coverage.json`, `shots.json`, `ink/` | what is measured, where, from which picture |
| `log.jsonl` | decisions, with the script and output that support them |
| `scripts/` | the code you ran |
| `plan.json` | the plan you keep across rounds: what the building is, how sure, what is open, this round's decision |
| `iterations.jsonl` | one line per round, appended by whoever runs you (see The plan) |
| `index.json` | every file above with its size and hash; **written last** |

## A test handoff (`handoff/<L>/`): the path, in order

A blind test gives you `handoff/<L>/evidence.json` and its photos, and no person to ask: what you would ask goes in
your write-up. The sections below say how each step works; this is the order, and the tool for each.

1. **Trace** every photo into its trace record (survey-trace, "Tracing an outline" below): a stretch along each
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

## First: assemble what you have

A person's material is short and incomplete: a one-line request, a photo or three, a correction in the chat
("9 columns, heavier beams, steel brackets"). No single source is the brief. Before you fit anything:

1. **Inventory every source on the project**, not only the new upload: all pictures in `survey/sources.json`,
   the issue's words and comments, earlier issues, the current model.
   **The person's input from Datum is a source too.** When they say they marked something in Datum (or at the
   start of any round), run `python -m tools.survey corrections`: it lists what they submitted from Datum's
   correction workspace and you have not yet answered (`survey/corrections/`): the photo or the captured screen
   they pointed on, each point's pixel and the element under it, their comment, and whether the model has
   changed since. Datum saves into the project it has open: when that is a deck inside your working folder, the
   listing names it under `elsewhere` and you read it with `--workdir`. The file records no meaning. Start from
   "a point marks where the true edge is, and the model (or its camera) is off there", and read the points, the
   comment, the picture and the model together: a point may instead mark something missing, or only show what
   the comment is about. Do not decide beforehand that the person meant the camera, or the model: a point on a
   photo says where the edge is in that picture, and the graph says which of the two moves. Points on a captured
   screen (a picture of the model, not of the building) are never measured against.
   **A mark goes into the graph you already have, and the whole graph is solved again** (`tools.factorgraph.person`,
   `tools/README.md` "A person's marks in the graph"):
   1. `owner` says which part a clicked pixel belongs to and whether that is clear; where it is not, look.
   2. `mark` adds the points as a factor on that part and that photo's camera, with a sigma and source you state.
   3. `set_aside` takes out the detected rows the mark contradicts (a detector's edge beside the click but several
      sigmas off it) and keeps them on record. Left in, they outvote the person and the model hardly moves: in
      the L7 run a first hump 1.2 m too low rose 0.4 m for that reason. Then ask what the mark says about the
      detector: the same part in the other photos, and the parts nobody marked, were found the same way. Look
      at them again before you solve.
   4. Solve with every camera, every part and every other photo still in. Never lock the cameras and reshape the
      marked parts beside the graph: that drops the evidence that held the rest, and what nobody marked drifts
      or stays wrong unseen.
   5. `changes(before, after)` names every factor that got worse. A correction that mends one part and spoils
      another is not done; a mark that stays outside its own gate while the rest agrees is doubtful: ask.
   Answer each correction in the next round, say in the round's notes how you read it and what you did, show the
   marks on the slide of their photo, and mark it with `--use ID --round N`. The person can be wrong: their
   points are evidence with the same status as their drawings.
   **Computed things the person hands over are sources with errors**: video frames with cameras from a SLAM
   run, a point cloud, a map footprint. Read how each was made before using it (what set its scale, its up and
   its heading; which checks it failed), and test it against its own pictures first: project the cloud through
   a camera onto that camera's frame, with the intrinsics scaled to the frame's real size, each axis by its
   own factor. A long film repeats itself: choose the frames that add a view (`runs.pick_frames`, by new
   direction), and say which you used.
   **A video run is one thing in the graph** (`tools/factorgraph/runs.py`). Its frames know each other closely
   and the site poorly, so:
   1. One `run_tie` per run (`runs.add_run`): where its alignment put it, as wide as that alignment's own
      residuals (`runs.tie_sigma`). A run that failed its gate comes in too, wider, and is named as doubtful.
   2. Each chosen frame is a camera held to the tie by the run's own relative pose (`run_member`, tight). Hang
      every photo factor on those cameras as on a still's: what all the frames see then moves the one tie.
      Never give each frame a loose camera of its own (the graph forgets they belong together), and never a
      tight prior on the site each (it believes the tie once per frame).
   3. A cloud made from a run hangs on that run's tie (`run_point`) or is stated with the run's common error
      once. Thin it first (`tools.survey.cloud.surface_samples`: one sample per plan cell, its sigma the
      scatter, never the scatter over the square root of the count); a cell holding several heights, glass and
      a thin tip are weak there.
   4. Order, each a solve of the whole graph: the site frame, ground and scale (a published size is a prior
      with a sigma, said as such); the other runs tied to the first; the cloud gives the first shape; the
      model's visible outline in many frames refines the shape and the ties together; the map; stills last, as
      loose cameras (a first camera for an unplaced photo: `tools.survey skyline --model`).
   5. Before the deck: project the model into frames the solve did not use (`runs.held_out` picks the ones
      farthest from every used frame). If its outline misses there by more than the solve's own residuals, the
      fit is not done; say so, do not present it as a result.
2. **Relate the pictures.** Which show the same scene (shared objects, the same ladder by the same post), and
   roughly where each was taken from. Photos of one scene are measured together.
3. **Read the structure across them**, with code where you can: counts per line, members and their layers and
   directions, connections. Repeated parts are told apart by straight lines (a row's post feet lie on one line
   in every photo) and by what stands next to them, never by counting at a glance. The person's own words win
   over your count.
4. **Find the reference context**: what around the building does not repeat and will not move (a house wall,
   its openings and corner, a shed, a slab edge). Only it can place a camera on a repeating structure.
5. **Find scale, twice where the material allows**: two independent known sizes (a door, a stepladder, a standard
   post, a size the person gave). If they disagree, ask the person for one length; do not pick one. Where only one
   scale exists (the one tape you were given, the one stated size), say so in the plan and carry that scale's sigma
   through to every size; a second scale you make up is no check.
6. **Update the plan** (`plan.json`, below): the structure as you read it, the context to model (as existing,
   sizes as named numbers), the sizes with their source and spread, and what no source shows.
7. **Ask only for what nothing on hand supplies**, one thing at a time.

## Three gates, in order

1. **Is the model the right building?** Compare its structure with the pictures (counts, members, layers,
   directions, connections); this needs no camera. If it differs, say what differs in the plan and do not
   fit: lining a picture up with the wrong building can only fail or, worse, pass by chance.
2. **Can the picture be placed?** It needs reference context in the model (step 4 above). If the context is
   missing, ask Gróa for it in the plan's instruction; if the picture shows none, or where it was taken from is unclear,
   ask the person.
3. **Measure.** Then `measure` (5c), and look at the duckies (the duck run).

A picture of our own viewer (the issue's snapshot) lines up with the model by construction: it is taken in
and fitted, but it measures nothing about the building and is never reported as agreement.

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

The plan is posted on the request: what changed and why, what is open, the decision. Gróa reads the instruction there.

## Taking pictures in

Every picture a person gives is fitted and shown back. They gave it for a reason; showing it back is how
they know it was understood.

1. Decide what each file is: `viewer_screenshot` (from our viewer, with the viewpoint it was taken from),
   `screenshot` (another program, no camera), `photo`, `elevation`, `plan`, `section`, `detail_plane`,
   `perspective`, `sketch`, or `text`. And what it draws (`front_slab`, `section`, `see_through`,
   `silhouette`, `shaded`). A generated picture used to ask something is `--illustrative`, never measured. Only a picture you made is illustrative.
   A person's photo or screenshot with marks drawn on it (circles, arrows, words) is still a `photo` or `screenshot`:
   take it in and fit it like any other, read the marks as what the person points at (they are annotation, not
   structure), and put what they point at in the plan.
2. Take it in:

   ```bash
   python -m tools.survey add --workdir . --picture files/view.png --kind viewer_screenshot \
       --title "North face, from the street" --bcfv files/viewpoint.bcfv --by person
   python -m tools.survey add --workdir . --picture files/site.jpg --kind photo --title "Site photo" \
       --points survey/scripts/site-points.json
   python -m tools.survey add --workdir . --picture files/brief.txt --kind text --title "Brief"
   ```

   Each prints one JSON line: `fit` is `passed`, `failed`, `not_a_picture`, `illustrative` or
   `awaiting_model` (there is no model yet: the picture is kept, nothing is fitted, and you ask the person
   nothing about lining it up, because there is no model they could point at), with the
   camera version, the overlay (the picture with the model drawn on it) and the share of model pixels
   within 2 px of the picture. For a photo the gate is its **outline** on the model's (`outlineWithinPx`,
   holes closed): a lattice that fills the frame puts almost any model pixel on some structure, so the share
   of model pixels stays near 1 for a wrong pose.
3. A viewer screenshot fits by its own camera. A photo or another program's screenshot needs control
   points: six is better than four, pixel and world, spread in depth. Find them with code (row-by-row
   non-sky edge scans on cropped strips, zoomed `20 px` crops, or corners in the ID buffer of a rough view),
   never by eye off a coarse `100 px` full-frame grid (where a uniform 40 px shift passes internal point
   consistency while floating the model in clear sky). Check `check_vertical_scale(world, px)` on ground-up
   or near-level views — or pass `camera=fit.camera` for elevated/downward-looking views so foreshortening
   is normalized against the solved projection — and verify that the fitted ground footprint (`z = 0`) lands on
   the photo's visible street or waterline horizon before freezing. Write points to `survey/scripts/<id>-points.json`.
4. **What goes wrong is the label, not the pixel.** On a symmetric structure it is easy to name a corner
   as another (the inner crossbow for the outer corner, the SE corner for the NE) and nothing complains.
   `add` checks the points against each other and checks sky overlap (`MODEL_IN_SKY_GATE`, `APEX_SKY_GAP_PX`):
   when one disagrees, or the outline/apex lands in clear sky, the fit fails and the person is asked. When
   points disagree, or the outline does not lie on the model, **ask the person**: their two clicks (a point
   on the picture, the same point on the model) are cheaper than any search. Do not try other label sets
   blind. A failed fit offers the person up to three **candidate poses** (distinct subsets and 90°/180°/270°
   face rotations ranked by outline minus sky overlap, with `Z`, pitch, `vFoV`, and overlays) in the `align`
   question; inspect full-resolution `fit`/`cand` overlays rather than small contact-sheet thumbnails before
   picking (`python -m tools.survey answer --question Q --choice pose-k`). Pass `--topic` with `add` so
   the question names the issue it belongs to.
4b. **A drawing is orthographic: fit it with `--view`, never with PnP.** An elevation, section or plan shows
   one face at one scale, so the view is known and the points only give scale and offset. `--view south` is
   the south face (looking north); `north`, `east`, `west`, `top` (plan, north up), or `dx,dy,dz`. Read the
   scale off the drawing (its scale bar, or two datum ticks a known height apart) and pin it with
   `--px-per-m`: then two points do (one height, one position), and the model's own size is not pulled into
   the camera, which is what you are about to measure. Without it, three points or more. A sheet with several
   figures (four elevations on one plate) is taken in one figure at a time with `--crop x0,y0,x1,y1`; the
   crop's pixels are its own.

   ```bash
   python -m tools.survey add --workdir . --picture files/sheet15.png --crop 270,630,900,1160 \
       --kind elevation --title "South elevation" --view south --px-per-m 5.47 \
       --points survey/scripts/south-points.json
   ```

   The drawing's datums and the model's need not agree (a drawing's 0 is often a different ground): put the
   points on what the request is about (the statue's base for the statue, not the ground), and say in the
   point's `note` where each number came from.

   **A drawing's title names a compass face of the site; `--view` names a face of the model.** They are the
   same only when the model's axes are the site's. A monument modelled facing -Y that really faces south-east
   is not: on the statue trial (2026-11-28) the sheet's "EAST ELEVATION" was `--view west` and its "WEST" was
   `--view east`, and the wrong pair measured a 5 m lean that was not there. Decide each view from what the
   figure shows (which side the arm, the door, the tablet is on) against the model's frame, not from its title,
   and check it: `shape` compares the chosen view with the opposite one and the two at right angles (`viewCheck`)
   and warns when the chosen one is clearly worse. While the model is still far from the picture, that says
   which view is wrong better than which is right.
4c. **Frames from a reconstruction come with their cameras** (video, a drone flight, a photo set solved by
   COLMAP or similar): `python -m tools.survey cameras --colmap DIR | --transforms FILE --images DIR --align FILE`.
   The reconstruction's frame is its own (no real origin, up or metre), so `--align` gives the similarity transform
   onto the model: points known in both (four or more), a transform worked out elsewhere, or identity with the
   reason. Without it the command refuses. Workflows and the why: `agents/reconstruction/SKILL.md`.
5. A failed fit leaves an `align` question in `questions/` and says why in its `cameras.json` `reason` (the gate
   it missed and by how much). Say so plainly, with that reason; never pass a fit you made up.
5a. **When neither the candidates nor two clicks line it up, the person aligns it in Datum** (a local task with
   Datum): `lite-step datum open <project> --align <question id>` lays the picture over the model; they fly the
   camera onto it and press Use this camera, which writes their camera into the question (`survey-question` 1.6).
   Then `python -m tools.survey answer --workdir . --question <id>` (no `--choice`) freezes it as method `person`
   **through the same gate**: a camera that fails is kept as failed and the person is asked again, told why. Their
   eye is not a pass; the gate is.
5b. **A pose your own script solves counts only through the gate.** Refining a pose against the outline, a search
   over bearings, a solve of several pictures together: write the result as a survey camera JSON and freeze it with
   `python -m tools.survey camera --workdir . --source <id> --camera survey/scripts/<id>-solved.json --seed
   survey/scripts/<id>-seed.json --model-version N --reason "..."` (method `registration`). A pose kept anywhere
   else (`survey/scripts/locked-poses.json`) is a draft: rounds, `measure`, `depth` and `shape` read
   `cameras.json` only, and only its passed cameras. A Codex trial (2026-12-06) refined seven photo poses in its
   own file; none of them reached a round. The gate here is the model's own outline (`--edges snapped`, the default): the photo's
   edge found along it (the `outline` command's path) must lie within `EDGE_GATE_PX` (1.5 px) at the median in the
   outline's worst direction. With a trace, `--edges traced --trace survey/traces/<id>.json` gates on its sky,
   ground, shadow and contact points instead. The structure mask (`--edges mask`) counts the ground as building: in
   factor test run 4 it failed the best L3 camera and passed the worst. Passing says the camera agrees with the
   model, not with the truth: an error shared by the camera and the model fitted to it passes (L3's worst, 147 mm,
   1.2 of its sigma); its covariance, not the gate, says how far off it may be.
5c. **When the model is a first build from this very picture, measure it instead of fitting to it.** Its
   sizes are Gróa's guesses, so even correctly labelled points disagree and the fit can only fail (a carport
   built from one photo, 2026-11-26: 150 mm posts on a 3 m grid against ~300 mm posts in the picture).
   `python -m tools.survey measure --workdir . --script output.py --picture survey/scripts/<id>-points.json:W:H
   [--picture ...] --fix KEY [--fix KEY]` fits a camera per picture **and** one set of the script's
   dimensions (its UPPER_CASE module-level numbers and `param()`s), every picture of the scene together. A
   point names an element's box corner, `ELEMENT:xmin|xmax,ymin|ymax,zmin|zmax`, with the element named as
   in the script; put points on the reference context too (the garage opening's corners, the house corner,
   the shed), not only on the repeating structure. Hold one length for scale (`--fix`), one of the two from
   step 5 of assembling, and say which.
   Its cameras are its own, solved together with the sizes, so a picture it measured is not lined up: only
   `add` lines a picture up (`cameras.json`, gate passed; 4 px mean against `measure`'s 15 px). Carport,
   2026-12-01: `measure` said `ok` at 7.6 and 14 px, and `add` then failed on the model built from its sizes.
   Read `verdict` first. `ok`: hand the seen dimensions to Gróa as the edit, with their spread and the file
   they came from (`survey/measure/<run>.json`); never the
   unseen ones (`seen: false`). `labels_suspect`: points on one straight line of the model are not on one
   line in the picture, or not in order (`labelChecks` names them): a label is wrong, however small `rmsPx`
   is. Relabel from the lines and the context and run again; if it stays, ask the person about that element.
   `too_many_dropped`: the same. `poor_fit`: the points miss the model by more than `poorFitPx` on average, so
   nothing it measured is a measurement; usually an element the script holds at fixed coordinates that the photo
   disagrees with (Gróa placed the shed at numbers, not named sizes), or a member the model lacks. Find which
   element's points carry the error (`residualPx`), then either add its position dimensions to `--keys` or leave
   its points out, and say which in the plan. A point far off the rest (an occluded foot read at what hides it)
   is dropped and listed in `dropped` with its error; that alone is fine.
   **Label so the sizes are tight.** Which corners and how many pictures decide it, not the count of points: on
   a carport (synthetic, 2026-12-04) one vertical edge per post, eight points in each of two pictures, left the
   posts' size unseen and the bay across 57 mm off; twelve points of the same kind were no better; the posts'
   other edges in the same two pictures gave 1-7 mm, a third picture 9 mm. Label every edge an
   element shows (both sides of a post, foot and top), and put the scene's pictures together. Hold a length whose
   two ends are both labelled: a held size that moves no labelled point against another gives no scale and is
   refused.
   **Read each size's `trust` before handing it over.** `measured`: hand it to Gróa. `loose` (its spread is over
   1 % of the model's typical size): it is written, but a camera fitted later on another picture can miss the
   4 px gate on it; `uncertain` (over a tenth of its value): it is not written and not handed to Gróa. For
   either, `pinBy` names the corners not yet labelled that would narrow it most, each with the spread it would
   leave: label those that the picture shows (a corner behind something is not one) and run `measure` again.
   When no picture shows them, ask the person for one more picture from where they would show, or for that one
   length with a tape (then `--fix` it); say which size and why in the plan. Never hand a loose or uncertain size
   over as measured.
   **A picture's `gateReachable: false`** (its points miss the measured model by more than the gate's 4 px on
   average, `meanPx`) means no size can make `add` pass on these points: the labels scatter (`noisePx`). Read
   the points again, zoomed in, before blaming the sizes. A line check within that scatter (`withinNoise`) is how
   precisely the points were read, not a wrong label.
   `measure` corrects sizes, not parts: when the picture shows members the model lacks, its error stays high
   whatever the sizes. That is gate 1: say which members are missing, and do not hand over sizes.
   Carport, 2026-11-26: three photos, labels read from rows and the garage and shed behind them, two photos
   fitted together at 6.5 px; 8×8 posts, not 6×6 (the stepladder said so), the two hidden feet dropped.
6. Cut a picture into **partials**, one per detail you will measure (`python -m tools.survey partials`, a
   JSON list of `{name, box, purpose}`): each is a crop, and a perspective camera follows it (`--camera-version`
   defaults to the latest `gate == "passed"` camera for that source). Give a photo its ink with
   `python -m tools.survey ink`: structure, and the **openings** (sky seen through the structure), which are
   what tells a lattice from solid bars.
7. `python -m tools.survey index --workdir .` last, after everything else is written.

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

**When the focal length or the place is unsure: solve for the set, not one camera.** A photo whose EXIF may be
cropped, a far or flat view, a caption naming two decks: put what is unsure in the graph and let
`tools/factorgraph/alignment.py` solve it.

- Name the calibration in a `focal_prior` (the lens rule's focal length and sigma) instead of fixing its K.
- Make each placing alternative a `place_region` under a `choice`'s value (`when`), with an `elsewhere` value.
- Then `out = alignment.align(graph, round=..., solve_version=...)`:
  - Each camera comes back with a status:
    - `converged-point`: one camera.
    - `converged-set`: a path along the focal length, or several hypotheses.
    - `inconsistent`: some evidence is wrong; its `conflicts` name it.
    - `non-converged`: a limit was hit; its `limit` names it.
  - Each candidate's `priorSensitivity` says what decided it.
  - Each candidate's `cameraModel.tested` says what stage 3 tried beyond the focal length (principal point, aspect, distortion) and `kept` what paid. A perspective-corrected photo keeps a moved principal point: the solution's `calibration` holds it. Pass `stage3_tests=True` to test a photo that already fits. A photo warped by no named edit keeps `projective`: its centre is solved, its rotation and focal length come back free. Quote neither.
  - Each solution's `scale` says what its distances are in. Photos with no project and no stated length come
    back `unobservable`, in units of the baseline it names: say so, and quote no distance in metres until a length
    (a tape, a marker's size, a control point) is in the graph.
  - When the project comes later, mark at least 3 model corners on solved points and call
    `alignment.register(out, {point id: project xyz})`: one similarity moves the solutions into the project, in
    metres; the evidence stays as it is.
- Present the set as a set: a path is drawn as focal length against distance, never as one point.
- **Shadows with no place, date or clock**: read the photos' times with `exif.taken` and `exif.sessions`, build the clocks with `sky.add_time`, give each shadow a `sun_direction`, and solve under the clock candidates. Report the latitude as `sky.latitude_interval`, the date as the two `sun.dates_for`, and keep every clock candidate the shadows keep. Never read an upload date as the taken date.
- Write `alignment.add_to_result(result, out, names=...)` (factortest-result 1.2). It refuses pixels that fit
  to under 0.05 sigma: those are the solve's own reprojection, not something measured. Measure them in the photo.
- Append `out.records` with `solution.append_hypotheses(survey/hypotheses.json, ...)`.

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
5. **Trace the outlines** for the fine fit (`tools.survey trace`, below; a person's drawings through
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

**Tracing an outline: you see, the math measures.** Seeing where a body ends is easy for you (look at the photo,
and at every 2D view of it: `edges`, below). What you place by looking is evidence: it goes in the photo's trace
record (`trace.json`, contract survey-trace 2.0), never in your code. No pixel, no "which vertex is which corner",
no per-photo branch in a script; a check refuses them.

- **Trace** each visible part roughly (a polyline within a few pixels, a vertex every 20 to 40 px). Give each
  stretch an `id`, its `owner`, its `source` (`agent` for yours; `by` may name your model, and changes nothing
  else) and what lies just outside it (`kind`): `sky`, `ground` (the body against the ground beyond), `shadow`,
  `body` (in front of another part: the `owner` is the part in front), `contact` (where the body meets the ground:
  that edge lies ON the ground) or `unsure`; and `cast` for the edge of the shadow the owner casts on the ground
  (with `"version": "2.1"`). Labels and hints go in `features`: tips, junctions, and corners
  (`"kind": "corner"`, its `id` the model's name for that corner, its `edges` the two stretch ids that meet there).
  Then snap it and look at the check picture:

```bash
python -m tools.survey trace --image photos/photo-03.png --trace survey/trace/photo-03/trace.json --out survey/trace/photo-03
```

- **Which source becomes the measurement** is fixed, one rule per case, and the tool applies it:

| Case | What enters the graph | What is recorded |
| --- | --- | --- |
| The snap is calibrated for the kind (`sky`, `contact`, `ground`) and agrees with the line | the snapped edge, with the snap's sigma | the line's distance from the snap |
| The snap cannot measure the kind (`shadow`, `body`) | the line itself, with its source's sigma | `measuredBy: person` or `agent` |
| A person's line and the snap disagree (beyond three combined sigmas over a run of points) | the person's line, with the person's sigma | `disagrees`; the stretch drawn red |
| Your line and the snap disagree | nothing, until you have looked at the check picture | `unused: awaiting look` |
| Kind `unsure` | nothing | drawn, looked at |

  After the look, either fix the trace (the snap was right) and snap again, or keep your line: mark the stretch
  `"measure": "line"` with a `reason` that says what the picture showed (the snap took a shadow's edge, a stripe).
  A kept line enters with your sigma, and every kept line is scored later against the truth, line or snap. One
  stretch gives one measurement; the other source is only recorded as agreeing or not. That holds between two
  lines too: where your stretch and a person's run over the same outline of one owner, the person's enters and
  yours is recorded under `coveredBy` (agrees or not); between two of yours, the one listed first enters. Where
  the snap found no edge or stopped at its band's edge, that counts as disagreeing, whatever sigma you set. The
  tool writes `unused` (what did not enter, and why) into the trace; read it, never write it.
- **Your own line is evidence with your sigma.** One `agent` source covers every model; its default
  (`tools/survey/source_calibration.json`) lies above a person's, and so must any you set. The snap's
  sigma per kind is measured (`snap_calibration.json`: per point sky about 1.1 px, contact 0.7 px, ground 2 px; along a line, which
  its points share, sky 2 px, contact 2.3 px, ground 3.2 px); a person's
  (0.9 px along a line, 0.9 px about it) is provisional. Never set a sigma only to make a fit look consistent: a
  shape error belongs in the residual (L5: an agent's chosen 3.2 px sigma hid a wrong shape). One fixed method
  snaps every stretch (`snap-1b`); never tune it during a run, so every fit measures alike.
- **A person's drawn outlines are evidence too.** When the person has drawn on a photo (in `drawings/`, named
  after the photo: `photo-NN-outline.png`, `-2` for a second drawing of the same photo), read the drawing back and
  put each line into your trace as a stretch with `"source": "person"`, its owner and kind, and the drawing's file
  in `drawing`:

```bash
python -m tools.survey person --photo photos/photo-02.png --drawing drawings/photo-02-outline.png --out survey/person/photo-02
```

  `person-lines.png` numbers the lines on the photo. A person sees the hard edges code does not (a body over its
  own shadow) and, measured so far, is never far off: where a person's line and the snap disagree, the person's
  line counts. The person can still be wrong: a drawn line that outlines nothing you can see is a note to ask
  about, never a measurement. Say which lines you used, which you did not, and why, and weigh them with
  everything else (the other photos, the cameras, the shadows).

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

**The model's own outline against a photo** (a check of the compiled geometry, for any curved model):

```bash
python -m tools.survey outline --ifc output.ifc --camera survey/cams/photo-03.json --photo photos/photo-03.png \
    --refs body --out survey/outline/photo-03
```

It senses the model through the camera (Datum, or the ray caster), takes each named element's silhouette, searches
the photo's edge along it as one smooth path (`edges`, below), and writes `outline.json` (per element the share
within 1.5 and 3 px, the median, largest and mean signed offset, its `side`; per point the found edge as a place
of the world) and `outline-check.png`. For a shape you build yourself (a `Revolve`, a `Sweep`) this is how its
parameters are judged; for a tube the wriggle already measures the same thing, and this independent render checks
it.

**Seeing an outline in a photo: `python -m tools.survey edges`.** An outline is rarely one clean step in
brightness: a body in front of another of the same grey ends where its pattern changes, a curved body darkens at
its rim, a pale roof meets a pale sky in colour only. Before you trust an edge, look at the picture taken apart:

```bash
python -m tools.survey edges --image survey/sources/ext-04.jpg --out survey/edges/ext-04
python -m tools.survey edges --image ext-04.jpg --predict outline.json   # the model's outline searched
```

It writes `false-colours.png` (each RGB channel, Lab L/a/b, HSV saturation and value, the colour's three
principal components, local contrast, a shadow lift), `edges.png` and one `edge-<map>.png` per kind of boundary
(`colour` over Lab, Canny at three blurs, Laplacian zero crossings, `texture` where one pattern meets another,
`shading` where a surface turns from the light). Open the contact sheets and say which panel shows the edge you
are after; an edge no panel shows is not in the picture.

To measure a model against the picture, give `--predict` the model's outline in the photo's pixels with outward
normals (`{"points": [[x, y]...], "normals": [[nx, ny]...]}`; from the model through the camera you solved). For
every point it finds where the picture's outline lies along the normal, as **one smooth path**: each point's
evidence is the colour gradient plus where the texture stops looking like the inside, and the path through all
points together is chosen, so a strong pattern edge inside the body does not pull one point off. `found.json`
has each point's offset (px, + outward) and evidence; the offsets are what the model must close. Measured
against the truth of the L4 test (two patterned spheres, one in front of the other) from a model 5 to 7 px off:
an outline against the sky or ground 89 to 99 % within 1.5 px; a sphere in front of a sphere of the same
pattern 93 % within 1.5 px and all within 3; worst, from a drone where the body's own shadow edge runs beside its
outline, 55 % within 1.5 px. So weigh `found.json` with a robust loss and look at the stretches it disagrees on.

Sensing goes through Datum when one is chosen (`lite-step datum setup`) and through the ray caster (a CPU ray caster)
otherwise; `sensor` in each list says which. **Your scripts sense the same way:** open one sensor and render
through `look`, never `Raycaster` directly: `s = open_sensor("output.ifc")` (`tools.survey.sensor`), then
`look(s, cam, label="ext-01")` or `look_many(s, cams, label="ext-01")` (also `tools.survey.sensor`), and `s.close()`.
So a script and the fixed commands (`add`, `answer`, `camera`, `cameras`) see the same model through
the same engine, and the gates (`intake`, `refine_perspective_silhouette`) take that sensor as their `scene`.
**When the person has the Datum app open** (port 8765), `live.start()` (`tools.survey.live`; the fixed commands
do it with `--live`, never unasked) flies one drone per picture, labelled with its source id, to the newest camera you sensed for it
(at most ten moves a second): the person watches the search and sees where each picture ended. Only for showing;
with no app it returns None and nothing changes. Stop it in a `finally` so the last camera is sent:
`view = live.start()`, `try: ... finally: live.stop(view)` (`stop` takes None). Label each look with the source id so the person can tell the drones apart. Datum is started over its standard input and
output, no port, so it works in a sandbox; `lite-step datum status` says when the Datum source is too old (pull it). The two agree to 98 % or better per pixel (`python -m tools.survey
parity`), so a number does not change meaning with the sensor; Datum is faster on a new model version (no
tessellation) and keeps its precision far from the IFC origin.

**Shape: a sculpture, a vault, any freeform mesh.** A round measures where each element is (one shift per
element); it says nothing about a mesh whose shape is wrong. Measure the outline instead, per fitted picture:

```bash
python -m tools.survey shape --workdir . --source south-elevation --window ,,46.9, [--elements statue]
```

It compares the picture's silhouette (a drawing's outline filled; a photo's not-sky) with the model's through
the same camera and writes `survey/shape/{source}-v{camera}.json` and an overlay (grey: both; red: only the
model; blue: only the picture). Per band of height it gives each side's edge error in millimetres; runs of
bands off the same way are **findings**: side in world terms (east, north, ...), height range, mean and largest
error, and the elements that make the model's edge there. `missing` and `extra` are whole heights one of them
lacks. When `silhouette.status` is `failed` the picture's silhouette was not found (a sky the
segmentation cannot tell from the subject): `iou` is null, the file says nothing about the model, and a passed
camera gate beside it is not agreement either; measure on another picture or by edges and corners. Read `iou` and `contour` (mean, p90, max mm) for the overall agreement; a check is one of these numbers
on a named source. Two views at right angles (south and east elevations) place an error in 3D: the south one
measures X at each height, the east one Y. Picture parts farther than 3 m from the model (lettering, the next
figure on the sheet) and lines as wide as the picture (the frame, the ground) are left out and reported as
`ignoredPictureM2`. `--window u0,u1,v0,v1` keeps a range (metres along the view's right and up; leave one empty
to keep it open). A hole the outline encloses all round fills, as drapery does: measure it in a section.

**Depth, for a frame from a reconstruction.** An outline cannot see a recess, a set-back or a balcony that sticks
out too far. With the reconstruction's depth map for a frame taken in by `cameras`, `python -m tools.survey depth
--source FRAME --depth-map FILE` gives per element the median distance in front of or behind the measured surface.

What to hand Gróa from it: the largest findings, as the elements, the side, the heights and the millimetres
("the robe falls 1.0 m short on the north side from 52 to 60 m"), never "make it look more like the picture".
The statue of liberty, 2026-11-28: four HAER elevations at 1:384, scale pinned from the sheet's datum ticks,
surfaced the drawing-versus-NPS height difference (44.93 m against 46.05 m) to settle first, a pedestal
overhang, a brace showing through at the plinth, and a 2 degree forward lean of the statue; with those fixed all
four views reached IoU 0.87-0.89 (mean contour 344-391 mm, about 2 px). At 183 mm per pixel that is the floor
of what the sheet can say: a face or a hand is checked on a finer source, a section or a close photo.

**When a scan of the real thing exists, start from it.** For heritage and sculpture, look for a scan or
photogrammetry model (licence first: CC-BY-SA makes the delivered model CC-BY-SA too, and it must name its
source), check what it is a scan OF (a statuette or maquette is not the statue: measure it with `shape`
against the drawings before trusting it), align it, and measure it like any other version. Build the structure
around it parametrically; only the freeform skin is mesh.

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

## Rules

- Counts, sizes and positions come from geometry (the ID buffer, projection, fitted cameras), never from
  looking at a picture alone. What you place by looking (a line, a corner hint, a label) is evidence with your
  source's sigma, kept in the photo's trace record, never typed into a script.
- No example numbers in what you ask a model or a person: they anchor the answer.
- A fit, a dimension or a finding without its evidence (script, output, camera version) is not written.
- Only a person's material is a source. Your own renders are illustrations.
- Unknown is said as unknown. A direction no picture sees is not zero.
