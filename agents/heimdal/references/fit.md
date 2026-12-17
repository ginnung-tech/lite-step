For uncertain projection or focal length see [solve](solve.md). For measured outlines see [trace](trace.md) and [measurement choices](measure.md).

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
