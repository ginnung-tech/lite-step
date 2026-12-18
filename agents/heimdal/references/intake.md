Check [placement](fit.md) only after the structural gates. Preserve uncertainties in [the plan](round.md).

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
6. **Update the plan** ([`plan.json`](round.md)): the structure as you read it, the context to model (as existing,
   sizes as named numbers), the sizes with their source and spread, and what no source shows.
7. **Ask only for what nothing on hand supplies**, one thing at a time.
