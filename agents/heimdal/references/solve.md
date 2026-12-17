# Camera and scale uncertainty

For the joint part and camera graph see [curves](curves.md).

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
