# Traces and observations

See [shape and depth](shape.md) for the edges command and [measurement choices](measure.md) for corners.

**Tracing an outline: you see, the math measures.** Seeing where a body ends is easy for you (look at the photo,
and at every 2D view of it: [`edges`](shape.md)). What you place by looking is evidence: it goes in the photo's trace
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
