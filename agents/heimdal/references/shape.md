# Shape, depth and scans

See [trace](trace.md) for snapping, [fit](fit.md) for camera gates and [review](review.md) for slides.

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
