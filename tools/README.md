# Lite-STEP Tools & Extensions

This directory contains editor and CAD extensions for working with **Lite-STEP**:

- **[Blender Extension](blender/)**: Live synchronization bridge for Blender (5.0+) with Bonsai and PBR presentation rendering.
- **[VS Code Extension](vscode/)**: Authoring, compilation, 3D preview, and multi-target push synchronization for Lite-STEP DSL files (`.py`).
- **[Lapin](lapin/)**: Lite-STEP models in [Lapin](https://github.com/Ciuntuc-BIM-Studio/lapin), an open-source desktop BIM modeller: push a model in, and keep it up to date as the script changes.
- **[Survey](survey/)**: snap drawings, screenshots and photos to cameras and measure them against a model (a library for Heimdal's own scripts).
- **[Simulations](sim/)**: run a simulation on a compiled model (a built-in egress solver, or your own solver in any language), check the result and keep it in the project for the Ginnung native app to play.
- **[Textures](textures/)**: `lite-step textures add` fetches a Poly Haven texture set (colour, normal and `arm` maps, with its real size and a hash per file) into the project for the compile to use.
- **[Datum](datum/)**: `lite-step datum setup` chooses the Ginnung Datum this computer uses (installed, a local source, a download, or none); `lite-step render` renders six views of a compiled `.ifc` with it.
- **[Factor graph](factorgraph/)** and **[factor test harness](factortest/README.md)**: model a scene from its evidence (photos, printed markers, surveyed points) as a factor graph solved by its own Levenberg-Marquardt (GTSAM is the reference in the tests), with a residual per piece of evidence and an uncertainty per estimate; and test it on synthetic test scenes (L0: a marker board) rendered in Ginnung Datum, against their known truth, with a rubber-ducky review of every run.
- **[Duck](duck/)**: the rubber ducky flow; its slides are the duckies. An agent's visual steps (a camera aligned, a mask cut, an outline compared, a site located) written as frames a person steps through in Ginnung Datum: the evidence, the camera and the agent's notes on its pixels.

---

## 1. Blender Extension (`tools/blender`)

An extension for Blender 5.0+ that runs a local WebSocket server (`ws://127.0.0.1:9876`).

### Capabilities
- **Real-Time Sync**: Listens for incoming IFC models pushed from VS Code or web clients.
- **Bonsai Integration**: Automatically loads received IFC models into the active scene via Bonsai.
- **Surfaces**: when the compile's `<name>.surfaces.json` lies beside the IFC, the model is textured: each surfaced material gets its picture, lying the way the compile resolved for that element (a wall's run, a member's path, a roof's fall line). The UVs are baked with the same mapping the Ginnung native app uses, so the two look alike. **Apply Lite-STEP Surfaces** in the panel does it for the IFC Bonsai has open; run it again after editing an element (Bonsai rebuilds the mesh). A texture file that is missing or changed is refused and named, and its elements keep their flat colour. A push from VS Code or the command line names the sidecar (`surfacesPath`, protocol 1.4), so the pushed model arrives textured; a web page can never name a file on your disk, so its push stays flat. The panel's Surfaces box names the surfaces file of the loaded IFC: the one the last push applied (recorded on the scene, since the push writes the IFC beside the presentation shell as `model.ifc` while the sidecar stays in the compile's folder), else `<name>.surfaces.json` beside the IFC.
- **Ginnung, with no web page**: the Lite-STEP panel's **Sign In to Ginnung** shows a code and opens the browser to confirm it; the sign-in is the computer's, shared with the terminal and VS Code (section 3c-bis), and Blender reaches it by running `lite-step auth` (the Python and lite-step that `lite-step auth login` recorded in `~/.ginnung/lite-step.json`, or `GINNUNG_AUTH_PYTHON` / `GINNUNG_LITE_STEP`). Run `lite-step auth login` once in a terminal if Blender says Lite-STEP is not set up. **Open Ginnung Project** lists your projects and opens the project's model (its `ginnung` document, else its newest IFC) over the Documents API; downloads are kept in `~/.ginnung/blender/models/`. A sign-in revoked in Connected apps is forgotten on the next call, and the panel says so. The add-on preference **Ginnung API** picks staging or another address. Not yet: the model's surfaces file, so textures from a downloaded model need **Apply Lite-STEP Surfaces** with a local compile.
- **Push from the command line**: `lite-step blender push model.py` compiles and loads the model into the Blender you have open (`model.ifc` is pushed as it is; `--port`, `--blend`). It needs the `websockets` package.
- **Presentation Shell (`model.blend`)**: Automatically locates and opens Lite-STEP's presentation shell (`lite_step/assets/model.blend`): a sky, a sun and the floor plan CSS stylesheet. It holds no materials: the textures come from the compile's surfaces file alone. (It used to hold a box-mapped "master" material per textured registry entry, which a push rebound the imported materials to by name, and two tables of texture scales that repeated the registry's sizes and disagreed with them; all three are gone, from the file and from `lite_step/tests/tools/build_blend_scene.py`, which builds it. Rebuild it with an isolated Blender user folder: `BLENDER_USER_CONFIG=<tmp>/config BLENDER_USER_SCRIPTS=<tmp>/scripts blender -b --factory-startup --python lite_step/tests/tools/build_blend_scene.py`.)

### Installation
1. Download `blender-litestep-<version>.zip` from the repository's [Releases](../../../releases) page.
   To build it yourself instead: `python tools/build.py blender` writes `tools/blender-litestep.zip`.
2. Open Blender (5.0+).
3. Navigate to **Edit** > **Preferences** > **Get Extensions**.
4. In the upper-right corner dropdown menu (`⌵`), select **Install from Disk...**
5. Select the zip and enable the extension.
6. Find the **Lite-STEP** panel in `View3D > N-Panel > Lite-STEP`.

---

## 2. VS Code Extension (`tools/vscode`)

A rich language and tooling extension for authoring buildings in Python with Lite-STEP.

### Capabilities
- **Lite-STEP Compilation**: Compiles Lite-STEP Python scripts directly into valid IFC4X3 models with automatic environment resolution.
- **3D Preview**: In-editor Webview panel rendering models with ThatOpen Components and Web-IFC WASM.
- **Direct Push to Blender**: Push models directly to the running Blender instance over `ws://127.0.0.1:9876`.
- **Push to the Ginnung web app** (or another web app you allow) over `ws://127.0.0.1:9877`, two ways. `https://ginnung.tech` works out of the box; any other page's origin must be in `litestep.allowedOrigins` first (see [4. Who may connect](#4-who-may-connect-blender-and-vs-code)):
  - **Push Model to Web** replaces the current project's model with yours (`output.py` + `output.ifc`); the chat and everything else stay.
  - **Push Model to Web as New Project** asks for a name, opens a new project in the page, and loads the model there. It needs a page with projects on; otherwise it says so and nothing changes.
- **Show the project in the Ginnung native app** over its control port (`ws://127.0.0.1:8765`, setting `litestep.nativePort`; contract `native-control` 0.13 or later). The app only shows; everything it shows is a file in the project folder.
  - **Ginnung Native: Open Project** opens the folder's project (the one whose `ginnung.json` is in this folder or above it) as it is on disk, uncommitted edits included. The app compiles the model, and loads what the project keeps beside it: layers (`model/layers/`), evidence scenes (`model/evidence/`) and simulation results (`model/simulations/results/`). A file that breaks its contract is named in a warning and left out; the rest still open.
  - **Ginnung Native: Show Evidence Scene** lists the open project's evidence scenes with their claims and opens the one you pick: its small point cloud, the measurements and the camera frames.
  - **Ginnung Native: Play Simulation Result** lists the kept results (title, level, solver) and plays the one you pick.
  - **Simulation: Run Scenario** runs a scenario (`model/simulations/<name>.json`, from the file's menu or picked from a list) with `lite-step sim run --keep`, says how it ended with its level and method, and offers to play the kept result in the app. A refusal names where the scenario is wrong. See [3c. Simulations](#3c-simulations-toolssim).
  - If the app is not running and `litestep.nativePath` names a `ginnung-native` checkout, the commands start it (`python -m ginnung_native run`, with `litestep.pythonPath`, which then needs ifcopenshell; Godot from `litestep.godotPath` or `GODOT_BIN`). Both path settings are machine settings: a workspace cannot set them. The output channel *Lite-STEP: Ginnung Native* has the details of every start, open and refusal.
- **Modelling issues for your own agent**: BCF issues as MCP tools (`list_issues`, `get_issue`, `comment`, `resolve`) and a nudge when the native app submits one. See [4b. Resolve issues with your own agent](#4b-resolve-issues-with-your-own-agent-vs-code).
- **Editor Ergonomics**: CodeLens compile triggers, file decorations, hover docs, and a dedicated status sidebar.

### Installation
Download `lite-step-<version>.vsix` from the repository's [Releases](../../../releases) page, then:
```bash
code --install-extension lite-step-<version>.vsix
```
Or, in VS Code: **Extensions** > `...` > **Install from VSIX...**

### Building & Packaging
```bash
python tools/build.py vscode
# Installs npm dependencies, compiles TypeScript with esbuild,
# and generates a .vsix package in tools/vscode/

cd tools/vscode && npm test     # the connection rules, on a real socket
```

---

## 3. Lapin (`tools/lapin`)

[Lapin](https://github.com/Ciuntuc-BIM-Studio/lapin) is an MIT desktop BIM modeller whose engine takes commands from programs on the same computer. This tool puts a Lite-STEP model into the Lapin you have open and keeps it up to date as the script changes. It needs nothing built: it runs from the checkout.

### Setup

Talking to Lapin needs its `lapinbim` package (MIT, standard library only):

```bash
pip install lapinbim                      # once it is on PyPI
pip install <lapin checkout>/python       # until then
```

### Commands

| Command | Does |
|---|---|
| `lite-step lapin status` | The Lapins open on this computer, and the models linked in the chosen one |
| `lite-step lapin push model.py` | Compiles to `model.lapin` beside the script (pass `format=ifc` or `--format ifc` for legacy IFC link), then links it into Lapin; later pushes reload that link. `--watch` pushes again at every save |
| `lite-step lapin pull model.py` | Writes the parameters changed in Lapin into the script (see below) |
| `lite-step lapin fetch -o context.ifc` | The open Lapin project as IFC, to read or build against |
| `lite-step lapin remove model.py` | Unlinks the model from Lapin (Ctrl+Z there brings it back) |

Every command takes `--port N` or `--project NAME` when several Lapins are open. A model file may also be a pre-built `.lapin` or a compiled `.ifc`. `.lapin` output writes Lapin's internal Format 3 package directly and checks the running Lapin version against tested versions; Lapin ignores the embedded `source/parametric.json` and starter script today.

### How a push behaves

- **Lapin's own importer reads the model, as a link.** It is fast (a 10 MB, 11,800-element tower: 18 s to link, 13 s to reload), shapes the model shares stay shared, walls, slabs and doors are recognised as Lapin elements, and every element can be selected on its own. Nothing is grouped.
- **Read-only in Lapin.** The script owns the model: change it there and push. Manage → Links → *Convert to native* hands elements over to Lapin for good; the script no longer updates them.
- **A push is a reload.** The link is found by its file's path. Lite-STEP's GlobalIds are derived from each element's name and the project's, so a reloaded element is the same element to Lapin, and what you dimensioned or tagged there stays attached.
- **Several models in one project.** Each is its own link; two scripts in different folders never touch each other.
- **Your own work in Lapin is untouched**: what you draw there, views, sheets, dimensions.

### Parameters: editing the model from Lapin

A constant written with `param()` is a parameter:

```python
from lite_step import param

ROOF_SLAB_THICK = param(250, "mm", "Roof slab thickness")
```

`param()` returns the value unchanged, so the script reads as before. A push publishes each parameter to Lapin as a project parameter (Manage → Project information), labelled with its unit, in the group `Lite-STEP <script name>`. Change it there, and:

- `lite-step lapin pull model.py` writes the new value into the script, in that one line and nowhere else (comments and layout stay);
- `lite-step lapin push model.py --watch` does that by itself, then compiles and reloads, so the model in Lapin follows the parameter in a few seconds.

The script wins a conflict: a push overwrites a value changed in Lapin that was not pulled, and says so. A parameter whose value the script computes (`param(WIDTH * 2, ...)`) is not published. A whole number stays whole: 400.5 for a millimetre parameter is refused, not rounded. Lapin keeps a few keys for its own project fields (`NAME`, for one): such a parameter is reported and not published; rename the constant.

---

## 3b. Survey (`tools/survey`)

A library for checking a model against its sources: drawings, screenshots, photos. Every source gets a
camera, measurements are read from the source through that camera, and the model is drawn back onto the
source so a person can see it. It is a library first because the useful questions are rarely the ones a
fixed command foresaw: Heimdal (or any coding agent) writes short scripts on top of it.

```bash
pip install -r tools/survey/requirements.txt   # OpenCV; numpy comes with Lite-STEP
```

| Module | What it does |
| --- | --- |
| `camera` | `OrthoCamera` (`px = ax + k*s*u`, `py = c - s*v`, separate horizontal stretch `k`) and `PerspectiveCamera` (BCF eye, direction, up, vertical field of view); projection both ways; contract shapes |
| `fit` | `fit_ortho` (two control points or more; scale and stretch can be pinned for plates of one printed scale), `fit_perspective` (PnP over the field of view, four points or more; points that cannot pin a pose, such as a long model seen end-on, are refused with `FitError` saying why), `refine` (coordinate descent), `chamfer` (silhouette agreement) |
| `ink` | `ink_mask` (threshold, drop short strokes, close dotted members), `silhouette_profile` (widths per height in metres) |
| `overlay` | `draw_polyline` (model lines on a source), `agreement` (green both, red model only, blue source only, with the shares within tolerance), `background_mask` (a viewer screenshot's structure) |

```python
from tools.survey import fit_ortho, ink_mask, silhouette_profile
fit = fit_ortho(world_points, pixel_points, direction=(0, 1, 0), up=(0, 0, 1), image_w=w, image_h=h)
rows = silhouette_profile(ink_mask(gray, min_stroke_px=120), fit.camera, (-38.6, -35.6), (-2.0, 6.0))
```

Fit from control points first, then refine against the model: a silhouette-only search can settle in a
wrong pose. CPU only, no network. Tests: `lite_step/tests/test_tools_survey.py`.

### Taking pictures in

```bash
python -m tools.survey add --workdir . --picture files/view.png --kind viewer_screenshot --title "North face" --bcfv files/view.bcfv
python -m tools.survey add --workdir . --picture files/site.jpg --kind photo --title "Site" --points pts.json [--model output.ifc]
python -m tools.survey index --workdir .
```

`add` copies the picture into `survey/sources/` (the same bytes twice are one source), lists it in
`sources.json`, and fits a camera: a viewer screenshot by the BCF viewpoint it was taken from, anything else
from four or more control points (`[{"px": [x, y], "world": [x, y, z], "by": "heimdal"}]`). Every fit is a new
camera version in `cameras.json` carrying its evidence: `overlay` (the picture with the model's outline in
red, control points green where the picture has them, ringed where the camera puts them) and `agreement`
(share of model pixels within 2 px of the picture). A fit under its gate (80 % for a viewer screenshot, 4 px
mean for control points) is recorded as failed and leaves an `align` question in `survey/questions/`; the
camera is never nudged until it passes. Text and illustrative pictures are listed, not fitted. It prints the
answer for that picture as one JSON line. A photo also gates on its outline lying on the model's
(`outlineWithinPx`, holes closed, 85 %), and five or more control points are checked against each other first: one
that disagrees fails the fit and the question names it. A failed fit's `align` question carries up to three candidate poses (contract
survey-question 1.2: each a camera, its control points and an overlay, ranked by outline); `answer --question Q --choice
pose-k` freezes the one the person picked as the next camera version. Without `--choice` it freezes the camera the person set in Datum (`lite-step datum open --align Q`, survey-question 1.6) as method `person`, through the picture's gate (survey 1.8): outline and sky for a photo, the model's pixels on the structure otherwise; a camera that fails is kept failed and the question is asked again with the reason. `camera --source S --camera solved.json --seed seed.json --model-version N --reason ...` freezes a pose Heimdal's own script solved, as method `registration`; its gate is the model's own outline (spec C5, `--edges snapped`, the default): the photo's edge found along the compiled model's silhouette (`outline`'s smooth path) within `EDGE_GATE_PX` = 1.5 px at the median in the outline's worst direction (normals in four bins, so a sideways error on a mostly horizontal outline still shows), and the model not in clear sky; `--edges traced --trace T` measures a trace's sky, ground, shadow and contact points to the outline instead, `--edges mask` keeps the structure-mask gate. The record's `edgeGate` holds the figures per direction. `partials` writes one cropped shot per detail (a perspective
camera follows the crop: principal point; lens distortion is in the camera too), `ink` a photo's structure and
openings (class 5, sky seen through the structure). `index` writes `survey/index.json` (every file but an old `rounds/`, with
size and sha256): last, after the files are kept. Heimdal's instructions: `agents/heimdal/SKILL.md`.
Tests: `test_tools_survey_intake.py`.

A drawing (`elevation`, `section`, `plan`, `detail_plane`) is fitted **orthographic** with `--view` (`south` is
the south face, looking north; `north`, `east`, `west`, `top`, or `dx,dy,dz`): three control points, or two
with the drawing's scale pinned by `--px-per-m` (read off its scale bar or two datum ticks). Points are checked
against each other by leaving each out. `--crop x0,y0,x1,y1` takes in one figure of a sheet that holds several,
as a picture of its own (`survey/crops/`).

```bash
python -m tools.survey add --workdir . --picture sheet.png --crop 270,630,900,1160 --kind elevation \
    --title "South elevation" --view south --px-per-m 5.47 --points south-points.json
```

### Cameras from a reconstruction

```bash
python -m tools.survey cameras --workdir . (--colmap recon/sparse/0 | --transforms transforms.json) \
    --images recon/images --align align.json [--n 12] [--frames a.png,b.png]
```

Reads a COLMAP text model (`cameras.txt`, `images.txt`; camera models SIMPLE_PINHOLE, PINHOLE, SIMPLE_RADIAL,
RADIAL, OPENCV) or a Nerfstudio / instant-ngp `transforms.json` (OpenGL convention), and takes `--n` frames spread
around the structure (farthest-point over camera centres) in as photos with their cameras. A reconstruction's frame
is its own, so `--align` is required: `{"points": [{"recon", "world"}, ...]}` (three or more; solved by Umeyama,
gated at 100 mm or 0.5 % of the points' span, the worst pair named when it fails), `{"transform": {"scale",
"rotation", "translation"}}`, or `{"identity": true, "reason"}`. The gate is the alignment's; the model's outline
agreement is recorded with each overlay but does not fail a camera (a model that differs is what is about to be
measured). Images must be the size the reconstruction solved and have square pixels (undistort first). Workflows:
`agents/reconstruction/SKILL.md`. Tests: `test_tools_survey_recon.py`.

### Depth: what an outline cannot see

```bash
python -m tools.survey depth --workdir . --source FRAME --depth-map recon/dense/stereo/depth_maps/f001.png.geometric.bin [--scale S] [--ray] [--tol-mm 100]
```

For a frame taken in with `cameras`: the model's depth through its camera against the reconstruction's depth map
(COLMAP's `*.bin`, or a `.npy`), scaled to metres by the camera's alignment (or `--scale`), along the camera's axis
(COLMAP's convention) or along each ray (`--ray`). Per element it reports the median error over its pixels:
positive behind the measured surface, negative in front of it. An element whose median is beyond the tolerance is a
finding ("`slab:balcony` lies 505 mm in front of the surface the reconstruction measured"); a part that is right or a
few noisy pixels cannot make or hide one. Writes `survey/depth/{source}-v{camera}.json` and an overlay (red in front,
blue behind, grey within tolerance). Recesses, set-backs, courtyards and balconies sit inside an outline and need
this. Tests: `test_tools_survey_depth.py`.

### Layers and evidence scenes: showing a person how it was measured

```bash
python -m tools.survey layer --workdir . --id site-2026-11-28 --points recon/dense/fused.ply --align survey/scripts/align.json \
    [--frames all | --frames f0113,f0120] [--source-kind video|lidar|photos|other] [--tool "colmap + openmvs"]
python -m tools.survey scene --workdir . --id balcony-depth-r12 --spec survey/scripts/balcony.json \
    [--points recon/dense/fused.ply --align survey/scripts/align.json] [--frames f0113]
```

A viewer (the Ginnung native app) draws these; it prepares nothing itself. So the preparation happens here.

- **`layer`** writes `model/layers/<id>/`: the cloud as tiles a viewer can draw at once, the frames as thumbnails with their
  cameras (one `frames-<n>.json` and one `frames` item per picture: Datum shows a whole item when a view looks
  through one of its frames, so a shared item drew the other cameras across the photo), and `layer.json` with the
  alignment. The PLY is in the reconstruction's own frame (x y z; `red green blue`,
  `deviation_mm` and `confidence` are taken along when it has them). `--align` is the same file `cameras` takes, and its gate
  is recorded: a failed gate still writes the layer, and the viewer shows it as not aligned.
  - **Tiles:** an octree, each level adding points to the ones above, every tile at most 65,536 points, positions as 16-bit
    integers in the tile's own box (well under a millimetre), one gzip-wrapped `.npy` per array. A point is stored once, at
    the coarsest level whose grid has a free cell for it. The same input gives the same tiles and hashes.
  - **The tiles stay in the reconstruction's frame.** `layer.json` carries the transform to the model's, so a better
    alignment changes twelve numbers and no tile.
  - **`--frames`** takes the survey's sources that have a passed perspective camera (their latest version); a drawing's
    orthographic camera is not a frame. Frames alone, with no cloud, is a valid layer: the pictures stand where they were taken.
- **`scene`** writes `model/evidence/<id>/`: one claim with what is needed to see it. The spec file states the claim, the
  box and the measurements: `{title, sourceKind, claim: {text, refs, valueMm, toleranceMm, method, from: {tool, round,
  finding}}, box: {min, max}, measurements: [{id, from, to, evidenceMm, modelMm, label}], view? | viewDirection?, section?,
  layer?}`. The tool crops the cloud to the box, checks the record and writes it. **It measures nothing**: the numbers are
  the ones `depth` or `shape` reported, and the label is shown as written.
  - Small by rule: at most 250,000 points and 4 frames. More points inside the box is refused with the count: tighten the box.
  - A scene names the model commit it was measured on (`--model-commit`, else the working directory's `HEAD`).

Shapes: the `layers` contract, 1.0. Tests: `test_tools_survey_layers.py` (the contract's own fixtures, which the native
engine reads too).
### Edges: an outline in a photo, every way of seeing it

```bash
python -m tools.survey edges --image P [--out DIR] [--predict OUTLINE.json] [--band 20] [--window 8]
```

False colours and edge maps of one picture, and with `--predict` the model's outline searched (`tools/survey/edges.py`;
OpenCV, NumPy and SciPy only). Writes `false-colours.png` and `edges.png` (contact sheets), `edge-<map>.png` for
`colour` (Di Zenzo over Lab), `canny-1|2|4`, `log`, `texture` (a Gabor energy bank and the local spread, its gradient),
`shading` and `combined`; with `--predict` (`{"points", "normals", "closed"?}`, normals outward) `found.json`: per
point the offset along its normal where the picture's outline lies, chosen as one smooth path through every point's
evidence (`evidence_profiles` then `smooth_outline`: the colour gradient plus the texture's change of region, at most
0.5 px between neighbours, each pixel of change costing as much as the strongest evidence is worth). Measured against
L4's truth from a model 5 to 7 px off: against sky or ground 89-99 % within 1.5 px, a sphere in front of one of the
same pattern 93 % (all within 3 px), a drone view with the body's shadow edge beside its outline 55 %. Tests:
`test_tools_survey_edges.py`.

### Outline: the model's own outline against a photo

```bash
python -m tools.survey outline --ifc M.ifc --camera CAM.json --photo P --refs A,B --out DIR [--sensor auto] [--band 20] [--window 8]
```

The compiled model is sensed through the photo's solved camera (`look`: Datum, or the ray caster), each named element's
silhouette is taken as contours with outward normals, and the photo's edge is searched along every visible stretch with
`edges` (one smooth path per stretch). A stretch where something nearer stands just outside is that thing's edge and is
left out; one over the background or a farther element, a farther named one too, is kept. Writes `outline.json` (per
element: points, share within 1.5 and 3 px, median and largest offset, mean signed offset and its `side`; per point the
pixel, normal, offset + outward, found pixel and the found edge as a world place on its ray at the rim's depth; `trace`,
those places with their offsets for a slide's `trace`) and `outline-check.png`. On L4 photo-01 with the agent's fitted
model it read the ball at 54 % within 1.5 px, worst 8.5 px (the agent's own marks had said about 1 px); the dome 97 %.
Known limit: a lit rim making two edges a few pixels apart can hold the path on the inner one; read the check picture.
Tests: `test_tools_survey_outline.py`.

### Shape: a freeform mesh against a picture's outline

```bash
python -m tools.survey shape --workdir . --source ID [--elements statue] [--window u0,u1,v0,v1] [--band-m 0.25] [--tol-mm 100]
```

A fitted camera says where an element is; a sculpture is one element whose shape is wrong. `shape` compares
outlines through a source's passed camera: the picture's silhouette (a drawing's ink grown by `--close-m`,
flooded from the border, shrunk back, so its edge stays where it is drawn; a photo's not-sky) against the
ray caster's (only `--elements`, by canonical-name suffix, and their parts, when given). Per band of height it
writes each side's edge error in millimetres; runs off the same way become findings with the side in world
terms, the height range, the mean and largest error and the elements at the model's edge there; `missing` and
`extra` are heights one of them lacks entirely. Overall: `iou` and `contour` (mean, p90, max mm). Picture parts
more than 3 m from the model and lines as wide as the picture are left out and reported (`ignoredPictureM2`).
Writes `survey/shape/{source}-v{camera}.json` and an overlay (grey both, red only the model, blue only the
picture). Exact millimetres through an orthographic camera; through a perspective one, at the model's median
depth (`scaleNote`). Through an orthographic camera it also renders the opposite view and the two at right
angles, each centred on the picture's subject, and warns (`viewCheck.warning`) when the chosen view is clearly worse:
a drawing's title names the site's face, not the model's. Tests: `test_tools_survey_shape.py`.

### Visible parts: a smooth body, fitted in the factor graph

Model what the photos show, one part per visible stretch, and leave what is buried or hidden unknown. A part
(`tools/survey/parts.py`, node type `arc_part`) is the union of balls along a parabola through three centreline
points, its radius running from one end's to the other's, cut at the ground: 11 numbers, rounded ends. It is a
node of the factor graph like a camera, so the parts and the cameras are solved together with everything else
the cameras are held by (markers, a scale figure's corners, shadows, stations, the horizon).

| Factor type | Nodes | Measurement | For |
| --- | --- | --- | --- |
| `part_support` | part, camera | `{"dirs", "reach"}`: how far the part's blob reaches in each image direction (`parts.observed_support(pixels, parts.directions(16))`) | the first fit: needs no outline, only which blob is which part, and pulls from far away |
| `part_outline` | part, camera | `{"points"}`: traced outline pixels (a snapped trace, a person's line) | the last fit: each row is the point's distance to the part's outline, px |
| `horizon` | camera | `{"points", "earth"}`: pixels on the horizon | the camera's pitch and roll (`earth`: a real horizon, which dips with height) |
| `part_prior` | part | `{"value"}`: 11 numbers | a regulariser for what no photo shows (a buried end). Never counted as evidence; what it alone holds is named in `notDetermined` |
| `object_support` | `ground_pose`, camera | `{"template", "height", "dirs", "reach"}`: a thing of known shape standing on the ground (a scale figure, a car), its corners as a template and its blob's reach | the cameras and the scale. `ground_pose` is x, y, yaw (degrees) and height (m) |
| `linear` | one vector node | `{"A", "b"}`: `A v = b` | a known height, a gauge (say `kind="gauge"`), a regulariser (say `kind="regulariser"`) |
| `outline_line` | part, camera, `line_offset` | `{"points"}` thinned, one group: a `sky` / `ground` / `body` stretch (spec A5) | the limb: each row the point's `clearance` minus the line's offset |
| `ground_line` | part, camera, `line_offset` | the same, a `contact` stretch | where the part meets the ground: each pixel's ground point (z = 0) against the footprint (the circles the ground cuts from the balls), measured back in the photo (`parts.ground_gap`) |
| `shadow_line` | part, camera, `line_offset`, heading, clock, geo | the same and `"when"`, a `cast` stretch (survey-trace 2.1) | the edge of the shadow the part casts: a ground point whose line toward the sun grazes a ball (`parts.shadow_gap`); gives north and the clock |

A sphere has no type of its own (decided 2026-12-13): it is the one-ball `arc_part` (`parts.sphere`), held so by
`parts.add_one_ball` (a `linear` factor of kind `gauge`: its seven rows come off the unknowns, so the variance
factor stays honest). Seed a ball with `parts.cone_from_points` (its tangent cone from limb pixels) per photo and
`parts.ball_seed` (the cones' axes crossed); `parts.cone_vote` finds a cone with no trace (Canny edges voting, from
the L4 runs) for a seed only. Test: `test_tools_survey_curved_parts.py` (the ring and the shadow's edge at zero,
a wrong sun off, a ball and the heading back from a wrong start, the clock's derivative, error over sigma on
oracle lines).

```python
from tools.factorgraph import graph as G
from tools.survey import parts            # registers the node and factor types

g.add_node(G.Node("back", "arc_part", [], {"v": [x0, y0, z0, xm, ym, zm, x1, y1, z1, r0, r1]}))
g.add_factor(G.Factor("back@photo-03", "part_support", ["back", "photo-03"],
                      {"dirs": dirs.tolist(), "reach": reach.tolist()}, sigma, "mask photo-03", K=K,
                      kernel="huber", kind="uncalibrated"))
sol = G.solve(g, marquardt=True)          # the outline's error is not smooth: damp per variable
```

**A factor of your own** gets its Jacobians from `G.numeric_factor(err, node_types)`: `err(values)` returns the
residual, `node_types` names each node's type in order, and each node steps by its type (`G.STEPS`: a camera
1e-6 rad and 1e-5 m on its tangent, a clock 1 s, a heading or a place 1e-5 degrees, the built-in `sun_shadow`
factor's steps; any other type 1e-5, or the `step=` it was registered with). A clock stepped like a length
(1e-5 s) gives a zero derivative: the step sits at the rounding limit of the day count in `sun.position`.
`register_factor_type(name, lambda f: G.numeric_factor(err_of(f), [...]), dim)`. The saved graph keeps an array
measurement's shape (`G._plain`).

`parts.support`, `parts.clearance` (a pixel's distance to the outline) and `parts.surface_gap` (a 3D point's
distance to the skin) are exact for the balls: no rendering, no mesh. The sigma is yours to state: from a
calibration of the tracing (`snap_calibration.json` per edge kind), or `kind="uncalibrated"`. The solve names
each family's chi-squared per row, so a wrong sigma shows.

A standing object seen only by its outline can settle turned the wrong way (a box looks alike from two sides),
and the scale goes with it: on the test scene a figure 77 degrees off left the model 4% too long. Start it at a
few yaws (every 45 or 90 degrees) and keep the solve whose `object_support` chi-squared per row is lowest (0.7
against 2.3 and 6.8 there), or give its shadow.

Which blob is which part decides more than any fit: a crest given to the wrong part cost 14 px on one photo of
the test scene, and no solve recovers from it. `parts.assign(part_values, R, c, K, blobs)` checks a photo: it
scores every way of giving the blobs, in their order along the picture, to the parts in their order along the
body (two blobs may be one part, parts may be hidden, the body may run either way), fitting the photo's camera
again for each, and returns them best first. Give it the parts as fitted from the other photos. On that photo it
put the right assignment first at 3.4 px, the next at 8.6 px and the one first made at 14.2 px. Where the best
few are close (a poor mask: 14.6, 14.9, 15.2 px on another photo), it is not decided: fix the mask or ask.

`parts.solid(values)` is a part above the ground as one closed mesh, and `parts.lite_step_mesh(values)` the same as
a Lite-STEP `Mesh` for the model script.

Tests: `test_tools_survey_parts.py`.

**A line in the graph** (spec A5). A drawn or traced stretch of outline is one line, and its points share an error:
a node `line_offset` (px, how far the whole line sits off the edge), a factor `outline_line` on the part, the camera
and that offset (one row per kept point, the point's clearance minus the offset, the source's `sigmaPointPx`; the
rows of a line are one group, so the robust weight and the 99% gate act on the line), and `line_offset_prior` (the
source's `biasPx` and `sigmaLinePx`). A line gives one row per `correlationPx` of its length (40 px drawn, 20 px
snapped), never fewer than two. The figures are the defaults in `source_calibration.json`, or the agent's own
(`sigma=` and `sigma_reason=` on `add_line`, `sigmas=` table on `add_snapped`); both factors record `sigmaFrom`
(`calibration` or `agent`, with the reason) and return the row for the result's `sigmas`. A factor is
`measurement` only when its source is measured and the agent did not set its sigma, else `uncalibrated`. Every factor names its trace file, stretch id and drawing in
`derived_from`.

```python
from tools.survey import parts, trace
sn = trace.snap(image, trace_doc)                                      # the A3 rule picks each stretch's source
out = parts.add_snapped(g, sn, parts={"hump-2": "hump2"}, camera="cam-03", K=K,
                        trace_file="survey/traces/photo-03.json", far_px={"drawn": 40, "snapped": 26})
out["lines"]     # per line: factor, offset node, rows before and after thinning
out["unused"]    # lines far from every part, in the trace contract's shape
parts.add_point(g, feature, camera="cam-03", point="tip", K=K, trace_file=...)  # a typed point no tool measures
```

Counted as independent points (the model before), a line shifted 2 px as a whole pulls the shape about six of its own
sigmas off (a squared distance of 38 in its covariance) and doubling the points shrinks the stated covariance; as a line, the offset takes the shift up, the
shape stays within its sigma and the covariance holds. Tests: `test_tools_survey_lines.py`.

### Curved bodies: trace, seed, wriggle

A curved or freeform body has no corner to point at: only its outline. One long body followed through the
ground, where the parts above are not enough: its model is a tube (a sphere swept along
a centreline, `tools/survey/tube.py`) fitted until the tube's own outline lies on the photos' edges.

```bash
python -m tools.survey person --photo P --drawing photo-NN-outline.png --out DIR     # a person's drawing, as lines
python -m tools.survey trace --image P --trace trace.json --out DIR                  # snapped.json, trace-check.png
python -m tools.survey seed --cameras C.json --snapped DIR --order tail,body,head --out seed.json
python -m tools.survey wriggle --cameras C.json --snapped DIR --tube seed.json --out DIR
python -m tools.survey wriggle-deck --wriggle DIR --evidence E.json --ifc M.ifc --refs NAME --deck DIR
```

- **Trace** (`trace.py`): the outline is traced by eye on each photo, in stretches, each with its owner (a part of
  the body) and its kind: what lies beyond the edge (`sky`, `ground`, `shadow`, `body`), the `contact` with the
  ground, or `unsure`. The trace file is the contract `survey-trace` 2.0 (infrastructure
  `contracts/survey-trace/`): every stretch names its `source` (`person` or `agent`; an old file without one is
  the agent's), an `id`, and for an agent optionally `by` (the model; no sigma is looked up by it). Labels and
  corner hints (`"kind": "corner"` with the two stretch ids of its `edges`) go in `features`. Typed input lives in
  the trace record, never in a script. One method snaps every stretch to the photo's edge (`snap-1b`: edge
  evidence across the trace's normal, a smooth path through it, twice, each point then moved to the peak of the
  unclipped colour gradient within 3 px, to a fraction of a pixel; `snap-1` without that step found an ideal step
  1.5 px off, always to one side). The method's error per kind is measured,
  not chosen: `snap_calibration.json`, written by `tools/factortest/calibrate_snap.py` from scenes whose truth is
  known.
- **Which source measures a stretch** (the A3 rule, `trace.py`'s docstring): where the snap is calibrated for the
  kind and agrees with the line, the snapped edge; where it cannot measure the kind (`shadow`, `body`), the line
  with its source's sigma; where a person's line and the snap disagree (a run of points beyond three combined
  sigmas), the person's line, flagged `disagrees` and drawn red in `trace-check.png`; where an agent's line and the
  snap disagree, nothing until the agent has looked: it fixes the trace or keeps its line with `"measure": "line"`
  and a `reason`, and the line enters with the agent's sigma. `unsure` enters nothing. One stretch gives one
  measurement; the other source is recorded as agreeing or disagreeing, two lines over the same outline of one
  owner included (D7: the person's, else the first listed, enters; the other's stretch records `coveredBy`). A
  point where the snap found no edge or stopped at its band's edge counts as disagreeing (`beyond_reach`), so a
  line with a wide sigma can still disagree. The tool writes `unused` (what did not enter, and why) into the trace
  file.
- **Sigma per source** (`sources.py`, `source_calibration.json`): per source (`person`, `agent`, `snap`) and kind,
  the bias, how far a whole line sits off (`sigmaLinePx`), the scatter about the line (`sigmaPointPx`), the length
  over which errors move together (`correlationPx`) and the outlier share, with `status` (`measured`,
  `provisional`, `set`). One `person` entry whoever draws, one `agent` entry whatever model. These are the tools'
  defaults, not a gate (spec D4): the agent may set any sigma with a one-line reason (`sources.resolve`,
  `check_sigmas`, `pick`); one set without a reason is refused, and so is a sigma for `agent` or `detector` at or
  below a person's of the same kind (the snap is exempt), checked where the factor is built. A person's: 0.89 / 0.90 px over 40 px,
  provisional (one person, a test seed). An agent's: 2.0 / 3.0 px, set. The snap's per-point figures are read from
  `snap_calibration.json`. `python tools/factortest/calibrate_sources.py <render sets> --lines <traces>` measures a
  source's lines against a render set's true outline and writes the file.
- **A corner from two edges** (`corners.py`, method `corner-1`, spec B1): for each `corner` feature, along each of
  its two stretches (leaving out 5 px at each end) the photo is read 6 px either side; the edge's colour change is
  one direction in Lab along the whole edge, and each sample's transition is the peak of that change nearest the
  trace (a body over its own shadow has two edges of one polarity). A line is fitted, dropping points beyond 5,
  2, 1, then 0.8 px; the corner is where the two lines cross. Refused, with the reason: lines under 15 degrees
  apart, an edge with under 18 px of support, or one whose fit keeps under 70% of its samples (not one line in
  the strip). The corners of one photo share their edges' errors: one joint covariance, one `corner_group` factor
  (`corners.add`; `corners.as_group` for `tools/factorgraph/observed.py`'s `groups`). A refused corner enters as
  the typed hint (`parts.add_point`). `corner_calibration.json` (`python -m tools.survey corners --calibrate
  <L1 render sets>`, seeds 0 to 2, a simulated rough trace): 0.20 px RMS over 147 corners, its covariance scaled
  x 5.6 to make error over sigma 1; unchanged on seeds 3 to 9 (360 corners, 1.1% beyond 1 px, error over sigma
  0.72) and on the run-4 L1 photos (0.23 px RMS).
- **A naming aid: edge-match** (`edgematch.py`, `python -m tools.survey edgematch`): when a photo cannot be named by
  eye (which ledge is which level, which corner is which), a cross-entropy search for the cameras under which the
  model's edges, drawn by Datum, lie on the photo's (crease mode), or under which the model's drawing fills what
  the photo does not show as sky (sky mode, for a building on a clear sky: the cost is about the outline's mean
  offset in pixels). It draws the model's named points over the photo through the best camera and says when two
  far starts end nearly as well (`ambiguous`). Not evidence: the agent places what it sees in `trace.json`, and the
  pose never enters the graph. On a busy city background, crease mode is biased in scale (a model shrunk into the
  busiest edges, or grown over the city's with `boxPx`); prefer sky mode where the sky is clear.
- **The horizon** (`horizon.py`, method `horizon-1`, spec B3): in each column of the picture's left and right
  12%, the first row where the grey picture changes by more than four times the sky's own change (at least 3 of
  255); a line through them, columns beyond 6 px dropped. One `horizon_line` factor per photo (two rows: the
  offset and the tilt, the calibrated bias taken off) through `parts.horizon_error`. `horizon_calibration.json`
  per ground, seeds 0 to 2: `endless` (the tube scene: the line is the horizon; 0.05 px, 19% of photos off where a
  body stands in a margin) and `ends` (L1, L3: a 120 m ground, its far edge 27.8 px below the horizon, offset
  sigma 3.4 px, tilt 1.8 px). Unchanged on seeds 3 to 9: 27.0 / 3.5 / 1.5 px over 112 photos.
- **Edge points to parts** (`parts.assign_points`, spec B7): each point to the part whose predicted edge of its
  kind is nearest (`parts.edge_gap`), within `parts.GATE_PX` (26 px snapped or detected, 40 px drawn; L7's); a
  stretch's `owner` overrides the choice; a point beyond the gate is unused with its distance.
- **The scale figure** (B4) needs no code: trace it, snap it, `parts.observed_support` of the snapped pixels is the
  `object_support` factor's reach.
- **A person's drawing** (`person.py`): lines drawn on a copy of the photo (`photo-NN-outline.png`, same size)
  are read back as ordered lines, to go into the trace as stretches with `"source": "person"` (and the drawing in
  `drawing`). `person_sigma` measures a person's lines against the snapped edge where the snap is calibrated; with
  too few such points it is the person's figure in `source_calibration.json`.
- **Seed** (`hull.py`): the visual hull of the traced outlines, carved coarse then fine inside the ground
  contacts' box; a smooth centreline through each part in order, dipping under the ground between parts.
- **Wriggle** (`wriggle.py`): one factor per snapped point (its kind's sigma and bias, Huber), the shape's
  smoothness and spacing as priors. The cameras are held: an outline cannot place a camera, so they come from
  the camera step, and a photo whose error per point stays far above the others' is flagged `suspectCamera`. The stop rule adds a control
  point where the outline is worst, or doubles the radius knots, and keeps a change only when it pays for its
  parameters (chi2 down by more than 2 per parameter); a change that improves one part may run two rounds on
  trial before the total must follow. It stops after two rounds without a kept change.
- **The check** (`curved.py`, `wriggle-deck`): every photo with the model's outline and the traced edges, for the
  rubber-ducky review. The outline gate (`overlay.outline_agreement`) counts only the photo's outline within
  25 px of the model's: the horizon and a wide textured ground are not the model's to explain.

Tests: `test_tools_survey_trace_wriggle.py`, `test_tools_survey_corners.py`, `test_tools_survey_horizon_assign.py`, `test_tools_survey_edgematch.py`, `test_tools_survey_sources.py` (the contract's fixtures, one test per
row of the A3 rule, the calibration's load rules).

### Corrections: a person's input from Datum

In Datum's correction workspace a person clicks points on a photo over the model (or on the model alone) and may
write a comment; Submit writes `survey/corrections/<id>.json` (contract `repo-files`, `correction.schema.json`)
with a picture of what they saw. `tools/survey/corrections.py` reads them:

```bash
python -m tools.survey corrections [--workdir DIR] [--all]                      # those not yet used; exit 3 when a file is refused
python -m tools.survey corrections --as-trace ID --owner PART --kind sky --out stretch.json
python -m tools.survey corrections --use ID --round N
```

Datum saves a correction in the project it has open. When that is a deck repository inside the working folder
(`handoff/L7/deck`), the listing from the working folder is empty and says so under `elsewhere`: each such
project's folder with its count of new and used corrections, to be read with `--workdir`.

A correction 1.8 (contract `repo-files` 1.10; a 1.7 file reads as before) also says what the person looked
through and where they stood. The listing shows the `camera`: `orthographic` with its scale (a plan or an
elevation), the picture's `projection`, the solve it came from, the field of view the person set, and the point
chosen on a path. It shows each point's `zoom` and `covPx`, and the `places`. In Python:

```python
from tools.survey import corrections as C
C.point_cov(point)                       # sigma² J Jᵀ in picture px², J the view's screenToPicture; None without it
C.place_factors(doc, "cam-01")           # places as place_region factors on the camera's centre: 1 m square, 0-3 m up
C.path_point(candidate, doc["camera"]["pathFocalPx"])  # the pose on the candidate's path, interpolated in log f
C.on_path(doc, cameras)                  # the whole correction read back as a point on its solve's path (cameras.json)
```

`on_path` finds the solve the correction names (`camera.from`), takes the pose at `pathFocalPx`, and refuses a
camera that does not stand there (5 mm, 1e-4 rad). Datum writes the camera it showed at that place
(native-control 0.52), and the test `PathRoundTrip` reads a pair Datum's own engine test wrote.

A place is where the camera stood: a region on its centre, never a pixel. A point's sigma comes only from the
view's mapping, which only Datum knows at the click. The zoom alone gives none.

### A person's marks in the graph

`tools/factorgraph/person.py` puts a person's points into the factor graph that already holds the cameras and the
parts (`tools.survey.parts`), so one solve weighs them with everything else:

```python
from tools.factorgraph import graph as G, person
who = person.owner(g, "cam-01", K, px)                      # parts by outline distance; who[0]["clear"]
m = person.mark(g, id="mark-01", part=who[0]["part"], camera="cam-01", K=K, points=pts,
                sigma=2.0, source="person: a click in Datum", correction=cid)
gone = person.set_aside(g, m.id)                            # detected rows the mark contradicts, now off, on record
after = G.solve(g, marquardt=True)
ch = person.changes(before.residuals, after.residuals)      # ch["worse"], ch["better"], ch["ok"]
```

`set_aside` looks only at detected `part_outline` and `part_support` factors on the mark's own part and camera:
an outline point beside the click (within 60 px along the outline) and more than 3 of its sigmas off it, and a
reach that falls more than 3 sigmas short of the click in its own direction. They move to a factor
`<id>~set-aside:<mark>` that is not enabled. Evidence from a person is never set aside by another person's
mark. Test: `test_factorgraph_person.py` (a hump detected 0.9 m low in two of three photos; left in, the wrong
rows hold it down; set aside, the crest is within 0.3 m and the part nobody marked does not move).

A detected edge's sigma: say `definition` (`clear`, `soft`, `camouflaged`) and `form` (`angled`, `smooth`) on each
stretch of a trace; `tools.survey trace` multiplies the calibrated sigma by `trace.HEURISTIC_SIGMA` and marks the
row `heuristic`.

The file records no meaning: what a point says is the agent's to infer from the points, the comment, the picture
and the model. `--as-trace` is for points read as a photo's true edge (a person's stretch of a trace); a captured
screen is a picture of the model and is never a trace. A file that breaks its contract is listed under `refused`
with the place and the reason. Tests: `test_tools_survey_corrections.py`, against the contract's own fixtures.

### A solved graph as a page

```bash
python -m tools.factorgraph.report handoff/ESB/round3/graph.json --photos handoff/ESB/round3/frames --out review/graph.html
python -m tools.factorgraph.report handoff/ESB/round3 --out review/graph.html   # a folder holding one graph.json
```

`tools/factorgraph/report.py` solves a factor-graph 1.0 document and writes one HTML page of what the solve says,
with no prose. The page holds:

- the nodes, with solved values and sigmas;
- the graph: model nodes on the left, cameras on the right, global nodes below, and the factors between them. Click
  a node or factor for its rows; hover a camera for its photo (`--photos`, named as the camera id ends);
- each family's rows, sigmas, Huber k and rms;
- the weight of a row against the strongest in its unit;
- what the robust kernel softened;
- each prior's stated sigma against the solved one;
- the misfit by family and by camera;
- every value's move from its start, in sigmas.

It is made when a person asks for it, not on every round.

The input is checked first. When it cannot be drawn, the page says only that, with why, and the command exits 1.
That happens for a file that is not a graph (an agent's `result.json` is a summary, not a graph), a graph that
breaks the contract, a graph with no enabled factor, and a solve that fails. A graph that solves but is suspect
is drawn with its findings listed at the top. Suspect means:

- the solve did not converge, or gives no sigmas;
- the variance factor is above 10;
- a node is tied by no factor, or a camera has no pixel row;
- a family of at least 8 non-prior rows fits within 0.05 sigma. No measurement fits that well; such rows are most
  likely the solve's own reprojection.

Test: `test_tools_factorgraph_report.py`.

### A video run in the graph: one tie for all its frames

A SLAM or multi-view pass gives a run's cameras in a frame and scale of its own: close to each other, loosely
placed on the site. `tools/factorgraph/runs.py` puts that in the factor graph as it is:

```python
from tools.factorgraph import graph as G, runs
keep = runs.pick_frames(centres, forwards, 12, target=subject_centre, min_deg=5)   # frames that add a direction
check = runs.held_out(centres, forwards, keep, 4, target=subject_centre)          # [(frame, degrees to the nearest used)]
cams = runs.add_run(graph, "main", {"R": R, "t": t, "scale": s}, [frames[i] for i in keep],
                    tie_sigmas=runs.tie_sigma(pos_resid_m, rot_resid_deg, extent_m, shared_frames),
                    member_sigma=(rot_rad, pos_m), source="cameras/alignment.json")
```

- `run_tie` (node, 7 numbers): site = scale x Exp(w) x run + t. `run_prior` holds it where the alignment put it,
  with `tie_sigma` from that alignment's own residuals and extent (never divided by the frame count: neighbouring
  frames share their error).
- `run_member` (factor: tie, camera): a frame's camera sits where the tie puts the run's own camera, to within
  the run's internal error. `add_run` returns the camera node ids (`<run>/<frame>`); every photo factor
  (`reprojection`, `part_outline`, `horizon`) hangs on them as on a still's camera.
- `run_point` (factor: tie, point): a point of the run's cloud is a named point of the graph.

Twenty frames are twenty views of the shape and one statement about where the run is. Tests:
`test_factorgraph_runs.py` (the frames move the one tie; they stay a run wherever it goes; one prior per run; a
cloud's points follow the tie).

### The graph as a file, and what a solve knows of each camera (contracts)

Two contracts in infrastructure `contracts/` fix the shapes, with copies in `tools/factorgraph/contracts/`.

- **`factor-graph` 1.1** (`tools/factorgraph/document.py`; 1.0 documents still read) lists every node and factor type the graph may hold,
  with its shape, its nodes in order and whether it needs K. `to_document(graph)` writes it with every factor's
  `kind` spelled out, and `from_document(doc)` reads it back with the same evidence hash. Write `graph.json`
  beside each solve's result. A type registered in a script and not listed in the contract is refused on the way
  out, and `document.unlisted_types()` names it. To add a type, add it to the contract first (a minor version,
  with a fixture).
- **`camera-evidence` 1.1** (`tools/factorgraph/cameras.py`; 1.0 still read) is one `camera-evidence.json` per photo set (the old name `cameras.json` is read for one version, with a warning; `cameras.json` is the published cameras). Per photo it
  holds:
  - `lens`, or `lensMissing` with why;
  - `positions`, each graded `device`, `pin`, `station` or `reading`, with its source, and with `unusedWhy`
    when not used;
  - `height`, with its source.

  `cameras.intrinsics(doc, photo)` gives K. `cameras.add(graph, doc, photo, camera=...)` adds a `camera_geo`
  factor per used position (a `device` fix as a measurement, the rest uncalibrated) and a `camera_height` factor.
- **`lenses.lens(exif, original_size, working_size)`** gives the `lens` entry by three rules: the body's spec
  sheet, EXIF `FocalPlaneXResolution`, or the 35 mm equivalent. It also gives `frame`:
  - `full`;
  - `crop`;
  - `crop-or-resize`: one shrink factor, so the size cannot tell. It also gives the resized focal; let evidence
    decide which is right.
- **`levels.py`** frees a model level's height. `levels.free(graph, level, sigma, source)` and
  `levels.corner(graph, point, level, xyz, plan_sigma, source)` keep each corner's plan place and move the
  level's corners together by one `level_offset`.

```python
from tools.factorgraph import cameras, document, levels
doc = cameras.load("survey/camera-evidence.json")      # or the folder
K = cameras.intrinsics(doc, "v12")
cameras.add(graph, doc, "v12", camera="cam/v12")
document.write(graph, out / "graph.json", about="round 3")
```

Tests: `test_tools_factorgraph_contracts.py` (the fixtures both ways, the copies against an infrastructure
checkout, every registered type listed, the round trip, a freed level found at 2 m, camera evidence as factors,
the lens rules).

### The staged alignment's evidence (factor-graph 1.1)

`tools/factorgraph/staged.py` registers the evidence of the staged alignment spec's stages 1 and 2; `graph.solve`
holds the rest:

- **`place_region`**: the camera centre's distance to a region, 0 inside, metres. Shapes `sphere` (two numbers in
  its centre: a horizontal distance), `z_band`, `polygon` (extruded), `surface` and `excluded` (the last two read
  a `standing` layer, contract `layers` 1.7: `staged.load_standing(path, name=...)` before the solve; a factor
  naming one that is not loaded is refused). In `frame: "geo"` the nodes are camera, heading, geo.
- **`line_of_sight`**: per measured point, how deep the line from the camera runs inside geometry. Only complete,
  standing, opaque, verified geometry cuts; the rest weighs a tenth (`SHADE_SIGMA_FACTOR`).
- **Placing evidence counts once per source:** `place_region`s on one camera with the same `provenance` say one
  thing. The most specific holds (shape, size, sigma); the rest are left out of the solve, and their rows say
  `combinedInto`. Name the source itself in `provenance` (`caption: Top of the Rock`), not its kind.
- **`rotation_prior`**: heading, pitch, roll as XMP GPano reads them (`staged.view_angles(R)`); from true north
  through the heading node in `frame: "geo"`. `cameras.add` makes one from a photo's `direction`.
- **`stated_pose`** on a **`source_frame`** (7 numbers, as a run's tie): a viewer's saved camera in its own frame.
- **`focal_prior`**: a calibration it names becomes an unknown, its focal length; the reprojections through that
  calibration follow it (`solution.estimates[cal]["focalPx"]`). Only reprojections do yet: any other factor
  through a free calibration is refused.
- **Choices**: `choice` nodes live in `graph.choices`; a factor's `when` names the assignment it holds under.
  `G.solve(graph, assignment={choice: value})` solves one hypothesis; a graph with `when` factors and no
  assignment is refused.

`tools/cameras/solution.py` checks a camera's `solution` and the `hypotheses` file (contract `cameras` 1.1), gives
stable ids (`hypothesis_id`, `candidate_id`) and appends to `survey/hypotheses.json`, never rewriting it.

Test: `test_tools_factorgraph_staged.py` (the contracts' fixtures and gaps, each region shape, a wrong pin that
weighs little, line of sight cut and shaded, GPano angles, a viewer's frame solved from its saved cameras, a focal
length 8 % off found in a deep scene, a solve per hypothesis).

### Stage 1 and the answer: paths, candidates, hypotheses, the four outcomes

`tools/factorgraph/alignment.py` decides what to solve and reads the answers. Every solve is `graph.solve`.

```python
path = alignment.focal_path(graph, "cam")                       # stage 1 for a pinhole: the fit along log f
out = alignment.align(graph, round="round-3", solve_version=7, previous=old_records)
out.solutions["cam"]        # a cameras 1.1 solution, validated: status, candidates, path, prior sensitivity
solution.append_hypotheses(survey / "hypotheses.json", out.records)
```

- **Path:**
  - Each sample pins the focal length with a tight `focal_prior`. The evidence's own focal priors are left out, since
    EXIF shades a path and never cuts it; they become the path's `likely` stretches.
  - Steps are 1 % in f, each starting from the last sample's answer.
  - It starts at FOV 5–100° and widens while the fit is still significant.
  - The path ends:
    - at `evidence`, where the fit is half the 99.9 % chi-square quantile (one degree of freedom) above its minimum;
    - at `computational`, at FOV 0.1° or 170°, or at 1000× the scene's size;
    - at `infinite` with an `orthographic` asymptote, when the fit stays flat over a doubling of f and the distance
      doubles with it.
- **Hypotheses:**
  - Every assignment of the choices that `when` factors name is solved whole.
  - The log mass is log prior − cost − Σ log σ of its own factors + ½ log det C, a Laplace approximation over the
    observed directions. A region prior is flat inside its region, so the masses compare only between hypotheses that
    leave as many directions free; otherwise the weight is null and `support` (the cost difference) decides.
  - A hypothesis below 1/1000 of the best, or past 32, is `dormant`. One whose cameras agree with an active one's
    within their sigmas is `merged` into it.
  - An id is a hash of the assignment and its `when` factors, so a hypothesis that comes back keeps its id. Its
    earlier records are its history.
- **Candidates:**
  - A candidate is a `path` when its focal length's 95 % interval along the path is wider than log 1.1 or the path
    does not end by evidence. Otherwise it is a `point`, or a `region` when free directions remain.
  - Free and observable directions come from the camera's marginal information in rad, m and log f, against the
    bounds 0.1 rad, 10 % of the scene and log 1.1.
  - Each deciding prior (`focal_prior`, `place_region`, `rotation_prior`, `stated_pose`, `heading_prior`) is
    re-solved without, and reported as `small`, `changed` or `unbounded`; so are `camera_geo` and `camera_height`.
- **Outcome**, checked in this order:
  - `non-converged`: the solver's cap, a computational path end, or the hypothesis cap;
  - `inconsistent`: the best hypothesis's chi-square above its 99.9 % quantile, naming the largest standardised
    residuals;
  - `converged-point`: one point candidate with at least 95 % of the weight;
  - otherwise `converged-set`.

Cameras other than a plain pinhole are solved through the camera model itself (`tools/cameras/model.py`):

- fisheyes (each model), equirectangular, orthographic;
- Brown-Conrady and Kannala-Brandt distortion;
- turned, mirrored and warped pictures.

Their reprojections carry no `K` (`document` refuses one typed in) and `graph.built` projects through
`graph._reprojection_model_fn`. A free focal length scales `focalPx`, or an orthographic camera's `pixelsPerMetre`.
An equirectangular picture's horizontal error is taken the short way round its seam.

A fisheye's path walks its own domain: `FISHEYE_FOV_START`, 100–220 degrees across the width, through
`_fov_focal(width, fov, projection)`. An equirectangular or orthographic picture walks no path. A reprojection's pixel outside its picture (`sizePx`, `maskPx`) is
refused when it is added (`graph.picture_holds`). `stage3.compare_projections` solves a calibration's pictures under
several projections and scores each in pixels and in angles. A projection the
lens may have is a `choice` whose values hold each picture's rows through a calibration of that projection: one
choice for the lens, so no hypothesis gives two pictures different projections.

Test: `test_tools_factorgraph_projections.py` covers spec tests 10, 11, 12, 13, 24 and 30. The contract test reprojects every
golden camera through the solve's factor.

Stage 3 (`tools/factorgraph/stage3.py`) tests a free calibration's unknowns beyond its focal length, in the
order `principalPoint`, `aspect`, `distortion` (Brown-Conrady k1, k2). They are `graph.intrinsics[cal]`, solved as a
second node, `intrinsics_id(cal)`. `align` runs it under the first assignment when the calibration's pixel rows fit
worse than `ASKS` (2.0) chi-squared per row; `stage3_tests=True` always runs it, `False` never.

An unknown is kept when both hold:

- its BIC difference is below -2;
- with 48 or more pixel rows, the picture's quadrants held out in turn cost less with it.

Each test lands in the candidate's `cameraModel.tested`, and what is kept in `kept` and the solution's `calibration`.

When the named unknowns leave the pixels still asking, `projective` is tried: the effective projective camera. A warp
on a camera with free rotation and focal length is again a pinhole with an upper-triangular K (RQ), so it is 4
identifiable numbers: the principal point, the aspect and the skew. It takes in a kept principal point and aspect.
Its skew is written as a `warp` op on `imageGeometry`. The candidate marginalises the rotation and log f out
(`alignment.split_free`), so they come back `free` with no range: which split is the physical one is not known.

Not yet built:

- a path split by a jump in the pose;
- an orthographic camera's search along its view;
- the `split` sensitivity.

`line_of_sight` is slow under LM, since its error is not smooth: a camera escaping a cut crawls. Cap the iterations
when a hypothesis only needs to fall away.

Stage 3 runs on the evidence every hypothesis shares (no factor under a `when`), before the hypotheses are solved.
A hypothesis turned away for a misfit the kept unknowns explain comes back when stages 1 and 2 run again.

Test: `test_tools_factorgraph_stage3.py` covers spec test 8 (a perspective-corrected photo: the principal point kept,
distortion turned away, the true deck back), test 21 (the same photo cropped), tests 9 and 22 (a general warp) and
distortion.

Test: `test_tools_factorgraph_alignment.py` covers spec tests 1, 2, 20, 23, 27, 29 and 31, plus id stability:

- a deep scene's point;
- a flat scene's path;
- a head-on facade's infinite end;
- inconsistent and non-converged;
- coupled cameras giving two joint hypotheses, not four;
- a dormant deck coming back with its id;
- two readings merged.

### A cloud as few honest samples

`tools/survey/cloud.py`: `read_ply`, then `surface_samples(points, cell_m=...)` gives one row per plan cell: the
upper skin's height, its scatter as sigma (with a floor), the point count and `layers` (more than one: the cell
holds the skin and something under or behind it). `to_run` takes site points back to their run's frame for
`run_point` factors. A factor made from these rows is `kind="uncalibrated"`: the floor and the layering gap are
not calibrated against a known scene. Tests: `test_tools_survey_cloud.py`.

### The sun as latitude, declination and hour angle (factor-graph 1.1, camera-evidence 1.2)

`tools/factorgraph/sky.py` writes the sun as spherical astronomy does, so a shadow says what it can without a
place, a date or a clock (staged spec, "Sun and time"). Its nodes:

- `latitude`, one per project;
- `declination`, one per day;
- `hour_angle`, one per photo.

Its factors:

- `sun_angles`: a `sun` node's azimuth and elevation from (φ, δ, h);
- `hour_clock`: h from a clock's reading, its error and the longitude, with the equation of time;
- `geo_latitude`, `declination_prior` (a date, or degrees), `latitude_prior`;
- `clock_link`: one body's clock across a session change.

Shadows reach the `sun` node through `sun_direction`, with the heading. `sun.py` gives `declination(date)`,
`equation_of_time`, `hour_angle(longitude, when, clock)` (the same angle `position` uses) and `angles(φ, δ, h)`.
`dates_for(δ, year)` gives the two dates one declination stands for.

The photo's time comes from EXIF:

- `tools/cameras/exif.taken(exif)` reads `taken` (camera-evidence 1.2): the clock as read, the offset and where it
  came from, the GPS time, the kind of clock, the body.
- `exif.sessions(taken)` splits a body's photos at the change points: a gap of a day, a GPS jump of 100 km, an
  offset change, a clock running backwards.
- `sky.add_time(graph, taken, sessions)` builds the clocks.
  - Each session's clock gets a `choice` of whole-hour candidates, each a `clock_prior` whose sigma is the clock
    kind's drift: phone 1 s, camera 300 s.
  - A later session gets `clock_link` candidates to the one before.
  - Each photo gets its hour angle, and each local date its declination.

What cannot be told apart stays as candidates:

- **The latitude** comes out as a profile, `sky.latitude_interval(graph, assignment=...)`, not one number with a
  sigma. The latitude is held every 2 degrees, each declination kept within the year's ±23.44. The interval is
  within the 95 % level, and `north` and `south` say which hemispheres it keeps. Two photos at different times keep
  one hemisphere; one photo keeps both.
- **A whole-hour clock error and the longitude** trade at 15 degrees an hour until the longitude is held.

Test: `test_tools_factorgraph_sky.py` covers spec tests 14–16, plus EXIF times into sessions and clocks.

### Skyline: a photo's sky edge, how clear it is, and a camera from it

```bash
python -m tools.survey skyline --image P [--model output.ifc] [--eye 1.2,3.0] --out DIR
```

Writes `skyline.json` (the skyline's points, each `clear`, `soft` or `camouflaged` by the colour step across it:
the words a trace's `definition` uses) and `skyline-check.png`. `separable` is false when the picture's top is
not sky or the sky ran through a faint horizon to the picture's foot (`leaked`): then trace by eye or ask.
A body as pale as its sky lets the sky through. When that body has fine detail (window bands, joints), the "sky" just
above the skyline is rougher than the open sky at the top: those columns are `paleAbove` and `camouflaged`, and
over `PALE_MAX` (15%) of them make the photo not `separable` (`paleShare`). A smooth pale shell is still not
detected: look at the check picture before any use.

With `--model`, a level camera is searched whose skyline of the model matches the photo's (bearing, eye
height within `--eye`, distance, pan, vertical shift, focal length; a grid of 7,200 cameras, the best refined).
The best four are then refined once more as tilted cameras (pitch and roll free, no lens shift: a phone held up or
turned, a drone looking down), kept only when the cost falls under `TILT_GAIN` (0.8) of the level one's; the
result says `"model": "level"` or `"tilted"` and gives `levelCost`.
For a photo nobody placed: a first camera, before points or an outline refine it. Known cameras come back
within about 2 degrees of bearing; distance and focal length trade against each other. `runnerUp` near 1 means
another camera fits as well. It is never a measure of the model: a free camera hides the model's error.
Tests: `test_tools_survey_skyline.py`.

### Sensing: the scene, the ray caster and Datum

| Module | What it does |
| --- | --- |
| `scene` | the model as triangles per element (ifcopenshell), with the aggregation tree; cached |
| `raycast` | the ID buffer and depth through any survey camera (Embree ray casting via embreex, or Open3D; without either, a slower pure-NumPy caster, logged as a warning); sections by depth range |
| `live` | the survey's drones in the person's open Datum app (port 8765): one per picture, flown to the newest camera `look` sensed for it (at most every 0.1 s; `live.stop(view)` in a `finally` sends the last); only for showing; the fixed commands (`add`, `answer`, `camera`, `cameras`) start it only with `--live`, never unasked, and `LITE_STEP_LIVE_VIEW=0` turns it off everywhere |
| `sensor` | the seam every measuring tool senses through: `open_sensor(ifc, "auto" \| "datum" \| "raycast")` gives `render(camera)`, `render_many(cameras)` and the element table (`scene`: elements, parents, `group_of`, `bounds_of`); `elements_in_view` / `write_elements_in_view` (what a frame shows, closest first); `look(seeing, cam, label=)` / `look_many` / `bounds`: how every gate, fit and search renders (`seeing` is a sensor or a `Scene`; watchers hear each camera sensed) |
| `parity` | the ray caster against Datum on the same cameras, per pixel by GlobalId |

**Sensing: Datum or the ray caster.** `shape` and `depth` sense through `tools/survey/sensor.py`.
With a Datum chosen (`lite-step datum setup`, a local source) they use Datum's `sense` (native-control 0.26):
the IFC is bundled by Datum's bundler (cached by its bytes), an engine of their own starts (a window: rendering
needs one) and stops when the tool ends, and many cameras are sensed in one call (64 per batch);
there is no tessellation. Without one, or when Datum cannot start (said as a warning), the ray caster senses.
`$LITE_STEP_SENSOR` (`datum` or `raycast`; `drone`, its old name, still works for one release) overrides the choice; tests run on the ray caster. Lens distortion is
the survey's: a distorted camera is sensed as a pinhole picture twice its resolution, large enough to cover
it, and remapped (element: nearest pixel; depth: interpolated inside an element). Every frame measured writes
`*.elements.json` next to its report (`shape/...`, `depth/...`):
the elements seen, closest first, with `depthM`, `visibleShare`, `screenBox` and `sensor`. `intake`, `fit`
and `recon` keep the ray caster: they fit against the triangles anyway, so the scene is built regardless.

```bash
python -m tools.survey parity --workdir DIR --model M.ifc [--cameras CAMS.json] [--size 640x400] [--datum SRC --godot BIN] [--out R.json]
```

renders eight cameras around the model (four perspective corners, one with lens distortion, a plan, a front
elevation, a section) through both and compares them by GlobalId: same element (a pixel's neighbours count:
the two rasterise an edge a pixel apart), same group, depth within 1 mm + 0.1 %, and hit. Each must reach
98 %. At 640 x 400 (2026-12-06, Forward+): the log cabin (05b, 457k triangles) 99.9-100 % element and
99.4-100 % depth; the villa (08) 99.2-100 % element and 99.35-100 % depth, the distorted camera and the section
lowest. Opening Datum on a model takes 5.8-7.0 s once its bundle is cached, against the ray caster's first tessellation
of a model version (the cabin: 88-252 s); the eight renders take 1.0-2.2 s through Datum against 0.8-1.1 s
through the ray caster with Embree, so the gain is the tessellation, not the pixels. The ray caster keeps float32 world coordinates: geometry placed thousands of kilometres from the
IFC origin (an import with UTM coordinates in its vertices) is resolved to half a metre; Datum subtracts the
bundle's origin offset first. A face lying exactly on a section's cut plane is seen by the ray caster and clipped
by Datum. Tests: `test_tools_survey_sensor.py` (a real Datum with `LITE_STEP_TEST_DATUM` and `GODOT_BIN`).

### Heimdal's plan, by hand

`survey/plan.json` (survey 1.5) is Heimdal's plan across rounds: the parts of the building with value,
uncertainty, source and whether the model meets them; what is open (contradictions, questions, missing);
what was closed or changed and why; and the round's decision. `tools/survey/plan.py` checks it, the same
checks a host runs after Heimdal. Run by hand, a round is three commands:

```bash
python -m tools.survey plan begin  --workdir . --request R [--model output.ifc]   # before reading anything
python -m tools.survey plan check  --workdir .   # after plan.json is written; exit 1 lists the broken rules
python -m tools.survey plan record --workdir .   # appends the round to iterations.jsonl (refused if broken)
```

`begin` keeps the plan and every survey file's hash in `survey/.plan-round.json` and prints the round
(counted per request in `iterations.jsonl`), `maxRounds` (3) and this round's rules. `check` holds the plan
to them:

- ids are stable: nothing leaves `items` or `open` without a `closed` entry and its reason;
- a value that moves beyond the two readings' uncertainty (`sqrt(a^2 + b^2)`) has a `changes` entry for this
  round;
- the round and request are the counted ones, and the last round is `converged` or `ask`;
- a request's first round, and a round on the same model as the last, report `previousCheck: not_checked`,
  unless they decide `converged`: that reports `passed` with the check measured this round, in any round, so a
  model that already meets the plan converges at once;
- an instruction carries `checkSpec`, and a reported check or `converged` carries `checkResult`: a number
  measured on the person's own pictures (never a viewer screenshot, text or an illustration), each with a
  passed camera, its `output` a file under `survey/` written this round. While `sources.json` holds no picture
  of the person's own (a request made from the viewer, or in words), the source is `request`, the request itself,
  and the number is measured on the model: what must differ between the version the person saw and the next;
- an instruction that calls a value measured names what it was measured on: pictures with a lined-up camera,
  or the survey/ file of the run that gave it (`survey measure` solves its own cameras, so its `ok` is not one).

`record` then marks `unverified` every `met` item that rests on a picture with no lined-up camera (its latest
camera failed, or it has none): the pictures its `source` names, directly or through a survey/ file it names,
or every picture for a `measured` item that names none. It writes that back, counts the round with it, and the
round it prints lists each picture that is not lined up (with its fit's reason) and each unverified item
(E6 staging runs, 2026-12-01: "meets 15 of 15" while every photo's fit had failed).

Tests: `test_tools_survey_plan.py` (the fixtures are a real carport plan whose round 3 broke the rules).

---

## 3c. Simulations (`tools/sim`)

`lite-step sim` runs a simulation on a compiled model, checks what came out, and keeps it in the project, where the Ginnung native app lists and plays it. The files are the contract `sim-solver`: a **scenario** (JSON) goes into a **solver**, which writes a **result** (a record and arrays). The runner and the app never trust a result they have not checked.

```bash
lite-step sim solvers                                   # what can run here, with each solver's method and what it is valid for
lite-step sim add pynite.frame                          # an outside solver, added to the project as its own (see Adapters)
lite-step sim new --lang rust --id acme.air-day         # a solver of your own, from a starter (python, rust, csharp)
lite-step sim run model/simulations/evacuation.json --keep    # run, check, keep in model/simulations/results/evacuation/
lite-step sim check model/simulations/results/evacuation      # check a result somebody else made
lite-step sim ask model/simulations/results/heat-loss --value t --at element:wall_north --depth-mm 40   # a value at a place, from the solver
lite-step sim export --ifc model/output.ifc --out inputs/ --needs spaces openings walkable voxels --cell 0.25
lite-step sim export --ifc model/output.ifc --out inputs/ --needs voxels materials --cell 0.1 --owners   # what each element is made of
```

- **The model** is `model/output.ifc` of the project the scenario is in, or `--ifc`. Compile first (`lite-step model/output.py`). Any IFC serves, not only Lite-STEP's.
- **The first run on a model reads its geometry** (about 40 s for a detailed house); what was read is kept per file content, so later runs start in seconds. The same scenario on the same model with the same solver is not run twice: the earlier result is given back (`--fresh` runs it again).
- **`--json`** prints one JSON object. Exit code 1 means refused or failed, and stderr says where and why (`inputs.occupants[0].count: must be at least 1`).
- **Kept results** hold `result.json` and its arrays, nothing else, in `results/<name>/` beside the scenario (a scenario lies in a `simulations/` folder; `output.ifc` is looked for beside that folder too). A folder of that name that is not a kept result is left alone.
- **Every built-in result says where the floors are:** `storeys` in `result.json`, `[{ref, globalId, elevationM}]`, lowest first, in metres: the model's `IfcBuildingStorey` elements with the elevation IFC states. A player that cuts a plan through a result takes its height from here and no longer lands under the floor. A model with no storey gives an empty list; no level is made up from rooms or geometry. The solvers read it from the `spaces` model input, which is why `ginnung.frame` and `ginnung.heat-loss` now ask for it too.
- **`--builtin-only`** runs only solvers that ship with the runner, never a project's own: what Ginnung's own machines use. **`--runs DIR`** says where run folders and the read model are kept (default: the user's cache folder).

### A scenario

```json
{ "scenario": "1.0", "name": "evacuation", "title": "Twenty people, one door", "solver": "ginnung.egress",
  "inputs": { "occupants": [ { "space": "space:room", "count": 20 } ], "duration_s": 120 } }
```

`inputs` is checked against the solver's own schema (`solver.json`): an unknown key, a missing one, a number out of range or over the solver's budget is refused with its path. Defaults are filled in before the solver sees it.

### The built-in solver: `ginnung.egress`

People leaving a building, over its floors and stairs. Its method, as every result and every picture of it says:

- The floor is a 0.1 m grid. A cell is blocked where anything solid stands between 0.3 m and 1.8 m above the floor, widened by 0.2 m for a body. Doors stand open; a door named in `closed` is shut.
- *Outside* is what the edge of the grid reaches without passing a door. Everyone walks the shortest way there and keeps 0.4 m from the person ahead.
- A door lets through at most **1.3 persons per metre of width per second**.
- A window is a way out only when the scenario names it in `windows`; it is climbed at 0.3 m/s.
- **Stairs.** When the model's rooms stand on more than one level, every floor is a grid of its own and every `IfcStair` and `IfcRamp` is walked on its own surface: the faces of the stair that look up, railings left out. A stair joins a floor where its surface comes within 0.25 m of the floor's level. Going down a person moves at most **0.77 m/s**, going up **0.57 m/s**, measured in plan (Fruin), and a stair lets on at most **1.0 person per metre of its width per second**. A stair named in `closed` is out of use. Above the lowest floor a cell with nothing solid under it is no floor, so the air outside an upper door is no way out; ground at that level is.
- **Counterflow.** A stair named in `counterflow` with the share of its width taken by people coming the other way (`[{"stair": "stair:main", "share": 0.5}]`: fire fighters going up) lets on `1.0 x width x (1 - share)` persons a second; an `assumed` event says so. Their own walk is not shown.
- Everyone starts at once and knows the way. No lifts, no refuge, nobody who cannot use a stair, no smoke, no behaviour; no merging rule at a landing (a stair's stream joins the back of the floor's queue). A stair that folds over itself in plan (a spiral of more than one turn) is not walked, and the result says so. Level `experimental`.

Inputs: `occupants` (`[{space, count}]`, where `space` is a room or a whole storey, by name or GlobalId), `duration_s`, and optionally `closed`, `windows`, `walking_speed_m_s` (1.2), `counterflow` (none).

It writes people as paths (each with a means: `walk`, `queue`, `wait`, `door`, `window`, `out`, and on a stair `stairs_down` or `stairs_up`, at the height of the stair under them), the doors' states (open while someone is near), three series (`people_out`, `people_inside`, `people_queueing`) and events: each way's use, each stair's, and when each upper floor was empty. **People who cannot reach a way out are reported, by room**, and stay where they are: a gap narrower than a person shows up here. Headroom over a stair is not checked.

#### Checked by hand

Twenty people in a 6 m × 4 m room with one 0.9 m door: the door alone takes 20 / (1.3 × 0.9) = 17.1 s; the run clears in 18.0 s, the rest being the walk to the door. `lite_step/tests/test_tools_sim.py` holds this, and that no door ever passes more than its width allows.

Ten people on the upper floor of a two-storey house, one straight stair 1 m wide and 4 m long in plan, 3 m up: the stair's head lets one on per second, so the floor is empty after about 10 s; each is 4 / 0.77 = 5.2 s on the stair. Walked up instead (the lower door shut, a door to ground at the upper level), each is 4 / 0.57 = 7.0 s on it. The tests hold both, and that a closed stair leaves the upper floor reported as trapped.

With fire fighters on half of that stair (`counterflow` share 0.5) it lets on half a person a second: the upper floor is empty after about 10 / 0.5 = 20 s instead of 10 s (the run gives 18.5 s against 9.5 s).

In the model, add the stair after the rooms: a room's `Space` carves what was added before it, treads included.

### The built-in solver: `ginnung.frame`

Linear static analysis of a model's beams, columns and members (`tools/sim/frame.py`). It answers "how far does this bend under that load" and "what forces run through it", and the app bends the members themselves and stands the force diagrams on them to show it.

```json
{ "scenario": "1.0", "name": "snow", "title": "The lintel under its own weight and snow",
  "solver": "ginnung.frame",
  "inputs": { "line_loads": [ { "member": "beam:lintel", "n_per_m": 4000 } ] } }
```

- **Read from the IFC alone**, so any IFC with `IfcBeam`, `IfcColumn` or `IfcMember` serves (the `frame` model input):
  - a member's **axis** is the longest direction of its geometry, through the centroid of its cross-section;
  - its **section** (area, second moments about its principal axes) is measured on the cross-section cut at mid-length, so an I-section, a tube and a log get their own numbers with no profile table. A member whose section changes along its length by more than 2 % (a tapered beam, a haunch, a log) is measured on 8 lengths as well, each at its middle, and is analysed length by length, each weighing its own area (since 0.6.0; before, a tapered member was bent and weighed as its mid-length section all along);
  - its **material**: density from `Pset_MaterialCommon.MassDensity`; stiffness from `Pset_MaterialMechanical.YoungModulus` when IFC states it, else from what it does state: a timber strength grade (EN 338), a concrete strength (EN 1992), or the word steel, stainless or aluminium in the material's name. A material that says none of this is refused by name, never guessed.
- **Joints:** the end of a member that lies on another is joined to it there, rigidly. A member is analysed on its own axis. Each node of its chain acts on it at the foot of the perpendicular from the node to that axis (a node within 0.1 mm of the axis is on it). Where a joint lies off the axis (a column under a beam that lies to one side of it, a beam whose end rests on a column's top) the joint is tied to its foot by a rigid arm, so a load beside a column's axis bends the column: its moment is the load times the offset. (Since 0.5.0; before, the short reach between two axes was ignored.) **Supports:** whatever stands lowest is held fixed. A member that reaches no support is refused by name.
- **Loads:** each member's own weight (`self_weight`, default true; the weight of its own length, also where the line it is analysed as runs on to another member's axis) and `line_loads` along named members, in newtons per metre of the member's own length, downward unless the load says which way.
- **Loads sideways and at a point** (since 0.4.0):
  - a line load may carry a `direction`, `[x, y, z]` in the model's axes (z up), of any length but zero: wind on a column is `{ "member": "column:west", "n_per_m": 900, "direction": [1, 0, 0] }`;
  - `point_loads`: `{ "member": "beam:lintel", "at_m": [1.3, 0, 3.3], "n": 2500 }` puts 2,500 N on the lintel at the point of its axis nearest to `at_m` (the model's coordinates, metres), downward unless it too carries a `direction`. A point farther than 0.5 m from the member's axis is refused with the distance and where the axis runs: a load is never moved silently to a member it was not meant for;
  - both go in the plain form or in a case. The frame gets a node where a point load acts, so the method stays exact: the shear jumps there. The diagrams hold 17 stations per member, so the peak of a moment under a point load between two stations is not drawn, and the result says so;
  - when the supports hold a force sideways, an event says how much after the line with the total ("the supports hold 3.0 kN sideways"). `reactions` stays the vertical force per supported member.
- **Moments at a point and loads that vary along a member** (since 0.6.0):
  - `point_moments`: `{ "member": "beam:lintel", "at_m": [2.6, 0, 3.15], "nm": 1500, "about": [0, 1, 0] }` turns the lintel at the point of its axis nearest to `at_m` with 1,500 Nm about `about` (the model's axes, right-hand rule: `[0, 1, 0]` turns +z towards +x). The frame gets a node there and the moment in the diagram jumps by it; a point farther than 0.5 m from the axis is refused, as for a point load;
  - a line load may change along its member and cover part of it: `n_per_m` where it starts, `n_per_m_to` where it ends (evenly between), `from_m` and `to_m` the points of the axis nearest to two points in the model's coordinates (the axis's own ends when left out). A drift of snow against a wall at the lintel's east end is `{ "member": "beam:lintel", "n_per_m": 0, "n_per_m_to": 3000, "from_m": [2.0, 0, 3.15] }`;
  - between its nodes the method stays exact for these: the ends of each piece take what the load puts on them while held, the diagrams follow from the balance of the part before each station, and the deflection between nodes is the integral of the moment over the stiffness.
- **The result** holds how every member bends (a `displacement`: 9 stations along each, a translation and a rotation), in 11 steps from no load to the whole load, the largest deflection as a series, and events: the member that moves most with its length over its deflection, what the supports carry, and **every assumption made**.
- **What each support carries** (`reactions`, since 0.2.0): a field on elements, quantity `force`, in kN, with one value per member that stands on a support, at each of the 11 steps: the vertical force its support carries, positive where the support pushes up. A member on a support at both ends gets the sum; a support that several members stand on is shared out evenly between them, and the result says so. The members are named by GlobalId (`reactions/elements.json`), so a drawing can write one with `{value:reactions/column:north}`. An event per supported member says it in words at the last step ("column:north carries 21.3 kN"), after the line with the total.
- **The forces inside each member** (`forces`, since 0.3.0): a `diagram` with 17 stations along every member and five values, in the member's own axes (`frame.json`'s `x`, `y`, `z`; `z` is up for a level beam):
  - `n`, the axial force in kN, positive in tension;
  - `vy` and `vz`, the shear in kN: what the part of the member before the station puts on the part beyond it, so a shear is the slope of its moment (`vz` of `my`, `vy` of `mz`) and is positive where a support pushes a beam's start up;
  - `my` and `mz`, the moment in kNm, bending about `y` and about `z`. A moment is positive when it stretches the member's `-z` side (`my`) or `-y` side (`mz`): a sagging beam has a positive `my`. The app draws a moment on the side it stretches.
  - A station that falls on a joint holds the value just beyond it.
- **Load cases** (since 0.3.0). In place of `self_weight` and `line_loads`, a scenario may name cases and combinations of them:

  ```json
  "inputs": {
    "cases": [ { "id": "dead", "title": "Own weight", "self_weight": true },
               { "id": "snow", "title": "Snow", "line_loads": [ { "member": "beam:lintel", "n_per_m": 4000 } ] } ],
    "combinations": [ { "id": "uls", "title": "1.35 G + 1.5 S",
                        "factors": [ { "case": "dead", "factor": 1.35 }, { "case": "snow", "factor": 1.5 } ] } ] }
  ```

  - Each case is solved on its own; a case counts the members' own weight only when it says `self_weight: true`. A combination is the cases added up with its factors (-10 to 10), which is exact for a linear method.
  - Up to 12 cases and 12 combinations. An id is a-z, 0-9, `-` and `_`, and is used once.
  - The result holds the cases in the order given, then the combinations, 11 frames each, and names them in `cases` (`[{id, title, frames: [first, last]}]`). Every item follows the frames, and each case's events carry its title and the time of its last frame.
  - Refused where it is wrong: cases beside a top-level `self_weight`, `line_loads` or `point_loads`, a case with no load, a combination that names a case that is not there or names one twice.
  - A plain scenario is the one case `load`, with the same 11 frames as before.
- **How large:** at most 2,000 members (`budget.maxMembers`); a model with more is refused before anything is solved.
- **What it is not:** no slabs or walls, no buckling, no yielding, no joints softer than rigid, no loads that vary other than evenly, and no rule for which combinations a code asks for: a combination is the sum you state. It is level `experimental` and not a design check.

#### Checked by hand (frame)

A 200 × 300 mm C24 beam, 4.2 m long, held at both ends, under 4,000 N/m and its own weight sags `q L⁴ / (384 E I)` = 0.70 mm in the middle; the solver gives the same to four figures. The same beam on two 200 × 200 mm columns 4 m apart sags 1.9 mm, between the 0.6 mm of that span built in and the 2.9 mm of it simply supported, and the supports carry exactly the load put on. Each column carries half of what lies on it and its own weight: the beam bears `4,000 + 420 x 0.2 x 0.3 x 9.81` = 4,247.2 N/m over 4.2 m, 17,838 N, half of it 8,919 N; a column is 3.0 m tall and weighs `420 x 0.04 x 9.81 x 3.0` = 494 N (its own length, not the 3.15 m of the line that joins it to the beam's axis); so each support carries 9.4136 kN, which is what `reactions` holds to five figures, and the two add up to the 18.827 kN put on (`lite_step/tests/test_tools_sim.py`).

A cantilever of 3 m under 2,000 N/m and no weight of its own carries, beyond a point at `x`, a load of `2,000 (3 - x)` N: the shear at its root is 6.000 kN and the moment `2,000 x 3² / 2` = 9.000 kNm, 2.250 kNm half-way, nothing at the tip. The solver gives `vz` = 6.000 and `my` = -9.000 at the root (the moment negative: the load stretches the top) and the parabola between at every station. The 4.2 m beam above, held at both ends under 4,247.2 N/m, has `q L / 2` = 8.919 kN of shear at each end, `q L² / 12` = 6.243 kNm stretching its top there and `q L² / 24` = 3.122 kNm stretching its underside in the middle; the diagram holds all three to five figures.

A cantilever of 3 m, 200 × 300 mm C24 (`E I` = 4.95e6 Nm²) with 2,000 Nm at its tip turns `M L / E I` = 1.2121e-3 there and sinks `M L² / (2 E I)` = 1.8182 mm, its moment the same all along; a 4 m beam held at both ends with 3,000 Nm in its middle holds `3 M / (2 L)` = 1,125 N at each end and `M / 4` = 750 Nm there, and its moment jumps from -1.5 to 1.5 kNm where the moment acts. The same cantilever under a load growing from nothing at its root to 2,000 N/m at its tip carries 3.000 kN and 6.000 kNm (`q L² / 3`) at its root and sinks `11 q L⁴ / (120 E I)` = 3.000 mm; a 4 m beam held at both ends under a load growing from nothing to 3,000 N/m holds `3 q L / 20` = 1.8 kN and `7 q L / 20` = 4.2 kN, and `q L² / 30` = 1.6 kNm and `q L² / 20` = 2.4 kNm. A cantilever 4 m long and 200 mm wide whose depth narrows from 400 to 200 mm, under 1,000 N at its tip, sinks the sum over its 8 lengths of `P / (E I_k)` times the integral of `(L - x)²` over each, 2.9934 mm, within 1 % of the 2.9737 mm of the true taper; measured at mid-length alone it sank 4.3098 mm. The solver gives all of these to nine figures.

A cantilever of 3 m, 200 × 300 mm C24 with no weight of its own, under 1,000 N at its tip moves `P L³ / (3 E I)` = 1.8182 mm there; every section holds the 1,000 N and the moment grows to 3.000 kNm at the root. The 4.2 m beam held at both ends under 6,000 N in its middle has 3.000 kN of shear on either side of the load, `P L / 8` = 3.150 kNm at its ends and in its middle, and sags `P L³ / (192 E I)`; off the middle, the end moments are `P a b² / L²` and `P a² b / L²`. A portal with no weight of its own under 900 N/m of wind on one 3.0 m column and 5,000 N sideways on the lintel: the supports hold 7.7 kN sideways and nothing up or down in all, one column pressed down by what the other is lifted with. The solver gives all of these to five figures.

### The built-in solver: `ginnung.leak`

A pressure test of the model from the inside (`tools/sim/leak.py`), as a blower-door test is of a finished house: the rooms are put under pressure and the holes in the envelope are found. It needs no input but a model with rooms (`IfcSpace`):

```json
{ "scenario": "1.0", "name": "tightness", "title": "Pressure test", "solver": "ginnung.leak", "inputs": {} }
```

- **What it finds:** a wall that stops short of the roof, a slab that misses a wall, a door or a window that does not fill its opening (a doorway with no leaf is the commonest). Doors and windows are shut for the test.
- **How:** on a grid of the model's surfaces (`cell_m`, default 0.1 m), air from outside reaches a room only through a hole. Every gap narrower than about twice the probe (`seal_m`, default 0.5 m) is then sealed, and where room air and outside air still meet half-way through the wall is a hole. A room the outside air reaches even then is reported as standing **open** (a missing wall or roof), not as a hole.
- **How large:** the open cells across the passage, half-way through the wall. An opening whose edges fall on the grid is counted exactly; one whose edges do not reads up to a cell narrower each way.
- **How much air:** each hole as a sharp-edged opening at the test pressure (`pressure_pa`, default 50): `Q = 0.61 A sqrt(2 dp / rho)`.
- **The result:** an event per hole (where it is, its area, the door or window it is in or the elements beside it, its flow), an event per room (`tight`, `leaks` or `open`), the total, and the holes as `samples` with the air's velocity out of each, which the app shows as puffs of air.
- **What it is not:** a prediction of a blower-door result. Cracks, membranes, joints and workmanship are not in a model; a tight model only means the model has no holes of a cell or more.

#### Checked by hand (leak)

A closed box of 6 x 4 x 2.5 m is tight. With a 300 x 300 mm hole in its lid the test finds one hole, in the lid, of 900 cm2, letting out `0.61 x 0.09 x sqrt(2 x 50 / 1.2)` = 0.50 m3/s. With no lid the room stands open. A doorway of 900 x 2100 mm with no leaf is named as the door that does not close (`lite_step/tests/test_tools_sim.py`).

### The built-in solver: `ginnung.heat-loss`

What each room loses on a cold day (`tools/sim/heat.py`): steady heat loss at a design temperature, through every element that bounds the room and with the air. It needs no input but a model with rooms (`IfcSpace`):

```json
{ "scenario": "1.0", "name": "cold-day", "title": "Heat loss at -12 °C", "solver": "ginnung.heat-loss",
  "inputs": { "outside_c": -12 } }
```

- **Read from the IFC alone**, so any IFC with rooms serves (the `thermal` model input):
  - a room's **surfaces** are the parts of walls, slabs, coverings (`IfcCovering`: a ceiling board, a floor board), roofs, windows and doors that lie on the room's own boundary (its `IfcSpace` solid, within 5 cm) and face it, measured in the plane of that boundary; where two lie one behind the other (a board on a slab), the nearer is the surface. A slab or a covering above the room is its roof, below it its floor. A wall that runs past two rooms gives each its own part. A window or a door is a surface of its own, and its wall is net of it;
  - **what lies behind a surface counts with it** (`thermal` 1.5): layer by layer, the elements that face the room within 5 cm of the far side of the layer before and together cover at least half of the surface (the insulation over a ceiling board, the insulated leaf outside a wall's core). Each layer adds the mean of its elements' resistances by the share each covers; what covers the rest of a layer (a joist, a batten) is not counted, and a wider gap ends the stack. A **ventilated layer** (`IfcMaterialLayer.IsVentilated`) ends it too, as EN ISO 6946 says: only the layers between the room and the air layer count (which end of the layer list faces the room is read off the geometry), and the far side takes the inside surface resistance. The heat a surface stores is still its own element's only;
  - **what a surface is** comes from its element's class: a slab above the room is a `roof`, a slab below it a `floor`;
  - **the other side** is another room where one lies within 1 m behind the surface, the ground under a floor on the lowest floor level, else outside. No unheated space is told apart: IFC has no plain statement of one;
  - **the U-value** is `ThermalTransmittance` where IFC states it (`Pset_WallCommon`, `Pset_SlabCommon`, `Pset_CoveringCommon`, `Pset_RoofCommon`, `Pset_WindowCommon`, `Pset_DoorCommon`). Else it is derived: `1 / (Rsi + d / lambda + Rse)` from the element's material layers, or from its thickness measured on its geometry and its one material's `Pset_MaterialThermal.ThermalConductivity`, with the surface resistances of EN ISO 6946 (inside 0.13 for a wall, 0.10 for a roof, 0.17 for a floor; outside 0.04, nothing against the ground). An element of several materials and no layers says nothing as a whole; a surface of it whose pieces on the room's side are all of one material that states its conductivity (a log wall's logs, with moss between them) takes that material.
  - **a room face nothing covers** (no element within 5 cm of the room's boundary facing it, 0.25 m2 or more: a missing roof, ceiling, wall or floor, or round logs that touch the boundary only along a line) is said in `assumptions` and as a warning on stderr, by where it faces and how much: the heat lost through it is in no figure.
  - **a window or a door with a pane** that states no U-value for the whole is its pane and its frame by area (EN ISO 10077-1). The pane is the parts whose material says it is glass (`IfcMaterial.Category` `glass`: every `Glass_…` material of the registry); the rest is frame. The glass counts at its stated `Pset_DoorWindowGlazingType.ThermalTransmittanceWinter`, else as one solid sheet of its measured thickness, which is right for a single pane only: state the figure for an insulating unit, as `Window(props={"Pset_DoorWindowGlazingType": {"ThermalTransmittanceWinter": 1.1, "SolarHeatGainTransmittance": 0.6}})`. The frame counts at its measured depth and its one material's conductivity. **The edge of the glass:** an insulating unit (a pane that states its `ThermalTransmittanceWinter`) also loses heat along the edge of its glass, where the spacer is: the visible perimeter of the glass is measured (`glassEdgeM` in `thermal.json`) and counted at the default psi of EN ISO 10077-1 for a conventional spacer, 0.06 W/mK in a frame that is not metal and 0.08 in a metal one (a frame material of 10 W/mK or more), or 0.08 and 0.11 for coated glass (a pane under 2.0 W/m2K): `U = (Ag x Ug + Af x Uf + edge x psi) / A`, and the assumption says which psi and why. A single sheet has no spacer and no edge term; a U-value stated for the whole window holds its edge already. How much of the window is glass (`glazedShare`) is measured the same way, or read from `Pset_WindowCommon.GlazingAreaFraction` where no part says it is glass;
- **The method:** per surface `Q = U x A x (inside - other side)`, the other side being `outside_c` (default -12), `ground_c` (10), or for another room the same as inside (nothing is lost). With the air `Q = 0.34 x air_changes_per_h x volume x (inside - outside)` (default 0.5 an hour). `inside_c` is 20 by default; `rooms` names the rooms to count (all by default).
- **A surface with no U-value is not counted and not guessed.** It is an event `missing` that names the element, its element shows as "no data", and the room's total is worded "at least".
- **Rooms at their own temperature:** `"room_c": [{"room": "space:bath", "c": 24}]` keeps a heated room at its own temperature instead of `inside_c`. Between two heated rooms at different temperatures the wall passes `U x A x (difference)`: the warmer room loses it, the colder gains it (a negative "to other rooms" in its line), and the two totals together hold it once; the wall's own `loss` is the sum, 0. A room named twice, also named as unheated, or not in the model is refused at `inputs.room_c[i].room`. An unheated room beside a room kept warmer takes that room at its own temperature.
- **A room with no heater** (a garage, a porch, an attic) is named in the scenario: `"unheated": ["space:garage"]`. It is given the temperature at which what comes in from the rooms beside it equals what it loses to the outside, the ground and with the air; rooms with no heater that adjoin are solved together. The heated room beside it loses `U x A x (inside - that temperature)` through the wall between them, which then needs a U-value. An event `unheated` says how cold the room is; only heated rooms have a total. IFC has no plain statement of which rooms are heated, so the scenario says it.
- **The result** (one frame): `loss`, what each element lets out in watts, summed over the rooms it faces, which the app colours the elements by; `rooms`, each room's total with the air; and events: a line per room ("space:living loses at least 5,296 W at -12 °C outside: walls 3,089, roof 1,600, floor 444, air 163"), every `missing` surface, **every assumption made** (each derived U-value with its thickness, material and resistances) and the total.
- **Where the cold is** (`surfaces`): every surface is given places about a metre apart, and each place holds how warm the surface is on the room's side, `inside - U x Rsi x (inside - other side)`. The app draws them as cells, so the cold walls and windows of a room show where they are. An event names the coldest surface. In the concrete box the walls are 4.6 °C on the inside, the roof 6.7 °C and the floor 13.7 °C. A surface with no U-value has no temperature either.
- **The temperatures in the rooms and through their walls, for a picture** (0.5.0, `"volume": true`): the result also holds `volume`, a `cloud` (sim-solver 1.11, below). Through every wall, roof and floor whose U-value and thickness are known, three points along the surface's normal at each of its places: the room's face, the middle and the far face, the steady profile drawn straight between the faces. Through every room, a lattice of points at its temperature about 1.5 m apart, and one 2 cm in front of every surface at that surface's temperature, so the air reads colder beside a cold window and the room meets its wall at one temperature. The app shows the walls `graded` and the rooms `tint`ed. In the concrete box the south wall runs from 4.59 °C on the room's side through -1.33 °C to -7.26 °C outside. An element whose thickness was not measured shows its room side only, and an assumption names it. A Python engine for now: a run of 0.5.0 goes through the builder even where the app has the C++ engine.
- **What it is not:** no solar gains, no thermal bridges other than the edge of the glass, no internal gains, no dynamics, no moisture. It is level `experimental` and not a design calculation.

#### Checked by hand (heat loss)

A closed room of 6 x 4 x 2.5 m inside 200 mm of concrete (2.0 W/mK), at 20 °C with -12 °C outside and 10 °C in the ground: the walls are 50 m2 at `1 / (0.13 + 0.1 + 0.04)` = 3.70 W/m2K and lose 5,926 W, the roof 24 m2 at 4.17 loses 3,200 W, the floor on the ground 24 m2 at 3.70 loses 889 W, and half an air change an hour takes `0.34 x 0.5 x 60 x 32` = 326 W: 10,341 W in all, which is what the solver gives. Of two such rooms side by side, the wall between them loses nothing, the wall that runs past both is shared out by the part that faces each, and a window of frame and pane with no stated U-value is reported as missing and the room's total as "at least" (`lite_step/tests/test_tools_sim.py`). The same window as an uncoated unit (Ug 2.8) in its timber frame has 4.70 m of glass edge at psi 0.06: `0.958 x 2.8 + 0.042 x 1.195 + 4.70 x 0.06 / 1.44` = 2.929 W/m2K, the edge adding 9.0 W at 32 K. With the bedroom kept at 24 °C beside the living room at 20, the wall between them (7.5 m2 at 2.778) passes 83.3 W: the bedroom loses them and the living room's total is 83.3 W less.

### The built-in solver: `ginnung.heat-year`

A year of hours from a weather file: what each room's air temperature is and what its heater (and, when asked, its cooler) gives, hour by hour. It is the rung between the cold-day figure of `ginnung.heat-loss` and a full energy program.

```json
{ "scenario": "1.0", "name": "a-year", "title": "A year in Copenhagen", "solver": "ginnung.heat-year",
  "inputs": { "weather": "inputs/copenhagen.epw", "inside_c": 20, "gains_w_per_m2": 3, "cooling_c": 26 } }
```

- **The weather file** is an EnergyPlus weather file (`.epw`) of 8,760 hours, kept beside the scenario under `inputs/` (`model/simulations/inputs/copenhagen.epw`). The runner copies it into the run; another file is another run. A file with a gap, a leap year's 8,784 hours or a year that does not start on 1 January is refused with the line, and so is a link under `inputs/` that leads to a file elsewhere. The dates of the result are those of the file's first year, or of 2001 when that is a leap year.
- **Inputs:** `weather` (required), `inside_c` (20: the heater keeps the air at least this warm), `cooling_c` (none: with it, a cooler keeps the air of every heated room at most this warm; without it nothing cools), `uncooled` (heated rooms with no cooler; none), `ground_c` (10), `air_changes_per_h` (0.5), `gains_w_per_m2` (0: people and equipment, every hour), `window_g` (0.5: for a window that states no `SolarHeatGainTransmittance`), `window_frame_share` (0.25), `unheated` (rooms with no heater, and so no cooler; none), `room_c` (heated rooms at their own temperature; none), `rooms`.
- **Method**, per room, one step per hour (backward Euler):
  - the air is one temperature and holds 10,000 J/K per m2 of floor (air and furniture);
  - a wall, roof or floor to the outside or the ground is two resistances with one heat store between them, at the middle of the construction's own resistance. What it stores is thickness x density x specific heat of its layers, as IFC states them; a construction that does not say is counted at 110 kJ/m2K and named;
  - a surface to another room is a heat store only (half the construction); no heat passes between two rooms at the same temperature;
  - two heated rooms kept at different temperatures (`room_c`, as in `ginnung.heat-loss`) pass heat as a room with no heater does with its neighbour (below), and each heater holds its own room's temperature;
  - a room named in `unheated` has no heater and gets nothing from people and equipment: its air floats all year. Heat passes between it and the rooms beside it: each room counts the whole of what passes through the wall between them, with half the wall's heat store, towards the other room's air of the hour before;
  - a window or a door stores nothing: `U x A` to the outside;
  - the sun comes in through the glass of windows, and of doors that have a pane: through the glazed share of each where it is known, else through `1 - window_frame_share` of a window: the file's direct radiation at the sun's angle to the glass, its diffuse radiation by the share of sky the window sees, and a fifth of what falls on the ground. The sun's place is computed from the file's latitude, longitude and time zone. A window that states a `shade` (0.5.0) gets the direct sun by the share of it the sun reaches from where it stands, and the sky's light by the share of sky it sees;
  - the heater holds the air at `inside_c` (or the room's own in `room_c`) whenever it would be colder. The year is run twice and the second is kept;
  - with `cooling_c` (0.6.0), an ideal cooler holds the air of every heated room that `uncooled` does not name at `cooling_c` whenever it would be warmer: the heater mirrored, in the same network and the same hourly step. It has no limit on its power and takes out heat only (no moisture); what it takes out is heat, not the electricity a machine uses. Refused: `uncooled` with no `cooling_c`, every heated room named in `uncooled`, `cooling_c` below `inside_c`, and a cooled room's `room_c` above `cooling_c` (heater and cooler would work against each other). Without `cooling_c` a result is the same bytes as 0.5.0's.
- **Result:** 8,760 frames an hour apart, with `time.calendar` saying which hour the first one is.
  - `air` and `heating`, and with `cooling_c` also `cooling` (what the cooler takes out, 0 or more): a number per room and hour (`field` `on: "space"`, °C and W), each in one array for the whole year;
  - `weather`: the outside temperature, the sun on the ground and the heating of all rooms together, as series, and with `cooling_c` the cooling of all rooms together (`cooling_w`);
  - events: per room what it needs over the year and at its hardest hour, its warmest hour and its hours over 26 °C; the hardest hour of all; the year's total and per m2 of floor; what was left out (`missing`: a surface with no U-value is not counted, and the totals say how many) and everything assumed. With `cooling_c`: per cooled room what its cooler takes out over the year and at its hardest hour, and how many hours it runs (`cooling`); for a room that is not cooled its hours over `cooling_c`; the hardest hour of cooling of all (`worst-cooling`) and the year's cooling, per m2 of the cooled rooms' floor (`total-cooling`).
- **Level** `experimental`. **Not:** a shade that moves with the season, sun on walls and roofs, a cooler of limited power or one that dries the air, schedules, thermal bridges other than the edge of the glass, moisture, a ground that follows the season. It is not an energy-frame calculation.

#### Checked by hand (heat over a year)

- In weather that is -12 °C every hour with no sun, the closed concrete box of the heat-loss check needs 10,341.2 W every hour of the year, to 0.1 W: the steady loss, hour after hour.
- A room whose air holds 240,000 J/K and loses 100 W/K, left alone at 20 °C in 0 °C weather, is at 8.0, 3.2 and 1.28 °C after one, two and three hours: `T x C / (C + H x 3600)` each hour. The true answer falls faster (`exp(-1.5)` an hour): an hourly step is coarse for a room that light.
- At 55.7° N at midwinter the midday sun stands 10.85° over the horizon, in the south.
- Cooling (0.6.0). The same concrete box in weather that is 35 °C every hour, with the ground at 35 °C and no sun, cooled to 26 °C: every surface and the air change have 9 K across them, so the cooler takes out the steady loss reversed, `(50 x 3.704 + 24 x 4.167 + 24 x 3.704 + 0.34 x 0.5 x 60) x 9` = 384.27 W/K x 9 K = 3,458.5 W every hour, to 0.1 W (30,296 kWh over the year), and nothing is heated.
- A room with no losses whose air holds 240,000 J/K and gets 1,000 W from people and equipment, starting at 20 °C and cooled to 26 °C: the cooler takes out `1,000 - 240,000 x 6 / 3,600` = 600 W in the first hour and 1,000 W in every hour after.
- The shaded window of the shading check, in weather at 24 °C all year and cooled to 24 °C: window and air change have nothing across them, so the cooler takes out exactly the sun that comes through the glass, hour by hour, and the shade that halves the sun and the sky halves the cooling but for the ground's light.

### Values in a volume: a `cloud`

A solver that finds something in a volume (smoke and heat in a room, temperature or moisture through a wall) hands it to the app as a `cloud` (sim-solver 1.11): **points per frame with a value**, each owned by a room or an element. The points are for the eye: as few as the picture needs, with no identity from frame to frame, and nothing in a report is read from them. `tools/sim/cloud.py` writes one:

```python
from tools.sim.cloud import Cloud, Value, box_around, upright_axes

cloud = Cloud("smoke", [Value("thickness", "smoke_density", "1", tolerance=0.02)])
room = cloud.room("space:hall", global_id, low, high, outline)                     # its box and its shadow on the floor
wall = cloud.element("wall:north", global_id, box_around(points, upright_axes(normal)))
for each_frame:
    cloud.frame(points, owner_of_each_point, {"thickness": values})                 # a frame within tolerance repeats
item = cloud.write(run / "out")                                                    # the item for result.json
```

- **A frame within every value's `tolerance` of the last one written is not written**: the app repeats the frame before it. A slow field costs only the frames where the picture changes.
- **The app smooths among an owner's points**: each place takes the weighted mean of its owner's 8 nearest points, `1 / d²`, with `d` measured in the owner's box scaled to a unit cube. So the three points through a wall 0.3 m thick and 10 m long stay three layers, and a point never colours another room or element.
- **Gaps are the solver's job.** Every part of an owner needs a point of its own nearer than any point across a gap in it (the two arms of an L-shaped room's box). The writer cannot see gaps and does not check.
- How the app draws it (native-control 0.30): `graded` on an element's own faces; `tint`, see-through colour in a room (heat); `mist`, smoke as thick as the value (smoke). A room keeps to its outline.

### The built-in solver: `ginnung.smoke`

Smoke filling the rooms from one fire (`tools/sim/smoke.py`), for a picture of where it goes and how soon a room fills. A two-zone model: a smoke layer under each ceiling over clear air.

```json
{ "scenario": "1.0", "name": "kitchen-fire", "title": "A fire in the kitchen", "solver": "ginnung.smoke",
  "inputs": { "fire_room": "space:kitchen", "peak_kw": 1000, "growth_s": 300, "duration_s": 600, "closed": ["door:hall:wall:inner"] } }
```

- **The fire** grows as `1000 x (t / growth_s)²` kW to `peak_kw`, at the middle of `fire_room`'s floor. Its plume carries air up into the room's layer, `m = 0.071 Qc^(1/3) z^(5/3) + 0.0018 Qc` kg/s (Zukoski, CIBSE Guide E; `Qc` the convective 70 %, `z` the clear height). 60 % of the convective heat goes into the walls and ceiling.
- **A door** lets smoke through once the layer is below its top, into the next room's layer or out of the building: `m = 2/3 x 0.7 x width x 1.2 x sqrt(2 g dT / T) x (top - layer bottom)^1.5`. Every door stands open but those in `closed`. Which rooms a door joins comes from the rooms' outlines, 0.3 m beyond its faces.
- **How thick**: 0.05 kg of soot per kg of fuel, 20 MJ per kg; light falls off by 8,700 m² per kg of soot; visibility is `3 / K` m, at most 30.
- **The result** (`frame_s` apart, default 5 s): `smoke`, a `cloud` with `thickness` (the share of light one metre stops), `visibility` (m) and `t` (°C) on a lattice through every room, clear under the layer and passing smoothly across 0.3 m about its bottom; and events: when the fire peaks, when smoke first goes through each door, when a room's layer is down to 1.8 m above its floor and when one sees less than 10 m there, and each room's layer at the end. The app shows it as `mist`.
- **What it is not:** no sprinklers, no mechanical ventilation, windows shut and whole, no smoke in the clear air under a layer, none up stairs or through floors, one fire. Level `experimental`; not a fire-safety design.

#### Checked by hand (smoke)

A 1 MW fire under 2.5 m of clear air entrains `0.071 x 700^(1/3) x 2.5^(5/3) + 0.0018 x 700` = 4.163 kg/s. A door 0.9 m wide with a layer 200 K warmer 0.5 m below its top lets through `2/3 x 0.7 x 0.9 x 1.2 x sqrt(2 x 9.81 x 200 / 493.15) x 0.5^1.5` = 0.503 kg/s. In two rooms of 4 x 3 x 2.5 m joined by an open door, smoke from a medium fire in the first goes through the door (top 2.1 m) before the first room's layer is down to 1.8 m, and reaches the second; with the door shut the second stays clear (`lite_step/tests/test_tools_sim_smoke.py`).

### Your own solver

A solver is a folder in the project, `simulations/solvers/<vendor>.<name>/`, with a `solver.json` and a program in any language. `tools/sim/examples/acme.warm-air/` is one to copy (Python, 70 lines): it reads a voxel grid and writes a temperature field.

- **`solver.json`** states the method in words (`method.summary`, `method.validFor`: shown on every playback), the inputs as a JSON Schema, the outputs, the model inputs it `needs`, and how it is started: `"run": {"env": "none", "argv": ["python", "{solver}/solve.py"], ...}`. `{solver}` is the solver's own folder; `{run}` is the run folder, for a program that wants it named.
- **It is started in the run folder and given nothing else.** It reads `in/scenario.json`, `in/run.json` and `in/model/…`; it writes `out/result.json` and its arrays. Its environment holds no token and no secret (only `PATH`, the temp and home folders and a few system variables are passed), and it is not told where the project is.
- **Model inputs built today** (`needs`): `spaces` (rooms with outline, floor level and height; storeys), `openings` (doors and windows with position, size and footprint), `walkable` (a floor grid; asked with `"floors": "all"`, every floor the rooms stand on and the stairs between them as grids of heights), `voxels` (the surfaces of everything solid as a 3D grid, at `cellM`), `frame` (beams, columns and members as lines with section and stiffness, joined and supported; see `ginnung.frame`), `thermal` (the rooms and what bounds them: each surface's area, what is on its other side, its U-value, which way it faces, the heat it stores and, for a window, the share of the sun's heat its glass lets through; see `ginnung.heat-loss` and `ginnung.heat-year`). A solver's input may name a file the person keeps beside the scenario (`"x-file": {"extensions": ["epw"]}` on a string; the file lies under `inputs/` and is copied to `<run>/in/files/`). `voxels` takes `"owners": true` to say whose surface each cell holds. `materials`, `terminals` and `surfaces` are refused by name until they are built. `lite-step sim export` writes them for you to look at.
- **The result is checked** before it is offered: the record against the contract, every array's shape and type, the stated `range` against the data, every declared output present. `storeys` (the `storeys` of `spaces.json`, lowest first) is optional in your own result, and checked when it is there. A failed check is a failed run, with the path of the first offence. Exit code other than 0 is a failed run too, with the last 40 lines of the solver's output.
- **A level is granted, never claimed.** A solver may say `preview` or `full`; it runs as `experimental` until its exact content is granted that level by us.
- **A Python solver with packages of its own** says `"env": "uv"` and keeps a `pyproject.toml` (with a `uv.lock`, exactly what the lock says) or a `requirements.txt` in its folder. The first run installs them with [uv](https://docs.astral.sh/uv/) into an environment kept outside the project, named by those files' bytes; later runs find it again. `python` as the first word of `argv` is that environment's Python. The solver's own folder is not installed: it is run from `{solver}` as always.
- **A solver that drives a program you install yourself** (EnergyPlus, CalculiX) lists it: `"requires": [{"program": "energyplus", "version": ">=23.1", "get": "https://energyplus.net/downloads"}]`, and names it in `argv` as `{program:energyplus}`. It is found on `PATH`, or where `LITE_STEP_PROGRAM_ENERGYPLUS` says (the full path). Its version is the first dotted number in what `energyplus --version` prints (`versionArgv` names other arguments). A program that is missing or too old is refused before anything runs, with where to get it, and `lite-step sim solvers` says "cannot run here" beside the solver. The run records the program's version, never its path, and another version of the program is another run.
- **A Rust or C# solver** says `"env": "cargo"` (with a `Cargo.toml`) or `"env": "dotnet"` (with one `.csproj`), and names the built program in `argv`: `["{bin}"]`, or `["dotnet", "{dll}"]`. The first run copies the solver's sources (not a `target/` for cargo, or `bin/` and `obj/` for dotnet, a build of yours left at the top of the folder) to where builds are kept, outside the project, and builds that copy there (`cargo build --release`, `dotnet publish -c Release`): nothing is written beside your sources. The build is named by the copy's bytes and the tool's version, and found again by later runs; a changed source or another toolchain is a new build. The tool sees the solver's allow-list and its own homes (`CARGO_HOME`, `RUSTUP_HOME`, `DOTNET_ROOT`, `NUGET_PACKAGES` and the like), no `CARGO_PROFILE_*` or other setting that would change a build behind its name. The program is Cargo's package name (or its one `[[bin]]`) or the project's `AssemblyName`. Without `cargo` or `dotnet` on `PATH` (or named in `LITE_STEP_CARGO`, `LITE_STEP_DOTNET`) the solver is refused before anything runs, with where to get it. `{bin}` and `{dll}` in any other solver's `argv` are refused by name.
- **Asking a solver** (`sim-solver` 1.17): a `cloud` is a picture, and no number is read from it. `lite-step sim ask <run> --value <id> --at element:<ref> [--room <ref>] [--depth-mm N] [--time S|YYYY-MM-DDTHH:MM]` asks the solver that made the run, which answers from the run's own folder and says how (`14.02 degC  (ginnung.heat-loss 0.6.0: steady; straight through the construction between its faces, ...)`). `<run>` is a run folder, a kept result (found by its run id) or a run id. A solver states what it answers in `solver.json`'s `ask` (an outside one with an `argv` that reads `{question}` and writes `{answer}`); a solver that changed since the run is refused, and so is a run whose folder is gone (run the scenario again: the same scenario on the same model is the same run). `ginnung.heat-loss` 0.6.0 answers `t` on a room's side or a depth into an element; a surface with no U-value answers no value, with why.
- **Start from a starter:** `lite-step sim new --lang python|rust|csharp [--id acme.air-day]` writes a solver into the project (`simulations/solvers/<id>/`) that runs as it is: it reads `in/run.json`, `in/scenario.json` and the rooms of `in/model/spaces.json`, and writes every room's air over a day as a field on the rooms (`frames.npy`, with its own `.npy` writer, a few lines in each language), events, and `result.json`. Replace what it computes; keep what it reads and writes. The starters are MIT, as this runner. The Rust starter reads JSON with `serde_json` (at the version its `Cargo.lock` says, fetched by cargo on the first build); the C# one with `System.Text.Json`, which .NET carries (it targets .NET 8 and runs on any later one).

### Adapters: an outside solver on the same scenario

An adapter is a solver folder we wrote for somebody else's solver. `lite-step sim add <id>` copies it into your project as `simulations/solvers/<id>/`. From then on it is your project's own solver: yours to read and to change, and run only by this runner on your computer. The outside solver itself is never shipped with Ginnung: uv installs a Python one the first time the solver runs; a program (CalculiX, EnergyPlus) you install yourself.

| Adapter | Solves with | The same scenario as |
| --- | --- | --- |
| `pynite.frame` | [PyNite](https://github.com/JWock82/Pynite) 3.2 (MIT) | `ginnung.frame` |
| `opensees.frame` | [OpenSees](https://opensees.berkeley.edu) 3.8 through [OpenSeesPy](https://github.com/zhuminjie/OpenSeesPy) (its own licence: see below) | `ginnung.frame` |
| `calculix.frame` | [CalculiX](https://www.calculix.de) `ccx` 2.21 or later (GPL 2 or later), a program you install | `ginnung.frame` |
| `energyplus.heat-year` | [EnergyPlus](https://energyplus.net) 24.1 or later (its own BSD-style licence), a program you install | `ginnung.heat-year` |
| `fds.fire` | NIST's [Fire Dynamics Simulator](https://pages.nist.gov/fds-smv/) 6.11 or later (public domain), a program you install | none: a fire on an element, its own scenario |
| `openfoam.air` | [OpenFOAM](https://www.openfoam.com) v2406 (GPL 3), from a pinned Docker image on your Docker | none: heat and air moving together, its own scenario |

Whether each may ever run on Ginnung's own machines, by its licence (today none does: Ginnung's machines run `--builtin-only`, and an adapter is a project's own solver):

| Adapter | Licence of what it drives | On Ginnung's machines |
| --- | --- | --- |
| `pynite.frame` | MIT | may |
| `opensees.frame` | OpenSeesPy's own: commercial use as a service needs its author's licence | never without that licence: IDE only |
| `calculix.frame` | GPL 2 or later | may run the unchanged `ccx` as a program of its own; shipping it (in an image we hand out) brings the GPL's duties: its source and licence beside it. A build linked to Intel MKL (conda-forge's) is not one to ship: use one built with SPOOLES or PaStiX |
| `energyplus.heat-year` | EnergyPlus licence (BSD-3-Clause with a fourth clause: a changed EnergyPlus may not be called EnergyPlus) | may, also as a service |
| `fds.fire` | public domain (a work of the U.S. government) | may, also as a service |
| `openfoam.air` | GPL 3 | may run the unchanged image as a program of its own; handing the image out brings the GPL's duties (OpenCFD's image carries its source's address) |

To run a scenario with one, change the scenario's `"solver"` to the adapter's id; nothing else in the file changes, and the app plays the result with the same looks as the built-in solver's (for a frame: the bent members, the force diagrams, the reactions, the load cases; for a year: the rooms' air and heat, hour by hour).

`pynite.frame` checked against `ginnung.frame`: on a portal frame under its own weight, a line load, wind on a column with point loads on the lintel and a column, and a combination, and (since adapter 0.4.0) on a portal with a tapered lintel under a drift of snow growing along part of it, wind growing up a column and moments at a point on the lintel and a column, PyNite and `ginnung.frame` agree to 1 part in 100,000 on every displacement, reaction and diagram. That comparison found one thing our own solver left out (a column's shortening between its ends under its own weight), which is now counted.

#### `opensees.frame`

```bash
lite-step sim add opensees.frame          # then "solver": "opensees.frame" in the scenario
```

- **Licence.** OpenSeesPy is not open source. Its licence: free for research, education and internal use; commercial redistribution (an application or a cloud service that uses `import openseespy`) needs a licence from its author. uv fetches it from the package index onto your computer when the solver first runs; Ginnung never ships or runs it for you. Whether your use is covered is yours to judge.
- **Python 3.12.** OpenSeesPy's Windows build is made for Python 3.12 alone (it loads `python312.dll`), so the adapter keeps a `pyproject.toml` that asks for 3.12, and uv fetches that Python when you have no other. The first run takes a minute; later runs find the environment again.
- **How it solves.** Every member is a chain of OpenSees elastic beam-columns (`elasticBeamColumn`, no shear deformation, as `ginnung.frame`), cut at every joint, where a tapered member's section changes, and at every one of the 17 stations the diagrams are read at: every number of the result (moves and turns at the stations, the five diagrams, the reactions) is one OpenSees computed, none interpolated by us. A joint off a member's axis is tied to it by an elastic arm a million times as stiff, as in `pynite.frame`. OpenSees' 3D beams take only even loads over part of their length; a load that grows along a member is given to them as an even load plus three even loads from Gauss points to its end, which is exact (what a beam does under an even load from a point is a polynomial of the fourth degree in that point).
- **Checked against `ginnung.frame`** on the same frames and loads as `pynite.frame` (a portal under its own weight, snow, wind with point loads and a combination; two beams that cross where only one is joined; a lintel beside its columns and on their tops; a tapered lintel under a drift, wind growing up a column and point moments): every displacement, reaction and diagram agrees to 1 part in 100,000 (1 in 50,000 where joints lie off an axis), and the events word for word.

#### `calculix.frame`

```bash
lite-step sim add calculix.frame          # then "solver": "calculix.frame" in the scenario; ccx on PATH or in LITE_STEP_PROGRAM_CCX
```

- **Licence.** CalculiX is GPL 2 or later. The adapter (MIT) writes an input file, starts the unchanged `ccx` as a program of its own and reads what it prints: that is use, not a derived work, so nothing of the GPL reaches the adapter or your project. You install CalculiX yourself; Ginnung never ships it. Measured with CalculiX 2.24 (conda-forge's Windows build: put its `Library/bin` and `Library/mingw-w64/bin` on `PATH`, or `ccx` will not find its libraries). `ccx -v` exits with 201 but prints its version, which is all the runner reads.
- **How it solves.** Every member is a chain of CalculiX' U1 beam elements (a two-node Timoshenko beam, in CalculiX since 2.21), cut where `opensees.frame` cuts it. Its shear stiffness is made a million times what the section has, so it bends as `ginnung.frame`'s Euler-Bernoulli beams do. U1 takes no load along its length: each element's share of a line load or its own weight is given to its two ends as the loads that hold the same moves (Hermite shape functions, three Gauss points: exact for a load that varies linearly), and the inner forces get the element's own fixed-end forces back. A load on a support is the support's at once. Every number CalculiX writes is at most 20 characters: CalculiX reads 20 and drops the rest without a word (`-1.77635683940025e-15` was read as `-0.177`, and a cantilever came out 4 parts in 10,000 off).
- **What it cannot do as `ginnung.frame` does.** U1 turns about its axis with G (Iy + Iz), not G J. The adapter gives each member the Poisson's ratio that makes G (Iy + Iz) its G J where CalculiX takes one (under 0.5); for most timber and steel sections none does, and the member turns stiffer than it is (11 times for 200 mm square timber with G = E / 16). The result names every such member in an `assumed` event. In a frame's plane nothing turns, and nothing changes.
- **CalculiX' own reaction (`RF`) is not read.** For U1 (2.24) it holds the axial part with the wrong sign: a column standing on its support read as pulled down, and an inclined cantilever's support pushed along its axis the wrong way. What a support carries is summed from the end forces of the elements that meet it.
- **Checked against `ginnung.frame`** (CalculiX 2.24, the frames `opensees.frame` is checked on): a portal under its own weight, snow, wind in its plane with a point load on the lintel, and a combination; two beams that cross where one is joined; a lintel on its columns' tops; a tapered lintel under a drift, a wind growing up a column and a moment: every displacement, reaction and diagram agrees to 1 part in 100,000, and the events word for word. Out of the frame's plane U1's torsion shows: wind across the portal moves it 3 % less than `ginnung.frame` says, and a lintel 40 mm beside its columns bends them sideways 0.4 % less (its reactions and its forces in the plane agree to 1 in 10,000). Without CalculiX, a recorded run (`lite_step/tests/fixtures/calculix/inclined-cantilever.dat`) is read back by the adapter and checked the same way.

#### `energyplus.heat-year`

```bash
lite-step sim add energyplus.heat-year    # then "solver": "energyplus.heat-year"; energyplus on PATH or in LITE_STEP_PROGRAM_ENERGYPLUS
```

- **Licence.** EnergyPlus' licence is BSD-3-Clause with a fourth clause on its name: free to use, also commercially and as a service; a changed EnergyPlus may not be called EnergyPlus. You install it; Ginnung never ships it. Measured with EnergyPlus 26.2.0 (the Windows zip, unpacked: no installer needed).
- **How it solves.** The same scenario as `ginnung.heat-year`, the same `thermal` export, the same items back (`air`, `heating`, `cooling` when asked, `weather`, `events`). Each room is an EnergyPlus zone; each wall, roof and floor one layer that has its U-value (less the films of EN ISO 6946, since EnergyPlus adds its own) and the heat it stores; a window is EnergyPlus' simple glazing (its U-value, its g-value times its glazed share), set in a wall of its room facing its way (or a sliver of wall of its own, said by name); the ground is the scenario's temperature all year; the export's shade on each window is given hour by hour (`Schedule:File`); an ideal heater, and an ideal cooler where asked, holds each room. A wall between two rooms of the run is written once (EnergyPlus makes its other side). EnergyPlus' hours (4 steps an hour, warm-up days left out) are read from its SQLite output.
- **What EnergyPlus counts that `ginnung.heat-year` does not, and the other way round.** EnergyPlus puts the sun on walls and roofs; its ideal heater warms the air alone, which reaches a wall by convection (about 2.5 W/m2K), where EN ISO 6946's inside film of 0.13 m2K/W (7.7 W/m2K) counts radiation from warmer surfaces too. On a thin, heavy wall the film is much of its resistance, so EnergyPlus needs less heat: the 6 x 4 m concrete box of `test_a_closed_box_loses_what_the_hand_calculation_says` at -12 °C needs 5,651 W in EnergyPlus against 10,341 W by hand. Given the standard's films as fixed coefficients, the same document needs 10,377 W (0.3 % over the hand value, which takes air at 0.34 Wh/m3K): the export is the hand calculation's, the difference is EnergyPlus' physics.
- **On the examples** (Chicago O'Hare TMY3, the weather file EnergyPlus ships; `ginnung.heat-year` 0.6.0 against EnergyPlus 26.2): the villa needs 39,925 kWh in EnergyPlus against 64,538 kWh (-38 %), its peak 14.6 kW against 20.0 kW; room by room -23 % to -47 %, the hours of each room correlated 0.965 to 0.996, the months the same shape. Without the sun on walls and roofs EnergyPlus' year is 45,477 kWh (-30 %): about 8 points are the sun, most of the rest the inside films on its 180 mm concrete walls (U 3.85). Its roof room gets warmer in EnergyPlus (36.0 °C at most against 32.7 °C; 933 hours over 26 °C against 605). The villa's export has no roofs and no ceilings between storeys, and 19 windows without a g-value (the scenario's is taken, by name). The cabin has no room in its model; with one added (a scratch copy, not the example) only its windows and door have U-values: 885 kWh against 844 kWh (+5 %), its peak 471 W against 447 W, 39.6 °C at most against 41.6 °C. EnergyPlus took 4 s for the villa's year, 1 s for the cabin's; `ginnung.heat-year` 97 s for the villa (most of it reading the model).

#### `fds.fire`

```bash
lite-step sim add fds.fire                # then a scenario with "solver": "fds.fire"; fds on PATH or in LITE_STEP_PROGRAM_FDS
```

```json
{ "scenario": "1.0", "name": "window-fire", "title": "The south window's frame on fire, a cold day", "solver": "fds.fire",
  "inputs": { "burning": ["sweep:frame_sill:window:win_south:wall:log_wall_south", "…the frame's other three members"],
              "peak_kw": 500, "growth_s": 75, "duration_s": 120, "frame_s": 5, "outside_c": -15, "inside_c": 20,
              "cell_m": 0.1, "processes": 8 } }
```

- **Licence and install.** FDS is public domain. You install it (the Windows bundle from NIST; its installer is a zip that unpacks anywhere: point `LITE_STEP_PROGRAM_FDS` at `FDS6/bin/fds.exe`, and the adapter finds Intel MPI in `bin/mpi/` beside it). The first run with more than one process makes Windows ask whether `mpiexec`/`hydra_service` may use the network: the processes only talk to each other on this computer, so private networks only (or no) is enough.
- **Every property of matter is the model's.** FDS' `MATL` (density, conductivity, heat capacity, emissivity) and `REAC` (fuel formula, heat of combustion, soot and CO yields) are written from the `materials` export, which reads the IFC's material property sets: in a Lite-STEP model, the material library (`lite_step/materials/dk.py`), where solid wood carries `Pset_MaterialOptical` and `DK_Burning` with their sources (the FDS User's Guide and the SFPE Handbook). Nothing is filled in by the adapter: an element whose material states less is a surface that passes no heat (`ADIABATIC`), named in the result's events; a burning element whose material does not say how it burns is refused by name.
- **How it solves.** The voxels (with their owners) are FDS' grid, cell for cell, with 0.5 m of air around the model and 1 m above, open to the outside there. A solid is every cell inside the surfaces (what neither the outside air nor a room's air reaches); each element is boxes of one surface: its material, as thick as the element (per cell the shortest run of the element's cells along x, y and z; the median over its cells), conducting heat in one dimension through each face to the outside temperature behind. The burning elements are a burner (`HRRPUA`, t-squared to the peak) of their own material.
- **What you see.** A `cloud`: the rooms' air temperature, smoke thickness and visibility on a lattice; every element that conducts heat, temperature on its faces and, where it is at least three cells thick and not burning, halfway in (Datum grades an element from its nearest points, so a point that shares the face's voxel would pale the face). A burning element's faces show the flame on them (the gas half a cell out): FDS prescribes a burner's burning and keeps its own surface cool (the fuel gas leaves it cold), so its surface temperature would show a burning frame as cool. `hrr` is FDS' heat release, frame by frame.
- **What it warns of.** A room whose air is one with the outside air at this grid (no roof, a window without a pane, a door standing open) is named in the record and on the console: it starts at `inside_c` but is outside air within seconds. An element that lies under others at this grid (moss between two logs) is shown at the faces of what covers it nearest, and the record names it.
- **Time.** At 0.1 m FDS takes about half a second per step with four processes on the cabin; a step is a few hundredths of a second of fire. Two minutes of fire is about an hour on eight processes. `cell_m` 0.2 is eight times fewer cells and a quick look.
- **Measured (cabin 05b, south window frame, 500 kW, 2 minutes, 0.1 m):** 8 meshes of 10 × 72 × 48 cells (276,480), 2,016 boxes, 6,011 FDS devices; 69 minutes on eight processes of a six-core desktop. The cloud holds 5,687 points over 97 owners: the room's air 324, each log 88–448, each moss strip 0–24, each frame or cladding member 6–21. The frame's faces peak at 805 °C, the log above the window at 320 °C, the room's air at 78 °C with 2.8 m visibility.

#### `openfoam.air`

```bash
lite-step sim add openfoam.air            # then a scenario with "solver": "openfoam.air"; Docker running
```

```json
{ "scenario": "1.0", "name": "frame-hot", "title": "The south window frame at 900 °C, open to the sky", "solver": "openfoam.air",
  "inputs": { "hot": ["sweep:frame_sill:window:win_south:wall:log_wall_south", "…the frame's other three members"],
              "hot_c": 900, "start_c": 20, "ambient_c": 20, "duration_s": 1800, "frame_s": 30, "cell_m": 0.1, "processes": 8 } }
```

- **What it is.** Heat and air moving together, as heating, cooling and ventilation studies solve them: OpenFOAM's `chtMultiRegionFoam` (transient conjugate heat transfer). The air is one fluid region (a perfect gas with gravity and buoyancy, k-ω SST turbulence, radiation between surfaces by fvDOM); every material is one solid region that conducts heat in three dimensions, through itself and across every contact with another (a frame into the log it sits in). The `hot` elements are held at `hot_c` on every face. The domain's sides and top are open: air leaves freely and comes in at `ambient_c`; the ground under the model passes no heat.
- **Install.** Docker, running. The adapter pins `opencfd/openfoam-default:2406`; Docker fetches it on the first run (about 2 GB). The case is written beside the run (`work/case`), copied into the container to run (a Windows folder mounted in Docker is slow for OpenFOAM's many small files), and the fields it needs copied back.
- **Every property of a solid is the model's** (`materials`): density, conductivity, heat capacity and emissivity. An element of layers is one solid (density by thickness, heat capacity by mass, conductivity in series, emissivity of the first layer). An element whose material says too little passes no heat and is named. The air's properties are the adapter's, and the record says so.
- **What you get.** `air_t` (the air's temperature on the grid), `air_v` (its velocity on the grid: Datum draws its arrows), `solids` (each element's temperature at points about 0.3 m apart on its faces and at its middle), `events` (per room its air's range and fastest air; the hottest elements).
- **Cell averages.** A temperature is the mean over a cell of `cell_m`. Heat gets only millimetres into wood in minutes, so the cell of a log next to a 900 °C frame reads a few hundred degrees after half an hour while its face is far hotter.
- **Not yet:** the age of the air (OpenFOAM's source terms cannot weigh it by the gas's density without compiled code), wind, sun, moisture, fire.

## 3c-bis. Signing in from this computer (`tools/auth`)

```bash
lite-step auth login                  # production; --api <https address> for another (`staging` reads GINNUNG_STAGING_API)
lite-step auth status                 # who, where, until when (--json for tools)
lite-step auth logout                 # revokes the token at Ginnung and forgets it here
```

- **How.** The device flow (contract `device-auth`): the command prints a short code and opens Ginnung's sign-in page; you sign in there, check the code matches and approve. Nothing is typed into the terminal. The command then trades the WorkOS session for a Ginnung **device token** (30 days, `POST /auth/device/exchange`) and forgets the session.
- **Where the token lives.** The operating system's keychain: Windows Credential Manager (`ginnung:<api>`), the macOS login keychain, or Secret Service through `secret-tool` on Linux. Without one, `--allow-file` writes `~/.ginnung/client-token.json` (mode 0600) instead; without that flag it refuses. `~/.ginnung/auth.json` holds this computer's device id and who is signed in where, never a token.
- **Renewal.** A tool asking for the token renews it once it is a day old (`/auth/device/renew`), so a computer in use stays signed in. Offline, the current token is used until it expires, with a warning. A token Ginnung refused (revoked in Connected apps, account gone) signs this computer out.
- **One per computer.** Signing in again replaces the earlier token for this computer; Connected apps in the app lists it by this computer's name and can revoke it.
- **For programs:** `lite-step auth token [--api …]` prints `{"api", "token", "expiresAt"}` (exit 3: not signed in; exit 4: refused, now signed out). Renewals take a lock (`~/.ginnung/renew.lock`), so two programs asking at once never renew the same token twice. `login` also writes `~/.ginnung/lite-step.json` (this Python and this checkout; no secret), which tells Git's helper and the agent's MCP server how to ask.
- Used by `lite-step project` (below), and by VS Code: its **Ginnung: Sign In** runs this same sign-in, and its Git helper and issue tools ask `lite-step auth token` (section 4b). Blender's panel signs in through it too (section 1).
- **Checking a ticket** (`local-bridge` 2.0): `lite-step auth verify --ticket TICKET --nonce NONCE [--api …]` prints `{"api", "sameUser": true, "device": {"kind", "name"}}` or `{"api", "sameUser": false, "reason"}` (same exit codes as `token`). Blender's and VS Code's bridges run it on a ticket a local program brought; `status --json` gives them `deviceId`, the audience the program names.
- **A local ticket** (contract `device-auth` 0.2): `lite-step auth ticket --audience DEVICE --nonce NONCE [--api …]` prints `{"api", "ticket", "expiresAt"}` (same exit codes as `token`). Ginnung Datum, signed in on this computer, names its device id, a nonce and its API in the hello of every control connection (`native-control` 0.34); the ticket proves to it that this computer's sign-in is the same Ginnung account. It is good for 60 s and one use. The token goes only to an API this computer is signed in to, whatever a listener names (otherwise exit 3). VS Code's Datum client sends one when Datum is signed in, else the secret from Datum's `~/.ginnung/datum/control-<port>.json`, and keeps the 10-minute resume secret Datum hands back. If Datum is signed in to another account, it refuses, and VS Code says so.

## 3d. A Ginnung project from any terminal (`tools/project`)

```bash
lite-step project clone P0001 my-project     # the project's repository, cloned
lite-step project push my-project -m "feat(model): a wider door"
lite-step project pull my-project
lite-step project migrate my-project         # model/ -> project/ (staged, not committed)
```

- It speaks **Ginnung's API**, not a socket on this machine. Each command asks for a short-lived Git token (`POST /git/tokens`, read scope for clone and pull, write scope for push) with your client token: `GINNUNG_CLIENT_TOKEN`, else the one `lite-step auth login` keeps in this computer's keychain (section 3c-bis), else `~/.ginnung/client-token.json` (`{"token", "apiBaseUrl"}`). Signed out, it says so and names `lite-step auth login`.
- **The Git token is in no argument and in no file.** Git gets it from a credential helper that reads the environment of that one command; the clone's remote `ginnung` is the plain address.
- A project made in the app and cloned before its first build has no `ginnung.json` yet. `clone` then writes the one Ginnung's token reply names, as given, and says so; your first push commits it. It never makes one up, and never replaces one the repository carries. The reply's file is checked against its schema first (contract `repo-files`, `ginnung.schema.json`, by hand: no jsonschema dependency); one that breaks it is refused, every problem named by its path, and nothing is written.
- **A new project's `.gitattributes`.** Cloning an empty project writes `project/** -text` into `.gitattributes` (contract `ginnung-folder`), so Git never rewrites the line endings of the model's files and their hashes are the same on every computer; your first push commits it. A project with history is not changed: `clone` says whether its `.gitattributes` carries the line (`attributes`: `present` or `absent`), and `migrate` adds it.
- `push` stages everything, commits when something changed (`-m`, else "Update the model") and pushes `HEAD` to the project's `main`. The project is the one `ginnung.json` names.
- **`migrate` moves a clone from `model/` (layout 1) to `project/` (layout 2, contract `git-workspace` "The repository layout")**, by the contract's rules (`lite_step/project_layout.py`, held to the contract's cases): `output.py` to `project/models/main/`, `site.py` to `project/models/site/output.py`, `modules/`, `views/`, `layers/` and the like to the same names under `project/`, an evidence scene's `scene.json` to `evidence.json`, everything else into `project/models/main/`. It writes `project/scene.json` and the `.gitattributes` line, all with `git mv` (history follows), staged and not committed: review with `git status`, then push. Untracked files under `model/` (the compiled `output.ifc`) move too, so no `model/` is left. Refused, naming why: uncommitted changes under `model/`, both folders, no model in `model/`, several IFCs and no `output.py`. Needs no token. **Not yet:** Ginnung's services read and write `model/` until every service moves together; push a moved clone only after that day.
- **A model in `project/models/<id>/` imports the project's shared code** as the package `modules` (`project/modules/`): importing `lite_step` (and `lite-step <file>`) puts `project/` on `sys.path`, so `import lite_step` must come first.
- **Testing what an agent does with a model:** build the model here, push it, then ask Gróa in the app only for what you are testing (a simulation, a check). The model is then exactly the one you made.

## 3e. Textures (`tools/textures`)

A project's own textures, beyond the eight that ship with Lite-STEP. CC0 texture sets from [Poly Haven](https://polyhaven.com), fetched once by a person and kept in the project as plain files (contract `surfaces`, "Texture files and the lock"):

```bash
lite-step textures add red_brick                 # colour, normal (nor_gl) and arm maps at 1k
lite-step textures add red_brick --res 1k,2k --maps diff,nor_gl,arm
lite-step textures add some_plaster --size-mm 2000,2000   # when Poly Haven states no size
lite-step textures check                         # every file present, every hash matching, NOTICE complete
```

- **Where:** `model/textures/` when run from a project's root (else `./textures`, or `--dir`): `<slug>/<slug>_<map>_<res>.jpg`, `textures.lock.json` and `NOTICE.md`. That is the folder beside the model file, which is where the compile looks.
- **What is recorded:** per texture the real size of one repeat (`sizeMm`, Poly Haven's `dimensions` in millimetres, rounded), and per file its `sha256` and byte count, with authors, licence (`CC0-1.0`), the asset's URL and the date. Each download is checked against the md5 and size Poly Haven's API states before anything is written; a mismatch writes nothing.
- **Maps:** `diff` (colour), `nor_gl` (normals, OpenGL convention) and `arm` (ambient occlusion, roughness and metalness in R, G and B), optionally `disp`.
- **How a compile uses it:** a registry material names its picture by slug (`Surface(asset="red_brick")`). When the project's lock lists that slug, the compile takes every map the lock holds, checks each against its `sha256`, copies them beside the IFC and lists them in `<name>.surfaces.json`; otherwise it uses the bundled colour map. The registry's size of one repeat wins; a surface that states none takes the lock's. A file that is missing or changed is a warning naming it, and that map is left out (no colour map: the material renders flat). A compile never downloads.
- **In Blender:** the normal map goes into the material's normal input and the `arm` map's green and blue into roughness and metalness; without an `arm` map the material's own roughness and metalness apply.
- **Poly Haven's terms** (checked 2026-12-04): the assets are CC0; the API is free for any use, asks for a unique `User-Agent` on every request (ours is the generic `lite-step-textures/1.0`, with no person or project in it) and for the person to see that the assets come from Poly Haven: `add` prints "Powered by Poly Haven" and `NOTICE.md` carries it. The API is called only when a person runs `add`.
- **Tests:** `lite_step/tests/test_tools_textures.py` runs offline against a recorded answer; `LITE_STEP_LIVE_POLYHAVEN=1` adds one test against the live API.

## 3f. Ginnung Datum (`tools/datum`)

[Ginnung Datum](https://github.com/ginnung-tech/datum) is the app that shows a model, plays a simulation result and
renders views. Its source is [`ginnung-tech/datum-source`](https://github.com/ginnung-tech/datum-source); releases
(the headless renderer and the full app, per platform) are published on `ginnung-tech/datum`. It replaces the
headless-browser renderer that lived in `tools/render`.

```bash
lite-step datum setup                     # asks, in order: installed? a local source? download? (or none)
lite-step datum setup --source ../datum-source --godot <Godot build>   # the same, without questions
lite-step datum setup --none              # work without Datum
lite-step datum status                    # the choice, and whether it can render
lite-step render output.ifc               # render_north.png ... render_iso.png beside the IFC, each with
                                          # render_<side>.elements.json: what is in it, closest first
lite-step render output.ifc --sides iso top --size 1600 --out renders
lite-step render output.ifc --shared       # in the Datum window on the control port instead of an engine of its own
lite-step datum open                      # show the project around this folder in the Datum window
lite-step datum open model.py --evidence bay-2 --play egress-01   # a model file, then a scene and a result
lite-step datum slides review/deck --out review/datum   # every slide as Datum draws it, by an engine of its own
lite-step datum slides review/deck --out review/datum --shared   # in the window on the control port instead
lite-step datum slides review/deck --out review/datum --caption  # each slide's title and about drawn over it
```

**Pictures come from Datum.** Every picture a workflow makes or looks at is drawn by this computer's Datum, so
what an agent checks is what a person sees in the app:

- a model's views: `lite-step render` starts an engine of its own over pipes, as `datum slides` does, and stops it
  (`--shared` draws in the Datum on the port instead, which then shows that model; `--port`, `--require-running`);
- a presentation's slides, the rubber-ducky flow's included: `lite-step datum slides <project> --out <folder>` starts
  an engine of its own, opens the project in it, shows each slide's view and captures it, with the model, the
  evidence layers and the slide's marks (`01-<view>.png`, ...), then stops it. It talks to that engine over pipes:
  no control port, so the window a person has open is not used, a closed window cannot stop a review, and a
  sandbox that refuses loopback sockets does not matter (`--shared` draws in the Datum on the port instead). Look
  at these rather than pictures drawn another way. `--caption` draws each slide's title and about over its picture
  as the presentation strip shows them (the view's title and about when the slide has none; a slide with neither
  is drawn plain, with a warning). It needs a Datum of native-control 0.50 or newer and is not offered with
  `--shared` (Datum's `capture` command line takes no caption yet);
- the factor test harness's photos: `tools/factortest` sends each job to Datum (`stage.render`, native-control 0.46);
- measuring: `tools/survey` senses through Datum's `sense`.

`datum open`, the harness's photos, `datum slides --shared` and `render --shared` reach the Datum on port 8765 (the one VS Code uses) and start it when none runs.

**One Datum, several clients.** A running Datum serves every client on its port; nothing is gained by a second one,
and a second one cannot listen on a port that is held.

- **Connect only:** `--require-running` (`datum open`, `datum slides`) or `LITE_STEP_DATUM_REQUIRE_RUNNING=1`
  (those two, the factor test harness and anything else that goes through `ensure_running`) never starts a Datum:
  with none reachable the command fails at once with `No running Datum reachable on port N`. An agent that works
  on a Datum someone else started, or in a sandbox, sets the variable.
- **A held port is never started on:** when the port does not answer from this process but
  `~/.ginnung/datum/control-<port>.json` names a Datum that runs, the command stops and says so. That is what a
  sandbox which blocks `127.0.0.1` sees: run the command where loopback is allowed. A port is asked three times
  before it counts as silent.
- **One window, one project:** two clients that open different projects on one Datum take the window from each
  other. `datum slides` checks which project the Datum shows when the pictures are done and fails, naming the other
  project, when it is no longer its own; a client that needs its own model for a while takes another port
  (`--port`).

- **What is in each picture:** `render_<side>.elements.json` is the capture's own list (native-control `capture`):
  the elements in view, closest first, at most 100 (`elementsTotal`, `elementsTruncated`), each with `distanceMm`,
  `visibleShare` (its share of the pixels) and `visibility` (`state`, `occludedBy`, `screenBox` in pixels), plus
  the `camera` it was taken from. The vision validator reads it to name what it sees. Listing costs about 1 s a
  view (visibility rays); a search that renders many views uses `sense` instead (native-control 0.26), which
  does not list.
- **The choice** is kept in `~/.ginnung/datum.json` (`$GINNUNG_CONFIG_DIR` moves the folder) as
  `{"kind": "source" | "app" | "headless" | "none", "path"?, "godot"?}`, read strictly: an unknown field or kind is
  an error naming the file.
- **Installed:** the installer is coming. Setup looks in the folders it is planned to use (Windows
  `%LOCALAPPDATA%\Programs\Ginnung Datum`, `%PROGRAMFILES%\Ginnung Datum`; macOS `/Applications/Ginnung Datum.app`;
  Linux `~/.local/share/ginnung-datum`, `/opt/ginnung-datum`; `ginnung-datum` on the PATH) and in
  `~/.ginnung/datum/<headless|app>/<release>/`, where a download goes.
- **A local source** is a folder with `engine/project.godot`, `tools/ginnung_native` and `tools/ifc_bundle`, plus the
  Godot build its README names. Setup offers a clone it finds beside this checkout (`datum-source`, `datum` or
  `ginnung-native`). This is the only kind `lite-step render` drives today.
- **A download** asks the releases for the newest one and picks the file whose name holds this platform
  (`windows`/`win64`, `macos`/`mac`/`darwin`, `linux`) and `headless` exactly when the headless renderer is wanted;
  its sha256 is checked when the release gives one, and a `.zip` or `.tar.gz` is unpacked. There is no release yet,
  and an installed or downloaded Datum is refused by `render` until the release documents its command line.
- **No Datum** is a choice like the others: kept, never asked again. Then `lite-step render`, the vision validator
  outside Gróa and opening a model in Datum from the IDE do not work; each refuses with exit 2 and says so.
  Compiling, tests, Lapin, Blender and the simulations' solvers do not need Datum.
- **How `render` works** (`tools/datum/drive.py`, in its own process, since the Datum source has a `tools` package
  of its own): it bundles the IFC the way Datum opens models (`python -m tools.ifc_bundle` in the source, with this
  Python: it needs ifcopenshell 0.9), starts Datum's engine with a window (render mode; a capture needs pixels),
  loads the bundle, frames every drawn element from each side (`camera.frame`, margin 0.08) and captures the `rgb`
  pass at `--size` (1024) square. It stops only the engine it started. Exit codes: 0 rendered, 2 no Datum that can
  render, 3 Datum failed (its message and the end of its log are printed). The 401-element chain example takes
  about 20 s for six views on a desktop, most of it starting the engine.
- **How `open` works:** it shows a project (the clone around the folder, the one holding `model/output.py`:
  `project.open`, with its layers, evidence scenes and simulation results), or a model file (a `.py` is compiled,
  then the IFC is bundled into `~/.ginnung/bundles/` and loaded with `model.load`), then `--evidence` opens a scene
  and `--play` a result. It talks to the Datum on control port 8765 (`--port`), the VS Code extension's
  `litestep.nativePort` default, so both reach the same window, and starts the chosen Datum with a window when
  none listens there (`ginnung_native run --detach`: it keeps running for the person). Agents end a local task
  with it (Heimdal's skill, "Show the person"). The VS Code extension's Ginnung Native commands read the same
  `datum.json` when `litestep.nativePath` is empty, so Datum is set up once.
- **Gróa** does not use this: its machines stage their own renderer (`tools/vision-renders.py`). Datum headless on a
  Gróa machine is a separate step.
- **Tests:** `lite_step/tests/test_tools_datum.py`; the real render runs when `LITE_STEP_TEST_DATUM` names a Datum
  source and `GODOT_BIN` its Godot build.

---

## 3g. Duck: an agent's visual work as frames (`tools/duck`)

An agent that aligns a camera, traces a picture or compares an outline reasons with pictures. `tools/duck` writes each
such step as a **frame**, and the frames shown as slides are the **duckies** (the duck method's slides and views): the evidence the step used (a photo, a drawing, a point cloud), the camera it used, and the
agent's notes pinned to the pixels and places it reasoned about. The frames are an ordinary presentation of the project
(`project/presentations/<name>.json`, one view per frame in `project/views/`, the pictures as `frames` layers in
`project/layers/`), so Ginnung Datum plays them and the person and the agent look at the same thing. A step that went
wrong is corrected where it is seen: a wrong label on a pixel, a camera that was refused, a mask that leaked.

```python
import json
from pathlib import Path

from tools.duck import Deck, Survey, labels, at, note, circle, look_at, outline, trace
from tools.duck.story import new_repo, survey_frames, camera_ring

new_repo("trial-repo", project_id="P9003", name="Empire State", ifc="output.ifc")   # only for a model given as an IFC
deck = Deck("trial-repo", title="How the model was fitted to its pictures", evidence_root="trial")
photos = deck.layer("survey-pictures", "The survey's pictures")
survey = Survey("trial")                                   # trial/survey/: sources.json, cameras.json, shape/, ink/
survey_frames(deck, survey, "v19", pictures=photos, fits=deck.layer("survey-fits", "Cameras tried"),
              shapes=deck.layer("survey-shapes", "Outline against outline"), inks=deck.layer("survey-masks", "Masks"))
tip = json.loads(Path("trial/placement_site.json").read_text())["tip"]["site"]      # a figure is read, never typed
deck.frame("tip", "Where the placement puts the tip", about=f"placement_site.json: tip {tip}", camera=look_at((120, -150, 95), tip),
           show={"site-cloud": {"pointSizePx": 2}}, notes=[circle(world=tip, tone="warning")])
deck.write()
```

- `Layer.frame(id, picture, camera)` takes a survey camera (perspective or ortho, IFC metres). An ortho camera makes the
  picture a drawing: Datum stands it at true size on the plane through the origin.
- `Deck.frame(..., through=photo, opacity=…)` looks through the picture's own camera; give `camera=` as well to stand
  back and see the picture in the model. `hide_model=True` shows the evidence alone. `show=` names the other layers
  (clouds, meshes; `Deck.adopt(folder)` takes one a tool already wrote).
- Notes: `note`, `circle`, `line`, `dimension`, `polyline`, `path`, each at a pixel of the picture (`px=`), a place
  (`world=`, `ref=`) or the screen. `labels([...])` sets notes that would overlap in a column with a line to each place.
- **Measured evidence is drawn in 3D** (native-control 0.47, Datum 0.47 or later): `outline(refs, text=…)` is the
  compiled elements' own outline, drawn by Datum through the slide's camera; `trace(points, values=…, range=(1.5, 3))`
  is a measured outline as world places (IFC metres, written less the origin offset like every world note),
  coloured by its values and dashed where the model stands in front. `python -m tools.survey outline` writes one
  per photo (`outline.json` `trace`). A pixel anchor is for words that point at a picture, not for a measurement:
  words and figures stand on the screen with leaders (`labels`) to the 3D places.
- `survey_frames` tells one survey source in order: the picture, its named points, every camera tried with why it was
  refused, the frozen camera with each point's miss, the outline comparison in false colour with its largest findings,
  and the mask the outline was read from.
- **A frame assembles; it does not measure and it does not estimate.** Every figure on a frame is read from a record
  the work left behind (a JSON file of the survey, a tool's result, the trial's notes) when the frame is written, in
  the record's own units, and the frame's text names the file. A note stands where the record places it: a shape
  finding is drawn in the band whose edge distance is the finding's `maxMm`, as a bar from the model's edge column to
  the picture's (`finding_notes`); a finding the record cannot place is counted and left off. A figure that exists only
  in prose is quoted with its file and said to be quoted. Never type a number, a point or a verdict into a story
  script, and never place a note by looking at the picture's colours.
- `deck.subject(refs)` names the model's elements the deck is about: every later step that shows the model over a
  picture (opacity below 1, the model not hidden) gets `outline(refs)` in the result tone, 3 px wide, unless the
  step brings an outline of its own. `deck.run_frames(layer, frames)` adds one step per video frame through its
  solved camera (`graph_camera(R, c, K, size)` turns a factor graph camera into a frame's survey camera).
- What Datum would refuse (a pixel outside its picture, a second frame of one name, a camera of another kind) is
  refused when the frame is written. Needs Pillow and numpy; Datum 0.44 or later plays the result.

## 4. Who may connect (Blender and VS Code)

Both tools listen on this computer only (`127.0.0.1`), and a web page can reach that address. So each connection is checked before it is accepted:

| Connection | Accepted? |
|---|---|
| A program on this computer (no `Origin` header): VS Code pushing to Blender, `lite-step blender push`, Ginnung Datum's issue nudge to VS Code | Yes, once it proves who it is (below) |
| A web page whose origin is on the allowlist | Yes, after a handshake |
| Any other web page | No: refused with a bare `403`, before anything is sent |
| A request whose `Host` is not `127.0.0.1:<port>` or `localhost:<port>` | No (this stops DNS rebinding) |

- **Production works out of the box.** One origin is built in, `https://ginnung.tech` (the Ginnung web app), so it connects with no setting. Every other web page is refused until you add its origin; nothing else is built in, not even a staging or self-hosted deployment of the same app.
- **Extra origins** go in a setting, added to the built-in one:
  - **VS Code:** in your *user* settings (`settings.json`), for example
    ```json
    "litestep.allowedOrigins": ["https://app.example.com"]
    ```
    It is a user setting only: a workspace's `.vscode/settings.json` cannot add an origin, so opening someone else's folder never lets a site in.
  - **Blender:** Preferences > Add-ons > Lite-STEP > *Allowed web origins*, for example `https://app.example.com` (separate several with commas).

  Restart the server afterwards. A refused page is logged locally with its origin and a pointer to this setting.
- **An entry is one exact origin**, such as `https://app.example.com`. It must be `https://`; `http://` is accepted only on `localhost` or `127.0.0.1` (for example `http://localhost:5173` for a dev server). Wildcards, paths and a trailing slash are refused, and the tool tells you which entries it ignored.
- **Why this is enough.** A page cannot set or forge its `Origin` header, and a browser sends `Origin: https://app.example.com` only for a page it loaded from that site over verified TLS. That is why entries must be `https://`, and why there is no token, pairing code or call to any server.
- **The handshake.** The tool sends `hello`. A web page must answer `status: "connected"` within 5 seconds and send nothing before it; until then it is sent nothing else.
- **What a web page may send.** To VS Code: `.py` and `.ifc` files, saved in a new folder of the workspace. To Blender: `.ifc` only, and it can never name a `.blend` file on your disk to open (`blendPath` is honoured from local programs only).
- **A push is your action.** VS Code sends your model only when you press Push (or Push as New Project), and only to pages that completed the handshake. Saving a file sends nothing, and neither does a page connecting. If no page is connected, the push fails and says so; nothing is queued. The tool never asks a page to erase anything.

**A program on this computer proves who it is** (contract `local-bridge` 2.0). The tool's `hello` to it carries a fresh nonce, this computer's device id when it is signed in (`lite-step auth login`), and the path of a secret file it wrote for this listen: `~/.ginnung/blender/bridge-<port>.json` or `~/.ginnung/vscode/bridge-<port>.json`, readable by you only, removed when the server stops. The program answers with one of:

- **a ticket**, when both sides are signed in to the same Ginnung API: it asks Ginnung for one naming the tool's device and nonce, and the tool checks it with `lite-step auth verify`. That proves the same Ginnung account. The tool hands back a resume secret good for 10 minutes, so VS Code's next pushes ask Ginnung nothing;
- **the secret** from that file: the same OS user. This works offline and with no sign-in.

Anything else (nothing, a wrong secret, a ticket of another account, a 1.x program that pushes at once) is closed with code 4403 and the reason (`required`, `secret`, `ticket:other_user`, …), and nothing it sent is read. A ticket the tool could not check (it is signed out, or Ginnung did not answer) closes with `ticket:unverified`; VS Code and `lite-step blender push` then try once more with the secret. So another OS user's program on the same computer is refused, and revoking this computer in *Connected apps* ends its tickets. A program running as you can still read the secret file, as it can read your keychain: that is not claimed to be stopped. If the tool cannot write the secret file, it lets local programs in as before and says so in its log.

---

## 4b. Resolve issues with your own agent (VS Code)

A modelling issue is a BCF topic. When you submit one in the Ginnung native app with the resolver **Local IDE**, it is published Open, assigned to you and labelled `Local agent`, and nothing starts on the server. Your own coding agent (Claude Code, VS Code's agent, any MCP client) picks it up here, on your own subscription.

### Connect once

1. In VS Code: **Ginnung: Sign In**. It shows a code and opens Ginnung's page; check the code matches and approve. This is the same sign-in as `lite-step auth login` (section 3c-bis): one per computer, in the OS keychain, shared by the terminal, VS Code and Blender, listed in *Connected apps* as "VS Code on <computer>". **Ginnung: Sign Out** signs the whole computer out.
2. Nothing to paste. VS Code runs `lite-step auth` from `litestep.pythonPath` and the lite-step checkout it uses (`litestep.liteStepPath`).
3. The BCF server is `<litestep.apiBaseUrl>/bcf/2.1` (`https://api.ginnung.tech/bcf/2.1`). For another BCF-API 2.1 server, set `litestep.bcfBaseUrl`. Both are *user* settings only: a workspace cannot send your token elsewhere.
4. Give your agent the tools:
   - **VS Code's agent** (VS Code 1.101 or newer) gets them with no setup: one MCP server *Ginnung issues (P0003)* per open project folder.
   - **Claude Code or another agent:** run **Ginnung: Set Up Agent Issue Tools (MCP)**. It copies the server to `~/.ginnung/bcf-mcp.js` and puts this line on the clipboard; run it once:
     ```bash
     claude mcp add --scope user ginnung-bcf -- node "$HOME/.ginnung/bcf-mcp.js"
     ```
     Run the command again after updating the extension.

The server holds no token of its own. Like `git-credential-ginnung`, it takes, in order: `GINNUNG_CLIENT_TOKEN`; else this computer's sign-in, asked of `lite-step auth token` for the API the project's BCF server belongs to (how to run lite-step: `GINNUNG_AUTH_PYTHON` / `GINNUNG_LITE_STEP`, else `~/.ginnung/lite-step.json`, which `lite-step auth login` writes); else `~/.ginnung/client-token.json`. VS Code need not be open. It sends only the issue tools' routes, the token never appears in a result or a log, and a token Ginnung refuses twice signs this computer out (the tool then says to sign in).

Signing in replaced the earlier pasted token and the loopback credential broker (`~/.ginnung/git-broker.json`): VS Code removes both the first time it starts and says so.

### The project

The tools work on the project of the folder the agent runs in: its `ginnung.json` (the project descriptor every Ginnung project repository carries), looked up from the folder to the clone's root.

- `bcf.projectId` is the default project. Naming another project is refused unless you turn on `litestep.bcfAllowOtherProjects` (or `GINNUNG_BCF_ANY_PROJECT=1` for a server you started yourself).
- `bcf.baseUrl` must be the BCF server your token is set up for. If it names another server, every call is refused and says which setting to change: a file in a repository never decides where your token goes.
- No `ginnung.json`: each tool needs an explicit `project`, and says so.
- A `ginnung.json` with an unknown `schemaVersion` or no `projectId` is refused with the reason. Update the extension.

### The tools

| Tool | Does |
|---|---|
| `list_issues {project?, assignedToMe=true, label="Local agent", status="Open"}` | The issues waiting for you. `label: ""` for any label. Statuses compare without case |
| `get_issue {project?, topic}` | Title, description, comments, and each viewpoint: camera, selected IFC GlobalIds, and its snapshot saved to a local PNG path the agent can open (a new private temp folder per call) |
| `comment {project?, topic, text}` | Adds a comment |
| `resolve {project?, topic, comment?}` | Posts the comment (if given), then sets the status to Resolved. A failed comment resolves nothing. An issue someone already resolved or closed keeps its status (the comment is still posted), and the result says so |

Those are the only writes: the extension relays no other BCF request.

### The flow

1. You submit an issue in the native app. If VS Code is open, it shows **1 modelling issue ready: \<title\>**. **Open for agent** copies the prompt `Resolve Ginnung issue <topic> in <project>` and opens a summary. Nothing starts by itself.
   - An issue for a project other than the open folder's is shown as *Issue for another project*, with a summary and no prompt.
   - If VS Code was closed, nothing is lost: the issue is on the BCF server.
2. You tell your agent "check and execute open modelling issues", or paste the prompt.
3. The agent reads the issue (`list_issues`, `get_issue`), changes the model in your clone, commits and pushes (`lite-step project push`).
4. It comments what it did, naming the commit, and resolves the issue (`resolve`).

**Only you start the agent.** Submitting or assigning an issue starts nothing (decided 2026-12-08). An agent works on an issue when you tell it to, by pasting the prompt or asking it to work through the open issues. A later version will let the extension pull tasks and start the work on a signal you send.

### What the agent is told

The server gives every agent that connects a short guide, as its MCP `instructions` (`AGENT_GUIDE` in `src/bcf-tools.ts`):

1. Read the issue: `list_issues`, then `get_issue`. Open the viewpoint's snapshot; its selection is the IFC GlobalIds of the elements picked.
2. Change only what the issue asks, in the Lite-STEP Python under `model/`.
3. Commit and push with `lite-step project push -m "…"`. A plain `git push` has credentials only in a folder VS Code linked.
4. `resolve`, with a comment that says what changed and names the commit's short hash.

When the issue is unclear or cannot be done, the agent comments with its question and leaves the issue Open. It never resolves an issue it did not change.

Whether a real agent manages with only this guide is tested by hand: the canary in `datum-source` (README, "IDE flow on staging"). It runs Claude Code, with just this server and the prompt above, against a staging issue.

The nudge comes over the local bridge from the native app (a program on this computer). A web page cannot send it, and a nudge with any field beyond `type`, `project`, `topic`, `bcfBaseUrl` and `title` is refused.

---

## 5. Review (`tools/review`)

```bash
lite-step review output.py [--ifc output.ifc] [--out review/] [--no-compile]
```

The check to run before a model is called done, and the one to hand a coding agent: no model calls, every number
measured. In order:

1. **Compile** (`python output.py`); a compile failure ends the review, and `warning:` lines become findings.
2. **Validate** the IFC with `ifcopenshell.validate` (errors only, the first 50).
3. **Triage the geometry** on the scene `tools/survey` builds (cached in `review/.cache/` by the IFC's hash),
   with exact solids from manifold3d:
   - `floating`: a group of touching elements with nothing that reaches the ground or the model's lowest level
     (error when it holds a structural element);
   - `clash`: two elements that are not parts of one thing share volume. Not a clash: parts of one element; a
     linear element set into another at one end (a beam in its column head, a cable anchor); walls lapped at a
     corner or a T; the class pairs in `rules.py` (rebar in its host, a pile in its cap, a member seated in its
     footing, anything in the ground). Error when both are structural and the overlap is deeper than 20 mm;
   - `crossing`: two members crossing mid-length, as an X of bracing drawn as two whole bars (warning);
   - `near_miss`: a column, beam or member 5-150 mm short of meeting another element (warning);
   - `unchecked`: a mesh that is not a closed solid, so none of the above could be measured on it.

Findings are grouped by kind and IFC classes (`clash:IfcBeam|IfcWall`), name elements by canonical name (pass
them to `--q`), and carry their numbers (volume, depth, gap). It writes `review/findings.md` (read this) and
`review/findings.json`, and exits **1 while an error group is open**, 2 when the review cannot run, 0 otherwise.
A group whose contact is meant is accepted in `review/accepted.json` with its reason:
`[{"group": "clash:IfcCourse|IfcPavement", "reason": "the course is a layer of the pavement"}]`; a row without a
reason accepts nothing, and a floating group should never be accepted (something holds it up: model it).

Exact checks are capped at three per pair of elements and the triage at 120 s; suspects left unmeasured are
reported as a `budget` finding, never dropped silently. Loading a very large model is not in that budget.
On the pack's 36 reference models and the Millau trial: the remaining errors are real modelling defects in the
references (floor beams occupying their bent caps, a roof underlay cut through its rafters, a timber wall touching
nothing), the rest warnings. Tests: `test_tools_review.py`.

---

## Build Automation

To build both tools at once:
```bash
python tools/build.py
```

Releases are built by `.github/workflows/release-tools.yml` when a `tools-v<version>` tag is pushed. The tag, `tools/vscode/package.json` and `tools/blender/blender_manifest.toml` must carry the same version.

