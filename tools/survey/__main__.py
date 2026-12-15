"""python -m tools.survey add --workdir DIR --picture FILE --kind KIND --title T [--bcfv VIEWPOINT | --points PTS.json] [--model output.ifc]
python -m tools.survey index --workdir DIR
python -m tools.survey partials --workdir DIR --source ID --parts PARTS.json
python -m tools.survey ink --workdir DIR --source ID
python -m tools.survey answer --workdir DIR --question QID --choice POSE_ID
python -m tools.survey measure --workdir DIR --script output.py --picture PTS.json:W:H [--picture ...] --fix KEY [--keep-all] [--write OUT.py]
python -m tools.survey cameras --workdir DIR (--colmap DIR | --transforms FILE) --images DIR --align ALIGN.json [--n 12]
python -m tools.survey depth --workdir DIR --source ID --depth-map FILE [--scale S] [--ray]
python -m tools.survey shape --workdir DIR --source ID [--elements A,B] [--window u0,u1,v0,v1]
python -m tools.survey plan begin --workdir DIR --request R [--model output.ifc]   (then check, then record)
python -m tools.survey parity --workdir DIR --model M.ifc [--cameras CAMS.json] [--size 640x400] [--datum SRC --godot BIN] [--out R.json]
python -m tools.survey edges --image P [--out DIR] [--predict OUTLINE.json] [--band PX]   (false colours, edge maps, an outline searched)
python -m tools.survey outline --ifc M.ifc --camera CAM.json --photo P --refs A,B --out DIR   (the model's own outline against a photo)
python -m tools.survey plan fields   (the plan's fields and allowed values, as agents/heimdal/SKILL.md carries them)
python -m tools.survey person --photo P --drawing P-outline.png --out DIR   (a person's drawn outline, read back as lines)
python -m tools.survey trace --image P --trace T.json --out DIR   (a traced outline snapped to the photo's edge, per kind)
python -m tools.survey seed --cameras C.json --snapped DIR --order a,b,c --out seed.json   (visual hull -> a tube)
python -m tools.survey wriggle --cameras C.json --snapped DIR --tube seed.json --out DIR   (fit the tube's outline)
python -m tools.survey wriggle-deck --wriggle DIR --evidence E.json --ifc M.ifc --refs NAME --deck DIR
python -m tools.survey corrections [--workdir DIR] [--all] | --as-trace ID --owner PART --kind KIND --out FILE | --use ID --round N   (a person's input from Datum)"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path


LIVE_HELP = ("show where the survey looks in the open Datum app (port 8765, a drone per picture); "
             "off unless asked")
SENSOR_HELP = "what senses the model: Datum when one is chosen (`lite-step datum setup`), else the ray caster"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.survey")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="take a picture into survey/: store it, fit a camera, show it back or ask")
    add.add_argument("--workdir", default=".")
    add.add_argument("--picture", required=True)
    add.add_argument("--kind", required=True)
    add.add_argument("--title", required=True)
    add.add_argument("--convention")
    add.add_argument("--origin")
    add.add_argument("--id", dest="source_id")
    add.add_argument("--by", default="heimdal", choices=["person", "heimdal", "groa", "surveyor"])  # surveyor: the older name of heimdal
    add.add_argument("--bcfv", help="the viewer's viewpoint (.bcfv) a viewer_screenshot was taken with")
    add.add_argument("--points", help="a JSON list of control points [{px, world, by}] (four or more)")
    add.add_argument("--model", default="output.ifc", help="the model to fit against (relative to the workdir)")
    add.add_argument("--sensor", choices=("auto", "datum", "raycast", "drone"), default="auto", help=SENSOR_HELP)
    add.add_argument("--live", action="store_true", help=LIVE_HELP)
    add.add_argument("--illustrative", action="store_true")
    add.add_argument("--topic", help="the issue (BCF topic guid) the picture came with: its question names it")
    add.add_argument("--view", help="a drawing's view: south (the south face, looking north), north, east, west, "
                                    "top, or dx,dy,dz; fits an orthographic camera")
    add.add_argument("--crop", help="x0,y0,x1,y1: take in one figure of a sheet that holds several")
    add.add_argument("--px-per-m", type=float, help="a drawing's scale read off its scale bar: pins the scale")
    rec = sub.add_parser("cameras", help="cameras from a reconstruction (COLMAP or transforms.json), aligned to the "
                                         "model by a similarity transform you give (--align)")
    rec.add_argument("--workdir", default=".")
    grp = rec.add_mutually_exclusive_group(required=True)
    grp.add_argument("--colmap", help="a COLMAP text model folder (cameras.txt, images.txt)")
    grp.add_argument("--transforms", help="a Nerfstudio / instant-ngp transforms.json")
    rec.add_argument("--images", required=True, help="the folder of the images the reconstruction used")
    rec.add_argument("--align", help="the alignment JSON: points known in both frames, a transform, or identity "
                                     "with a reason (run without it to read what it must hold)")
    rec.add_argument("--n", type=int, default=12, help="how many well-spread frames to take in")
    rec.add_argument("--frames", help="these image names instead (comma-separated)")
    rec.add_argument("--model", default="output.ifc")
    rec.add_argument("--sensor", choices=("auto", "datum", "raycast", "drone"), default="auto", help=SENSOR_HELP)
    rec.add_argument("--live", action="store_true", help=LIVE_HELP)
    rec.add_argument("--title", default="reconstruction")
    dep = sub.add_parser("depth", help="per element, how far the model lies in front of or behind a "
                                       "reconstruction's depth map, through that frame's camera")
    dep.add_argument("--workdir", default=".")
    dep.add_argument("--source", required=True, help="a frame taken in with `cameras`")
    dep.add_argument("--depth-map", required=True, help="COLMAP stereo/depth_maps/*.bin, or a .npy")
    dep.add_argument("--model", default="output.ifc")
    dep.add_argument("--camera-version", type=int)
    dep.add_argument("--scale", type=float, help="metres per reconstruction unit (default: the camera's alignment)")
    dep.add_argument("--ray", action="store_true", help="the map holds distances along each ray, not z")
    dep.add_argument("--tol-mm", type=float, default=100.0)
    shp = sub.add_parser("shape", help="where the model's outline differs from a picture's, in mm, per height")
    shp.add_argument("--workdir", default=".")
    shp.add_argument("--source", required=True)
    shp.add_argument("--model", default="output.ifc")
    shp.add_argument("--camera-version", type=int)
    shp.add_argument("--elements", help="comma-separated canonical-name suffixes: measure only these (and parts)")
    shp.add_argument("--window", help="u0,u1,v0,v1 in metres along the view's right and up (ortho); leave one "
                                      "empty to keep it open, e.g. ,,43.5, for everything above 43.5 m")
    shp.add_argument("--band-m", type=float, default=0.25)
    shp.add_argument("--tol-mm", type=float, default=100.0)
    shp.add_argument("--threshold", type=int, default=200, help="a drawing's ink: darker than this")
    shp.add_argument("--close-m", type=float, default=0.3, help="gaps in a drawing's outline up to this close")
    ans = sub.add_parser("answer", help="the person answered an align question: freeze the pose they picked, or the "
                         "camera they set in Datum")
    ans.add_argument("--workdir", default=".")
    ans.add_argument("--question", required=True)
    ans.add_argument("--choice", help="a candidate pose the person picked; without it, the camera they set in Datum "
                     "(answer.camera, survey 1.8) is frozen through the gate")
    ans.add_argument("--model", default="output.ifc", help="the model the gate checks a Datum camera against")
    ans.add_argument("--sensor", choices=("auto", "datum", "raycast", "drone"), default="auto", help=SENSOR_HELP)
    ans.add_argument("--live", action="store_true", help=LIVE_HELP)
    cam = sub.add_parser("camera", help="freeze a camera your own script solved (a refined pose) through the gate, as "
                         "method registration; a pose kept anywhere else is a draft nothing reads")
    cam.add_argument("--workdir", default=".")
    cam.add_argument("--source", required=True)
    cam.add_argument("--camera", required=True, help="the solved camera (a survey camera JSON, the picture's size)")
    cam.add_argument("--seed", required=True, help="the camera the solve started from (JSON)")
    cam.add_argument("--model-version", type=int, required=True, help="the model version it was solved against")
    cam.add_argument("--reason", required=True, help="how it was solved, in a sentence")
    cam.add_argument("--edges", choices=("snapped", "traced", "mask"), default="snapped",
                     help="the gate: the photo's edge snapped along the model's outline (default), the trace's outline "
                          "points (--trace), or the old structure mask; a camera passes when the edge lies within "
                          "EDGE_GATE_PX of the model's outline at the median")
    cam.add_argument("--trace", help="the photo's trace (survey-trace), for --edges traced")
    cam.add_argument("--model", default="output.ifc")
    cam.add_argument("--sensor", choices=("auto", "datum", "raycast", "drone"), default="auto", help=SENSOR_HELP)
    cam.add_argument("--live", action="store_true", help=LIVE_HELP)
    ans.add_argument("--words")
    idx = sub.add_parser("index", help="write survey/index.json (last, after the files are kept)")
    idx.add_argument("--workdir", default=".")
    par = sub.add_parser("partials", help="one shot per detail of a picture: crops, a perspective camera follows them")
    par.add_argument("--workdir", default=".")
    par.add_argument("--source", required=True)
    par.add_argument("--parts", required=True, help='a JSON list [{"name", "box": [x0, y0, x1, y1], "purpose"}]')
    par.add_argument("--camera-version", type=int, default=None, help="camera version (default: latest passed)")
    ink = sub.add_parser("ink", help="ink for a photo: structure (1) and openings (5, sky seen through it)")
    ink.add_argument("--workdir", default=".")
    ink.add_argument("--source", required=True)
    mea = sub.add_parser("measure", help="a first build from a picture: fit the camera AND the script's dimensions")
    mea.add_argument("--workdir", default=".")
    mea.add_argument("--script", required=True, help="the model script (its UPPER_CASE numbers are the dimensions)")
    mea.add_argument("--points", help='one picture: JSON [{"px": [x, y], "feature": "ELEMENT:xmin,ymax,zmin"}]')
    mea.add_argument("--image-w", type=int)
    mea.add_argument("--image-h", type=int)
    mea.add_argument("--picture", action="append",
                     help="POINTS.json:W:H, one per picture of the same scene, all fitted together (repeatable)")
    mea.add_argument("--keep-all", action="store_true", help="never drop a point, however far off it lies")
    mea.add_argument("--fix", action="append", required=True, help="a dimension held for scale (repeatable)")
    mea.add_argument("--keys", help="only these dimensions (comma-separated); default all")
    mea.add_argument("--write", help="write the script with the measured dimensions here")
    pln = sub.add_parser("plan", help="Heimdal's plan by hand: begin a round, check plan.json, record the round")
    pln.add_argument("action", choices=["begin", "check", "record", "fields"])
    pln.add_argument("--workdir", default=".")
    pln.add_argument("--request", help="begin: the request this round is on (any stable id)")
    pln.add_argument("--model", default="output.ifc", help="begin: the model this round measures")
    lay = sub.add_parser("layer", help="a point cloud and frames, prepared for a viewer, as model/layers/<id>/")
    lay.add_argument("--workdir", default=".")
    lay.add_argument("--id", required=True, help="the layer's id: lower case, digits and hyphens")
    lay.add_argument("--title")
    lay.add_argument("--points", help="a PLY in the reconstruction's own frame (x y z, optionally red green blue, deviation_mm)")
    lay.add_argument("--align", help="align.json for the points: points known in both frames, a transform, or identity")
    lay.add_argument("--frames", help="'all', or source ids (comma-separated) whose passed perspective cameras become frames")
    lay.add_argument("--source-kind", default="video", choices=["video", "lidar", "photos", "other"])
    lay.add_argument("--tool", help="what made the cloud, in words (e.g. 'colmap 3.11 + openmvs')")
    lay.add_argument("--by", default="heimdal")
    lay.add_argument("--model-commit", help="the model commit this was aligned against (default: the workdir's HEAD)")
    lay.add_argument("--out", help="default: <workdir>/model/layers/<id>")
    scn = sub.add_parser("scene", help="an evidence scene: one claim with its small cloud, frames and measurements, "
                                       "as model/evidence/<id>/")
    scn.add_argument("--workdir", default=".")
    scn.add_argument("--id", required=True)
    scn.add_argument("--spec", help="JSON: {title, claim, box, measurements, sourceKind, view?, viewDirection?, section?, layer?}")
    scn.add_argument("--finding", help="instead of --spec: a depth or shape report (survey/depth/<src>-v<n>.json, "
                                       "survey/shape/...); the claim, box, measurement and frame come from its finding")
    scn.add_argument("--index", type=int, default=0,
                     help="with --finding: which of its findings (default 0, the largest)")
    scn.add_argument("--title", help="with --finding: the scene's title (default: the element and the tool)")
    scn.add_argument("--source-kind", choices=["video", "lidar", "photos"],
                     help="with --finding: what the evidence is (default: video for depth, photos for a photo's shape)")
    scn.add_argument("--round", type=int, help="with --finding: the survey round the finding belongs to")
    scn.add_argument("--layer", help="with --finding: the layer the evidence comes from")
    scn.add_argument("--points", help="a PLY in the reconstruction's own frame; it is cropped to the spec's box")
    scn.add_argument("--align", help="align.json for the points")
    scn.add_argument("--frames", help="source ids (comma-separated), at most 4")
    scn.add_argument("--model-commit", help="the model commit the claim was measured on (default: the workdir's HEAD)")
    scn.add_argument("--out", help="default: <workdir>/model/evidence/<id>")
    edg = sub.add_parser("edges", help="false colours and edge maps of a picture (colour, Canny at 3 blurs, LoG, "
                                       "texture, shading); with --predict, the outline searched along its normals as one smooth path")
    edg.add_argument("--image", required=True)
    edg.add_argument("--out", help="the folder to write to (default: <image>-edges beside it)")
    edg.add_argument("--predict", help='a predicted outline: {"points": [[x, y]...], "normals": [[nx, ny]...]} (normals outward)')
    edg.add_argument("--band", type=float, default=20.0, help="how far either side of the prediction to look, px")
    edg.add_argument("--window", type=float, default=8.0, help="the region-change window either side of a candidate, px")
    oul = sub.add_parser("outline", help="the named elements' outline, drawn by the model through the photo's camera, "
                                         "against the photo's own edge: per element how far apart, and the photo's edge as places of the world")
    oul.add_argument("--ifc", required=True, help="the compiled model")
    oul.add_argument("--camera", required=True, help="a survey camera (JSON file: the camera object, or {camera: …})")
    oul.add_argument("--photo", required=True, help="the photo, the camera's size")
    oul.add_argument("--refs", required=True, help="the elements: names, GlobalIds or IFC classes, comma-separated")
    oul.add_argument("--out", required=True, help="the folder for outline.json and outline-check.png")
    oul.add_argument("--sensor", default="auto", choices=("auto", "datum", "raycast"), help=SENSOR_HELP)
    oul.add_argument("--band", type=float, default=20.0, help="how far either side of the model's outline to look, px")
    oul.add_argument("--window", type=float, default=8.0, help="the region-change window either side of a candidate, px")
    per = sub.add_parser("person", help="a person's outline drawn over a photo, read back as numbered lines of pixels")
    per.add_argument("--photo", required=True)
    per.add_argument("--drawing", required=True, help="the photo with the person's lines drawn on it (photo-NN-outline.png)")
    per.add_argument("--out", required=True)
    cor = sub.add_parser("corrections", help="what a person marked in Datum's correction workspace and submitted "
                                             "(survey/corrections/): list those not yet used")
    cor.add_argument("--workdir", default=".")
    cor.add_argument("--all", action="store_true", help="also those already used")
    cor.add_argument("--as-trace", metavar="ID", help="write its points as a person's stretch of a trace")
    cor.add_argument("--owner", help="with --as-trace: the part the points outline")
    cor.add_argument("--kind", help="with --as-trace: what lies just outside the edge (sky, ground, shadow, body, contact)")
    cor.add_argument("--out", help="with --as-trace: the file to write")
    cor.add_argument("--use", metavar="ID", help="mark it answered by a round")
    cor.add_argument("--round", type=int, help="with --use: the round")
    sky = sub.add_parser("skyline", help="a photo's skyline, how clearly it stands (clear, soft, camouflaged) and, "
                                         "with a model, a level camera found from it; writes skyline.json and a check picture")
    sky.add_argument("--image", required=True)
    sky.add_argument("--model", help="an IFC: also search the camera whose skyline of the model matches")
    sky.add_argument("--eye", default="1.2,3.0", help="the camera's height range above the ground, m (a drone: 20,120)")
    sky.add_argument("--out", required=True)
    trc = sub.add_parser("trace", help="a traced outline (owner and kind per stretch) snapped to the photo's edge by the "
                                       "one calibrated method; writes snapped.json and trace-check.png")
    trc.add_argument("--image", required=True)
    trc.add_argument("--trace", required=True, help="trace.json (see tools/survey/trace.py)")
    trc.add_argument("--out", required=True)
    hor = sub.add_parser("horizon", help="the horizon: where the ground begins at the picture's margins (B3); "
                                         "writes horizon.json and horizon-check.png. --calibrate: against render "
                                         "sets' true cameras")
    hor.add_argument("--image")
    hor.add_argument("--out")
    hor.add_argument("--calibrate", nargs="+", metavar="SET")
    crn = sub.add_parser("corners", help="each corner feature of a trace measured as the crossing of its two fitted "
                                         "edges (B1); writes corners.json and corners-check.png. --calibrate: the tool "
                                         "against L1 render sets' truth")
    crn.add_argument("--image")
    crn.add_argument("--trace", help="trace.json with corner features (see tools/survey/corners.py)")
    crn.add_argument("--out")
    crn.add_argument("--calibrate", nargs="+", metavar="SET", help="L1 render sets (truth folders)")
    for name, hlp in (("seed", "the first tube: the traced outlines' visual hull, a centreline through its parts in order"),
                      ("wriggle", "fit the tube (and the cameras) until its own outline lies on the traced edges, with the stop rule")):
        q = sub.add_parser(name, help=hlp)
        q.add_argument("--cameras", required=True, help="{photo: {R (world to camera), centre, K?, sigmaRotDeg?, sigmaPosM?}}")
        q.add_argument("--evidence", help="evidence.json, for each photo's K")
        q.add_argument("--snapped", required=True, help="a folder of <photo>/snapped.json, or a comma list of files")
        q.add_argument("--out", required=True)
        if name == "seed":
            q.add_argument("--order", required=True, help="the parts (owners) from one end of the body to the other")
            q.add_argument("--voxel", type=float, default=1.0)
            q.add_argument("--height", type=float, default=50.0, help="the box's height above the ground, m")
            q.add_argument("--control-every", type=float, default=12.0, help="a control point every this many m")
            q.add_argument("--radius-every", type=float, default=20.0, help="a radius knot every this many m")
        else:
            q.add_argument("--tube", required=True, help="seed.json (or a wriggle.json to go on from)")
            q.add_argument("--rounds", type=int, default=8)
            q.add_argument("--budget", type=float, default=1800.0, help="seconds")
            q.add_argument("--refine-cameras", action="store_true",
                           help="refine the cameras with the shape (an experiment: an outline cannot place a camera)")
    wdk = sub.add_parser("wriggle-deck", help="a duck presentation of a wriggle: the model's outline and the traced "
                                              "edges in 3D, per photo")
    wdk.add_argument("--wriggle", required=True, help="the wriggle's --out folder")
    wdk.add_argument("--evidence", required=True)
    wdk.add_argument("--ifc", required=True)
    wdk.add_argument("--refs", required=True, help="the tube element's name(s), comma-separated")
    wdk.add_argument("--deck", required=True)
    wdk.add_argument("--project-id", default="P9006")
    edm = sub.add_parser("edgematch", help="a naming aid: the cameras under which the model's edges (or its outline on "
                                           "a clear sky) lie on the photo's; writes edgematch.json and edgematch.png. "
                                           "Not evidence: the pose never enters the graph")
    edm.add_argument("--ifc", required=True)
    edm.add_argument("--photo", required=True)
    edm.add_argument("--search", required=True, help="search.json (see tools/survey/edgematch.py)")
    edm.add_argument("--out", required=True)
    edm.add_argument("--points", help="JSON {name: [x, y, z]}: the model points to name on the picture")
    edm.add_argument("--cameras", help="camera evidence (contract camera-evidence): the photo's lens")
    edm.add_argument("--id", help="the photo's id in --cameras")
    edm.add_argument("--backend", default="datum", choices=("datum", "raycast", "auto"))
    par2 = sub.add_parser("parity", help="raycast vs Datum: render the same cameras with both and compare per pixel")
    par2.add_argument("--workdir", default=".", help="the model, cameras and report paths are inside it")
    par2.add_argument("--model", required=True)
    par2.add_argument("--cameras", help="JSON: a list (or a {name: camera} object) of survey cameras; default: eight "
                                        "around the model")
    par2.add_argument("--size", default="640x400", help="WxH of the default cameras")
    par2.add_argument("--datum", help="a Datum source (default: the one chosen with `lite-step datum setup`)")
    par2.add_argument("--godot", help="the Godot build that source runs on")
    par2.add_argument("--cache-dir")
    par2.add_argument("--out", help="write the report here too")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from . import live

    view = live.start() if args.cmd in _SENSING and getattr(args, "live", False) else None
    try:
        return _dispatch(args)
    finally:
        live.stop(view)


#: the commands that sense the model; with ``--live`` the open Datum app is shown where they look (`live.py`).
#: Never unasked: a run in a sandbox, or one that must not touch the person's window, never probes the port.
_SENSING = ("add", "answer", "camera", "cameras")


def _dispatch(args) -> int:
    handlers = {"layer": _layer, "scene": _layer, "parity": _parity, "add": _add, "plan": _plan, "shape": _shape,
                "cameras": _cameras, "depth": _depth, "measure": _measure, "answer": _answer, "camera": _camera,
                "partials": _partials, "ink": _partials, "index": _index, "edges": _edges,
                "outline": _outline, "person": _curved, "trace": _curved, "seed": _curved, "wriggle": _curved,
                "wriggle-deck": _curved, "corrections": _corrections, "skyline": _skyline,
                "corners": _corners, "horizon": _horizon, "edgematch": _edgematch}
    handler = handlers.get(args.cmd)
    return handler(args)


def _horizon(args) -> int:
    """Prints the line found (or that none was), or with --calibrate the calibration. Exit 0, 2 could not run."""
    from . import horizon
    if args.calibrate:
        print(json.dumps(horizon.calibrate(args.calibrate), indent=1))
        return 0
    if not (args.image and args.out):
        print("horizon: --image and --out (or --calibrate SET ...)")
        return 2
    res = horizon.run(args.image, args.out)
    if res is None:
        print("horizon: none found (too few margin columns show where the ground begins, or they scatter)")
        return 0
    (u0, v0), (u1, v1) = res["ends"]
    print(f"horizon: ({u0:.1f}, {v0:.2f}) to ({u1:.1f}, {v1:.2f}), {res['kept']} of {res['columns']} columns, "
          f"scatter {res['rmsPx']:.2f} px")
    return 0


def _corners(args) -> int:
    """Prints the corners measured and refused (corners.json, corners-check.png in --out), or with --calibrate the
    calibration (also written to --out when given). Exit 0 written, 2 could not run."""
    from . import corners
    if args.calibrate:
        cal = corners.calibrate(args.calibrate)
        text = json.dumps(cal, indent=1)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if not (args.image and args.trace and args.out):
        print("corners: --image, --trace and --out (or --calibrate SET ...)")
        return 2
    res = corners.run(args.image, args.trace, args.out)
    for c in res["corners"]:
        print(f"{c['id']}: ({c['px'][0]:.2f}, {c['px'][1]:.2f}) moved {c['movePx']:.2f} px from the hint, "
              f"sigma {c['sigmaPx']:.3f} px")
    for r in res["refused"]:
        print(f"{r['id']}: refused, {r['why']} (enters as a typed point)")
    return 0


def _edgematch(args) -> int:
    """Prints the best camera's cost and whether the photo placed itself. Exit 0 written, 2 could not run."""
    from .edgematch import run
    from .sensor import SensorError

    if bool(args.cameras) != bool(args.id):
        print(json.dumps({"error": "--cameras and --id go together"}))
        return 2
    try:
        rec = run(args.ifc, args.photo, args.search, args.out, points=args.points, cameras=args.cameras,
                  photo_id=args.id, backend=args.backend)
    except (ValueError, OSError, KeyError, SensorError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps({"cost": rec["best"]["cost"], "ambiguous": rec["ambiguous"], "runnerUp": rec["runnerUp"],
                      "named": {k: v["seen"] for k, v in rec["named"].items()}, "picture": str(Path(args.out) / rec["picture"])}))
    return 0


def _skyline(args) -> int:
    """Prints the summary (skyline.json and skyline-check.png are in --out). Exit 0 written, 2 could not run."""
    from .skyline import run

    try:
        lo, hi = (float(v) for v in args.eye.split(","))
        res = run(args.image, args.out, model=args.model, eye=(lo, hi))
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    res.pop("points")
    print(json.dumps(res))
    return 0


def _edges(args) -> int:
    """Prints the summary (the pictures and found.json are in --out). Exit 0 written, 2 could not run."""
    from .edges import run

    try:
        print(json.dumps(run(args.image, args.out, args.predict, args.band, args.window)))
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    return 0


def _outline(args) -> int:
    """Prints the summary (outline.json and outline-check.png are in --out). Exit 0 written, 2 could not run."""
    from .outline import run

    try:
        cam = json.loads(Path(args.camera).read_text(encoding="utf-8"))
        cam = cam.get("camera", cam)
        refs = [r.strip() for r in args.refs.split(",") if r.strip()]
        print(json.dumps(run(args.ifc, cam, args.photo, refs, args.out, sensor=args.sensor, band=args.band, window=args.window)))
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"error": str(e).strip("'\"")}))
        return 2
    return 0


def _corrections(args) -> int:
    """Prints one JSON document. Exit 0 done, 2 could not run, 3 listed with files refused."""
    from . import corrections as C
    try:
        if args.as_trace:
            if not (args.owner and args.kind and args.out):
                raise ValueError("--as-trace needs --owner, --kind and --out")
            out = C.as_trace(args.workdir, args.as_trace, args.owner, args.kind)
            Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
            out = {"written": args.out, "photo": out["photo"], "points": len(out["part"]["stretches"][0]["points"])}
        elif args.use:
            if args.round is None:
                raise ValueError("--use needs --round")
            out = C.use(args.workdir, args.use, args.round)
        else:
            out = C.listing(args.workdir, every=args.all)
            other = C.elsewhere(args.workdir)
            if other:
                out["elsewhere"] = other
                out["note"] = ("Datum saves a correction in the project it has open. Other projects under this "
                               "folder hold corrections: read each with --workdir <its workdir>.")
            print(json.dumps(out, indent=2))
            return 3 if out["refused"] else 0
        print(json.dumps(out))
    except (ValueError, OSError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    return 0


def _curved(args) -> int:
    """person, trace, seed, wriggle, wriggle-deck: prints one JSON line. Exit 0 done, 2 could not run."""
    try:
        if args.cmd == "person":
            from .person import run
            out = run(args.photo, args.drawing, args.out)
        elif args.cmd == "trace":
            from .trace import run
            res = run(args.image, args.trace, args.out)
            out = {"points": len(res["points"]), "summary": res["summary"],
                   "inGraph": sum(1 for r in res["points"] if r["inGraph"]),
                   "disagreeingPoints": sum(1 for r in res["points"] if r.get("disagrees")),
                   "measuredBy": {k: sum(1 for st in res["stretches"] if st["measuredBy"] == k)
                                  for k in ("snap", "person", "agent")},
                   "unused": res["unused"]}
        elif args.cmd == "seed":
            from .curved import run_seed
            out = run_seed(args)
        elif args.cmd == "wriggle":
            from .curved import run_wriggle
            out = run_wriggle(args)
        else:
            from .curved import wriggle_deck
            out = {"commit": wriggle_deck(args.wriggle, args.evidence, args.ifc,
                                          [r.strip() for r in args.refs.split(",") if r.strip()], args.deck, args.project_id)}
        print(json.dumps(out))
    except (ValueError, OSError, KeyError) as e:
        print(json.dumps({"error": str(e).strip("'\"")}))
        return 2
    return 0


def _layer(args) -> int:
    from .layers import main_layer, main_scene

    try:
        print(json.dumps(main_layer(args, _now()) if args.cmd == "layer" else main_scene(args)))
    except (ValueError, OSError, KeyError) as e:  # LayerError and ReconError are ValueErrors
        print(json.dumps({"error": str(e)}))
        return 2
    return 0


def _measure(args) -> int:
    from .measure import main_measure

    try:
        return main_measure(args)
    except (ValueError, OSError) as e:  # MeasureError is a ValueError
        print(json.dumps({"error": str(e)}))
        return 2


def _answer(args) -> int:
    from .intake import answer_align, answer_camera

    try:
        if args.choice:
            out = answer_align(args.workdir, args.question, args.choice, now=_now(), words=args.words)
        else:  # survey 1.8: the camera the person set in Datum, through the gate
            with _eyes(args) as seeing:
                out = answer_camera(args.workdir, args.question, seeing, now=_now())
        print(json.dumps(out))
    except (ValueError, OSError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    return 0 if out.get("fit", "passed") == "passed" else 1


def _camera(args) -> int:
    from .intake import gate_camera

    try:
        wd = Path(args.workdir)
        camd = json.loads(given(wd, args.camera).read_text(encoding="utf-8"))
        seed = json.loads(given(wd, args.seed).read_text(encoding="utf-8"))
        if args.edges == "traced" and not args.trace:
            raise ValueError("--edges traced needs --trace")
        trace_doc = json.loads(given(wd, args.trace).read_text(encoding="utf-8")) if args.trace else None
        with _eyes(args) as seeing:
            entry = gate_camera(wd, args.source, camd, seeing, method="registration", now=_now(),
                                reason=args.reason, model_version=args.model_version, seed=seed,
                                edges=args.edges, trace_doc=trace_doc)
    except (ValueError, OSError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps({"source": args.source, "cameraVersion": entry["version"], "fit": entry["gate"],
                      "reason": entry["reason"], "overlay": entry["overlay"], "agreement": entry["agreement"],
                      **({"edgeGate": entry["edgeGate"]} if "edgeGate" in entry else {})}))
    return 0 if entry["gate"] == "passed" else 1


def _partials(args) -> int:
    from .intake import add_partials, write_photo_ink

    try:
        if args.cmd == "partials":
            parts = json.loads(given(args.workdir, args.parts).read_text(encoding="utf-8"))
            out = add_partials(args.workdir, args.source, parts, camera_version=args.camera_version)
            print(json.dumps({"shots": [s["id"] for s in out]}))
        else:
            print(json.dumps({"ink": write_photo_ink(args.workdir, args.source)}))
    except (ValueError, OSError) as e:  # IntakeError is a ValueError
        print(json.dumps({"error": str(e)}))
        return 2
    return 0


def _index(args) -> int:
    from .intake import write_index

    print(json.dumps({"files": len(write_index(args.workdir, now=_now())["files"])}))
    return 0


def _plan(args) -> int:
    """begin / check / record (and fields: the field list as text). Prints JSON; exit 0 clean, 1 the plan breaks a rule, 2 the command could not run."""
    from .plan import PlanError, begin_round, check_round, field_rules, normalize_file, record_round

    if args.action == "fields":
        print("\n".join(field_rules()))
        return 0
    wd = Path(args.workdir)
    try:
        if args.action == "begin":
            if not args.request:
                print(json.dumps({"error": "plan begin needs --request"}))
                return 2
            print(json.dumps(begin_round(wd, args.request, args.model), ensure_ascii=False, indent=1))
            return 0
        if args.action == "check":
            normalised = normalize_file(wd)  # said in the output: what was rewritten, so nothing changes silently
            problems = check_round(wd)
            print(json.dumps({"ok": not problems, "problems": problems, "normalised": normalised}, ensure_ascii=False,
                             indent=1))
            return 0 if not problems else 1
        print(json.dumps(record_round(wd, _now()), ensure_ascii=False, indent=1))
        return 0
    except PlanError as e:
        print(json.dumps({"ok": False, "problems": e.problems}, ensure_ascii=False, indent=1))
        return 1
    except (ValueError, OSError) as e:
        print(json.dumps({"error": str(e)}))
        return 2


def _cameras(args) -> int:
    """Prints the alignment and one line per frame taken in. Exit 0 aligned, 1 the alignment failed its gate (the
    frames are kept, their cameras recorded as failed), 2 could not run (the message says what is missing)."""
    from .recon import ReconError, import_frames, read_colmap, read_transforms

    wd = Path(args.workdir).resolve()
    try:
        frames = read_colmap(given(wd, args.colmap)) if args.colmap else read_transforms(given(wd, args.transforms))
        align = json.loads(given(wd, args.align).read_text(encoding="utf-8")) if args.align else None
        model = given(wd, args.model)
        names = [s.strip() for s in args.frames.split(",")] if args.frames else None
        if model.exists():
            with _eyes(args, model) as scene:
                r = import_frames(wd, frames, args.images, align, now=_now(), n=args.n, names=names, scene=scene,
                                  title=args.title)
        else:
            r = import_frames(wd, frames, args.images, align, now=_now(), n=args.n, names=names, scene=None,
                              title=args.title)
    except (ReconError, ValueError, OSError, KeyError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps({"alignment": {k: r["alignment"][k] for k in ("method", "scale", "gate", "reason")},
                      "taken": len(r["frames"]), "of": r["of"]}))
    for f in r["frames"]:
        print(json.dumps(f))
    return 0 if r["alignment"]["gate"] == "passed" else 1


def _depth(args) -> int:
    """Prints the summary and the findings (the report is in survey/depth/). Exit 0 measured, 2 could not run."""
    from .depth import run_depth

    try:
        r = run_depth(Path(args.workdir), args.source, args.depth_map, model_file=args.model,
                      camera_version=args.camera_version, scale=args.scale, ray=args.ray, tol_mm=args.tol_mm)
    except (ValueError, OSError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps({k: r[k] for k in ("source", "cameraVersion", "scale", "pixelsCompared", "medianMm", "absP90Mm",
                                        "overlay")}))
    for f in r["findings"][:12]:
        print("-", f["text"])
    return 0


def _shape(args) -> int:
    """Prints the findings (the full report is in survey/shape/). Exit 0 measured, 2 could not run."""
    from .shape import Window, run_shape

    win = None
    if args.window:
        parts = (args.window.split(",") + ["", "", "", ""])[:4]
        try:
            win = Window(*[float(p) if p.strip() else None for p in parts])
        except ValueError:
            print(json.dumps({"error": f"--window {args.window!r}: four numbers u0,u1,v0,v1 (any may be empty)"}))
            return 2
    try:
        r = run_shape(Path(args.workdir), args.source, model_file=args.model, camera_version=args.camera_version,
                      elements=[s.strip() for s in args.elements.split(",")] if args.elements else None, window=win,
                      band_m=args.band_m, tol_mm=args.tol_mm, threshold=args.threshold, close_m=args.close_m)
    except (ValueError, OSError) as e:
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps({k: r[k] for k in ("source", "cameraVersion", "iou", "contour", "pictureM2", "modelM2",
                                        "toleranceMm", "overlay")}, ensure_ascii=False))
    if r.get("viewCheck", {}).get("warning"):
        print("WARNING:", r["viewCheck"]["warning"])
    for f in r["findings"][:12]:
        print("-", f["text"])
    if len(r["findings"]) > 12:
        print(f"- ... {len(r['findings']) - 12} more in survey/shape/{args.source}-v{r['cameraVersion']}.json")
    return 0


@contextlib.contextmanager
def _eyes(args, model: Path | None = None):
    """The model a gate checks a camera against (`--model`, inside the workdir), as a sensor: Datum's `sense`
    when one is chosen, else the ray caster (tessellated once per IFC); `--sensor` / $LITE_STEP_SENSOR choose."""
    from .intake import IntakeError
    from .sensor import SensorError, open_sensor

    wd = Path(args.workdir)
    model = model if model is not None else given(wd, args.model)
    if not model.exists():
        raise IntakeError(f"no model at {args.model}: a camera is checked against the model it lines up")
    try:
        s = open_sensor(model, getattr(args, "sensor", "auto"), cache_dir=wd / "survey" / ".cache")
    except SensorError as e:  # no Datum here: said like every other intake error, not a traceback
        raise IntakeError(str(e)) from e
    try:
        yield s
    finally:
        s.close()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def given(workdir, value) -> Path:
    """A path given on the command line, inside the working directory. Read as the person wrote it: under the
    working directory when it is there, else from the folder the command runs in when that lands inside the
    working directory (``--workdir handoff/L1 --picture handoff/L1/photos/p.png`` is the one picture, not
    ``handoff/L1/handoff/L1/...``). Refused when it leaves the working directory."""
    from .intake import IntakeError, confined
    root = Path(workdir).resolve()
    p = Path(value)
    if not p.is_absolute() and not (root / p).exists():
        here = (Path.cwd() / p).resolve()
        if here.is_relative_to(root):
            return here
    try:
        return confined(root, p)
    except IntakeError:
        raise IntakeError(f"{value} is outside {root.name}/ (paths are read under the working directory, "
                          "or from here when that lands inside it)") from None



def _add(args) -> int:
    """One picture in; prints the intake's answer for it (the host's SurveyIntakeResult, one source).

    Every path is inside the working directory: the picture, the viewpoint, the points and the model."""
    from .intake import add_source

    wd = Path(args.workdir).resolve()
    now = _now()
    try:
        picture = given(wd, args.picture)
        if args.crop:
            from .intake import crop_picture

            box = [int(v) for v in args.crop.split(",")]
            if len(box) != 4:
                raise ValueError(f"--crop {args.crop!r}: four integers x0,y0,x1,y1")
            picture = crop_picture(wd, picture, box)
        cam =_viewer_camera(given(wd, args.bcfv), picture) if args.bcfv else None
        src = add_source(wd, picture, kind=args.kind, title=args.title, now=now, convention=args.convention,
                         origin=args.origin, added_by=args.by, source_id=args.source_id, viewer_camera=cam,
                         illustrative=args.illustrative)
        result = _fit(wd, src, args, now)
    except (ValueError, OSError) as e:  # IntakeError is a ValueError
        print(json.dumps({"error": str(e)}))
        return 2
    print(json.dumps(result))
    return 0


def _viewer_camera(bcfv: Path, picture: Path) -> dict:
    import cv2

    from .intake import IntakeError, camera_from_bcfv

    img = cv2.imread(str(picture))
    if img is None:
        raise IntakeError(f"{picture.name} is not a picture OpenCV can read")
    return camera_from_bcfv(bcfv.read_text(encoding="utf-8"), img.shape[1], img.shape[0])


def _parity(args) -> int:
    from . import parity
    from .intake import IntakeError

    w, h = (int(v) for v in args.size.lower().split("x"))
    if bool(args.datum) != bool(args.godot):
        print(json.dumps({"error": "--datum and --godot go together"}))
        return 2
    try:  # every path read or written stays inside the working directory, as in the other commands
        model = given(args.workdir, args.model)
        cams = parity.load_cameras(given(args.workdir, args.cameras)) if args.cameras else None
        out = given(args.workdir, args.out) if args.out else None
        cache = given(args.workdir, args.cache_dir) if args.cache_dir else None
    except IntakeError as e:
        print(json.dumps({"error": str(e)}))
        return 2
    report = parity.run(model, cams, (w, h), cache_dir=cache,
                        source=Path(args.datum) if args.datum else None, godot=Path(args.godot) if args.godot else None)
    text = json.dumps(report, indent=1)
    if out is not None:
        out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["passes"] else 1


def _fit(wd: Path, src: dict, args, now: str) -> dict:
    from .intake import ask_align, fit_points, fit_viewer, no_fit

    if src["kind"] == "text" or src.get("illustrative"):
        return no_fit(wd, src["id"])
    model = given(wd, args.model)
    if not model.exists():
        # Nothing to line the picture up with, and nothing the person could point at: not a failed fit, and no
        # question (staging 2026-11-26: "mark four points on the model" for a carport not yet built).
        return {"id": src["id"], "sha256": src["sha256"], "fit": "awaiting_model"}
    if src["kind"] != "viewer_screenshot" and not args.points:
        ask_align(wd, src["id"], now=now, topic=args.topic)
        return {"id": src["id"], "sha256": src["sha256"], "fit": "failed"}
    with _eyes(args, model) as scene:
        if src["kind"] == "viewer_screenshot":
            return fit_viewer(wd, src["id"], scene, now=now, topic=args.topic)
        pts = json.loads(given(wd, args.points).read_text(encoding="utf-8"))
        if args.view:
            from .intake import fit_points_ortho

            return fit_points_ortho(wd, src["id"], pts, view=args.view, now=now, scene=scene,
                                    px_per_m=args.px_per_m, topic=args.topic)
        return fit_points(wd, src["id"], pts, now=now, scene=scene, topic=args.topic)


if __name__ == "__main__":
    sys.exit(main())
