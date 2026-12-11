"""Clean renders and their ground truth, from Godot (README "Rendering and the cache"); cached.

A render set is one test scene, one capture and one seed. It is rendered once and reused by every evidence mix
and noise tier; it is rendered again only when the scene spec, the capture plan or the Godot side changes (all
three are in the cache key). Godot is the build ``$GODOT_BIN`` names.

The set's ground truth is written from what Godot reports it used, not from what was asked:

- ``scene.json``: the spec, the seed, the geo anchor and ``T_project_godot``.
- ``cameras.json``: per photo its id, image size, K and distortion (none) and ``T_project_cam`` (OpenCV camera),
  converted from Godot's own camera transform; and ``printScale``, the real print's scale (the truth's markers
  are ``markerSize * printScale``; 1 for L1, whose blocks are as specified).
- ``scene.glb``: the meshes (glTF, Y up as Godot's world is; ``T_project_godot`` turns it into the project frame).
- ``cameras.godot.json``: Godot's raw report, with ``unproject_position`` of the check points.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from tools.factorgraph import se3
from tools.factortest import capture as C
from tools.factortest import scene as S

HERE = Path(__file__).resolve().parent
GODOT_PROJECT = HERE / "godot"
CACHE = HERE / ".cache" / "renders"


def godot_bin() -> Path:
    g = os.environ.get("GODOT_BIN")
    if not g:
        raise RuntimeError("GODOT_BIN is not set: it names the Godot 4 editor binary the harness renders with")
    p = Path(g)
    if not p.is_file():
        raise RuntimeError(f"GODOT_BIN={g} is not a file")
    return p


def _harness_hash() -> str:
    h = hashlib.sha256()
    for name in ("render.gd", "project.godot"):
        h.update((GODOT_PROJECT / name).read_bytes())
    for name in ("render.py", "scene.py", "capture.py"):
        h.update((HERE / name).read_bytes())
    h.update((HERE.parent / "factorgraph" / "se3.py").read_bytes())  # the camera poses and frames
    h.update((HERE.parent / "factorgraph" / "sun.py").read_bytes())  # where the sun stands
    g = os.environ.get("GODOT_BIN")
    if g and Path(g).is_file():  # the Godot build: its name and size
        h.update(f"{Path(g).name}:{Path(g).stat().st_size}".encode())
    return h.hexdigest()[:12]


def set_dir(spec: dict, capture: str, seed: int) -> Path:
    variant = f"{spec['variant']}-" if spec.get("variant") else ""
    return CACHE / spec["level"] / f"{variant}{capture}-s{seed}-{S.spec_hash(spec)}-{_harness_hash()}"


def _quad(qid: str, png: Path, mips_out: Path, size, centre_project, axes=None) -> dict:
    """A textured quad for render.gd: its picture's mip chain, its size and centre, and (when it does not lie
    face up) its Godot basis: PlaneMesh's X along the picture's right, its Y the side the picture faces, its Z
    down the picture."""
    q = {"id": qid, "image": str(png), "mips": S.mip_chain(png, mips_out), "size": list(size),
         "centre": se3.project_to_godot(centre_project).tolist()}
    if axes is not None:
        u, v, n = axes
        q["basis"] = [(se3.R_PROJECT_GODOT.T @ a).tolist() for a in (u, n, -v)]
    return q


def _godot_camera(R_cv, c) -> tuple[list, list]:
    """The Godot Camera3D transform (basis columns x, y, z; origin) of a project-frame OpenCV pose."""
    B = se3.R_PROJECT_GODOT.T @ np.asarray(R_cv) @ se3.GODOT_CAM_TO_CV
    return [B[:, 0].tolist(), B[:, 1].tolist(), B[:, 2].tolist()], se3.project_to_godot(c).tolist()


def render(spec: dict, capture: str, seed: int, *, force: bool = False, log=print) -> Path:
    out = set_dir(spec, capture, seed)
    if (out / "cameras.json").is_file() and not force:
        return out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    planned = C.plan(spec, capture, seed)
    if S.has_boxes(spec):
        scale = 1.0
        quads = [_quad(f["id"], S.pattern_image(f, out / f"{f['id']}.png"), out / f"{f['id']}.mips", f["size"],
                       f["centre"], f["axes"]) for f in S.box_faces(spec)]
    else:
        b = spec["board"]
        W, H = S.board_size(b)
        scale = S.print_scale(spec, seed)
        quads = [_quad(b["id"], S.board_image(b, out / "board.png"), out / "board.mips", [W * scale, H * scale],
                       [0.0, 0.0, b["height"]])]
    spheres = []
    for i, st in enumerate(S.spheres_truth(spec, seed)):
        png = S.sphere_image(spec, out / f"{st['id']}.png", i)
        spheres.append({"id": st["id"], "radius": st["radius"], "image": str(png),
                        "mips": S.mip_chain(png, out / f"{st['id']}.mips"),
                        "centre": se3.project_to_godot(st["centre"]).tolist()})
    light = S.sun_light(spec)
    truth = S.scene_truth(spec, scale, seed)
    check_ids = sorted(truth)
    job = {
        "out": str(out),
        "image": spec["image"],
        "sun": {**{k: light[k] for k in ("pitch", "yaw", "energy")},
                **{k: spec["sun"][k] for k in ("shadowMaxDistance",) if k in spec["sun"]}},
        "ground": {**spec["ground"], "seed": seed},
        "quads": quads,
        "spheres": spheres,
        "cameras": [dict(zip(("basis", "origin"), _godot_camera(p["R"], p["c"])), id=p["id"]) for p in planned],
        "checkPoints": [se3.project_to_godot(truth[k]).tolist() for k in check_ids],
    }
    (out / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    log(f"render {spec['level']} {capture} seed {seed}: {len(planned)} photos -> {out}")
    # Godot needs a window to render (a headless Godot has no renderer); it is kept small, off screen and
    # without focus, and all pictures are drawn in an off-screen SubViewport at full size.
    proc = subprocess.run([str(godot_bin()), "--path", str(GODOT_PROJECT), "--position", "-4000,-4000",
                           "-s", "render.gd", "--",
                           str(out / "job.json")], capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=600)
    (out / "godot.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0 or not (out / "cameras.godot.json").is_file():
        raise RuntimeError(f"Godot render failed (exit {proc.returncode}); see {out / 'godot.log'}")
    raw = json.loads((out / "cameras.godot.json").read_text(encoding="utf-8"))
    K = C.intrinsics(spec["image"])
    cams = []
    for r in raw["cameras"]:
        B = np.array(r["basis"]).T  # rows were columns
        R, c = se3.godot_camera_to_project(B, r["origin"])
        w, h = r["image"]
        if [w, h] != [spec["image"]["width"], spec["image"]["height"]]:
            raise RuntimeError(f"{r['id']}: Godot rendered {w}x{h}, the spec asks for "
                               f"{spec['image']['width']}x{spec['image']['height']}")
        cams.append({"id": r["id"], "image": f"{r['id']}.png", "size": [w, h], "K": K.tolist(),
                     "distortion": None, "R_project_cam": R.tolist(), "centre": c.tolist(),
                     "checkPixelsGodot": r["checkPixels"], "checkBehind": r["checkBehind"]})
    (out / "scene.json").write_text(json.dumps({
        "spec": spec, "seed": seed, "capture": capture, "geo": spec["geo"], "printScale": scale, "sun": light,
        "sphere": ({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in S.sphere_truth(spec, seed).items()}
                   if S.spheres(spec) else None),
        "spheres": [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in t.items()}
                    for t in S.spheres_truth(spec, seed)],
        "T_project_godot": np.block([[se3.R_PROJECT_GODOT, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]).tolist(),
        "godot": raw["godot"]}, indent=1), encoding="utf-8")
    # cameras.json marks the set complete: written last, and whole (a rename), so an interrupted render is redone
    tmp = out / "cameras.json.tmp"
    tmp.write_text(json.dumps({"printScale": scale, "checkPoints": check_ids, "cameras": cams}, indent=1),
                   encoding="utf-8")
    os.replace(tmp, out / "cameras.json")
    return out


def load_set(path: Path) -> dict:
    cams = json.loads((path / "cameras.json").read_text(encoding="utf-8"))
    for c in cams["cameras"]:
        c["R_project_cam"] = np.array(c["R_project_cam"])
        c["centre"] = np.array(c["centre"])
        c["K"] = np.array(c["K"])
    return cams
