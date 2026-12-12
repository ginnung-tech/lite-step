"""Scoring an outside agent's L5 result against the truth (README "L5: a giant worm").

The agent works in its own frame. Its solved cameras (``result.json``, ``R`` world to camera and ``c``) are
matched to the true ones by photo order and aligned by Umeyama (a similarity: scale, rotation, translation), and
everything it modelled is moved by that alignment. Then:

- **cameras**: position error (m) and rotation error (deg) after the alignment;
- **model to truth**: every modelled surface above the ground, sampled every ~``spacing`` metres, as its signed
  distance to the true skin (positive outside);
- **truth to model**: the true skin above the ground, as its distance to the nearest modelled sample (how much of
  the worm the model covers: the share within 0.25 / 0.5 / 1 m);
- **heading**: the bearing the agent gave for its +Y, against the truth's, after the alignment's rotation;
- **scale**: the alignment's scale (1 when the agent's scale, from the figure, is right).

The figure "1" is left out of the surfaces (elements within ``figure_m`` of the true figure, after alignment).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.factorgraph import se3
from tools.factortest import worm as W


def _sample(vertices: np.ndarray, triangles: np.ndarray, spacing: float, rng) -> np.ndarray:
    """Points on the triangles, about one per ``spacing`` squared metres (at least one per triangle)."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = np.maximum(1, np.round(area / spacing ** 2)).astype(int)
    idx = np.repeat(np.arange(len(triangles)), n)
    u, v = rng.random(len(idx)), rng.random(len(idx))
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])


def _file(path: Path, suffix: str) -> Path:
    """``path`` resolved, refused unless it is an existing file with ``suffix``."""
    p = Path(path).resolve()
    if p.suffix.lower() != suffix or not p.is_file():
        raise SystemExit(f"not a {suffix} file: {p}")
    return p


def out_file(path: Path) -> Path:
    """Where the score is written: a ``.json`` file whose folder exists, resolved."""
    p = Path(path).resolve()
    if p.suffix.lower() != ".json" or not p.parent.is_dir() or p.is_dir():
        raise SystemExit(f"the score goes to a .json file in an existing folder: {p}")
    return p


def _stats(d: np.ndarray) -> dict:
    a = np.abs(d)
    return {"n": int(len(d)), "medianM": float(np.median(a)), "p95M": float(np.percentile(a, 95)),
            "maxM": float(a.max()), "meanSignedM": float(np.mean(d))}


def score(truth_dir: Path, result: Path, ifc: Path, *, spacing: float = 0.25, figure_m: float = 6.0) -> dict:
    truth_dir = Path(truth_dir).resolve()
    scene_file = _file(truth_dir / "scene.json", ".json")
    cams_file = _file(truth_dir / "cameras.json", ".json")
    result = _file(result, ".json")
    ifc = _file(ifc, ".ifc")
    scene = json.loads(scene_file.read_text(encoding="utf-8"))
    cams = json.loads(cams_file.read_text(encoding="utf-8"))["cameras"]
    res = json.loads(result.read_text(encoding="utf-8"))
    # the solved cameras sit under "estimates" or "cameras"; the centre is "c" or "centre"
    est = res.get("estimates") or res.get("cameras") or res
    truth = {k: np.asarray(v) for k, v in scene["worm"].items() if isinstance(v, list)}
    truth.update({k: v for k, v in scene["worm"].items() if not isinstance(v, list)})

    # photo-NN (the handoff's names) is the NN-th true camera
    pairs = []
    for i, c in enumerate(cams):
        e = est.get(f"photo-{i + 1:02d}")
        centre = None if e is None else e.get("c", e.get("centre"))
        if centre is not None and "R" in e:
            pairs.append((np.asarray(e["R"], float), np.asarray(centre, float),
                          np.asarray(c["R_project_cam"], float).T, np.asarray(c["centre"], float)))
    if len(pairs) < 3:
        raise SystemExit(f"{result}: {len(pairs)} cameras found under estimates.photo-NN or cameras.photo-NN; need 3 to align")
    s, Ra, t = se3.umeyama([p[1] for p in pairs], [p[3] for p in pairs], with_scale=True)

    def to_truth(p):
        return s * np.asarray(p) @ Ra.T + t

    cam_pos = [float(np.linalg.norm(to_truth(c) - ct)) for _, c, _, ct in pairs]
    # the agent's R is world to camera (OpenCV); the truth's R_project_cam.T is too
    cam_rot = [se3.rotation_angle_deg(R @ Ra.T, Rt) for R, _, Rt, _ in pairs]

    from tools.survey.scene import Scene
    sc = Scene.from_ifc(ifc)
    V0 = np.asarray(sc.vertices, dtype=float)                       # the agent's own frame
    V = to_truth(V0)
    T = np.asarray(sc.triangles)
    fig = np.asarray(scene["spec"]["scaleFigure"]["at"], float)
    keep = []
    for k in range(len(sc.elements)):
        tri = T[np.asarray(sc.tri_element) == k]
        if not len(tri):
            continue
        centre = V[np.unique(tri)].mean(0)
        if np.linalg.norm(centre[:2] - fig) > figure_m:
            keep.append(tri)
    if not keep:
        raise SystemExit(f"{ifc}: no element apart from the figure")
    rng = np.random.default_rng(0)
    # the model's flat cut at its own ground is not a surface it claims: drop it in the agent's frame, before
    # the alignment (which can lift that cut a few centimetres above the true ground and into the true body)
    model = _sample(V0, np.concatenate(keep), spacing, rng)
    model = to_truth(model[model[:, 2] > 0.05])
    m2t = W.surface_distance(model, truth)

    mesh = W.surface({"centreline": truth["centreline"], "radius": truth["radius"], "arcM": truth["arcM"]})
    skin = _sample(mesh["positions"], mesh["indices"], spacing, rng)
    skin = skin[skin[:, 2] > 0.05]
    from scipy.spatial import cKDTree
    t2m, _ = cKDTree(model).query(skin)

    heading = None
    if "heading" not in res and "headingDeg" in res:         # flat form: headingDeg (+ headingSigmaDeg)
        res = {**res, "heading": {"bearingDeg": res["headingDeg"], "sigmaDeg": res.get("headingSigmaDeg")}}
    if "heading" in res:
        h = res["heading"]
        given = float(h.get("bearingDeg", h.get("deg", h.get("value", np.nan))) if isinstance(h, dict) else h)
        y_true = Ra @ np.array([0.0, 1.0, 0.0])                     # the agent's +Y in the true frame
        true_brg = (scene["geo"]["headingDeg"] + np.degrees(np.arctan2(y_true[0], y_true[1]))) % 360
        heading = {"givenDeg": given, "trueDeg": float(true_brg),
                   "errorDeg": float((given - true_brg + 180) % 360 - 180),
                   "sigmaDeg": (h.get("sigmaDeg") if isinstance(h, dict) else None)}
    return {
        "alignment": {"scale": float(s), "cameras": len(pairs)},
        "cameras": {"positionRmseM": float(np.sqrt(np.mean(np.square(cam_pos)))), "positionMaxM": max(cam_pos),
                    "rotationMeanDeg": float(np.mean(cam_rot)), "rotationMaxDeg": max(cam_rot)},
        "modelToTruth": _stats(m2t),
        "truthToModel": {**_stats(t2m), **{f"within{w}m": float(np.mean(t2m <= w)) for w in (0.25, 0.5, 1.0)}},
        "heading": heading,
        "truth": {"lengthM": float(truth["lengthM"]), "radiusM": [float(truth["radius"].min()),
                                                                   float(truth["radius"].max())]},
    }
