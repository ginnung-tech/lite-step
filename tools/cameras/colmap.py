"""COLMAP's text model (``cameras.txt``, ``images.txt``, ``points3D.txt``) to and from contract ``cameras`` 1.0.

    model = colmap.read_text(cameras_txt, images_txt, points3d_txt)   # {"images": {name: {...}}, "points": {...}}
    texts = colmap.write_text({"a.jpg": camera_doc}, keypoints={...})  # {"cameras", "images", "points3D", "lost"}

COLMAP's pixel convention is ours (its documentation: the upper-left corner is (0, 0), the upper-left pixel's centre
(0.5, 0.5)), so pixels pass through unchanged. COLMAP stores world-to-camera (a Hamilton quaternion qw qx qy qz and
t); the pose here is its inverse: R = R_cw^T, centre = -R_cw^T t. COLMAP's image is the working picture, so an
imported camera has no image operations and its sensor is the working picture.
"""

from __future__ import annotations

import numpy as np

from tools.cameras.model import Camera, validate

#: COLMAP model -> (our projection, parameter names in COLMAP's order)
MODELS = {
    "SIMPLE_PINHOLE": ("pinhole", ["f", "cx", "cy"]),
    "PINHOLE": ("pinhole", ["fx", "fy", "cx", "cy"]),
    "SIMPLE_RADIAL": ("pinhole", ["f", "cx", "cy", "k1"]),
    "RADIAL": ("pinhole", ["f", "cx", "cy", "k1", "k2"]),
    "OPENCV": ("pinhole", ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"]),
    "FULL_OPENCV": ("pinhole", ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"]),
    "OPENCV_FISHEYE": ("fisheye-equidistant", ["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"]),
}


def quat_to_R(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R) -> list[float]:
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return (q if q[0] >= 0 else -q).tolist()


def _lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def _calibration(cam_id: str, model: str, w: int, h: int, params: list[float]) -> dict:
    if model not in MODELS:
        raise ValueError(f"COLMAP camera model {model} is not read (known: {', '.join(MODELS)})")
    projection, names = MODELS[model]
    if len(params) != len(names):
        raise ValueError(f"COLMAP {model} takes {len(names)} parameters, got {len(params)}")
    p = dict(zip(names, params))
    fx, fy = (p["f"], p["f"]) if "f" in p else (p["fx"], p["fy"])
    if model == "FULL_OPENCV" and any(p[k] != 0 for k in ("k4", "k5", "k6")):
        raise ValueError("COLMAP FULL_OPENCV with a rational denominator (k4, k5, k6 not 0) is not held by "
                         "brown-conrady")
    if projection == "fisheye-equidistant":
        dist = {"model": "kannala-brandt", "coeffs": [p["k1"], p["k2"], p["k3"], p["k4"]]}
    elif any(k in p for k in ("k1", "p1")):
        dist = {"model": "brown-conrady",
                "coeffs": [p.get("k1", 0.0), p.get("k2", 0.0), p.get("p1", 0.0), p.get("p2", 0.0), p.get("k3", 0.0)]}
    else:
        dist = {"model": "none", "coeffs": []}
    return {"id": f"colmap-{cam_id}", "projection": projection, "sensorPx": [w, h], "focalPx": [fx, fy],
            "principalPx": [p["cx"], p["cy"]], "distortion": dist}


def read_text(cameras: str, images: str, points3d: str = "") -> dict:
    """Every image as a ``cameras`` 1.0 camera (in a ``relative`` frame: COLMAP's world has no project), with its
    keypoints ``[(u, v, point3D id or -1)]``; and the 3D points by id."""
    cals = {}
    for ln in _lines(cameras):
        f = ln.split()
        cals[f[0]] = _calibration(f[0], f[1], int(f[2]), int(f[3]), [float(v) for v in f[4:]])
    out: dict = {"images": {}, "points": {}}
    rows = _lines(images)
    if len(rows) % 2:
        raise ValueError("images.txt: every image needs its line of keypoints (which may be empty)")
    for head, kps in zip(rows[0::2], rows[1::2]):
        f = head.split()
        q, t, cam_id, name = [float(v) for v in f[1:5]], np.array([float(v) for v in f[5:8]]), f[8], f[9]
        R_cw = quat_to_R(q)
        cal = cals[cam_id]
        doc = {"version": "1.0", "calibration": cal,
               "imageGeometry": {"ops": [], "sizePx": list(cal["sensorPx"])},
               "pose": {"frame": {"kind": "relative"}, "R": R_cw.T.tolist(), "centreM": (-R_cw.T @ t).tolist()}}
        errs = validate(doc)
        if errs:
            raise ValueError(f"{name}: " + "; ".join(errs[:5]))
        k = kps.split()
        out["images"][name] = {"id": f[0], "camera": doc,
                               "keypoints": [(float(k[i]), float(k[i + 1]), int(k[i + 2])) for i in range(0, len(k), 3)]}
    for ln in _lines(points3d):
        f = ln.split()
        out["points"][int(f[0])] = [float(v) for v in f[1:4]]
    return out


def _effective(cam: Camera) -> tuple[dict, np.ndarray, list[str]]:
    """The working picture's calibration as COLMAP can hold it, the pose's R (operations folded in), and what
    is lost."""
    cal, A = cam.calibration, cam.A
    lost: list[str] = []
    if cam.projection not in ("pinhole", "fisheye-equidistant"):
        raise ValueError(f"COLMAP holds no {cam.projection} camera")
    if "maskPx" in cam.doc["imageGeometry"]:
        lost.append("maskPx: COLMAP has no picture area")
    eff = cam.effective_pinhole()
    if not isinstance(eff, str):
        K, R, _ = eff
        if abs(K[0, 1]) > 1e-9:
            raise ValueError("a skewed effective camera is not held by COLMAP")
        return ({**cal, "sensorPx": list(cam.size), "focalPx": [K[0, 0], K[1, 1]],
                 "principalPx": [K[0, 2], K[1, 2]]}, R, lost)
    # crop and resize only: an axis-aligned scale and shift keeps the distortion's normalised coordinates
    if abs(A[0, 1]) > 1e-12 or abs(A[1, 0]) > 1e-12 or np.abs(A[2] - [0, 0, 1]).max() > 1e-12 or A[0, 0] <= 0 \
            or A[1, 1] <= 0:
        raise ValueError(f"COLMAP cannot hold this camera's image operations with its distortion ({eff})")
    (fx, fy), (cx, cy) = cal["focalPx"], cal["principalPx"]
    return ({**cal, "sensorPx": list(cam.size), "focalPx": [A[0, 0] * fx, A[1, 1] * fy],
             "principalPx": [A[0, 0] * cx + A[0, 2], A[1, 1] * cy + A[1, 2]]}, cam.R, lost)


def write_text(cameras: dict[str, dict], keypoints: dict[str, list] | None = None,
               points: dict[int, list] | None = None) -> dict:
    """``cameras`` 1.0 cameras (by image name) as COLMAP text. Each camera gets its own COLMAP camera. Returns
    the three texts and ``lost``: what COLMAP could not hold, per image. A camera COLMAP cannot hold raises."""
    cam_lines, img_lines, lost = ["# Camera list"], ["# Image list"], {}
    for i, (name, doc) in enumerate(cameras.items(), start=1):
        cam = Camera.from_doc(doc)
        cal, R, why = _effective(cam)
        (fx, fy), (cx, cy), d = cal["focalPx"], cal["principalPx"], cal["distortion"]
        w, h = cal["sensorPx"]
        if cal["projection"] == "fisheye-equidistant":
            k = d["coeffs"] if d["model"] == "kannala-brandt" else [0.0] * 4
            model, params = "OPENCV_FISHEYE", [fx, fy, cx, cy, *k]
        elif d["model"] == "none":
            model, params = "PINHOLE", [fx, fy, cx, cy]
        else:
            k1, k2, p1, p2, k3 = d["coeffs"]
            model, params = ("OPENCV", [fx, fy, cx, cy, k1, k2, p1, p2]) if k3 == 0 else \
                ("FULL_OPENCV", [fx, fy, cx, cy, k1, k2, p1, p2, k3, 0.0, 0.0, 0.0])
        cam_lines.append(f"{i} {model} {w} {h} " + " ".join(repr(float(v)) for v in params))
        R_cw = R.T
        t = -R_cw @ cam.centre
        q = R_to_quat(R_cw)
        img_lines.append(f"{i} " + " ".join(repr(float(v)) for v in [*q, *t]) + f" {i} {name}")
        kps = (keypoints or {}).get(name, [])
        img_lines.append(" ".join(f"{float(u)!r} {float(v)!r} {int(pid)}" for u, v, pid in kps))
        if why:
            lost[name] = why
    pts = ["# 3D point list"] + [f"{pid} " + " ".join(repr(float(c)) for c in X) + " 128 128 128 0.0"
                                 for pid, X in (points or {}).items()]
    return {"cameras": "\n".join(cam_lines) + "\n", "images": "\n".join(img_lines) + "\n",
            "points3D": "\n".join(pts) + "\n", "lost": lost}
