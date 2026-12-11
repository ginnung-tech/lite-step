"""A test scene's spec, its generated assets and its ground truth (README "Test scenes").

L0 is a marker board lying on a textured ground plane: ArUco markers on a white board, generated here with
OpenCV so the truth (every marker corner, in the project frame) is known exactly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = HERE / "scenes"


def load(level: str) -> dict:
    path = SCENES / f"{level}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no test scene {level}: {path} does not exist")
    return json.loads(path.read_text(encoding="utf-8"))


def spec_hash(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def board_size(b: dict) -> tuple[float, float]:
    w = b["cols"] * b["markerSize"] + (b["cols"] - 1) * b["gap"] + 2 * b["marginX"]
    h = b["rows"] * b["markerSize"] + (b["rows"] - 1) * b["gap"] + 2 * b["marginY"]
    return w, h


def print_scale(spec: dict, seed: int) -> float:
    """The real print's scale for ``seed``: the board is printed a little large or small, so that the marker's
    side is off by N(0, sizeSigma). The evidence states the nominal size and sizeSigma (one measurement of the
    print, shared by every marker); the truth carries the drawn error."""
    b = spec["board"]
    rng = np.random.default_rng([20_000, seed])
    return 1.0 + float(rng.normal(0.0, b["sizeSigma"] / b["markerSize"]))


def marker_origins(b: dict) -> dict[int, tuple[float, float]]:
    """Each printed marker's top-left corner, metres from the board's top-left corner (x right, y down the
    picture): the grid, less ``removed``, with ``offsets`` (``{id: [dx, dy]}`` in the project's x and y)."""
    s, g = b["markerSize"], b["gap"]
    removed = set(b.get("removed", []))
    offsets = {int(k): v for k, v in b.get("offsets", {}).items()}
    out = {}
    for r in range(b["rows"]):
        for c in range(b["cols"]):
            i = r * b["cols"] + c
            if i in removed:
                continue
            dx, dy = offsets.get(i, (0.0, 0.0))
            out[i] = (b["marginX"] + c * (s + g) + dx, b["marginY"] + r * (s + g) - dy)
    return out


def marker_corners(b: dict, scale: float = 1.0) -> dict[int, np.ndarray]:
    """Every marker's four corners in the project frame, in ArUco's order (top-left, top-right, bottom-right,
    bottom-left as printed: the board's top is the project's +Y). The board is centred on the origin; ``scale``
    is the print's (``print_scale``)."""
    W, H = board_size(b)
    s, z = b["markerSize"], b["height"]
    out = {}
    for i, (u, v) in marker_origins(b).items():
        x0, y0 = -W / 2 + u, H / 2 - v
        q = np.array([[x0, y0, z], [x0 + s, y0, z], [x0 + s, y0 - s, z], [x0, y0 - s, z]])
        q[:, :2] *= scale
        out[i] = q
    return out


def point_id(marker: int, corner: int) -> str:
    return f"m{marker}c{corner}"


def truth_points(b: dict, scale: float = 1.0) -> dict[str, np.ndarray]:
    return {point_id(m, k): p for m, cs in marker_corners(b, scale).items() for k, p in enumerate(cs)}


def board_image(b: dict, path: Path) -> Path:
    """The board as a PNG: white, with each marker at its place (pixel edges at the metric edges). The picture's
    size must be a power of two each way and every edge a whole texel, or the renderer's mipmaps shift edges."""
    import cv2

    W, H = board_size(b)
    ppm = b["pxPerMetre"]
    wpx, hpx = int(round(W * ppm)), int(round(H * ppm))
    for n, v in (("width", W * ppm), ("height", H * ppm)):
        if abs(v - round(v)) > 1e-9 or int(round(v)) & (int(round(v)) - 1):
            raise ValueError(f"board {n} is {v} px: it must be a whole power of two")
    img = np.full((hpx, wpx), 255, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dictionary"]))
    side = int(round(b["markerSize"] * ppm))
    for i, (u, v) in marker_origins(b).items():
        u0, v0 = u * ppm, v * ppm
        if abs(u0 - round(u0)) > 1e-9 or abs(v0 - round(v0)) > 1e-9:
            raise ValueError(f"marker {i}: its edge is not on a whole texel")
        u0, v0 = int(round(u0)), int(round(v0))
        img[v0:v0 + side, u0:u0 + side] = cv2.aruco.generateImageMarker(d, i, side)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")
    return path


def mip_chain(png: Path, out: Path) -> dict:
    """The board picture with every mipmap level averaged in linear light, as raw RGB8 levels one after another
    (Godot's ``Image.create_from_data`` layout). Godot's own ``generate_mipmaps`` averages the stored sRGB
    values, which moves a black-to-white edge at the coarse levels (about half a pixel in the photos)."""
    import cv2

    img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(png)
    h, w = img.shape
    x = img.astype(np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    levels = []
    while True:
        enc = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
        g = np.clip(np.round(enc * 255.0), 0, 255).astype(np.uint8)
        levels.append(np.repeat(g[:, :, None], 3, axis=2).tobytes())
        if lin.shape == (1, 1):
            break
        hh, ww = max(1, lin.shape[0] // 2), max(1, lin.shape[1] // 2)
        lin = lin[:hh * 2 if lin.shape[0] > 1 else 1, :ww * 2 if lin.shape[1] > 1 else 1]
        lin = lin.reshape(hh, -1, ww, lin.shape[1] // ww).mean(axis=(1, 3))
    out.write_bytes(b"".join(levels))
    return {"width": w, "height": h, "levels": len(levels), "file": str(out)}


def control_points(spec: dict, seed: int) -> tuple[list[dict], list[dict]]:
    """Surveyed points (L0: chosen marker corners) with survey noise drawn from ``seed``: ``(used, held out)``.
    Which point is held out as the checkpoint rotates with the seed."""
    c = spec["control"]
    corners = marker_corners(spec["board"], print_scale(spec, seed))
    rng = np.random.default_rng(10_000 + seed)
    pts = []
    for m in c["markers"]:
        true = corners[m][c["corner"]]
        pts.append({"node": point_id(m, c["corner"]), "true": true,
                    "surveyed": true + rng.normal(0.0, c["sigma"], 3), "sigma": c["sigma"]})
    k = seed % len(pts)
    held = [pts[(k + i) % len(pts)] for i in range(c["checkpoints"])]
    used = [p for p in pts if p not in held]
    return used, held
