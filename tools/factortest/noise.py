"""Noise tiers on clean renders (README "A run"; spec T0-T4). One render set serves every tier; each draw is
reproducible from its seed. Built so far: T0 (nothing), T1 (Gaussian pixel noise, then JPEG) and T2 (T1 on a picture
remapped through a known Brown-Conrady lens, ``distortion``).

T2 remaps the render it has, so the picture's edge pulls in from beyond what was drawn: a barrel lens leaves those
pixels black. The spec renders wider first; a subject well inside the frame (every planned photo holds it with a
margin) is not touched by the black."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TIERS = ("T0", "T1", "T2", "T3", "T4")
#: T3 is T2 with each photo's exposure off by ``t3.evSigma`` stops (in linear light, so highlights clip as a camera's
#: do). Its motion blur and rolling shutter are deferred with the video captures (arbirk 2026-12-16). T4 is a sensor
#: tier: its pictures are T3's; its sensors (a phone's GNSS, a hand-drawn sketch) are drawn in scene.py
#: T2's lens when the scene names none: a phone's mild barrel (OpenCV's k1, k2, p1, p2, k3, on the focal length)
T2_DEFAULT = {"k1": -0.12, "k2": 0.04, "p1": 0.0004, "p2": -0.0003, "k3": 0.0}


def version(spec: dict) -> str:
    """The noisy photos' cache key: this file and the tier settings. A change to either makes new photos."""
    h = hashlib.sha256(Path(__file__).read_bytes())
    h.update(json.dumps(spec.get("t1"), sort_keys=True).encode())
    h.update(json.dumps(spec.get("t2"), sort_keys=True).encode())
    h.update(json.dumps(spec.get("t3"), sort_keys=True).encode())
    return h.hexdigest()[:10]


def apply(tier: str, spec: dict, src_dir: Path, images: list[str], seed: int, out_dir: Path) -> dict[str, Path]:
    """``{image name: path}`` of the photos at ``tier``. T0 is the render itself."""
    if tier == "T0":
        return {name: src_dir / name for name in images}
    if tier == "T4":
        tier = "T3"
    if tier not in ("T1", "T2", "T3"):
        raise ValueError(f"noise tier {tier} is not built yet (built: {', '.join(TIERS)})")
    import cv2

    cfg = spec["t1"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, name in enumerate(images):
        dst = out_dir / (Path(name).stem + ("" if tier == "T1" else "." + tier.lower()) + ".jpg")
        if not dst.is_file():
            img = cv2.imread(str(src_dir / name), cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(src_dir / name)
            if tier in ("T2", "T3"):
                img = distort_image(img, np.asarray(_K_of(spec), float), coeffs(spec))
            if tier == "T3":
                img = expose(img, exposure_ev(spec, seed, i))
            rng = np.random.default_rng([seed, 1, i])
            noisy = np.clip(img.astype(np.float64) + rng.normal(0.0, cfg["pixelSigmaDN"], img.shape), 0, 255)
            if not cv2.imwrite(str(dst), noisy.round().astype(np.uint8),
                               [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpegQuality"])]):
                raise OSError(f"could not write {dst}")
        out[name] = dst
    return out


def coeffs(spec: dict) -> list[float]:
    """T2's lens as OpenCV's five numbers: k1, k2, p1, p2, k3."""
    c = {**T2_DEFAULT, **(spec.get("t2") or {})}
    return [float(c[k]) for k in ("k1", "k2", "p1", "p2", "k3")]


def distortion(tier: str, spec: dict) -> dict | None:
    """What the evidence says of the lens at ``tier``: None, or ``{"model": "brown-conrady", "coeffs": [...]}`` (the
    lens is known, as from a calibration: T2 tests that the solve takes it, not that it finds it)."""
    return {"model": "brown-conrady", "coeffs": coeffs(spec)} if tier in ("T2", "T3", "T4") else None


def _K_of(spec: dict) -> np.ndarray:
    from tools.factortest import capture as C
    return C.intrinsics(spec["image"])


def _cv(K: np.ndarray) -> np.ndarray:
    """K in OpenCV's pixel-centre convention (the corner convention's principal point less half a pixel)."""
    Kc = np.array(K, float)
    Kc[0, 2] -= 0.5
    Kc[1, 2] -= 0.5
    return Kc


def _undistort(px: np.ndarray, Kc: np.ndarray, dist: list[float]) -> np.ndarray:
    """OpenCV-convention pixels through the lens back to the pinhole's (Nx2): the fixed-point inversion OpenCV's
    undistortPoints does, run to convergence (its default 5 steps leave tenths of a pixel at a phone's corners)."""
    k1, k2, p1, p2, k3 = dist
    fx, fy, cx, cy = Kc[0, 0], Kc[1, 1], Kc[0, 2], Kc[1, 2]
    xd = (px[:, 0] - cx) / fx
    yd = (px[:, 1] - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(60):
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radial
        y = (yd - dy) / radial
    return np.stack([x * fx + cx, y * fy + cy], axis=1)


def distort_image(img: np.ndarray, K: np.ndarray, dist: list[float]) -> np.ndarray:
    """The picture the lens would have made of ``img`` (a perfect pinhole picture through ``K``): each output pixel
    takes the pinhole pixel its ray came from."""
    import cv2
    h, w = img.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    und = _undistort(np.stack([xs.ravel(), ys.ravel()], axis=1), _cv(K), dist).reshape(h, w, 2)
    return cv2.remap(img, und[..., 0].astype(np.float32), und[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _distort(px: np.ndarray, Kc: np.ndarray, dist: list[float]) -> np.ndarray:
    """OpenCV-convention pinhole pixels to where the lens puts them (Nx2), closed form."""
    k1, k2, p1, p2, k3 = dist
    x = (px[:, 0] - Kc[0, 2]) / Kc[0, 0]
    y = (px[:, 1] - Kc[1, 2]) / Kc[1, 1]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd * Kc[0, 0] + Kc[0, 2], yd * Kc[1, 1] + Kc[1, 2]], axis=1)


def undistort_image(img: np.ndarray, K: np.ndarray, dist: list[float]) -> np.ndarray:
    """The pinhole picture through ``K`` of a picture through the lens: each pinhole pixel takes the lens pixel its
    ray lands on (the inverse of ``distort_image``)."""
    import cv2
    h, w = img.shape[:2]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    m = _distort(np.stack([xs.ravel(), ys.ravel()], axis=1), _cv(K), dist).reshape(h, w, 2).astype(np.float32)
    return cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def undistort_px(px: np.ndarray, K: np.ndarray, dist: list[float]) -> np.ndarray:
    """Corner-convention pixels of a picture through the lens, as the pinhole through ``K`` would have them."""
    p = np.asarray(px, float).reshape(-1, 2) - 0.5
    return _undistort(p, _cv(K), dist) + 0.5


def exposure_ev(spec: dict, seed: int, i: int) -> float:
    """T3: photo ``i``'s exposure error in stops, drawn from the seed."""
    return float(np.random.default_rng([seed, 3, i]).normal(0.0, float(spec["t3"]["evSigma"])))


def expose(img: np.ndarray, ev: float) -> np.ndarray:
    """``img`` (8-bit sRGB) exposed ``ev`` stops more: scaled in linear light, clipped at white, back to sRGB."""
    x = img.astype(np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) * 2.0 ** ev
    lin = np.clip(lin, 0.0, 1.0)
    out = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)
