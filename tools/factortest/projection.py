"""The projection check (README "Metrics and pass criteria"): does Godot draw the scene where K and the exported pose say?

Two parts, both against the ground-truth marker corners:

1. **Conventions**: Godot's own ``unproject_position`` of every corner, against the harness's projection with the
   exported K and ``T_project_cam``. Godot's pixel coordinates and the harness's both put the top-left
   pixel's centre at (0.5, 0.5) (the corner convention), so they compare directly. Catches axis, frame and K mistakes exactly.
2. **Rendered**: where the corners are in the rendered image, measured without the front-end. Each side of every
   marker found by ArUco is re-measured in linear light (sRGB decoded): along the side's normal, the point where
   the intensity crosses halfway between the local dark and light levels; a line is fitted to each side (outliers
   trimmed) and the corners are the lines' intersections. Linear light matters: the renderer filters the texture
   in linear light and writes sRGB, so in sRGB a blurred black-to-white edge reads ~0.6 px into the black.

Fixed criterion (spec): the rendered error of every measured corner at most 0.5 px, reported as max, p95 and
median; and at least 48 corners measured in the set (a corner whose two sides have a bit under 4 px in the photo
is too thin to measure; photos with nothing measurable are named, and the conventions part still covers them).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tools.factorgraph import frontend, se3

LIMIT_PX = 0.5
MIN_MEASURED = 48  # one board's corners


def srgb_to_linear(gray: np.ndarray) -> np.ndarray:
    x = gray.astype(np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _sample(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
    import cv2
    m = xy.astype(np.float32)
    m = m - 0.5                       # corner-convention points, sampled where OpenCV's pixel centres are
    return cv2.remap(img.astype(np.float32), m[:, 0].reshape(1, -1), m[:, 1].reshape(1, -1),
                     cv2.INTER_LINEAR).ravel()


def refine_quad(lin: np.ndarray, quad: np.ndarray, *, samples: int = 32, bits: int = 6,
                min_bit_px: float = 4.0) -> np.ndarray | None:
    """Corners of a marker (a dark border one bit wide, on a light surround), re-measured in linear light.
    ``quad`` is a first guess (ArUco's), good to about a pixel. Every sample is sized to the marker's bit as the
    photo shows it across that side (the distance to the opposite side over ``bits``): the dark level is read in
    the middle of the border, the light level half a bit outside, the crossing searched within 0.45 bit. A side
    whose bit is under ``min_bit_px`` (too thin to measure) or with too few clean samples is not measured, and
    neither are its two corners: they are NaN. ``None`` when no corner could be measured."""
    centre = quad.mean(0)
    lines = []
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        t = b - a
        L = float(np.linalg.norm(t))
        t /= L
        n = np.array([-t[1], t[0]])
        if n @ ((a + b) / 2 - centre) < 0:
            n = -n  # outward
        o1, o2 = quad[(k + 2) % 4], quad[(k + 3) % 4]
        across = abs(float(n @ ((a + b) / 2 - (o1 + o2) / 2)))
        bit = across / bits
        if bit < min_bit_px:
            lines.append(None)
            continue
        reach = min(2.5, 0.45 * bit)
        offs = np.arange(-reach, reach + 1e-9, 0.1)
        # every sample of this side in one lookup: rows are samples, columns the offsets along the normal,
        # plus the dark (half a bit in) and light (half a bit out) levels
        p0s = a[None, :] + np.linspace(0.2, 0.8, samples)[:, None] * L * t[None, :]
        grid = p0s[:, None, :] + offs[None, :, None] * n[None, None, :]
        levels = np.stack([p0s - 0.5 * bit * n, p0s + 0.5 * bit * n], axis=1)
        vals = _sample(lin, np.concatenate([grid.reshape(-1, 2), levels.reshape(-1, 2)]))
        V = vals[:grid.shape[0] * grid.shape[1]].reshape(grid.shape[:2])
        DL = vals[grid.shape[0] * grid.shape[1]:].reshape(samples, 2)
        pts = []
        for p0, v, (dark, light) in zip(p0s, V, DL):
            if light - dark < 0.1:
                continue
            half = (dark + light) / 2.0
            above = np.nonzero((v[:-1] < half) & (v[1:] >= half))[0]
            if len(above) != 1:
                continue  # no clean single crossing (a neighbouring edge in the window)
            i = int(above[0])
            f = (half - v[i]) / (v[i + 1] - v[i])
            pts.append(p0 + (offs[i] + f * 0.1) * n)
        if len(pts) < samples // 3:
            lines.append(None)
            continue
        P = np.array(pts)
        for _ in range(2):  # fit, trim beyond 3 MAD, refit
            c = P.mean(0)
            d = np.linalg.svd(P - c)[2][0]
            r = (P - c) @ np.array([-d[1], d[0]])
            mad = float(np.median(np.abs(r - np.median(r)))) or 1e-6
            keep = np.abs(r - np.median(r)) <= 3 * 1.4826 * mad + 0.02
            P = P[keep]
        c = P.mean(0)
        lines.append((c, np.linalg.svd(P - c)[2][0]))
    out = np.full((4, 2), np.nan)
    for k in range(4):
        a, b = lines[(k - 1) % 4], lines[k]
        if a is None or b is None:
            continue
        (c1, d1), (c2, d2) = a, b
        s = np.linalg.solve(np.array([d1, -d2]).T, c2 - c1)
        out[k] = c1 + s[0] * d1
    return None if np.isnan(out).all() else out


def check(set_dir: Path, render_set: dict, truth: dict[str, np.ndarray], dictionary: str) -> dict:
    """Both parts over one render set."""
    import cv2

    ids = render_set["checkPoints"]
    P = np.stack([truth[k] for k in ids])
    conv, rendered, unmeasured, per_photo = [], [], 0, []
    det = frontend.detector(dictionary)
    for cam in render_set["cameras"]:
        uv, z = se3.project_points(cam["K"], cam["R_project_cam"], cam["centre"], P)
        g = np.asarray(cam["checkPixelsGodot"], dtype=np.float64)
        front = (z > 0) & ~np.asarray(cam["checkBehind"])
        conv.extend(np.linalg.norm(uv[front] - g[front], axis=1).tolist())
        gray = cv2.imread(str(set_dir / cam["image"]), cv2.IMREAD_GRAYSCALE)
        lin = srgb_to_linear(gray)
        errs = []
        for m, q in frontend.detect(set_dir / cam["image"], dictionary, det).items():
            r = refine_quad(lin, q)
            for k in range(4):
                key = f"m{m}c{k}"
                if r is None or np.isnan(r[k]).any():
                    unmeasured += 1
                elif key in ids:
                    errs.append(float(np.linalg.norm(r[k] - uv[ids.index(key)])))
        rendered.extend(errs)
        per_photo.append({"id": cam["id"], "corners": len(errs), "maxPx": max(errs) if errs else None})
    conv_a, ren_a = np.array(conv), np.array(rendered)
    out = {
        "limitPx": LIMIT_PX,
        "conventionsMaxPx": float(conv_a.max()) if len(conv_a) else None,
        "renderedMaxPx": float(ren_a.max()) if len(ren_a) else None,
        "renderedP95Px": float(np.percentile(ren_a, 95)) if len(ren_a) else None,
        "renderedMedianPx": float(np.median(ren_a)) if len(ren_a) else None,
        "cornersMeasured": int(len(ren_a)),
        "cornersUnmeasured": unmeasured,
        "perPhoto": per_photo,
    }
    # A check that measured little proves little. The rendered part checks the renderer, which is the same for
    # every photo (the conventions part checks every photo's geometry exactly), so the floor is absolute: at
    # least MIN_MEASURED corners in the set. Photos too far or too flat to measure are named.
    out["measuredShare"] = len(ren_a) / max(1, len(ren_a) + unmeasured)
    out["photosUnmeasured"] = [p["id"] for p in per_photo if not p["corners"]]
    out["pass"] = bool(len(conv_a) and out["conventionsMaxPx"] <= LIMIT_PX and len(ren_a) >= MIN_MEASURED
                       and out["renderedMaxPx"] <= LIMIT_PX)
    return out
