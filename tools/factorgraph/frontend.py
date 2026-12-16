"""Photo front-end for printed markers (spec "Solving": front-ends only supply measurements and initial values).

Detects ArUco markers, then re-measures every corner from the marker's four sides in linear light (``refine``):
ArUco's own sub-pixel corners are found on the sRGB picture, where a blurred black-to-white edge reads about half
a pixel into the black, so every marker came out about 1.5% small and the printed-size factors scaled the whole
solve up by about 1%. A detection is one marker in one photo: its id and its four corners in the corner convention
(the top-left pixel's centre at (0.5, 0.5), contract ``cameras``), in ArUco's order. ArUco and ``refine`` work in
OpenCV's pixels (centres at integers); the half pixel is added once, at ``detect``'s output.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _cv2():
    import cv2
    return cv2


def detector(dictionary: str):
    cv2 = _cv2()
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 100
    params.cornerRefinementMinAccuracy = 0.001
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)


def detect(image_path: Path, dictionary: str, det=None, lens=None) -> dict[int, np.ndarray]:
    """``{marker id: 4x2 corners}`` of one photo. A marker id seen twice in one photo is dropped (ambiguous).

    ``lens`` (``(K, [k1, k2, p1, p2, k3])``, a known Brown-Conrady lens) undistorts the picture first, so the corners
    are the pinhole's through K. The picture, not the corners: refinement fits straight edges, and a lens bends them
    (an outer marker's corners come out a tenth of a pixel better this way)."""
    cv2 = _cv2()
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"could not read {image_path}")
    if lens is not None:
        from tools.factortest.noise import undistort_image
        img = undistort_image(img, *lens)
    corners, ids, _ = (det or detector(dictionary)).detectMarkers(img)
    out: dict[int, np.ndarray] = {}
    dup = set()
    if ids is None:
        return out
    lin = srgb_to_linear(img)
    for c, i in zip(corners, ids.ravel()):
        i = int(i)
        if i in out:
            dup.add(i)
        out[i] = refine(lin, c.reshape(4, 2).astype(np.float64)) + 0.5   # OpenCV pixels -> corner convention
    for i in dup:
        del out[i]
    return out


#: a side thinner than this per bit (the marker's side over its 6 bits) is not re-measured; its corners keep ArUco's
MIN_BIT_PX = 2.0


def srgb_to_linear(gray: np.ndarray) -> np.ndarray:
    x = gray.astype(np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def refine(lin: np.ndarray, quad: np.ndarray, *, samples: int = 32, bits: int = 6) -> np.ndarray:
    """A marker's corners re-measured in linear light: along each side's normal, where the intensity crosses
    halfway between the border's dark level and the light surround; a line fitted to each side (outliers
    trimmed); the corners are the lines' intersections. ``quad`` is ArUco's guess (good to about a pixel); a
    corner whose two sides could not be measured keeps it."""
    cv2 = _cv2()
    img = lin.astype(np.float32)

    def sample(xy):
        m = xy.astype(np.float32)
        return cv2.remap(img, m[:, 0].reshape(1, -1), m[:, 1].reshape(1, -1), cv2.INTER_LINEAR).ravel()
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
        bit = abs(float(n @ ((a + b) / 2 - (o1 + o2) / 2))) / bits
        if bit < MIN_BIT_PX:
            lines.append(None)
            continue
        reach = min(2.5, 0.45 * bit)
        offs = np.arange(-reach, reach + 1e-9, 0.1)
        p0s = a[None, :] + np.linspace(0.2, 0.8, samples)[:, None] * L * t[None, :]
        grid = p0s[:, None, :] + offs[None, :, None] * n[None, None, :]
        levels = np.stack([p0s - 0.5 * bit * n, p0s + 0.5 * bit * n], axis=1)
        vals = sample(np.concatenate([grid.reshape(-1, 2), levels.reshape(-1, 2)]))
        V = vals[:grid.shape[0] * grid.shape[1]].reshape(grid.shape[:2])
        DL = vals[grid.shape[0] * grid.shape[1]:].reshape(samples, 2)
        pts = []
        for p0, v, (dark, light) in zip(p0s, V, DL):
            if light - dark < 0.1:
                continue
            half = (dark + light) / 2.0
            above = np.nonzero((v[:-1] < half) & (v[1:] >= half))[0]
            if len(above) != 1:
                continue  # no clean single crossing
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
            P = P[np.abs(r - np.median(r)) <= 3 * 1.4826 * mad + 0.02]
        c = P.mean(0)
        lines.append((c, np.linalg.svd(P - c)[2][0]))
    out = quad.copy()
    for k in range(4):
        la, lb = lines[(k - 1) % 4], lines[k]
        if la is None or lb is None:
            continue
        (c1, d1), (c2, d2) = la, lb
        s = np.linalg.solve(np.array([d1, -d2]).T, c2 - c1)
        out[k] = c1 + s[0] * d1
    return out
