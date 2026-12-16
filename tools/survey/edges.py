"""Edges and false colours: every way of seeing where one thing ends and the next begins in a picture.

An outline is rarely one clean step in brightness. A dome in front of a dome of the same grey ends where its
**pattern** changes, a body against its own shadow ends in a faint shading step, a pale surface against a pale sky
ends in colour only. No single detector sees all of these, so this module computes many and keeps them apart:

- **False colours** (`false_colours`): the picture's channels pulled apart and stretched so a person (and an agent
  looking at an image) can see what the eye misses: each RGB channel, Lab's L, a and b, HSV's saturation and value,
  the colour's three principal components, local contrast (CLAHE) and a shadow lift.
- **Edge maps** (`edge_maps`), each a float image 0..1, one per kind of boundary:
  - `colour`: the colour gradient over Lab as one tensor (Di Zenzo), so a step in any channel counts;
  - `canny-1`, `canny-2`, `canny-4`: Canny's thin edges at three blurs (fine detail to broad outline);
  - `log`: zero crossings of the Laplacian of Gaussian, weighted by their slope (closed contours);
  - `texture`: the gradient of local texture (a Gabor energy bank at 4 orientations and 2 wavelengths, and the
    local spread at 2 scales), where one pattern meets another of the same brightness;
  - `shading`: the gradient of the heavily smoothed brightness, where a curved surface turns from the light;
  - `combined`: the largest of them, each scaled to its own 99.5th percentile.
- **A search along a predicted outline** (`search`): for each point of an outline the model predicts (its pixel
  and its normal), the strongest response of each map within a band along the normal, to a tenth of a pixel. This
  is how a model's outline is measured against a picture: from the model's side, every point of it, both ways
  round when the picture's own outline is also searched from the model.

Everything is OpenCV, NumPy and SciPy (no learned model), so it is the same on every machine. The command is
`python -m tools.survey edges --image P [--out DIR] [--predict OUTLINE.json] [--band PX]`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

#: The maps `edge_maps` returns, in the order they are drawn.
MAPS = ("colour", "canny-1", "canny-2", "canny-4", "log", "texture", "shading", "combined")
#: The panels `false_colours` returns, in the order they are drawn.
PANELS = ("red", "green", "blue", "lab-l", "lab-a", "lab-b", "hsv-s", "hsv-v", "pca-1", "pca-2", "pca-3",
          "clahe", "shadow-lift")


def _read(image) -> np.ndarray:
    """A picture as BGR float32 0..1. Accepts a path or an array (BGR, or grey)."""
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read {image}")
    else:
        img = np.asarray(image)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return img.astype(np.float32)


def _stretch(a: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    """0..1 between two percentiles: a channel's own range, not the format's."""
    p0, p1 = np.percentile(a, [lo, hi])
    return np.clip((a - p0) / max(p1 - p0, 1e-9), 0.0, 1.0).astype(np.float32)


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2Lab)  # float input: L 0..100, a and b about -127..127


def false_colours(image) -> dict[str, np.ndarray]:
    """Each panel 0..1 (grey). See the module's list."""
    img = _read(image)
    b, g, r = cv2.split(img)
    lab = _lab(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    flat = img.reshape(-1, 3) - img.reshape(-1, 3).mean(0)
    _, _, vt = np.linalg.svd(flat[:: max(1, flat.shape[0] // 200000)], full_matrices=False)
    pcs = (flat @ vt.T).reshape(img.shape)
    l8 = np.clip(lab[..., 0] * 2.55, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l8).astype(np.float32) / 255.0
    lum = lab[..., 0] / 100.0
    out = {"red": _stretch(r), "green": _stretch(g), "blue": _stretch(b),
           "lab-l": _stretch(lab[..., 0]), "lab-a": _stretch(lab[..., 1]), "lab-b": _stretch(lab[..., 2]),
           "hsv-s": _stretch(hsv[..., 1]), "hsv-v": _stretch(hsv[..., 2]),
           "pca-1": _stretch(pcs[..., 0]), "pca-2": _stretch(pcs[..., 1]), "pca-3": _stretch(pcs[..., 2]),
           "clahe": clahe, "shadow-lift": _stretch(np.power(np.clip(lum, 0, 1), 0.35))}
    return out


def _tensor_gradient(channels: Iterable[np.ndarray], sigma: float = 1.0) -> np.ndarray:
    """The gradient of several channels at once (Di Zenzo): the square root of the structure tensor's largest
    eigenvalue, so a step in any channel, or in several that disagree in sign, counts as one edge."""
    gxx = gyy = gxy = None
    for c in channels:
        s = cv2.GaussianBlur(c, (0, 0), sigma) if sigma > 0 else c
        gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3)
        gxx = gx * gx if gxx is None else gxx + gx * gx
        gyy = gy * gy if gyy is None else gyy + gy * gy
        gxy = gx * gy if gxy is None else gxy + gx * gy
    tr = gxx + gyy
    det = np.sqrt(np.maximum((gxx - gyy) ** 2 + 4 * gxy * gxy, 0))
    return np.sqrt(np.maximum((tr + det) / 2, 0)).astype(np.float32)


def _scaled(a: np.ndarray, q: float = 99.5) -> np.ndarray:
    top = float(np.percentile(a, q))
    return np.clip(a / max(top, 1e-9), 0.0, 1.0).astype(np.float32)


def texture_features(lum: np.ndarray) -> list[np.ndarray]:
    """Local texture as channels: Gabor energy at 4 orientations and 2 wavelengths, and the local spread at 2
    scales, each smoothed over a few of its own wavelengths and scaled to unit spread."""
    feats = []
    for lam in (6.0, 14.0):
        for k in range(4):
            kern = cv2.getGaborKernel((0, 0), sigma=0.56 * lam, theta=np.pi * k / 4, lambd=lam, gamma=0.6, psi=0)
            kern -= kern.mean()
            resp = np.abs(cv2.filter2D(lum, cv2.CV_32F, kern))
            feats.append(cv2.GaussianBlur(resp, (0, 0), 1.2 * lam))
    for s in (3.0, 8.0):
        m = cv2.GaussianBlur(lum, (0, 0), s)
        v = cv2.GaussianBlur(lum * lum, (0, 0), s) - m * m
        feats.append(np.sqrt(np.maximum(v, 0)))
    return [f / max(float(f.std()), 1e-9) for f in feats]


def edge_maps(image) -> dict[str, np.ndarray]:
    """Each map 0..1, the picture's size. See the module's list."""
    img = _read(image)
    lab = _lab(img)
    lum = (lab[..., 0] / 100.0).astype(np.float32)
    out: dict[str, np.ndarray] = {}
    out["colour"] = _scaled(_tensor_gradient([lab[..., 0] / 100.0, lab[..., 1] / 100.0, lab[..., 2] / 100.0], 1.0))
    l8 = np.clip(lum * 255, 0, 255).astype(np.uint8)
    for s in (1, 2, 4):
        blur = cv2.GaussianBlur(l8, (0, 0), s)
        gm = cv2.magnitude(cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1))
        hi = float(np.percentile(gm, 90))
        out[f"canny-{s}"] = (cv2.Canny(blur, 0.4 * hi, hi, L2gradient=True) > 0).astype(np.float32)
    lg = cv2.Laplacian(cv2.GaussianBlur(lum, (0, 0), 2.0), cv2.CV_32F, ksize=3)
    sgn = lg > 0
    zc = np.zeros_like(lum, dtype=bool)
    zc[:, 1:] |= sgn[:, 1:] != sgn[:, :-1]
    zc[1:, :] |= sgn[1:, :] != sgn[:-1, :]
    slope = cv2.magnitude(cv2.Sobel(lg, cv2.CV_32F, 1, 0), cv2.Sobel(lg, cv2.CV_32F, 0, 1))
    out["log"] = _scaled(np.where(zc, slope, 0).astype(np.float32))
    out["texture"] = _scaled(_tensor_gradient(texture_features(lum), 2.0))
    out["shading"] = _scaled(_tensor_gradient([lum], 6.0))
    out["combined"] = np.max(np.stack([out[k] for k in MAPS[:-1]]), axis=0)
    return out


def search(maps: dict[str, np.ndarray], points, normals, band: float = 20.0, step: float = 0.5) -> list[dict]:
    """For each predicted outline point (pixel, x right y down) and its unit normal, each map's strongest
    response within ``band`` px along the normal: ``{px, normal, best: {map, offset, strength}, maps: {name:
    {offset, strength}}}``. ``offset`` is along the normal, to a tenth of a pixel (a parabola through the peak and
    its neighbours); ``None`` where the line leaves the picture."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    nrm = np.asarray(normals, dtype=np.float64).reshape(-1, 2)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    ts = np.arange(-band, band + 1e-9, step)
    out = []
    for p, n in zip(pts, nrm):
        xy = p[None, :] + ts[:, None] * n[None, :]
        row = {"px": [round(float(p[0]), 2), round(float(p[1]), 2)], "normal": [round(float(n[0]), 4), round(float(n[1]), 4)],
               "maps": {}, "best": None}
        for name, m in maps.items():
            h, w = m.shape
            ok = (xy[:, 0] >= 0.5) & (xy[:, 0] <= w - 0.5) & (xy[:, 1] >= 0.5) & (xy[:, 1] <= h - 0.5)
            if ok.sum() < 3:
                row["maps"][name] = None
                continue
            vals = cv2.remap(m, (xy[:, 0] - 0.5).astype(np.float32).reshape(1, -1), (xy[:, 1] - 0.5).astype(np.float32).reshape(1, -1),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()
            vals[~ok] = 0
            i = int(np.argmax(vals))
            off = ts[i]
            if 0 < i < len(vals) - 1:
                a, b, c = vals[i - 1], vals[i], vals[i + 1]
                den = a - 2 * b + c
                if abs(den) > 1e-12:
                    off += step * float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
            row["maps"][name] = {"offset": round(float(off), 2), "strength": round(float(vals[i]), 4)}
        cands = [(v["strength"], k) for k, v in row["maps"].items() if v and k != "combined"]
        if cands:
            s, k = max(cands)
            row["best"] = {"map": k, **row["maps"][k]}
        out.append(row)
    return out


def feature_stack(image) -> list[np.ndarray]:
    """The channels a region is told apart by: Lab (each scaled to unit spread) and the texture features."""
    img = _read(image)
    lab = _lab(img)
    lum = (lab[..., 0] / 100.0).astype(np.float32)
    chans = [lab[..., i].astype(np.float32) for i in range(3)]
    chans = [c / max(float(c.std()), 1e-9) for c in chans]
    return chans + texture_features(lum)


def step_search(features: list[np.ndarray], points, normals, band: float = 20.0, window: float = 8.0,
                step: float = 0.5) -> list[dict]:
    """Where a region ends along each normal: for every offset within ``band``, the features over ``window`` px on
    each side are compared (the distance between their means over their pooled spread, summed over the
    channels), and the offset that separates them best is the edge. Unlike the strongest gradient this is not
    drawn to the strong pattern edges inside a textured body: it finds where the inside stops looking like the
    inside. ``{px, normal, offset, contrast}`` per point (contrast in pooled standard deviations)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    nrm = np.asarray(normals, dtype=np.float64).reshape(-1, 2)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    reach = band + window
    ts = np.arange(-reach, reach + 1e-9, step)
    wn = int(round(window / step))
    centre = [i for i, t in enumerate(ts) if -band - 1e-9 <= t <= band + 1e-9]
    h, w = features[0].shape
    out = []
    for p, n in zip(pts, nrm):
        xy = (p[None, :] - 0.5 + ts[:, None] * n[None, :]).astype(np.float32)   # corner point -> OpenCV sample
        ok = (xy[:, 0] >= 0) & (xy[:, 0] <= w - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= h - 1)
        row = {"px": [round(float(p[0]), 2), round(float(p[1]), 2)], "normal": [round(float(n[0]), 4), round(float(n[1]), 4)],
               "offset": None, "contrast": None}
        if ok.sum() < 2 * wn + 3:
            out.append(row)
            continue
        prof = np.stack([cv2.remap(f, xy[:, 0].reshape(1, -1), xy[:, 1].reshape(1, -1), cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE).ravel() for f in features], axis=1)
        cs = np.vstack([np.zeros((1, prof.shape[1])), np.cumsum(prof, 0)])
        cs2 = np.vstack([np.zeros((1, prof.shape[1])), np.cumsum(prof * prof, 0)])
        best, bi = -1.0, None
        scores = np.full(len(ts), -1.0)
        for i in centre:
            a0, a1, b0, b1 = i - wn, i, i, i + wn
            if a0 < 0 or b1 > len(ts) or not (ok[a0:b1].all()):
                continue
            ma = (cs[a1] - cs[a0]) / wn
            mb = (cs[b1] - cs[b0]) / wn
            va = (cs2[a1] - cs2[a0]) / wn - ma * ma
            vb = (cs2[b1] - cs2[b0]) / wn - mb * mb
            pooled = np.sqrt(np.maximum((va + vb) / 2, 0) + 0.05)
            sc = float(np.sqrt((((ma - mb) / pooled) ** 2).sum()))
            scores[i] = sc
            if sc > best:
                best, bi = sc, i
        if bi is not None:
            off = ts[bi]
            if 0 < bi < len(ts) - 1 and scores[bi - 1] >= 0 and scores[bi + 1] >= 0:
                a, b, c = scores[bi - 1], scores[bi], scores[bi + 1]
                den = a - 2 * b + c
                if abs(den) > 1e-12:
                    off += step * float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
            row["offset"], row["contrast"] = round(float(off), 2), round(best, 3)
        out.append(row)
    return out


def evidence_profiles(image, points, normals, band: float = 20.0, step: float = 0.5, window: float = 8.0,
                      maps: dict[str, np.ndarray] | None = None, features: list[np.ndarray] | None = None,
                      normalise: str = "pooled", lab_weight: float = 0.0):
    """Each predicted outline point's evidence along its normal: ``(offsets, scores)``, scores ``[points,
    offsets]``, the sum of the colour gradient and the region change (``step_search``'s contrast), each scaled
    to its own 99th percentile over all points, so neither rules. Feeds ``smooth_outline``."""
    maps = maps if maps is not None else edge_maps(image)
    features = features if features is not None else feature_stack(image)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    nrm = np.asarray(normals, dtype=np.float64).reshape(-1, 2)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    ts = np.arange(-band, band + 1e-9, step)
    wn = max(1, int(round(window / step)))
    h, w = features[0].shape
    grad = np.zeros((len(pts), len(ts)), np.float32)
    region = np.zeros_like(grad)
    for j, (p, n) in enumerate(zip(pts, nrm)):
        xy = (p[None, :] - 0.5 + ts[:, None] * n[None, :]).astype(np.float32)   # corner point -> OpenCV sample
        g = cv2.remap(maps["colour"], xy[:, 0].reshape(1, -1), xy[:, 1].reshape(1, -1), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()
        grad[j] = g
        ext = np.arange(-band - window, band + window + 1e-9, step)
        xe = (p[None, :] - 0.5 + ext[:, None] * n[None, :]).astype(np.float32)
        prof = np.stack([cv2.remap(f, xe[:, 0].reshape(1, -1), xe[:, 1].reshape(1, -1), cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE).ravel() for f in features], axis=1)
        cs = np.vstack([np.zeros((1, prof.shape[1])), np.cumsum(prof, 0)])
        cs2 = np.vstack([np.zeros((1, prof.shape[1])), np.cumsum(prof * prof, 0)])
        for i in range(len(ts)):
            k = i + wn
            ma = (cs[k] - cs[k - wn]) / wn
            mb = (cs[k + wn] - cs[k]) / wn
            va = (cs2[k] - cs2[k - wn]) / wn - ma * ma
            vb = (cs2[k + wn] - cs2[k]) / wn - mb * mb
            if normalise == "pooled":
                d = (ma - mb) / np.sqrt(np.maximum((va + vb) / 2, 0) + 0.05)
            else:
                d = ma - mb
            d[:3] *= lab_weight
            region[j, i] = float(np.sqrt((d ** 2).sum()))
    scores = grad / max(float(np.percentile(grad, 99)), 1e-9) + region / max(float(np.percentile(region, 99)), 1e-9)
    return ts, scores


#: the outline turns by more than this within ``CORNER_SPAN`` points: a corner, where the offsets along the normals
#: before and after are different measures and the path may jump (degrees). Over a span, because an outline's
#: normals are smoothed and turn a corner over several points.
CORNER_DEG = 45.0
CORNER_SPAN = 3
#: a pixel of jump at a corner costs this share of ``penalty``: a side moved whole pays its jump in and out once,
#: a stray edge beside a corner does not pay its way (lite-step#257)
CORNER_PRICE = 0.25


def corners(normals) -> np.ndarray:
    """Per point, whether the outline turns there: its normal and the one ``CORNER_SPAN`` points back differ by more
    than ``CORNER_DEG`` (wrapping round: the first points are compared with the last)."""
    n = np.asarray(normals, dtype=np.float64).reshape(-1, 2)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    k = min(CORNER_SPAN, max(len(n) - 1, 1))
    return np.sum(n * np.roll(n, k, axis=0), axis=1) < np.cos(np.radians(CORNER_DEG))


#: each point's evidence is averaged with this many neighbours either side before the path is searched (not across
#: a corner): the per-point noise of a textured surface, which a cheap path otherwise chases to its side, averages
#: out, while an edge that runs along the outline stays (lite-step#257: 1.55 px into a fine pattern)
ALONG = 2


def _along(scores: np.ndarray, brk: np.ndarray, closed: bool, k: int = ALONG) -> np.ndarray:
    """``scores`` averaged over ``k`` points either side, within each run between corners."""
    n = scores.shape[0]
    if k <= 0 or n < 3:
        return scores
    seg = np.cumsum(brk)                # the run between corners each point is in
    if closed and brk.any():            # a closed outline: the run before the first corner is the last one's
        seg[seg == 0] = seg[-1]
    out = np.empty_like(scores)
    for i in range(n):
        idx = [(i + d) % n if closed else i + d for d in range(-k, k + 1)]
        idx = [j for j in idx if 0 <= j < n and seg[j] == seg[i]]
        out[i] = scores[idx].mean(axis=0)
    return out


def smooth_outline(offsets: np.ndarray, scores: np.ndarray, max_jump_px: float = 0.5, penalty: float = 1.0,
                   closed: bool = False, breaks=None, along: int = ALONG) -> np.ndarray:
    """The one path through the points' profiles (one offset per point) with the most evidence, where neighbouring
    points move at most ``max_jump_px`` apart and each pixel of change costs ``penalty``: the outline as one
    smooth curve, not each point's own strongest edge (Viterbi). For a closed outline the path is solved twice,
    the second time starting where the first one ended, so the seam has no say. ``breaks`` (per point, ``corners``):
    where the outline turns, the offsets before and after are measured along different normals, so the path may jump
    there by any amount, each pixel at ``CORNER_PRICE`` of the ``penalty`` (lite-step#257: across a corner the smoothness held a
    side 8 px off to 1.5 px). ``along``: each point's evidence is first averaged with this many neighbours either
    side, within a run between corners (``ALONG``; 0 keeps each point's own, as the calibrated snap does)."""
    brk = np.zeros(scores.shape[0], bool) if breaks is None else np.asarray(breaks, bool)
    scores = _along(np.asarray(scores, np.float64), brk, closed, along)
    n, m = scores.shape
    step = float(offsets[1] - offsets[0]) if m > 1 else 1.0
    jump = max(1, int(round(max_jump_px / step)))
    def solve(order):
        acc = scores[order[0]].astype(np.float64).copy()
        back = np.zeros((len(order), m), np.int32)
        for t in range(1, len(order)):
            if brk[order[t]]:               # a corner: any jump, each pixel of it at the same price
                cost = acc[None, :] - CORNER_PRICE * penalty * step * np.abs(np.arange(m)[:, None] - np.arange(m)[None, :])
                back[t] = np.argmax(cost, axis=1)
                acc = cost.max(axis=1) + scores[order[t]]
                continue
            prev = np.full(m, -np.inf)
            arg = np.zeros(m, np.int32)
            for d in range(-jump, jump + 1):
                shifted = np.full(m, -np.inf)
                if d >= 0:
                    shifted[d:] = acc[: m - d] - penalty * abs(d) * step
                else:
                    shifted[:d] = acc[-d:] - penalty * abs(d) * step
                better = shifted > prev
                prev[better] = shifted[better]
                arg[better] = (np.arange(m) - d)[better]
            acc = prev + scores[order[t]]
            back[t] = arg
        path = np.zeros(len(order), np.int32)
        path[-1] = int(np.argmax(acc))
        for t in range(len(order) - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path
    order = np.arange(n)
    path = solve(order)
    if closed and n > 2:
        half = n // 2
        order2 = np.r_[np.arange(half, n), np.arange(0, half)]
        p2 = solve(order2)
        path = np.empty(n, np.int32)
        path[order2] = p2
    return offsets[path]


def contact_sheet(images: dict[str, np.ndarray], cols: int = 4, width: int = 480) -> np.ndarray:
    """A grid of grey 0..1 panels, each titled, as BGR uint8."""
    names = list(images)
    h0, w0 = next(iter(images.values())).shape[:2]
    hh = int(round(width * h0 / w0))
    tiles = []
    for name in names:
        t = cv2.resize((np.clip(images[name], 0, 1) * 255).astype(np.uint8), (width, hh), interpolation=cv2.INTER_AREA)
        t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(t, (0, 0), (width, 22), (24, 24, 24), -1)
        cv2.putText(t, name, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 230, 160), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def run(image: str | Path, out: str | Path | None = None, predict: str | Path | None = None, band: float = 20.0,
        window: float = 8.0) -> dict:
    """The command: writes ``false-colours.png`` and ``edges.png`` (contact sheets) and ``edge-<map>.png`` (each
    map, full size, 16-bit). With ``--predict`` (``{"points": [[x, y]...], "normals": [[nx, ny]...], "closed"?}``,
    normals outward) it also writes ``found.json``: per point the offset along its normal where the picture's
    outline lies (``smooth_outline`` through ``evidence_profiles``, one smooth path), the evidence there, and each
    map's own strongest response for comparison. Returns the summary it prints."""
    image = Path(image)
    out = Path(out) if out else image.with_name(image.stem + "-edges")
    out.mkdir(parents=True, exist_ok=True)
    img = _read(image)
    fc = false_colours(img)
    em = edge_maps(img)
    cv2.imwrite(str(out / "false-colours.png"), contact_sheet(fc))
    cv2.imwrite(str(out / "edges.png"), contact_sheet(em))
    for k, m in em.items():
        cv2.imwrite(str(out / f"edge-{k}.png"), (m * 65535).astype(np.uint16))
    summary: dict = {"image": str(image), "out": str(out), "maps": list(em), "panels": list(fc)}
    if predict:
        pr = json.loads(Path(predict).read_text(encoding="utf-8"))
        pts, nrm = pr["points"], pr["normals"]
        if len(pts) != len(nrm) or len(pts) < 2:
            raise ValueError("--predict needs as many normals as points, at least 2")
        ts, scores = evidence_profiles(img, pts, nrm, band=band, window=window, maps=em, features=feature_stack(img))
        path = smooth_outline(ts, scores, closed=bool(pr.get("closed")), breaks=corners(pr["normals"]))
        per_map = search(em, pts, nrm, band=band)
        rows = []
        for i, (p, off) in enumerate(zip(pts, path)):
            j = int(np.argmin(np.abs(ts - off)))
            rows.append({"px": [float(p[0]), float(p[1])], "offset": round(float(off), 2),
                         "found": [round(float(p[0] + off * per_map[i]["normal"][0]), 2), round(float(p[1] + off * per_map[i]["normal"][1]), 2)],
                         "evidence": round(float(scores[i, j]), 3), "maps": per_map[i]["maps"]})
        (out / "found.json").write_text(json.dumps({"band": band, "window": window, "points": rows}, indent=1), encoding="utf-8")
        offs = np.abs(path)
        summary["found"] = {"points": len(rows), "medianAbsOffsetPx": round(float(np.median(offs)), 2),
                            "within1_5px": round(float((offs <= 1.5).mean()), 3), "within3px": round(float((offs <= 3).mean()), 3),
                            "largestOffsetPx": round(float(offs.max()), 2), "file": str(out / "found.json")}
    return summary
