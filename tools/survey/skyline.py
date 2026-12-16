"""A photo's skyline, how clearly it stands, and a camera found from it.

    python -m tools.survey skyline --image P [--model output.ifc] [--eye 1.2,3.0] --out DIR

**The skyline** is, per column, the first pixel from the top that is not sky. Sky is what is connected to the
top edge and changes slowly: grown from the top row, pixel to pixel, while the colour changes little.
What is not sky must stand on the ground (reach the bottom edge); speckle in the sky is sky.

**How clearly it stands** decides whether a detector may be believed there. Per column the colour step across
the skyline (CIE Lab, 4 px above against 4 px below) gives ``definition``: ``clear`` (a dark body on a bright
sky), ``soft`` or ``camouflaged`` (a white shell under a white sky). These are the same words a trace carries
(``tools.survey.trace``), so a detected skyline takes the same sigma multipliers. A photo whose top tenth is not
mostly sky has no skyline to trust, and neither has one whose sky ran through a faint horizon down to the
picture's foot (``leaked``). ``separable`` is false for both: trace it by eye or ask the person.

**What it cannot tell.** A body as pale as the sky behind it does not stop the growth: the skyline passes
below it and reads ``clear`` where it meets the ground. When that body carries fine detail (window bands,
joints, mullions) the "sky" just above the skyline is rougher than the open sky at the picture's top: such a
column is ``paleAbove``, its definition is ``camouflaged``, and a photo with more than ``PALE_MAX`` of its
columns so is not ``separable``. A smooth pale shell has no such detail and is still not detected. Look at
``skyline-check.png`` before any use: the line must run along the subject's own top.
The thresholds (``STEP_CLEAR``, ``STEP_SOFT``) are not calibrated against a known scene: a factor made from a
detected skyline is ``kind="uncalibrated"``.

**A camera from the skyline** (``search``): for a photo nobody placed. The camera is first taken to stand level
and unrolled (a person, a tripod, a hovering drone with the horizon level): bearing round the model, eye height,
distance, pan, the lens's vertical shift and the focal length. Every camera on a grid round the model is
scored by its skyline against the photo's, the best twelve that are not neighbours are refined, the best four
of those refined again on all the model's points. Then each of those four is refined once more as a **tilted**
camera: pitched and rolled, with no lens shift (a phone held up or turned, a drone looking down; the level
camera's shift is the pitch it starts from). The tilted camera is kept only when its cost is under
``TILT_GAIN`` of the level one's, so a level photo comes back level (``"model": "level"`` or ``"tilted"``). A self-test recovers known cameras' bearing within about 2
degrees; distance and focal length trade against each other and are not found separately. The model's ground
(below ``ground_m``) is left out: a plaza's edge fits any horizon. The result says how far the runner-up was
(``runnerUp``): near 1 means another camera fits as well, and the photo does not place itself.

It answers "where was this taken from, roughly, given the model", for a first camera before points or an
outline refine it. It is never a measure of the model: a free camera hides the model's error.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WORK_W = 640          # the sky mask's working width
FIT_W = 320           # the camera search's working width
MIN_TOP_SKY = 0.9     # a skyline is trusted only when this share of the picture's top tenth is sky
LEAK_ROW = 0.9        # ... and its median row is above this share of the height (below: the sky leaked to the ground)
STEP_CLEAR = 25.0     # Lab colour step across the skyline: at least this is "clear"
STEP_SOFT = 10.0      # at least this is "soft"; less is "camouflaged"
CAP = 0.06            # a column's cost is capped at this share of the picture's height
PALE_TEX = 4.0        # "sky" just above the skyline this many times rougher than the open sky's top: a pale body
PALE_FLOOR = 1.0      # ... and rougher by at least this (grey levels of |Laplacian|), so a flawless sky flags nothing
PALE_GAP = 6          # rows left between the skyline and the stretch of "sky" looked at for a pale body
PALE_RUN = 7          # at least this many neighbouring columns (working width) before a pale body is called
PALE_MAX = 0.15       # more than this share of the skyline's columns under a pale body: not separable
TILT_GAIN = 0.8       # a tilted camera is kept only when its cost is under this share of the best level camera's
PITCH_MAX = 60.0      # degrees either way a tilted camera may look up or down
ROLL_MAX = 30.0       # degrees either way it may be turned about its view


def read(path):
    import cv2
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"not a picture: {path}")
    return img


def sky_mask(img, *, step: float = 3.0):
    """``(sky, scale)``: the sky at ``WORK_W`` px wide, and that picture's scale to the photo.

    Grown from the top row, pixel to neighbouring pixel, while the colour (CIE Lab, blurred) changes by less than
    ``step`` per pixel: a sky's gradient to the horizon passes, an edge stops it."""
    import cv2
    h, w = img.shape[:2]
    s = WORK_W / w
    small = cv2.resize(img, (WORK_W, max(8, round(h * s))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.5), cv2.COLOR_BGR2LAB)
    hh, ww = lab.shape[:2]
    m = np.zeros((hh + 2, ww + 2), np.uint8)
    for x in range(0, ww, max(1, ww // 64)):
        if not m[1, x + 1]:
            cv2.floodFill(lab, m, (x, 0), 0, (step,) * 3, (step,) * 3, 4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
    solid = cv2.morphologyEx((m[1:-1, 1:-1] == 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, comp = cv2.connectedComponents(solid, connectivity=8)
    grounded = np.unique(comp[-1][comp[-1] > 0])
    return ~np.isin(comp, grounded), s


def _word(step: float) -> str:
    if step >= STEP_CLEAR:
        return "clear"
    return "soft" if step >= STEP_SOFT else "camouflaged"


def skyline(img) -> dict:
    """``{"v": per column of the working picture, in the photo's pixels (NaN where none), "scale", "sky",
    "separable", "topSkyShare", "definition": per column, "shares": {clear, soft, camouflaged}}``."""
    import cv2
    sky, s = sky_mask(img)
    hh, ww = sky.shape
    first = np.argmin(sky, axis=0).astype(float)
    to_foot = sky.all(axis=0)
    none = to_foot | ~sky[0]
    first[none] = np.nan
    small = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    step = np.abs(np.diff(cv2.GaussianBlur(grey, (0, 0), 1.0), axis=0))
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    definition = np.full(ww, "", dtype=object)
    for x in np.flatnonzero(~none):
        r = int(first[x])
        seg = step[r: min(r + 8, hh - 1), x]      # the flood stops a few pixels before the edge: go to the step
        if len(seg):
            r = r + int(np.argmax(seg))
            first[x] = r + 1.0                    # between rows r and r + 1 (corner convention)
        above, below = lab[max(0, r - 4): max(1, r), x], lab[min(hh - 1, r + 1): min(hh, r + 5), x]
        d = float(np.linalg.norm(above.mean(0) - below.mean(0)))
        definition[x] = _word(d)
    have = definition != ""
    shares = {k: (float((definition[have] == k).mean()) if have.any() else 0.0) for k in ("clear", "soft", "camouflaged")}
    top = float(sky[: max(2, hh // 10)].mean())
    # a pale body the growth went through: the "sky" over the skyline is rough where the open sky is smooth
    rough = cv2.blur(np.abs(cv2.Laplacian(grey, cv2.CV_32F)), (5, 5))
    head = sky[: max(2, hh // 10)]
    calm = float(np.median(rough[: max(2, hh // 10)][head])) if head.any() else 0.0
    run = max(4, hh // 20)
    pale = np.zeros(ww, bool)
    for x in np.flatnonzero(have):
        r = int(first[x])
        if r - run - PALE_GAP >= 0:   # clear of the skyline's own step (the Laplacian and the blur spread it)
            pale[x] = float(rough[r - run - PALE_GAP: r - PALE_GAP, x].mean()) > max(PALE_TEX * calm, calm + PALE_FLOOR)
    # a body is wider than a few columns; a lone rough column is a vertical edge's spill beside it
    pale = cv2.morphologyEx(pale.astype(np.uint8)[None, :], cv2.MORPH_OPEN, np.ones((1, PALE_RUN), np.uint8))[0].astype(bool)
    definition[pale] = "camouflaged"
    shares = {k: (float((definition[have] == k).mean()) if have.any() else 0.0) for k in ("clear", "soft", "camouflaged")}
    pale_share = float(pale[have].mean()) if have.any() else 0.0
    # sky that reaches the picture's foot came through a horizon too faint to stop it (haze over pale ground)
    leaked = bool(to_foot.mean() > 0.5 or (have.any() and np.nanmedian(first) > LEAK_ROW * hh))
    return {"v": first / s, "scale": s, "sky": sky,
            "separable": bool(top >= MIN_TOP_SKY and not leaked and pale_share <= PALE_MAX),
            "leaked": leaked, "topSkyShare": top, "paleAbove": pale, "paleShare": pale_share,
            "definition": definition, "shares": shares}


# -- a camera from the skyline ------------------------------------------------------------------------------------

def level_camera(p, centre, size):
    """``(R world to camera, c, f px, shift px)`` of a level, unrolled camera: bearing (deg round ``centre``), eye
    height (m), distance (m), pan (deg), vertical shift (share of the height), focal length (share of the width).
    Two more numbers make it a tilted camera: pitch (deg, + looks up) and roll (deg, + turns the picture's top
    to its right), applied in that order after the pan."""
    az, height, dist, pan, shift, f = p[:6]
    a = np.radians(az)
    c = np.array([centre[0] + dist * np.cos(a), centre[1] + dist * np.sin(a), height])
    z = np.array([centre[0] - c[0], centre[1] - c[1], 0.0])
    z /= np.linalg.norm(z)
    b = np.radians(pan)
    z = np.array([z[0] * np.cos(b) - z[1] * np.sin(b), z[0] * np.sin(b) + z[1] * np.cos(b), 0.0])
    x = np.cross(z, [0, 0, 1.0])
    y = np.cross(z, x)
    if len(p) > 6:
        t, r = np.radians(p[6]), np.radians(p[7])
        z, y = np.cos(t) * z - np.sin(t) * y, np.sin(t) * z + np.cos(t) * y
        x, y = np.cos(r) * x + np.sin(r) * y, -np.sin(r) * x + np.cos(r) * y
    return np.stack([x, y, z]), c, f * size[0], shift * size[1]


def point_skyline(P, p, centre, size) -> np.ndarray:
    """The skyline of points (N x 3) through a level camera: per column the highest point's row, NaN where none."""
    w, h = size
    R, c, f, sh = level_camera(p, centre, size)
    q = (P - c) @ R.T
    q = q[q[:, 2] > 0.5]
    u = q[:, 0] / q[:, 2] * f + w / 2
    v = q[:, 1] / q[:, 2] * f + h / 2 + sh
    ok = (u >= 0) & (u < w)
    top = np.full(w, np.inf)
    np.minimum.at(top, u[ok].astype(int), v[ok])
    top[~np.isfinite(top)] = np.nan
    return np.clip(top, 0, None)


def surface_points(V, T, n: int = 250000, seed: int = 0) -> np.ndarray:
    """The vertices and points spread over the triangles by area, so every column has some of the skin in it."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    i = rng.choice(len(T), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return np.concatenate([V, a[i] + u[:, None] * (b[i] - a[i]) + v[:, None] * (c[i] - a[i])])


def _cost(p, P, centre, size, photo, eye):
    if not (20.0 < p[2] < 3000 and 0.4 < p[5] < 4 and eye[0] <= p[1] <= eye[1] and abs(p[4]) < 0.6 and abs(p[3]) < 40):
        return 1.0
    if len(p) > 6 and not (abs(p[6]) < PITCH_MAX and abs(p[7]) < ROLL_MAX):
        return 1.0
    top = point_skyline(P, p, centre, size)
    have = np.isfinite(photo)
    d = np.abs(top - photo) / size[1]
    d = np.where(np.isfinite(top), np.minimum(d, CAP), CAP)       # no model in a column the photo has: the cap
    return float(d[have].mean() / CAP)


def _apart(s, t) -> bool:
    """Two poses that are not neighbours: another bearing or another distance."""
    return abs((s[0] - t[0] + 180) % 360 - 180) > 10 or abs(np.log(s[2] / t[2])) > 0.3


def _scan(P, centre, span, size, photo_v, eye) -> list:
    """``[(cost, pose)]`` of every camera on the grid that sees the model where the photo has a skyline, best
    first; each one's vertical shift is the median gap to the photo's skyline."""
    have = np.isfinite(photo_v)
    e0 = float(np.clip(1.7, *eye))
    grid = []
    for az in range(0, 360, 5):
        for k in (0.5, 0.8, 1.2, 1.8, 2.7):
            for pan in (-16, -8, 0, 8, 16):
                for f in (0.6, 0.9, 1.3, 1.9):
                    p = [az, e0, span * k, pan, 0.0, f]
                    top = point_skyline(P, p, centre, size)
                    gap = (photo_v - top)[have & np.isfinite(top)]
                    if len(gap) >= 0.3 * have.sum():
                        p[4] = float(np.clip(np.median(gap) / size[1], -0.55, 0.55))
                        grid.append((_cost(p, P, centre, size, photo_v, eye), tuple(p)))
    grid.sort(key=lambda t: t[0])
    return grid


def _spread(grid: list, most: int = 12) -> list:
    """The best poses of a scan that are not neighbours of one another."""
    starts: list = []
    for _, s in grid:
        if all(_apart(s, t) for t in starts):
            starts.append(s)
        if len(starts) == most:
            break
    return starts


def search(points, photo_v, size, *, eye=(1.2, 3.0), ground_m: float = 0.5) -> dict:
    """The camera whose skyline of ``points`` (the model's skin, m, z up) best matches ``photo_v`` (the photo's
    skyline, one row per column of a ``size = (w, h)`` picture, NaN where none): level, or tilted when that fits
    clearly better (``TILT_GAIN``).

    Returns ``{"pose": [bearing, eye, distance, pan, shift, focal] (+ [pitch, roll] when tilted), "model": "level"
    or "tilted", "levelCost": the best level camera's cost, "cost", "medianPx", "p90Px", "matchedShare",
    "runnerUp": the next best camera's cost over the best's (from another bearing or distance), "centre"}``."""
    from scipy.optimize import minimize
    P = np.asarray(points, float)
    centre = (P.min(0) + P.max(0)) / 2
    span = float(np.linalg.norm(P.max(0) - P.min(0)))
    P = P[P[:, 2] > ground_m]
    coarse = P[:: max(1, len(P) // 60000)]
    grid = _scan(P[:: max(1, len(P) // 20000)], centre, span, size, photo_v, eye)
    if not grid:
        raise ValueError("no camera on the grid sees the model where the photo has a skyline")
    step = np.diag([4, 0.3, span * 0.1, 3, 0.05, 0.12])
    first = []
    for s in _spread(grid):
        r = minimize(_cost, s, args=(coarse, centre, size, photo_v, eye), method="Nelder-Mead",
                     options={"maxiter": 300, "xatol": 0.05, "fatol": 1e-4,
                              "initial_simplex": np.array(s) + np.vstack([np.zeros(6), step])})
        first.append((float(r.fun), r.x))
    first.sort(key=lambda t: t[0])
    done = []
    for _, x in first[:4]:
        r = minimize(_cost, x, args=(P, centre, size, photo_v, eye), method="Nelder-Mead",
                     options={"maxiter": 900, "xatol": 0.01, "fatol": 1e-6})
        done.append((float(r.fun), r.x))
    done.sort(key=lambda t: t[0])
    tilted = [_tilt(x, P, coarse, centre, size, photo_v, eye) for _, x in done]
    tilted.sort(key=lambda t: t[0])
    level_cost = done[0][0]
    model = "level"
    if tilted and tilted[0][0] < TILT_GAIN * level_cost:
        model = "tilted"
        done = tilted + done
    cost, x = done[0]
    others = [c for c, y in done[1:] + first[4:] if _apart(y, x)]
    d = np.abs(point_skyline(P, x, centre, size) - photo_v)
    ok = np.isfinite(d) & (d <= CAP * size[1])
    return {"pose": [float(v) for v in x], "model": model, "levelCost": level_cost, "cost": cost, "centre": centre.tolist(),
            "medianPx": float(np.median(d[ok])) if ok.any() else None,
            "p90Px": float(np.percentile(d[ok], 90)) if ok.any() else None,
            "matchedShare": float(ok.sum() / max(1, np.isfinite(photo_v).sum())),
            "runnerUp": float(min(others) / max(cost, 1e-9)) if others else None}


def _held(q, x):
    """A tilted pose from the seven numbers that move (the shift held at 0)."""
    return [q[0], q[1], q[2], q[3], 0.0, q[4], q[5], q[6]]


def _tilt(x, P, coarse, centre, size, photo_v, eye):
    """``(cost, pose)``: the level pose ``x`` refined as a tilted camera with no lens shift; its shift is the pitch
    it starts from."""
    from scipy.optimize import minimize
    pitch = np.degrees(np.arctan2(x[4] * size[1], x[5] * size[0]))   # a shift down the picture: the view looks up
    q0 = np.array([x[0], x[1], x[2], x[3], x[5], pitch, 0.0])
    step = np.diag([2, 0.3, max(1.0, x[2] * 0.05), 2, 0.05, 2, 2])
    f = lambda q, pts: _cost(_held(q, x), pts, centre, size, photo_v, eye)  # noqa: E731
    r = minimize(f, q0, args=(coarse,), method="Nelder-Mead",
                 options={"maxiter": 600, "xatol": 0.02, "fatol": 1e-5, "initial_simplex": q0 + np.vstack([np.zeros(7), step])})
    r = minimize(f, r.x, args=(P,), method="Nelder-Mead", options={"maxiter": 900, "xatol": 0.01, "fatol": 1e-6})
    return float(r.fun), np.array(_held(r.x, x))


def as_camera(pose, centre, size, photo_size) -> dict:
    """A found pose as the graph's camera: ``{"R": camera to project (OpenCV axes), "c", "K"}`` at the photo's size."""
    R, c, f, sh = level_camera(pose, centre, size)
    k = photo_size[0] / size[0]
    return {"R": R.T.tolist(), "c": c.tolist(),
            "K": [[f * k, 0.0, photo_size[0] / 2], [0.0, f * k, photo_size[1] / 2 + sh * k], [0.0, 0.0, 1.0]]}


def run(image, out, *, model=None, eye=(1.2, 3.0)) -> dict:
    """Write ``skyline.json`` and ``skyline-check.png`` (the skyline coloured by definition) in ``out``; with a
    model (an IFC) also the camera found from it and the model's skyline in the check picture."""
    import cv2
    img = read(image)
    sk = skyline(img)
    h, w = img.shape[:2]
    cols = (np.arange(len(sk["v"])) + 0.5) * w / len(sk["v"])          # column centres, corner convention
    res = {"image": str(image), "size": [w, h], "separable": sk["separable"], "leaked": sk["leaked"],
           "paleShare": round(sk["paleShare"], 3),
           "topSkyShare": round(sk["topSkyShare"], 3),
           "shares": {k: round(v, 3) for k, v in sk["shares"].items()},
           "points": [[round(float(u), 1), round(float(v), 1), str(d)] for u, v, d in zip(cols, sk["v"], sk["definition"])
                      if np.isfinite(v)],
           "kind": "uncalibrated"}
    pic = img.copy()
    colour = {"clear": (60, 200, 60), "soft": (0, 200, 255), "camouflaged": (60, 60, 255)}
    r = max(1, w // 640)
    for u, v, d in res["points"]:
        cv2.circle(pic, (int(u), int(v)), r, colour[d], -1)
    if model is not None:
        from .scene import Scene
        sc = Scene.from_ifc(Path(model))
        V, T = np.asarray(sc.vertices, float), np.asarray(sc.triangles)
        V = V / 1000.0 if np.abs(V).max() > 5000 else V
        size = (FIT_W, max(8, round(h * FIT_W / w)))
        n_sk = len(sk["v"])
        xs = np.clip(((np.arange(FIT_W) + 0.5) * n_sk / FIT_W - 0.5).round(), 0, n_sk - 1).astype(int)
        photo_v = sk["v"][xs] * FIT_W / w
        if not sk["separable"]:
            res["camera"] = None
            res["why"] = "the sky does not stand apart from the subject in this photo: no camera from its skyline"
        else:
            P = surface_points(V, T)
            found = search(P, photo_v, size, eye=eye)
            found["camera"] = as_camera(found["pose"], found["centre"], size, (w, h))
            res["camera"] = found
            top = point_skyline(P[P[:, 2] > 0.5], found["pose"], np.asarray(found["centre"]), size) * w / FIT_W
            for x, v in enumerate(top):
                if np.isfinite(v):
                    cv2.circle(pic, (int(x * w / FIT_W), int(v)), r, (255, 120, 0), -1)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "skyline.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    cv2.imencode(".png", pic)[1].tofile(str(out / "skyline-check.png"))
    return res
