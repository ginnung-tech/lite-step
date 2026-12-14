"""Which camera sees the model as the photo shows it: the model's edges, drawn by Datum, matched to the photo's own.

    python -m tools.survey edgematch --ifc model.ifc --photo P --search search.json --out DIR [--points points.json]
                                     [--cameras cameras.json --id v04]

A **naming aid**, not evidence. When a photo cannot be named by eye (which ledge is which level, which corner is
which), this finds the cameras under which the model's own edges lie on the photo's edges, and draws the model's
named points over the photo through the best of them. The agent then places the corners it can see in
``trace.json`` as always: the pose found here never enters the factor graph.

1. **The photo's edges**: Canny on the photo's lightness at the search size, each edge pixel with its normal's
   angle (Sobel), and the distance from every pixel to the nearest edge (with that edge's angle).
2. **The model's edges**: Datum draws the model through each candidate camera (``sensor.look_many``: one ``sense``
   call per 64 cameras, element and depth per pixel). An edge is where the element changes (the outline, and where
   one element meets another), where the depth jumps, or where the surface turns (a crease: the normals of the
   drawn points, from the depth, differ by more than ``CREASE_DEG``).
3. **The cost** of a camera: over the model's edge pixels, the distance to the nearest photo edge, capped at
   ``tau_px`` and scaled to 0..1, plus ``beta`` times how far the two edges' directions differ (0 parallel, 1 square);
   a model edge with no photo edge within ``tau_px`` costs ``1 + beta``. Lower is better. A model with too few edge
   pixels in the frame costs the most.
4. **The search** (cross-entropy): a camera is an orbit about a target point (the azimuth, elevation and distance of
   the camera from it, in the model's frame; the azimuth from +y towards +x), a view offset (pan, tilt), a roll and a
   focal scale (log). From each start, 64 cameras per generation are drawn round the mean, the best eighth becomes
   the next mean and spread. Every start's best is kept: when two starts end far apart with nearly the same cost,
   the photo does not place itself (``ambiguous``).
5. **The naming picture** at the photo's own size through the best camera: the photo dimmed, the model's edges
   over it, and each named point that the model's depth shows as seen (its distance within ``SEEN_TOL`` of the
   drawn depth at its pixel) with its name.

**Sky mode** (``"mode": "sky"``), for a photo whose building stands against a clear sky: the cost of a camera is
where Datum's drawing of the model and the photo's sky disagree (model drawn on sky, or sky where the photo shows
building), as an area over the length of the photo's sky outline: about the mean offset of the outline in pixels.
Every candidate is drawn by Datum (``look_many``); no crease stands in for the outline. ``careTopShare`` counts
only the top share of the rows (a street photo's foreground: other buildings, flags).
Two starts that end apart are ``ambiguous`` within ``SKY_MARGIN_PX`` of each other (pixels at the search ``width``).

Lens: the focal length and principal point come from the photo's camera evidence (contract ``camera-evidence``,
``--cameras``, ``--id``) or from the search file. Distortion is not modelled.

The search file (JSON)::

    {"target": [x, y, z], "focalPx": 1167.2, "principalPx": [533.5, 800], "imageSize": [1067, 1600],
     "starts": [{"azimuthDeg": 120, "elevationDeg": -60, "distanceM": 250}],
     "spread": {"azimuthDeg": 20, "elevationDeg": 10, "distanceLog": 0.3, "panDeg": 5, "tiltDeg": 5,
                "rollDeg": 3, "focalLog": 0.0},
     "zRangeM": [-2, 10], "generations": 12, "width": 400, "tauPx": 8, "beta": 0.5,
     "mode": "creases" | "sky", "careTopShare": 0.85}

A start leaves out what is 0 (pan, tilt, roll, focal scale). ``focalLog`` 0 keeps the lens fixed. ``zRangeM`` refuses
cameras outside a height band (a street photo: the camera is on the street).
"""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from . import sensor as S
from .camera import PerspectiveCamera
from .raycast import Frame

logger = logging.getLogger(__name__)

PARAMS = ("azimuthDeg", "elevationDeg", "distanceLog", "panDeg", "tiltDeg", "rollDeg", "focalLog")
CREASE_DEG = 25.0

SEEN_TOL = 0.005  # a named point is seen when its distance is within this share of the drawn depth (plus 0.3 m)
MIN_EDGE_PX = 40
MIN_ELEMENT_M = 6.0  # creases only from elements at least this long (large_only)
SKY_MARGIN_PX = 0.25  # sky mode: a runner-up within this many pixels (at the search width) is as good
SAMPLES = 64
ELITE = 8


# --- the photo's edges --------------------------------------------------------------------------------------------

@dataclass
class PhotoEdges:
    mask: np.ndarray  # (H, W) bool
    dist: np.ndarray  # (H, W) float: pixels to the nearest edge
    theta: np.ndarray  # (H, W) float: the nearest edge's normal angle (radians, mod pi)


def photo_edges(img: np.ndarray, *, blur: float = 1.2) -> PhotoEdges:
    """Canny edges of the photo's lightness (thresholds from its own gradient), each with its normal's angle."""
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    lum = cv2.GaussianBlur(lum, (0, 0), blur)
    gx, gy = cv2.Sobel(lum, cv2.CV_32F, 1, 0), cv2.Sobel(lum, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    hi = float(np.percentile(mag, 90))
    edges = cv2.Canny(np.clip(lum, 0, 255).astype(np.uint8), 0.4 * hi / 4, hi / 4, L2gradient=True) > 0
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    dist, idx = ndimage.distance_transform_edt(~edges, return_indices=True)
    return PhotoEdges(edges, dist.astype(np.float32), ang[idx[0], idx[1]].astype(np.float32))


def sky_mask(img: np.ndarray, *, blue_share: float = 0.5, max_grad: float = 12.0,
             min_share: float = 0.002) -> np.ndarray:
    """The photo's clear sky: as blue as half the top rows' blue (Lab b) and without texture, in regions that touch
    the top or a side of the frame. A sky that grows paler towards the horizon stays sky; a white or grey building
    does not."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    top = max(4, img.shape[0] // 50)
    ref_b = float(np.median(lab[:top, :, 2])) - 128.0
    if ref_b > -8:
        raise ValueError(f"the top rows are not a blue sky (Lab b {ref_b:.0f}); sky mode needs one")
    grad = cv2.morphologyEx(lab[..., 0], cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    m = ((lab[..., 2] - 128.0 < blue_share * ref_b) & (grad < max_grad)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, cc = cv2.connectedComponents(m)
    border = np.unique(np.r_[cc[0], cc[:, 0], cc[:, -1]])
    keep = [k for k in border if k and (cc == k).sum() > min_share * m.size]
    sky = np.isin(cc, keep)
    # the texture test keeps a 2 px band off the outline; give it back to the sky
    grow = cv2.dilate(sky.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return sky | (grow & (lab[..., 2] - 128.0 < blue_share * ref_b))


def sky_cost(drawn: np.ndarray, sky: np.ndarray, care: np.ndarray | None = None) -> float:
    """Where the model's drawing and the photo's sky disagree, over the length of the photo's sky outline: about
    the outline's mean offset in pixels. ``care`` limits both to a region."""
    wrong = drawn == sky
    edge = sky & ~cv2.erode(sky.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE).astype(bool)
    if care is not None:
        wrong, edge = wrong & care, edge & care
    return float(wrong.sum()) / max(1.0, float(edge.sum()))


# --- the model's edges -------------------------------------------------------------------------------------------

@dataclass
class Creases:
    """Points along the model's creases (where two faces meet at more than ``CREASE_DEG``, and open edges), each
    with its edge's direction: the lines a photo shows of a model with flat faces."""
    points: np.ndarray  # (N, 3)
    dirs: np.ndarray  # (N, 3) unit


def large_only(V: np.ndarray, T: np.ndarray, owner: np.ndarray, min_size_m: float) -> np.ndarray:
    """The triangles of elements at least ``min_size_m`` across (their box's longest side). A facade's thousands of
    spandrels, sashes and ribs fill a far photo with edges that no photo resolves; the masses, setbacks and piers
    that remain are what a camera is found from."""
    V, T, owner = np.asarray(V, float), np.asarray(T), np.asarray(owner)
    n = int(owner.max()) + 1
    lo = np.full((n, 3), np.inf)
    hi = np.full((n, 3), -np.inf)
    for k in range(3):
        np.minimum.at(lo, owner, V[T[:, k]])
        np.maximum.at(hi, owner, V[T[:, k]])
    big = (hi - lo).max(axis=1) >= min_size_m
    return T[big[owner]]


def creases(V: np.ndarray, T: np.ndarray, *, step_m: float = 0.5, crease_deg: float = CREASE_DEG) -> Creases:
    """The model's crease edges from its triangles (vertices welded at 1 mm), sampled every ``step_m``."""
    V = np.asarray(V, float)
    key, inv = np.unique(np.round(V * 1000).astype(np.int64), axis=0, return_inverse=True)
    W = key / 1000.0
    T = inv.ravel()[np.asarray(T)]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    n = np.cross(W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]])
    area = np.linalg.norm(n, axis=1)
    T, n = T[area > 1e-9], n[area > 1e-9] / area[area > 1e-9, None]
    if not len(T):
        return Creases(np.zeros((0, 3)), np.zeros((0, 3)))
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    f = np.tile(np.arange(len(T)), 3)
    e = np.sort(e, axis=1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, f = e[order], f[order]
    start = np.r_[True, np.any(e[1:] != e[:-1], axis=1)]
    gid = np.cumsum(start) - 1
    count = np.bincount(gid)
    first = np.flatnonzero(start)
    keep = count != 2
    two = np.flatnonzero(count == 2)
    cosang = np.abs(np.sum(n[f[first[two]]] * n[f[first[two] + 1]], axis=1))
    keep[two] = cosang < math.cos(math.radians(crease_deg))
    edges = e[first[keep]]
    if not len(edges):
        return Creases(np.zeros((0, 3)), np.zeros((0, 3)))
    p, q = W[edges[:, 0]], W[edges[:, 1]]
    length = np.linalg.norm(q - p, axis=1)
    k = np.maximum(1, np.ceil(length / step_m)).astype(int)
    i = np.repeat(np.arange(len(edges)), k)
    t = (np.concatenate([np.arange(m) for m in k]) + 0.5) / np.repeat(k, k)
    d = (q - p) / np.maximum(length, 1e-12)[:, None]
    return Creases(p[i] + t[:, None] * (q[i] - p[i]), d[i])


def project(cr: Creases, R: np.ndarray, c: np.ndarray, f: float, pp: Sequence[float], size: tuple[int, int],
            only: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(pixel rows and columns, the edge's normal angle, which samples) for the samples in front and in the frame."""
    P, D = (cr.points, cr.dirs) if only is None else (cr.points[only], cr.dirs[only])
    q = (P - c) @ R
    dq = D @ R
    front = q[:, 2] > 1.0
    z = q[front, 2]
    u = f * q[front, 0] / z + pp[0]
    v = f * q[front, 1] / z + pp[1]
    # the image direction of the edge: the derivative of the projection along the 3D direction
    du = f * (dq[front, 0] * z - q[front, 0] * dq[front, 2]) / z ** 2
    dv = f * (dq[front, 1] * z - q[front, 1] * dq[front, 2]) / z ** 2
    w, h = size
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    which = np.flatnonzero(front)[inside] if only is None else np.asarray(only)[np.flatnonzero(front)[inside]]
    theta = np.mod(np.arctan2(dv[inside], du[inside]) + np.pi / 2, np.pi)
    return np.stack([v[inside].astype(int), u[inside].astype(int)], 1), theta, which


def seen(cr: Creases, R: np.ndarray, c: np.ndarray, f: float, pp: Sequence[float], size: tuple[int, int],
         frame: Frame) -> np.ndarray:
    """Indices of the samples the drawn model shows: their distance within ``SEEN_TOL`` of the drawn depth near
    their pixel (a crease lies on the boundary of what is drawn, so the nearest of a 3 by 3 window counts)."""
    rc, _, which = project(cr, R, c, f, pp, size)
    if not len(which):
        return which
    dist = np.linalg.norm(cr.points[which] - c, axis=1)
    h, w = frame.depth.shape
    best = np.full(len(which), np.inf)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            ii, jj = np.clip(rc[:, 0] + di, 0, h - 1), np.clip(rc[:, 1] + dj, 0, w - 1)
            best = np.minimum(best, np.abs(frame.depth[ii, jj] - dist))
    return which[best < SEEN_TOL * dist + 0.3]


def cost(rc: np.ndarray, theta: np.ndarray, photo: PhotoEdges, *, tau_px: float, beta: float,
         gamma: float = 0.0, care: np.ndarray | None = None) -> float:
    """Model to photo: the mean over the model's edge pixels (each pixel once) of the capped distance to the photo's
    nearest edge and the difference in direction. With ``gamma``, plus photo to model: the mean over the photo's
    edge pixels of the capped distance to the model's nearest edge, times ``gamma``. The first alone rewards a model
    shrunk into the photo's busiest edges; the second refuses it, as the photo's other edges are then unexplained.
    ``care`` (a mask) limits the second to the photo's edges there: the building's own region, so a model grown over
    a busy city does not explain the city's edges."""
    if not len(rc):
        return 1.0 + beta + gamma
    w = photo.dist.shape[1]
    _, first = np.unique(rc[:, 0] * w + rc[:, 1], return_index=True)
    if len(first) < MIN_EDGE_PX:
        return 1.0 + beta + gamma
    rc, theta = rc[first], theta[first]
    d = photo.dist[rc[:, 0], rc[:, 1]]
    near = d < tau_px
    c = np.full(len(d), 1.0 + beta, np.float32)
    turn = 1.0 - np.abs(np.cos(theta[near] - photo.theta[rc[near, 0], rc[near, 1]]))
    c[near] = d[near] / tau_px + beta * turn
    out = float(c.mean())
    if gamma > 0:
        m = np.ones(photo.dist.shape, bool)
        m[rc[:, 0], rc[:, 1]] = False
        back = ndimage.distance_transform_edt(m)[photo.mask if care is None else photo.mask & care]
        # no photo edge in the region: nothing there for the model to explain, so the term costs its most
        out += gamma * (float(np.minimum(back, tau_px).mean() / tau_px) if back.size else 1.0)
    return out


# --- cameras as orbits --------------------------------------------------------------------------------------------

@dataclass
class Lens:
    focal_px: float
    principal_px: tuple[float, float]
    size: tuple[int, int]  # (w, h)

    def scaled(self, s: float) -> Lens:
        w, h = self.size
        return Lens(self.focal_px * s, (self.principal_px[0] * s, self.principal_px[1] * s),
                    (max(8, round(w * s)), max(8, round(h * s))))


def pose(target: Sequence[float], x: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """(R_project_cam, centre) of an orbit vector (PARAMS order). R's columns: right, down, forward."""
    az, el, dlog, pan, tilt, roll = (float(v) for v in x[:6])
    a, e = math.radians(az), math.radians(el)
    c = np.asarray(target, float) + math.exp(dlog) * np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e),
                                                               math.sin(e)])
    fwd = np.asarray(target, float) - c
    fwd /= np.linalg.norm(fwd)
    yaw, pitch = math.atan2(fwd[0], fwd[1]) + math.radians(pan), math.asin(fwd[2]) + math.radians(tilt)
    pitch = max(-math.radians(89.5), min(math.radians(89.5), pitch))
    fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r = math.radians(roll)
    right, down = math.cos(r) * right + math.sin(r) * down, -math.sin(r) * right + math.cos(r) * down
    return np.stack([right, down, fwd], 1), c


def orbit_of(target: Sequence[float], R: np.ndarray, c: np.ndarray, focal_scale: float = 1.0) -> list[float]:
    """The orbit vector (PARAMS order) of a known camera: ``pose(target, orbit_of(target, R, c))`` gives it back."""
    R, c = np.asarray(R, float), np.asarray(c, float)
    v = c - np.asarray(target, float)
    dist = float(np.linalg.norm(v))
    az, el = math.degrees(math.atan2(v[0], v[1])), math.degrees(math.asin(v[2] / dist))
    fwd = R[:, 2]
    pan = math.degrees(math.atan2(fwd[0], fwd[1]) - math.atan2(-v[0], -v[1]))
    tilt = math.degrees(math.asin(np.clip(fwd[2], -1, 1)) - math.asin(-v[2] / dist))
    right0 = np.cross(fwd, [0.0, 0.0, 1.0])
    right0 /= np.linalg.norm(right0)
    down0 = np.cross(fwd, right0)
    roll = math.degrees(math.atan2(float(R[:, 0] @ down0), float(R[:, 0] @ right0)))
    return [az, el, math.log(dist), (pan + 180) % 360 - 180, tilt, roll, math.log(focal_scale)]


def camera(R: np.ndarray, c: np.ndarray, lens: Lens, focal_scale: float = 1.0) -> PerspectiveCamera:
    w, h = lens.size
    f = lens.focal_px * focal_scale
    return PerspectiveCamera(tuple(map(float, c)), tuple(map(float, R[:, 2])), tuple(map(float, -R[:, 1])),
                             math.degrees(2 * math.atan(h / 2.0 / f)), w, h,
                             (float(lens.principal_px[0]), float(lens.principal_px[1])))


# --- the search ---------------------------------------------------------------------------------------------------

@dataclass
class Search:
    target: list[float]
    lens: Lens
    starts: list[list[float]]
    spread: list[float]
    z_range: tuple[float, float] | None = None
    generations: int = 12
    width: int = 400
    tau_px: float = 8.0
    beta: float = 0.5
    gamma: float = 0.5
    seed: int = 0
    mode: str = "creases"
    care_top: float = 1.0
    box_px: tuple[float, float, float, float] | None = None  # full-size x0, y0, x1, y1: the building's region
    notes: dict = field(default_factory=dict)


def _vector(d: dict) -> list[float]:
    return [float(d.get("azimuthDeg", 0)), float(d.get("elevationDeg", 0)), math.log(float(d.get("distanceM", 100))),
            float(d.get("panDeg", 0)), float(d.get("tiltDeg", 0)), float(d.get("rollDeg", 0)),
            math.log(float(d.get("focalScale", 1)))]


def read_search(path: Path, cameras: Path | None = None, photo_id: str | None = None) -> Search:
    s = json.loads(Path(path).read_text(encoding="utf-8"))
    if cameras is not None and photo_id is not None:
        from tools.factorgraph import cameras as CAM
        doc = CAM.load(cameras)
        K = CAM.intrinsics(doc, photo_id)
        if K is None:
            raise ValueError(f"{photo_id}: no lens in {cameras}; give focalPx in the search file")
        size = doc["photos"][photo_id]["image"]["size"]
        lens = Lens(float(K[0][0]), (float(K[0][2]), float(K[1][2])), (int(size[0]), int(size[1])))
    else:
        w, h = s["imageSize"]
        pp = s.get("principalPx", [w / 2, h / 2])
        lens = Lens(float(s["focalPx"]), (float(pp[0]), float(pp[1])), (int(w), int(h)))
    sp = s.get("spread", {})
    spread = [float(sp.get(k, v)) for k, v in zip(PARAMS, (20, 10, 0.3, 5, 5, 3, 0.0))]
    return Search(target=[float(v) for v in s["target"]], lens=lens, starts=[_vector(d) for d in s["starts"]],
                  spread=spread, z_range=tuple(s["zRangeM"]) if "zRangeM" in s else None,
                  generations=int(s.get("generations", 12)), width=int(s.get("width", 400)),
                  tau_px=float(s.get("tauPx", 8)), beta=float(s.get("beta", 0.5)), gamma=float(s.get("gamma", 0.5)), seed=int(s.get("seed", 0)),
                  mode=str(s.get("mode", "creases")), care_top=float(s.get("careTopShare", 1.0)),
                  box_px=tuple(float(v) for v in s["boxPx"]) if "boxPx" in s else None)


def box_mask(search: Search, lens: Lens) -> np.ndarray | None:
    """The search's ``boxPx`` (given at the photo's full size) as a mask at ``lens``' size, or None."""
    if search.box_px is None:
        return None
    s = lens.size[0] / search.lens.size[0]
    x0, y0, x1, y1 = (round(v * s) for v in search.box_px)
    m = np.zeros((lens.size[1], lens.size[0]), bool)
    m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return m


def _score(cr: Creases, vis: np.ndarray, xs: np.ndarray, search: Search, lens: Lens, photo: PhotoEdges,
           care: np.ndarray | None = None) -> np.ndarray:
    out = np.full(len(xs), np.inf)
    for i, x in enumerate(xs):
        R, c = pose(search.target, x)
        if search.z_range is not None and not search.z_range[0] <= c[2] <= search.z_range[1]:
            continue
        rc, th, _ = project(cr, R, c, lens.focal_px * math.exp(x[6]), lens.principal_px, lens.size, only=vis)
        out[i] = cost(rc, th, photo, tau_px=search.tau_px, beta=search.beta, gamma=search.gamma, care=care)
    return out


def visible_at(seeing, cr: Creases, x: Sequence[float], search: Search, lens: Lens) -> tuple[np.ndarray, Frame]:
    """The crease samples the model shows through this camera: Datum draws it once (``sense``), we test depth."""
    R, c = pose(search.target, x)
    fs = math.exp(x[6])
    fr = S.look(seeing, camera(R, c, lens, fs), label="edgematch")
    return seen(cr, R, c, lens.focal_px * fs, lens.principal_px, lens.size, fr), fr


def run_search(seeing, cr: Creases, photo_img: np.ndarray, search: Search, *, refresh_every: int = 4) -> dict:
    """Cross-entropy from every start; every start's best, the best first. What the model shows is drawn by Datum
    at the start and again at the best so far every ``refresh_every`` generations; between, the creases are
    projected."""
    s = search.width / search.lens.size[0]
    lens = search.lens.scaled(s)
    small = cv2.resize(photo_img, lens.size, interpolation=cv2.INTER_AREA)
    photo = photo_edges(small)
    care = box_mask(search, lens)
    rng = np.random.default_rng(search.seed)
    sig0 = np.asarray(search.spread, float)
    free = sig0 > 0
    results = []
    for k, start in enumerate(search.starts):
        mu, sig = np.asarray(start, float), sig0.copy()
        best_x, best_c, history = mu.copy(), math.inf, []
        vis, _ = visible_at(seeing, cr, mu, search, lens)
        for g in range(search.generations):
            if g and g % refresh_every == 0:
                vis, _ = visible_at(seeing, cr, best_x, search, lens)
                best_c = float(_score(cr, vis, best_x[None], search, lens, photo, care)[0])
            xs = mu + rng.standard_normal((SAMPLES, len(mu))) * sig
            xs[0] = best_x if math.isfinite(best_c) else mu
            cs = _score(cr, vis, xs, search, lens, photo, care)
            order = np.argsort(cs)
            if cs[order[0]] < best_c:
                best_c, best_x = float(cs[order[0]]), xs[order[0]].copy()
            elite = xs[order[:ELITE]][np.isfinite(cs[order[:ELITE]])]
            if len(elite) >= 2:
                mu = elite.mean(0)
                sig = np.where(free, np.maximum(elite.std(0), 0.02 * sig0), 0.0)
            history.append(round(best_c, 4))
        vis, _ = visible_at(seeing, cr, best_x, search, lens)
        best_c = float(_score(cr, vis, best_x[None], search, lens, photo, care)[0])
        logger.info("[edgematch] start %d: cost %.4f", k, best_c)
        results.append({"start": k, "cost": best_c, "x": best_x.tolist(), "history": history})
    results.sort(key=lambda r: r["cost"])
    return {"results": results, "searchSize": list(lens.size), "photoEdgeShare": float(photo.mask.mean())}


def run_sky_search(seeing, photo_img: np.ndarray, search: Search) -> dict:
    """Cross-entropy as ``run_search``, each candidate drawn by Datum and scored by ``sky_cost``."""
    s = search.width / search.lens.size[0]
    lens = search.lens.scaled(s)
    small = cv2.resize(photo_img, lens.size, interpolation=cv2.INTER_AREA)
    sky = sky_mask(small)
    care = None
    if search.care_top < 1.0:
        care = np.zeros(sky.shape, bool)
        care[: round(search.care_top * sky.shape[0])] = True
    rng = np.random.default_rng(search.seed)
    sig0 = np.asarray(search.spread, float)
    free = sig0 > 0

    def score(xs: np.ndarray) -> np.ndarray:
        out = np.full(len(xs), np.inf)
        ok, cams = [], []
        for i, x in enumerate(xs):
            R, c = pose(search.target, x)
            if search.z_range is not None and not search.z_range[0] <= c[2] <= search.z_range[1]:
                continue
            ok.append(i)
            cams.append(camera(R, c, lens, math.exp(x[6])))
        for i, fr in zip(ok, S.look_many(seeing, cams, label="edgematch-sky")):
            out[i] = sky_cost(fr.hit, sky, care)
        return out

    results = []
    for k, start in enumerate(search.starts):
        mu, sig = np.asarray(start, float), sig0.copy()
        best_x, best_c, history = mu.copy(), math.inf, []
        for _ in range(search.generations):
            xs = mu + rng.standard_normal((SAMPLES, len(mu))) * sig
            xs[0] = best_x if math.isfinite(best_c) else mu
            cs = score(xs)
            order = np.argsort(cs)
            if cs[order[0]] < best_c:
                best_c, best_x = float(cs[order[0]]), xs[order[0]].copy()
            elite = xs[order[:ELITE]][np.isfinite(cs[order[:ELITE]])]
            if len(elite) >= 2:
                mu = elite.mean(0)
                sig = np.where(free, np.maximum(elite.std(0), 0.02 * sig0), 0.0)
            history.append(round(best_c, 3))
        logger.info("[edgematch] sky start %d: cost %.3f px", k, best_c)
        results.append({"start": k, "cost": best_c, "x": best_x.tolist(), "history": history})
    results.sort(key=lambda r: r["cost"])
    return {"results": results, "searchSize": list(lens.size), "skyShare": float(sky.mean())}


def _apart(a: Sequence[float], b: Sequence[float]) -> bool:
    return abs((a[0] - b[0] + 180) % 360 - 180) > 15 or abs(a[1] - b[1]) > 10 or abs(a[2] - b[2]) > 0.3


def verdict(results: list[dict], margin: float = 0.03) -> dict:
    """How clearly the best start won: the runner-up that ended elsewhere, and whether it came close: within
    ``margin`` in the search's own cost (0.03 for crease costs, which run 0 to 1 + beta + gamma; ``SKY_MARGIN_PX``
    for sky costs, pixels at the search width)."""
    best = results[0]
    other = next((r for r in results[1:] if _apart(r["x"], best["x"])), None)
    if other is None:
        return {"ambiguous": False, "runnerUp": None}
    return {"ambiguous": other["cost"] - best["cost"] < margin, "runnerUp": {"start": other["start"],
                                                                           "cost": other["cost"]}}


# --- the naming picture -------------------------------------------------------------------------------------------

def name_points(points: dict[str, Sequence[float]], R: np.ndarray, c: np.ndarray, lens: Lens, focal_scale: float,
                frame: Frame) -> dict:
    """Each named point's pixel, and whether the drawn model shows it (its distance against the drawn depth)."""
    f = lens.focal_px * focal_scale
    out = {}
    w, h = lens.size
    for name, p in points.items():
        q = R.T @ (np.asarray(p, float) - c)
        if q[2] <= 0:
            out[name] = {"px": None, "seen": False, "why": "behind the camera"}
            continue
        u, v = f * q[0] / q[2] + lens.principal_px[0], f * q[1] / q[2] + lens.principal_px[1]
        row = {"px": [round(u, 1), round(v, 1)], "distanceM": round(float(np.linalg.norm(q)), 2)}
        if not (0 <= u < w and 0 <= v < h):
            out[name] = {**row, "seen": False, "why": "outside the picture"}
            continue
        i, j = int(v), int(u)
        win = frame.depth[max(0, i - 2):i + 3, max(0, j - 2):j + 3]
        dist = float(np.linalg.norm(q))
        near = np.abs(win[np.isfinite(win)] - dist)
        seen = bool(near.size and near.min() < SEEN_TOL * dist + 0.3)
        out[name] = {**row, "seen": seen, **({} if seen else {"why": "the model hides it"})}
    return out


def naming_picture(img: np.ndarray, rc: np.ndarray, named: dict) -> np.ndarray:
    out = (img.astype(np.float32) * 0.55).astype(np.uint8)
    out[rc[:, 0], rc[:, 1]] = (0, 140, 255)
    for name, r in named.items():
        if r.get("px") is None or not r["seen"]:
            continue
        u, v = round(r["px"][0]), round(r["px"][1])
        cv2.circle(out, (u, v), 5, (60, 255, 60), 1)
        cv2.putText(out, name, (u + 7, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, name, (u + 7, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 255, 60), 1, cv2.LINE_AA)
    return out


def load_mesh(ifc: str | Path, cache_dir: str | Path | None = None,
              min_size_m: float = MIN_ELEMENT_M) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of the model's large elements (``large_only``), in the IFC's world frame: the ray caster's
    tessellation, cached by the IFC's bytes."""
    from .scene import Scene
    sc = Scene.from_ifc(ifc, cache_dir=cache_dir)
    V = np.asarray(sc.vertices, float)
    return V, large_only(V, sc.triangles, sc.tri_element, min_size_m)


def run(ifc: str | Path, photo: str | Path, search_file: str | Path, out: str | Path, *,
        points: str | Path | None = None, cameras: str | Path | None = None, photo_id: str | None = None,
        mesh: tuple[np.ndarray, np.ndarray] | None = None, backend: str = "datum") -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(str(photo))
    if img is None:
        raise FileNotFoundError(photo)
    search = read_search(Path(search_file), Path(cameras) if cameras else None, photo_id)
    if (img.shape[1], img.shape[0]) != search.lens.size:
        raise ValueError(f"the photo is {img.shape[1]}x{img.shape[0]} but its lens is for {search.lens.size}")
    named_in = json.loads(Path(points).read_text(encoding="utf-8")) if points else {}
    cr = creases(*(mesh if mesh is not None else load_mesh(ifc, out / ".cache")))
    sky = search.mode == "sky"
    if not sky and not len(cr.points):
        raise ValueError("the model has no creases from elements of at least "
                         f"{MIN_ELEMENT_M:g} m: crease mode cannot run (sky mode can)")
    seeing = S.open_sensor(ifc, backend=backend)
    try:
        found = run_sky_search(seeing, img, search) if sky else run_search(seeing, cr, img, search)
        results = [r for r in found["results"] if math.isfinite(r["cost"])]
        if not results:
            raise ValueError("no camera of the search could be scored (every start outside zRangeM, or the model "
                             "out of the picture)")
        best = results[0]
        vis, fr = visible_at(seeing, cr, best["x"], search, search.lens)
    finally:
        seeing.close()
    R, c = pose(search.target, best["x"])
    fs = math.exp(best["x"][6])
    f = search.lens.focal_px * fs
    rc, th, _ = project(cr, R, c, f, search.lens.principal_px, search.lens.size, only=vis)
    named = name_points(named_in, R, c, search.lens, fs, fr)
    if not cv2.imwrite(str(out / "edgematch.png"), naming_picture(img, rc, named)):
        raise OSError(f"could not write {out / 'edgematch.png'}")
    scale = search.lens.size[0] / search.width
    if sky:
        care = None
        if search.care_top < 1.0:
            care = np.zeros(fr.hit.shape, bool)
            care[: round(search.care_top * fr.hit.shape[0])] = True
        full = sky_cost(fr.hit, sky_mask(img), care)
    else:
        full = cost(rc, th, photo_edges(img), tau_px=search.tau_px * scale, beta=search.beta, gamma=search.gamma,
                    care=box_mask(search, search.lens))
    rec = {
        "about": "a naming aid: not evidence. Place what you see in trace.json; this pose never enters the graph.",
        "photo": str(photo), "ifc": str(ifc), "mode": search.mode, "creaseSamples": len(cr.points),
        "best": {"cost": best["cost"], "costFullSize": full,
                 "orbit": dict(zip(PARAMS, best["x"])), "R": R.tolist(), "c": c.tolist(), "focalPx": f,
                 "principalPx": list(search.lens.principal_px),
                 "camera": camera(R, c, search.lens, fs).to_contract()},
        **verdict(results, SKY_MARGIN_PX if sky else 0.03),
        "starts": found["results"], "searchSize": found["searchSize"], "named": named,
        "picture": "edgematch.png",
    }
    (out / "edgematch.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec
