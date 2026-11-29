"""Fitting a camera to a source: from control points first, then refined against the model.

Control points come first. On the v12 screenshot (Eiffel run, 2026-11-24) a silhouette-only search fell
into a wrong pose with the plinth turned; nine corners solved by PnP over the field of view (3 px), then
a silhouette refinement with roll free (94 % of model pixels within 2 px).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .camera import OrthoCamera, PerspectiveCamera, basis


@dataclass(frozen=True)
class Fit:
    camera: OrthoCamera | PerspectiveCamera
    residual_px: float  # mean distance between the control points and their projections
    per_point_px: tuple[float, ...]


def _residuals(cam, world, px) -> tuple[float, tuple[float, ...]]:
    d = np.linalg.norm(cam.project(world) - np.asarray(px, dtype=np.float64), axis=1)
    return float(np.mean(d)), tuple(float(x) for x in d)


def fit_ortho(world, px, direction, up, image_w: int, image_h: int,
              px_per_m: float | None = None, k: float | None = None) -> Fit:
    """Least squares for ``px = ax + k*s*u`` and ``py = c - s*v``: the two axes are independent.

    Two points are enough. Pass `px_per_m` and `k` to pin them, as for plates of one printed scale or
    sub-figures of one plate, which must share them: fitted alone, a model error leaks into the camera.
    """
    world = np.asarray(world, dtype=np.float64)
    px = np.asarray(px, dtype=np.float64)
    if len(world) < 2 or len(world) != len(px):
        raise ValueError("an ortho fit needs at least two control points, world and pixel paired")
    right, up_v, _ = basis(direction, up)
    u, v = world @ right, world @ up_v
    if px_per_m is None:
        a = np.stack([-v, np.ones_like(v)], axis=1)  # py = -s*v + c
        (s, c), *_ = np.linalg.lstsq(a, px[:, 1], rcond=None)
    else:
        s = px_per_m
        c = float(np.mean(px[:, 1] + s * v))
    if k is None:
        a = np.stack([u, np.ones_like(u)], axis=1)  # px = (k*s)*u + ax
        (ks, ax), *_ = np.linalg.lstsq(a, px[:, 0], rcond=None)
        k_fit = ks / s
    else:
        k_fit = k
        ax = float(np.mean(px[:, 0] - k * s * u))
    if s <= 0 or k_fit <= 0:
        raise ValueError(f"fit gave a mirrored or empty scale (s={s:.4g}, k={k_fit:.4g}): check the point pairs")
    cam = OrthoCamera(tuple(direction), tuple(up), float(s), float(k_fit), float(ax), float(c), image_w, image_h)
    return Fit(cam, *_residuals(cam, world, px))


def fit_perspective(world, px, image_w: int, image_h: int,
                    fov_range: tuple[float, float, float] = (10.0, 100.0, 0.5)) -> Fit:
    """PnP (OpenCV SQPnP) at each vertical field of view in `fov_range`; the best one wins.

    Four points at least; spread them in depth where you can (points on one plane pin the focal length
    poorly). Roll comes out of the solve; refine afterwards with `refine` if the image says it is level.
    """
    import cv2  # optional dependency: tools/survey/requirements.txt

    world = np.asarray(world, dtype=np.float64)
    px = np.asarray(px, dtype=np.float64)
    if len(world) < 4 or len(world) != len(px):
        raise ValueError("a perspective fit needs at least four control points, world and pixel paired")
    best: tuple[float, PerspectiveCamera] | None = None
    for fov in np.arange(*fov_range):
        f = (image_h / 2.0) / np.tan(np.radians(fov) / 2.0)
        kmat = np.array([[f, 0, image_w / 2.0], [0, f, image_h / 2.0], [0, 0, 1]])
        ok, r, t = cv2.solvePnP(world, px, kmat, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        rot, _ = cv2.Rodrigues(r)
        eye = (-rot.T @ t).ravel()
        fwd = rot.T @ np.array([0.0, 0.0, 1.0])
        up = -(rot.T @ np.array([0.0, 1.0, 0.0]))
        cam = PerspectiveCamera(tuple(eye.tolist()), tuple(fwd.tolist()), tuple(up.tolist()), float(fov), image_w, image_h)
        err, _ = _residuals(cam, world, px)
        if np.isfinite(err) and (best is None or err < best[0]):
            best = (err, cam)
    if best is None:
        raise ValueError("no field of view gave a pose: check the point pairs")
    return Fit(best[1], *_residuals(best[1], world, px))


def refine(params: Sequence[float], cost: Callable[[list[float]], float], steps: Sequence[float],
           rounds: int = 6, shrink: float = 0.6) -> tuple[list[float], float]:
    """Coordinate descent: nudge each parameter by +-step, keep any improvement, shrink the steps.

    Parametrise about the points' centre (not the image origin): a scale step about a far origin moves
    every point a long way, so the scale never improves (the Eiffel run's registration did exactly that).
    """
    p = list(map(float, params))
    best = cost(p)
    st = list(map(float, steps))
    for _ in range(rounds):
        for i, s in enumerate(st):
            for d in (s, -s):
                q = list(p)
                q[i] += d
                c = cost(q)
                if c < best:
                    p, best = q, c
        st = [x * shrink for x in st]
    return p, best


def chamfer(mask_ref: np.ndarray, mask_model: np.ndarray, tau_px: float) -> float:
    """Symmetric truncated chamfer between two boolean masks, divided by `tau_px` (0 = identical, 2 = apart).

    Model pixels far from the reference, plus reference pixels far from the model, each capped at `tau_px`
    so a missing part costs a fixed amount instead of dominating.
    """
    import cv2

    if not mask_model.any() or not mask_ref.any():
        return 2.0
    dt_ref = cv2.distanceTransform((~mask_ref).astype(np.uint8), cv2.DIST_L2, 3)
    dt_mod = cv2.distanceTransform((~mask_model).astype(np.uint8), cv2.DIST_L2, 3)
    return float(np.minimum(dt_ref[mask_model], tau_px).mean() + np.minimum(dt_mod[mask_ref], tau_px).mean()) / tau_px


def check_vertical_scale(
    world,
    px,
    min_dz_m: float = 5.0,
    jump_ratio: float = 1.18,
    camera: PerspectiveCamera | None = None,
) -> dict | None:
    """Sanity check on vertical `px/m` scaling across height bands for roughly upright towers/facades.

    Groups control points into Z tiers (`>= min_dz_m` apart) and compares consecutive upward spans.
    Without `camera`, assumes ground-up or near-level views where perspective scaling shrinks or stays
    flat with height. For elevated or downward-looking views (where upper spans are closer to the lens
    and naturally grow in `px/m`), pass `camera` so observed growth is normalized against the expected
    projection (`ratio / expectedRatio > jump_ratio`).
    """
    w = np.asarray(world, dtype=np.float64)
    p = np.asarray(px, dtype=np.float64)
    if len(w) < 3:
        return None
    order = np.argsort(w[:, 2])
    groups: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        if cur and float(w[idx, 2]) - float(w[cur[0], 2]) > 2.0:
            groups.append(cur)
            cur = [int(idx)]
        else:
            cur.append(int(idx))
    if cur:
        groups.append(cur)

    def _spans(y_vals: np.ndarray) -> list[tuple[float, float, float]]:
        tiers = [(float(np.mean(w[g, 2])), float(np.mean(y_vals[g]))) for g in groups]
        out: list[tuple[float, float, float]] = []
        for (z0, y0), (z1, y1) in zip(tiers, tiers[1:]):
            dz = z1 - z0
            if dz >= min_dz_m:
                out.append((z0, z1, abs(y0 - y1) / dz))
        return out

    spans = _spans(p[:, 1])
    exp_spans = _spans(camera.project(w)[:, 1]) if camera is not None else None
    for i in range(len(spans) - 1):
        z0, z1, s_lo = spans[i]
        z2, z3, s_hi = spans[i + 1]
        if s_lo <= 1e-6:
            continue
        raw_ratio = s_hi / s_lo
        exp_ratio = None
        effective = raw_ratio
        if exp_spans is not None and i + 1 < len(exp_spans) and exp_spans[i][2] > 1e-6:
            exp_ratio = exp_spans[i + 1][2] / exp_spans[i][2]
            if exp_ratio > 1e-6:
                effective = raw_ratio / exp_ratio
        if effective > jump_ratio:
            res: dict[str, object] = {
                "lowerSpanM": [round(z0, 2), round(z1, 2)],
                "upperSpanM": [round(z2, 2), round(z3, 2)],
                "lowerPxPerM": round(s_lo, 3),
                "upperPxPerM": round(s_hi, 3),
                "ratio": round(raw_ratio, 3),
            }
            if exp_ratio is not None:
                res["expectedRatio"] = round(exp_ratio, 3)
                res["normalizedRatio"] = round(effective, 3)
            return res
    return None


def _rotate_camera(cam: PerspectiveCamera, d_yaw_deg: float, d_pitch_deg: float, d_roll_deg: float,
                   d_fov_deg: float) -> PerspectiveCamera:
    import cv2

    fwd = np.asarray(cam.direction, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(cam.up, dtype=np.float64)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    basis_m = np.column_stack([right, up, fwd])
    r_yaw, _ = cv2.Rodrigues(up * np.radians(d_yaw_deg))
    r_pitch, _ = cv2.Rodrigues(right * np.radians(d_pitch_deg))
    r_roll, _ = cv2.Rodrigues(fwd * np.radians(d_roll_deg))
    rot_m = r_roll @ r_pitch @ r_yaw @ basis_m
    fov = float(np.clip(cam.fov_v_deg + d_fov_deg, 3.0, 140.0))
    return PerspectiveCamera(cam.position, tuple(rot_m[:, 2].tolist()), tuple(rot_m[:, 1].tolist()),
                             fov, cam.image_w, cam.image_h, cam.principal_point, cam.distortion)


def refine_perspective_silhouette(cam: PerspectiveCamera, target_outline: np.ndarray, scene, *,
                                  tau_px: float = 15.0, rounds: int = 4) -> PerspectiveCamera:
    """Coordinate-descent refinement of `(yaw, pitch, roll, fov)` using chamfer on closed silhouettes."""
    import cv2
    from .drone import Drone

    drone = Drone(scene)
    k3 = np.ones((3, 3), np.uint8)

    def score(params: Sequence[float]) -> float:
        cand = _rotate_camera(cam, params[0], params[1], params[2], params[3])
        hit = drone.render(cand).hit
        if not hit.any():
            return 2.0
        edge = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_GRADIENT, k3).astype(bool)
        return chamfer(target_outline, edge, tau_px)

    best_p, _ = refine([0.0, 0.0, 0.0, 0.0], score, steps=[1.0, 1.0, 1.0, 1.5], rounds=rounds, shrink=0.55)
    return _rotate_camera(cam, best_p[0], best_p[1], best_p[2], best_p[3])
