"""The first shape of a tube, from its traced outlines: the visual hull, and a centreline through it.

Every photo's traced body (``trace.body_mask``: each closed part's found outline, filled) is a cone of rays from
its camera. The body lies inside every cone, so the voxels whose projection falls inside the body in every photo
that sees them are the **visual hull**: the largest shape consistent with every outline. Seen from ten sides, a
tube's hull is already close to the tube (it is fat only where no photo looks along a concavity).

The hull is cut into the parts the agent named (``owners``: each voxel goes to the part whose traced outline
holds it in most photos), and the agent says in which order the parts follow each other along the body
(``order``: tail to head, the duck's judgement "this is one body"). Per part a centreline is found by slicing the
part perpendicular to its own course (a principal curve: slices along the main axis, then each voxel to its
nearest centre, three rounds), each slice's centre and radius from its width; a slice that stands on the ground
has its centre one radius under its top (the ground cuts the section). Between parts the line dips under the
ground (one radius down), as a body that goes in and out of the ground does. The result is a ``Tube`` with a
control point every ``control_every_m`` metres and a radius knot every ``radius_every_m`` metres, and each
owner's span of the length (``spans``), which the fit uses to match a traced stretch to its own part.

Contact stretches (``kind: contact``) are already on the ground: their found pixels lift to z = 0 through the
camera (``contacts``) and bound the hull's search box.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .trace import body_mask
from .tube import Tube


def lift_to_ground(K, R, C, px) -> np.ndarray:
    """Pixels' rays meeting the ground z = 0 (NaN where a ray does not go down)."""
    px = np.atleast_2d(np.asarray(px, float))
    U = (np.c_[px, np.ones(len(px))] @ np.linalg.inv(K).T) @ R
    t = -C[2] / np.where(U[:, 2] < -1e-9, U[:, 2], np.nan)
    return C + U * t[:, None]


#: a contact whose place on the ground is less sure than this (m, from its camera's stated sigmas) does not bound
#: the body: a ray from eye height meets the ground at a grazing angle, where a camera 0.3 deg off moves the point
#: tens of metres (the L6 finding: the fit "could not move" at 0.3 deg / 1.5 m because the box, and so the hull
#: and the seed, were hundreds of metres out)
CONTACT_ERR_M = 5.0
CONTACT_MIN = 10          # fewer survive: the surest tenth is kept instead (at least this many)


def contacts(cams: dict, snapped: list[dict], *, sigma_rot_deg: float = 0.2, sigma_pos_m: float = 1.0,
             max_err_m: float = CONTACT_ERR_M) -> np.ndarray:
    """Every contact stretch's found pixels, on the ground (N x 3), when their place is sure enough: a point at
    ground distance d from a camera h above the ground moves (d^2 sigma_rot + d sigma_pos) / h for the camera's
    stated rotation and position sigmas (the defaults are ``wriggle.Photo``'s). Points less sure than
    ``max_err_m`` are left out; when fewer than ``CONTACT_MIN`` remain, the surest tenth is kept instead."""
    out, err = [], []
    for sn in snapped:
        K, R, C = cams[sn["photo"]]
        px = [p["found"] for p in sn["points"] if p["kind"] == "contact"]
        if px:
            P = lift_to_ground(K, R, C, px)
            d = np.hypot(P[:, 0] - C[0], P[:, 1] - C[1])
            out.append(P)
            err.append((d * d * np.radians(sigma_rot_deg) + d * sigma_pos_m) / max(float(C[2]), 0.1))
    if not out:
        return np.zeros((0, 3))
    P, e = np.vstack(out), np.concatenate(err)
    ok = np.isfinite(P).all(1) & np.isfinite(e)
    P, e = P[ok], e[ok]
    sure = e <= max_err_m
    if sure.sum() < CONTACT_MIN:
        sure = e <= np.sort(e)[min(len(e) - 1, max(CONTACT_MIN, len(e) // 10) - 1)] if len(e) else sure
    return P[sure]


def box(contact_points: np.ndarray, margin_m: float = 25.0, height_m: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
    """The box the body stands in: the ground contacts' 2nd to 98th percentile (a contact pixel near the horizon
    lifts far away), plus ``margin_m`` round, from the ground up ``height_m``."""
    P = np.asarray(contact_points, float)
    if len(P) < 3:
        raise ValueError("too few contact points to bound the body: trace where it meets the ground, or give a box")
    lo, hi = np.percentile(P[:, :2], 2, axis=0), np.percentile(P[:, :2], 98, axis=0)
    return np.r_[lo - margin_m, 0.0], np.r_[hi + margin_m, height_m]


def _owner_masks(sn: dict) -> dict[str, np.ndarray]:
    out = {}
    for p in sn["parts"]:
        one = {"size": sn["size"], "parts": [p]}
        m = body_mask(one)
        out[p["owner"]] = out.get(p["owner"], 0) | m if p["owner"] in out else m
    return out


def carve(cams: dict, snapped: list[dict], box: tuple[np.ndarray, np.ndarray], voxel: float = 1.0,
          slack_px: int = 2, coarse: float = 4.0) -> dict:
    """The visual hull (see ``_carve``), first at ``coarse`` metres to find where the body is, then at ``voxel``
    metres inside that."""
    lo, hi = (np.asarray(b, float) for b in box)
    if coarse and coarse > 2 * voxel:
        rough = _carve(cams, snapped, (lo, hi), coarse, slack_px + 3)
        if len(rough["centres"]):
            lo = np.maximum(lo, rough["centres"].min(0) - coarse)
            hi = np.minimum(hi, rough["centres"].max(0) + coarse)
    return _carve(cams, snapped, (lo, hi), voxel, slack_px)


def _carve(cams: dict, snapped: list[dict], box: tuple[np.ndarray, np.ndarray], voxel: float = 1.0,
           slack_px: int = 2) -> dict:
    """The visual hull in ``box`` ((min xyz, max xyz)): ``{centres (N x 3), owner (N), grid, origin, voxel}``.
    A voxel is kept when every photo that sees it (in front, inside the picture) has it inside the body (masks
    grown by ``slack_px``), and at least two photos see it."""
    lo, hi = (np.asarray(b, float) for b in box)
    lo[2] = max(lo[2], 0.0)
    axes = [np.arange(lo[i] + voxel / 2, hi[i], voxel) for i in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    keep = np.ones(len(G), bool)
    seen = np.zeros(len(G), np.int32)
    votes: dict[str, np.ndarray] = {}
    kernel = np.ones((2 * slack_px + 1, 2 * slack_px + 1), np.uint8)
    import cv2
    for sn in snapped:
        K, R, C = cams[sn["photo"]]
        w, h = sn["size"]
        mask = cv2.dilate(body_mask(sn), kernel)
        x = (G - C) @ R.T
        z = x[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = x[:, 0] / z * K[0, 0] + K[0, 2]
            v = x[:, 1] / z * K[1, 1] + K[1, 2]
        ins = (z > 0) & (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        ui, vi = np.round(u[ins]).astype(int), np.round(v[ins]).astype(int)
        inside = np.zeros(len(G), bool)
        inside[ins] = mask[vi, ui] > 0
        keep &= ~ins | inside
        seen += ins
        for owner, m in _owner_masks(sn).items():
            om = np.zeros(len(G), bool)
            om[ins] = cv2.dilate(m, kernel)[vi, ui] > 0
            votes[owner] = votes.get(owner, np.zeros(len(G), np.int32)) + om
    keep &= seen >= 2
    names = sorted(votes)
    V = np.stack([votes[n][keep] for n in names], 1) if names else np.zeros((keep.sum(), 0))
    owner = np.array([names[i] for i in V.argmax(1)]) if names else np.array([""] * int(keep.sum()))
    owner[(V.max(1) if names else np.zeros(0)) == 0] = ""
    return {"centres": G[keep], "owner": owner, "voxel": voxel, "box": [lo.tolist(), hi.tolist()]}


def _even(line: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(2, int(round(s[-1] / step)) + 1)
    at = np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, line[:, k]) for k in range(3)], 1)


def _part_line(P: np.ndarray, voxel: float, slice_m: float = 2.0, rounds: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """A part's centreline (K x 3) and radius (K) from its voxels: a principal curve (start from the main axis'
    slice centroids; then each voxel to its nearest point of the curve, each point to its voxels' section centre;
    smoothed and evenly spaced every round). A section that stands on the ground has its centre one radius under
    its top (the ground cuts it)."""
    from scipy.ndimage import gaussian_filter1d
    m = P.mean(0)
    _, _, vt = np.linalg.svd(P - m, full_matrices=False)
    a = vt[0]
    t = (P - m) @ a
    nb = max(3, int(np.ceil((t.max() - t.min()) / slice_m)))
    edges = np.linspace(t.min(), t.max() + 1e-9, nb + 1)
    bins = np.clip(np.digitize(t, edges) - 1, 0, nb - 1)
    line = np.array([P[bins == b].mean(0) for b in range(nb) if (bins == b).sum() >= 3])
    line = _even(gaussian_filter1d(line, 1.5, axis=0, mode="nearest"), slice_m)
    radius = np.full(len(line), 2 * voxel)
    for _ in range(rounds):
        lab = np.argmin(np.linalg.norm(P[:, None, :] - line[None, :, :], axis=2), axis=1)
        T = np.gradient(line, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
        new, rad = [], []
        for k in range(len(line)):
            Q = P[lab == k]
            if len(Q) < 4:
                new.append(line[k])
                rad.append(np.nan)
                continue
            e1 = np.cross(T[k], [0.0, 0.0, 1.0])
            if np.linalg.norm(e1) < 0.2:
                e1 = np.cross(T[k], [1.0, 0.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(e1, T[k])
            if e2[2] < 0:
                e2 = -e2
            w1, w2 = Q @ e1, Q @ e2
            lo1, hi1 = np.percentile(w1, [3, 97])
            lo2, hi2 = np.percentile(w2, [3, 97])
            r = max((hi1 - lo1) / 2 + voxel / 2, voxel)
            on_ground = np.percentile(Q[:, 2], 3) < 1.5 * voxel
            c2 = hi2 + voxel / 2 - r if on_ground else (lo2 + hi2) / 2
            along = Q.mean(0) @ T[k]
            new.append(T[k] * along + e1 * (lo1 + hi1) / 2 + e2 * c2)
            rad.append(r)
        rad = np.asarray(rad)
        ok = np.isfinite(rad)
        line = gaussian_filter1d(np.asarray(new), 1.5, axis=0, mode="nearest")
        radius = np.interp(np.arange(len(rad)), np.nonzero(ok)[0], rad[ok]) if ok.any() else radius
        s_old = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        line2 = _even(line, slice_m)
        s_new = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line2, axis=0), axis=1))]
        radius = np.interp(s_new, s_old, gaussian_filter1d(radius, 1.0, mode="nearest"))
        line = line2
    return line, radius


def seed_tube(hull: dict, order: list[str], *, control_every_m: float = 12.0, radius_every_m: float = 20.0,
              caps=("round", "round")) -> tuple[Tube, dict]:
    """A tube through the hull's parts in ``order`` (tail to head), and each owner's span of its length
    (``{owner: [s0, s1]}``, metres from the start)."""
    lines, radii = [], []
    for name in order:
        P = hull["centres"][hull["owner"] == name]
        if len(P) < 10:
            raise ValueError(f"part {name!r} has {len(P)} hull voxels: trace it in more photos, or leave it out")
        c, r = _part_line(P, hull["voxel"])
        lines.append(c)
        radii.append(r)
    # each part's direction: its end nearest the next part's nearer end
    for i in range(len(lines)):
        if i + 1 < len(lines):
            nxt = lines[i + 1]
            d_keep = min(np.linalg.norm(lines[i][-1] - nxt[0]), np.linalg.norm(lines[i][-1] - nxt[-1]))
            d_flip = min(np.linalg.norm(lines[i][0] - nxt[0]), np.linalg.norm(lines[i][0] - nxt[-1]))
            if d_flip < d_keep:
                lines[i], radii[i] = lines[i][::-1], radii[i][::-1]
        else:
            prev = lines[i - 1] if i else None
            if prev is not None and np.linalg.norm(lines[i][-1] - prev[-1]) < np.linalg.norm(lines[i][0] - prev[-1]):
                lines[i], radii[i] = lines[i][::-1], radii[i][::-1]
    pts, rs, owner_of = [], [], []

    def dip(a: np.ndarray, ra: float, b: np.ndarray, rb: float):
        mid = (a + b) / 2
        mid[2] = -0.8 * (ra + rb) / 2
        return mid, (ra + rb) / 2

    for i, (c, r) in enumerate(zip(lines, radii)):
        if i == 0 and c[0, 2] < 1.5 * r[0]:                # the start goes on under the ground
            t = c[0] - c[min(2, len(c) - 1)]
            t = t / max(np.linalg.norm(t[:2]), 1e-9)
            p0 = c[0] + t * r[0] * 1.5
            p0[2] = -r[0]
            pts.append(p0[None])
            rs.append([r[0]])
            owner_of.append([order[0]])
        if i:
            m, rm = dip(pts[-1][-1], rs[-1][-1], c[0], r[0])
            pts.append(m[None])
            rs.append([rm])
            owner_of.append([""])
        pts.append(c)
        rs.append(list(r))
        owner_of.append([order[i]] * len(c))
        if i == len(lines) - 1 and c[-1, 2] < 1.5 * r[-1]:  # the end goes on under the ground
            t = c[-1] - c[max(-3, -len(c))]
            t = t / max(np.linalg.norm(t[:2]), 1e-9)
            p1 = c[-1] + t * r[-1] * 1.5
            p1[2] = -r[-1]
            pts.append(p1[None])
            rs.append([r[-1]])
            owner_of.append([order[-1]])
    line = np.vstack(pts)
    rad = np.concatenate([np.asarray(x, float) for x in rs])
    own = sum(owner_of, [])
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    L = s[-1]
    nc = max(4, int(round(L / control_every_m)) + 1)
    at = np.linspace(0, L, nc)
    ctrl = np.stack([np.interp(at, s, line[:, k]) for k in range(3)], 1)
    nr = max(3, int(round(L / radius_every_m)) + 1)
    rk = np.interp(np.linspace(0, L, nr), s, ndimage.uniform_filter1d(rad, 3))
    tube = Tube(ctrl, rk, caps)
    # each owner's span, mapped onto the new tube's arc length
    scale = tube.length() / max(L, 1e-9)
    spans = {}
    for name in order:
        ss = s[[i for i, o in enumerate(own) if o == name]]
        spans[name] = [round(float(ss.min() * scale), 2), round(float(ss.max() * scale), 2)]
    return tube, spans
