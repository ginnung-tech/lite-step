"""L5's subject: a giant worm, one smooth freeform tube (a spec with ``worm``).

Its centreline is a centripetal Catmull-Rom spline through ``controlPoints`` points drawn per seed: the tail
starts under the ground, the body rises in ``humps`` arches (between them it dips into the ground), and the head
lifts ``headHeight`` metres up. Its radius runs from ``radius.tail`` to ``radius.body`` and back to
``radius.head``, with a thicker band (``band``, as an earthworm's saddle). The head ends in a half sphere. The
skin is grey rings every ``ringEveryM`` metres with spots between them, wrapped once round the tube and along it.

The truth is the centreline and the radius along it (``truth``), and points on the skin for the projection check
(the head's tip and the top of each hump). The mesh is a binary glTF in Godot's world (``write_glb``), drawn by
Datum's ``stage.render`` ``meshes``.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def _catmull_rom(P: np.ndarray, per_seg: int = 200) -> np.ndarray:
    """A centripetal Catmull-Rom spline through every point of ``P`` (N x 3); the ends are continued straight."""
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        t = np.linspace(t1, t2, per_seg, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(P[-2][None, :])
    return np.vstack(out)


def _resample(curve: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """The curve at even arc length ``step`` (its last point kept; the last step 0.5 to 1.5 ``step``): (points,
    arc length of each)."""
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    want = np.arange(0.0, s[-1], step)
    want = np.append(want[want < s[-1] - step / 2], s[-1])     # no sliver of a step at the end
    return np.column_stack([np.interp(want, s, curve[:, k]) for k in range(3)]), want


def control_points(w: dict, seed: int) -> np.ndarray:
    """The spline's points for ``seed``: from the tail (under the ground) to the head (``headHeightM`` up), along a
    heading and a sideways meander drawn per seed, rising in ``humps`` arches with the body just under the ground
    between them. Each arch is ``sin^2`` (flat where it meets the next, so no kink), and no higher than its width
    allows: a tube bends no tighter than ``minBendRadii`` times its body radius (an arch of height A and width W
    bends at its crest with the radius W^2 / (2 pi^2 A))."""
    rng = np.random.default_rng([50_000, seed])
    n = int(w["controlPoints"])
    chord = float(w["lengthM"])
    heading = rng.uniform(0, 2 * np.pi)
    along = np.array([np.cos(heading), np.sin(heading)])
    side = np.array([-along[1], along[0]])
    amp = rng.uniform(*w["meanderM"])
    freq, phi = rng.uniform(0.6, 1.1), rng.uniform(0, 2 * np.pi)
    humps = int(rng.integers(w["humps"][0], w["humps"][1] + 1))
    heights = rng.uniform(*w["humpHeightM"], humps)
    r_body = float(w["radius"]["body"])
    bend = float(w.get("minBendRadii", 1.5)) * r_body
    dip = 1.1 * r_body                                   # between humps the body is just under the ground
    head_from = 0.75                                     # the last quarter of the chord rears the head up
    width = chord * head_from / humps
    rise = np.minimum(heights + dip, width ** 2 / (2 * np.pi ** 2 * bend))   # the crest no tighter than ``bend``
    head = float(w["headHeightM"])

    def z_of(t: float) -> float:
        if t < head_from:
            ph = t / head_from * humps
            k = min(int(ph), humps - 1)
            return -dip + rise[k] * np.sin(np.pi * (ph - k)) ** 2
        return -dip + (head + dip) * np.sin(np.pi / 2 * (t - head_from) / (1 - head_from)) ** 2

    t = np.linspace(0.0, 1.0, n)
    pts = []
    centre = np.asarray(w.get("centreXY", [0.0, 0.0]), dtype=float)
    for ti in t:
        x = (ti - 0.5) * chord
        y = amp * np.sin(2 * np.pi * freq * ti + phi)
        z = z_of(ti) if ti > 0 else -1.5 * float(w["radius"]["tail"]) - dip
        pts.append([*(centre + x * along + y * side), z])
    return np.array(pts)


def radius_at(w: dict, u: np.ndarray, rng_band: float) -> np.ndarray:
    """The radius at the arc fraction ``u`` (0: tail, 1: head): tail to body by 35%, body to head over the last
    20%, plus the band (a raised cosine of ``band.widthM``/length centred at ``rng_band``)."""
    r = w["radius"]
    u = np.asarray(u, dtype=float)
    base = np.where(u < 0.35, r["tail"] + (r["body"] - r["tail"]) * np.sin(np.pi / 2 * u / 0.35) ** 2,
                    np.where(u < 0.8, r["body"],
                             r["body"] + (r["head"] - r["body"]) * np.sin(np.pi / 2 * (u - 0.8) / 0.2) ** 2))
    b = w["band"]
    half = b["widthM"] / w["lengthM"] / 2
    d = np.clip(np.abs(u - rng_band) / half, 0, 1)
    return base + b["extraM"] * 0.5 * (1 + np.cos(np.pi * d))


def truth(w: dict, seed: int) -> dict:
    """The worm for ``seed``: its control points, its centreline every ``stepM`` and the radius there, its length,
    the band's place (arc fraction) and its head's tip."""
    P = control_points(w, seed)
    step = float(w.get("stepM", 0.5))
    band_at = float(np.random.default_rng([50_001, seed]).uniform(*w["band"]["at"]))
    line, s = _resample(_catmull_rom(P), step)
    # A tube folds through itself where its centreline bends tighter than its radius: smooth the line (its ends
    # held) until it bends no tighter than ``minBendRadii`` radii anywhere.
    from scipy.ndimage import gaussian_filter1d
    for _ in range(60):
        r = radius_at(w, s / s[-1], band_at)
        if (bend_radius(line, step) >= float(w.get("minBendRadii", 1.5)) * r).all():
            break
        sm = gaussian_filter1d(line, 4.0, axis=0, mode="nearest")
        sm[:3], sm[-3:] = line[:3], line[-3:]
        line, s = _resample(sm, step)
    else:
        raise RuntimeError(f"worm seed {seed}: its centreline still bends tighter than its radius")
    u = s / s[-1]
    r = radius_at(w, u, band_at)
    tangent = line[-1] - line[-2]
    tip = line[-1] + r[-1] * tangent / np.linalg.norm(tangent)
    return {"controlPoints": P, "centreline": line, "arcM": s, "radius": r, "lengthM": float(s[-1]),
            "bandAt": band_at, "headTip": tip}


def bend_radius(line: np.ndarray, step: float) -> np.ndarray:
    """The centreline's radius of curvature at each sample (metres; samples ``step`` apart)."""
    T = np.gradient(line, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    k = np.linalg.norm(np.gradient(T, axis=0), axis=1) / step
    return 1.0 / np.maximum(k, 1e-12)


def _frames(line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotation-minimising frames along the centreline (double reflection): tangent, normal, binormal."""
    T = np.gradient(line, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    up = np.array([0.0, 0.0, 1.0])
    n0 = np.cross(np.cross(T[0], up), T[0])
    if np.linalg.norm(n0) < 1e-6:
        n0 = np.cross(T[0], [1.0, 0.0, 0.0])
    N = np.zeros_like(line)
    N[0] = n0 / np.linalg.norm(n0)
    for i in range(len(line) - 1):
        v1 = line[i + 1] - line[i]
        c1 = v1 @ v1
        rL = N[i] - (2 / c1) * (v1 @ N[i]) * v1
        tL = T[i] - (2 / c1) * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        N[i + 1] = rL - (2 / c2) * (v2 @ rL) * v2 if c2 > 1e-18 else rL
        N[i + 1] /= np.linalg.norm(N[i + 1])
    return T, N, np.cross(T, N)


def surface(t: dict, around: int = 96, cap_rings: int = 16) -> dict:
    """The skin as a triangle mesh in the project frame: positions, outward normals, UVs (u round the tube, v along
    it, 0 at the tail and 1 at the head's tip) and indices; the head closed by a half sphere, the tail left open
    (it is under the ground)."""
    line, r, s = t["centreline"], t["radius"], t["arcM"]
    T, N, B = _frames(line)
    a = np.linspace(0, 2 * np.pi, around + 1)          # the seam repeated: u runs 0..1 without wrapping back
    ca, sa = np.cos(a), np.sin(a)
    total = s[-1] + r[-1] * np.pi / 2
    rings_p, rings_n, rings_v = [], [], []
    for i in range(len(line)):
        d = ca[:, None] * N[i] + sa[:, None] * B[i]
        rings_p.append(line[i] + r[i] * d)
        rings_n.append(d)
        rings_v.append(np.full(around + 1, s[i] / total))
    for j in range(1, cap_rings + 1):                    # the head's half sphere
        phi = np.pi / 2 * j / cap_rings
        d = np.cos(phi) * (ca[:, None] * N[-1] + sa[:, None] * B[-1]) + np.sin(phi) * T[-1]
        rings_p.append(line[-1] + r[-1] * d)
        rings_n.append(d)
        rings_v.append(np.full(around + 1, (s[-1] + r[-1] * phi) / total))
    P = np.concatenate(rings_p)
    Nn = np.concatenate(rings_n)
    UV = np.column_stack([np.tile(np.linspace(0, 1, around + 1), len(rings_p)), np.concatenate(rings_v)])
    m = around + 1
    idx = []
    for i in range(len(rings_p) - 1):
        a0 = i * m + np.arange(around)
        b0 = a0 + m
        # glTF's front face is anticlockwise: (a0, a0 + 1, b0) has the normal (a0+1 - a0) x (b0 - a0) = B x T = N
        # at a = 0 (N x B = T, so B x T = N), outward
        idx.append(np.column_stack([a0, a0 + 1, b0]))
        idx.append(np.column_stack([a0 + 1, b0 + 1, b0]))
    return {"positions": P, "normals": Nn, "uv": UV, "indices": np.concatenate(idx).astype(np.uint32),
            "lengthWithCapM": float(total)}


def skin_points(w: dict, seed: int) -> dict[str, np.ndarray]:
    """Points on the skin for the projection check: the head's tip and the top of the tube over each hump's crest
    (a centreline high point where the tube stands at least 2 m clear of the ground)."""
    t = truth(w, seed)
    line, r = t["centreline"], t["radius"]
    out = {"wormtip": t["headTip"]}
    z = line[:, 2]
    crest = [i for i in range(1, len(z) - 1) if z[i] >= z[i - 1] and z[i] > z[i + 1] and z[i] + r[i] > 2.0
             and i < len(z) - 40]
    for k, i in enumerate(crest):
        out[f"wormhump{k}"] = line[i] + np.array([0.0, 0.0, r[i]])
    return out


def outline(w: dict, seed: int) -> np.ndarray:
    """What every planned photo must hold whole: the skin's extremes every few metres (above the ground)."""
    t = truth(w, seed)
    pts = []
    for p, r in zip(t["centreline"][::10], t["radius"][::10]):
        for d in ([r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r]):
            q = p + d
            if q[2] > 0:
                pts.append(q)
    pts.append(t["headTip"])
    return np.array(pts)


def skin_image(w: dict, path: Path, length_m: float) -> Path:
    """The skin's picture (``texturePx`` [along, around]; the along axis is the picture's height, the tail at the
    top): a grey body with a dark ring every ``ringEveryM`` metres and spots between, from ``pattern.seed``."""
    import cv2

    along, around = (int(v) for v in w.get("texturePx", [4096, 1024]))
    for n, v in (("along", along), ("around", around)):
        if v & (v - 1):
            raise ValueError(f"worm texture {n} is {v} px: it must be a power of two")
    pat = w["pattern"]
    rng = np.random.default_rng(pat["seed"])
    img = np.full((along, around), int(pat["background"]), np.uint8)
    ppm = along / length_m
    ring_px = max(2, int(round(pat.get("ringWidthM", 0.25) * ppm)))
    s = pat["ringEveryM"]
    while s < length_m:
        y = int(round(s * ppm))
        img[max(0, y - ring_px // 2):y + ring_px - ring_px // 2, :] = int(pat.get("ringGrey", 70))
        s += pat["ringEveryM"]
    for _ in range(int(pat.get("spots", 3000))):
        g = int(rng.integers(30, 230))
        x, y = int(rng.integers(0, around)), int(rng.integers(0, along))
        size = int(max(2, rng.lognormal(np.log(around / 60), 0.6)))
        cv2.ellipse(img, (x, y), (size, max(2, int(size * rng.uniform(0.6, 1.6)))), float(rng.uniform(0, 180)),
                    0, 360, g, -1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")
    return path


def write_glb(mesh: dict, to_godot, path: Path) -> Path:
    """The mesh as a binary glTF (one node, one mesh, one primitive) in Godot's world: ``to_godot`` maps an
    (N, 3) array of project-frame vectors to Godot's (a rotation, so positions and normals alike)."""
    pos = np.asarray(to_godot(mesh["positions"]), dtype=np.float32)
    nrm = np.asarray(to_godot(mesh["normals"]), dtype=np.float32)
    uv = np.asarray(mesh["uv"], dtype=np.float32)
    idx = np.asarray(mesh["indices"], dtype=np.uint32)
    blobs = [pos.tobytes(), nrm.tobytes(), uv.tobytes(), idx.tobytes()]
    views, offset = [], 0
    for i, b in enumerate(blobs):
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(b),
                      "target": 34963 if i == 3 else 34962})
        offset += (len(b) + 3) // 4 * 4
    gltf = {
        "asset": {"version": "2.0", "generator": "lite-step tools/factortest/worm.py"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "worm"}],
        "meshes": [{"name": "worm", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                                    "indices": 3}]}],
        "buffers": [{"byteLength": offset}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": int(idx.size), "type": "SCALAR"},
        ],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    binary = b"".join(b + b"\0" * ((4 - len(b) % 4) % 4) for b in blobs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binary)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)
    return path


def surface_distance(points: np.ndarray, t: dict) -> np.ndarray:
    """Each point's signed distance to the true skin (positive outside): its distance to the nearest centreline
    sample less the radius there; for points past the head, to the head's half sphere. Accurate to well under a
    centimetre at ``stepM`` 0.5 for a radius that changes slowly."""
    from scipy.spatial import cKDTree
    line, r = t["centreline"], t["radius"]
    d, i = cKDTree(line).query(np.asarray(points, dtype=float))
    return d - r[i]
