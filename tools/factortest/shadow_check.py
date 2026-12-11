"""The shadow check: does the rendered shadow fall where the sun of the scene's place and time puts it?

A scene lit by ``sun.time`` (README "The figure "1" and the sun") claims a sun direction; an agent reads north and
the time back from the shadows. This check renders the set's photos a second time with the shadows off: their
ratio is the rendered shadow, exactly (texture and shading cancel). For a sphere (L3) the true shadow on the ground
is known in closed form (a ground point is in shadow when its ray toward the sun passes the sphere within its
radius), so each ground pixel has a signed distance to the true shadow edge. The check reports:

- ``edgeOffsetM``: where the rendered edge sits, as the distance from the true edge (perpendicular to the sun's
  rays; negative: the rendered shadow is smaller than the true one), from the 50% crossing of the shadowed share;
- ``bestClockS``: the clock offset whose true shadow agrees best with the rendered one (what an agent that reads
  the shadows perfectly would solve for); 0 when the renderer is right.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from tools.factorgraph import sun as SUN
from tools.factortest import render as R
from tools.factortest import scene as S

LIMIT_S = 20.0  # a renderer whose shadows read as more than 20 s off the stated time fails the check


def _unshadowed(set_dir: Path) -> Path:
    """The set's photos rendered again with the sun's shadow off (cached beside the set)."""
    out = set_dir / "noshadow"
    if (out / "cameras.godot.json").is_file():
        return out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    job = json.loads((set_dir / "job.json").read_text(encoding="utf-8"))
    job["out"] = str(out)
    job["sun"] = {**job["sun"], "shadow": False}
    (out / "job.json").write_text(json.dumps(job), encoding="utf-8")
    proc = subprocess.run([str(R.godot_bin()), "--path", str(R.GODOT_PROJECT), "--position", "-4000,-4000",
                           "-s", "render.gd", "--", str(out / "job.json")], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=600)
    if proc.returncode != 0 or not (out / "cameras.godot.json").is_file():
        raise RuntimeError(f"the unshadowed render failed (exit {proc.returncode}): {proc.stderr[-2000:]}")
    return out


def _ground_rays(cam: dict, w: int, h: int, step: int):
    """Every ``step``-th pixel's ground point (z = 0) and whether its ray meets the ground first."""
    K = np.asarray(cam["K"])
    us, vs = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    pix = np.stack([us.ravel(), vs.ravel(), np.ones(us.size)])
    d = (np.asarray(cam["R_project_cam"]) @ np.linalg.inv(K) @ pix).T
    c = np.asarray(cam["centre"])
    t = -c[2] / np.where(np.abs(d[:, 2]) > 1e-9, d[:, 2], np.nan)
    g = c + t[:, None] * d
    return us.ravel(), vs.ravel(), g, (t > 0) & (d[:, 2] < 0), d, c


def signed_edge(g: np.ndarray, centre: np.ndarray, radius: float, toward: np.ndarray) -> np.ndarray:
    """Per ground point: its ray toward the sun's closest distance to the sphere's centre, minus the radius
    (negative: in the true shadow), and NaN where the sphere is behind the point (no shadow possible)."""
    v = centre - g
    t = v @ toward
    d = np.sqrt(np.maximum((v * v).sum(1) - t * t, 0.0))
    return np.where(t > 0, d - radius, np.nan)


def check(spec: dict, set_dir: Path, *, step: int = 2) -> dict:
    if not S.spheres(spec) or "time" not in spec["sun"]:
        raise ValueError("the shadow check needs a sphere scene lit by sun.time (L3, L4)")
    import cv2

    seed = json.loads((set_dir / "scene.json").read_text(encoding="utf-8"))["seed"]
    sts = S.spheres_truth(spec, seed)
    g0 = spec["geo"]
    rs = R.load_set(set_dir)
    flat = _unshadowed(set_dir)
    fig = np.array([b for f in S.figure_boxes(spec) for b in (f["min"][:2], f["max"][:2])])
    rows = []  # (ground point, shadowed?) over every photo
    for cam in rs["cameras"]:
        a = cv2.imread(str(set_dir / cam["image"]), cv2.IMREAD_GRAYSCALE).astype(float)
        b = cv2.imread(str(flat / cam["image"]), cv2.IMREAD_GRAYSCALE).astype(float)
        h, w = a.shape
        us, vs, g, ok, d, c = _ground_rays(cam, w, h, step)
        # not a sphere: the ray must not meet one before the ground
        hits_sphere = np.zeros(len(g), bool)
        for st in sts:
            oc = c - st["centre"]
            bq = d @ oc
            hits_sphere |= bq * bq - ((oc * oc).sum() - st["radius"] ** 2) * (d * d).sum(1) > 0
        near_fig = np.zeros(len(g), bool)
        if len(fig):
            m = 2.5 * float(spec["scaleFigure"]["height"])  # the figure and its own short shadow
            lo, hi = fig.min(0) - m, fig.max(0) + m
            near_fig = (g[:, 0] > lo[0]) & (g[:, 0] < hi[0]) & (g[:, 1] > lo[1]) & (g[:, 1] < hi[1])
        keep = ok & ~hits_sphere & ~near_fig & (b[vs, us] > 20)
        ratio = a[vs, us][keep] / b[vs, us][keep]
        rows.append((g[keep], ratio < 0.75))
    # the band and the bins in metres of ground (``shadowCheck`` in the spec): seen from eye height at 300 m (L4) a
    # pixel covers metres of ground, at 15 m (L3) centimetres
    sc = {"bandM": 0.5, "binM": 0.01, **spec.get("shadowCheck", {})}
    band_m, bin_m = float(sc["bandM"]), float(sc["binM"])
    G = np.concatenate([r[0] for r in rows])
    shadowed = np.concatenate([r[1] for r in rows])

    def agreement(seconds: float) -> tuple[float, np.ndarray]:
        az, el = SUN.position(g0["latitude"], g0["longitude"], spec["sun"]["time"], seconds)
        tw = SUN.toward_sun(az, el, g0.get("headingDeg", 0.0))
        # in any sphere's shadow: the nearest edge over the spheres (NaN only where no sphere can shadow it)
        e = np.fmin.reduce([signed_edge(G, st["centre"], st["radius"], tw) for st in sts])
        band = np.isfinite(e) & (np.abs(e) < band_m)
        return float(np.mean((e[band] < 0) == shadowed[band])), e

    stated, e = agreement(0.0)
    # the rendered edge: where the shadowed share crosses 50%, by distance to the true edge
    bins = np.linspace(-30 * bin_m, 30 * bin_m, 61)
    mid, share = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = np.isfinite(e) & (e >= lo) & (e < hi)
        if m.sum() >= 20:
            mid.append((lo + hi) / 2)
            share.append(float(shadowed[m].mean()))
    mid, share = np.array(mid), np.array(share)
    cross = np.nonzero((share[:-1] >= 0.5) & (share[1:] < 0.5))[0]
    edge = float(np.interp(0.5, share[cross[0]:cross[0] + 2][::-1], mid[cross[0]:cross[0] + 2][::-1])) \
        if len(cross) else None
    scan = [(s, agreement(s)[0]) for s in np.arange(-300.0, 301.0, 10.0)]
    best = max(scan, key=lambda x: x[1])
    fine = [(s, agreement(s)[0]) for s in np.arange(best[0] - 10, best[0] + 10.5, 1.0)]
    best = max(fine, key=lambda x: x[1])
    return {"pass": bool(abs(best[0]) <= LIMIT_S), "groundSamples": int(np.isfinite(e).sum()),
            "edgeOffsetM": edge, "agreementAtStatedTime": stated, "bestClockS": float(best[0]),
            "agreementAtBest": best[1], "limitS": LIMIT_S,
            "edgeProfile": [[round(float(m), 3), round(s, 3)] for m, s in zip(mid, share)]}
