"""A point cloud as evidence: few honest samples, not millions of points.

    from tools.survey import cloud
    P, rgb = cloud.read_ply("cloud_site.ply")
    rows = cloud.surface_samples(P, cell_m=4.0)        # one row per cell of the plan: the upper skin there

A cloud made from a run's frames (SLAM, a multi-view pass) is one source with shared errors: every point carries
the run's scale and its tie to the site, and neighbouring points come from the same pixels. So:

- **It hangs on its run.** In the factor graph a cloud point is a ``run_point`` on the run's ``run_tie``
  (``tools.factorgraph.runs``), or, when the cloud is already on the site, its samples are measurements whose
  common error (the tie, the scale) is stated once, not hidden in each row's sigma.
- **Thin it.** ``surface_samples`` gives one sample per plan cell: where the cloud's upper skin is, how many
  points said so and how much they scatter. Neighbouring points are not independent: a cell's sigma is its
  scatter, never the scatter divided by the square root of its point count.
- **Know what it does not see.** Glass, deep shadow and a thin tip give few points or points at several heights
  in one cell (``layers`` > 1: the skin and something under or behind it). Such a cell is reported, with a wide
  sigma; leave it out or let an outline decide there.

The sigma floor (``floor_m``) and the layering gap are not calibrated against a known scene: a factor made from
these rows is ``kind="uncalibrated"``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
          "char": "i1", "int8": "i1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
          "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}


def _header(head: list[str]) -> tuple[str, int, list[tuple[str, str]]]:
    """``(format, vertex count, [(property, numpy type)])`` of a PLY header's lines."""
    fmt = next((ln.split()[1] for ln in head if ln.startswith("format ")), "")
    n, props, in_vertex = 0, [], False
    for t in (ln.split() for ln in head):
        if t[:1] == ["element"]:
            in_vertex = t[1] == "vertex"
            n = int(t[2]) if in_vertex else n
        elif t[:1] == ["property"] and in_vertex:
            if t[1] == "list":
                raise ValueError("a vertex with a list property is not read")
            props.append((t[2], _TYPES[t[1]]))
    return fmt, n, props


def read_ply(path) -> tuple[np.ndarray, np.ndarray | None]:
    """``(points N x 3 float64, colours N x 3 uint8 or None)`` of a PLY's vertices (binary little endian or ascii)."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError(f"not a PLY file: {path}")
    fmt, n, props = _header(raw[:end].decode("ascii", "replace").splitlines())
    body = raw[raw.index(b"\n", end) + 1:]
    names = [k for k, _ in props]
    if not {"x", "y", "z"} <= set(names):
        raise ValueError(f"{path}: its vertices have no x, y, z")
    if fmt == "ascii":
        a = np.loadtxt(body.decode("ascii").splitlines()[:n], ndmin=2)
        col = {k: a[:, i] for i, k in enumerate(names)}
    elif fmt == "binary_little_endian":
        col = np.frombuffer(body, dtype=np.dtype([(k, "<" + t) for k, t in props]), count=n)
    else:
        raise ValueError(f"{path}: PLY format {fmt!r} is not read")
    pts = np.stack([np.asarray(col[k], np.float64) for k in "xyz"], axis=1)
    if not {"red", "green", "blue"} <= set(names):
        return pts, None
    return pts, np.stack([np.asarray(col[k], np.uint8) for k in ("red", "green", "blue")], axis=1)


def surface_samples(points, *, cell_m: float, min_points: int = 12, top: float = 0.9, floor_m: float = 0.15,
                    layer_gap_m: float | None = None, bounds=None) -> list[dict]:
    """The cloud's upper skin, one row per plan cell of ``cell_m``.

    Per cell with at least ``min_points``: ``{"xy": the points' mean plan position, "z": the height below which
    ``top`` of the cell's points lie, "sigma": the scatter of the points within one layer gap below that (at
    least ``floor_m``), "n": points in the cell, "layers": how many separate heights the cell holds (gaps wider
    than ``layer_gap_m``, default ``cell_m``)}``. ``bounds``: ``(x0, y0, x1, y1)`` to keep.
    A cell with ``layers`` > 1 holds more than the skin (a floor under a roof, a wall behind glass)."""
    P = np.asarray(points, np.float64)
    if bounds is not None:
        x0, y0, x1, y1 = bounds
        P = P[(P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)]
    gap = float(layer_gap_m if layer_gap_m is not None else cell_m)
    ij = np.floor(P[:, :2] / cell_m).astype(np.int64)
    order = np.lexsort((P[:, 2], ij[:, 1], ij[:, 0]))
    P, ij = P[order], ij[order]
    cut = np.flatnonzero(np.any(np.diff(ij, axis=0) != 0, axis=1)) + 1
    rows = []
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(P)]):
        if b - a < min_points:
            continue
        z = P[a:b, 2]                                          # ascending
        steps = np.flatnonzero(np.diff(z) > gap)
        zt = float(np.quantile(z, top))
        skin = z[(z <= zt + gap) & (z >= zt - gap)]
        mad = float(np.median(np.abs(skin - np.median(skin)))) * 1.4826
        rows.append({"xy": [float(v) for v in P[a:b, :2].mean(axis=0)], "z": zt, "sigma": max(mad, floor_m),
                     "n": int(b - a), "layers": int(len(steps) + 1)})
    return rows


def to_run(points_site, tie: dict) -> np.ndarray:
    """Points given on the site, back in their run's own frame (``tie``: ``{"R", "t", "scale"}``, site = scale *
    R @ run + t), to hang on the run's tie as ``run_point`` factors."""
    R, t = np.asarray(tie["R"], float), np.asarray(tie["t"], float)
    return (np.asarray(points_site, float) - t) @ R / float(tie["scale"])
