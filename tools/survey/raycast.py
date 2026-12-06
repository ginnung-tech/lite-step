"""The ray caster: look at the model through any survey camera and get, per pixel, the element it sees.

Ray casting with Embree on the CPU (embreex, or Open3D where that is what is installed): the same buffers
in a container and on a desktop, no display. Where neither is installed, a pure-NumPy caster gives the same
buffers, slower (seconds for a test scene, too slow for a large model): it is chosen last and says so.
The ID buffer is how anything a source shows becomes elements without a language model guessing ids.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .camera import OrthoCamera, PerspectiveCamera, basis
from .scene import Scene

_INVALID = np.uint32(0xFFFFFFFF)
STANDOFF_M = 5000.0  # ortho rays start this far behind the plane through the origin

logger = logging.getLogger(__name__)


@dataclass
class Frame:
    element: np.ndarray  # (H, W) int32, -1 = nothing
    depth: np.ndarray  # (H, W) float32, metres along the ray; inf = nothing

    @property
    def hit(self) -> np.ndarray:
        return self.element >= 0


def rays(cam: OrthoCamera | PerspectiveCamera) -> np.ndarray:
    """(H, W, 6) float32 rays [origin, unit direction] through every pixel centre."""
    w, h = cam.image_w, cam.image_h
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
    px = np.stack([xs.ravel(), ys.ravel()], axis=1)
    if isinstance(cam, OrthoCamera):
        _, _, fwd = basis(cam.direction, cam.up)
        # A section or front slab starts its rays ON the near plane, so what lies in front of the cut is
        # not seen at all (rather than hiding what is behind it); otherwise far behind everything.
        start = cam.depth_range_m[0] if cam.depth_range_m is not None else -STANDOFF_M
        o = cam.to_world(px, depth_m=start)
        d = np.broadcast_to(fwd, o.shape)
    else:
        origin, d = cam.ray(px)
        o = np.broadcast_to(origin, d.shape)
    return np.concatenate([o, d], axis=1).reshape(h, w, 6).astype(np.float32)


class _Embree:
    """embreex (Embree 4, numpy only): the small backend, and the one the server image carries."""

    name = "embreex"
    CHUNK = 1 << 20  # rays per call: bounds the memory of a large shot

    def __init__(self, scene: Scene) -> None:
        from embreex import rtcore_scene as rtcs
        from embreex.mesh_construction import TriangleMesh

        self._scene = rtcs.EmbreeScene()
        self._empty = not len(scene.triangles)
        if not self._empty:
            TriangleMesh(self._scene, np.ascontiguousarray(scene.vertices[scene.triangles], dtype=np.float32))

    def cast(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = r.reshape(-1, 6)
        prim = np.full(len(flat), -1, dtype=np.int64)
        t = np.full(len(flat), np.inf, dtype=np.float32)
        if not self._empty:
            for i in range(0, len(flat), self.CHUNK):
                part = flat[i:i + self.CHUNK]
                res = self._scene.run(np.ascontiguousarray(part[:, :3]), np.ascontiguousarray(part[:, 3:]), output=1)
                prim[i:i + len(part)] = res["primID"]
                t[i:i + len(part)] = res["tfar"]
        return prim.reshape(r.shape[:2]), t.reshape(r.shape[:2])


class _Open3D:
    """Open3D's RaycastingScene (Embree inside): the fallback where embreex is not installed."""

    name = "open3d"

    def __init__(self, scene: Scene) -> None:
        import open3d as o3d

        self._o3d = o3d
        self._rc = o3d.t.geometry.RaycastingScene()
        if len(scene.triangles):
            self._rc.add_triangles(o3d.core.Tensor(np.ascontiguousarray(scene.vertices, dtype=np.float32)),
                                   o3d.core.Tensor(np.ascontiguousarray(scene.triangles, dtype=np.uint32)))

    def cast(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ans = self._rc.cast_rays(self._o3d.core.Tensor(r))
        prim = ans["primitive_ids"].numpy()
        hit = prim != _INVALID
        return np.where(hit, prim.astype(np.int64), -1), ans["t_hit"].numpy()


class _Numpy:
    """Pure NumPy: Moller-Trumbore under a two-level box hierarchy. No dependency beyond NumPy, so the ray caster (and its
    tests) work where neither Embree package installs; slow on a large model, which is why it comes last.

    Both faces count, as with Embree's default. Triangles are sorted along a Morton curve of their centres and
    grouped into leaves of `LEAF` triangles, leaves into nodes of `FAN` leaves; a ray is tested against a node's box,
    then its leaves' boxes, then their triangles, and a box farther than the ray's nearest hit so far is skipped."""

    name = "numpy"
    LEAF = 16
    FAN = 16
    PAIRS = 1 << 18  # ray-triangle pairs per batch: bounds the memory of a batch

    def __init__(self, scene: Scene) -> None:
        tri = np.asarray(scene.vertices, dtype=np.float64)[np.asarray(scene.triangles, dtype=np.int64)]  # (T, 3, 3)
        self._empty = not len(tri)
        if self._empty:
            return
        c = tri.mean(axis=1)
        lo, span = c.min(axis=0), np.ptp(c, axis=0)
        q = ((c - lo) / np.where(span > 0, span, 1.0) * 1023).astype(np.int64)
        order = np.argsort(_morton(q[:, 0], q[:, 1], q[:, 2]), kind="stable")
        self._ids = order
        t = tri[order]
        self._v0, self._e1, self._e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        n = len(t)
        self._leaf_start = np.arange(0, n, self.LEAF)
        tmin, tmax = t.min(axis=1), t.max(axis=1)
        self._leaf_lo = np.minimum.reduceat(tmin, self._leaf_start, axis=0)
        self._leaf_hi = np.maximum.reduceat(tmax, self._leaf_start, axis=0)
        self._node_start = np.arange(0, len(self._leaf_start), self.FAN)
        self._node_lo = np.minimum.reduceat(self._leaf_lo, self._node_start, axis=0)
        self._node_hi = np.maximum.reduceat(self._leaf_hi, self._node_start, axis=0)
        self._n = n

    @staticmethod
    def _slab(o: np.ndarray, inv: np.ndarray, lo: np.ndarray, hi: np.ndarray, best: np.ndarray) -> np.ndarray:
        """Which rays enter the box [lo, hi] before their nearest hit so far."""
        with np.errstate(invalid="ignore", over="ignore"):
            t0, t1 = (lo - o) * inv, (hi - o) * inv
        near = np.nanmax(np.minimum(t0, t1), axis=1)
        far = np.nanmin(np.maximum(t0, t1), axis=1)
        return (far >= np.maximum(near, 0.0)) & (near <= best)

    def _triangles(self, o, d, idx, a, b, best, prim) -> None:
        """Moller-Trumbore for rays `idx` against sorted triangles a..b; keeps each ray's nearest hit."""
        m = b - a
        step = max(1, self.PAIRS // max(m, 1))
        v0, e1, e2 = self._v0[a:b], self._e1[a:b], self._e2[a:b]
        for s in range(0, len(idx), step):
            r = idx[s:s + step]
            ro, rd = o[r][:, None, :], d[r][:, None, :]
            p = np.cross(rd, e2)
            det = np.einsum("rtk,tk->rt", p, e1)
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            sv = ro - v0
            u = np.einsum("rtk,rtk->rt", sv, p) * inv
            qv = np.cross(sv, e1)
            v = np.einsum("rtk,rtk->rt", rd, qv) * inv
            t = np.einsum("tk,rtk->rt", e2, qv) * inv
            hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
            t = np.where(hit, t, np.inf)
            j = np.argmin(t, axis=1)
            tj = t[np.arange(len(r)), j]
            better = tj < best[r]
            best[r[better]] = tj[better]
            prim[r[better]] = self._ids[a + j[better]]

    def cast(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        flat = r.reshape(-1, 6).astype(np.float64)
        prim = np.full(len(flat), -1, dtype=np.int64)
        best = np.full(len(flat), np.inf)
        if not self._empty:
            o, d = flat[:, :3], flat[:, 3:]
            with np.errstate(divide="ignore"):
                inv = 1.0 / d
            all_rays = np.arange(len(flat))
            for ni, l0 in enumerate(self._node_start):
                rays = all_rays[self._slab(o, inv, self._node_lo[ni], self._node_hi[ni], best)]
                if not len(rays):
                    continue
                for li in range(l0, min(l0 + self.FAN, len(self._leaf_start))):
                    sub = rays[self._slab(o[rays], inv[rays], self._leaf_lo[li], self._leaf_hi[li], best[rays])]
                    if len(sub):
                        a = int(self._leaf_start[li])
                        self._triangles(o, d, sub, a, min(a + self.LEAF, self._n), best, prim)
        return prim.reshape(r.shape[:2]), best.astype(np.float32).reshape(r.shape[:2])


def _morton(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Interleaved bits of three 10-bit integers: nearby centres get nearby codes."""
    def spread(v: np.ndarray) -> np.ndarray:
        v = v & 0x3FF
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        return (v | (v << 2)) & 0x09249249
    return spread(x) | (spread(y) << 1) | (spread(z) << 2)


_BACKENDS = {"embreex": _Embree, "open3d": _Open3D, "numpy": _Numpy}


def _backend(scene: Scene, prefer: str | None):
    order = [prefer] if prefer else list(_BACKENDS)
    errors = []
    for name in order:
        if name not in _BACKENDS:
            errors.append(f"{name}: not a ray caster this one knows")
            continue
        try:
            b = _BACKENDS[name](scene)
        except ImportError as exc:
            errors.append(f"{name}: {exc}")
            continue
        if errors and not prefer:
            # loud: a server that lost its Embree package still renders, many times slower, and the log says why
            logger.warning("[survey.raycast] ray casting with %s (%d triangles): %s", name, len(scene.triangles),
                           "; ".join(errors))
        return b
    raise ImportError("the ray caster needs a ray caster: embreex, open3d or numpy (pip install -r "
                      "tools/survey/requirements.txt): " + "; ".join(errors))


class Raycaster:
    def __init__(self, scene: Scene, backend: str | None = None) -> None:
        self.scene = scene
        self._b = _backend(scene, backend)
        self.backend = self._b.name

    def render(self, cam: OrthoCamera | PerspectiveCamera) -> Frame:
        prim, t = self._b.cast(rays(cam))
        hit = prim >= 0
        element = np.full(prim.shape, -1, dtype=np.int32)
        if len(self.scene.tri_element):
            element[hit] = self.scene.tri_element[prim[hit].astype(np.int64)]
        depth = np.where(hit, t, np.inf).astype(np.float32)
        if isinstance(cam, OrthoCamera):  # depth from the plane through the world origin
            if cam.depth_range_m is None:
                depth = np.where(hit, depth - STANDOFF_M, np.inf).astype(np.float32)
            else:
                near, far = cam.depth_range_m
                depth = np.where(hit, depth + near, np.inf).astype(np.float32)
                out = hit & (depth > far)  # only what lies in the range
                element[out] = -1
                depth[out] = np.inf
        return Frame(element, depth)

    def pick(self, frame: Frame, x: float, y: float):
        xi, yi = int(x), int(y)
        if 0 <= yi < frame.element.shape[0] and 0 <= xi < frame.element.shape[1] and frame.element[yi, xi] >= 0:
            return self.scene.elements[int(frame.element[yi, xi])]
        return None
