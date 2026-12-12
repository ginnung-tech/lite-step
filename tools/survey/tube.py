"""A freeform tube: one smooth body along a curved centreline, round in section, its radius changing along it.

A pipe, a duct, a cable, a trunk or a body that dives into the ground and out again. Its parameters are few:

- ``control`` (N x 3, metres): a centripetal Catmull-Rom spline passes through every one of them;
- ``radii`` (M): the radius at M evenly spaced fractions of the length, between them a monotone cubic (PCHIP);
- ``caps``: each end ``"round"`` (a half sphere) or ``"open"``.

Mathematically it is a canal surface: the envelope of spheres of radius ``r(s)`` along the centreline ``c(s)``.
That gives its outline in any camera exactly, without rendering (``Tube.silhouette``): at each sample a surface
normal ``n`` of the envelope satisfies ``n . T = -r'`` (``T`` the unit tangent, ``r'`` the radius' change per
metre) and, for a point on the outline, ``n . (c - O) = -r`` (``O`` the camera's centre: the line of sight grazes
the surface). Two planes and the unit sphere: none, or two outline points per sample, one per side. A point is
kept when it is above the ground (``z >= 0``) and no other part of the tube stands in front of it (its ray enters
no other sphere first). The ends' half spheres add their own outlines.

Everything is NumPy and SciPy and fast (a few milliseconds per camera), so the outline can be a residual inside a
least-squares solve (``tools.survey.wriggle``): the solve moves the control points and the radii, and the outline
follows.

Cameras here are ``(K, R, C)``: the 3 x 3 intrinsic matrix, the world-to-camera rotation (OpenCV: x right, y
down, z forward) and the camera's centre in the world. ``camera_krc`` converts a survey ``perspectiveCamera``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

#: The default spacing (m) of the centreline samples the outline is computed at.
STEP_M = 0.5


def spline(P: np.ndarray, per_seg: int = 24) -> np.ndarray:
    """A centripetal Catmull-Rom spline through every point of ``P`` (N x 3); the ends are continued straight."""
    P = np.asarray(P, dtype=np.float64)
    if len(P) < 2:
        raise ValueError("a tube needs at least two control points")
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** 0.5
        t = np.linspace(t1, t2, per_seg, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(Q[-2][None, :])
    return np.vstack(out)


def resample(curve: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """The curve at even arc length ``step`` (its last point kept): (points, arc length of each)."""
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(2, int(round(s[-1] / step)) + 1)
    want = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(want, s, curve[:, k]) for k in range(3)]), want


def frames(line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit tangents and rotation-minimising normals and binormals along a polyline (double reflection)."""
    d = np.gradient(line, axis=0)
    T = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    a = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N = np.zeros_like(T)
    N[0] = np.cross(T[0], a)
    N[0] /= np.linalg.norm(N[0])
    for i in range(len(line) - 1):
        v1 = line[i + 1] - line[i]
        c1 = v1 @ v1
        if c1 < 1e-18:
            N[i + 1] = N[i]
            continue
        rL = N[i] - 2 / c1 * (v1 @ N[i]) * v1
        tL = T[i] - 2 / c1 * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        N[i + 1] = rL if c2 < 1e-18 else rL - 2 / c2 * (v2 @ rL) * v2
        N[i + 1] /= max(np.linalg.norm(N[i + 1]), 1e-12)
    return T, N, np.cross(T, N)


def camera_krc(cam) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(K, R, C)`` from a survey ``PerspectiveCamera`` (or its contract dict). Lens distortion is not carried:
    undistort the picture's pixels first, or use a camera without one (a render)."""
    from tools.survey.camera import PerspectiveCamera, basis
    if isinstance(cam, dict):
        cam = PerspectiveCamera.from_contract(cam)
    right, up, fwd = basis(cam.direction, cam.up)
    return cam.intrinsic(), np.stack([right, -up, fwd]), np.asarray(cam.position, dtype=np.float64)


def project(K: np.ndarray, R: np.ndarray, C: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N x 2) and depths (N) of world points."""
    x = (np.atleast_2d(X) - C) @ R.T
    z = x[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (x[:, :2] / z[:, None]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z


@dataclass
class Tube:
    control: np.ndarray
    radii: np.ndarray
    caps: tuple[str, str] = ("round", "round")
    step: float = STEP_M
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        self.control = np.asarray(self.control, dtype=np.float64).reshape(-1, 3)
        self.radii = np.asarray(self.radii, dtype=np.float64).ravel()
        if len(self.radii) < 2:
            raise ValueError("a tube needs at least two radii (one at each end)")
        if (self.radii <= 0).any():
            raise ValueError(f"a tube's radii must be positive: {self.radii.tolist()}")
        for c in self.caps:
            if c not in ("round", "open"):
                raise ValueError(f"a cap is 'round' or 'open', not {c!r}")

    # ---- parameters as one vector (the solve's unknowns) ----
    def vector(self) -> np.ndarray:
        return np.concatenate([self.control.ravel(), self.radii])

    def with_vector(self, v: np.ndarray) -> Tube:
        n = self.control.size
        return Tube(np.asarray(v[:n]).reshape(-1, 3), np.maximum(np.asarray(v[n:]), 0.05), self.caps, self.step)

    def to_dict(self) -> dict:
        return {"control": np.round(self.control, 4).tolist(), "radii": np.round(self.radii, 4).tolist(),
                "caps": list(self.caps), "stepM": self.step}

    @classmethod
    def from_dict(cls, d: dict) -> Tube:
        return cls(np.asarray(d["control"]), np.asarray(d["radii"]), tuple(d.get("caps", ("round", "round"))),
                   float(d.get("stepM", STEP_M)))

    # ---- the body ----
    def sample(self, step: float | None = None) -> dict:
        """The centreline every ``step`` m: ``c`` (K x 3), ``s`` (arc length), ``r``, ``dr`` (per metre), ``T``."""
        step = float(step or self.step)
        key = ("sample", step)
        if key not in self._cache:
            c, s = resample(spline(self.control), step)
            L = max(float(s[-1]), 1e-9)
            u = np.linspace(0.0, 1.0, len(self.radii))
            f = PchipInterpolator(u, self.radii)
            r = np.maximum(f(s / L), 0.05)
            dr = f.derivative()(s / L) / L
            T, N, B = frames(c)
            self._cache[key] = {"c": c, "s": s, "r": r, "dr": dr, "T": T, "N": N, "B": B, "length": L}
        return self._cache[key]

    def length(self) -> float:
        return float(self.sample()["length"])

    def surface_distance(self, X: np.ndarray) -> np.ndarray:
        """Signed distance (m) of points to the surface: + outside, - inside (the nearest sphere of the sweep)."""
        sm = self.sample()
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        out = np.empty(len(X))
        for i0 in range(0, len(X), 2000):
            d = np.linalg.norm(X[i0:i0 + 2000, None, :] - sm["c"][None, :, :], axis=2) - sm["r"][None, :]
            out[i0:i0 + 2000] = d.min(1)
        return out

    def tips(self) -> dict:
        """The two ends' outermost points: ``start`` and ``end`` (on the cap's axis)."""
        sm = self.sample()
        return {"start": sm["c"][0] - sm["T"][0] * (sm["r"][0] if self.caps[0] == "round" else 0.0),
                "end": sm["c"][-1] + sm["T"][-1] * (sm["r"][-1] if self.caps[1] == "round" else 0.0)}

    def mesh(self, step: float = 1.0, ring: int = 40) -> tuple[np.ndarray, np.ndarray]:
        """A closed triangle mesh (vertices m, faces) facing out: rings along the centreline, the ends capped
        (a half sphere for ``round``, a flat disc for ``open``)."""
        sm = self.sample(step)
        c, r, N, B, T = sm["c"], sm["r"], sm["N"], sm["B"], sm["T"]
        a = 2 * np.pi * np.arange(ring) / ring
        ca, sa = np.cos(a), np.sin(a)
        rings = [c[k] + r[k] * (ca[:, None] * N[k] + sa[:, None] * B[k]) for k in range(len(c))]

        def cap(k: int, sign: float, kind: str) -> list[np.ndarray]:
            if kind != "round":
                return []
            out = []
            for phi in np.linspace(0, np.pi / 2, 7)[1:-1]:
                cen = c[k] + sign * T[k] * r[k] * np.sin(phi)
                out.append(cen + r[k] * np.cos(phi) * (ca[:, None] * N[k] + sa[:, None] * B[k]))
            return out

        head = cap(0, -1.0, self.caps[0])[::-1]
        tail = cap(-1, 1.0, self.caps[1])
        loops = head + rings + tail
        V = np.vstack(loops)
        start_pole = c[0] - T[0] * (r[0] if self.caps[0] == "round" else 0.0)
        end_pole = c[-1] + T[-1] * (r[-1] if self.caps[1] == "round" else 0.0)
        V = np.vstack([V, start_pole, end_pole])
        ps, pe = len(V) - 2, len(V) - 1
        F = []
        for k in range(len(loops) - 1):
            a0, b0 = k * ring, (k + 1) * ring
            for i in range(ring):
                j = (i + 1) % ring
                F.append((a0 + i, a0 + j, b0 + i))
                F.append((a0 + j, b0 + j, b0 + i))
        last = (len(loops) - 1) * ring
        for i in range(ring):
            j = (i + 1) % ring
            F.append((ps, j, i))
            F.append((pe, last + i, last + j))
        return V, np.asarray(F, dtype=np.int64)

    # ---- its outline in a camera ----
    def silhouette(self, K: np.ndarray, R: np.ndarray, C: np.ndarray, *, ground: bool = True,
                   image_size: tuple[int, int] | None = None, cap_steps: int = 12) -> dict:
        """The tube's outline as camera ``(K, R, C)`` sees it. Returns arrays over the outline's points:
        ``px`` (pixels), ``normal`` (the outline's outward normal in the picture), ``world``, ``depth`` (m along
        the camera's axis), ``s`` (arc length of the sample it came from; ``-1`` / ``L + 1`` on the caps),
        ``side`` (+1 / -1 on the body, 0 on a cap), ``branch`` (an id: points of one branch are in order along
        it) and ``visible``. Hidden points (under the ground with ``ground``, or behind another part) are kept
        with ``visible`` False, so a caller can tell "hidden" from "not an outline"."""
        sm = self.sample()
        c, r, dr, T, s, L = sm["c"], sm["r"], sm["dr"], sm["T"], sm["s"], sm["length"]
        D = c - C
        dist = np.linalg.norm(D, axis=1)
        d = D / dist[:, None]
        ct = np.einsum("ij,ij->i", T, d)
        rhs1, rhs2 = -dr, -r / dist          # n.T = -r', n.d = -r/|D|
        det = 1 - ct * ct
        ok = det > 1e-9
        alpha = np.where(ok, (rhs1 - ct * rhs2) / np.where(ok, det, 1), 0)
        beta = np.where(ok, (rhs2 - ct * rhs1) / np.where(ok, det, 1), 0)
        base = alpha[:, None] * T + beta[:, None] * d
        g2 = 1 - np.einsum("ij,ij->i", base, base)
        ok &= g2 > 0
        w = np.cross(T, d)
        w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
        g = np.sqrt(np.maximum(g2, 0))
        pts, nrm, ss, side, branch = [], [], [], [], []
        idx = np.nonzero(ok)[0]
        for sg in (1.0, -1.0):
            n = base[idx] + sg * g[idx, None] * w[idx]
            pts.append(c[idx] + r[idx, None] * n)
            nrm.append(n)
            ss.append(s[idx])
            side.append(np.full(len(idx), sg))
            branch.append(np.full(len(idx), 0 if sg > 0 else 1))
        # the ends' half spheres: the end sphere's own outline circle, the half ahead of the body
        for e, (k, sgn) in enumerate(((0, -1.0), (len(c) - 1, 1.0))):
            if self.caps[e] != "round":
                continue
            q = r[k] / dist[k]
            if q >= 1:
                continue
            u = d[k]
            e1 = np.cross(u, [0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0.0, 0.0])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)
            ph = np.linspace(0, 2 * np.pi, 8 * cap_steps, endpoint=False)
            n = -q * u + np.sqrt(1 - q * q) * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
            ahead = (n @ (sgn * T[k])) > 0
            if not ahead.any():
                continue
            if not ahead.all():                          # start the kept arc where it begins (it may wrap)
                start = int(np.nonzero(ahead & ~np.roll(ahead, 1))[0][0])
                n = np.roll(n, -start, axis=0)[np.roll(ahead, -start)]
            n = n[: len(n)]
            pts.append(c[k] + r[k] * n)
            nrm.append(n)
            ss.append(np.full(len(n), -1.0 if e == 0 else L + 1.0))
            side.append(np.zeros(len(n)))
            branch.append(np.full(len(n), 2 + e))
        n_rim = sum(len(p) for p in pts)
        if ground and C[2] > 0:
            # where the body meets the ground: the cross-section's ring crosses z = 0 (two points per sample);
            # its outward normal is horizontal, away from the centreline
            Nk, Bk = sm["N"], sm["B"]
            A, Bz = Nk[:, 2], Bk[:, 2]
            amp = np.sqrt(A * A + Bz * Bz)
            q = -c[:, 2] / np.maximum(r * amp, 1e-12)
            hit = np.abs(q) < 1
            ph0 = np.arctan2(Bz, A)
            dph = np.arccos(np.clip(q, -1, 1))
            for sg in (1.0, -1.0):
                k = np.nonzero(hit)[0]
                a = ph0[k] + sg * dph[k]
                P = c[k] + r[k, None] * (np.cos(a)[:, None] * Nk[k] + np.sin(a)[:, None] * Bk[k])
                P[:, 2] = 0.0
                out = P - c[k]
                out[:, 2] = 0.0
                out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
                pts.append(P)
                nrm.append(out)
                ss.append(s[k])
                side.append(np.full(len(k), 2 * sg))
                branch.append(np.full(len(k), 4 if sg > 0 else 5))
        if not pts:
            return {k: np.zeros((0, 2)) if k in ("px", "normal") else np.zeros((0, 3)) if k == "world" else np.zeros(0)
                    for k in ("px", "normal", "world", "depth", "s", "side", "branch", "visible", "contact")}
        P = np.vstack(pts)
        Nn = np.vstack(nrm)
        contact = np.arange(len(P)) >= n_rim
        uv, z = project(K, R, C, P)
        uv2, _ = project(K, R, C, P + 0.01 * Nn * np.maximum(r.mean(), 0.1))
        ni = uv2 - uv
        ni /= np.maximum(np.linalg.norm(ni, axis=1, keepdims=True), 1e-12)
        # a contact curve lies on the ground: seen at a grazing angle, its 3D normal projects nearly along the
        # curve. Its picture normal is square to its own picture tangent, turned the way the 3D normal points.
        S_ = np.concatenate(ss)
        B_ = np.concatenate(branch)
        for br in (4, 5):
            idx = np.nonzero(B_ == br)[0]
            if len(idx) < 2:
                continue
            idx = idx[np.argsort(S_[idx])]
            tg = np.gradient(uv[idx], axis=0)
            nn = np.stack([tg[:, 1], -tg[:, 0]], 1)
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-12)
            sgn = np.sign(np.einsum("ij,ij->i", nn, ni[idx]) + 1e-12)
            ni[idx] = nn * sgn[:, None]
        vis = (z > 1e-6) & np.isfinite(uv).all(1)
        if ground and C[2] > 0:
            vis &= P[:, 2] >= -1e-9
        S = np.concatenate(ss)
        occ = np.zeros(len(P), bool)
        occ[~contact] = self._occluded(C, P[~contact], S[~contact])
        if contact.any():                                # a contact point is no tangent: its own sphere counts
            occ[contact] = self._occluded(C, P[contact], S[contact], own=0.0)
        vis &= ~occ
        if image_size is not None:
            w_, h_ = image_size
            vis &= (uv[:, 0] >= 0) & (uv[:, 0] <= w_ - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h_ - 1)
        return {"px": uv, "normal": ni, "world": P, "depth": z, "s": S,
                "side": np.concatenate(side), "branch": np.concatenate(branch), "visible": vis, "contact": contact}

    def _occluded(self, C: np.ndarray, P: np.ndarray, s_of: np.ndarray, own: float | None = None) -> np.ndarray:
        """True where the ray from ``C`` to a point first enters another sphere of the sweep (spheres within
        ``own`` metres of the point's own sample are skipped: a grazing ray touches its own sphere)."""
        sm = self.sample()
        c, r, s = sm["c"], sm["r"], sm["s"]
        V = P - C
        L = np.linalg.norm(V, axis=1)
        u = V / L[:, None]
        out = np.zeros(len(P), bool)
        D = c - C
        DD = np.einsum("ij,ij->i", D, D)
        own = max(2.5 * self.step, 1.0) if own is None else own
        for i0 in range(0, len(P), 1500):
            uu = u[i0:i0 + 1500]
            b = uu @ D.T                                  # along-ray distance of each sphere's centre
            d2 = DD[None, :] - b * b                      # squared distance of the ray from the centre
            pen = r[None, :] ** 2 * (1 - 2e-3) - d2       # the ray passes this far inside the sphere
            tnear = b - np.sqrt(np.maximum(r[None, :] ** 2 - d2, 0))
            near_own = np.abs(s[None, :] - s_of[i0:i0 + 1500, None]) < own
            hit = (pen > 0) & (tnear < L[i0:i0 + 1500, None] - 0.05) & (tnear > 0) & ~near_own
            out[i0:i0 + 1500] = hit.any(1)
        return out

    def ground_contacts(self) -> np.ndarray:
        """Where the tube's surface meets the ground (z = 0), as points on the ground: per sample whose
        cross-section crosses z = 0, the two points either side (N x 3)."""
        sm = self.sample()
        c, r, N, B = sm["c"], sm["r"], sm["N"], sm["B"]
        out = []
        a = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        for k in range(len(c)):
            if abs(c[k, 2]) >= r[k]:
                continue
            ring = c[k] + r[k] * (np.cos(a)[:, None] * N[k] + np.sin(a)[:, None] * B[k])
            z = ring[:, 2]
            for i in range(len(a)):
                j = (i + 1) % len(a)
                if (z[i] >= 0) != (z[j] >= 0):
                    t = z[i] / (z[i] - z[j])
                    out.append(ring[i] + t * (ring[j] - ring[i]))
        return np.asarray(out).reshape(-1, 3)


def lite_step_mesh(tube: Tube, *, color: str = "#9b9fa5", step: float = 1.0, ring: int = 40):
    """The tube as a Lite-STEP ``Mesh`` (integer millimetres), for a model script's element."""
    from lite_step.models import Mesh, Point
    V, F = tube.mesh(step=step, ring=ring)
    pts = [Point(x=int(round(x * 1000)), y=int(round(y * 1000)), z=int(round(z * 1000))) for x, y, z in V]
    return Mesh(vertices=pts, faces=[tuple(map(int, f)) for f in F], is_watertight=True, color=color)
