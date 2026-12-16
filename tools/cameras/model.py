"""A camera as contract ``cameras`` 1.0 holds it: calibration, image geometry and pose (infrastructure
``contracts/cameras``).

    cam = Camera.from_doc(doc)                 # refuses a document the contract does not take
    uv, seen = cam.project(points)             # working-picture pixels (corner convention) and visibility
    origins, dirs = cam.rays(uv)               # rays in the pose's frame, unit directions
    cam.in_picture(uv)                         # inside the picture and its mask
    cam.effective_pinhole()                    # (K, R, centre) or the reason there is none

Conventions (the contract's README): OpenCV camera axes, ``R`` camera to frame, pixels from the picture's
top-left corner with the top-left pixel's centre at (0.5, 0.5). The effective camera of the working picture is
the projection on the sensor followed by the image operations, one homography ``A`` from sensor to working pixels.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tools.factorgraph import schema_lite

VERSION = "1.0"
HERE = Path(__file__).resolve().parent / "contracts" / "cameras"
SCHEMA = json.loads((HERE / "schema.json").read_text(encoding="utf-8"))

FISHEYES = ("fisheye-equidistant", "fisheye-equisolid", "fisheye-stereographic", "fisheye-orthographic")


def validate(doc: Any, target: str = "camera") -> list[str]:
    """Every way ``doc`` breaks the contract (definition ``target``); [] when it is taken."""
    return schema_lite.errors({**SCHEMA, "$ref": f"#/$defs/{target}"}, doc)


# ---- image geometry -------------------------------------------------------------------------------------------

def op_map(op: dict, size: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """One image operation as a 3x3 map of corner-convention pixels, and the picture's size after it."""
    w, h = size
    kind = op["op"]
    if kind == "crop":
        ox, oy = op["originPx"]
        return np.array([[1.0, 0, -ox], [0, 1, -oy], [0, 0, 1]]), (int(op["sizePx"][0]), int(op["sizePx"][1]))
    if kind == "resize":
        nw, nh = op["sizePx"]
        return np.diag([nw / w, nh / h, 1.0]), (int(nw), int(nh))
    if kind == "rotate":
        A, (cw, ch) = np.eye(3), (w, h)
        for _ in range(int(op["quarterTurnsClockwise"])):
            A = np.array([[0.0, -1, ch], [1, 0, 0], [0, 0, 1]]) @ A
            cw, ch = ch, cw
        return A, (cw, ch)
    if kind == "mirror":
        flip = np.array([[-1.0, 0, w], [0, 1, 0], [0, 0, 1]]) if op["axis"] == "left-right" \
            else np.array([[1.0, 0, 0], [0, -1, h], [0, 0, 1]])
        return flip, (w, h)
    if kind == "warp":
        return np.asarray(op["H"], dtype=np.float64), (int(op["sizePx"][0]), int(op["sizePx"][1]))
    raise ValueError(f"unknown image operation {kind!r}")


def _homog(A: np.ndarray, uv: np.ndarray) -> np.ndarray:
    p = np.c_[uv, np.ones(len(uv))] @ A.T
    return p[:, :2] / p[:, 2:3]


def _inside(poly: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorised over points."""
    x, y = uv[:, 0:1], uv[:, 1:2]
    x1, y1 = poly[:, 0][None, :], poly[:, 1][None, :]
    x2, y2 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((y1 > y) != (y2 > y)) & (x < x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    return (cross.sum(axis=1) % 2) == 1


# ---- the camera -----------------------------------------------------------------------------------------------

@dataclass
class Camera:
    doc: dict
    A: np.ndarray            # sensor -> working pixels
    size: tuple[int, int]    # working picture
    R: np.ndarray            # R_project_cam
    centre: np.ndarray

    @classmethod
    def from_doc(cls, doc: dict) -> "Camera":
        errs = validate(doc)
        if errs:
            raise ValueError("not a cameras 1.0 camera:\n  " + "\n  ".join(errs[:20]))
        cal, geo = doc["calibration"], doc["imageGeometry"]
        if cal["projection"] == "cubemap" and cal["sensorPx"][0] != 6 * cal["sensorPx"][1]:
            raise ValueError(f"a cubemap is a 6 x 1 strip of square faces: sensorPx {cal['sensorPx']} is not 6 wide")
        A, size = np.eye(3), (int(cal["sensorPx"][0]), int(cal["sensorPx"][1]))
        for op in geo["ops"]:
            M, size = op_map(op, size)
            A = M @ A
        if list(size) != list(geo["sizePx"]):
            raise ValueError(f"imageGeometry.sizePx {geo['sizePx']} disagrees with its operations, which give "
                             f"{list(size)}")
        R = np.asarray(doc["pose"]["R"], dtype=np.float64)
        if abs(np.linalg.det(R) - 1.0) > 1e-6 or np.abs(R.T @ R - np.eye(3)).max() > 1e-6:
            raise ValueError("pose.R is not a rotation")
        return cls(doc, A, size, R, np.asarray(doc["pose"]["centreM"], dtype=np.float64))

    @property
    def calibration(self) -> dict:
        return self.doc["calibration"]

    @property
    def projection(self) -> str:
        return self.calibration["projection"]

    # -- the sensor ----------------------------------------------------------------------------------------

    def _sensor(self, xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cal = self.calibration
        cx, cy = cal["principalPx"]
        dist = cal["distortion"]
        x, y, z = xc[:, 0], xc[:, 1], xc[:, 2]
        if self.projection == "orthographic":
            sx, sy = cal["pixelsPerMetre"]
            return np.c_[cx + sx * x, cy + sy * y], z > 0
        fx, fy = cal["focalPx"]
        if self.projection == "pinhole":
            seen = z > 0
            zs = np.where(seen, z, 1.0)
            a, b = x / zs, y / zs
            if dist["model"] == "brown-conrady":
                a, b = _brown(a, b, dist["coeffs"])
            return np.c_[cx + fx * a, cy + fy * b], seen
        if self.projection == "cubemap":
            return cube_on_face(xc, cube_face(xc), cal["sensorPx"][1], (fx, fy), (cx, cy))
        if self.projection == "equirectangular":
            n = np.linalg.norm(xc, axis=1)
            return np.c_[cx + fx * np.arctan2(x, z), cy + fy * np.arcsin(y / n)], n > 0
        rho = np.hypot(x, y)
        theta = np.arctan2(rho, z)
        if dist["model"] == "kannala-brandt":
            k1, k2, k3, k4 = dist["coeffs"]
            t2 = theta * theta
            r = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        else:
            r = _fisheye_r(self.projection, theta)
        seen = theta < (np.pi / 2 if self.projection == "fisheye-orthographic" else np.pi)
        safe = np.where(rho > 0, rho, 1.0)
        ux = np.where(rho > 0, x / safe, 0.0)
        uy = np.where(rho > 0, y / safe, 0.0)
        return np.c_[cx + fx * r * ux, cy + fy * r * uy], seen

    def _sensor_rays(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cal = self.calibration
        cx, cy = cal["principalPx"]
        dist = cal["distortion"]
        if self.projection == "orthographic":
            sx, sy = cal["pixelsPerMetre"]
            o = np.c_[(s[:, 0] - cx) / sx, (s[:, 1] - cy) / sy, np.zeros(len(s))]
            return o, np.tile([0.0, 0.0, 1.0], (len(s), 1))
        fx, fy = cal["focalPx"]
        zero = np.zeros((len(s), 3))
        if self.projection == "cubemap":
            side = cal["sensorPx"][1]
            k = np.clip((s[:, 0] // side).astype(int), 0, 5)
            B = CUBE_FACES[k]
            d = ((s[:, 0] - cx - k * side) / fx)[:, None] * B[:, 0] + ((s[:, 1] - cy) / fy)[:, None] * B[:, 1] + B[:, 2]
            return zero, d / np.linalg.norm(d, axis=1, keepdims=True)
        a, b = (s[:, 0] - cx) / fx, (s[:, 1] - cy) / fy
        if self.projection == "pinhole":
            if dist["model"] == "brown-conrady":
                a, b = _unbrown(a, b, dist["coeffs"])
            d = np.c_[a, b, np.ones(len(s))]
            return zero, d / np.linalg.norm(d, axis=1, keepdims=True)
        if self.projection == "equirectangular":
            return zero, np.c_[np.cos(b) * np.sin(a), np.sin(b), np.cos(b) * np.cos(a)]
        r = np.hypot(a, b)
        if dist["model"] == "kannala-brandt":
            theta = _kb_inverse(r, dist["coeffs"])
        else:
            theta = _fisheye_theta(self.projection, r)
        safe = np.where(r > 0, r, 1.0)
        st = np.sin(theta)
        return zero, np.c_[np.where(r > 0, st * a / safe, 0.0), np.where(r > 0, st * b / safe, 0.0), np.cos(theta)]

    # -- the working picture ---------------------------------------------------------------------------------

    def project(self, points) -> tuple[np.ndarray, np.ndarray]:
        """Working pixels of frame points, and whether the projection sees each (not yet whether it is in the
        picture: see ``in_picture``)."""
        P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        xc = (P - self.centre) @ self.R
        s, seen = self._sensor(xc)
        return _homog(self.A, s), seen

    def rays(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """Ray origins and unit directions, in the pose's frame, of working pixels."""
        s = _homog(np.linalg.inv(self.A), np.asarray(uv, dtype=np.float64).reshape(-1, 2))
        o, d = self._sensor_rays(s)
        return self.centre + o @ self.R.T, d @ self.R.T

    def in_picture(self, uv) -> np.ndarray:
        uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        w, h = self.size
        ok = (uv[:, 0] >= 0) & (uv[:, 0] <= w) & (uv[:, 1] >= 0) & (uv[:, 1] <= h)
        mask = self.doc["imageGeometry"].get("maskPx")
        if mask is not None:
            ok &= _inside(np.asarray(mask, dtype=np.float64), uv)
        return ok

    def effective_pinhole(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | str:
        """(K, R, centre) of the plain pinhole that draws the working picture, with the image operations'
        in-plane rotation folded into R; or why no pinhole holds this camera."""
        cal = self.calibration
        if self.projection != "pinhole":
            return f"a {self.projection} projection is not a pinhole"
        if cal["distortion"]["model"] != "none":
            return "distortion is not held by a pinhole"
        if any(op["op"] == "warp" for op in self.doc["imageGeometry"]["ops"]):
            return "a perspective warp is not held by a pinhole with this pose"
        (fx, fy), (cx, cy) = cal["focalPx"], cal["principalPx"]
        M = self.A @ np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        if np.linalg.det(M[:2, :2]) < 0:
            return "a mirrored picture is not held by a camera with a right-handed pose"
        # M[:2,:2] = K2 Q2 with K2 upper triangular, Q2 a rotation (RQ decomposition of a 2x2)
        k22 = float(np.linalg.norm(M[1, :2]))
        q2 = M[1, :2] / k22
        q1 = np.array([q2[1], -q2[0]])
        Q = np.eye(3)
        Q[0, :2], Q[1, :2] = q1, q2
        K = np.array([[M[0, :2] @ q1, M[0, :2] @ q2, M[0, 2]], [0.0, k22, M[1, 2]], [0.0, 0.0, 1.0]])
        return K, self.R @ Q.T, self.centre.copy()


# ---- projections ----------------------------------------------------------------------------------------------

#: a cubemap's faces along its 6 x 1 strip (cameras 1.3): (right, down, forward) in the camera frame
CUBE_FACES = np.array([
    [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]],      # front  +z
    [[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]],     # right  +x
    [[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]],    # back   -z
    [[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]],     # left   -x
    [[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]],     # up     -y
    [[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]],     # down   +y
])


def cube_face(xc: np.ndarray) -> np.ndarray:
    """The cubemap face each camera-frame point falls on: the one whose forward axis it is most along."""
    return np.argmax(xc @ CUBE_FACES[:, 2].T, axis=1)


def cube_on_face(xc: np.ndarray, k: np.ndarray, side: float, f, c) -> tuple[np.ndarray, np.ndarray]:
    """Sensor pixels of camera-frame points on cubemap faces ``k`` (each a 90 degree pinhole, face k's centre at
    c + (k side, 0)), and whether each lies in front of that face."""
    B = CUBE_FACES[k]
    q = np.einsum("ij,ij->i", xc, B[:, 2])
    seen = q > 0
    qs = np.where(seen, q, 1.0)
    u = c[0] + k * side + f[0] * np.einsum("ij,ij->i", xc, B[:, 0]) / qs
    v = c[1] + f[1] * np.einsum("ij,ij->i", xc, B[:, 1]) / qs
    return np.c_[u, v], seen


def _fisheye_r(projection: str, theta: np.ndarray) -> np.ndarray:
    if projection == "fisheye-equidistant":
        return theta
    if projection == "fisheye-equisolid":
        return 2 * np.sin(theta / 2)
    if projection == "fisheye-stereographic":
        return 2 * np.tan(theta / 2)
    return np.sin(np.minimum(theta, np.pi / 2))


def _fisheye_theta(projection: str, r: np.ndarray) -> np.ndarray:
    if projection == "fisheye-equidistant":
        return r
    if projection == "fisheye-equisolid":
        return 2 * np.arcsin(np.clip(r / 2, -1, 1))
    if projection == "fisheye-stereographic":
        return 2 * np.arctan(r / 2)
    return np.arcsin(np.clip(r, -1, 1))


def _brown(a, b, coeffs):
    k1, k2, p1, p2, k3 = coeffs
    r2 = a * a + b * b
    rad = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return (a * rad + 2 * p1 * a * b + p2 * (r2 + 2 * a * a),
            b * rad + p1 * (r2 + 2 * b * b) + 2 * p2 * a * b)


def _unbrown(a, b, coeffs, iterations: int = 20):
    """Newton on the 2x2 Jacobian of the Brown-Conrady map, from the distorted point."""
    x, y = a.copy(), b.copy()
    eps = 1e-7
    for _ in range(iterations):
        fx, fy = _brown(x, y, coeffs)
        ex, ey = fx - a, fy - b
        ax, ay = _brown(x + eps, y, coeffs)
        bx, by = _brown(x, y + eps, coeffs)
        j11, j21 = (ax - fx) / eps, (ay - fy) / eps
        j12, j22 = (bx - fx) / eps, (by - fy) / eps
        det = j11 * j22 - j12 * j21
        x = x - (j22 * ex - j12 * ey) / det
        y = y - (-j21 * ex + j11 * ey) / det
    return x, y


def _kb_inverse(r, coeffs, iterations: int = 30):
    k1, k2, k3, k4 = coeffs
    theta = r.copy()
    for _ in range(iterations):
        t2 = theta * theta
        f = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - r
        df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + t2 * 9 * k4)))
        theta = theta - f / df
    return theta


# ---- conventions at the edge ----------------------------------------------------------------------------------

def from_opencv_pixels(uv) -> np.ndarray:
    """OpenCV's pixels (the top-left pixel's centre at (0, 0)) into the corner convention: + 0.5."""
    return np.asarray(uv, dtype=np.float64) + 0.5


def to_opencv_pixels(uv) -> np.ndarray:
    return np.asarray(uv, dtype=np.float64) - 0.5
