"""Rotations and rigid transforms (numpy only).

Conventions (tools/factortest/README.md "Frames and conventions"):

- ``T_a_b`` maps points from frame b into frame a: ``p_a = R_a_b @ p_b + t_a_b``.
- Rotations live on SO(3); a perturbation is a rotation vector (the tangent space), applied on the left:
  ``R = exp(delta) @ R0``.
- The project frame is right-handed, Z up, metres. Godot's world is Y up; ``T_PROJECT_GODOT`` links them.
- A camera frame is OpenCV's: x right, y down, z forward. Godot's camera is x right, y up, looking along -Z, so
  ``R_cv = R_godot @ diag(1, -1, -1)``.
"""

from __future__ import annotations

import numpy as np

#: project = R @ godot: x stays, godot's -Z is project +Y (north), godot's +Y is project +Z (up)
R_PROJECT_GODOT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
#: a Godot camera basis times this is the OpenCV camera basis (both expressed in the same world)
GODOT_CAM_TO_CV = np.diag([1.0, -1.0, -1.0])


def hat(w) -> np.ndarray:
    x, y, z = np.asarray(w, dtype=np.float64)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def so3_exp(w) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    th = float(np.linalg.norm(w))
    K = hat(w)
    if th < 1e-9:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + np.sin(th) / th * K + (1.0 - np.cos(th)) / th**2 * K @ K


def so3_log(R) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2.0
    if np.pi - th < 1e-6:
        # near pi: the axis is the eigenvector of R with eigenvalue 1
        vals, vecs = np.linalg.eigh((R + R.T) / 2.0)
        axis = vecs[:, int(np.argmax(vals))]
        return axis * th
    return th / (2.0 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rotation_angle_deg(Ra, Rb) -> float:
    """The angle of ``Ra^T Rb``, in degrees."""
    return float(np.degrees(np.linalg.norm(so3_log(np.asarray(Ra).T @ np.asarray(Rb)))))


def godot_camera_to_project(basis_godot, origin_godot) -> tuple[np.ndarray, np.ndarray]:
    """A Godot Camera3D's global basis (columns x, y, z) and origin, as ``(R_project_cam, centre)`` with the
    camera frame in OpenCV's convention."""
    B = np.asarray(basis_godot, dtype=np.float64).reshape(3, 3)
    R = R_PROJECT_GODOT @ B @ GODOT_CAM_TO_CV
    return R, R_PROJECT_GODOT @ np.asarray(origin_godot, dtype=np.float64)


def project_to_godot(p) -> np.ndarray:
    return R_PROJECT_GODOT.T @ np.asarray(p, dtype=np.float64)


def project_points(K, R_project_cam, centre, points) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (corner convention, contract ``cameras``: x right, y down, the top-left pixel's centre at (0.5, 0.5)) and depths of project-frame
    points seen by a camera with pose ``(R_project_cam, centre)``. No distortion."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    Xc = (P - np.asarray(centre)) @ np.asarray(R_project_cam)  # = R^T (p - c), row-wise
    z = Xc[:, 2]
    uv = np.empty((len(P), 2))
    uv[:, 0] = K[0][0] * Xc[:, 0] / z + K[0][2]
    uv[:, 1] = K[1][1] * Xc[:, 1] / z + K[1][2]
    return uv, z


def umeyama(src, dst, with_scale: bool) -> tuple[float, np.ndarray, np.ndarray]:
    """``(s, R, t)`` minimising ``|dst - (s R src + t)|``: Umeyama 1991. Needs three non-collinear points."""
    X = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    Y = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    if len(X) < 3:
        raise ValueError("an alignment needs at least three points")
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    S = Yc.T @ Xc / len(X)
    U, D, Vt = np.linalg.svd(S)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1.0
    R = U @ E @ Vt
    var = float((Xc**2).sum() / len(X))
    s = float(np.trace(np.diag(D) @ E) / var) if with_scale else 1.0
    return s, R, my - s * R @ mx


def look_at(centre, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """``R_project_cam`` (OpenCV camera: z forward, y down) of a camera at ``centre`` looking at ``target``."""
    z = np.asarray(target, dtype=np.float64) - np.asarray(centre, dtype=np.float64)
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, dtype=np.float64))
    if np.linalg.norm(x) < 1e-9:
        raise ValueError("look_at: the view direction is parallel to up")
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)
