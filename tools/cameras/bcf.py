"""BCF viewpoints (the bcf-api's ``perspective_camera`` / ``orthogonal_camera``) to and from contract ``cameras`` 1.0.

    doc = bcf.read(viewpoint, image_size=(1920, 1080))             # a camera, the picture's size given
    out = bcf.write(doc, solution_ref="round-3/solve-7/c-1a2b")    # {"viewpoint", "lost"}
    bcf.is_our_export(viewpoint, known_refs)                        # a re-import is not new evidence

BCF holds a camera position, direction, up vector, a vertical field of view in degrees (perspective) or the picture's
height in metres (``view_to_world_scale``, orthogonal), and the aspect ratio. It has no principal point, no
distortion, no picture area and no uncertainty. An export writes the representable camera and lists what it lost;
its ``guid`` is derived from our ``solutionRef``, so a viewpoint we wrote is recognised when it comes back.
"""

from __future__ import annotations

import math
import uuid

import numpy as np

from tools.cameras.model import Camera

#: our namespace for viewpoint GUIDs derived from a solutionRef
NAMESPACE = uuid.UUID("6b1d9a52-3c1e-5f3a-9a77-0c2f8d1e4b60")


def solution_guid(solution_ref: str) -> str:
    return str(uuid.uuid5(NAMESPACE, solution_ref))


def is_our_export(viewpoint: dict, known_refs) -> bool:
    """True when ``viewpoint`` is one we exported for one of ``known_refs``: it is not new evidence. A person who
    moved it in a BCF viewer gave a new viewpoint (a new guid), entered as a person's camera."""
    return viewpoint.get("guid") in {solution_guid(r) for r in known_refs}


def _v(d: dict) -> np.ndarray:
    return np.array([float(d["x"]), float(d["y"]), float(d["z"])])


def _xyz(v) -> dict:
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _R(direction, up) -> np.ndarray:
    z = direction / np.linalg.norm(direction)
    up = up - (up @ z) * z
    if np.linalg.norm(up) < 1e-12:
        raise ValueError("the viewpoint's up vector is parallel to its direction")
    y = -up / np.linalg.norm(up)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def read(viewpoint: dict, image_size, *, frame: dict | None = None, cal_id: str = "bcf") -> dict:
    """The camera of a viewpoint, for a picture of ``image_size`` (BCF does not hold it; its aspect ratio, when
    given, must agree)."""
    w, h = int(image_size[0]), int(image_size[1])
    pc, oc = viewpoint.get("perspective_camera"), viewpoint.get("orthogonal_camera")
    if (pc is None) == (oc is None):
        raise ValueError("a viewpoint holds exactly one of perspective_camera and orthogonal_camera")
    cam = pc or oc
    aspect = cam.get("aspect_ratio")
    if aspect is not None and abs(float(aspect) - w / h) > 1e-3 * (w / h):
        raise ValueError(f"the viewpoint's aspect ratio {aspect} disagrees with the picture's {w}x{h}")
    R = _R(_v(cam["camera_direction"]), _v(cam["camera_up_vector"]))
    if pc is not None:
        fov = float(pc["field_of_view"])
        if not 0 < fov < 180:
            raise ValueError(f"field_of_view {fov} is not a vertical angle in degrees")
        f = (h / 2.0) / math.tan(math.radians(fov) / 2.0)
        cal = {"id": cal_id, "projection": "pinhole", "sensorPx": [w, h], "focalPx": [f, f],
               "principalPx": [w / 2.0, h / 2.0], "distortion": {"model": "none", "coeffs": []}}
    else:
        s = h / float(oc["view_to_world_scale"])
        cal = {"id": cal_id, "projection": "orthographic", "sensorPx": [w, h], "pixelsPerMetre": [s, s],
               "principalPx": [w / 2.0, h / 2.0], "distortion": {"model": "none", "coeffs": []}}
    doc = {"version": "1.0", "calibration": cal, "imageGeometry": {"ops": [], "sizePx": [w, h]},
           "pose": {"frame": frame or {"kind": "project"}, "R": R.tolist(),
                    "centreM": _v(cam["camera_view_point"]).tolist()}}
    Camera.from_doc(doc)
    return doc


def write(doc: dict, *, solution_ref: str | None = None) -> dict:
    """The representable BCF viewpoint of a camera, and ``lost``: each part of the camera BCF could not hold."""
    cam = Camera.from_doc(doc)
    lost: list[str] = []
    w, h = cam.size
    if "maskPx" in doc["imageGeometry"]:
        lost.append("the picture area (maskPx)")
    if cam.projection == "orthographic":
        if doc["imageGeometry"]["ops"]:
            raise ValueError("an orthographic camera with image operations is not exported to BCF yet")
        sx, sy = cam.calibration["pixelsPerMetre"]
        cx, cy = cam.calibration["principalPx"]
        if abs(sx - sy) > 1e-9 * sx:
            lost.append("unequal pixels per metre (BCF has one scale)")
        if abs(cx - w / 2) > 1e-9 or abs(cy - h / 2) > 1e-9:
            lost.append("an off-centre principal point")
        # BCF's view point is the picture's centre line: move the centre there
        centre = cam.centre + cam.R @ np.array([(w / 2 - cx) / sx, (h / 2 - cy) / sy, 0.0])
        body = {"orthogonal_camera": {"camera_view_point": _xyz(centre), "camera_direction": _xyz(cam.R[:, 2]),
                                      "camera_up_vector": _xyz(-cam.R[:, 1]), "view_to_world_scale": h / sy,
                                      "aspect_ratio": w / h}}
    else:
        eff = cam.effective_pinhole()
        if isinstance(eff, str):
            raise ValueError(f"BCF holds only a pinhole or an orthographic camera: {eff}")
        K, R, c = eff
        if abs(K[0, 0] - K[1, 1]) > 1e-6 * K[1, 1] or abs(K[0, 1]) > 1e-9:
            lost.append("non-square pixels (BCF has one field of view)")
        if abs(K[0, 2] - w / 2) > 1e-6 or abs(K[1, 2] - h / 2) > 1e-6:
            lost.append("an off-centre principal point")
        fov = math.degrees(2 * math.atan((h / 2.0) / K[1, 1]))
        body = {"perspective_camera": {"camera_view_point": _xyz(c), "camera_direction": _xyz(R[:, 2]),
                                       "camera_up_vector": _xyz(-R[:, 1]), "field_of_view": fov,
                                       "aspect_ratio": w / h}}
    if solution_ref:
        body["guid"] = solution_guid(solution_ref)
    else:
        lost.append("the solution reference (no solutionRef given: a re-import cannot be recognised)")
    lost.append("the camera's uncertainty and the evidence it rests on")
    return {"viewpoint": body, "lost": lost}
