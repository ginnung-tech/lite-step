"""Photo front-end for printed markers (spec "Solving": front-ends only supply measurements and initial values).

Detects ArUco markers with sub-pixel corner refinement. A detection is one marker in one photo: its id and its
four corners in OpenCV pixels (the centre of the top-left pixel at (0, 0)), in ArUco's order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _cv2():
    import cv2
    return cv2


def detector(dictionary: str):
    cv2 = _cv2()
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 100
    params.cornerRefinementMinAccuracy = 0.001
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)


def detect(image_path: Path, dictionary: str, det=None) -> dict[int, np.ndarray]:
    """``{marker id: 4x2 corners}`` of one photo. A marker id seen twice in one photo is dropped (ambiguous)."""
    cv2 = _cv2()
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"could not read {image_path}")
    corners, ids, _ = (det or detector(dictionary)).detectMarkers(img)
    out: dict[int, np.ndarray] = {}
    dup = set()
    if ids is None:
        return out
    for c, i in zip(corners, ids.ravel()):
        i = int(i)
        if i in out:
            dup.add(i)
        out[i] = c.reshape(4, 2).astype(np.float64)
    for i in dup:
        del out[i]
    return out
