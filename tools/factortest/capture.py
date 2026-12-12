"""Where the photos are taken from (README "A run"): sampled like a person, from a seed.

Eye height, a distance band around the subject, a look-at target with jitter and a little roll. A capture may
raise some of its photos (``high``: how many, and their eye height, as from a drone or a roof); they are spread
round the ring and the total stays ``photos``. A pose whose
image would not hold the whole subject (L0's board, L1's building) is drawn again, so every planned photo
sees all of it (L0 tests conventions, not coverage).
"""

from __future__ import annotations

import numpy as np

from tools.factorgraph import se3
from tools.factortest import scene as S


def intrinsics(image: dict) -> np.ndarray:
    """K in OpenCV's pixel convention (the centre of the top-left pixel is (0, 0)): the principal point is
    (w - 1) / 2, (h - 1) / 2. Godot's own pixel coordinates put that pixel's centre at (0.5, 0.5)."""
    w, h = image["width"], image["height"]
    fy = (h / 2.0) / np.tan(np.radians(image["fovY"]) / 2.0)
    return np.array([[fy, 0.0, (w - 1) / 2.0], [0.0, fy, (h - 1) / 2.0], [0.0, 0.0, 1.0]])


def plan(spec: dict, capture: str, seed: int) -> list[dict]:
    cfg = spec["capture"][capture]
    rng = np.random.default_rng(seed * 100 + int(capture[1:]))
    K = intrinsics(spec["image"])
    w, h = spec["image"]["width"], spec["image"]["height"]
    outline = S.subject_outline(spec, seed)
    middle = S.subject_middle(spec, seed)   # L0: the origin; L1: the blocks' middle (the figure beside them does not move it)
    n = cfg["photos"]
    high = cfg.get("high")
    raised = {int((k + 0.5) * n / high["photos"]) for k in range(high["photos"])} if high else set()
    cams = []
    for i in range(n):
        for _ in range(200):
            if cfg["azimuth"] == "around":
                az = 2 * np.pi * (i + rng.uniform(-0.3, 0.3)) / n
            else:
                az = rng.uniform(0, 2 * np.pi)
            d = rng.uniform(*cfg["distance"])
            eye = rng.uniform(*(high["eyeHeight"] if i in raised else cfg["eyeHeight"]))
            c = middle + np.array([d * np.cos(az), d * np.sin(az), eye])
            target = middle + np.array([*rng.normal(0.0, cfg["targetJitter"], 2), cfg.get("targetHeight", 0.0)])
            R = se3.look_at(c, target) @ se3.so3_exp([0.0, 0.0, np.radians(rng.normal(0.0, cfg["rollDeg"]))])
            uv, z = se3.project_points(K, R, c, outline)
            if (z > 0).all() and (uv[:, 0] > 5).all() and (uv[:, 0] < w - 6).all() \
                    and (uv[:, 1] > 5).all() and (uv[:, 1] < h - 6).all():
                cams.append({"id": f"{capture}-s{seed}-{i:02d}", "R": R, "c": c})
                break
        else:
            raise RuntimeError(f"capture {capture} seed {seed}: no pose {i} sees the whole subject")
    return cams
