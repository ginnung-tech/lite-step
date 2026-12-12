"""Pictures for people: the model drawn on their source, and where the two agree.

These are what a person is shown when they give a picture (Heimdal's duty to fit every picture and
show it back): their image with the model's lines on it, and the agreement map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BOTH = (80, 170, 60)  # BGR: green, model and source agree
MODEL_ONLY = (40, 40, 220)  # red
SOURCE_ONLY = (220, 120, 40)  # blue


def draw_polyline(img: np.ndarray, cam, world_points, colour=(0, 0, 255), thickness: int = 2) -> np.ndarray:
    """Draw world points (metres) as one polyline through `cam` onto `img` (BGR), in place; returns img."""
    import cv2

    px = cam.project(world_points)
    ok = np.all(np.isfinite(px), axis=1)
    if ok.sum() >= 2:
        cv2.polylines(img, [np.round(px[ok]).astype(np.int32)], False, colour, thickness, cv2.LINE_AA)
    return img


@dataclass(frozen=True)
class Agreement:
    image: np.ndarray  # BGR, white background
    model_within_px: float  # share of model pixels within `tol_px` of the source's structure
    source_within_px: float  # share of source structure within `tol_px` of the model


def agreement(source_mask: np.ndarray, model_mask: np.ndarray, tol_px: float = 2.0) -> Agreement:
    """Green where both, red model only, blue source only; and the two shares within `tol_px`."""
    import cv2

    img = np.full((*source_mask.shape, 3), 255, dtype=np.uint8)
    img[source_mask & model_mask] = BOTH
    img[model_mask & ~source_mask] = MODEL_ONLY
    img[source_mask & ~model_mask] = SOURCE_ONLY
    dt_src = cv2.distanceTransform((~source_mask).astype(np.uint8), cv2.DIST_L2, 3)
    dt_mod = cv2.distanceTransform((~model_mask).astype(np.uint8), cv2.DIST_L2, 3)
    m = float((dt_src[model_mask] <= tol_px).mean()) if model_mask.any() else 0.0
    s = float((dt_mod[source_mask] <= tol_px).mean()) if source_mask.any() else 0.0
    return Agreement(img, m, s)


#: the step, per channel (0-255), between neighbouring pixels that a viewer's background may change by: a sky's
#: gradient changes this little from pixel to pixel; a model's drawn edge or shading changes more
GRADIENT_STEP = 4


def background_mask(image_bgr: np.ndarray, background_bgr=None, tol: int = 24) -> np.ndarray:
    """Everything that is not the background of a viewer screenshot.

    The background is (a) every pixel within `tol` (summed over the channels) of the corners' median colour, or of
    `background_bgr` when given, and, with no `background_bgr`, (b) everything reached through steps of at most
    `GRADIENT_STEP` per channel from a corner whose colour another corner shares (within `tol`): a viewer's sky is a smooth gradient, never one
    colour. Datum's sky darkens below the horizon; compared with the corners alone its gradient crossed `tol`
    somewhere and drew an edge the model could not have, which held a right camera at 67 % outline (step 8 QA,
    2026-12-06; the flood gives 97 %, a wrong camera 15 %). (a) still holds background the flood cannot reach,
    such as sky seen through an arch.

    The picture is averaged over 3x3 pixels first: Datum's gradient is dithered, and near `tol` the dither is a
    checkerboard that the outline's closing fills into one block the size of the picture (the same QA: 0 %
    outline). A 1-px line of real contrast survives."""
    import cv2

    image_bgr = cv2.blur(image_bgr, (3, 3))
    given = background_bgr is not None
    h, w = image_bgr.shape[:2]
    corners_at = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    if not given:
        corners = np.array([image_bgr[y, x] for x, y in corners_at], dtype=np.int32)
        background_bgr = np.median(corners, axis=0)
    diff = np.abs(image_bgr.astype(np.int32) - np.asarray(background_bgr, dtype=np.int32)).sum(axis=2)
    background = diff <= tol
    if not given:
        reached = np.zeros((h + 2, w + 2), np.uint8)
        step = (GRADIENT_STEP,) * 3
        for i, (x, y) in enumerate(corners_at):
            # a corner another corner shares its colour with is background; a lone odd corner is likely the model
            paired = any(j != i and int(np.abs(corners[i] - corners[j]).sum()) <= tol for j in range(4))
            if paired and not reached[y + 1, x + 1]:
                cv2.floodFill(image_bgr, reached, (x, y), 0, step, step, 4 | cv2.FLOODFILL_MASK_ONLY | (1 << 8))
        background |= reached[1:-1, 1:-1].astype(bool)
    return ~background


#: the source's outline within this many px of the model's is the model's to explain (outline_agreement)
NEAR_PX = 25.0
MIN_NEAR_PX = 50


def outline(mask: np.ndarray, close_px: int = 31) -> np.ndarray:
    """The boundary of a mask against the background once its holes are closed (a lattice becomes its
    silhouette)."""
    import cv2

    k = max(3, int(close_px) | 1)
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    return cv2.morphologyEx(closed, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)


def outline_agreement(source_mask: np.ndarray, model_mask: np.ndarray, tol_px: float = 2.0,
                      close_px: int = 31, near_px: float | None = NEAR_PX) -> float:
    """Share of the SOURCE's outline within `tol_px` of the model's outline (both closed first), counting only the
    source's outline within `near_px` of the model's (None: all of it).

    The gate for photos of frame-filling structures: there `agreement().model_within_px` stays near 1 for a
    wrong pose, because almost any model pixel lands on some structure (m13 photo, 2026-11-25: 0.97-0.99 for
    wrong poses; this measure 0.53 and 0.61 wrong, 0.92 right). Only the outline near the model is the model's
    to explain: a photo's horizon, its picture edges and everything else on a wide textured ground are not (L5
    factor test, 2026-12-12: right cameras within 0.4 deg scored 8 to 52 % over the whole picture). A pose off by
    more than ``tol_px`` still fails: the source's outline next to the model is then the real edge, displaced.
    Less than ``MIN_NEAR_PX`` pixels of source outline near the model gives 0."""
    import cv2

    src, mod = outline(source_mask, close_px), outline(model_mask, close_px)
    if not src.any() or not mod.any():
        return 0.0
    dt = cv2.distanceTransform((~mod).astype(np.uint8), cv2.DIST_L2, 3)
    if near_px is not None:
        src = src & (dt <= near_px)
        if int(src.sum()) < MIN_NEAR_PX:
            return 0.0
    return float((dt[src] <= tol_px).mean())
