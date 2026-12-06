"""Is a new picture another copy of one already in the survey? (survey 1.8, a source's `sameAs`)

A person's material often holds one photo several times: re-encoded or resized, cropped, or flipped left to right
by whoever curated it. A Codex trial (Heydar Aliyev Centre, 2026-12-06) held 93 files of fewer photos, and one
curated aerial was mirrored against its original; the trial before it had fitted the flipped one. Such copies are
one view of the building, never independent evidence, and a mirror means one of the two is flipped.

    relation = relate(new_grey, old_grey)   # None, or {"how", "diff", "cropPx"?}

Both pictures are compared as grey thumbnails (`thumbnail`), the larger side `THUMB_SIDE` pixels:

- **copy** and **mirror**: the same aspect (within `ASPECT_TOL`); at a common size the mean absolute grey
  difference is at most `COPY_DIFF` (0-255). A mirror is a copy once flipped left to right, and at least
  `MIRROR_RATIO` times closer flipped than not.
- **crop** (the new one is a part of the old) and **uncropped** (the old is a part of the new): the smaller,
  scaled over `CROP_SCALES` of the larger's width, matched by normalised correlation (`cv2.TM_CCOEFF_NORMED`)
  of at least `CROP_CORR`. `cropPx` is its box in the larger picture's own pixels; `diff` is 1 - the correlation.

Thumbnails are cached by the picture's sha256 under the system's temp folder, never in the survey.
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

THUMB_SIDE = 320
COPY_SIDE = 96
ASPECT_TOL = 0.02
COPY_DIFF = 6.0
MIRROR_RATIO = 3.0
CROP_CORR = 0.92
CROP_SCALES = tuple(round(0.15 + 0.05 * i, 2) for i in range(17))  # 0.15 .. 0.95 of the larger's width
MIN_TEMPLATE_PX = 24
_CACHE = Path(tempfile.gettempdir()) / "survey-thumbs"


def thumbnail(path: Path, sha256: str) -> tuple[np.ndarray, tuple[int, int]] | None:
    """The picture as grey, its larger side THUMB_SIDE, with its full size: (grey, (w, h)); None when unreadable."""
    import cv2

    cached = _CACHE / f"{sha256}.png"
    meta = _CACHE / f"{sha256}.size"
    if cached.is_file() and meta.is_file():
        grey = cv2.imread(str(cached), cv2.IMREAD_GRAYSCALE)
        if grey is not None:
            w, h = (int(v) for v in meta.read_text(encoding="utf-8").split())
            return grey, (w, h)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = THUMB_SIDE / max(w, h)
    grey = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    try:
        _CACHE.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cached), grey)
        meta.write_text(f"{w} {h}", encoding="utf-8")
    except OSError as exc:  # a cache that cannot be written only costs time
        logger.warning("[survey.relate] thumbnail cache not written (%s): %s", _CACHE, exc)
    return grey, (w, h)


def relate(new: tuple[np.ndarray, tuple[int, int]], old: tuple[np.ndarray, tuple[int, int]]) -> dict[str, Any] | None:
    """How `new` relates to `old` (each a `thumbnail`), or None."""
    same = _same_picture(new, old)
    if same is not None:
        return same
    crop = _part_of(new, old)
    if crop is not None:
        return {"how": "crop", **crop}
    whole = _part_of(old, new)
    if whole is not None:
        return {"how": "uncropped", **whole}
    return None


def _same_picture(new, old) -> dict[str, Any] | None:
    import cv2

    (a, (wa, ha)), (b, (wb, hb)) = new, old
    if abs(wa / ha - wb / hb) > ASPECT_TOL * (wb / hb):
        return None
    s = COPY_SIDE / max(wb, hb)
    size = (max(1, round(wb * s)), max(1, round(hb * s)))
    a = cv2.resize(a, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(b, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    d = float(np.mean(np.abs(a - b)))
    if d <= COPY_DIFF:
        return {"how": "copy", "diff": round(d, 2)}
    flipped = float(np.mean(np.abs(a[:, ::-1] - b)))
    if flipped <= COPY_DIFF and d >= MIRROR_RATIO * flipped:
        return {"how": "mirror", "diff": round(flipped, 2)}
    return None


def _part_of(small, big) -> dict[str, Any] | None:
    """`small` found inside `big`: {diff, cropPx} in big's own pixels, or None."""
    import cv2

    (g_small, _), (g_big, (w_big, h_big)) = small, big
    bh, bw = g_big.shape[:2]
    sh, sw = g_small.shape[:2]
    best = (-1.0, None, None)
    for f in CROP_SCALES:
        tw = round(bw * f)
        th = round(tw * sh / sw)
        if tw < MIN_TEMPLATE_PX or th < MIN_TEMPLATE_PX or th > bh or tw > bw:
            continue
        t = cv2.resize(g_small, (tw, th), interpolation=cv2.INTER_AREA)
        if float(t.std()) < 1.0:  # a flat template correlates with anything
            continue
        r = cv2.matchTemplate(g_big, t, cv2.TM_CCOEFF_NORMED)
        _lo, hi, _lo_at, at = cv2.minMaxLoc(r)
        if np.isfinite(hi) and hi > best[0]:
            best = (float(hi), at, (tw, th))
    corr, at, size = best
    if at is None or corr < CROP_CORR:
        return None
    k = w_big / bw  # thumbnail pixels to the big picture's own
    x0, y0 = at
    box = [round(x0 * k), round(y0 * k), min(w_big, round((x0 + size[0]) * k)), min(h_big, round((y0 + size[1]) * k))]
    return {"diff": round(1.0 - corr, 4), "cropPx": box}


__all__ = ["COPY_DIFF", "CROP_CORR", "MIRROR_RATIO", "relate", "thumbnail"]
