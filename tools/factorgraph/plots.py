"""Vertical box-and-whisker plots of errors, drawn as pictures (OpenCV), for review slides and suite summaries.

Tukey's convention: the box spans Q1 to Q3 with a line at the median; each whisker reaches the furthest value
within 1.5 IQR of its quartile; values beyond are outliers, drawn as red dots. One axis per plot, starting at 0
(errors are magnitudes). An optional dashed limit line carries its own label. Every box is labelled under the
axis with its name and its count.
"""

from __future__ import annotations

import numpy as np

INK = (40, 40, 40)
MUTED = (120, 120, 120)
GRID = (225, 225, 225)
BOX = (150, 85, 30)        # dark blue (BGR)
BOX_FILL = (245, 236, 228)
CONTEXT = (170, 170, 170)  # a context box (e.g. "every other photo")
CONTEXT_FILL = (238, 238, 238)
OUTLIER = (40, 40, 220)    # red (BGR)
LIMIT = (0, 140, 230)      # orange (BGR)


def tukey(values) -> dict | None:
    v = np.sort(np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float))
    if not len(v):
        return None
    q1, med, q3 = (float(np.percentile(v, p)) for p in (25, 50, 75))
    iqr = q3 - q1
    lo_f, hi_f = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = v[(v >= lo_f) & (v <= hi_f)]
    return {"n": int(len(v)), "q1": q1, "median": med, "q3": q3,
            "low": float(inside.min()) if len(inside) else q1, "high": float(inside.max()) if len(inside) else q3,
            "outliers": [float(x) for x in v if x < lo_f or x > hi_f], "max": float(v.max())}


def _nice_top(x: float) -> float:
    if x <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if m * e >= x:
            return float(m * e)
    return float(10 * e)


def box_plot(groups: list[tuple[str, list]], *, title: str, unit: str, limit: float | None = None,
             limit_label: str | None = None, context: set[str] = frozenset(), size=(480, 360)) -> np.ndarray:
    """A BGR picture of one box per ``(label, values)``. Labels in ``context`` are drawn grey (for comparison).
    Empty groups are labelled "none"."""
    import cv2

    W, H = size
    img = np.full((H, W, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    stats = [(lab, tukey(vals)) for lab, vals in groups]
    top = max([s["max"] for _, s in stats if s] + ([limit * 1.15] if limit else []) + [1e-12])
    top = _nice_top(top * 1.05)
    left, right, ytop, ybot = 64, W - 14, 44, H - 54
    cv2.putText(img, title[:60], (10, 22), font, 0.55, INK, 1, cv2.LINE_AA)

    def y(v):
        return int(round(ybot - (v / top) * (ybot - ytop)))
    for i in range(5):
        v = top * i / 4
        yy = y(v)
        cv2.line(img, (left, yy), (right, yy), GRID, 1)
        lab = f"{v:.3g}"
        cv2.putText(img, lab, (left - 8 - 8 * len(lab), yy + 4), font, 0.4, MUTED, 1, cv2.LINE_AA)
    cv2.putText(img, unit, (8, ytop - 10), font, 0.4, MUTED, 1, cv2.LINE_AA)
    cv2.line(img, (left, ytop), (left, ybot), MUTED, 1)
    if limit is not None and limit <= top:
        yy = y(limit)
        for x0 in range(left, right, 10):
            cv2.line(img, (x0, yy), (min(x0 + 5, right), yy), LIMIT, 2)
        if limit_label:
            cv2.putText(img, limit_label, (right - 7 * len(limit_label) - 4, yy - 6), font, 0.4, LIMIT, 1,
                        cv2.LINE_AA)
    n = max(1, len(stats))
    slot = (right - left) / n
    bw = int(max(6, min(46, slot * 0.5)))
    for i, (lab, s) in enumerate(stats):
        cx = int(left + slot * (i + 0.5))
        ink, fill = (CONTEXT, CONTEXT_FILL) if lab in context else (BOX, BOX_FILL)
        short = lab if len(lab) <= max(3, int(slot / 7)) else lab[-max(3, int(slot / 7)):]
        cv2.putText(img, short, (cx - 4 * len(short), ybot + 18), font, 0.4, INK, 1, cv2.LINE_AA)
        if s is None:
            cv2.putText(img, "none", (cx - 16, ybot + 34), font, 0.35, MUTED, 1, cv2.LINE_AA)
            continue
        cv2.putText(img, f"n={s['n']}", (cx - 4 * len(f"n={s['n']}"), ybot + 34), font, 0.35, MUTED, 1,
                    cv2.LINE_AA)
        cv2.line(img, (cx, y(s["low"])), (cx, y(s["q1"])), ink, 2)
        cv2.line(img, (cx, y(s["q3"])), (cx, y(s["high"])), ink, 2)
        cv2.line(img, (cx - bw // 4, y(s["low"])), (cx + bw // 4, y(s["low"])), ink, 2)
        cv2.line(img, (cx - bw // 4, y(s["high"])), (cx + bw // 4, y(s["high"])), ink, 2)
        cv2.rectangle(img, (cx - bw // 2, y(s["q3"])), (cx + bw // 2, y(s["q1"])), fill, -1)
        cv2.rectangle(img, (cx - bw // 2, y(s["q3"])), (cx + bw // 2, y(s["q1"])), ink, 2)
        cv2.line(img, (cx - bw // 2, y(s["median"])), (cx + bw // 2, y(s["median"])), ink, 3)
        for o in s["outliers"]:
            cv2.circle(img, (cx, y(min(o, top))), 4, OUTLIER, -1, cv2.LINE_AA)
    return img
