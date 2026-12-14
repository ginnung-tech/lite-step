"""A photo's ``lens`` (contract camera-evidence 1.0) from its original's EXIF: the focal length in pixels of the
working image, the rule that gave it, and whether the original is the whole frame, a crop, or cannot tell.

One rule per photo, the first that applies:

1. ``spec-sheet``: ``FocalLength`` (mm) x the body's sensor pixels per mm from its spec sheet (``SENSORS``).
   Canon writes ``FocalPlaneXResolution`` from a nominal size: the 600D / T3i says 23.0 mm for 22.3, the 1D X
   37.1 mm for 36.0, so 3 % on the focal and on every distance.
2. ``focal-plane-resolution``: ``FocalLength`` x EXIF ``FocalPlaneXResolution`` (unit 2 inch, 3 cm).
3. ``35mm-equivalent``: ``FocalLengthIn35mmFilm`` over the original's diagonal (of 43.27 mm). Right only for the
   whole frame, resized: a cropped original makes it short (an ESB photo, a D750 crop of 3924 px of 6016, put its
   camera 520 m too close).

**Crop or resize** (``frame``), from the body's native pixels (``NATIVE``): ``full``; ``crop`` (the sides shrink by
different factors); ``crop-or-resize`` (one factor ``r``: the size cannot tell). Rules 1 and 2 hold for a crop (the
pixel pitch is kept); a resized original's focal is ``r`` times theirs (``ifResizedFocalPx``). Rule 3 is read as a
resize. Let evidence decide (``decided``); with none, say which reading was used.
"""

from __future__ import annotations

import math
from fractions import Fraction

#: body: (sensor width mm, native long side px), spec sheets
SENSORS = {
    "Canon EOS REBEL T3i": (22.3, 5184), "Canon EOS 600D": (22.3, 5184), "Canon EOS 7D": (22.3, 5184),
    "Canon EOS 6D": (35.8, 5472), "Canon EOS-1D X": (36.0, 5184), "NIKON D750": (35.9, 6016),
    "DMC-FZ200": (6.17, 4000),
}
#: body: native pixels (long, short), spec sheets
NATIVE = {
    "Canon EOS REBEL T3i": (5184, 3456), "Canon EOS 600D": (5184, 3456), "Canon EOS 7D": (5184, 3456),
    "Canon EOS 6D": (5472, 3648), "Canon EOS-1D X": (5184, 3456), "NIKON D750": (6016, 4016),
    "NIKON D600": (6016, 4016), "DMC-FZ200": (4000, 3000), "E-M1": (4608, 3456), "ILCE-7RM3": (7952, 5304),
    "Canon PowerShot ELPH 300 HS": (4000, 3000), "NIKON D200": (3872, 2592), "FinePix S5200": (2592, 1944),
    "DMC-ZS7": (4000, 3000), "EX-V8": (3264, 2448),
}


def _num(v) -> float:
    return float(Fraction(str(v)))


def frame(model: str, orig) -> tuple[str, float]:
    """``full``, ``crop``, ``crop-or-resize`` (with the factor) or ``unknown``."""
    if model not in NATIVE or not orig:
        return "unknown", 1.0
    n, o = sorted(NATIVE[model], reverse=True), sorted(orig, reverse=True)
    if [int(v) for v in o] == list(n):
        return "full", 1.0
    r = (o[0] / n[0], o[1] / n[1])
    if abs(r[0] - r[1]) > 0.01:
        return "crop", 1.0
    return "crop-or-resize", r[0]


def lens(exif: dict, orig, size) -> dict | None:
    """The ``lens`` entry, or None when the EXIF has no focal length (write ``lensMissing``)."""
    model = (exif.get("Model") or "").strip()
    scale = size[0] / orig[0]
    if "FocalLength" in exif and model in SENSORS:
        mm, px = SENSORS[model]
        f, rule = _num(exif["FocalLength"]) * px / mm, "spec-sheet"
        src = f"FocalLength {_num(exif['FocalLength']):g} mm, {model} sensor {mm} mm over {px} px (spec sheet)"
    elif "FocalLength" in exif and "FocalPlaneXResolution" in exif:
        per = {2: 25.4, 3: 10.0}[int(exif.get("FocalPlaneResolutionUnit", 2))]
        res = _num(exif["FocalPlaneXResolution"])
        f, rule = _num(exif["FocalLength"]) * res / per, "focal-plane-resolution"
        src = f"FocalLength {_num(exif['FocalLength']):g} mm x FocalPlaneXResolution {res:.1f}/" + (
            "inch" if per == 25.4 else "cm")
    elif exif.get("FocalLengthIn35mmFilm"):
        f35 = _num(exif["FocalLengthIn35mmFilm"])
        f, rule = f35 / math.hypot(36, 24) * math.hypot(*orig), "35mm-equivalent"
        src = f"35 mm equivalent {f35:g} mm over the original's diagonal"
    else:
        return None
    out = {"focalPx": round(f * scale, 1), "rule": rule, "source": src}
    kind, r = frame(model, orig)
    out["frame"] = kind
    if kind == "crop-or-resize":
        if rule == "35mm-equivalent":          # read as the whole frame resized: a crop would be longer by 1/r
            out.update(ifResizedFocalPx=out["focalPx"], read="resize")
        else:
            out.update(ifResizedFocalPx=round(f * r * scale, 1), read="crop")
    return out
