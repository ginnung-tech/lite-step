"""A photo's EXIF as contract ``cameras`` 1.0 readings: the calibration and the image geometry each reading of the
picture implies (spec "Camera representation and interoperability", adapters).

    readings = exif.readings(exif_dict, original_size=(3924, 2620), working_size=(1600, 1068))

A picture that may be a crop or a resize has two readings, each a candidate (the staged spec's choice "picture
interpretation"): never one chosen silently. Each reading holds a ``calibration`` (the body's sensor, the focal
length in sensor pixels) and an ``imageGeometry`` (sensor -> working picture), what it assumed and where each
number came from. The lens rules are ``tools/factorgraph/lenses.py``'s.

The orientation tag (1-8) is applied as image operations when ``oriented`` (the working pixels are already turned
upright, as a viewer shows them and as ``PIL.ImageOps.exif_transpose`` writes them).
"""

from __future__ import annotations

import math

from tools.factorgraph.lenses import NATIVE, SENSORS, _num, frame

#: EXIF orientation -> operations that turn the stored picture upright
ORIENTATION = {
    1: [],
    2: [{"op": "mirror", "axis": "left-right"}],
    3: [{"op": "rotate", "quarterTurnsClockwise": 2}],
    4: [{"op": "mirror", "axis": "top-bottom"}],
    5: [{"op": "mirror", "axis": "left-right"}, {"op": "rotate", "quarterTurnsClockwise": 3}],
    6: [{"op": "rotate", "quarterTurnsClockwise": 1}],
    7: [{"op": "mirror", "axis": "left-right"}, {"op": "rotate", "quarterTurnsClockwise": 1}],
    8: [{"op": "rotate", "quarterTurnsClockwise": 3}],
}


def _turned(size, ops) -> tuple[int, int]:
    w, h = size
    for op in ops:
        if op["op"] == "rotate" and op["quarterTurnsClockwise"] % 2:
            w, h = h, w
    return w, h


def _geometry(sensor, before: list, orientation: list, stored, working) -> dict:
    ops = list(before) + list(orientation)
    upright = _turned(stored, orientation)
    if tuple(working) != tuple(upright):
        ops.append({"op": "resize", "sizePx": [int(working[0]), int(working[1])]})
    return {"ops": ops, "sizePx": [int(working[0]), int(working[1])]}


def readings(exif: dict, original_size, working_size, *, oriented: bool = True) -> list[dict]:
    """Every reading the EXIF allows, most likely first. ``original_size``: the stored original's pixels as
    EXIF describes them (before orientation); ``working_size``: the picture the solve measures. Empty when the
    EXIF has no focal length."""
    model = (exif.get("Model") or "").strip()
    orig = (int(original_size[0]), int(original_size[1]))
    orientation = ORIENTATION.get(int(exif.get("Orientation", 1)), []) if oriented else []
    mm = _num(exif["FocalLength"]) if "FocalLength" in exif else None

    def cal(id_, sensor, f, source) -> dict:
        return {"id": id_, "projection": "pinhole", "sensorPx": [int(sensor[0]), int(sensor[1])],
                "focalPx": [f, f], "principalPx": [sensor[0] / 2.0, sensor[1] / 2.0],
                "distortion": {"model": "none", "coeffs": []}}, source

    out: list[dict] = []
    if mm is not None and model in SENSORS and model in NATIVE:
        sw_mm, long_px = SENSORS[model]
        nl, ns = NATIVE[model]
        native = (nl, ns) if orig[0] >= orig[1] else (ns, nl)
        f = mm * long_px / sw_mm
        c, src = cal(f"{model} {mm:g} mm", native, f,
                     f"FocalLength {mm:g} mm, {model} sensor {sw_mm} mm over {long_px} px (spec sheet)")
        kind, r = frame(model, orig)
        crop = [{"op": "crop", "originPx": [(native[0] - orig[0]) / 2.0, (native[1] - orig[1]) / 2.0],
                 "sizePx": list(orig)}]
        if kind == "full":
            out.append({"reading": "full", "calibration": c, "assumed": [],
                        "imageGeometry": _geometry(native, [], orientation, orig, working_size), "source": src})
        elif kind == "crop":
            out.append({"reading": "crop", "calibration": c, "assumed": ["the crop is centred"],
                        "imageGeometry": _geometry(native, crop, orientation, orig, working_size), "source": src})
        elif kind == "crop-or-resize":
            # the ESB lesson: a crop keeps the pixel pitch, so the crop reading comes first for spec-sheet focals
            out.append({"reading": "crop", "calibration": c, "assumed": ["the crop is centred"],
                        "imageGeometry": _geometry(native, crop, orientation, orig, working_size), "source": src})
            out.append({"reading": "resize", "calibration": c, "assumed": [],
                        "imageGeometry": _geometry(native, [{"op": "resize", "sizePx": list(orig)}], orientation,
                                                   orig, working_size), "source": src})
        else:
            out.append({"reading": "unknown", "calibration": c, "assumed": ["the original is the whole sensor"],
                        "imageGeometry": _geometry(native, [{"op": "resize", "sizePx": list(orig)}], orientation,
                                                   orig, working_size), "source": src})
        return out
    if mm is not None and "FocalPlaneXResolution" in exif:
        per = {2: 25.4, 3: 10.0}[int(exif.get("FocalPlaneResolutionUnit", 2))]
        res = _num(exif["FocalPlaneXResolution"])
        c, src = cal(f"{model or 'camera'} {mm:g} mm", orig, mm * res / per,
                     f"FocalLength {mm:g} mm x FocalPlaneXResolution {res:.1f} per {per} mm")
        return [{"reading": "pitch-kept", "calibration": c,
                 "assumed": ["FocalPlaneXResolution is the stored original's pitch"],
                 "imageGeometry": _geometry(orig, [], orientation, orig, working_size), "source": src}]
    if exif.get("FocalLengthIn35mmFilm"):
        f35 = _num(exif["FocalLengthIn35mmFilm"])
        c, src = cal(f"{model or 'camera'} {f35:g} mm (35 mm)", orig, f35 / math.hypot(36, 24) * math.hypot(*orig),
                     f"35 mm equivalent {f35:g} mm over the original's diagonal")
        return [{"reading": "whole-frame", "calibration": c,
                 "assumed": ["the original is the whole frame (a crop makes this focal length short)"],
                 "imageGeometry": _geometry(orig, [], orientation, orig, working_size), "source": src}]
    return out
