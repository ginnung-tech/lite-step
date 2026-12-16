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


# -- the photo's time (camera-evidence 1.2 ``taken``; spec "Time evidence") ---------------------------------------

#: makes whose bodies set their clock from the network
PHONE_MAKES = ("apple", "google", "samsung", "huawei", "xiaomi", "oneplus", "oppo", "vivo", "motorola", "sony mobile",
               "nokia", "honor", "realme")
#: session change points: a gap of more than a day, a GPS move of more than 100 km
SESSION_GAP_S = 86400.0
TRAVEL_KM = 100.0


def _exif_time(v: str) -> str:
    d, t = str(v).strip().split(" ", 1)
    return f"{d.replace(':', '-')}T{t.strip()}"


def _gps_time(stamp) -> str:
    if isinstance(stamp, str):
        h, m, s = (float(x) for x in stamp.replace(" ", "").split(":"))
    else:
        h, m, s = (_num(x) for x in stamp)
    whole = int(math.floor(s))
    frac = s - whole
    out = f"{int(h):02d}:{int(m):02d}:{whole:02d}"
    return out + (f"{frac:.3f}"[1:] if frac > 1e-9 else "")


def taken(exif: dict, *, session: str = "s1") -> dict | None:
    """The photo's ``taken`` (camera-evidence 1.2), or None without ``DateTimeOriginal``: the camera's clock as
    read, the offset it claimed and where that came from, the GPS time, the kind of clock and the body."""
    from datetime import datetime, timedelta

    if not exif.get("DateTimeOriginal"):
        return None
    local = _exif_time(exif["DateTimeOriginal"])
    sub = str(exif.get("SubSecTimeOriginal") or "").strip()
    if sub.isdigit():
        local += "." + sub
    read = ["DateTimeOriginal"] + (["SubSecTimeOriginal"] if sub.isdigit() else [])
    out: dict = {"local": local}
    utc = None
    if exif.get("GPSDateStamp") and exif.get("GPSTimeStamp") is not None:
        utc = f"{str(exif['GPSDateStamp']).replace(':', '-')}T{_gps_time(exif['GPSTimeStamp'])}Z"
        out["utc"] = utc
        read += ["GPSDateStamp", "GPSTimeStamp"]
    off = str(exif.get("OffsetTimeOriginal") or "").strip()
    if len(off) == 6 and off[0] in "+-" and off[3] == ":":
        out.update(offset=off, offsetFrom="exif")
        read.append("OffsetTimeOriginal")
    elif utc is not None:
        lt = datetime.fromisoformat(local.split(".")[0])
        ut = datetime.fromisoformat(utc[:19])
        q = round((lt - ut) / timedelta(minutes=15))
        sign = "+" if q >= 0 else "-"
        out.update(offset=f"{sign}{abs(q) // 4:02d}:{abs(q) % 4 * 15:02d}", offsetFrom="gps")
    else:
        out["offsetFrom"] = "assumed"
    make = str(exif.get("Make") or "").strip()
    model = str(exif.get("Model") or "").strip()
    software = str(exif.get("Software") or "").lower()
    if make.lower().startswith(PHONE_MAKES) or "ios" in software or "android" in software:
        out["clock"] = "phone"
    elif make:
        out["clock"] = "camera"
    else:
        out["clock"] = "unknown"
    serial = str(exif.get("BodySerialNumber") or "").strip()
    out["body"] = " ".join(x for x in (make, model, f"#{serial}" if serial else "") if x) or "unknown body"
    out["session"] = session
    out["source"] = "EXIF " + ", ".join(read) + (f"; {make} {model}".rstrip() if make or model else "")
    return out


def _seconds(t: dict) -> float:
    from datetime import datetime

    return datetime.fromisoformat(t["local"]).timestamp()


def _km(a, b) -> float:
    la1, lo1, la2, lo2 = (math.radians(x) for x in (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(min(1.0, h)))


def sessions(photos: dict, *, gps: dict | None = None) -> list[dict]:
    """Split each body's photos (``{photo id: taken}``, the ids in shooting order: file numbers) into sessions at
    the change points, write each photo's ``session`` into its ``taken``, and return the ``sessions`` list
    (camera-evidence 1.2). ``gps``: ``{photo id: (lat, lon)}`` where a photo has a position."""
    gps = gps or {}
    out = []
    bodies: dict = {}
    for pid, t in photos.items():
        bodies.setdefault(t["body"], []).append(pid)
    for b, (body, ids) in enumerate(bodies.items()):
        cur, last = None, None
        for pid in ids:
            t = photos[pid]
            why = None
            if last is None:
                why = ("first", "the body's first photo")
            else:
                lt = photos[last]
                dt = _seconds(t) - _seconds(lt)
                if dt < 0:
                    why = ("reset", f"its clock reads {-dt:.0f} s before {last}'s, which was shot earlier")
                elif dt > SESSION_GAP_S:
                    why = ("gap", f"{dt / 3600:.1f} h after {last}")
                elif t.get("offset") != lt.get("offset") and t["offsetFrom"] != "assumed" \
                        and lt["offsetFrom"] != "assumed":
                    why = ("offset-change", f"its offset {t.get('offset')} after {lt.get('offset')}")
                elif pid in gps and last in gps and _km(gps[pid], gps[last]) > TRAVEL_KM:
                    why = ("travel", f"{_km(gps[pid], gps[last]):.0f} km from {last}")
            if why is not None:
                cur = {"id": f"b{b + 1}s{sum(1 for s in out if s['body'] == body) + 1}", "body": body, "photos": [],
                       "startsBecause": why[0], "why": why[1]}
                out.append(cur)
            cur["photos"].append(pid)
            t["session"] = cur["id"]
            last = pid
    return out
