"""The horizon in a photo (spec "Pixel evidence by source", B3): the line where the ground's texture begins, near the
picture's left and right margins, which gives the camera's roll and pitch.

The method (``METHOD``, lifted from the L3 run; changing a setting is a new method and a new calibration):

1. In every column of the left and right margins (``MARGIN`` of the width each side, where a subject in the
   middle of the picture does not stand), the grey picture's change from one row to the next is read from the
   top. The sky is smooth; the ground is textured. The first row whose change exceeds ``THRESHOLD`` times the
   sky's own (the column's top quarter, at least ``MIN_DN``) and stays so for ``HOLD_PX`` rows is that column's
   horizon.
2. A line is fitted to the columns' rows, the columns more than ``DROP_PX`` off are dropped and it is fitted again.

The line is reported at the margins' middles (``ends``) and as an offset (their mean) and a tilt (half their
difference): the two errors the calibration measures apart, because they come from different things. The tilt is
the camera's roll; the offset holds its pitch, and in a scene whose ground ends (a test scene's ground is a square
of 120 m) it lies below the true horizon by an amount that depends on the photo. ``horizon_calibration.json``
(``python -m tools.survey horizon --calibrate <render sets>``, seeds 0 to 2) holds each one's bias and sigma.

Into the graph: ``add`` puts one ``horizon_line`` factor per photo on its camera (two rows: offset and tilt,
whitened by the calibration's sigmas, the bias taken off), through ``parts.horizon_error``. With no calibration the
factor is ``uncalibrated`` and the sigmas must be given with a reason.

    python -m tools.survey horizon --image photo-03.png --out o/         # horizon.json, horizon-check.png
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

METHOD = "horizon-1"
MARGIN = 0.12        # each side's share of the width read
THRESHOLD = 4.0      # times the sky's own row-to-row change
MIN_DN = 3.0         # the least change that counts as texture (0..255)
HOLD_PX = 1          # rows the change must hold (1: the first row where the ground begins)
DROP_PX = 6.0
MIN_COLUMNS = 20
MAX_RMS_PX = 3.0     # a fit whose kept columns scatter more than this is no horizon
CALIBRATION = Path(__file__).with_name("horizon_calibration.json")


def find(image) -> dict | None:
    """The horizon line of a picture (path or BGR array): ``{"ends": [[u, v], [u, v]], "offsetPx", "tilt",
    "columns", "kept", "rmsPx", "points"}``, or None with too few columns or a scatter over ``MAX_RMS_PX``."""
    from .edges import _read
    img = _read(image)
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) * 255.0
    h, w = grey.shape
    m = max(int(MARGIN * w), 2)
    cols = np.r_[0:m, w - m:w]
    d = np.abs(np.diff(grey[:, cols], axis=0))                     # (h-1) x columns
    sky = np.median(d[: h // 4], axis=0)
    thr = np.maximum(THRESHOLD * sky, MIN_DN)
    tex = d > thr[None, :]
    held = np.ones_like(tex)
    for k in range(HOLD_PX):
        held[: tex.shape[0] - k] &= tex[k:]
    held[tex.shape[0] - HOLD_PX + 1:] = False
    found = held.any(axis=0)
    rows = held.argmax(axis=0).astype(np.float64) + 1.0                # between the two rows of the first change (corner convention)
    u, v = cols[found].astype(np.float64) + 0.5, rows[found]          # column centres
    if len(u) < MIN_COLUMNS:
        return None
    a, b = np.polyfit(u, v, 1)
    keep = np.abs(v - (a * u + b)) < DROP_PX
    if keep.sum() < MIN_COLUMNS:
        return None
    a, b = np.polyfit(u[keep], v[keep], 1)
    r = v[keep] - (a * u[keep] + b)
    rms = float(np.sqrt(np.mean(r * r)))
    if rms > MAX_RMS_PX:
        return None
    ul, ur = m / 2.0, w - m / 2.0
    ends = [[ul, a * ul + b], [ur, a * ur + b]]
    return {"method": METHOD, "ends": ends, "offsetPx": (ends[0][1] + ends[1][1]) / 2,
            "tilt": (ends[1][1] - ends[0][1]) / 2, "slope": float(a), "columns": int(len(u)),
            "kept": int(keep.sum()), "rmsPx": round(rms, 3),
            "points": np.c_[u[keep], v[keep]].round(2).tolist(), "size": [w, h]}


def errors(found: dict, R, c, K) -> tuple[float, float]:
    """The found line's offset and tilt errors (px, positive down) against a camera's true horizon (flat ground)."""
    from .parts import horizon_error
    e = horizon_error(R, c, K, np.asarray(found["ends"]))
    return float(-(e[0] + e[1]) / 2), float(-(e[1] - e[0]) / 2)


def check_picture(image, found: dict | None) -> np.ndarray:
    from .edges import _read
    img = (np.clip(_read(image), 0, 1) * 255).astype(np.uint8).copy()
    if found:
        for p in found["points"]:
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), 1, (0, 200, 255), -1)
        (u0, v0), (u1, v1) = found["ends"]
        w = found["size"][0]
        a = found["slope"]
        cv2.line(img, (0, int(round(v0 - a * u0))), (w - 1, int(round(v0 + a * (w - 1 - u0)))), (0, 255, 0), 1,
                 cv2.LINE_AA)
    return img


def run(image, out) -> dict | None:
    res = find(image)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "horizon.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    cv2.imwrite(str(out / "horizon-check.png"), check_picture(image, res))
    return res


GROUNDS = ("endless", "ends")


def calibration(ground: str = "endless") -> dict | None:
    """The calibration for a kind of ground: ``endless`` (the found line is the horizon itself: the sea, a plain,
    the tube scene) or ``ends`` (the ground stops at a distance and the line is its far edge, below the horizon by
    an amount the photo's height and distance set: the 120 m ground of the L1 and L3 scenes). None without one."""
    if ground not in GROUNDS:
        raise ValueError(f"ground is one of {GROUNDS}, not {ground!r}")
    if not CALIBRATION.exists():
        return None
    cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if cal.get("method") != METHOD:
        return None
    return (cal.get("grounds") or {}).get(ground)


def _line_fn(f):
    from tools.factorgraph import graph as G
    from .parts import horizon_error
    m = f.measurement
    ends = np.asarray(m["ends"], dtype=np.float64)
    bias = np.array([m.get("offsetBiasPx", 0.0), m.get("tiltBiasPx", 0.0)])
    K = f.K

    def err(vals):
        R, c = vals[0]
        e = -horizon_error(R, c, K, ends)                     # found minus true, px, down
        return np.array([(e[0] + e[1]) / 2, (e[1] - e[0]) / 2]) - bias
    return G.numeric_factor(err, ("camera_pose",))


def register() -> None:
    """The factor type ``horizon_line``: a photo's horizon as an offset and a tilt (px), node: its camera."""
    from tools.factorgraph import graph as G
    G.register_factor_type("horizon_line", _line_fn, 2)


def add(graph, found: dict, *, camera: str, K, photo: str, ground: str = "endless", sigma: dict | None = None,
        sigma_reason: str | None = None):
    """A photo's horizon (``find``) into the graph: one ``horizon_line`` factor on ``camera``, the calibration's
    biases taken off and its sigmas (``offsetSigmaPx``, ``tiltSigmaPx``) used, or ``sigma`` (the same two) with a
    reason. ``ground``: which calibration (``calibration``): say what the photo shows. ``measurement`` when
    calibrated and not overridden, else ``uncalibrated``."""
    from tools.factorgraph import graph as G
    register()
    cal = calibration(ground)
    if sigma:
        if not (isinstance(sigma_reason, str) and sigma_reason.strip()):
            raise ValueError("a horizon sigma set by the agent needs its reason")
    elif cal is None:
        raise ValueError("no horizon calibration: give sigma={offsetSigmaPx, tiltSigmaPx} and a reason")
    s = sigma or {k: cal[k] for k in ("offsetSigmaPx", "tiltSigmaPx")}
    f = G.Factor(f"horizon/{photo}", "horizon_line", [camera],
                 {"ends": found["ends"], "offsetBiasPx": cal["offsetBiasPx"] if cal and not sigma else 0.0,
                  "tiltBiasPx": cal["tiltBiasPx"] if cal and not sigma else 0.0, "method": METHOD,
                  "sigmaFrom": "agent" if sigma else "calibration", **({"sigmaReason": sigma_reason} if sigma else {})},
                 [float(s["offsetSigmaPx"]), float(s["tiltSigmaPx"])],
                 f"{METHOD}: " + (f"set by the agent: {sigma_reason}" if sigma else f"{CALIBRATION.name} ({ground})"),
                 K=[list(map(float, r)) for r in np.asarray(K)], kernel="huber",
                 kind="uncalibrated" if sigma or cal is None else "measurement", derived_from=[photo])
    graph.add_factor(f)
    return f


def calibrate(sets, log=print) -> dict:
    """The tool against render sets' true cameras: per photo the found line's offset and tilt errors. Per error:
    the bias (median), the sigma (1.4826 x MAD, after the bias) and the share beyond three sigmas; how many photos
    gave no horizon."""
    off, tilt, missing, per = [], [], 0, []
    for d in map(Path, sets):
        cams = json.loads((d / "cameras.json").read_text(encoding="utf-8"))
        o_set = []
        for cam in cams["cameras"]:
            img = d / "renders" / cam["image"]
            img = img if img.exists() else d / cam["image"]
            res = find(img)
            if res is None:
                missing += 1
                continue
            eo, et = errors(res, np.asarray(cam["R_project_cam"]), np.asarray(cam["centre"]), np.asarray(cam["K"]))
            off.append(eo)
            tilt.append(et)
            o_set.append((round(eo, 2), round(et, 2)))
        per.append({"set": d.name, "errors": o_set})
        log(f"horizon: {d.name}: {o_set}")
    out = {"method": METHOD, "status": "measured", "from": [Path(s).name for s in sets], "photos": len(off),
           "noHorizon": missing}
    for name, e in (("offset", np.asarray(off)), ("tilt", np.asarray(tilt))):
        if not len(e):
            continue
        b = float(np.median(e))
        s = max(float(1.4826 * np.median(np.abs(e - b))), 0.05)
        out[f"{name}BiasPx"] = round(b, 3)
        out[f"{name}SigmaPx"] = round(s, 3)
        out[f"{name}OutlierShare"] = round(float(np.mean(np.abs(e - b) > 3 * s)), 4)
    out["sets"] = per
    return out
