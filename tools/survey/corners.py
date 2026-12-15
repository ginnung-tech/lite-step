"""A corner from two edges (spec "Pixel evidence by source", B1): the crossing of two fitted edge lines.

The agent says which vertex is which corner of the model and roughly where it is: a ``corner`` feature in the
photo's trace (contract ``survey-trace`` 2.0), with the two stretches that run into it (``edges``). This tool
measures; it is never tuned during a run (``METHOD``; changing a setting is a new method and a new calibration).

Per stretch, once (two corners that share a stretch share its line):

1. The straight run of the stretch at the corner's end (all of it, for a straight stretch between two corners).
2. Along that run, leaving out ``END_PX`` at each end, the photo is read across the run every pixel, ``STRIP_PX``
   either side, in Lab. The edge's colour change is one direction in Lab along the whole edge (the body against
   the sky, the ground or another face); each sample's transition is the peak of the change along that direction
   and of the edge's polarity, to a fraction of a pixel (a parabola through the peak).
3. A line is fitted (total least squares), dropping points beyond ``DROPS_PX`` (5, then 2, then 1, then 0.8 px)
   from the line before.

Each corner is the crossing of its two lines. Its 2 x 2 covariance comes from the two line fits: each line's
(angle, offset) covariance is its residual scatter through the fit, widened for the points along an edge that move
together (one independent point per ``CORRELATION_PX``, the detected edge's length from the run-4 L7 photos, spec
A5). Corners that share an edge share that line's error, so the corners of one photo are one joint covariance
(2N x 2N) and enter the graph as one group (``add``: factor ``corner_group``).

Refused, and said why (``refused``): a corner whose two lines are nearly parallel (under ``MIN_ANGLE_DEG``), and
an edge with less than ``MIN_SUPPORT_PX`` of fitted support. A refused corner's hint enters as a typed point
instead (``tools.survey.parts.add_point``, a ``reprojection`` with the agent's point sigma), so ``add`` puts every
corner in the graph once, measured where it can be.

    python -m tools.survey corners --image photo-03.png --trace traces/photo-03.json --out o/
    python -m tools.survey corners --calibrate <render set> [<render set> ...]      # an L1 render set per seed

writes ``corners.json`` (each edge's line, its support and scatter; each corner's pixel, its move from the hint,
its sigma; the joint covariance in ``order``; what was refused and why) and ``corners-check.png``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

METHOD = "corner-1"
STRIP_PX = 6.0           # how far either side of the rough edge the transition is looked for
END_PX = 5.0             # left out at each end of an edge (the corner's own blur, another edge's)
SAMPLE_STEP_PX = 0.5     # across the edge
ALONG_STEP_PX = 1.0      # along the edge
BLUR_SIGMA_PX = 0.7      # the photo is smoothed this much before it is read (pixel noise, not the edge)
DROPS_PX = (5.0, 2.0, 1.0, 0.8)
MIN_POINTS = 5           # the fit stops dropping when fewer would be left
STRAIGHT_PX = 3.0        # a stretch's points within this of the chord are one straight run
MIN_SUPPORT_PX = 18.0
MIN_ANGLE_DEG = 15.0
KEEP_SHARE = 0.7         # an edge whose fit keeps fewer of its samples than this is not one line in the strip
NEAR_SHARE = 0.5         # a peak this share of the sample's strongest may be the edge
WEAK = 0.25              # a sample whose peak is below this share of the edge's median peak is not on the edge
CORRELATION_PX = 20.0    # detected points along one edge move together over about this length (spec A5)
SIGMA_FLOOR_PX = 0.05    # a line's scatter is never taken below this (a perfect synthetic edge has none)
CALIBRATION = Path(__file__).with_name("corner_calibration.json")


# -- one edge -------------------------------------------------------------------------------------------------------

def _lab(image) -> np.ndarray:
    from .edges import _read
    img = _read(image)
    img = cv2.GaussianBlur(img, (0, 0), BLUR_SIGMA_PX)
    return cv2.cvtColor(img, cv2.COLOR_BGR2Lab)


def straight_run(points, end: int) -> np.ndarray:
    """The stretch's straight run starting at its ``end`` (0: its first point, 1: its last): the points from that
    end on while every point between lies within ``STRAIGHT_PX`` of the chord. Returns [near end, far end]."""
    pts = np.asarray(points, dtype=np.float64)
    if end == 1:
        pts = pts[::-1]
    far = 1
    for k in range(2, len(pts)):
        a, b = pts[0], pts[k]
        d = b - a
        n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-9)
        if np.abs((pts[1:k] - a) @ n).max() > STRAIGHT_PX:
            break
        far = k
    return np.array([pts[0], pts[far]])


def _is_whole(points) -> bool:
    return len(straight_run(points, 0)) == 2 and np.allclose(straight_run(points, 0)[1], np.asarray(points)[-1])


def measure_edge(lab: np.ndarray, a, b) -> dict:
    """The photo's edge near the rough segment ``a`` - ``b``: the fitted line ``n . x = rho`` (``n`` unit), its
    (angle, rho) covariance, the points it was fitted to, its support (px along the line) and scatter. ``refused``
    with a reason when it cannot be measured."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 2 * END_PX + MIN_SUPPORT_PX:
        return {"refused": f"the edge is {length:.1f} px long; {2 * END_PX + MIN_SUPPORT_PX:g} px are needed"}
    t = d / length
    n0 = np.array([-t[1], t[0]])
    s = np.arange(END_PX, length - END_PX + 1e-9, ALONG_STEP_PX)
    ts = np.arange(-STRIP_PX - 1.0, STRIP_PX + 1.0 + 1e-9, SAMPLE_STEP_PX)
    at = a + s[:, None, None] * t + ts[None, :, None] * n0                       # S x T x 2
    mx, my = (at[..., 0] - 0.5).astype(np.float32), (at[..., 1] - 0.5).astype(np.float32)   # corner -> OpenCV sample
    prof = np.stack([cv2.remap(np.ascontiguousarray(lab[..., k]), mx, my, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE) for k in range(3)], axis=-1)  # S x T x 3
    D = np.gradient(prof, SAMPLE_STEP_PX, axis=1)                               # change across the edge
    inside = np.abs(ts) <= STRIP_PX
    mag = np.linalg.norm(D, axis=2) * inside
    strongest = D[np.arange(len(s)), np.argmax(mag, axis=1)]                    # S x 3
    w = np.linalg.svd(strongest, full_matrices=False)[2][0]                     # the edge's colour direction
    g = D @ w                                                                    # S x T, signed
    g = np.where(inside, g, 0.0)
    sign = 1.0 if np.maximum(g, 0).max(axis=1).sum() >= np.maximum(-g, 0).max(axis=1).sum() else -1.0
    g = sign * g
    # each sample's transition: of the peaks at least ``NEAR_SHARE`` of its strongest, the one nearest the rough
    # edge (a body over its own shadow has two edges of one polarity a few px apart; the trace says which)
    top = g.max(axis=1, keepdims=True)
    local = np.zeros_like(g, bool)
    local[:, 1:-1] = (g[:, 1:-1] >= g[:, :-2]) & (g[:, 1:-1] >= g[:, 2:]) & (g[:, 1:-1] >= NEAR_SHARE * top)
    k = np.argmin(np.where(local, np.abs(ts)[None, :], np.inf), axis=1)
    k = np.where(local.any(axis=1), k, np.argmax(g, axis=1))
    peak = g[np.arange(len(s)), k]
    ok = (k > 0) & (k < len(ts) - 1) & (peak > WEAK * max(float(np.median(peak)), 1e-9))
    kk = np.clip(k, 1, len(ts) - 2)
    rows = np.arange(len(s))
    y0, y1, y2 = g[rows, kk - 1], g[rows, kk], g[rows, kk + 1]
    den = y0 - 2 * y1 + y2
    frac = np.where(den < 0, 0.5 * (y0 - y2) / np.where(den < 0, den, -1.0), 0.0)
    off = ts[kk] + frac * SAMPLE_STEP_PX
    P = (a + s[:, None] * t + off[:, None] * n0)[ok]
    if len(P) < MIN_POINTS:
        return {"refused": f"{len(P)} points found along the edge; {MIN_POINTS} are needed"}
    n, rho = n0, float(n0 @ a)
    sel = np.ones(len(P), bool)
    for tol in DROPS_PX:
        s_ = np.abs(P @ n - rho) < tol
        if s_.sum() < MIN_POINTS:
            break
        sel = s_
        n, rho = _fit_line(P[sel])
        if n @ n0 < 0:
            n, rho = -n, -rho
    Q = P[sel]
    if len(Q) < KEEP_SHARE * len(s):
        return {"refused": f"the fit keeps {len(Q)} of {len(s)} samples along the edge: not one line within "
                           f"{STRIP_PX:g} px (two edges in the strip, or none)", "points": Q.tolist()}
    tang = np.array([n[1], -n[0]])
    support = float(np.ptp(Q @ tang))
    if support < MIN_SUPPORT_PX:
        return {"refused": f"{support:.1f} px of fitted support along the edge; {MIN_SUPPORT_PX:g} px are needed",
                "points": Q.tolist()}
    theta = math.atan2(n[1], n[0])
    r = Q @ n - rho
    m = len(Q)
    sigma = max(float(np.sqrt((r @ r) / max(m - 2, 1))), SIGMA_FLOOR_PX)
    # (angle, rho) covariance of the fit, widened for the points that move together along the edge
    dn = np.array([-math.sin(theta), math.cos(theta)])
    J = np.c_[Q @ dn, -np.ones(m)]
    cov = sigma ** 2 * np.linalg.inv(J.T @ J) * (m / max(2.0, support / CORRELATION_PX))
    return {"theta": theta, "rho": rho, "covariance": cov.tolist(), "points": Q.tolist(), "found": int(len(P)),
            "kept": int(m), "supportPx": round(support, 2), "sigmaPx": round(sigma, 4)}


def _fit_line(Q: np.ndarray) -> tuple[np.ndarray, float]:
    c = Q.mean(axis=0)
    v = np.linalg.svd(Q - c, full_matrices=False)[2]
    n = v[1]
    return n, float(n @ c)


def crossing(l1, l2) -> np.ndarray:
    """Where two lines (theta, rho) cross."""
    A = np.array([[math.cos(l1[0]), math.sin(l1[0])], [math.cos(l2[0]), math.sin(l2[0])]])
    return np.linalg.solve(A, np.array([l1[1], l2[1]]))


def _crossing_jacobian(l1, l2) -> np.ndarray:
    """d crossing / d (theta1, rho1, theta2, rho2), 2 x 4, by central differences."""
    x = np.array([*l1, *l2], float)
    J = np.zeros((2, 4))
    for i in range(4):
        h = np.zeros(4)
        h[i] = 1e-7
        J[:, i] = (crossing((x + h)[:2], (x + h)[2:]) - crossing((x - h)[:2], (x - h)[2:])) / 2e-7
    return J


def _angle_between(l1, l2) -> float:
    d = abs((l1[0] - l2[0] + math.pi / 2) % math.pi - math.pi / 2)     # 0..90 degrees between two lines
    return math.degrees(d)


# -- one photo --------------------------------------------------------------------------------------------------------

def measure(image, trace: dict) -> dict:
    """Every ``corner`` feature of a trace measured from its two stretches. Returns ``{method, photo, edges,
    corners, order, covariance, refused}``: ``corners`` the measured ones (``id``, ``px``, ``hint``, ``movePx``,
    ``sigmaPx`` its larger axis, ``edges``), ``covariance`` their joint 2N x 2N covariance in ``order`` (u, v per
    corner), ``refused`` each corner that was not measured and why, with its hint."""
    from .trace import read
    tr = read(trace)
    stretches = {st["id"]: st for p in tr["parts"] for st in p["stretches"]}
    lab = _lab(image)
    lines: dict = {}           # edge key -> measured line
    corners, refused = [], []
    for f in tr["features"]:
        if f["kind"] != "corner":
            continue
        hint = np.asarray(f["px"], float)
        keys, why = [], None
        for sid in f["edges"]:
            pts = np.asarray(stretches[sid]["points"], float)
            end = int(np.linalg.norm(pts[-1] - hint) < np.linalg.norm(pts[0] - hint))
            key = sid if _is_whole(pts) else f"{sid}@{'end' if end else 'start'}"
            if key not in lines:
                run = straight_run(pts, end)
                near = hint if np.linalg.norm(run[0] - hint) <= 3 * STRAIGHT_PX + END_PX else run[0]
                lines[key] = {"stretch": sid, "from": run[0].tolist(), "to": run[1].tolist(),
                              **measure_edge(lab, near if key != sid else run[0], run[1])}
            keys.append(key)
            if "refused" in lines[key]:
                why = f"edge {sid}: {lines[key]['refused']}"
        if why is None:
            l1 = (lines[keys[0]]["theta"], lines[keys[0]]["rho"])
            l2 = (lines[keys[1]]["theta"], lines[keys[1]]["rho"])
            ang = _angle_between(l1, l2)
            if ang < MIN_ANGLE_DEG:
                why = f"its edges are {ang:.1f} degrees apart: nearly parallel, under {MIN_ANGLE_DEG:g}"
        if why:
            refused.append({"id": f["id"], "why": why, "hint": hint.tolist(), "source": f.get("source", "agent")})
            continue
        px = crossing(l1, l2)
        corners.append({"id": f["id"], "px": px.tolist(), "hint": hint.tolist(),
                        "movePx": round(float(np.linalg.norm(px - hint)), 3), "edges": keys,
                        "angleDeg": round(ang, 2)})
    order = [c["id"] for c in corners]
    used = sorted({k for c in corners for k in c["edges"]})
    idx = {k: i for i, k in enumerate(used)}
    Sl = np.zeros((2 * len(used), 2 * len(used)))
    for k, i in idx.items():
        Sl[2 * i:2 * i + 2, 2 * i:2 * i + 2] = lines[k]["covariance"]
    J = np.zeros((2 * len(corners), 2 * len(used)))
    for j, c in enumerate(corners):
        k1, k2 = c["edges"]
        Jc = _crossing_jacobian((lines[k1]["theta"], lines[k1]["rho"]), (lines[k2]["theta"], lines[k2]["rho"]))
        J[2 * j:2 * j + 2, 2 * idx[k1]:2 * idx[k1] + 2] += Jc[:, :2]
        J[2 * j:2 * j + 2, 2 * idx[k2]:2 * idx[k2] + 2] += Jc[:, 2:]
    C = J @ Sl @ J.T
    for j, c in enumerate(corners):
        c["sigmaPx"] = round(float(np.sqrt(np.linalg.eigvalsh(C[2 * j:2 * j + 2, 2 * j:2 * j + 2])[-1])), 4)
    return {"method": METHOD, "photo": tr["photo"], "image": tr.get("image"), "edges": lines, "corners": corners,
            "order": order, "covariance": C.tolist(), "refused": refused}


def check_picture(image, measured: dict) -> np.ndarray:
    """The photo with each fitted edge (green, its kept points dots), each corner (a cross) and its hint (a ring),
    refused corners red: for the agent's own look."""
    from .edges import _read
    img = (np.clip(_read(image), 0, 1) * 255).astype(np.uint8).copy()
    for e in measured["edges"].values():
        for p in e.get("points", []):
            cv2.circle(img, (int(round(p[0])), int(round(p[1]))), 0, (0, 200, 0) if "refused" not in e else (0, 0, 255), -1)
    for c in measured["corners"]:
        u, v = c["px"]
        cv2.drawMarker(img, (int(round(u)), int(round(v))), (0, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
        h = c["hint"]
        cv2.circle(img, (int(round(h[0])), int(round(h[1]))), 6, (255, 200, 80), 1, cv2.LINE_AA)
        cv2.putText(img, c["id"], (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    for r in measured["refused"]:
        h = r["hint"]
        cv2.circle(img, (int(round(h[0])), int(round(h[1]))), 8, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(img, r["id"], (int(h[0]) + 8, int(h[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1,
                    cv2.LINE_AA)
    return img


def run(image, trace_file, out) -> dict:
    """Measure a trace file's corners; write ``corners.json`` and ``corners-check.png`` to ``out``."""
    res = measure(image, json.loads(Path(trace_file).read_text(encoding="utf-8")))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "corners.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    cv2.imwrite(str(out / "corners-check.png"), check_picture(image, res))
    return res


# -- into the graph ---------------------------------------------------------------------------------------------------

def calibration() -> dict | None:
    """The tool's calibration (``corner_calibration.json``), or None when there is none for ``METHOD``."""
    if not CALIBRATION.exists():
        return None
    cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    return cal if cal.get("method") == METHOD else None


def _group_fn(f):
    from tools.factorgraph import graph as G
    m = f.measurement
    uv = np.asarray(m["px"], dtype=np.float64)
    C = np.asarray(m["covariance"], dtype=np.float64)
    W = np.linalg.inv(np.linalg.cholesky(C))          # whitens: W C W^T = I
    K = f.K
    n = len(uv)

    def fn(vals, with_jac):
        (R, t), pts = vals[0], vals[1:]
        r = np.zeros(2 * n)
        Jc = np.zeros((2 * n, 6))
        Jp = []
        for i, p in enumerate(pts):
            e, J = G._reprojection_fn(K, uv[i])([(R, t), p], with_jac)
            r[2 * i:2 * i + 2] = e
            if with_jac:
                Jc[2 * i:2 * i + 2] = J[0]
                Jpi = np.zeros((2 * n, 3))
                Jpi[2 * i:2 * i + 2] = J[1]
                Jp.append(Jpi)
        if not with_jac:
            return W @ r, None
        return W @ r, [W @ Jc] + [W @ J for J in Jp]
    return fn


def register() -> None:
    """The factor type ``corner_group`` (safe to call again): the measured corners of one photo, one camera and a
    3D point node per corner, their pixels with their joint covariance. Its rows are whitened by that covariance
    (sigma 1) and are one group: the robust weight and the 99% gate act on the photo's corners together."""
    from tools.factorgraph import graph as G
    G.register_factor_type("corner_group", _group_fn, lambda f: 2 * len(f.measurement["px"]),
                           groups=lambda f: np.zeros(2 * len(f.measurement["px"]), dtype=np.int64))


def add(graph, measured: dict, *, camera: str, points: dict, K, trace_file: str, trace: dict | None = None,
        cal: dict | None = None) -> dict:
    """A photo's corners into the graph: the measured ones as one ``corner_group`` factor on ``camera`` and their
    point nodes (``points``: corner id -> node id), the refused ones as typed points (``parts.add_point``, the
    hint with its source's point sigma). Corners with no node in ``points`` are skipped and listed. The factor is
    ``uncalibrated`` until ``corner_calibration.json`` measures the tool. Returns what was added."""
    from tools.factorgraph import graph as G
    from . import parts
    register()
    own = calibration()
    ids = [c for c in measured["order"] if c in points]
    skipped = [c for c in measured["order"] + [r["id"] for r in measured["refused"]] if c not in points]
    out = {"group": None, "points": [], "skipped": skipped}
    if ids:
        idx = [measured["order"].index(c) for c in ids]
        sel = np.ravel([[2 * i, 2 * i + 1] for i in idx])
        C = np.asarray(measured["covariance"], float)[np.ix_(sel, sel)]
        widen = float(own["covarianceScale"]) if own and own.get("covarianceScale") else 1.0
        px = [measured["corners"][i]["px"] for i in idx]
        fid = f"corners/{measured.get('photo') or camera}"
        f = G.Factor(fid, "corner_group", [camera, *[points[c] for c in ids]],
                     {"corners": ids, "px": px, "covariance": (C * widen).tolist(), "method": METHOD}, 1.0,
                     f"{METHOD}: two fitted edge lines crossed; joint covariance from the line fits"
                     + (f" x {widen:g} ({CALIBRATION.name})" if own else " (not calibrated)"),
                     K=[list(map(float, r)) for r in np.asarray(K)], kernel="huber",
                     kind="measurement" if own and own.get("status") == "measured" else "uncalibrated",
                     derived_from=[trace_file, *ids])
        graph.add_factor(f)
        out["group"] = {"factor": fid, "corners": ids, "rows": 2 * len(ids)}
    feats = {f["id"]: f for f in (trace or {}).get("features", [])}
    for r in measured["refused"]:
        if r["id"] not in points:
            continue
        feat = feats.get(r["id"], {"id": r["id"], "kind": "corner", "px": r["hint"], "source": r.get("source", "agent")})
        f = parts.add_point(graph, feat, camera=camera, point=points[r["id"]], K=K, trace_file=trace_file, cal=cal)
        out["points"].append({"factor": f.id, "corner": r["id"], "why": r["why"]})
    return out


def as_group(measured: dict, points: dict | None = None) -> dict:
    """The measured corners as one ``groups`` entry of ``tools/factorgraph/observed.py``'s ``observations.json``
    (``points``: corner id -> point id there; default the corner's own id), its covariance widened by the
    calibration and its kind said."""
    own = calibration()
    widen = float(own["covarianceScale"]) if own and own.get("covarianceScale") else 1.0
    points = points or {}
    return {"photo": measured["photo"], "points": [points.get(c, c) for c in measured["order"]],
            "px": [c["px"] for c in measured["corners"]],
            "covariance": (np.asarray(measured["covariance"], float) * widen).tolist(), "method": METHOD,
            "kind": "measurement" if own and own.get("status") == "measured" else "uncalibrated",
            "source": f"{METHOD}" + (f", covariance x {widen:g} ({CALIBRATION.name})" if own else " (not calibrated)")}


# -- calibration against a render set's truth ------------------------------------------------------------------------

HINT_SD_PX = 2.0          # the simulated agent's corner hints and stretch ends (as the snap's rough trace)


def _box_corners(b) -> np.ndarray:
    lo, hi = np.asarray(b["min"], float), np.asarray(b["max"], float)
    return np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])


def box_silhouette(boxes, K, R, c, size, *, scale: int = 4) -> np.ndarray:
    """The boxes' outline in a photo, a polygon of pixels (N x 2), from their faces filled ``scale`` times finer."""
    w, h = size
    m = np.zeros((h * scale, w * scale), np.uint8)
    for b in boxes:
        q = (_box_corners(b) - c) @ R
        pix = q[:, :2] / q[:, 2:] * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]
        for face in ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)):
            cv2.fillPoly(m, [np.round(pix[list(face)] * scale - 0.5).astype(np.int32)], 1)
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    poly = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.5 * scale, True).reshape(-1, 2)
    return (poly + 0.5) / scale


def simulated_trace(photo: str, poly: np.ndarray, truth: dict, rng, *, match_px: float = 3.0) -> tuple[dict, dict]:
    """A rough agent trace of a polygon outline: a stretch per side (its ends off by ``HINT_SD_PX``) and a corner
    feature at each polygon vertex that is a true corner (within ``match_px`` of one in ``truth``, name -> px), its
    hint off by ``HINT_SD_PX``. Returns the trace and the true pixel of each hinted corner."""
    n = len(poly)
    ends = poly + rng.normal(0, HINT_SD_PX, poly.shape)
    stretches = [{"id": f"s{i}", "kind": "sky", "source": "agent", "points": [ends[i].tolist(), ends[(i + 1) % n].tolist()]}
                 for i in range(n)]
    names = list(truth)
    T = np.array([truth[k] for k in names])
    feats, true_px = [], {}
    for i, v in enumerate(poly):
        d = np.linalg.norm(T - v, axis=1)
        j = int(np.argmin(d))
        if d[j] > match_px or names[j] in true_px:
            continue
        feats.append({"id": names[j], "kind": "corner", "source": "agent",
                      "px": (T[j] + rng.normal(0, HINT_SD_PX, 2)).tolist(), "edges": [f"s{(i - 1) % n}", f"s{i}"]})
        true_px[names[j]] = T[j].tolist()
    return ({"version": "2.0", "photo": photo, "parts": [{"owner": "building", "closed": True, "stretches": stretches}],
             "features": feats}, true_px)


def calibrate(sets, *, seed: int = 0, log=print) -> dict:
    """The tool against L1 render sets' truth: per set and photo a simulated rough trace (``simulated_trace``), the
    corners measured, each against its true pixel. Returns the calibration (bias, sigma, outlier share, RMS, error
    over the tool's own sigma, and ``covarianceScale``: what makes that ratio honest)."""
    rng = np.random.default_rng(seed)
    errs, whit, refused, per_set = [], [], 0, []
    for d in map(Path, sets):
        scene = json.loads((d / "scene.json").read_text(encoding="utf-8"))
        boxes = scene["spec"]["boxes"]
        cams = json.loads((d / "cameras.json").read_text(encoding="utf-8"))
        X = {f"{b['id']}-{i}": p for b in boxes for i, p in enumerate(_box_corners(b))}
        e_set = []
        for cam in cams["cameras"]:
            K, R, c = np.asarray(cam["K"]), np.asarray(cam["R_project_cam"]), np.asarray(cam["centre"])
            q = (np.array(list(X.values())) - c) @ R
            pix = q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
            truth = {k: p.tolist() for k, p, z in zip(X, pix, q[:, 2]) if z > 0}
            poly = box_silhouette(boxes, K, R, c, cam["size"])
            tr, true_px = simulated_trace(cam["id"], poly, truth, rng)
            img = d / "renders" / cam["image"]
            res = measure(img if img.exists() else d / cam["image"], tr)
            refused += len(res["refused"])
            C = np.asarray(res["covariance"])
            for j, cn in enumerate(res["corners"]):
                e = np.asarray(cn["px"]) - true_px[cn["id"]]
                errs.append(e)
                e_set.append(e)
                L = np.linalg.cholesky(C[2 * j:2 * j + 2, 2 * j:2 * j + 2])
                whit.append(np.linalg.solve(L, e))
        e_set = np.asarray(e_set).reshape(-1, 2)
        per_set.append({"set": d.name, "corners": len(e_set),
                        "rmsPx": round(float(np.sqrt((e_set ** 2).sum(1).mean())), 4) if len(e_set) else None})
        log(f"corners: {d.name}: {per_set[-1]}")
    E = np.asarray(errs).reshape(-1, 2)
    Wt = np.asarray(whit).reshape(-1, 2)
    r = np.linalg.norm(E, axis=1)
    core = r < 1.0
    ratio = float(np.sqrt((Wt[core] ** 2).mean())) if core.any() else None   # per axis, outliers left to the gate
    return {"method": METHOD, "status": "measured", "from": [Path(s).name for s in sets],
            "simulatedTrace": {"hintSdPx": HINT_SD_PX, "stretchEndSdPx": HINT_SD_PX},
            "corners": int(len(E)), "refused": int(refused),
            "biasPx": [round(float(np.median(E[:, 0])), 4), round(float(np.median(E[:, 1])), 4)],
            "sigmaPx": round(float(1.4826 * np.median(np.abs(E - np.median(E, axis=0)))), 4),
            "rmsPx": round(float(np.sqrt((r ** 2).mean())), 4),
            "p95Px": round(float(np.percentile(r, 95)), 4),
            "outlierShare": round(float(np.mean(r > 1.0)), 4), "outlierPx": 1.0,
            "errorOverSigmaRms": round(ratio, 3) if ratio is not None else None,
            "covarianceScale": round(ratio ** 2, 3) if ratio is not None else None,
            "sets": per_set}
