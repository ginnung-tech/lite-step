"""Calibrate the trace snap (``tools/survey/trace.py``, ``SNAP_METHOD``) per kind of edge, against the truth.

On factortest renders of the tube scene (never a test's own seed), the true outline is known exactly
(``tools.survey.tube.Tube.silhouette`` through the true cameras, with what lies just outside each point: the sky,
the ground, a shadow, another part of the body, or the ground the body touches). A rough agent trace is simulated
along each visible stretch (a vertex every ``VERTEX_PX`` px, each off by ``VERTEX_SD_PX`` and the stretch by
``SHIFT_SD_PX``, as a polyline drawn by eye is), snapped with the fixed method, and every found point's distance to
the true outline is the snap's error for that kind. Per kind it writes the bias (median, + outward from the body), the sigma (1.4826 x the
median absolute deviation), the share of outliers (beyond 3 sigma) and whether the kind may go into a factor graph
(``inGraph``: at least ``MIN_POINTS`` points, sigma at most ``MAX_SIGMA_PX``, outliers at most ``MAX_OUTLIERS``).
Each kind also gets ``sigmaLinePx`` and ``correlationPx`` (``tools.survey.sources.line_statistics``, one line per
stretch snapped), which ``sources`` reads in place of its own figures for the snap.

    python tools/factortest/calibrate_snap.py <render set> [<render set> ...] [--out tools/survey/snap_calibration.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.survey import edges, sources, trace  # noqa: E402
from tools.survey.tube import Tube  # noqa: E402

VERTEX_PX, VERTEX_SD_PX, SHIFT_SD_PX = 30.0, 3.0, 2.0
LOOK_OUT_PX = 4.0
MIN_RUN = 10
MIN_POINTS, MAX_SIGMA_PX, MAX_OUTLIERS = 200, 3.0, 0.2


def truth_tube(scene: dict) -> Tube:
    w = scene["tube"]
    cl, rad, arc = (np.asarray(w[k], float) for k in ("centreline", "radius", "arcM"))
    ctrl = cl[::4] if (len(cl) - 1) % 4 == 0 else np.vstack([cl[::4], cl[-1]])
    return Tube(ctrl, np.interp(np.linspace(0, arc[-1], int(arc[-1] / 2) + 1), arc, rad), ("open", "round"))


def sun_vector(scene: dict) -> np.ndarray:
    """Towards the sun, in the project frame (+Y has the compass bearing ``geo.headingDeg``)."""
    az = math.radians(scene["sun"]["azimuthDeg"] - scene["geo"]["headingDeg"])
    el = math.radians(scene["sun"]["elevationDeg"])
    return np.array([math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), math.sin(el)])


def _ray_hits(tube: Tube, O: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Whether rays ``O + t U`` (t > 0.05) enter the tube's sweep of spheres."""
    sm = tube.sample()
    c, r = sm["c"], sm["r"]
    O = np.atleast_2d(O)
    D = c[None, :, :] - O[:, None, :]
    b = np.einsum("nkj,nj->nk", D, U)
    d2 = np.einsum("nkj,nkj->nk", D, D) - b * b
    return ((d2 < r[None, :] ** 2) & (b > 0.05)).any(1)


def classify(tube: Tube, sil: dict, K, R, C, sun: np.ndarray) -> np.ndarray:
    """The kind of each outline point: what lies ``LOOK_OUT_PX`` px outside it."""
    kinds = np.array(["sky"] * len(sil["px"]), dtype=object)
    out_px = sil["px"] + LOOK_OUT_PX * sil["normal"]
    Kinv = np.linalg.inv(K)
    U = (np.c_[out_px, np.ones(len(out_px))] @ Kinv.T) @ R
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    body = np.zeros(len(U), bool)
    for i0 in range(0, len(U), 400):
        body[i0:i0 + 400] = _ray_hits(tube, np.repeat(C[None], len(U[i0:i0 + 400]), 0), U[i0:i0 + 400])
    down = U[:, 2] < 0
    G = C + U * (-C[2] / np.where(down, U[:, 2], -1))[:, None]
    shade = np.zeros(len(U), bool)
    idx = np.nonzero(down & ~body)[0]
    for i0 in range(0, len(idx), 400):
        j = idx[i0:i0 + 400]
        shade[j] = _ray_hits(tube, G[j] + [0, 0, 0.02], np.repeat(sun[None], len(j), 0))
    kinds[down & ~body] = "ground"
    kinds[shade & ~body] = "shadow"
    kinds[body] = "body"
    kinds[sil["contact"]] = "contact"
    return kinds


def runs(sil: dict, kinds: np.ndarray, gap_px: float = 6.0) -> list[dict]:
    """Visible outline points as stretches of one kind along one branch, in order."""
    out = []
    for br in np.unique(sil["branch"]):
        idx = np.nonzero((sil["branch"] == br) & sil["visible"])[0]
        if br in (2, 3):
            idx = np.sort(idx)
        else:
            idx = idx[np.argsort(sil["s"][idx])]
        cur = []
        for i in idx:
            if cur and (kinds[i] != kinds[cur[-1]] or np.linalg.norm(sil["px"][i] - sil["px"][cur[-1]]) > gap_px):
                out.append(cur)
                cur = []
            cur.append(i)
        out.append(cur)
    return [{"idx": np.asarray(r), "kind": str(kinds[r[0]])} for r in out if len(r) >= MIN_RUN]


def simulated_trace(pts: np.ndarray, normals: np.ndarray, rng) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    at = np.unique(np.r_[np.arange(0, s[-1], VERTEX_PX), s[-1]])
    V = np.stack([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])], 1)
    Nv = np.stack([np.interp(at, s, normals[:, 0]), np.interp(at, s, normals[:, 1])], 1)
    return V + rng.normal(0, VERTEX_SD_PX, V.shape) + rng.normal(0, SHIFT_SD_PX) * Nv


def along_normal_distance(found: np.ndarray, normal: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Signed distance along each found point's normal to a polyline (NaN where the normal line misses it)."""
    A, B = curve[:-1], curve[1:]
    E = B - A
    out = np.full(len(found), np.nan)
    for i, (f, n) in enumerate(zip(found, normal)):
        # f + t n = A + u E  ->  [n, -E] [t, u] = A - f
        det = n[0] * (-E[:, 1]) - n[1] * (-E[:, 0])
        ok = np.abs(det) > 1e-12
        rhs = A - f
        t = (rhs[:, 0] * (-E[:, 1]) - rhs[:, 1] * (-E[:, 0])) / np.where(ok, det, 1)
        u = (n[0] * rhs[:, 1] - n[1] * rhs[:, 0]) / np.where(ok, det, 1)
        good = ok & (u >= -1e-9) & (u <= 1 + 1e-9)
        if good.any():
            out[i] = t[good][np.argmin(np.abs(t[good]))]
    return -out          # + : along the normal, past the curve


def calibrate(render_sets: list[Path], seed: int = 0, method: str | None = None) -> dict:
    """``method``: ``trace.SNAP_METHOD`` (default) or the candidate ``trace.SCAN_METHOD`` (scanned from the true
    outside, as a trace whose body side is known)."""
    method = method or trace.SNAP_METHOD
    rng = np.random.default_rng([61_000, seed])
    lines: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    per_photo = []
    for rs in render_sets:
        scene = json.loads((rs / "scene.json").read_text(encoding="utf-8"))
        cams = json.loads((rs / "cameras.json").read_text(encoding="utf-8"))["cameras"]
        tube, sun = truth_tube(scene), sun_vector(scene)
        for cam in cams:
            K = np.asarray(cam["K"], float)
            R = np.asarray(cam["R_project_cam"], float).T
            C = np.asarray(cam["centre"], float)
            sil = tube.silhouette(K, R, C, image_size=tuple(cam["size"]))
            kinds = classify(tube, sil, K, R, C, sun)
            img = edges._read(rs / cam["image"])
            maps, feats = edges.edge_maps(img), edges.feature_stack(img)
            counts: dict[str, int] = {}
            for run in runs(sil, kinds):
                pts, nrm = sil["px"][run["idx"]], sil["normal"][run["idx"]]
                tr = simulated_trace(pts, nrm, rng)
                if method == trace.SCAN_METHOD:
                    N = trace._normals(trace._resample(tr, trace.STEP_PX, False), False)
                    near0 = np.argmin(np.linalg.norm(trace._resample(tr, trace.STEP_PX, False)[:, None, :]
                                                     - pts[None, :, :], axis=2), axis=1)
                    side = float(np.sign(np.median(np.einsum("ij,ij->i", N, nrm[near0]))))
                    res = trace.scan_points(img, tr, side)
                else:
                    res = trace.snap_points(maps, feats, img, tr)
                ok = np.isfinite(res["offset"])
                e = along_normal_distance(res["found"][ok], res["normal"][ok], pts)
                # + outward from the body: the trace's normal turned to the true outline's outward normal
                near = np.argmin(np.linalg.norm(res["found"][ok][:, None, :] - pts[None, :, :], axis=2), axis=1)
                e = e * np.sign(np.einsum("ij,ij->i", res["normal"][ok], nrm[near]) + 1e-12)
                finite = np.isfinite(e)
                lines.setdefault(run["kind"], []).append((res["found"][ok][finite], e[finite]))
                counts[run["kind"]] = counts.get(run["kind"], 0) + int(finite.sum())
            per_photo.append({"set": rs.name, "photo": cam["id"], "points": counts})
    return {"method": method,
            "settings": {"bandPx": trace.BAND_PX, "windowPx": trace.WINDOW_PX, "stepPx": trace.STEP_PX,
                         "maxJumpPx": trace.MAX_JUMP_PX},
            "simulatedTrace": {"vertexEveryPx": VERTEX_PX, "vertexSdPx": VERTEX_SD_PX, "shiftSdPx": SHIFT_SD_PX},
            "rule": {"minPoints": MIN_POINTS, "maxSigmaPx": MAX_SIGMA_PX, "maxOutlierShare": MAX_OUTLIERS},
            "from": [rs.name for rs in render_sets], "kinds": summarise(lines), "perPhoto": per_photo}


def summarise(lines: dict[str, list[tuple[np.ndarray, np.ndarray]]]) -> dict:
    """Per kind, from its lines (one per stretch snapped: the found points, N x 2 px in order, and their signed
    errors): the point figures of the whole kind, and the line's spread and correlation length
    (``sources.line_statistics``)."""
    kinds_out = {}
    for k, ls in sorted(lines.items()):
        ls = [(q, e) for q, e in ls if len(e)]
        if not ls:
            continue                     # stretches whose every snap failed: the kind stays "never measured"
        e = np.concatenate([x for _, x in ls])
        bias = float(np.median(e))
        sig = float(1.4826 * np.median(np.abs(e - bias))) if len(e) else float("nan")
        sig = max(sig, 0.1)
        outl = float(np.mean(np.abs(e - bias) > 3 * sig)) if len(e) else 1.0
        inl = np.abs(e - bias) <= 3 * sig
        kinds_out[k] = {"points": int(len(e)), "biasPx": round(bias, 3), "sigmaPx": round(sig, 3),
                        "outlierShare": round(outl, 4),
                        "rmsInliersPx": round(float(np.sqrt(np.mean((e[inl] - bias) ** 2))) if inl.any() else float("nan"), 3),
                        "p95AbsPx": round(float(np.percentile(np.abs(e), 95)), 3),
                        "inGraph": bool(len(e) >= MIN_POINTS and sig <= MAX_SIGMA_PX and outl <= MAX_OUTLIERS)}
        st = sources.line_statistics(ls)
        for key in ("sigmaLinePx", "correlationPx"):  # unmeasured (one line, no pair): sources keeps its own
            if st.get(key) is not None:
                kinds_out[k][key] = st[key]
    for k in trace.KINDS:
        kinds_out.setdefault(k, {"points": 0, "inGraph": False,
                                 "note": "never measured by the calibration" if k != "unsure" else "never measured"})
    return kinds_out


def render_set(path: Path) -> Path:
    """``path`` resolved, refused unless it is a render set (a folder with scene.json and cameras.json)."""
    p = Path(path).resolve()
    if not (p.is_dir() and (p / "scene.json").is_file() and (p / "cameras.json").is_file()):
        raise SystemExit(f"not a render set (a folder with scene.json and cameras.json): {p}")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sets", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=trace.CALIBRATION)
    ap.add_argument("--method", choices=(trace.SNAP_METHOD, trace.SCAN_METHOD), default=trace.SNAP_METHOD,
                    help="the snap to calibrate; a candidate goes to its own --out, never over the snap's file")
    a = ap.parse_args(argv)
    if a.method != trace.SNAP_METHOD and Path(a.out).resolve() == trace.CALIBRATION.resolve():
        raise SystemExit(f"--method {a.method} is a candidate: give it an --out of its own")
    cal = calibrate([render_set(p) for p in a.sets], method=a.method)
    out = Path(a.out).resolve()
    if out.suffix.lower() != ".json" or not out.parent.is_dir() or out.is_dir():
        raise SystemExit(f"the calibration goes to a .json file in an existing folder: {out}")
    out.write_text(json.dumps(cal, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(cal["kinds"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
