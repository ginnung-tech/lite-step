"""A simulated agent's traces of the tube scene, snapped for real: the trace-and-wriggle flow tested end to end.

For a render set (never a test's own seed) it writes, per photo, what an agent's ``trace.json`` and the snap's
``snapped.json`` would be: the body's visible parts (``p0`` tail .. ``pN`` head: each stretch of the length that
comes up out of the ground), each part's visible outline stretches with their true kind, traced roughly (as
``calibrate_snap`` does) and snapped with ``tools.survey.trace``. The closed outline per part is the part's true
projected shape (a perfect closed trace; the hull only needs it roughly). Then ``run`` carves the hull, seeds the
tube in the true part order and wriggles it, and scores the result against the truth.

    python tools/factortest/simulate_trace.py <render set> --out <folder> [--rounds N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.factortest import calibrate_snap as CS  # noqa: E402
from tools.survey import edges, hull, trace, wriggle  # noqa: E402
from tools.survey.tube import Tube  # noqa: E402


def parts_of(tube: Tube) -> list[tuple[float, float]]:
    """The stretches of the length that come up out of the ground: (s0, s1) each, tail to head."""
    sm = tube.sample()
    up = sm["c"][:, 2] + sm["r"] > 0.3
    out, start = [], None
    for k, u in enumerate(up):
        if u and start is None:
            start = sm["s"][k]
        if not u and start is not None:
            out.append((start, sm["s"][k]))
            start = None
    if start is not None:
        out.append((start, sm["s"][-1] + 1.5))
    return out


def _part_name(s: float, parts) -> str:
    for i, (a, b) in enumerate(parts):
        if a - 0.5 <= s <= b + 0.5:
            return f"p{i}"
    return ""


def part_masks(tube: Tube, parts, K, R, C, size) -> dict[str, np.ndarray]:
    """Each part's projected shape above the ground (filled triangles of the mesh)."""
    V, F = tube.mesh(step=1.0, ring=32)
    sm = tube.sample(1.0)
    n_ring = 32
    head = 5 if tube.caps[0] == "round" else 0
    w, h = size
    uv, z = (lambda x: ((x[:, :2] / x[:, 2:3]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]], x[:, 2]))((V - C) @ R.T)
    out = {f"p{i}": np.zeros((h, w), np.uint8) for i in range(len(parts))}
    for f in F:
        if (z[f] <= 0).any() or (V[f, 2] < 0).all():
            continue
        loop = min(f) // n_ring - head
        s = sm["s"][int(np.clip(loop, 0, len(sm["s"]) - 1))]
        name = _part_name(s, parts)
        if name:
            cv2.fillConvexPoly(out[name], np.round(uv[f]).astype(np.int32), 1)
    return out


def simulate(render_set: Path, seed: int = 0) -> tuple[dict, list[dict], list[str]]:
    rng = np.random.default_rng([62_000, seed])
    scene = json.loads((render_set / "scene.json").read_text(encoding="utf-8"))
    cams_j = json.loads((render_set / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    tube, sun = CS.truth_tube(scene), CS.sun_vector(scene)
    parts = parts_of(tube)
    cal = trace.calibration()
    cams, snapped = {}, []
    for cam in cams_j:
        K = np.asarray(cam["K"], float)
        R = np.asarray(cam["R_project_cam"], float).T
        C = np.asarray(cam["centre"], float)
        cams[cam["id"]] = (K, R, C)
        sil = tube.silhouette(K, R, C, image_size=tuple(cam["size"]))
        kinds = CS.classify(tube, sil, K, R, C, sun)
        at = render_set / cam["image"]
        img = edges._read(at if at.is_file() else render_set / "renders" / cam["image"])   # a kept truth set keeps them in renders/
        maps, feats = edges.edge_maps(img), edges.feature_stack(img)
        rows = []
        for run in CS.runs(sil, kinds):
            s_mid = float(np.median(np.clip(sil["s"][run["idx"]], 0, tube.length())))
            owner = _part_name(s_mid, parts)
            if not owner:
                continue
            pts, nrm = sil["px"][run["idx"]], sil["normal"][run["idx"]]
            res = trace.snap_points(maps, feats, img, CS.simulated_trace(pts, nrm, rng))
            c = cal["kinds"].get(run["kind"], {})
            for i in range(len(res["trace"])):
                if np.isfinite(res["offset"][i]):
                    rows.append({"owner": owner, "kind": run["kind"], "found": res["found"][i].tolist(),
                                 "offset": float(res["offset"][i]), "atBand": False,
                                 "sigmaPx": c.get("sigmaPx"), "inGraph": bool(c.get("inGraph"))})
        masks = part_masks(tube, parts, K, R, C, cam["size"])
        parts_out = []
        for name, m in masks.items():
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for c in cs:
                if len(c) >= 8:
                    parts_out.append({"owner": name, "closed": True, "outline": c[:, 0, :].astype(float).tolist()})
        snapped.append({"method": trace.SNAP_METHOD, "photo": cam["id"], "size": cam["size"], "points": rows,
                        "parts": parts_out, "features": [], "calibration": cal["kinds"]})
    return cams, snapped, [f"p{i}" for i in range(len(parts))]


def run(render_set: Path, out: Path, rounds: int = 3, perturb_cams: bool = True, oracle: bool = False) -> dict:
    """``oracle``: the evaluation framework's floor (spec "The two baselines"): the same snapped pixels, the true
    cameras, and the fit started from the true tube with each part's true span, so what is left is what these
    measurements allow when the model is known. Written as ``oracle-wriggle.json``."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cams, snapped, order = simulate(render_set)
    rng = np.random.default_rng(7)
    if perturb_cams and not oracle:                       # cameras as a first solve gives them: off by ~0.3 deg and ~1.5 m
        from tools.factorgraph import lm
        for k, (K, R, C) in list(cams.items()):
            Rwc, C2 = lm.retract("pose", (R.T, C), np.r_[rng.normal(0, np.radians(0.3), 3), rng.normal(0, 1.5, 3)])
            cams[k] = (K, Rwc.T, C2)
    scene = json.loads((render_set / "scene.json").read_text(encoding="utf-8"))
    truth = CS.truth_tube(scene)
    gp = hull.contacts(cams, snapped)
    hl = hull.carve(cams, snapped, hull.box(gp), voxel=1.0)
    seed, spans = hull.seed_tube(hl, order)
    if oracle:
        seed = truth
        spans = {f"p{i}": [float(a), float(b)] for i, (a, b) in enumerate(parts_of(truth))}
    t_seed = time.time() - t0
    prob = wriggle.Problem(wriggle.photos_from(cams, snapped), spans)
    res = wriggle.wriggle(prob, seed, max_rounds=rounds)
    fit = res["solution"]["tube"]

    def score(t: Tube) -> dict:
        V, F = t.mesh(step=1.0, ring=32)
        V = V[V[:, 2] > 0.05]
        d = truth.surface_distance(V)
        Vt, _ = truth.mesh(step=1.0, ring=32)
        Vt = Vt[Vt[:, 2] > 0.05]
        e = t.surface_distance(Vt)
        return {"modelToTruthMedianM": round(float(np.median(np.abs(d))), 3),
                "modelToTruthP95M": round(float(np.percentile(np.abs(d), 95)), 3),
                "truthToModelMedianM": round(float(np.median(np.abs(e))), 3),
                "truthWithin0.5m": round(float(np.mean(np.abs(e) < 0.5)), 3),
                "truthWithin1m": round(float(np.mean(np.abs(e) < 1.0)), 3)}
    report = {"seed": score(seed), "fit": score(fit), "seedSeconds": round(t_seed, 1), "spans": spans,
              "hullVoxels": int(len(hl["centres"])), "rounds": res["rounds"], "stopped": res["stopped"],
              "seconds": res["seconds"], "tube": fit.to_dict(), "seedTube": seed.to_dict()}
    (out / ("oracle-wriggle.json" if oracle else "simulated-wriggle.json")).write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("render_set", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args(argv)
    from tools.factortest.calibrate_snap import render_set
    out = Path(a.out).resolve()
    if out.is_file() or not out.parent.is_dir():
        raise SystemExit(f"the output is a folder whose parent exists: {out}")
    r = run(render_set(a.render_set), out, a.rounds)
    print(json.dumps({k: r[k] for k in ("seed", "fit", "stopped", "seconds", "seedSeconds", "hullVoxels")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
