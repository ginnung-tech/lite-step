"""The trace-and-wriggle flow for a curved body, as commands: seed a tube from the traces, wriggle it, review it.

    python -m tools.survey trace   --image P --trace T.json --out DIR                    (tools.survey.trace)
    python -m tools.survey seed    --cameras CAMS.json --snapped DIR [--evidence E.json] --order tail,...,head --out seed.json
    python -m tools.survey wriggle --cameras CAMS.json --snapped DIR [--evidence E.json] --tube seed.json --out DIR
    python -m tools.survey wriggle-deck --wriggle DIR --evidence E.json --ifc output.ifc --refs NAME --deck DIR

**Cameras** (``CAMS.json``) are the solved cameras: ``{"photo-01": {"R": world-to-camera 3 x 3 (OpenCV), "centre":
[x, y, z], "K": 3 x 3 (or from --evidence), "sigmaRotDeg": .., "sigmaPosM": ..}, ...}``, at the top level or under
``cameras``; a factor graph's ``result.json`` has this shape. The sigmas are the pose's own (from its solve); the
wriggle holds the cameras (an outline cannot place a camera; see ``tools.survey.wriggle``); ``--refine-cameras``
refines them with the shape under those sigmas, for an experiment only.

**Snapped traces**: ``--snapped`` is a folder holding ``<photo>/snapped.json`` (what ``trace`` wrote), or a comma
list of files.

``seed`` writes the tube (``tools.survey.tube.Tube.to_dict``), each owner's span of its length, the ground contacts
and the hull's size. ``wriggle`` writes ``wriggle.json`` (the tube, the refined cameras, every round, why it
stopped, the shape's sigmas, per photo and per part the residuals) and ``review.json`` (per photo: every measured
point's found pixel lifted onto the model, its residual in px, its kind and owner). ``wriggle-deck`` turns those into
a duck presentation (Datum draws the model's own outline and the measured edges in 3D; the box plot and labels
stand on the screen).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import hull, trace, wriggle
from .tube import Tube


def load_cameras(path: str | Path, evidence: str | Path | None = None) -> tuple[dict, dict]:
    """``({photo: (K, R, C)}, {photo: (sigma_rot_deg, sigma_pos_m)})`` from a cameras file (and the evidence's K)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    cams = doc.get("cameras", doc)
    Ks = {}
    if evidence:
        ev = json.loads(Path(evidence).read_text(encoding="utf-8"))
        Ks = {p["id"]: np.asarray(p["K"], float) for p in ev.get("photos", [])}
    out, sig = {}, {}
    for pid, c in cams.items():
        if not isinstance(c, dict) or "R" not in c:
            continue
        K = np.asarray(c.get("K", Ks.get(pid)), float) if (c.get("K") is not None or pid in Ks) else None
        if K is None or K.shape != (3, 3):
            raise ValueError(f"camera {pid}: no K (give it in the cameras file or --evidence)")
        C = np.asarray(c.get("centre", c.get("c")), float)
        out[pid] = (K, np.asarray(c["R"], float), C)
        sig[pid] = (float(c.get("sigmaRotDeg", 0.2)), float(c.get("sigmaPosM", 1.0)))
    if not out:
        raise ValueError(f"{path}: no cameras ({{photo: {{R, centre, K}}}})")
    return out, sig


def load_snapped(spec: str) -> list[dict]:
    p = Path(spec)
    files = sorted(p.glob("*/snapped.json")) + sorted(p.glob("snapped*.json")) if p.is_dir() else \
        [Path(s.strip()) for s in spec.split(",") if s.strip()]
    if not files:
        raise ValueError(f"no snapped.json under {spec}")
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def run_seed(args) -> dict:
    cams, _ = load_cameras(args.cameras, args.evidence)
    snapped = [s for s in load_snapped(args.snapped) if s["photo"] in cams]
    gp = hull.contacts(cams, snapped)
    hl = hull.carve(cams, snapped, hull.box(gp, height_m=args.height), voxel=args.voxel)
    order = [o.strip() for o in args.order.split(",") if o.strip()]
    tube, spans = hull.seed_tube(hl, order, control_every_m=args.control_every, radius_every_m=args.radius_every)
    out = {"tube": tube.to_dict(), "spans": spans, "spanLengthM": tube.length(), "order": order, "lengthM": round(tube.length(), 2),
           "hullVoxels": int(len(hl["centres"])), "voxelM": args.voxel,
           "voxelsPerOwner": {o: int((hl["owner"] == o).sum()) for o in sorted(set(hl["owner"].tolist()))},
           "groundContacts": int(len(gp))}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return {k: v for k, v in out.items() if k != "tube"}


def run_wriggle(args) -> dict:
    cams, sig = load_cameras(args.cameras, args.evidence)
    snapped = [s for s in load_snapped(args.snapped) if s["photo"] in cams]
    seed = json.loads(Path(args.tube).read_text(encoding="utf-8"))
    tube = Tube.from_dict(seed["tube"])
    photos = wriggle.photos_from(cams, snapped)
    for p in photos:
        p.sigma_rot_deg, p.sigma_pos_m = sig[p.id]
    # the length the spans were measured on: the seed's (an older seed file: its own length)
    span_length = seed.get("spanLengthM") or tube.length()
    prob = wriggle.Problem(photos, seed["spans"], span_length=span_length, refine_cameras=args.refine_cameras)
    res = wriggle.wriggle(prob, tube, max_rounds=args.rounds, budget_s=args.budget)
    sol = res["solution"]
    cov = wriggle.covariance(prob, sol)
    t = sol["tube"]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    nctrl = t.control.size
    sigmas = None
    if cov is not None:
        sd = np.sqrt(np.maximum(np.diag(cov), 0))
        sigmas = {"controlM": np.round(sd[:nctrl].reshape(-1, 3), 3).tolist(), "radiiM": np.round(sd[nctrl:], 3).tolist()}
    cams_out = {p.id: {"R": np.asarray(R).T.tolist(), "centre": np.asarray(C).tolist(), "K": p.K.tolist()}
                for p, (R, C) in zip(prob.photos, sol["poses"])}
    doc = {"tube": t.to_dict(), "lengthM": round(t.length(), 2), "spans": seed["spans"], "spanLengthM": span_length, "cameras": cams_out,
           "rounds": res["rounds"], "stopped": res["stopped"], "seconds": res["seconds"], "sigmas": sigmas,
           "measurements": prob.measurement_count(), "kinds": snapped[0].get("calibration", {}),
           "method": snapped[0].get("method")}
    (out_dir / "wriggle.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    (out_dir / "review.json").write_text(json.dumps(review(prob, sol, snapped), indent=1), encoding="utf-8")
    last = res["rounds"][-1] if res["rounds"] else {}
    return {"stopped": res["stopped"], "rounds": len(res["rounds"]), "lengthM": doc["lengthM"],
            "measurementChi2": [r["measurementChi2"] for r in res["rounds"] if r["kept"]][-1:],
            "photos": last.get("photos"), "parts": last.get("parts")}


def review(prob: wriggle.Problem, sol: dict, snapped: list[dict]) -> dict:
    """Per photo: every point of the trace (measured and not) with its found pixel lifted onto the model (its ray
    at the depth of the model's outline where it matched), its residual (px, + the photo's edge outside the model),
    its kind and owner; points that did not go into the graph are matched too, to be drawn (never fitted)."""
    t = sol["tube"]
    by_id = {s["photo"]: s for s in snapped}
    out = {}
    for p, (Rwc, C) in zip(prob.photos, sol["poses"]):
        sn = by_id[p.id]
        rows = sn["points"]
        kinds_cal = sn.get("calibration", {})
        allp = wriggle.Photo(p.id, p.K, Rwc.T, C, p.size, np.asarray([r["found"] for r in rows], float).reshape(-1, 2),
                             np.asarray([r["kind"] for r in rows], dtype=object),
                             np.asarray([r["owner"] for r in rows], dtype=object),
                             np.asarray([(kinds_cal.get(r["kind"], {}) or {}).get("sigmaPx") or 3.0 for r in rows], float),
                             np.asarray([(kinds_cal.get(r["kind"], {}) or {}).get("biasPx", 0.0) for r in rows], float))
        r, hit, dep = wriggle.residuals(t, allp, prob.spans, depth=True, span_length=prob.span_length)
        Kinv = np.linalg.inv(p.K)
        pts = []
        for i, row in enumerate(rows):
            if not hit[i]:
                continue
            ray = Kinv @ np.r_[row["found"], 1.0]
            world = C + Rwc @ (ray * dep[i])
            pts.append({"owner": row["owner"], "kind": row["kind"], "stretch": row.get("stretch", 0),
                        "found": row["found"], "world": np.round(world, 3).tolist(), "residualPx": round(float(r[i]), 2),
                        "inGraph": bool(row.get("inGraph"))})
        out[p.id] = {"points": pts, "unmatched": int((~hit).sum()), "camera": {"K": p.K.tolist(), "R": Rwc.T.tolist(),
                                                                              "centre": np.asarray(C).tolist()}}
    return out


def wriggle_deck(wriggle_dir: str | Path, evidence: str | Path, ifc: str | Path, refs: list[str], deck_dir: str | Path,
                 project_id: str = "P9006", title: str = "Trace and wriggle") -> str | None:
    """A duck presentation of a wriggle: an overview, then per photo the photo with the model's own outline (Datum
    draws it), every traced edge as a trace in 3D coloured by its residual (stretches outside the graph drawn
    plain), each stretch's kind and owner as a label, and the box plot of the residuals on the screen with leaders
    to the worst places."""
    from tools.duck import Deck, look_at, note, outline, trace as trace_mark
    from tools.duck.story import commit, new_repo
    from tools.factorgraph.review import residual_figure, _survey_camera

    wd = Path(wriggle_dir)
    doc = json.loads((wd / "wriggle.json").read_text(encoding="utf-8"))
    rev = json.loads((wd / "review.json").read_text(encoding="utf-8"))
    ev = json.loads(Path(evidence).read_text(encoding="utf-8"))
    ev_root = Path(evidence).resolve().parent
    repo = new_repo(Path(deck_dir), project_id=project_id, name=title, ifc=Path(ifc))
    show = Deck(repo, title=title, evidence_root=ev_root, by="wriggle")
    layer = show.layer("source", "Photos, solved cameras")
    tube = Tube.from_dict(doc["tube"])
    c = tube.sample()["c"]
    mid = c[c[:, 2] > -1].mean(0)
    span = float(np.ptp(c[:, :2], axis=0).max())
    kept = [r for r in doc["rounds"] if r["kept"]]
    show.frame("overview", "The fitted body", camera=look_at((mid + [0.9 * span, -0.9 * span, 0.6 * span]).tolist(), mid.tolist()),
               about=f"{doc['lengthM']} m long; stopped: {doc['stopped']}",
               notes=[outline(refs), note(f"length {doc['lengthM']} m  |  {len(kept)} kept changes  |  stopped: {doc['stopped']}",
                                          screen=(0.04, 0.06))])
    photos = {p["id"]: p for p in ev["photos"]}
    for pid, r in rev.items():
        ph = photos[pid]
        K = np.asarray(r["camera"]["K"], float)
        Rcw = np.asarray(r["camera"]["R"], float)
        cam = _survey_camera(Rcw.T, r["camera"]["centre"], K, *ph["size"])
        ref = layer.frame(pid, (ev_root / ph["image"]).resolve(), cam, source=pid)
        notes = [outline(refs)]
        groups: dict = {}
        for p in r["points"]:
            groups.setdefault((p["owner"], p["kind"], p["stretch"]), []).append(p)
        sig = {k: (v or {}).get("sigmaPx") for k, v in doc.get("kinds", {}).items()}
        for (owner, kind, _), pts in groups.items():
            if len(pts) < 2:
                continue
            world = [p["world"] for p in pts]
            if pts[0]["inGraph"] and sig.get(kind):
                s = float(sig[kind])
                notes.append(trace_mark(world, values=[abs(p["residualPx"]) for p in pts], range=(s, 3 * s), unit="px"))
            else:
                notes.append(trace_mark(world, tone="neutral"))
            notes.append(note(f"{owner} · {kind}" + ("" if pts[0]["inGraph"] else " (not fitted)"),
                              world=world[len(world) // 2], tone="neutral"))
        items = [{"err": abs(p["residualPx"]), "world": p["world"], "point": f"{p['owner']}:{p['kind']}"}
                 for p in r["points"] if p["inGraph"]]
        plot = residual_figure(items, None, what="edge point")[0] if items else []
        res = np.asarray([p["residualPx"] for p in r["points"] if p["inGraph"]])
        about = (f"{len(res)} fitted edge points | RMS {np.sqrt(np.mean(res ** 2)):.2f} px | median |r| "
                 f"{np.median(np.abs(res)):.2f} px | {r['unmatched']} unmatched") if len(res) else "no fitted edge points"
        show.frame(pid, f"{pid} | traced edges against the model", through=ref, opacity=0.8, about=about,
                   notes=(notes + plot + [note(about, screen=(0.03, 0.06))])[:200])
    show.write()
    return commit(repo, "trace and wriggle review")
