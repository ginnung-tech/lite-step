"""A traced outline: the agent sees where a body ends, code measures where exactly.

A person traces a figure's outline easily; what a person cannot do is carry that trace through the 3D world.
So the work is split (after the L5 factor test, 2026-12-12):

1. **The agent traces** each visible part of the body in a photo, roughly (a polyline within a few pixels), and
   says what it sees: which part each stretch belongs to (``owner``: the part in front along that stretch) and
   what lies just outside it (``kind``). It may use every 2D tool to decide (``python -m tools.survey edges``:
   false colours, edge maps, the texture change), and it draws its trace on the photo and looks (``--check``).
2. **One fixed method snaps** each stretch to the photo's edge within a narrow band along its normal
   (``SNAP_METHOD``: the colour gradient plus the region change, ``edges.evidence_profiles``, followed as one
   smooth path, ``edges.smooth_outline``). The method is never tuned during a run, so every fit of a run, and
   every run, measures alike.
3. **Each kind has a measured sigma.** ``snap_calibration.json`` holds, per kind, the snap's error against the
   truth on factortest renders (seeds and photos that are not a test's), the share of outliers, and the bias.
   Only calibrated kinds go into a factor graph (``inGraph``); the rest (``unsure``, or a kind the calibration
   could not support) are drawn and looked at, never fitted.

Kinds (what lies just outside the stretch, from the owner's side):

- ``sky``: the body against the sky;
- ``ground``: the body against the ground beyond it (its outline, not where it touches the ground);
- ``shadow``: the body against a shadow on the ground (its own or another's);
- ``body``: the owner in front of another part of the same body, or of another body;
- ``contact``: where the body meets the ground (the edge lies ON the ground, z = 0: a 3D anchor by itself);
- ``unsure``: traced to be seen, never measured.

The trace (``trace.json``), one per photo::

    {"photo": "photo-03", "image": "photos/photo-03.png",
     "parts": [{"owner": "hump-2", "closed": true,
                "stretches": [{"kind": "sky", "definition": "soft", "form": "smooth", "points": [[u, v], ...]},
                              {"kind": "contact", "points": [...]}]}],
     "features": [{"id": "head-tip", "kind": "tip", "px": [u, v]},
                  {"id": "j1", "kind": "junction", "px": [u, v], "owners": ["hump-1", "hump-2"]}]}

Say of each stretch how the edge looks there, before any solve: ``definition`` (``clear``, ``soft``,
``camouflaged``) and ``form`` (``angled``, ``smooth``). They widen the snap's sigma where the photo gives it less
to hold (``HEURISTIC_SIGMA``); a row widened so says ``heuristic`` and its basis, and belongs in the graph as
``kind="uncalibrated"``. A label is evidence: changing one after a solve is a new evidence set, not a tuning knob.

A part's stretches, in order, go once round it (``closed``) or along its visible edge. A stretch may be a person's
line (``"source": "person"``, its points from ``python -m tools.survey person``, see ``tools.survey.person``): it is
snapped like the others and both pixels are kept (``person``, ``snapped``). On a calibrated kind the snap measures
and the person's line confirms; on a kind the snap cannot measure (``shadow``, ``body``) the person's line is the
measurement (``measuredBy: person``), its sigma measured by ``person.person_sigma``. A person's line that the snap
contradicts by more than three sigmas is flagged (``disagrees``): look at it in the check picture. Pixels are x right, y down,
in the photo's own pixels. Owners are named the same in every photo (the same part is the same name).

``python -m tools.survey trace --image P --trace T.json --out DIR [--check]`` writes ``snapped.json`` (each point:
owner, kind, the trace's pixel and normal, the found pixel, its offset, the evidence, its sigma and whether it goes
into the graph) and ``trace-check.png`` (the photo, the trace thin, the found edge coloured by kind, the points that
moved more than the band's half in red).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import edges
from .outline import _normals, _resample

#: The one snap method. Changing any of these is a new method: bump the name and calibrate again.
SNAP_METHOD = "snap-1"
BAND_PX = 12.0       # how far either side of the trace the edge is searched
WINDOW_PX = 6.0      # the region change compares this many px either side
STEP_PX = 2.0        # points along a stretch
MAX_JUMP_PX = 1.0    # neighbouring points' offsets differ by at most this (the edge is one smooth path)
PENALTY = 0.3        # what a pixel of change between neighbours costs, against the evidence (scaled 0..~2)
PASSES = 2           # the second pass searches again along the first pass's edge (no longer the trace's bends)
KINDS = ("sky", "ground", "shadow", "body", "contact", "unsure")
#: What the looker says of a stretch before any solve, and what it does to the snap's sigma. The calibration was
#: measured on clear edges; these widen it where the photo gives the snap less to hold. They are heuristics (a
#: row that used one says so, and its factor is ``kind="uncalibrated"``) until a calibration per label replaces them.
#: ``definition``: how the body stands against what is behind it there (``clear``: dark on bright sky;
#: ``soft``: haze, dusk, a blurred or low-contrast edge; ``camouflaged``: body and background alike, the eye
#: finds the edge by pattern or context). ``form``: ``angled`` (straight edges meeting in corners) or ``smooth``
#: (a rounded rim: no corner pins a point along it, and a stripe on the body runs alongside the edge).
HEURISTIC_SIGMA = {"definition": {"clear": 1.0, "soft": 2.0, "camouflaged": 4.0},
                   "form": {"angled": 1.0, "smooth": 1.5}}
PERSON_SIGMA_PX = 2.0  # a person's line before it is measured against the snap (person.person_sigma)
CALIBRATION = Path(__file__).with_name("snap_calibration.json")
#: Colours of the check picture (BGR) per kind.
COLOURS = {"sky": (255, 200, 80), "ground": (60, 200, 60), "shadow": (200, 80, 200), "body": (0, 200, 255),
           "contact": (40, 40, 255), "unsure": (160, 160, 160)}


def calibration() -> dict:
    """The per-kind snap calibration (``snap_calibration.json``), or an empty one when there is none yet."""
    if not CALIBRATION.exists():
        return {"method": SNAP_METHOD, "kinds": {}}
    cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if cal.get("method") != SNAP_METHOD:
        raise ValueError(f"{CALIBRATION.name} calibrates {cal.get('method')!r}, the snap is {SNAP_METHOD!r}: "
                         "calibrate again (tools/factortest/calibrate_snap.py)")
    return cal


def _check_trace(trace: dict) -> None:
    if not isinstance(trace.get("parts"), list) or not trace["parts"]:
        raise ValueError("a trace needs parts: [{owner, stretches: [{kind, points}]}]")
    for i, p in enumerate(trace["parts"]):
        if not str(p.get("owner", "")).strip():
            raise ValueError(f"part {i} has no owner")
        for j, st in enumerate(p.get("stretches", [])):
            if st.get("kind") not in KINDS:
                raise ValueError(f"part {p['owner']} stretch {j}: kind {st.get('kind')!r} is not one of {KINDS}")
            for label, allowed in HEURISTIC_SIGMA.items():
                if st.get(label) is not None and st[label] not in allowed:
                    raise ValueError(f"part {p['owner']} stretch {j}: {label} {st[label]!r} is not one of {tuple(allowed)}")
            pts = np.asarray(st.get("points", []), dtype=float)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 2:
                raise ValueError(f"part {p['owner']} stretch {j}: points must be two or more [u, v]")


def snap_points(maps, feats, image, pts: np.ndarray, closed: bool = False) -> dict:
    """One polyline snapped: ``{trace, normal, found, offset, evidence}`` (arrays, a point every ``STEP_PX``)."""
    P0 = _resample(np.asarray(pts, dtype=np.float64), STEP_PX, closed)
    if len(P0) < 3:
        return {"trace": P0, "normal": np.zeros_like(P0), "found": P0.copy(), "offset": np.full(len(P0), np.nan),
                "evidence": np.zeros(len(P0))}
    P, band = P0, BAND_PX
    found = ev = None
    for k in range(PASSES):
        N = _normals(P, closed)
        ts, scores = edges.evidence_profiles(image, P.tolist(), N.tolist(), band=band, window=WINDOW_PX,
                                             maps=maps, features=feats)
        path = edges.smooth_outline(ts, scores, max_jump_px=MAX_JUMP_PX, penalty=PENALTY, closed=closed)
        found = P + path[:, None] * N
        ev = scores[np.arange(len(P)), np.argmin(np.abs(ts[None, :] - path[:, None]), axis=1)]
        nxt = _resample(_smooth(found, closed), STEP_PX, closed)
        if k + 1 >= PASSES or len(nxt) < 3:
            break
        P, band = nxt, BAND_PX / 2     # the next pass follows this edge, smoothed, in a narrower band
    # the found edge sampled at the trace's points; offsets along the trace's own normal (how far the agent was off)
    N0 = _normals(P0, closed)
    j = np.argmin(np.linalg.norm(P0[:, None, :] - found[None, :, :], axis=2), axis=1)
    f0 = found[j]
    return {"trace": P0, "normal": N0, "found": f0, "offset": np.einsum("ij,ij->i", f0 - P0, N0), "evidence": ev[j]}


def _smooth(pts: np.ndarray, closed: bool, sigma: float = 2.0) -> np.ndarray:
    k = max(1, int(round(3 * sigma)))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    w /= w.sum()
    ext = np.vstack([pts[-k:], pts, pts[:k]]) if closed else np.vstack([np.repeat(pts[:1], k, 0), pts, np.repeat(pts[-1:], k, 0)])
    return np.stack([np.convolve(ext[:, i], w, mode="valid") for i in range(2)], axis=1)


def snap(image, trace: dict, cal: dict | None = None) -> dict:
    """Every stretch of a trace snapped to the photo's edge. See the module's docstring for the output."""
    _check_trace(trace)
    cal = calibration() if cal is None else cal
    img = edges._read(image)
    maps = edges.edge_maps(img)
    feats = edges.feature_stack(img)
    rows, parts = [], []
    for part in trace["parts"]:
        outline = []
        for k, st in enumerate(part.get("stretches", [])):
            res = snap_points(maps, feats, img, np.asarray(st["points"], float))
            c = cal.get("kinds", {}).get(st["kind"])
            calibrated = bool(c and c.get("inGraph"))
            by_person = st.get("source") == "person"
            said = {label: st[label] for label in HEURISTIC_SIGMA if st.get(label) is not None}
            widen = float(np.prod([HEURISTIC_SIGMA[label][v] for label, v in said.items()])) if said else 1.0
            for i in range(len(res["trace"])):
                if not np.isfinite(res["offset"][i]):
                    continue
                row = {"owner": part["owner"], "kind": st["kind"], "stretch": k,
                       "trace": [round(float(v), 2) for v in res["trace"][i]],
                       "normal": [round(float(v), 4) for v in res["normal"][i]],
                       "found": [round(float(v), 2) for v in res["found"][i]],
                       "offset": round(float(res["offset"][i]), 2),
                       "evidence": round(float(res["evidence"][i]), 3),
                       "atBand": bool(abs(res["offset"][i]) >= BAND_PX - 0.5),
                       "sigmaPx": float(c["sigmaPx"]) * widen if calibrated else None,
                       "inGraph": calibrated, "measuredBy": "snap"}
                if said:
                    row.update(said)
                    if calibrated and widen != 1.0:
                        row.update({"heuristic": True, "sigmaBasis": f"calibration {c['sigmaPx']} px x {widen:g} ("
                                    + ", ".join(f"{k} {v}" for k, v in said.items()) + ")"})
                if by_person:
                    row.update({"source": "person", "person": row["trace"], "snapped": row["found"],
                                "disagrees": bool(abs(res["offset"][i]) > 3 * float(np.hypot(
                                    float(c["sigmaPx"]) if calibrated else BAND_PX / 4, PERSON_SIGMA_PX)))})
                    if not calibrated and st["kind"] != "unsure":
                        # the snap cannot see this kind: the person's line is the measurement
                        row.update({"found": row["person"], "inGraph": True, "measuredBy": "person", "sigmaPx": None})
                rows.append(row)
            outline.extend((res["trace"] if by_person and not calibrated else res["found"]).tolist())
        parts.append({"owner": part["owner"], "closed": bool(part.get("closed", False)),
                      "outline": [[round(u, 2), round(v, 2)] for u, v in outline]})
    h, w = img.shape[:2]
    return {"method": SNAP_METHOD, "photo": trace.get("photo"), "image": trace.get("image"), "size": [w, h],
            "points": rows, "parts": parts, "features": trace.get("features", []),
            "calibration": dict(cal.get("kinds", {})), "summary": summary(rows)}


def summary(rows: list[dict]) -> dict:
    """Per owner and kind: points, the median and largest move from the trace, the share stopped at the band's
    edge (the trace was too far off there, or the edge is not within reach: look)."""
    out: dict = {}
    for r in rows:
        out.setdefault(f"{r['owner']}/{r['kind']}", []).append((abs(r["offset"]), r["atBand"]))
    return {k: {"points": len(v), "medianMovePx": round(float(np.median([a for a, _ in v])), 2),
                "largestMovePx": round(float(max(a for a, _ in v)), 2),
                "atBand": round(float(np.mean([b for _, b in v])), 3)} for k, v in sorted(out.items())}


def check_picture(image, snapped: dict, trace: dict | None = None) -> np.ndarray:
    """The photo with the trace (thin white), the found edge per kind, points at the band's edge circled red,
    and the features marked. For the agent's own look: does the found edge lie on the body's edge?"""
    img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else np.asarray(image).copy()
    if trace:
        for part in trace["parts"]:
            for st in part.get("stretches", []):
                p = np.asarray(st["points"], np.float64)
                cv2.polylines(img, [np.round(p).astype(np.int32)], False, (255, 255, 255), 1, cv2.LINE_AA)
    for r in snapped["points"]:
        u, v = r["found"]
        cv2.circle(img, (int(round(u)), int(round(v))), 1, COLOURS[r["kind"]], -1, cv2.LINE_AA)
        if r["atBand"]:
            cv2.circle(img, (int(round(u)), int(round(v))), 5, (0, 0, 255), 1, cv2.LINE_AA)
    for f in snapped.get("features", []):
        u, v = f["px"]
        cv2.drawMarker(img, (int(round(u)), int(round(v))), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, str(f.get("id", f.get("kind"))), (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1, cv2.LINE_AA)
    y = 18
    for k, c in COLOURS.items():
        cv2.putText(img, k, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        y += 18
    return img


def run(image: str | Path, trace_file: str | Path, out: str | Path, *, check: bool = True) -> dict:
    trace = json.loads(Path(trace_file).read_text(encoding="utf-8"))
    res = snap(image, trace)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "snapped.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if check:
        cv2.imwrite(str(out / "trace-check.png"), check_picture(image, res, trace))
    return res


def body_mask(snapped: dict) -> np.ndarray:
    """The body's pixels in one photo: every closed part's found outline filled (uint8 0/1, the photo's size)."""
    w, h = snapped["size"]
    m = np.zeros((h, w), np.uint8)
    for p in snapped["parts"]:
        pts = np.asarray(p["outline"], np.float64)
        if p.get("closed") and len(pts) >= 3:
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m
