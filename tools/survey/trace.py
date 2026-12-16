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
- ``unsure``: traced to be seen, never measured;
- ``cast`` (survey-trace 2.1): not the owner's outline but the edge of the shadow it casts on the ground (shadow
  inside, lit ground outside, on z = 0); the snap is not calibrated for it, so the line measures it.

The trace (``trace.json``), one per photo, follows the contract ``survey-trace`` 2.1 (2.0 still read; infrastructure
``contracts/survey-trace/``). It is the one place hand input lives: no pixel coordinate, per-photo label or
per-photo branch goes in a script (spec D2)::

    {"version": "2.0", "photo": "photo-06", "image": "photos/photo-06.png",
     "parts": [{"owner": "head", "closed": false,
                "stretches": [{"id": "s1", "kind": "ground", "source": "person",
                               "drawing": "drawings/photo-06-outline.png", "points": [[u, v], ...]},
                              {"id": "s2", "kind": "shadow", "source": "agent", "by": "<model id>",
                               "definition": "soft", "points": [...]},
                              {"id": "s3", "kind": "sky", "source": "agent", "measure": "line",
                               "reason": "the snap follows the shadow's edge here", "points": [...]}]}],
     "features": [{"id": "head-tip", "kind": "tip", "px": [u, v], "source": "agent"},
                  {"id": "j1", "kind": "junction", "px": [u, v], "owners": ["hump-1", "hump-2"]},
                  {"id": "tower-ne-top", "kind": "corner", "px": [u, v], "edges": ["s7", "s8"]}],
     "unused": [{"ref": "s2", "what": "stretch", "why": "awaiting look"}]}

A stretch's ``source`` is ``person`` or ``agent``: one source each, whoever draws and whatever model (``by`` says
where an agent's line came from; no sigma is looked up by it). A person's line comes from
``python -m tools.survey person`` (``tools.survey.person``). A file without ``version`` is 1.0: a stretch with no
``source`` is the agent's, one with no ``id`` is ``p<part>s<stretch>`` (both counted from 0). ``read`` refuses what
the contract refuses, and two things its schema cannot say: a stretch id used twice, and a corner whose ``edges``
are not stretches of the file. A ``corner`` feature says which vertex is which corner of the model: a hint for a
tool, and a point of its own only where no tool measures it. ``unused`` is written by this tool, never by hand.

Say of each stretch how the edge looks there, before any solve: ``definition`` (``clear``, ``soft``,
``camouflaged``) and ``form`` (``angled``, ``smooth``). They widen the snap's sigma where the photo gives it less
to hold (``HEURISTIC_SIGMA``); a row widened so says ``heuristic`` and its basis, and belongs in the graph as
``kind="uncalibrated"``. A label is evidence: changing one after a solve is a new evidence set, not a tuning knob.

**Which source becomes the measurement** (spec A3, one rule per row). One stretch gives one measurement (D7): the
other source is recorded as agreeing or disagreeing, never counted as well. The combined sigma is the snap's and
the line source's point sigma (``sources.point_sigma``: the line's offset and its scatter) in quadrature; a line
disagrees with the snap where ``DISAGREE_RUN`` points in a row lie more than three combined sigmas from it, or the
snap found no edge there or stopped at its band's edge (``beyond_reach``).

Two stretches of one owner over the same outline (``covered``: within ``COVER_PX`` of each other, not merely meeting
end to end) are one measurement too: the person's, else the one listed first, enters; the other's points stay out
of the graph and its stretch records ``coveredBy`` (the stretch, the points, the median distance, and whether the
two lines agree within three combined point sigmas; one that does not is listed ``unused``: ``disagrees``).

- The snap is calibrated for the kind (``inGraph``) and agrees: the snapped edge, with the snap's sigma. Recorded:
  the line's distance from the snap (``lineOffsetPx``), which keeps measuring that source.
- The snap cannot measure the kind (``shadow``, ``body``): the line itself, with its source's sigma
  (``measuredBy: person`` or ``agent``).
- A person's line and the snap disagree: the person's line, with the person's sigma. Recorded: ``disagrees``; the
  stretch is drawn red in the check picture.
- An agent's line and the snap disagree: nothing, until the agent has looked at the check picture
  (``unused``: ``awaiting look``). It then fixes the trace, or keeps its line by marking the stretch
  ``"measure": "line"`` with a ``reason``: the line enters with the agent's sigma (``measuredBy: agent``), and the
  reason and the snap's agreement are recorded.
- Kind ``unsure``: nothing (``unused``: ``kind unsure``); drawn, looked at.

The person wins a disagreement: in the one measurement there is, a person was never far off and a detector was.
The agent's kept line wins too, once it has looked: it enters with the larger sigma.

Owners are named the same in every photo (the same part is the same name). Pixels are x right, y down, in the
photo's own pixels, the top-left pixel's centre at (0, 0).

``python -m tools.survey trace --image P --trace T.json --out DIR`` writes ``snapped.json`` (each point: owner,
kind, stretch id, source, the trace's pixel and normal, the found pixel, its offset, the evidence, its sigma, what
measured it and whether it goes into the graph; per stretch what entered and why; the ``unused`` list),
``trace-check.png`` (the photo, the trace thin, the found edge coloured by kind, points at the band's edge circled
red, disagreeing stretches red) and the ``unused`` list back into the trace file.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import edges
from . import sources as S
from .outline import _normals, _resample

#: The one snap method. Changing any of these is a new method: bump the name and calibrate again.
#: snap-1b (2026-12-13): snap-1 found an ideal step 1.5 px off, always to the same side of the trace's normal,
#: whatever the contrast: the colour map is clipped at its 99.5th percentile, so a strong edge is a flat plateau
#: some 4 px wide, and the region term (texture only, alike on both sides of a plain step) tipped the path to the
#: plateau's end. snap-1b keeps snap-1's path and then moves each point to the peak of the UNCLIPPED colour
#: gradient within ``REFINE_PX`` of it (a parabola through the peak, so to a fraction of a pixel).
SNAP_METHOD = "snap-1b"
REFINE_PX = 3.0      # how far the peak of the unclipped gradient is looked for, either side of the path
REFINE_STEP_PX = 1.0  # a pixel: a parabola through samples a pixel apart finds the peak between them
BAND_PX = 12.0       # how far either side of the trace the edge is searched
WINDOW_PX = 6.0      # the region change compares this many px either side
STEP_PX = 2.0        # points along a stretch
MAX_JUMP_PX = 1.0    # neighbouring points' offsets differ by at most this (the edge is one smooth path)
PENALTY = 0.3        # what a pixel of change between neighbours costs, against the evidence (scaled 0..~2)
PASSES = 2           # the second pass searches again along the first pass's edge (no longer the trace's bends)
KINDS = ("sky", "ground", "shadow", "body", "contact", "unsure", "cast")
#: What the looker says of a stretch before any solve, and what it does to the snap's sigma. The calibration was
#: measured on clear edges; these widen it where the photo gives the snap less to hold. They are heuristics (a
#: row that used one says so, and its factor is ``kind="uncalibrated"``) until a calibration per label replaces them.
#: ``definition``: how the body stands against what is behind it there (``clear``: dark on bright sky;
#: ``soft``: haze, dusk, a blurred or low-contrast edge; ``camouflaged``: body and background alike, the eye
#: finds the edge by pattern or context). ``form``: ``angled`` (straight edges meeting in corners) or ``smooth``
#: (a rounded rim: no corner pins a point along it, and a stripe on the body runs alongside the edge).
HEURISTIC_SIGMA = {"definition": {"clear": 1.0, "soft": 2.0, "camouflaged": 4.0},
                   "form": {"angled": 1.0, "smooth": 1.5}}
#: A line disagrees with the snap where this many neighbouring points (``STEP_PX`` apart) lie more than three
#: combined sigmas from it: a run, not one stray point (a stray point is the robust gate's to judge).
DISAGREE_RUN = 5
CALIBRATION = Path(__file__).with_name("snap_calibration.json")
#: Colours of the check picture (BGR) per kind; a disagreeing stretch is drawn in ``RED``.
COLOURS = {"sky": (255, 200, 80), "ground": (60, 200, 60), "shadow": (200, 80, 200), "body": (0, 200, 255),
           "contact": (40, 40, 255), "unsure": (160, 160, 160), "cast": (120, 60, 120)}
RED = (0, 0, 255)

# -- the record (contract survey-trace 2.0) -----------------------------------------------------------------------
VERSION = "2.1"
VERSIONS = ("2.0", "2.1")       # 2.1 adds the stretch kind ``cast``; a 2.0 file reads as it was
LINE_SOURCES = ("person", "agent")
FEATURE_KINDS = ("tip", "junction", "corner")
UNUSED_WHY = ("far from every part", "kind unsure", "disagrees", "awaiting look", "no tool measures it")
_TRACE_KEYS = {"version", "photo", "image", "parts", "features", "unused"}
_PART_KEYS = {"owner", "closed", "stretches"}
_STRETCH_KEYS = {"id", "kind", "source", "by", "drawing", "definition", "form", "measure", "reason", "points"}
_FEATURE_KEYS = {"id", "kind", "px", "source", "by", "owners", "edges"}
_UNUSED_KEYS = {"ref", "what", "why", "distancePx"}


def calibration() -> dict:
    """The per-kind snap calibration (``snap_calibration.json``), or an empty one when there is none yet."""
    if not CALIBRATION.exists():
        return {"method": SNAP_METHOD, "kinds": {}}
    cal = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if cal.get("method") != SNAP_METHOD:
        raise ValueError(f"{CALIBRATION.name} calibrates {cal.get('method')!r}, the snap is {SNAP_METHOD!r}: "
                         "calibrate again (tools/factortest/calibrate_snap.py)")
    return cal


def _text(v, where: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"{where} must be a non-empty string, not {v!r}")
    return v


def _px(v, where: str) -> list:
    if (not isinstance(v, (list, tuple)) or len(v) != 2
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) for x in v)):
        raise ValueError(f"{where} must be [u, v], two numbers, not {v!r}")
    return [float(v[0]), float(v[1])]


def _unknown(d: dict, allowed: set, where: str) -> None:
    if not isinstance(d, dict):
        raise ValueError(f"{where} must be an object")
    extra = sorted(set(d) - allowed)
    if extra:
        raise ValueError(f"{where}: unknown field(s) {extra} (contract survey-trace {VERSION})")


def _check_stretch(st: dict, where: str) -> dict:
    _unknown(st, _STRETCH_KEYS, where)
    if st.get("kind") not in KINDS:
        raise ValueError(f"{where}: kind {st.get('kind')!r} is not one of {KINDS}")
    for label, allowed in HEURISTIC_SIGMA.items():
        if st.get(label) is not None and st[label] not in allowed:
            raise ValueError(f"{where}: {label} {st[label]!r} is not one of {tuple(allowed)}")
    if "source" in st and st["source"] not in LINE_SOURCES:
        raise ValueError(f"{where}: source {st['source']!r} is not one of {LINE_SOURCES}")
    for k in ("id", "by", "drawing", "reason"):
        if k in st:
            _text(st[k], f"{where} {k}")
    if "measure" in st and st["measure"] != "line":
        raise ValueError(f"{where}: measure is 'line' or absent, not {st['measure']!r}")
    if "measure" in st and "reason" not in st:
        raise ValueError(f"{where}: 'measure': 'line' needs a reason (what the check picture showed)")
    if "by" in st and st.get("source") == "person":
        raise ValueError(f"{where}: a person's stretch names no one ('by' is for an agent's model)")
    if "drawing" in st and st.get("source") != "person":
        raise ValueError(f"{where}: 'drawing' is a person's stretch's ('source': 'person')")
    if "measure" in st and st.get("source") == "person":
        raise ValueError(f"{where}: a person's line is measured as it is; 'measure' is for an agent's stretch")
    pts = st.get("points")
    if not isinstance(pts, list) or len(pts) < 2:
        raise ValueError(f"{where}: points must be two or more [u, v]")
    out = dict(st)
    out["points"] = [_px(p, f"{where} point {i}") for i, p in enumerate(pts)]
    return out


def _check_feature(f: dict, where: str) -> dict:
    _unknown(f, _FEATURE_KEYS, where)
    _text(f.get("id"), f"{where} id")
    if f.get("kind") not in FEATURE_KINDS:
        raise ValueError(f"{where}: kind {f.get('kind')!r} is not one of {FEATURE_KINDS}")
    out = dict(f)
    out["px"] = _px(f.get("px"), f"{where} px")
    if "source" in f and f["source"] not in LINE_SOURCES:
        raise ValueError(f"{where}: source {f['source']!r} is not one of {LINE_SOURCES}")
    if "by" in f:
        _text(f["by"], f"{where} by")
    if f["kind"] == "corner":
        e = f.get("edges")
        if not isinstance(e, list) or len(e) != 2:
            raise ValueError(f"{where}: a corner names exactly two stretch ids in 'edges'")
        for x in e:
            _text(x, f"{where} edge")
    if f["kind"] == "junction":
        o = f.get("owners")
        if not isinstance(o, list) or len(o) < 2:
            raise ValueError(f"{where}: a junction names two or more parts in 'owners'")
        for x in o:
            _text(x, f"{where} owner")
    if f["kind"] == "tip" and ("edges" in f or "owners" in f):
        raise ValueError(f"{where}: a tip has neither edges nor owners")
    out.setdefault("source", "agent")
    return out


def _check_unused(u: dict, where: str) -> dict:
    _unknown(u, _UNUSED_KEYS, where)
    _text(u.get("ref"), f"{where} ref")
    if u.get("what") not in ("stretch", "feature"):
        raise ValueError(f"{where}: what is 'stretch' or 'feature', not {u.get('what')!r}")
    if u.get("why") not in UNUSED_WHY:
        raise ValueError(f"{where}: why {u.get('why')!r} is not one of {UNUSED_WHY}")
    if "distancePx" in u and (isinstance(u["distancePx"], bool) or not isinstance(u["distancePx"], (int, float))
                              or u["distancePx"] < 0):
        raise ValueError(f"{where}: distancePx must be a number at or above 0")
    if u["why"] == "far from every part" and "distancePx" not in u:
        raise ValueError(f"{where}: 'far from every part' says how far (distancePx)")
    return dict(u)


def read(doc: dict) -> dict:
    """A trace checked against the contract and filled in: ``version`` "2.0", every stretch with its ``source``
    (default ``agent``) and ``id`` (default ``p<part>s<stretch>``), every feature with its ``source``. Refuses
    (``ValueError``) what the contract refuses, a stretch id used twice, and a corner whose ``edges`` are not
    stretches of the file. The input is not changed."""
    _unknown(doc, _TRACE_KEYS, "the trace")
    version = doc.get("version", "1.0")
    if "version" in doc and version not in VERSIONS:
        raise ValueError(f"the trace's version is one of {VERSIONS} (or absent, 1.0), not {version!r}")
    _text(doc.get("photo"), "the trace's photo")
    if "image" in doc:
        _text(doc["image"], "the trace's image")
    if not isinstance(doc.get("parts"), list) or not doc["parts"]:
        raise ValueError("a trace needs parts: [{owner, stretches: [{kind, points}]}]")
    parts, ids = [], set()
    for i, p in enumerate(doc["parts"]):
        _unknown(p, _PART_KEYS, f"part {i}")
        if not isinstance(p.get("owner"), str) or not p["owner"].strip():
            raise ValueError(f"part {i} has no owner")
        if "closed" in p and not isinstance(p["closed"], bool):
            raise ValueError(f"part {p['owner']}: closed is true or false")
        if not isinstance(p.get("stretches"), list) or not p["stretches"]:
            raise ValueError(f"part {p['owner']} has no stretches")
        sts = []
        for j, st in enumerate(p["stretches"]):
            s = _check_stretch(st, f"part {p['owner']} stretch {j}")
            if s["kind"] == "cast" and version != "2.1":
                raise ValueError(f"part {p['owner']} stretch {j}: the kind 'cast' is survey-trace 2.1; say \"version\": \"2.1\"")
            s.setdefault("source", "agent")
            s.setdefault("id", f"p{i}s{j}")
            if s["id"] in ids:
                raise ValueError(f"part {p['owner']} stretch {j}: the id {s['id']!r} is used twice in the file")
            ids.add(s["id"])
            sts.append(s)
        parts.append({"owner": p["owner"], "closed": bool(p.get("closed", False)), "stretches": sts})
    if "features" in doc and not isinstance(doc["features"], list):
        raise ValueError("features is a list")
    feats = [_check_feature(f, f"feature {i}") for i, f in enumerate(doc.get("features", []))]
    for f in feats:
        if f["kind"] == "corner":
            bad = [e for e in f["edges"] if e not in ids]
            if bad:
                raise ValueError(f"corner {f['id']}: its edges {bad} are not stretches of this file")
    if "unused" in doc and not isinstance(doc["unused"], list):
        raise ValueError("unused is a list")
    out = {"version": version if version in VERSIONS else "2.0", "photo": doc["photo"], "parts": parts, "features": feats,
           "unused": [_check_unused(u, f"unused {i}") for i, u in enumerate(doc.get("unused", []))]}
    if "image" in doc:
        out["image"] = doc["image"]
    return out


def load(path: str | Path) -> dict:
    """A trace file, read (``read``)."""
    return read(json.loads(Path(path).read_text(encoding="utf-8")))


# -- the snap -----------------------------------------------------------------------------------------------------

_RAW: dict = {"image": None, "gradient": None}


def raw_gradient(image) -> np.ndarray:
    """The colour gradient (Lab, Di Zenzo, sigma 1) NOT clipped, so its peak is where the edge is. The last
    image's is kept (by identity, holding the image), since one photo's stretches are snapped one by one."""
    if _RAW["image"] is not image:
        lab = edges._lab(edges._read(image))
        _RAW["gradient"] = edges._tensor_gradient([lab[..., 0] / 100.0, lab[..., 1] / 100.0, lab[..., 2] / 100.0], 1.0)
        _RAW["image"] = image
    return _RAW["gradient"]


def refine(gradient: np.ndarray, P: np.ndarray, N: np.ndarray, path: np.ndarray) -> np.ndarray:
    """``path`` (offsets along ``N`` from ``P``) moved to the gradient's peak within ``REFINE_PX``, to a fraction of
    a pixel. A point whose peak lies at the window's end (the edge is not there) keeps its offset."""
    ts = np.arange(-REFINE_PX, REFINE_PX + 1e-9, REFINE_STEP_PX)
    at = (P + path[:, None] * N)[:, None, :] + ts[None, :, None] * N[:, None, :]
    v = cv2.remap(gradient, (at[..., 0] - 0.5).astype(np.float32), (at[..., 1] - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    k = np.argmax(v, axis=1)
    inside = (k > 0) & (k < len(ts) - 1)
    kk = np.clip(k, 1, len(ts) - 2)
    rows = np.arange(len(k))
    a, b, c = v[rows, kk - 1], v[rows, kk], v[rows, kk + 1]
    den = a - 2 * b + c
    frac = np.where(den < 0, 0.5 * (a - c) / np.where(den < 0, den, -1.0), 0.0)
    return np.where(inside, path + ts[kk] + frac * REFINE_STEP_PX, path)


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
        path = edges.smooth_outline(ts, scores, max_jump_px=MAX_JUMP_PX, penalty=PENALTY, closed=closed,
                                    breaks=edges.corners(N), along=0)  # snap-1b as calibrated
        path = refine(raw_gradient(image), P, N, path)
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


#: snap-2, a candidate (spec B2, "Outward scan"): along each point's normal from outside the body inward, the first
#: peak of the unclipped colour gradient that reaches ``SCAN_PEAK`` of the ray's strongest. Run 4's scans had a core
#: spread of 0.58 px with a tail of wrong edges; it replaces snap-1b only if its calibration (``calibrate_snap.py
#: --method snap-2``, seeds 0 to 2) is better in both sigma and outlier share, kind by kind.
#: Measured 2026-12-16 on L5 seeds 0-2 (scanned from the true outside), against snap-1b: sky sigma 1.09 vs 1.14 px
#: but outliers 18 % vs 12 %; ground 1.76 vs 1.94 px but 17 % vs 7 %; contact 0.88 vs 0.75 px, 23 % vs 17 %; body
#: and shadow 6.3 and 6.6 px vs 3.8 and 3.9. Better in both nowhere: NOT adopted; snap-1b stays the snap.
SCAN_METHOD = "snap-2"
SCAN_PEAK = 0.5
SCAN_STEP_PX = 0.5


def scan_points(image, pts: np.ndarray, outward: float, closed: bool = False) -> dict:
    """snap-2: one polyline scanned from outside (``outward`` +1 or -1: which way of the polyline's normal the body
    is NOT). Returns what ``snap_points`` does; a ray with no peak gets NaN."""
    P0 = _resample(np.asarray(pts, dtype=np.float64), STEP_PX, closed)
    N0 = _normals(P0, closed) if len(P0) >= 3 else np.zeros_like(P0)
    out = float(np.sign(outward)) or 1.0
    ts = np.arange(BAND_PX, -BAND_PX - 1e-9, -SCAN_STEP_PX) * out          # from outside, inward
    at = P0[:, None, :] + ts[None, :, None] * N0[:, None, :]
    g = raw_gradient(image)
    v = cv2.remap(g, (at[..., 0] - 0.5).astype(np.float32), (at[..., 1] - 0.5).astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    offset = np.full(len(P0), np.nan)
    ev = np.zeros(len(P0))
    for i, row in enumerate(v):
        top = float(row.max())
        if top <= 0:
            continue
        peak = (row[1:-1] >= row[:-2]) & (row[1:-1] > row[2:]) & (row[1:-1] >= SCAN_PEAK * top)
        idx = np.flatnonzero(peak)
        if not len(idx):
            continue
        k = int(idx[0]) + 1
        a, b, c = row[k - 1], row[k], row[k + 1]
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den < 0 else 0.0
        offset[i] = ts[k] + frac * (ts[1] - ts[0])
        ev[i] = b
    found = P0 + np.nan_to_num(offset)[:, None] * N0
    return {"trace": P0, "normal": N0, "found": found, "offset": offset, "evidence": ev}


def _smooth(pts: np.ndarray, closed: bool, sigma: float = 2.0) -> np.ndarray:
    k = max(1, int(round(3 * sigma)))
    w = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2)
    w /= w.sum()
    ext = np.vstack([pts[-k:], pts, pts[:k]]) if closed else np.vstack([np.repeat(pts[:1], k, 0), pts, np.repeat(pts[-1:], k, 0)])
    return np.stack([np.convolve(ext[:, i], w, mode="valid") for i in range(2)], axis=1)


def disagreeing(offsets: np.ndarray, limit: float, run: int = DISAGREE_RUN) -> np.ndarray:
    """Which points lie in a run of ``run`` or more neighbours each more than ``limit`` from the line."""
    far = np.abs(np.nan_to_num(np.asarray(offsets, float), nan=0.0)) > limit
    out = np.zeros(len(far), bool)
    i = 0
    while i < len(far):
        if far[i]:
            j = i
            while j < len(far) and far[j]:
                j += 1
            if j - i >= run:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


#: D7: two stretches of one owner cover the same outline where one's points lie within this many px of the other's
#: line (the snap's band: as far as the snap would look for the same edge), away from the other's two ends
COVER_PX = BAND_PX
#: which of two covering stretches is the measurement: the person's, else the one listed first
SOURCE_RANK = {"person": 0, "agent": 1}


def _to_polyline(P: np.ndarray, line: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each point's distance to a polyline, and whether it lies past one of the polyline's two ends (by more than
    half a ``STEP_PX``: two stretches that meet end to end do not cover each other)."""
    A, B = line[:-1], line[1:]
    E = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", E, E), 1e-12)
    raw = np.einsum("nij,ij->ni", P[:, None, :] - A[None], E) / L2[None]
    t = np.clip(raw, 0.0, 1.0)
    Q = A[None] + t[..., None] * E[None]
    d = np.linalg.norm(P[:, None, :] - Q, axis=2)
    k = np.argmin(d, axis=1)
    rows = np.arange(len(P))
    past = (raw[rows, k] - t[rows, k]) * np.sqrt(L2[k])          # px beyond the segment's end, along it
    at_end = ((k == 0) & (past < -STEP_PX / 2)) | ((k == len(E) - 1) & (past > STEP_PX / 2))
    return d[rows, k], at_end


def covered(stretches: list[dict], srcs: dict) -> list[dict | None]:
    """D7, one stretch gives one measurement: per stretch (``{owner, source, kind, id, trace}``, ``trace`` its points
    as snapped, ``STEP_PX`` apart), where a stretch of the same owner that ranks before it (``SOURCE_RANK``, then the
    order of the trace) covers it: ``{by, mask, distancePx, agrees}``, or None. A stretch of kind ``unsure`` covers
    nothing and is covered by nothing (it never enters). A covered point leaves the graph;
    the two lines agree unless ``DISAGREE_RUN`` covered points in a row lie more than three combined point sigmas
    (``sources.point_sigma``) apart."""
    out: list[dict | None] = []
    for a, sa in enumerate(stretches):
        best = None
        for b, sb in enumerate(stretches):
            if (b == a or sb["owner"] != sa["owner"] or "unsure" in (sa["kind"], sb["kind"]) or len(sb["trace"]) < 2
                    or len(sa["trace"]) < 1):
                continue
            first = (SOURCE_RANK.get(sb["source"], 9), b) < (SOURCE_RANK.get(sa["source"], 9), a)
            if not first:
                continue
            d, at_end = _to_polyline(sa["trace"], sb["trace"])
            mask = (d <= COVER_PX) & ~at_end
            # a run of DISAGREE_RUN covered points, more of them than any other stretch covers
            if disagreeing(np.where(mask, 1.0, 0.0), 0.5).any() and (best is None or mask.sum() > best["mask"].sum()):
                best = {"by": sb["id"], "mask": mask, "d": d, "kinds": (sa["kind"], sb["kind"]),
                        "sources": (sa["source"], sb["source"])}
        if best is not None:
            (ka, kb), (pa, pb) = best["kinds"], best["sources"]
            sig = [S.point_sigma(src, k, srcs) for src, k in ((pa, ka), (pb, kb)) if k != "unsure"]
            limit = 3.0 * float(np.hypot(*sig)) if len(sig) == 2 else COVER_PX
            dd = np.where(best["mask"], best["d"], 0.0)
            best = {"by": best["by"], "mask": best["mask"],
                    "distancePx": round(float(np.median(best["d"][best["mask"]])), 2),
                    "agrees": not bool(disagreeing(dd, limit).any())}
        out.append(best)
    return out


def beyond_reach(offsets: np.ndarray) -> np.ndarray:
    """The snap's offsets for the A3 test, with a point that found no edge, or stopped at the band's edge, as far
    as can be: there the snap did not find the line's edge. Without it a line whose three combined sigmas exceed the
    band (an agent that set a wide sigma) could never disagree, and a point with no edge counted as agreeing."""
    off = np.asarray(offsets, dtype=np.float64)
    return np.where(~np.isfinite(off) | (np.abs(np.nan_to_num(off)) >= BAND_PX - 0.5), np.inf, off)


def snap(image, trace: dict, cal: dict | None = None, sources: dict | None = None) -> dict:
    """Every stretch of a trace snapped to the photo's edge, and per stretch which source becomes the measurement
    (the A3 rule, see the module's docstring). ``cal``: the snap's calibration (``snap_calibration.json``);
    ``sources``: the source calibration (``tools.survey.sources``)."""
    tr = read(trace)
    cal = calibration() if cal is None else cal
    srcs = S.load(snap_cal=cal) if sources is None else sources
    img = edges._read(image)
    maps = edges.edge_maps(img)
    feats = edges.feature_stack(img)
    rows, parts, stretches, unused = [], [], [], []
    snapped = [[snap_points(maps, feats, img, np.asarray(st["points"], float)) for st in part["stretches"]]
               for part in tr["parts"]]
    flat = [{"owner": part["owner"], "source": st["source"], "kind": st["kind"], "id": st["id"],
             "trace": snapped[pi][k]["trace"]} for pi, part in enumerate(tr["parts"]) for k, st in enumerate(part["stretches"])]
    cover = iter(covered(flat, srcs))
    for pi, part in enumerate(tr["parts"]):
        outline = []
        for k, st in enumerate(part["stretches"]):
            res = snapped[pi][k]
            cov = next(cover)
            gone = cov["mask"] if cov is not None else np.zeros(len(res["trace"]), bool)
            c = cal.get("kinds", {}).get(st["kind"])
            snap_ok = bool(c and c.get("inGraph"))
            src = st["source"]
            said = {label: st[label] for label in HEURISTIC_SIGMA if st.get(label) is not None}
            widen = float(np.prod([HEURISTIC_SIGMA[label][v] for label, v in said.items()])) if said else 1.0
            ok = np.isfinite(res["offset"])
            snap_sigma = float(c["sigmaPx"]) * widen if snap_ok else None
            line_sigma = S.point_sigma(src, st["kind"], srcs) if st["kind"] != "unsure" else None
            dis = np.zeros(len(ok), bool)
            if snap_ok and line_sigma is not None:
                dis = disagreeing(beyond_reach(res["offset"]), 3.0 * float(np.hypot(snap_sigma, line_sigma)))
            disagrees = bool(dis.any())
            kept = src == "agent" and st.get("measure") == "line"
            # the A3 rule: what enters the graph from this stretch
            if st["kind"] == "unsure":
                by, why = None, "kind unsure"
            elif kept:
                by, why = src, None
            elif not snap_ok:
                by, why = src, None
            elif not disagrees:
                by, why = "snap", None
            elif src == "person":
                by, why = "person", None
            else:
                by, why = None, "awaiting look"
            rec = {"id": st["id"], "owner": part["owner"], "kind": st["kind"], "source": src,
                   "measuredBy": by, "inGraph": by is not None,
                   "snap": ("cannot measure this kind" if not snap_ok
                            else "disagrees" if disagrees else "agrees")}
            if snap_ok and ok.any():
                rec["lineOffsetPx"] = round(float(np.median(res["offset"][ok])), 3)
                rec["disagreeingPoints"] = int(dis.sum())
            if cov is not None:
                rec["coveredBy"] = {"stretch": cov["by"], "points": int(gone.sum()), "distancePx": cov["distancePx"],
                                    "agrees": cov["agrees"]}
                if gone.all():
                    rec["inGraph"] = False
                if not cov["agrees"] and not why and not disagrees:
                    unused.append({"ref": st["id"], "what": "stretch", "why": "disagrees"})
            if kept:
                rec["reason"] = st["reason"]
            if st.get("by"):
                rec["by"] = st["by"]
            if st.get("drawing"):
                rec["drawing"] = st["drawing"]
            if why:
                rec["unused"] = why
                unused.append({"ref": st["id"], "what": "stretch", "why": why})
            elif disagrees:                       # it entered, and the snap's disagreement is on record
                unused.append({"ref": st["id"], "what": "stretch", "why": "disagrees"})
            stretches.append(rec)
            line_in = by in ("person", "agent")
            sigma = snap_sigma if by == "snap" else line_sigma if line_in else None
            for i in range(len(res["trace"])):
                if not ok[i]:
                    continue
                row = {"owner": part["owner"], "kind": st["kind"], "stretch": k, "stretchId": st["id"],
                       "source": src,
                       "trace": [round(float(v), 2) for v in res["trace"][i]],
                       "normal": [round(float(v), 4) for v in res["normal"][i]],
                       "found": [round(float(v), 2) for v in res["found"][i]],
                       "offset": round(float(res["offset"][i]), 2),
                       "evidence": round(float(res["evidence"][i]), 3),
                       "atBand": bool(abs(res["offset"][i]) >= BAND_PX - 0.5),
                       "sigmaPx": sigma, "inGraph": by is not None and not gone[i],
                       "measuredBy": by if not gone[i] else None, "disagrees": bool(dis[i])}
                if gone[i]:
                    row["coveredBy"] = cov["by"]
                if said:
                    row.update(said)
                    if by == "snap" and widen > 1.0:
                        row.update({"heuristic": True, "sigmaBasis": f"calibration {c['sigmaPx']} px x {widen:g} ("
                                    + ", ".join(f"{a} {v}" for a, v in said.items()) + ")"})
                if snap_ok:
                    row["snapped"] = row["found"]
                if line_in:
                    row["found"] = row["trace"]
                    row["sigmaBasis"] = f"source {src}, kind {st['kind']}: line and point sigma in quadrature"
                if src == "person":
                    row["person"] = row["trace"]
                rows.append(row)
            outline.extend((res["trace"] if line_in or not snap_ok else res["found"]).tolist())
        parts.append({"owner": part["owner"], "closed": part["closed"],
                      "outline": [[round(u, 2), round(v, 2)] for u, v in outline]})
    h, w = img.shape[:2]
    return {"method": SNAP_METHOD, "photo": tr["photo"], "image": tr.get("image"), "size": [w, h],
            "points": rows, "parts": parts, "stretches": stretches, "features": tr["features"], "unused": unused,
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
    """The photo with the trace (thin white), the found edge per kind, points at the band's edge circled red, a
    stretch that disagrees with the snap drawn red over its length, and the features marked. For the agent's own
    look: does the found edge lie on the body's edge, and which line is right where they disagree?"""
    img = cv2.imread(str(image)) if isinstance(image, (str, Path)) else np.asarray(image).copy()
    red = {s["id"] for s in snapped.get("stretches", []) if s.get("snap") == "disagrees"}
    if trace:
        for part in read(trace)["parts"]:
            for st in part["stretches"]:
                p = np.round(np.asarray(st["points"], np.float64)).astype(np.int32)
                cv2.polylines(img, [p], False, RED if st["id"] in red else (255, 255, 255),
                              2 if st["id"] in red else 1, cv2.LINE_AA)
    for r in snapped["points"]:
        u, v = r["found"]
        cv2.circle(img, (int(round(u)), int(round(v))), 1, RED if r.get("disagrees") else COLOURS[r["kind"]], -1,
                   cv2.LINE_AA)
        if r.get("disagrees") and r.get("snapped") and r["snapped"] != r["found"]:
            su, sv = r["snapped"]
            cv2.circle(img, (int(round(su)), int(round(sv))), 1, RED, -1, cv2.LINE_AA)
        if r["atBand"]:
            cv2.circle(img, (int(round(u)), int(round(v))), 5, RED, 1, cv2.LINE_AA)
    for f in snapped.get("features", []):
        u, v = f["px"]
        cv2.drawMarker(img, (int(round(u)), int(round(v))), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
        cv2.putText(img, str(f.get("id", f.get("kind"))), (int(u) + 6, int(v) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 255, 255), 1, cv2.LINE_AA)
    y = 18
    for k, c in (*COLOURS.items(), ("disagrees", RED)):
        cv2.putText(img, k, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        y += 18
    return img


def run(image: str | Path, trace_file: str | Path, out: str | Path, *, check: bool = True) -> dict:
    """Snap a trace file; write ``snapped.json``, the check picture, and the ``unused`` list into the trace file
    (the one field of it this tool writes)."""
    raw = json.loads(Path(trace_file).read_text(encoding="utf-8"))
    res = snap(image, raw)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "snapped.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if check:
        cv2.imwrite(str(out / "trace-check.png"), check_picture(image, res, raw))
    if raw.get("unused", []) != res["unused"]:
        raw["unused"] = res["unused"]
        Path(trace_file).write_text(json.dumps(raw, indent=1) + "\n", encoding="utf-8")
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
