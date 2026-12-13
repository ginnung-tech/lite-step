"""Who or what produced a pixel, and how far off that source is: ``source_calibration.json``.

Every pixel that enters the factor graph names its source (spec "Pixel evidence by source", D3, A4):

- ``person``: a person's drawn line (``tools.survey.person``) or a mark made in Datum's correction workspace;
- ``agent``: a line or point the agent placed after looking at the photo;
- ``snap``: the fixed method that follows the photo's edge along a trace (``tools.survey.trace.SNAP_METHOD``);
- ``detector``: code that finds edges with no trace. It has no entry yet: it enters the graph only as a captured
  tool with a calibration of its own.

A source's error is measured against known truth, never chosen. A line's points share an error (a hand drifts for a
stretch, an edge finder follows one blur), so each source has, per kind of edge:

- ``biasPx``: the median signed distance from the true outline, positive outside the body;
- ``sigmaLinePx``: how far a whole line sits off (the spread of the lines' own medians);
- ``sigmaPointPx``: the scatter of points about their own line's median;
- ``correlationPx``: the length along a line over which point errors move together. A line gives one row of
  evidence per this length (``tools.survey.parts`` ``outline_line``), not one per pixel;
- ``outlierShare``: the share of points more than ``OUTLIER_PX`` off;
- ``points``, ``lines``, ``from``: how much it was measured on, and which render sets; ``by`` (agent only): the
  model the figures were taken from.

``status`` per source: ``measured`` (a calibration on seeds kept for calibration), ``provisional`` (measured, but on
too little or on a test seed) or ``set`` (stated, not measured). Only ``measured`` makes a factor a
``measurement``; the rest are ``uncalibrated`` and say so.

The snap's per-point figures live in ``snap_calibration.json`` (``calibrate_snap.py``); this file names the length
and the status, and ``load`` fills each kind from there, so the two never disagree.

**These are defaults, and the agent sets the sigmas, for now** (spec D4, decided 2026-12-13: the agent's task is to
model the model, not to pass a statistical exam). The tools use this file's figures when the agent gives none; the
agent may override any of them with a one-line reason, in one table (``check_sigmas``; the result's ``sigmas``,
factortest-result 1.1). Each factor records where its sigma came from (``sigmaFrom``: ``calibration`` or ``agent``,
and the reason); an agent-set sigma makes it ``uncalibrated``. One rule holds, and the factor builder checks it
(``resolve``), not the loading: a sigma for pixels the agent placed or its own code found (``agent``,
``detector``) lies above the one a person's lines of that kind get. The snap is exempt: it is a fixed, calibrated
tool. There is one ``agent`` entry for all models and one ``person`` entry for all people.

``line_statistics`` turns lines of signed errors against a truth into these fields; ``calibrate_sources.py`` (a
source's traces against a render set) and ``calibrate_snap.py`` (the snap) both use it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CALIBRATION = Path(__file__).with_name("source_calibration.json")
SNAP_CALIBRATION = Path(__file__).with_name("snap_calibration.json")
SOURCES = ("person", "agent", "snap")
#: who may name a sigma in the agent's table (a detector has no defaults here: its sigma is always the agent's)
SIGMA_SOURCES = ("person", "agent", "detector", "snap")
#: sources whose sigma must lie above a person's of the same kind (D4)
ABOVE_PERSON = ("agent", "detector")
#: what a sigma in the table applies to: a kind of edge, a typed point, or every kind
SIGMA_KINDS = ("sky", "ground", "shadow", "body", "contact", "cast", "point", "any")
SIGMA_FROM = ("calibration", "agent")
#: the kinds of edge a source is calibrated for (``unsure`` is never measured)
MEASURED_KINDS = ("sky", "ground", "shadow", "body", "contact", "cast")
STATUSES = ("measured", "provisional", "set")
FIELDS = ("biasPx", "sigmaLinePx", "sigmaPointPx", "correlationPx", "outlierShare", "points", "lines")
OUTLIER_PX = 5.0
#: the distances between two points of one line over which their errors' correlation is measured (px)
BINS = (0, 3, 6, 12, 20, 30, 45, 70, 110, 170, 260)
MIN_PAIRS = 30


def _num(v, where: str, *, positive: bool = False, allow_none: bool = False):
    if v is None and allow_none:
        return None
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or (positive and v <= 0):
        raise ValueError(f"{where}: {v!r} is not a {'positive ' if positive else ''}number")
    return float(v)


def _check_entry(name: str, kind: str, e: dict) -> dict:
    where = f"source_calibration {name}/{kind}"
    out = dict(e)
    out["biasPx"] = _num(e.get("biasPx", 0.0), f"{where} biasPx")
    out["sigmaPointPx"] = _num(e.get("sigmaPointPx"), f"{where} sigmaPointPx", positive=True)
    out["sigmaLinePx"] = _num(e.get("sigmaLinePx"), f"{where} sigmaLinePx", positive=True, allow_none=name == "snap")
    out["correlationPx"] = _num(e.get("correlationPx"), f"{where} correlationPx", positive=True)
    return out


def _snap_kinds(entry: dict, snap_cal: dict) -> dict:
    """The snap's kinds, from ``snap_calibration.json``: its point sigma, bias and outliers; the length and the
    line's spread from there when ``calibrate_snap`` measured them, else this file's."""
    out = {}
    for kind, c in (snap_cal.get("kinds") or {}).items():
        if not c or not c.get("inGraph") or c.get("sigmaPx") is None:
            continue
        out[kind] = {"biasPx": c.get("biasPx", 0.0), "sigmaPointPx": c["sigmaPx"],
                     "sigmaLinePx": c.get("sigmaLinePx", entry.get("sigmaLinePx")),
                     "correlationPx": c.get("correlationPx", entry.get("correlationPx")),
                     "outlierShare": c.get("outlierShare"), "points": c.get("points")}
    return out


def check(doc: dict, snap_cal: dict | None = None) -> dict:
    """``doc`` (a ``source_calibration.json``) checked and with the snap's kinds filled in; ``ValueError`` when it
    breaks a rule (see the module's docstring)."""
    sources = doc.get("sources")
    if not isinstance(sources, dict) or set(sources) != set(SOURCES):
        raise ValueError(f"source_calibration names exactly the sources {SOURCES}, not {sorted(sources or {})}")
    out = {"about": doc.get("about"), "sources": {}}
    for name in SOURCES:
        s = sources[name]
        if s.get("status") not in STATUSES:
            raise ValueError(f"source_calibration {name}: status {s.get('status')!r} is not one of {STATUSES}")
        if name == "snap":
            from .trace import SNAP_METHOD, calibration
            if s.get("method") != SNAP_METHOD:
                raise ValueError(f"source_calibration snap: method {s.get('method')!r}, the snap is {SNAP_METHOD!r}")
            kinds = _snap_kinds(s, calibration() if snap_cal is None else snap_cal)
        else:
            kinds = s.get("kinds") or {}
            missing = [k for k in MEASURED_KINDS if k not in kinds]
            if missing:
                raise ValueError(f"source_calibration {name}: no figures for the kinds {missing}")
        out["sources"][name] = {**{k: v for k, v in s.items() if k != "kinds"},
                                "kinds": {k: _check_entry(name, k, e) for k, e in kinds.items()}}
    return out


def load(path: str | Path | None = None, snap_cal: dict | None = None) -> dict:
    """The checked source calibration (``CALIBRATION`` unless ``path``)."""
    p = Path(path) if path else CALIBRATION
    return check(json.loads(p.read_text(encoding="utf-8")), snap_cal)


def entry(source: str, kind: str, cal: dict | None = None) -> dict:
    """One source's figures for one kind of edge, with ``status``, the factor ``kind`` it gives
    (``measurement`` or ``uncalibrated``) and a ``basis`` that says where the figures come from. ``KeyError`` when
    the source has none for the kind (the snap on a kind it cannot measure)."""
    cal = load() if cal is None else cal
    if source not in SOURCES:
        raise ValueError(f"source {source!r} is not one of {SOURCES}")
    s = cal["sources"][source]
    if kind not in s["kinds"]:
        raise KeyError(f"source {source} has no calibration for the kind {kind!r}")
    e = dict(s["kinds"][kind])
    line = e["sigmaLinePx"]
    e.update({"source": source, "edgeKind": kind, "status": s["status"],
              "factorKind": "measurement" if s["status"] == "measured" else "uncalibrated",
              "basis": f"source_calibration.json {source}/{kind} ({s['status']}): {s.get('basis', '')}".rstrip(": ")})
    if line is None:   # the snap's shared part along a stretch is not measured: take its point sigma, said so
        e["sigmaLinePx"] = e["sigmaPointPx"]
        e["basis"] += "; sigmaLinePx not measured, its point sigma taken"
        e["factorKind"] = "uncalibrated"
    return e


# -- the agent's sigmas (D4) -------------------------------------------------------------------------------------

def check_sigmas(table) -> list[dict]:
    """The agent's sigma table (the result's ``sigmas``, factortest-result 1.1), checked: each row a ``source``
    (``SIGMA_SOURCES``), a ``kind`` (``SIGMA_KINDS``), optional ``photos``, ``sigmaLinePx`` and/or
    ``sigmaPointPx``, ``from`` (``calibration`` or ``agent``) and, from the agent, a ``reason``. ``ValueError``
    otherwise; an override with no reason is refused."""
    if table is None:
        return []
    if not isinstance(table, list):
        raise ValueError("sigmas: a list of rows")
    out = []
    for i, r in enumerate(table):
        w = f"sigmas[{i}]"
        if not isinstance(r, dict):
            raise ValueError(f"{w}: an object")
        extra = set(r) - {"source", "kind", "photos", "sigmaLinePx", "sigmaPointPx", "from", "reason"}
        if extra:
            raise ValueError(f"{w}: {sorted(extra)} not fields of a sigma")
        if r.get("source") not in SIGMA_SOURCES:
            raise ValueError(f"{w}.source: one of {SIGMA_SOURCES}, not {r.get('source')!r}")
        if r.get("kind") not in SIGMA_KINDS:
            raise ValueError(f"{w}.kind: one of {SIGMA_KINDS}, not {r.get('kind')!r}")
        if r.get("from", "agent") not in SIGMA_FROM:
            raise ValueError(f"{w}.from: one of {SIGMA_FROM}")
        if "sigmaLinePx" not in r and "sigmaPointPx" not in r:
            raise ValueError(f"{w}: sigmaLinePx, sigmaPointPx or both")
        row = {"source": r["source"], "kind": r["kind"], "from": r.get("from", "agent")}
        for f in ("sigmaLinePx", "sigmaPointPx"):
            if f in r:
                row[f] = _num(r[f], f"{w}.{f}", positive=True)
        if "photos" in r:
            if not (isinstance(r["photos"], list) and r["photos"] and all(isinstance(x, str) and x for x in r["photos"])):
                raise ValueError(f"{w}.photos: a list of photo ids")
            row["photos"] = list(r["photos"])
        if row["from"] == "agent":
            reason = r.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{w}: a sigma the agent sets carries its reason (one line: why this figure)")
            row["reason"] = reason.strip()
        out.append(row)
    return out


def pick(table: list[dict] | None, source: str, kind: str, photo: str | None = None) -> dict | None:
    """The agent's row for ``source`` on ``kind`` in ``photo``: one naming the photo before one for every photo,
    one naming the kind before ``any``. None when the table has none (the defaults stand)."""
    best, rank = None, -1
    for r in check_sigmas(table):
        if r["source"] != source or r["kind"] not in (kind, "any"):
            continue
        if "photos" in r and photo not in r["photos"]:
            continue
        k = 2 * ("photos" in r) + (r["kind"] == kind)
        if k > rank:
            best, rank = r, k
    return best


def resolve(source: str, kind: str, cal: dict | None = None, *, sigma: dict | None = None,
            sigma_reason: str | None = None) -> dict:
    """The figures a factor of ``source`` on ``kind`` is built with: the defaults (``entry``), with the agent's
    ``sigma`` (``{"sigmaPointPx", "sigmaLinePx"}``, either or both) over them. Adds ``sigmaFrom`` (``calibration``
    or ``agent``) and, from the agent, ``sigmaReason``; an agent-set sigma makes the factor ``uncalibrated``.
    Refused (``ValueError``): an override with no reason, and a sigma for ``agent`` or ``detector`` at or below the
    one a person's lines of the kind get (D4; the snap is exempt). A ``detector`` has no defaults: it needs both."""
    cal = load() if cal is None else cal
    sigma = {k: v for k, v in (sigma or {}).items() if k in ("sigmaPointPx", "sigmaLinePx") and v is not None}
    if source == "detector":
        if set(sigma) != {"sigmaPointPx", "sigmaLinePx"}:
            raise ValueError("a detector has no default sigma: give sigmaPointPx and sigmaLinePx, with a reason")
        e = dict(entry("agent", kind, cal))
        e.update(source="detector", status="set", basis="the agent's, for a detector")
    else:
        e = dict(entry(source, kind, cal))
    e["sigmaFrom"] = "calibration"
    if sigma:
        if not isinstance(sigma_reason, str) or not sigma_reason.strip():
            raise ValueError(f"a sigma set for {source}/{kind} ({sigma}) needs its reason (one line: why this figure)")
        e.update({k: _num(v, f"{source}/{kind} {k}", positive=True) for k, v in sigma.items()})
        e.update(sigmaFrom="agent", sigmaReason=sigma_reason.strip(), factorKind="uncalibrated",
                 basis=f"set by the agent: {sigma_reason.strip()}")
    if source in ABOVE_PERSON and kind in MEASURED_KINDS:
        person = entry("person", kind, cal)
        for f in ("sigmaPointPx", "sigmaLinePx"):
            if e[f] <= person[f]:
                raise ValueError(f"{source}/{kind}: {f} {e[f]:g} is at or below a person's ({person[f]:g}). Pixels "
                                 "the agent placed or its own code found count less than a person's line (spec D4)")
    return e


def as_result_row(e: dict, photos: list[str] | None = None) -> dict:
    """One row of the result's ``sigmas`` table for figures ``resolve`` gave."""
    row = {"source": e["source"], "kind": e["edgeKind"], "sigmaLinePx": round(float(e["sigmaLinePx"]), 4),
           "sigmaPointPx": round(float(e["sigmaPointPx"]), 4), "from": e["sigmaFrom"]}
    if photos:
        row["photos"] = list(photos)
    if e["sigmaFrom"] == "agent":
        row["reason"] = e["sigmaReason"]
    return row


def point_sigma(source: str, kind: str, cal: dict | None = None) -> float:
    """A single point's whole error (its line's offset and its own scatter, in quadrature): for a tool that takes
    points one by one, and for the three-sigma test of a line against the snap (A3)."""
    e = entry(source, kind, cal)
    return float(math.hypot(e["sigmaLinePx"], e["sigmaPointPx"]))


# -- measuring a source against a truth -------------------------------------------------------------------------

def correlation(lines: list[tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    """How alike two points' errors are, by their distance along one line: per bin of ``BINS``, the pairs and the
    correlation (``None`` with fewer than ``MIN_PAIRS`` pairs). Each line's median is taken off first: that part is
    the line's shared offset. ``lines``: (points N x 2, signed errors N) per line."""
    pairs = []
    for q, e in lines:
        q, e = np.asarray(q, float), np.asarray(e, float)
        if len(e) < 4:
            continue
        e = e - np.median(e)
        a, b = np.triu_indices(len(e), 1)
        pairs.append(np.c_[np.linalg.norm(q[a] - q[b], axis=1), e[a] * e[b], 0.5 * (e[a] ** 2 + e[b] ** 2)])
    P = np.vstack(pairs) if pairs else np.zeros((0, 3))
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (P[:, 0] >= lo) & (P[:, 0] < hi)
        n = int(m.sum())
        den = float(P[m, 2].sum())
        out.append({"fromPx": lo, "toPx": hi, "pairs": n,
                    "correlation": round(float(P[m, 1].sum()) / den, 3) if n >= MIN_PAIRS and den > 0 else None})
    return out


def correlation_length(bins: list[dict]) -> float | None:
    """The length over which a line's point errors move together: twice the area under the correlation, from
    distance 0 to the first bin where it is no longer positive. Leading bins with too few pairs count as fully
    correlated (the length is rounded up, never down: too short counts one error several times). ``None`` when
    no bin was measured."""
    area, seen = 0.0, False
    for b in bins:
        r = b["correlation"]
        if r is None:
            if seen:
                break
            area += b["toPx"] - b["fromPx"]
            continue
        seen = True
        if r <= 0:
            break
        area += r * (b["toPx"] - b["fromPx"])
    return round(2.0 * area, 1) if seen else None


def line_statistics(lines: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """A source's figures (the module's fields) from lines measured against a truth: per line its points (N x 2,
    px, in order) and their signed errors (px, positive outside the body)."""
    lines = [(np.asarray(q, float), np.asarray(e, float)) for q, e in lines if len(e)]
    if not lines:
        return {"points": 0, "lines": 0}
    e = np.concatenate([x for _, x in lines])
    medians = np.array([float(np.median(x)) for _, x in lines])
    within = [1.4826 * float(np.median(np.abs(x - np.median(x)))) for _, x in lines if len(x) >= 3]
    bins = correlation(lines)
    return {"biasPx": round(float(np.median(e)), 3),
            "sigmaLinePx": round(float(medians.std()), 3) if len(lines) >= 2 else None,
            "sigmaPointPx": round(float(np.median(within)), 3) if within else None,
            "correlationPx": correlation_length(bins),
            "outlierShare": round(float(np.mean(np.abs(e) > OUTLIER_PX)), 4),
            "points": int(len(e)), "lines": len(lines), "correlation": bins}
