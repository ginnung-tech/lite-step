"""What a solve says about a camera, and the hypotheses it holds (contract ``cameras`` 1.2; a 1.1 solution is
still read).

    errs = solution.validate(doc)                # a ``solution``: the schema, then what it cannot see
    errs = solution.validate(doc, "hypotheses")  # ``survey/hypotheses.json``
    hid = solution.hypothesis_id(assignments, evidence_refs)
    cid = solution.candidate_id("path", evidence_refs)
    solution.append_hypotheses(path, records)    # append-only, like ``cameras.json``

The ids are hashes of what defines the thing, never its place in a list, so they hold across recomputation and
reordering (spec "Candidate details").
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from tools.cameras import model

STATUSES = ("converged-point", "converged-set", "inconsistent", "non-converged")
#: a converged-point's candidate holds at least this share of the weight
POINT_WEIGHT = 0.95


def _hash(prefix: str, payload: Any) -> str:
    return prefix + hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:6]


def hypothesis_id(assignments: dict, evidence_refs) -> str:
    """A hypothesis's id: a hash of its assignments and the evidence that defines them."""
    return _hash("h-", {"a": dict(sorted(assignments.items())), "e": sorted(set(evidence_refs))})


def candidate_id(representation: str, evidence_refs) -> str:
    """A candidate's id: a hash of its representation class and the evidence that defines it."""
    return _hash("c-", {"r": representation, "e": sorted(set(evidence_refs))})


def _candidate_gaps(c: dict, where: str) -> list[str]:
    n = len(c["parameters"])
    errs = []
    if "covariance" in c:
        C = c["covariance"]
        if len(C) != n or any(len(r) != n for r in C):
            errs.append(f"{where}: its covariance is not {n} x {n} (its parameters)")
    for kind in ("observable", "free"):
        for i, d in enumerate(c[kind]):
            if len(d["vector"]) != n:
                errs.append(f"{where}.{kind}[{i}]: a vector of {len(d['vector'])} over {n} parameters")
    return errs


def _solution_gaps(doc: dict) -> list[str]:
    errs = []
    for i, c in enumerate(doc["candidates"]):
        errs += _candidate_gaps(c, f"candidates[{i}]")
    if doc["status"] == "converged-point":
        cands = doc["candidates"]
        if any(c["free"] for c in cands):
            errs.append("a converged-point whose candidate has a free direction is a converged-set")
        weights = [c["weight"] for c in cands]
        if len(cands) > 1 and not any(w is not None and w >= POINT_WEIGHT for w in weights):
            errs.append(f"a converged-point needs one candidate with {POINT_WEIGHT:.0%} of the weight or more")
    if doc.get("scale", {}).get("kind") == "unobservable":
        frames = {doc["camera"]["pose"]["frame"]["kind"], *(c["pose"]["frame"]["kind"] for c in doc["candidates"])}
        if frames != {"relative"}:
            errs.append("an unobservable scale needs every pose in the relative frame: its distances are no metres")
    return errs


def _hypotheses_gaps(doc: dict) -> list[str]:
    ids = {r["id"] for r in doc["records"]}
    return [f"records[{i}]: into {r['into']!r} names no hypothesis in the file"
            for i, r in enumerate(doc["records"]) if "into" in r and r["into"] not in ids]


def validate(doc: Any, target: str = "solution") -> list[str]:
    """Every way ``doc`` breaks ``cameras`` 1.2's ``solution`` (or 1.1's) or ``hypotheses``: the schema, then what
    it cannot check (sizes against ``parameters``, a converged point's weight and free directions, ``into``, an
    unobservable scale outside the relative frame)."""
    if target not in ("solution", "hypotheses"):
        raise ValueError(f"target {target!r}: solution or hypotheses")
    errs = model.validate(doc, target)
    if errs:
        return errs
    return _solution_gaps(doc) if target == "solution" else _hypotheses_gaps(doc)


def current(records: list) -> dict:
    """Each hypothesis's current state: its last record."""
    out = {}
    for r in records:
        out[r["id"]] = r
    return out


def append_hypotheses(path: Path, records: list) -> Path:
    """Append records to ``hypotheses.json`` (made when missing); refused when the result breaks the contract.
    Earlier records are never rewritten."""
    path = Path(path)
    doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"version": "1.1", "records": []}
    doc["records"] = [*doc["records"], *[_plain(r) for r in records]]
    errs = validate(doc, "hypotheses")
    if errs:
        raise ValueError(f"{path}: the hypotheses would break contract cameras 1.1:\n  " + "\n  ".join(errs[:10]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return path


def _plain(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v
