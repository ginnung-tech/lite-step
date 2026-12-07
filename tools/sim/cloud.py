"""A ``cloud`` (sim-solver 1.11): a value in rooms and elements, handed to a player as points per frame.

Every volumetric solver writes its picture through this module: smoke and heat in a room, temperature
through a wall, moisture in a slab. The points are for the eye. A solver hands over as few as the picture
needs, and no number in a report is read from them.

    cloud = Cloud("volume", [Value("t", "temperature", "degC", tolerance=0.25)])
    room = cloud.room("space:hall", gid, low, high, outline)            # an owner: its box (and outline)
    wall = cloud.element("wall:north", gid, box_around(points, axes))     # an owner: an oriented box
    cloud.frame(points, owner_of_each, {"t": temps})                       # frame 0, 1, ... in order
    record = cloud.write(out_dir, compress=False)                          # the item for result.json

**A frame that changes nothing repeats.** When a frame's points, owners and values are all within each
value's ``tolerance`` of the last frame written, no files are written for it: the player repeats the frame
before it. So a slow field costs only the frames where the picture changes.

**Nearness is measured in the owner's box scaled to a unit cube** (the contract). A solver places points
with that in mind: the three points through a wall's thickness stay three layers even though the wall is
thirty times longer than it is thick.

**Gaps are the solver's job** (the contract): every part of an owner needs a point of that owner nearer
than any point across a gap in it. This module does not check that; it cannot see the gaps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from tools.sim.records import SimError, gz, npy_bytes, write_json

#: Owners and values a cloud may hold (sim-solver 1.11).
MAX_OWNERS = 65_535
MAX_VALUES = 8
#: The shortest side an owner's box is given (m): a box needs some size along every axis.
LEAST_SIDE_M = 0.01
#: The model's own axes.
MODEL_AXES = np.eye(3)


@dataclass
class Value:
    """One value every point carries. ``tolerance`` is in the value's own unit."""
    id: str
    quantity: str
    unit: str
    tolerance: float = 0.0


@dataclass
class Box:
    """An owner's box in the model's frame: ``origin`` and three unit ``axes``, ``size`` along each."""
    origin: np.ndarray
    axes: np.ndarray
    size: np.ndarray

    def record(self) -> dict:
        return {"origin": [round(float(v), 6) for v in self.origin],
                "axes": [[round(float(c), 9) for c in a] for a in self.axes],
                "sizeM": [round(float(v), 6) for v in self.size]}

    def raw(self, points: np.ndarray) -> np.ndarray:
        """Points as three numbers from 0 to 65535 across the box (clipped onto it)."""
        local = (np.asarray(points, dtype=np.float64) - self.origin) @ self.axes.T / self.size
        return np.round(np.clip(local, 0.0, 1.0) * 65535.0).astype("<u2")

    def place(self, raw: np.ndarray) -> np.ndarray:
        """Where stored points lie, in the model's frame (what a player reads back)."""
        return self.origin + (np.asarray(raw, dtype=np.float64) / 65535.0 * self.size) @ self.axes


def box_around(points: np.ndarray, axes: np.ndarray = MODEL_AXES, grow: float = 0.0) -> Box:
    """The box with ``axes`` (rows, unit vectors square to each other) around ``points``, grown by ``grow`` m."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(pts):
        raise ValueError("a box needs at least one point")
    axes = np.asarray(axes, dtype=np.float64)
    local = pts @ axes.T
    lo, hi = local.min(axis=0) - grow, local.max(axis=0) + grow
    size = np.maximum(hi - lo, LEAST_SIDE_M)
    lo = (lo + hi) / 2 - size / 2
    return Box(origin=lo @ axes, axes=axes, size=size)


def upright_axes(normal: Sequence[float]) -> np.ndarray:
    """Axes for an element by the way its surface faces: along it, through it (``normal`` made level) and up.

    A surface that faces mostly up or down (a roof, a floor) takes the model's own axes."""
    n = np.asarray(normal, dtype=np.float64)
    level = np.array([n[0], n[1], 0.0])
    if abs(n[2]) > 0.7 or np.linalg.norm(level) < 1e-6:
        return MODEL_AXES.copy()
    through = level / np.linalg.norm(level)
    up = np.array([0.0, 0.0, 1.0])
    along = np.cross(through, up)
    return np.array([along, through, up])


@dataclass
class _Frame:
    raw: np.ndarray        # (N, 3) <u2
    owner: np.ndarray      # (N,) <u2
    values: dict[str, np.ndarray]


@dataclass
class Cloud:
    """A cloud being made: its owners, then its frames in order."""
    id: str
    values: list[Value]
    owners: list[dict] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    frames: list[Optional[_Frame]] = field(default_factory=list)   # None: repeats the frame before
    _last: Optional[_Frame] = None

    def __post_init__(self) -> None:
        if not 1 <= len(self.values) <= MAX_VALUES:
            raise ValueError(f"a cloud holds 1 to {MAX_VALUES} values")
        names = [v.id for v in self.values]
        if len(set(names)) != len(names) or {"points", "owner"} & set(names):
            raise ValueError(f"value ids must be unique and not 'points' or 'owner': {names}")

    def _owner(self, row: dict, box: Box) -> int:
        if len(self.owners) >= MAX_OWNERS:
            raise SimError("cloud", f"more than {MAX_OWNERS} owners")
        self.owners.append({**row, **box.record()})
        self.boxes.append(box)
        return len(self.owners) - 1

    def room(self, ref: str, global_id: Optional[str], low: Iterable[float], high: Iterable[float],
             outline: Optional[list] = None) -> int:
        """A room as an owner: its box (model axes) and, when known, its shadow on the floor."""
        low, high = np.asarray(list(low), dtype=np.float64), np.asarray(list(high), dtype=np.float64)
        size = np.maximum(high - low, LEAST_SIDE_M)
        row = {"ref": ref, "globalId": global_id, "in": "space"}
        if outline is not None and len(outline) >= 3:
            row["outline"] = [[round(float(x), 6), round(float(y), 6)] for x, y in outline]
        return self._owner(row, Box(origin=low, axes=MODEL_AXES.copy(), size=size))

    def element(self, ref: str, global_id: Optional[str], box: Box) -> int:
        """An element as an owner, with its box."""
        return self._owner({"ref": ref, "globalId": global_id, "in": "element"}, box)

    def frame(self, points: np.ndarray, owner: np.ndarray, values: dict[str, np.ndarray]) -> bool:
        """The next frame. Returns whether files are written for it (False: it repeats the one before)."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        own = np.asarray(owner, dtype=np.int64).reshape(-1)
        if len(own) != len(pts):
            raise ValueError("one owner per point")
        if len(own) and (own.min() < 0 or own.max() >= len(self.owners)):
            raise ValueError("an owner index outside the cloud's owners")
        raw = np.zeros((len(pts), 3), dtype="<u2")
        for o in np.unique(own):
            raw[own == o] = self.boxes[int(o)].raw(pts[own == o])
        vals = {}
        for v in self.values:
            data = np.asarray(values[v.id], dtype=np.float64).reshape(-1)
            if len(data) != len(pts):
                raise ValueError(f"value {v.id}: one number per point")
            vals[v.id] = data.astype("<f4")
        now = _Frame(raw=raw, owner=own.astype("<u2"), values=vals)
        if self._last is not None and self._same(self._last, now):
            self.frames.append(None)
            return False
        self.frames.append(now)
        self._last = now
        return True

    def _same(self, a: _Frame, b: _Frame) -> bool:
        if a.raw.shape != b.raw.shape or not np.array_equal(a.raw, b.raw) or not np.array_equal(a.owner, b.owner):
            return False
        for v in self.values:
            x, y = a.values[v.id].astype(np.float64), b.values[v.id].astype(np.float64)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                return False
            known = ~np.isnan(x)
            if len(x[known]) and np.abs(x[known] - y[known]).max() > v.tolerance:
                return False
        return True

    def write(self, out: Path, *, compress: bool = False) -> dict:
        """Writes ``out/<id>/``: owners, and every frame that does not repeat. Returns the item for result.json."""
        if not self.owners:
            raise SimError(self.id, "a cloud needs at least one owner")
        if not self.frames or self.frames[0] is None:
            raise SimError(self.id, "frame 0 must be written")
        base = Path(out) / self.id
        write_json(base / "owners.json", self.owners)
        suffix = ".npy.gz" if compress else ".npy"
        spans = {v.id: [np.inf, -np.inf] for v in self.values}
        for f, frame in enumerate(self.frames):
            if frame is None:
                continue
            files = {"points": npy_bytes(frame.raw, "<u2"), "owner": npy_bytes(frame.owner, "<u2")}
            for v in self.values:
                files[v.id] = npy_bytes(frame.values[v.id], "<f4")
                known = frame.values[v.id][np.isfinite(frame.values[v.id])].astype(np.float64)
                if len(known):
                    spans[v.id] = [min(spans[v.id][0], float(known.min())), max(spans[v.id][1], float(known.max()))]
            for name, data in files.items():
                target = base / name / f"{f:05d}{suffix}"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(gz(data) if compress else data)
        return {"id": self.id, "kind": "cloud", "owners": f"{self.id}/owners.json",
                "values": [{"id": v.id, "quantity": v.quantity, "unit": v.unit,
                            "range": _range(spans[v.id]), "tolerance": v.tolerance} for v in self.values]}


def _range(span: list[float]) -> list[float]:
    """The true range over every frame written (the values as stored, <f4); [0, 0] for a value with no data at all."""
    lo, hi = span
    return [0.0, 0.0] if not np.isfinite(lo) else [lo, hi]
