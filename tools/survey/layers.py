"""Layers and evidence scenes: what a viewer shows that is not an IFC element.

A **layer** is a point cloud and camera frames in the model's frame. An **evidence scene** is a small
layer around one claim: how a measurement was made against video or lidar. Both are prepared here,
ahead of time, so that a viewer only reads and draws:

- a cloud becomes an octree of tiles (each level adds points to the ones above), every tile at most
  65,536 points, positions as 16-bit integers in the tile's own box, one ``.npy`` (gzip) per array;
- the tiles stay in the reconstruction's OWN frame, and the record carries the similarity transform
  to the model's frame, so a better alignment changes twelve numbers and no tile;
- an evidence scene holds at most 250,000 points in at most 8 tiles, with no levels of detail.

Building is deterministic: the same points give the same tiles and the same hashes.

numpy only (OpenCV, already a survey dependency, for frame thumbnails).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

VERSION = "1.0"
TILE_MAX_POINTS = 65536
#: Cells per tile and axis. 40^3 = 64,000 cells, one point each at most, so a tile never overflows.
CELLS_PER_TILE = 40
MAX_LEVELS = 8
SCENE_MAX_POINTS = 250_000
SCENE_MAX_TILES = 8
SCENE_MAX_FRAMES = 4
THUMBNAIL_PX = 1024
UNKNOWN_DEVIATION = -32768
#: The most one array file may unpack to.
MAX_ARRAY_BYTES = 256 * 1024 * 1024
ELEMENT_TYPES = ("|u1", "<u2", "<i2", "<u4", "<f2", "<f4")
CLAIM_TOOLS = ("survey depth", "survey shape", "survey inspect", "manual")  # survey inspect: retired, kept so its old claims still read
#: layers 1.2: bounds on a transform, for records of every version
SCALE_MIN, SCALE_MAX = 0.0001, 10000.0
TRANSLATION_MAX_M = 10_000_000.0
#: layers 1.5: a round's evidence scene says "1.1", its `round`, and may say source.kind "survey"
EVIDENCE_VERSIONS = ("1.0", "1.1")
ROUND_EVIDENCE = "1.1"
_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")


class LayerError(ValueError):
    """A layer or a scene that cannot be written, or a record that breaks the contract."""


# ------------------------------------------------------------------------ arrays

def npy_bytes(array: np.ndarray, descr: str) -> bytes:
    """``array`` as a NumPy ``.npy`` 1.0 file with element type ``descr`` (little-endian, C order)."""
    if descr not in ELEMENT_TYPES:
        raise LayerError(f"element type {descr!r} is not one the contract reads")
    data = np.ascontiguousarray(array, dtype=np.dtype(descr))
    shape = "(" + ", ".join(str(s) for s in data.shape) + ("," if data.ndim == 1 else "") + ")"
    header = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (descr, shape)
    total = 10 + len(header) + 1
    header += " " * ((64 - total % 64) % 64) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header.encode("ascii") + data.tobytes()


def read_npy(path: Path) -> np.ndarray:
    """An array written by :func:`npy_bytes` (``.npy`` or ``.npy.gz``), checked as the contract says."""
    raw = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        raw = _gunzip(raw, Path(path).name)
    if raw[:6] != b"\x93NUMPY" or raw[6:8] != b"\x01\x00":
        raise LayerError(f"{Path(path).name} is not a .npy 1.0 file")
    (hlen,) = struct.unpack("<H", raw[8:10])
    header = raw[10:10 + hlen].decode("ascii")
    descr = re.search(r"'descr'\s*:\s*'([^']*)'", header)
    order = re.search(r"'fortran_order'\s*:\s*(True|False)", header)
    shape = re.search(r"'shape'\s*:\s*\(([^)]*)\)", header)
    if not (descr and order and shape) or descr.group(1) not in ELEMENT_TYPES or order.group(1) != "False":
        raise LayerError(f"{Path(path).name}: a header the contract does not read ({header.strip()})")
    dims = tuple(int(p) for p in shape.group(1).split(",") if p.strip())
    if not 1 <= len(dims) <= 4 or any(d <= 0 for d in dims):
        raise LayerError(f"{Path(path).name}: shape {dims} is not one to four positive dimensions")
    dtype = np.dtype(descr.group(1))
    payload = raw[10 + hlen:]
    if len(payload) != int(np.prod(dims)) * dtype.itemsize:
        raise LayerError(f"{Path(path).name}: {len(payload)} payload bytes for shape {dims} of {descr.group(1)}")
    return np.frombuffer(payload, dtype=dtype).reshape(dims)


def _gunzip(data: bytes, name: str) -> bytes:
    """A gzip member, unpacked up to :data:`MAX_ARRAY_BYTES`: an array file is never allowed to
    expand without limit."""
    unpacker = zlib.decompressobj(wbits=31)
    try:
        out = unpacker.decompress(data, MAX_ARRAY_BYTES + 1)
    except zlib.error as exc:
        raise LayerError(f"{name} is not a gzip file ({exc})") from exc
    if len(out) > MAX_ARRAY_BYTES:
        raise LayerError(f"{name} unpacks to more than {MAX_ARRAY_BYTES} bytes")
    return out


def _gz(data: bytes) -> bytes:
    return gzip.compress(data, compresslevel=9, mtime=0)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


# ------------------------------------------------------------------------- tiles

@dataclass
class Cloud:
    """Points in their own frame (metres or whatever unit the reconstruction solved in)."""
    xyz: np.ndarray                         # (N, 3) float64
    rgb: Optional[np.ndarray] = None        # (N, 3) uint8
    deviation_mm: Optional[np.ndarray] = None   # (N,) float; NaN = not measured
    confidence: Optional[np.ndarray] = None     # (N,) uint8

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float64).reshape(-1, 3)
        n = len(self.xyz)
        if n == 0:
            raise LayerError("a cloud needs at least one point")
        if not np.isfinite(self.xyz).all():
            raise LayerError("the cloud holds points that are not finite")
        for name in ("rgb", "deviation_mm", "confidence"):
            a = getattr(self, name)
            if a is not None and len(a) != n:
                raise LayerError(f"{name} has {len(a)} values for {n} points")

    def take(self, keep: np.ndarray) -> "Cloud":
        pick = lambda a: None if a is None else np.asarray(a)[keep]  # noqa: E731
        return Cloud(self.xyz[keep], pick(self.rgb), pick(self.deviation_mm), pick(self.confidence))

    @property
    def attributes(self) -> list[str]:
        return [n for n in ("rgb", "deviation_mm", "confidence") if getattr(self, n) is not None]


def _level_split(xyz: np.ndarray, remaining: np.ndarray, root_min: np.ndarray, spacing: float) -> np.ndarray:
    """Of the points ``remaining`` (indices), one per cell of ``spacing``: the one nearest its cell's
    centre, the lowest index on a tie. Returns their indices, ascending."""
    p = xyz[remaining]
    cell = np.floor((p - root_min) / spacing).astype(np.int64)
    centre = (cell + 0.5) * spacing + root_min
    dist = ((p - centre) ** 2).sum(axis=1)
    order = np.lexsort((remaining, dist, cell[:, 2], cell[:, 1], cell[:, 0]))
    sorted_cells = cell[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (sorted_cells[1:] != sorted_cells[:-1]).any(axis=1)
    return np.sort(remaining[order[first]])


def write_tiles(cloud: Cloud, out_dir: Path, *, single_level: bool = False,
                max_levels: int = MAX_LEVELS) -> dict:
    """Write ``cloud`` as prepared tiles under ``out_dir`` and return the index (also written there
    as ``points.json``). ``single_level`` writes every point at level 0 (an evidence scene).

    A point is stored once, at the coarsest level whose grid still has a free cell for it. Points left
    after ``max_levels`` are not stored; the index's ``count`` says what is, and ``dropped`` in the
    return value says how many were not.
    """
    out_dir = Path(out_dir)
    xyz = cloud.xyz
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    size = float(max((hi - lo).max(), 1e-9))
    spacing0 = size / CELLS_PER_TILE
    levels: list[np.ndarray] = []
    remaining = np.arange(len(xyz))
    if single_level:
        levels.append(remaining)
        remaining = remaining[:0]
    else:
        for level in range(max_levels):
            if len(remaining) == 0:
                break
            chosen = _level_split(xyz, remaining, lo, spacing0 / (2 ** level))
            levels.append(chosen)
            remaining = np.setdiff1d(remaining, chosen, assume_unique=True)
    dropped = int(len(remaining))

    tiles: list[dict] = []
    level_docs: list[dict] = []
    for level, idx in enumerate(levels):
        if single_level:
            # No octree: chunks of at most 65,536 points in index order.
            groups = [(f"L0/{k}_0_0", idx[s:s + TILE_MAX_POINTS]) for k, s in enumerate(range(0, len(idx), TILE_MAX_POINTS))]
        else:
            per_axis = 2 ** level
            cell = np.minimum(np.floor((xyz[idx] - lo) / (size / per_axis)).astype(np.int64), per_axis - 1)
            keys = cell[:, 0] * per_axis * per_axis + cell[:, 1] * per_axis + cell[:, 2]
            groups = []
            for key in np.unique(keys):
                members = idx[keys == key]
                x, rest = divmod(int(key), per_axis * per_axis)
                y, z = divmod(rest, per_axis)
                groups.append((f"L{level}/{x}_{y}_{z}", members))
        for tile_id, members in groups:
            if len(members) > TILE_MAX_POINTS:      # cannot happen with CELLS_PER_TILE = 40; refuse, never truncate
                raise LayerError(f"tile {tile_id} would hold {len(members)} points")
            tiles.append(_write_tile(cloud, members, out_dir, tile_id, level))
        level_docs.append({"level": level, "spacingM": spacing0 / (2 ** level) if not single_level else 0.0,
                           "tiles": len(groups), "points": int(len(idx))})
    index = {"points": VERSION, "count": int(sum(t["points"] for t in tiles)), "compression": "gzip",
             "bounds": {"min": lo.tolist(), "max": hi.tolist()}, "attributes": cloud.attributes,
             "levels": level_docs, "tiles": tiles}
    refuse(check_points(index), "points.json")
    _write_json(out_dir / "points.json", index)
    return {"index": index, "dropped": dropped}


def _write_tile(cloud: Cloud, members: np.ndarray, out_dir: Path, tile_id: str, level: int) -> dict:
    p = cloud.xyz[members]
    lo, hi = p.min(axis=0), p.max(axis=0)
    span = hi - lo
    q = np.where(span > 0, np.rint((p - lo) / np.where(span > 0, span, 1.0) * 65535.0), 0.0)
    arrays = {"pos": npy_bytes(q, "<u2")}
    if cloud.rgb is not None:
        arrays["rgb"] = npy_bytes(np.asarray(cloud.rgb)[members], "|u1")
    if cloud.deviation_mm is not None:
        d = np.asarray(cloud.deviation_mm, dtype=np.float64)[members]
        stored = np.where(np.isnan(d), UNKNOWN_DEVIATION, np.clip(np.rint(d), -32767, 32767))
        arrays["deviation_mm"] = npy_bytes(stored, "<i2")
    if cloud.confidence is not None:
        arrays["confidence"] = npy_bytes(np.asarray(cloud.confidence)[members], "|u1")
    hashes = {}
    for name, data in arrays.items():
        packed = _gz(data)
        target = out_dir / f"{tile_id}.{name}.npy.gz"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(packed)
        hashes[name] = _sha(packed)
    return {"id": tile_id, "level": level, "box": {"min": lo.tolist(), "max": hi.tolist()},
            "points": int(len(members)), "sha256": hashes}


def read_tiles(index_path: Path) -> Cloud:
    """The cloud a ``points.json`` describes, decoded (for checks and tests: a viewer reads tiles itself)."""
    index_path = Path(index_path)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    refuse(check_points(index), index_path.name)
    ext = ".npy.gz" if index["compression"] == "gzip" else ".npy"
    parts: dict[str, list[np.ndarray]] = {"xyz": []}
    for tile in index["tiles"]:
        lo, hi = np.array(tile["box"]["min"]), np.array(tile["box"]["max"])
        q = read_npy(index_path.parent / f"{tile['id']}.pos{ext}").astype(np.float64)
        parts["xyz"].append(lo + q / 65535.0 * (hi - lo))
        for name in index["attributes"]:
            parts.setdefault(name, []).append(read_npy(index_path.parent / f"{tile['id']}.{name}{ext}"))
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    dev = cat.get("deviation_mm")
    if dev is not None:
        dev = np.where(dev == UNKNOWN_DEVIATION, np.nan, dev.astype(np.float64))
    return Cloud(cat["xyz"], cat.get("rgb"), dev, cat.get("confidence"))


# --------------------------------------------------------------------------- PLY

_PLY_TYPES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
              "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
              "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def read_ply(path: Path) -> Cloud:
    """Vertices of a PLY (ascii or binary, either byte order): x y z, and red green blue,
    ``deviation_mm`` and ``confidence`` when the file has them."""
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise LayerError(f"{Path(path).name} is not a PLY file")
    body = raw[raw.find(b"\n", end) + 1:]
    fmt, count, props, in_vertex = "", 0, [], False
    for line in raw[:end].decode("ascii", errors="replace").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "format":
            fmt = words[1]
        elif words[0] == "element":
            in_vertex = words[1] == "vertex"
            if in_vertex:
                count = int(words[2])
        elif words[0] == "property" and in_vertex:
            if words[1] == "list":
                raise LayerError(f"{Path(path).name}: a list property on vertices is not read")
            props.append((words[2], _PLY_TYPES[words[1]]))
    names = [n for n, _ in props]
    if not {"x", "y", "z"} <= set(names) or count == 0:
        raise LayerError(f"{Path(path).name} has no vertices with x, y and z")
    if fmt == "ascii":
        table = np.loadtxt(body.decode("ascii").splitlines()[:count], dtype=np.float64, ndmin=2)
        cols = {n: table[:, i] for i, n in enumerate(names)}
    else:
        order = "<" if fmt == "binary_little_endian" else ">"
        dtype = np.dtype([(n, order + t) for n, t in props])
        rows = np.frombuffer(body, dtype=dtype, count=count)
        cols = {n: rows[n] for n in names}
    xyz = np.stack([cols["x"], cols["y"], cols["z"]], axis=1).astype(np.float64)
    rgb = None
    if {"red", "green", "blue"} <= set(names):
        rgb = np.stack([cols["red"], cols["green"], cols["blue"]], axis=1).astype(np.uint8)
    dev = cols["deviation_mm"].astype(np.float64) if "deviation_mm" in cols else None
    conf = cols["confidence"].astype(np.uint8) if "confidence" in cols else None
    return Cloud(xyz, rgb, dev, conf)


# ----------------------------------------------------------------- the contract

def _no(path: str, reason: str) -> dict:
    return {"path": path, "reason": reason}


def refuse(bad: Optional[dict], what: str) -> None:
    if bad is not None:
        at = f" at {bad['path']}" if bad["path"] else ""
        raise LayerError(f"{what}{at}: {bad['reason']}")


def _keys(obj: Any, required: Sequence[str], optional: Sequence[str], path: str) -> Optional[dict]:
    if not isinstance(obj, dict):
        return _no(path, "must be an object")
    for k in obj:
        if k not in required and k not in optional:
            return _no(f"{path}.{k}" if path else str(k), "unknown key")
    for k in required:
        if k not in obj:
            return _no(f"{path}.{k}" if path else k, "required")
    return None


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _whole(v: Any) -> bool:
    return _num(v) and float(v) == int(v)


def _vec3(v: Any, path: str) -> Optional[dict]:
    if not isinstance(v, list) or len(v) != 3 or not all(_num(c) for c in v):
        return _no(path, "must be [x, y, z]")
    return None


def _rel(v: Any, path: str) -> Optional[dict]:
    if not isinstance(v, str) or not v:
        return _no(path, "must be a non-empty string")
    parts = v.split("/")
    if v.startswith("/") or "\\" in v or ":" in v or ".." in parts or "" in parts:
        return _no(path, "must be relative to the record, forward slashes, no '..'")
    return None


def _box(v: Any, path: str) -> Optional[dict]:
    bad = _keys(v, ["min", "max"], [], path)
    for k in ("min", "max"):
        bad = bad or _vec3(v[k], f"{path}.{k}")
    if bad:
        return bad
    if any(a > b for a, b in zip(v["min"], v["max"])):
        return _no(path, "min is above max")
    return None


def check_transform(t: Any, path: str = "transform") -> Optional[dict]:
    bad = _keys(t, ["scale", "rotation", "translation", "to", "units"], [], path)
    if bad:
        return bad
    if not _num(t["scale"]) or t["scale"] <= 0:
        return _no(f"{path}.scale", "must be a positive number")
    # layers 1.2: bounds for records of every version (Datum refuses a record past them)
    if not SCALE_MIN <= t["scale"] <= SCALE_MAX:
        return _no(f"{path}.scale", f"must be {SCALE_MIN} to {SCALE_MAX:g}")
    rot = t["rotation"]
    if not isinstance(rot, list) or len(rot) != 3 or any(_vec3(r, "") for r in rot):
        return _no(f"{path}.rotation", "must be three rows of three numbers")
    r = np.array(rot, dtype=np.float64)
    if not np.allclose(r @ r.T, np.eye(3), atol=1e-6) or abs(np.linalg.det(r) - 1.0) > 1e-6:
        return _no(f"{path}.rotation", "must be a rotation: orthonormal with determinant +1 (no shear, no mirror)")
    bad = _vec3(t["translation"], f"{path}.translation")
    if bad:
        return bad
    if any(abs(float(v)) > TRANSLATION_MAX_M for v in t["translation"]):
        return _no(f"{path}.translation", f"each component is within +-{TRANSLATION_MAX_M:,.0f} m")
    if t["to"] != "ifc":
        return _no(f"{path}.to", "must be 'ifc'")
    if t["units"] != "m":
        return _no(f"{path}.units", "must be 'm'")
    return None


def check_alignment(a: Any, path: str = "alignment") -> Optional[dict]:
    bad = _keys(a, ["method", "gate", "points"], [], path)
    if bad:
        return bad
    if a["method"] not in ("points", "transform", "identity"):
        return _no(f"{path}.method", "must be points, transform or identity")
    bad = _keys(a["gate"], ["passed", "rmsMm", "limitMm"], [], f"{path}.gate")
    if bad:
        return bad
    if not isinstance(a["gate"]["passed"], bool):
        return _no(f"{path}.gate.passed", "must be true or false")
    if not isinstance(a["points"], list):
        return _no(f"{path}.points", "must be an array")
    if a["method"] == "points" and not a["points"]:
        return _no(f"{path}.points", "method 'points' needs its points")
    for i, p in enumerate(a["points"]):
        bad = _keys(p, ["recon", "world", "residualMm", "by"], [], f"{path}.points[{i}]")
        if bad:
            return bad
    return None


def check_points(doc: Any) -> Optional[dict]:
    bad = _keys(doc, ["points", "count", "compression", "bounds", "attributes", "levels", "tiles"], [], "")
    if bad:
        return bad
    if doc["points"] != VERSION:
        return _no("points", f"this tool reads points {VERSION}")
    if doc["compression"] not in ("gzip", "none"):
        return _no("compression", "must be gzip or none")
    bad = _box(doc["bounds"], "bounds")
    if bad:
        return bad
    for i, name in enumerate(doc["attributes"]):
        if name not in ("rgb", "deviation_mm", "confidence"):
            return _no(f"attributes[{i}]", "must be rgb, deviation_mm or confidence")
    if not isinstance(doc["levels"], list) or not doc["levels"]:
        return _no("levels", "must be a non-empty array")
    total = 0
    for i, level in enumerate(doc["levels"]):
        bad = _keys(level, ["level", "spacingM", "tiles", "points"], [], f"levels[{i}]")
        if bad:
            return bad
        if level["level"] != i:
            return _no(f"levels[{i}].level", "levels are numbered from 0 with no gaps")
        total += int(level["points"])
    if not isinstance(doc["tiles"], list) or not doc["tiles"]:
        return _no("tiles", "must be a non-empty array")
    for i, tile in enumerate(doc["tiles"]):
        p = f"tiles[{i}]"
        bad = _keys(tile, ["id", "level", "box", "points", "sha256"], [], p)
        if bad:
            return bad
        if not re.fullmatch(r"L[0-9]+/[0-9]+_[0-9]+_[0-9]+", str(tile["id"])):
            return _no(f"{p}.id", "must be L<level>/<x>_<y>_<z>")
        bad = _box(tile["box"], f"{p}.box")
        if bad:
            return bad
        if not _whole(tile["points"]) or not 1 <= tile["points"] <= TILE_MAX_POINTS:
            return _no(f"{p}.points", f"a tile holds 1 to {TILE_MAX_POINTS} points")
        for name in ["pos", *doc["attributes"]]:
            if not re.fullmatch(r"[0-9a-f]{64}", str(tile["sha256"].get(name, ""))):
                return _no(f"{p}.sha256.{name}", "every tile has every listed array, with its sha256")
    if doc["count"] != total:
        return _no("count", f"must equal the sum of the levels' points ({total})")
    return None


def check_frames(doc: Any) -> Optional[dict]:
    bad = _keys(doc, ["frames", "items"], [], "")
    if bad:
        return bad
    if doc["frames"] != VERSION:
        return _no("frames", f"this tool reads frames {VERSION}")
    for i, f in enumerate(doc["items"]):
        p = f"items[{i}]"
        bad = _keys(f, ["id", "image", "w", "h", "sha256", "camera"], ["source"], p) or _rel(f["image"], f"{p}.image")
        if bad:
            return bad
        bad = _keys(f["camera"], ["kind", "viewPoint", "direction", "upVector", "fieldOfView", "imageW", "imageH"],
                    ["principalPointPx", "distortion"], f"{p}.camera")
        if bad:
            return bad
        if f["camera"]["kind"] != "perspective":
            return _no(f"{p}.camera.kind", "a frame has a perspective camera")
    return None


def check_layer(doc: Any) -> Optional[dict]:
    bad = _keys(doc, ["layers", "id", "title", "source", "transform", "alignment", "modelCommit", "items"], [], "")
    if bad:
        return bad
    if doc["layers"] != VERSION:
        return _no("layers", f"this tool reads layers {VERSION}")
    if not isinstance(doc["id"], str) or not _ID.fullmatch(doc["id"]):
        return _no("id", "must match [a-z0-9][a-z0-9-]{0,62}")
    bad = _keys(doc["source"], ["kind", "tool", "by", "created", "inputs"], [], "source")
    if bad:
        return bad
    if doc["source"]["kind"] not in ("video", "lidar", "photos", "other"):
        return _no("source.kind", "must be video, lidar, photos or other")
    bad = check_transform(doc["transform"]) or check_alignment(doc["alignment"])
    if bad:
        return bad
    if doc["modelCommit"] is not None and not re.fullmatch(r"[0-9a-f]{40}", str(doc["modelCommit"])):
        return _no("modelCommit", "must be a 40-character commit id or null")
    if not isinstance(doc["items"], list) or not doc["items"]:
        return _no("items", "must be a non-empty array")
    seen = set()
    for i, item in enumerate(doc["items"]):
        p = f"items[{i}]"
        if not isinstance(item, dict) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,30}", str(item.get("id", ""))):
            return _no(f"{p}.id", "must match [a-z0-9][a-z0-9_-]{0,30}")
        if item["id"] in seen:
            return _no(f"{p}.id", "duplicate item id")
        seen.add(item["id"])
        if item.get("kind") not in ("points", "mesh", "frames"):
            return _no(f"{p}.kind", "must be points, mesh or frames")
        want = {"points": ["id", "kind", "index"], "mesh": ["id", "kind", "file", "sha256"], "frames": ["id", "kind", "file"]}
        bad = _keys(item, want[item["kind"]], [], p)
        key = "index" if item["kind"] == "points" else "file"
        bad = bad or _rel(item[key], f"{p}.{key}")
        if bad:
            return bad
    return None


def check_scene(doc: Any) -> Optional[dict]:
    bad = _keys(doc, ["evidence", "id", "title", "claim", "source", "modelCommit", "transform", "alignment", "box",
                      "cloud", "frames", "measurements", "section", "view"], ["round"], "")
    if bad:
        return bad
    if doc["evidence"] not in EVIDENCE_VERSIONS:
        return _no("evidence", f"this tool reads evidence {' and '.join(EVIDENCE_VERSIONS)}")
    if "round" in doc:
        if doc["evidence"] != ROUND_EVIDENCE:
            return _no("round", f"round needs an evidence {ROUND_EVIDENCE} scene")
        if not _whole(doc["round"]) or doc["round"] < 1:
            return _no("round", "must be a whole number of 1 or more")
    if not isinstance(doc["id"], str) or not _ID.fullmatch(doc["id"]):
        return _no("id", "must match [a-z0-9][a-z0-9-]{0,62}")
    bad = _keys(doc["claim"], ["text", "refs", "valueMm", "toleranceMm", "method", "from"], [], "claim")
    if bad:
        return bad
    if not isinstance(doc["claim"]["refs"], list) or not doc["claim"]["refs"]:
        return _no("claim.refs", "a claim is about at least one element")
    if not _num(doc["claim"]["toleranceMm"]) or doc["claim"]["toleranceMm"] <= 0:
        return _no("claim.toleranceMm", "must be positive")
    bad = _keys(doc["claim"]["from"], ["tool", "round", "finding"], [], "claim.from")
    if bad:
        return bad
    if doc["claim"]["from"]["tool"] not in CLAIM_TOOLS:
        return _no("claim.from.tool", "must be one of " + ", ".join(CLAIM_TOOLS))
    bad = _keys(doc["source"], ["kind", "layer"], [], "source")
    if bad:
        return bad
    kinds = ("video", "lidar", "photos", "survey") if doc["evidence"] == ROUND_EVIDENCE else ("video", "lidar", "photos")
    if doc["source"]["kind"] not in kinds:
        return _no("source.kind", "must be " + ", ".join(kinds))
    if not re.fullmatch(r"[0-9a-f]{40}", str(doc["modelCommit"])):
        return _no("modelCommit", "must be a 40-character commit id")
    bad = check_transform(doc["transform"]) or check_alignment(doc["alignment"]) or _box(doc["box"], "box")
    if bad:
        return bad
    if doc["cloud"] is not None:
        bad = _keys(doc["cloud"], ["index"], [], "cloud") or _rel(doc["cloud"]["index"], "cloud.index")
        if bad:
            return bad
    if doc["frames"] is not None:
        bad = _rel(doc["frames"], "frames")
        if bad:
            return bad
    if not isinstance(doc["measurements"], list):
        return _no("measurements", "must be an array")
    for i, m in enumerate(doc["measurements"]):
        p = f"measurements[{i}]"
        bad = _keys(m, ["id", "from", "to", "evidenceMm", "modelMm", "differenceMm", "label"], [], p)
        bad = bad or _vec3(m["from"], f"{p}.from") or _vec3(m["to"], f"{p}.to")
        if bad:
            return bad
        if abs(m["differenceMm"] - (m["evidenceMm"] - m["modelMm"])) > 1e-6:
            return _no(f"{p}.differenceMm", "must be evidenceMm minus modelMm")
    if doc["cloud"] is None and doc["frames"] is None and not doc["measurements"]:
        return _no("measurements", "a scene shows at least one of cloud, frames and measurements")
    if doc["section"] is not None:
        bad = _keys(doc["section"], ["location", "direction"], [], "section")
        bad = bad or _vec3(doc["section"]["location"], "section.location") or _vec3(doc["section"]["direction"], "section.direction")
        if bad:
            return bad
        if abs(float(np.linalg.norm(doc["section"]["direction"])) - 1.0) > 1e-6:
            return _no("section.direction", "must be a unit vector")
    if not isinstance(doc["view"], dict):
        return _no("view", "must be a view")
    return None


def check_scene_cloud(index: dict) -> Optional[dict]:
    if index["count"] > SCENE_MAX_POINTS:
        return _no("cloud", f"an evidence scene's cloud holds at most {SCENE_MAX_POINTS} points (this one: {index['count']})")
    if len(index["tiles"]) > SCENE_MAX_TILES:
        return _no("cloud", f"an evidence scene's cloud has at most {SCENE_MAX_TILES} tiles")
    if any(t["level"] != 0 for t in index["tiles"]):
        return _no("cloud", "an evidence scene's cloud has no levels of detail")
    return None


# ------------------------------------------------------------- layers and scenes

def transform_of(alignment: Any) -> dict:
    """The contract's ``transform`` from a survey :class:`~tools.survey.recon.Alignment`."""
    return {"scale": float(alignment.scale), "rotation": np.asarray(alignment.rotation, dtype=np.float64).tolist(),
            "translation": np.asarray(alignment.translation, dtype=np.float64).tolist(), "to": "ifc", "units": "m"}


def alignment_record(alignment: Any, spec: Optional[dict], limit_mm: float) -> dict:
    """The contract's ``alignment``: the survey's own gate and, for a fit from points, each pair with
    its residual."""
    points = []
    if alignment.method == "points":
        for pair, residual in zip((spec or {}).get("points", []), alignment.per_point_m):
            points.append({"recon": [float(c) for c in pair["recon"]], "world": [float(c) for c in pair["world"]],
                           "residualMm": round(float(residual) * 1000.0, 1), "by": str(pair.get("by", "heimdal"))})
    rms = 0.0
    if alignment.per_point_m:
        rms = float(np.sqrt(np.mean(np.square(alignment.per_point_m))) * 1000.0)
    return {"method": alignment.method, "gate": {"passed": alignment.gate == "passed", "rmsMm": round(rms, 1), "limitMm": limit_mm},
            "points": points}


def world_of(xyz: np.ndarray, transform: dict) -> np.ndarray:
    """Points of a layer's own frame in the model's frame: ``scale * rotation * p + translation``."""
    r = np.asarray(transform["rotation"], dtype=np.float64)
    return float(transform["scale"]) * (np.asarray(xyz, dtype=np.float64) @ r.T) + np.asarray(transform["translation"])


def frames_from_survey(workdir: Path, out_dir: Path, source_ids: Optional[Sequence[str]] = None,
                       limit: Optional[int] = None, *, one_per_frame: bool = False) -> dict:
    """``frames.json`` and thumbnails for the survey's sources that have a passed PERSPECTIVE camera
    (their latest version). Cameras in ``survey/cameras.json`` are already in the model's frame.

    ``one_per_frame`` (a layer) writes ``frames-<n>.json`` per frame instead, named in the result's ``files``:
    Datum shows a whole frames item when a view looks through one of its frames, so with every picture in one
    item the other cameras were drawn across the photo (as ``tools/duck`` found, 2026-12-13). An evidence
    scene keeps its one ``frames.json`` (its contract names one file)."""
    import cv2

    survey = Path(workdir) / "survey"
    sources = {s["id"]: s for s in json.loads((survey / "sources.json").read_text(encoding="utf-8"))["sources"]}
    latest: dict[str, dict] = {}
    for cam in json.loads((survey / "cameras.json").read_text(encoding="utf-8"))["cameras"]:
        if cam["gate"] == "passed" and cam["camera"]["kind"] == "perspective":
            if cam["source"] not in latest or cam["version"] > latest[cam["source"]]["version"]:
                latest[cam["source"]] = cam
    wanted = list(source_ids) if source_ids else sorted(latest)
    items = []
    for sid in wanted:
        if sid not in latest:
            raise LayerError(f"source {sid!r} has no passed perspective camera")
        from .intake import confined

        image = cv2.imread(str(confined(survey, sources[sid]["file"])), cv2.IMREAD_COLOR)
        if image is None:
            raise LayerError(f"source {sid!r}: {sources[sid]['file']} cannot be read as a picture")
        h, w = image.shape[:2]
        scale = min(1.0, THUMBNAIL_PX / max(w, h))
        if scale < 1.0:
            image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise LayerError(f"source {sid!r}: its thumbnail could not be written")
        rel = f"frames/{sid}.jpg"
        (out_dir / "frames").mkdir(parents=True, exist_ok=True)
        (out_dir / rel).write_bytes(encoded.tobytes())
        camera = {k: latest[sid]["camera"][k] for k in ("kind", "viewPoint", "direction", "upVector", "fieldOfView", "imageW", "imageH")}
        for extra in ("principalPointPx", "distortion"):
            if latest[sid]["camera"].get(extra) is not None:
                camera[extra] = latest[sid]["camera"][extra]
        items.append({"id": sid, "image": rel, "w": int(image.shape[1]), "h": int(image.shape[0]),
                      "sha256": _sha(encoded.tobytes()), "source": f"survey/{sources[sid]['file']}", "camera": camera})
        if limit is not None and len(items) >= limit:
            break
    doc = {"frames": VERSION, "items": items}
    refuse(check_frames(doc), "frames.json")
    if not one_per_frame:
        _write_json(out_dir / "frames.json", doc)
        return doc
    files = []
    for n, item in enumerate(items, 1):
        _write_json(out_dir / f"frames-{n}.json", {"frames": VERSION, "items": [item]})
        files.append(f"frames-{n}.json")
    for old in sorted(Path(out_dir).glob("frames*.json")):  # a rewrite with fewer frames leaves none behind
        if old.name not in files and re.fullmatch(r"frames(-\d+)?\.json", old.name):
            old.unlink()
    return dict(doc, files=files)


def write_layer(out_dir: Path, *, layer_id: str, title: str, source: dict, transform: dict, alignment: dict,
                model_commit: Optional[str], cloud: Optional[Cloud] = None,
                frames: Sequence[str] = ()) -> dict:
    """Write ``layer.json`` under ``out_dir`` (``model/layers/<id>/``), with the cloud as tiles under
    ``cloud/``. ``frames`` names the frames files already there (``frames_from_survey(..., one_per_frame=True)``),
    one item each."""
    out_dir = Path(out_dir)
    items, report = [], {}
    if cloud is not None:
        report = write_tiles(cloud, out_dir / "cloud")
        items.append({"id": "cloud", "kind": "points", "index": "cloud/points.json"})
    for n, rel in enumerate(frames, 1):
        items.append({"id": f"f{n}", "kind": "frames", "file": rel})
    doc = {"layers": VERSION, "id": layer_id, "title": title, "source": source, "transform": transform,
           "alignment": alignment, "modelCommit": model_commit, "items": items}
    refuse(check_layer(doc), "layer.json")
    _write_json(out_dir / "layer.json", doc)
    return {"layer": doc, "points": report.get("index", {}).get("count", 0), "dropped": report.get("dropped", 0)}


def write_scene(out_dir: Path, *, scene_id: str, title: str, claim: dict, source: dict, model_commit: str,
                transform: dict, alignment: dict, box: dict, view: dict, measurements: Sequence[dict],
                cloud: Optional[Cloud] = None, frames: bool = False, section: Optional[dict] = None,
                round_n: Optional[int] = None) -> dict:
    """Write ``scene.json`` under ``out_dir`` (``model/evidence/<id>/``, or a round's
    ``survey/rounds/<n>/evidence/<id>/`` with ``round_n``: layers 1.5, evidence 1.1). ``cloud`` is cropped to
    ``box`` (the model's frame) through ``transform``; more than 250,000 points left is refused with the count."""
    out_dir = Path(out_dir)
    kept = 0
    if cloud is not None:
        world = world_of(cloud.xyz, transform)
        inside = np.all((world >= np.asarray(box["min"])) & (world <= np.asarray(box["max"])), axis=1)
        kept = int(inside.sum())
        if kept == 0:
            raise LayerError("no point of the cloud lies inside the scene's box")
        if kept > SCENE_MAX_POINTS:
            raise LayerError(f"{kept} points lie inside the scene's box; an evidence scene holds at most "
                             f"{SCENE_MAX_POINTS}: tighten the box or thin the cloud")
        index = write_tiles(cloud.take(inside), out_dir / "cloud", single_level=True)["index"]
        refuse(check_scene_cloud(index), "cloud/points.json")
    for m in measurements:
        if "differenceMm" not in m:
            m["differenceMm"] = m["evidenceMm"] - m["modelMm"]
    newer = round_n is not None or source.get("kind") == "survey"
    doc = {"evidence": ROUND_EVIDENCE if newer else VERSION, "id": scene_id,
           **({"round": int(round_n)} if round_n is not None else {}), "title": title, "claim": claim, "source": source,
           "modelCommit": model_commit, "transform": transform, "alignment": alignment, "box": box,
           "cloud": {"index": "cloud/points.json"} if cloud is not None else None,
           "frames": "frames.json" if frames else None, "measurements": list(measurements),
           "section": section, "view": view}
    refuse(check_scene(doc), "scene.json")
    _write_json(out_dir / "scene.json", doc)
    return {"scene": doc, "points": kept}


def view_onto(box: dict, direction: Sequence[float] = (0.0, 1.0, 0.0), fov: float = 50.0) -> dict:
    """A perspective view that frames ``box`` looking along ``direction`` (the model's frame)."""
    lo, hi = np.asarray(box["min"], dtype=np.float64), np.asarray(box["max"], dtype=np.float64)
    centre = (lo + hi) / 2.0
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    radius = float(np.linalg.norm(hi - lo)) / 2.0
    eye = centre - d * (radius / np.tan(np.radians(fov) / 2.0) * 1.15)
    up = [0.0, 0.0, 1.0] if abs(d[2]) < 0.99 else [0.0, 1.0, 0.0]
    xyz = lambda v: {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}  # noqa: E731
    return {"perspective_camera": {"camera_view_point": xyz(eye), "camera_direction": xyz(d),
                                   "camera_up_vector": xyz(up), "field_of_view": fov}}


# ------------------------------------------------------------------ the commands

ALIGN_LIMIT_MM = 100.0


def _head_commit(workdir: Path) -> Optional[str]:
    import subprocess

    try:
        # The folder is the process's working directory, never an argument: a path given on the
        # command line cannot be read by git as an option.
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(Path(workdir).resolve()), capture_output=True,
                             text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", sha) else None


def _inside(workdir: Path, rel: str) -> Path:
    """``rel`` under the working directory; a path given on the command line never reaches outside it."""
    from .intake import confined

    return confined(workdir, rel)


def _out_dir(workdir: Path, given: Optional[str], default: Path) -> Path:
    return _inside(workdir, given) if given else default


def _alignment(workdir: Path, align_path: Optional[str]) -> tuple[Any, Optional[dict]]:
    from .recon import alignment_from

    if not align_path:
        raise LayerError("a cloud is in its reconstruction's own frame: give --align (points known in both, "
                         "a transform, or identity with its reason)")
    spec = json.loads(_inside(workdir, align_path).read_text(encoding="utf-8"))
    return alignment_from(spec), spec


def _frame_ids(value: Optional[str]) -> tuple[bool, Optional[list[str]]]:
    if not value:
        return False, None
    return True, None if value == "all" else [v.strip() for v in value.split(",") if v.strip()]


def main_layer(args: Any, now: str) -> dict:
    """``python -m tools.survey layer``: a cloud and frames as ``model/layers/<id>/``."""
    workdir = Path(args.workdir)
    if not _ID.fullmatch(args.id):
        raise LayerError("--id must match [a-z0-9][a-z0-9-]{0,62}")
    out_dir = _out_dir(workdir, args.out, workdir / "model" / "layers" / args.id)
    want_frames, frame_ids = _frame_ids(args.frames)
    if not args.points and not want_frames:
        raise LayerError("give --points, --frames, or both")
    cloud = read_ply(_inside(workdir, args.points)) if args.points else None
    if cloud is not None:
        alignment, spec = _alignment(workdir, args.align)
        transform, record = transform_of(alignment), alignment_record(alignment, spec, ALIGN_LIMIT_MM)
    else:
        # Frames alone: the survey's cameras are already in the model's frame.
        transform = {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0], "to": "ifc", "units": "m"}
        record = {"method": "identity", "gate": {"passed": True, "rmsMm": 0.0, "limitMm": ALIGN_LIMIT_MM}, "points": []}
    frame_files = frames_from_survey(workdir, out_dir, frame_ids, one_per_frame=True)["files"] if want_frames else []
    inputs = []
    if args.points:
        inputs.append({"name": Path(args.points).name, "sha256": _sha(_inside(workdir, args.points).read_bytes())})
    source = {"kind": args.source_kind, "tool": args.tool or "tools.survey layer", "by": args.by, "created": now, "inputs": inputs}
    done = write_layer(out_dir, layer_id=args.id, title=args.title or args.id, source=source, transform=transform,
                       alignment=record, model_commit=args.model_commit or _head_commit(workdir), cloud=cloud, frames=frame_files)
    return {"layer": str(out_dir / "layer.json"), "points": done["points"], "dropped": done["dropped"],
            "gate": record["gate"], "items": [i["id"] for i in done["layer"]["items"]]}


#: what a scene from a finding shows around its elements, at least (metres): enough to see the element's
#: neighbours and the measured surface beside it
FINDING_MARGIN_M = 0.5
#: a survey source's kind -> an evidence scene's `source.kind`; the rest (drawings, viewer screenshots, renders)
#: are not evidence a scene can show (layers 1.0: video, lidar or photos)
SCENE_KIND_OF_SOURCE = {"photo": "photos"}


def _mm(v: float) -> str:
    return f"{v:,.0f}".replace("-", "−")


def _signed_mm(v: float) -> str:
    return ("+" if v > 0 else "−" if v < 0 else "±") + f"{abs(v):,.0f}"


def _box_of(scene: Any, refs: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """The model's bounds of the elements named (a finding names them by label: canonical name or GlobalId)."""
    idx = [e.index for e in scene.elements if e.label in set(refs)]
    missing = set(refs) - {scene.elements[i].label for i in idx}
    if missing:
        raise LayerError(f"the model has no element {', '.join(sorted(missing))}: was the finding measured on "
                         "another model? Run it again on this one")
    return scene.bounds_of(idx)


def _on_plane(cam: Any, px: Sequence[float], point: np.ndarray) -> np.ndarray:
    """The world point at pixel `px` on the plane through `point` square to the camera's view."""
    from .camera import OrthoCamera, basis

    _, _, fwd = basis(cam.direction, cam.up)
    if isinstance(cam, OrthoCamera):
        return cam.to_world([px], depth_m=float(point @ fwd))[0]
    origin, d = cam.ray([px])
    return origin + d[0] * (float((point - origin) @ fwd) / float(d[0] @ fwd))


def spec_from_finding(workdir: Path, report_rel: str, index: int, source_kind: Optional[str] = None,
                      scene: Any = None) -> tuple[dict, list[str], list[str]]:
    """A scene's spec from one finding of a `depth` or `shape` report (``survey/depth/<src>-v<n>.json``,
    ``survey/shape/<src>-v<n>.json``), the frame it was measured on and the GlobalIds of its elements. The numbers
    are the report's: the claim is the finding's sentence and value, the measurement a line from the model's surface
    to the measured one (a depth finding: along the camera's ray through the element's middle pixel; a shape
    finding: across the side it names, at the middle of its height). Nothing is measured here.

    `scene` is the model's `Scene` (tests); by default the report's model file is tessellated (cached)."""
    from .camera import PerspectiveCamera, basis, camera_from_contract
    from .intake import CAMERAS, DRAWING_KINDS, _read, _source, survey_dir

    path = _inside(workdir, report_rel)
    report = json.loads(path.read_text(encoding="utf-8"))
    tool = ("survey depth" if "depthMap" in report else "survey shape" if "iou" in report else None)
    if tool is None:
        raise LayerError(f"{report_rel} is neither a depth nor a shape report")
    findings = report.get("findings") or []
    if not 0 <= index < len(findings):
        raise LayerError(f"{report_rel} has {len(findings)} findings; --index {index} is not one of them")
    f = findings[index]
    src = _source(workdir.resolve(), report["source"])
    if src["kind"] in DRAWING_KINDS or (tool == "survey shape" and src["kind"] not in SCENE_KIND_OF_SOURCE):
        raise LayerError(f"{report['source']} is a {src['kind']}: an evidence scene shows video, lidar or photos "
                         "(layers 1.0), so this finding stays in its report")
    kind = source_kind or ("video" if tool == "survey depth" else SCENE_KIND_OF_SOURCE[src["kind"]])
    cams = [c for c in _read(survey_dir(workdir) / CAMERAS, "cameras")["cameras"]
            if c["source"] == report["source"] and c["version"] == report["cameraVersion"]]
    if not cams:
        raise LayerError(f"{report['source']} has no camera v{report['cameraVersion']}, which the report was "
                         "measured through")
    cam = camera_from_contract(cams[0]["camera"])
    if scene is None:
        from .scene import Scene

        scene = Scene.from_ifc(_inside(workdir, report["model"]), cache_dir=survey_dir(workdir) / ".cache")
    _, _, fwd = basis(cam.direction, cam.up)
    tol = float(report["toleranceMm"])
    where = f"{report['source']}, camera v{report['cameraVersion']}"
    if tool == "survey depth":
        if "modelMm" not in f or "centrePx" not in f:
            raise LayerError(f"{report_rel} predates scenes from findings (no modelMm/centrePx): run depth again")
        refs = [f["element"]]
        value = float(f["medianMm"])
        origin, d = cam.ray([f["centrePx"]])
        along = 1.0 if report.get("along") == "ray" else float(d[0] @ fwd)
        model_d, measured_d = f["modelMm"] / 1000.0, (f["modelMm"] - value) / 1000.0
        a, b = origin + d[0] * (model_d / along), origin + d[0] * (measured_d / along)
        model_mm, evidence_mm = float(f["modelMm"]), float(f["modelMm"]) - value
        what = "from the camera" + (" along its axis" if report.get("along") != "ray" else " along the ray")
        method = (f"median depth error over {f['pixels']:,} px of the element, frame {where}; reconstruction scale "
                  f"{report['scale']:g} m per unit")
        label = f"reconstruction {_mm(evidence_mm)} mm · model {_mm(model_mm)} mm {what} · {_signed_mm(-value)} mm"
        lo, hi = _box_of(scene, refs)
        lo = np.minimum(lo, np.minimum(a, b))
        hi = np.maximum(hi, np.maximum(a, b))
    else:
        refs = list(f.get("elements") or [])
        if not refs:
            raise LayerError(f"finding {index} of {report_rel} ({f['kind']}) names no element of the model: a scene "
                             "is about elements; write its spec by hand (--spec) and say which")
        value = float(f["meanMm"])
        side = 0 if f["side"] == report["sides"]["left"] else 1
        rows = f["rowsPx"]
        mid = (rows[0] + rows[1]) / 2.0
        band = min((bd for bd in report["bands"] if bd.get("outMm") and bd.get("model") and bd.get("picture")),
                   key=lambda bd: abs((bd["rowsPx"][0] + bd["rowsPx"][1]) / 2.0 - mid), default=None)
        if band is None:
            raise LayerError(f"{report_rel} keeps no band with both outlines: run shape again")
        lo, hi = _box_of(scene, refs)
        centre = (lo + hi) / 2.0
        y = (band["rowsPx"][0] + band["rowsPx"][1]) / 2.0
        # the outer edge of the side's outermost pixel column: a left edge is its column, a right one the next
        a = _on_plane(cam, (band["model"][side] + side, y), centre)
        b = _on_plane(cam, (band["picture"][side] + side, y), centre)
        # across the side: the model's outline from its far edge, and the picture's edge from the same place
        model_mm = (band["model"][1] - band["model"][0] + 1) * float(report["mmPerPx"][0])
        out_mm = float(band["outMm"][side])
        evidence_mm = model_mm - out_mm
        method = (f"outline edge error on the {f['side']} side over {f['heightM']:.2f} m of height, mean of "
                  f"{max(1, round(f['heightM'] / float(report['bandM'])))} bands, source {where}"
                  + ("; millimetres at the model's median depth" if isinstance(cam, PerspectiveCamera) else ""))
        label = (f"picture {_mm(evidence_mm)} mm · model {_mm(model_mm)} mm wide here · {_signed_mm(-out_mm)} mm on "
                 f"the {f['side']} side")
        lo = np.minimum(lo, np.minimum(a, b))
        hi = np.maximum(hi, np.maximum(a, b))
    pad = max(FINDING_MARGIN_M, (abs(value) + tol) / 1000.0)
    box = {"min": (lo - pad).round(3).tolist(), "max": (hi + pad).round(3).tolist()}
    leaf = refs[0].split(":")[-1] if len(refs) == 1 else f"{len(refs)} elements"
    spec = {
        "title": f"{leaf}: " + ("depth against the reconstruction" if tool == "survey depth"
                                 else "outline against the picture"),
        "sourceKind": kind,
        "claim": {"text": f["text"], "refs": refs, "valueMm": round(value, 0), "toleranceMm": tol, "method": method,
                  "from": {"tool": tool, "round": None,
                           "finding": f"{Path(report_rel).as_posix()}#{index}"}},
        "box": box,
        "measurements": [{"id": "m1", "from": [round(float(v), 4) for v in a], "to": [round(float(v), 4) for v in b],
                          "evidenceMm": round(evidence_mm, 0), "modelMm": round(model_mm, 0),
                          "differenceMm": round(evidence_mm, 0) - round(model_mm, 0), "label": label}],
        "viewDirection": [float(v) for v in fwd],
    }
    frames = [report["source"]] if isinstance(cam, PerspectiveCamera) and cams[0].get("gate") == "passed" else []
    guids = [e.guid for e in scene.elements if e.label in set(refs)]
    return spec, frames, guids


def main_scene(args: Any) -> dict:
    """``python -m tools.survey scene``: one claim with its small cloud, frames and measurements as
    ``model/evidence/<id>/``. The spec file states the claim, the box and the measurements, or ``--finding``
    takes them from a `depth` or `shape` report's finding; this tool crops, checks and writes. It measures
    nothing."""
    workdir = Path(args.workdir)
    if not _ID.fullmatch(args.id):
        raise LayerError("--id must match [a-z0-9][a-z0-9-]{0,62}")
    finding = getattr(args, "finding", None)
    if bool(args.spec) == bool(finding):
        raise LayerError("give --spec (a claim written by hand) or --finding (a depth or shape report's finding)")
    from_frames: list[str] = []
    guids: list[str] = []
    if finding:
        spec, from_frames, guids = spec_from_finding(workdir, finding, args.index, getattr(args, "source_kind", None))
        if getattr(args, "title", None):
            spec["title"] = args.title
        if getattr(args, "round", None) is not None:
            spec["claim"]["from"]["round"] = int(args.round)
        if getattr(args, "layer", None):
            spec["layer"] = args.layer
        name = Path(finding).name
    else:
        spec = json.loads(_inside(workdir, args.spec).read_text(encoding="utf-8"))
        name = Path(args.spec).name
    bad = _keys(spec, ["title", "claim", "box", "measurements", "sourceKind"], ["view", "viewDirection", "section", "layer"], "")
    refuse(bad, name)
    refuse(_box(spec["box"], "box"), name)
    out_dir = _out_dir(workdir, args.out, workdir / "model" / "evidence" / args.id)
    commit = args.model_commit or _head_commit(workdir)
    if commit is None:
        raise LayerError("an evidence scene names the model commit it was measured on: give --model-commit")
    cloud = read_ply(_inside(workdir, args.points)) if args.points else None
    if cloud is not None:
        alignment, align_spec = _alignment(workdir, args.align)
        transform, record = transform_of(alignment), alignment_record(alignment, align_spec, ALIGN_LIMIT_MM)
    else:
        transform = {"scale": 1.0, "rotation": np.eye(3).tolist(), "translation": [0.0, 0.0, 0.0], "to": "ifc", "units": "m"}
        record = {"method": "identity", "gate": {"passed": True, "rmsMm": 0.0, "limitMm": ALIGN_LIMIT_MM}, "points": []}
    want_frames, frame_ids = _frame_ids(args.frames)
    if not want_frames and from_frames:  # a finding shows the frame it was measured on
        want_frames, frame_ids = True, from_frames
    if want_frames:
        doc = frames_from_survey(workdir, out_dir, frame_ids, limit=None)
        if len(doc["items"]) > SCENE_MAX_FRAMES:
            raise LayerError(f"an evidence scene lists at most {SCENE_MAX_FRAMES} frames ({len(doc['items'])} given): name them with --frames")
    view = spec.get("view") or view_onto(spec["box"], spec.get("viewDirection") or (0.0, 1.0, 0.0))
    done = write_scene(out_dir, scene_id=args.id, title=spec["title"], claim=spec["claim"],
                       source={"kind": spec["sourceKind"], "layer": spec.get("layer")}, model_commit=commit,
                       transform=transform, alignment=record, box=spec["box"], view=view,
                       measurements=spec["measurements"], cloud=cloud, frames=want_frames, section=spec.get("section"))
    return {"scene": str(out_dir / "scene.json"), "points": done["points"], "gate": record["gate"],
            "measurements": len(done["scene"]["measurements"]), "claim": done["scene"]["claim"]["text"],
            "frames": frame_ids if want_frames else [], "viewpoint": bcf_viewpoint(view, guids)}


def bcf_viewpoint(view: dict, guids: Sequence[str]) -> dict:
    """The scene's view as a BCF viewpoint for the topic it answers: its camera, and its elements selected by
    GlobalId (BCF's own fields; a topic carries no Ginnung record). Empty selection when the GlobalIds are not
    known (a spec written by hand names canonical names)."""
    out = {k: v for k, v in view.items() if k in ("perspective_camera", "orthogonal_camera")}
    out["components"] = {"selection": [{"ifc_guid": g} for g in guids]}
    return out
