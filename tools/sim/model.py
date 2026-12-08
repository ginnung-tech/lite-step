"""What a solver reads of a model: the exports a ``solver.json`` names in ``needs``.

Read from the IFC alone, so any IFC serves, not only Lite-STEP's. Everything is in the model's
frame: metres, Z up, the IFC's coordinates.

- ``spaces``: every ``IfcSpace`` with its outline, floor level and height, and the storeys.
- ``openings``: every ``IfcDoor`` and ``IfcWindow`` with where it is, its size and its footprint.
- ``walkable``: one floor as a grid, a cell blocked where anything solid stands between ankle and
  head height. Doors stand open and are not obstacles; windows are.
- ``voxels``: the surfaces of everything solid as a 3D grid.
- ``frame``: every beam, column and member as a line with its section and stiffness, joined into a
  frame (``tools/sim/frame.py``).
- ``thermal``: every room with the walls, slabs, coverings, roofs, windows and doors that bound it, their
  areas and U-values (``tools/sim/heat.py``).

The other exports of the contract (``materials``, ``terminals``, ``surfaces``) are not built yet and
are refused by name.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from tools.sim.records import SimError, npy_bytes, write_json

#: Never an obstacle, never a voxel: drawing aids and the ground itself.
NOT_SOLID = ("IfcSpace", "IfcOpeningElement", "IfcAnnotation", "IfcVirtualElement", "IfcSite",
             "IfcGeographicElement", "IfcEarthworksElement", "IfcGrid")
#: Not read at all: no solver needs them, and reinforcement (inside the concrete) is slow to mesh.
NOT_READ = ("IfcReinforcingElement", "IfcAnnotation", "IfcVirtualElement", "IfcGrid")
#: The read model is kept per IFC file content, under this version: bump it when what is kept changes.
CACHE_VERSION = "10"
#: A cell is blocked by anything solid between these heights above the floor (metres): a step of
#: 0.3 m is walked over, a ceiling at 1.8 m is walked under.
BAND_M = (0.3, 1.8)
#: A door's or a window's footprint reaches this far either side of its plane, to pass the wall.
THROUGH_M = 0.35
MAX_CELLS = 16_000_000
BUILT_EXPORTS = ("spaces", "openings", "walkable", "voxels", "frame", "thermal", "materials")
_CHUNK_POINTS = 2_000_000


@dataclass
class Opening:
    ref: str
    global_id: str
    ifc_class: str
    origin: np.ndarray          # the middle of the bottom edge, in its plane
    along: np.ndarray           # unit vector along the width
    through: np.ndarray         # unit vector through the wall (IFC's local +Y)
    width: float
    height: float
    sill: float                 # world z of its bottom
    size_from: str              # "stated" (OverallWidth/Height), "opening" (the hole it fills) or "parts"
    half_depth: float = THROUGH_M   # half the wall it passes, plus a little

    def footprint(self, extra_depth: float = 0.0, inset: float = 0.0) -> np.ndarray:
        """The four corners in plan, counter-clockwise or clockwise as the axes give."""
        a = self.along[:2] * (self.width / 2 - inset)
        t = self.through[:2] * (self.half_depth + extra_depth)
        c = self.origin[:2]
        return np.array([c - a - t, c + a - t, c + a + t, c - a + t])

    def record(self) -> dict:
        return {"ref": self.ref, "globalId": self.global_id, "ifcClass": self.ifc_class,
                "origin": _r(self.origin), "along": _r(self.along), "through": _r(self.through),
                "widthM": round(self.width, 4), "heightM": round(self.height, 4), "sillM": round(self.sill, 4),
                "sizeFrom": self.size_from, "halfDepthM": round(self.half_depth, 4),
                "footprint": [[round(float(x), 4), round(float(y), 4)] for x, y in self.footprint()]}


@dataclass
class Model:
    path: Path
    #: product id -> (ifc class, vertices (n, 3), triangles (m, 3))
    meshes: dict[int, tuple[str, np.ndarray, np.ndarray]] = field(default_factory=dict)
    not_solid: set[int] = field(default_factory=set)
    #: doors and their parts: they stand open
    door_parts: set[int] = field(default_factory=set)
    openings: list[Opening] = field(default_factory=list)
    spaces: list[dict] = field(default_factory=list)
    storeys: list[dict] = field(default_factory=list)
    #: every product's name and GlobalId: what a result may refer to
    refs: set[str] = field(default_factory=set)
    #: product id -> (ref, GlobalId) of everything that has geometry: what a voxel can be owned by
    named: dict[int, tuple[str, str]] = field(default_factory=dict)
    #: beams, columns and members: {ref, globalId, ifcClass, meshIds, parts (GlobalIds that carry the
    #: geometry), material (what IFC states of it) | None}
    structural: list[dict] = field(default_factory=list)
    #: walls, slabs, roofs, windows and doors: {ref, globalId, ifcClass, meshIds, uStated, uStatedFrom,
    #: layers | None, materials} as IFC states them (``tools/sim/heat.py``)
    thermal: list[dict] = field(default_factory=list)
    #: where north is in the model's plan ([x, y], a unit vector) when the IFC states it, else None
    north: Optional[list[float]] = None
    #: stairs and ramps, each with its flights and landings as one: {ref, globalId, ifcClass, meshIds}
    stairs: list[dict] = field(default_factory=list)
    #: product id -> what that piece of geometry is made of, as IFC states it (``tools/sim/materials.py``)
    materials: dict[int, list[dict]] = field(default_factory=dict)

    def solid_triangles(self, *, doors_open: bool = True) -> np.ndarray:
        """Every solid triangle as (n, 3, 3)."""
        out = [v[t] for pid, (_cls, v, t) in self.meshes.items()
               if pid not in self.not_solid and not (doors_open and pid in self.door_parts) and len(t)]
        return np.concatenate(out) if out else np.zeros((0, 3, 3))


def _r(v: Iterable[float]) -> list[float]:
    return [round(float(x), 5) for x in v]


def _ref(product: Any, taken: dict[str, int]) -> str:
    """The canonical name when the model has exactly one element of that name, else the GlobalId."""
    name = (product.Name or "").strip()
    return name if name and taken.get(name) == 1 else product.GlobalId


def load(ifc_path: Path, cache_dir: Optional[Path] = None) -> Model:
    """Reads the model. With ``cache_dir``, what was read is kept there per file content, so a second
    scenario on the same model does not wait for the geometry again."""
    path = Path(ifc_path)
    if not path.is_file():
        raise SimError(str(path), "no such IFC file")
    if cache_dir is None:
        return _load(path)
    key = hashlib.sha256(path.read_bytes()).hexdigest()[:32]
    kept = Path(cache_dir) / f"model-{CACHE_VERSION}-{key}.npz"
    if kept.is_file():
        try:
            model = _unpack(kept)
            model.path = path
            return model
        except Exception as exc:  # a damaged cache file is read again from the IFC, and said
            print(f"warning: {kept.name} could not be read ({exc}); reading the IFC again", file=sys.stderr)
    model = _load(path)
    kept.parent.mkdir(parents=True, exist_ok=True)
    tmp = kept.with_name(f"{kept.stem}.{os.getpid()}.tmp.npz")
    _pack(model, tmp)
    tmp.replace(kept)
    return model


def _pack(model: Model, target: Path) -> None:
    """The read model as arrays and one JSON text: nothing that runs code when it is read back."""
    ids = sorted(model.meshes)
    verts = [model.meshes[i][1] for i in ids]
    tris = [model.meshes[i][2] for i in ids]
    facts = {"classes": [model.meshes[i][0] for i in ids], "notSolid": sorted(model.not_solid),
             "doorParts": sorted(model.door_parts), "spaces": model.spaces, "storeys": model.storeys,
             "refs": sorted(model.refs), "structural": model.structural, "thermal": model.thermal, "north": model.north,
             "stairs": model.stairs,
             "materials": {str(k): v for k, v in model.materials.items()},
             "named": {str(k): list(v) for k, v in model.named.items()},
             "openings": [{"ref": o.ref, "globalId": o.global_id, "ifcClass": o.ifc_class, "origin": o.origin.tolist(),
                           "along": o.along.tolist(), "through": o.through.tolist(), "width": o.width, "height": o.height,
                           "sill": o.sill, "sizeFrom": o.size_from, "halfDepth": o.half_depth} for o in model.openings]}
    with target.open("wb") as fh:
        np.savez_compressed(
            fh, ids=np.array(ids, dtype=np.int64),
            verts=np.concatenate(verts) if verts else np.zeros((0, 3)),
            tris=np.concatenate(tris) if tris else np.zeros((0, 3), dtype=np.int64),
            vert_counts=np.array([len(v) for v in verts], dtype=np.int64),
            tri_counts=np.array([len(t) for t in tris], dtype=np.int64),
            facts=np.frombuffer(json.dumps(facts).encode("utf-8"), dtype=np.uint8))


def _unpack(source: Path) -> Model:
    with np.load(source, allow_pickle=False) as data:
        facts = json.loads(bytes(data["facts"]).decode("utf-8"))
        ids = data["ids"].tolist()
        v_ends, t_ends = np.cumsum(data["vert_counts"]), np.cumsum(data["tri_counts"])
        verts, tris = data["verts"], data["tris"]
        model = Model(path=source)
        for n, pid in enumerate(ids):
            model.meshes[pid] = (facts["classes"][n], verts[v_ends[n] - data["vert_counts"][n]:v_ends[n]],
                                 tris[t_ends[n] - data["tri_counts"][n]:t_ends[n]])
    model.not_solid, model.door_parts = set(facts["notSolid"]), set(facts["doorParts"])
    model.spaces, model.storeys, model.refs = facts["spaces"], facts["storeys"], set(facts["refs"])
    model.structural = facts["structural"]
    model.thermal = facts["thermal"]
    model.north = facts["north"]
    model.stairs = facts["stairs"]
    model.materials = {int(k): v for k, v in facts["materials"].items()}
    model.named = {int(k): (v[0], v[1]) for k, v in facts["named"].items()}
    model.openings = [Opening(ref=o["ref"], global_id=o["globalId"], ifc_class=o["ifcClass"], origin=np.array(o["origin"]),
                              along=np.array(o["along"]), through=np.array(o["through"]), width=o["width"],
                              height=o["height"], sill=o["sill"], size_from=o["sizeFrom"], half_depth=o["halfDepth"])
                      for o in facts["openings"]]
    return model


def _load(path: Path) -> Model:
    try:
        import ifcopenshell
        import ifcopenshell.geom
        import ifcopenshell.util.element as element
        import ifcopenshell.util.placement as placement
        import ifcopenshell.util.unit as unit
    except ImportError as exc:  # pragma: no cover - a broken install
        raise SimError("ifc", "ifcopenshell is needed to read the model") from exc
    ifc = ifcopenshell.open(str(path))
    scale = float(unit.calculate_unit_scale(ifc))
    model = Model(path=path)

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    skip = [p for cls in NOT_READ for p in ifc.by_type(cls)]
    it = ifcopenshell.geom.iterator(settings, ifc, max(1, min(8, (os.cpu_count() or 4) - 2)), exclude=skip or None)
    if it.initialize():
        while True:
            shape = it.get()
            product = ifc.by_id(shape.id)
            verts = np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3)
            tris = np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3)
            model.meshes[shape.id] = (product.is_a(), verts, tris)
            if any(product.is_a(c) for c in NOT_SOLID):
                model.not_solid.add(shape.id)
            if not it.next():
                break

    _uncut_fillings(ifc, element, model)
    # In the model's order (its entity ids), never the order the iterator's threads finished in: what
    # walks the meshes numbers elements by it (the voxel owners) and lets a later one win a shared cell.
    # A model read back from the cache is in this order already (``_pack`` sorts); a fresh read was not,
    # so the same model gave two answers depending on whether it had been read before.
    model.meshes = dict(sorted(model.meshes.items()))

    names: dict[str, int] = {}
    for p in ifc.by_type("IfcProduct"):
        if p.Name:
            names[p.Name.strip()] = names.get(p.Name.strip(), 0) + 1
            model.refs.add(p.Name.strip())
        model.refs.add(p.GlobalId)

    from tools.sim import materials as sim_materials
    for pid in model.meshes:
        product = ifc.by_id(pid)
        model.named[pid] = (_ref(product, names), product.GlobalId)
        if pid not in model.not_solid:
            model.materials[pid] = sim_materials.of_product(ifc, element, product, scale)

    for cls in ("IfcDoor", "IfcWindow"):
        for product in ifc.by_type(cls):
            family = [product, *element.get_decomposition(product)]
            ids = [p.id() for p in family]
            if cls == "IfcDoor":
                model.door_parts.update(ids)
            pts = [model.meshes[i][1] for i in ids if i in model.meshes and len(model.meshes[i][1])]
            if product.ObjectPlacement is None:
                continue
            m = np.asarray(placement.get_local_placement(product.ObjectPlacement), dtype=np.float64)
            origin, x, y, z = m[:3, 3] * scale, m[:3, 0], m[:3, 1], m[:3, 2]
            if abs(z[2]) < 0.9:
                continue  # lying or leaning (a roof window, a hatch): not a way out on foot
            width = (product.OverallWidth or 0.0) * scale
            height = (product.OverallHeight or 0.0) * scale
            frame = np.column_stack([x, y, z])
            # The hole it fills says most: its width and height, and how thick the wall is there.
            hole = [model.meshes[r.RelatingOpeningElement.id()][1] for r in (product.FillsVoids or [])
                    if r.RelatingOpeningElement.id() in model.meshes and len(model.meshes[r.RelatingOpeningElement.id()][1])]
            half_depth = THROUGH_M
            if hole:
                local = (np.concatenate(hole) - origin) @ frame
                lo, hi = local.min(axis=0), local.max(axis=0)
                half_depth = float(hi[1] - lo[1]) / 2 + 0.05
            elif pts:
                local = (np.concatenate(pts) - origin) @ frame
                lo, hi = local.min(axis=0), local.max(axis=0)
            if width > 0 and height > 0:
                size_from = "stated"
                # The size is stated; where along the wall it sits is the hole's, when it fills one.
                # Not every writer puts the origin at the lower left corner: Lite-STEP puts it at the
                # bottom centre of the hole, and read as a corner that moved every way out half a
                # width sideways.
                mid_x = (lo[0] + hi[0]) / 2 if hole else width / 2
                mid_y = (lo[1] + hi[1]) / 2 if (hole or pts) else 0.0
                centre = origin + x * mid_x + y * mid_y
            elif hole or pts:
                size_from = "opening" if hole else "parts"
                width, height = float(hi[0] - lo[0]), float(hi[2] - lo[2])
                centre = origin + x * (lo[0] + hi[0]) / 2 + y * (lo[1] + hi[1]) / 2 + z * lo[2]
            else:
                continue  # no size stated and nothing to measure: it cannot be placed
            if width <= 0.3 or height <= 0.3:
                continue  # too small to pass (only a handle has a shape, say): it is not a way
            flat = np.array([x[0], x[1], 0.0])
            through = np.array([y[0], y[1], 0.0])
            if np.linalg.norm(flat) < 1e-9 or np.linalg.norm(through) < 1e-9:
                continue
            model.openings.append(Opening(
                ref=_ref(product, names), global_id=product.GlobalId, ifc_class=cls, origin=centre,
                along=flat / np.linalg.norm(flat), through=through / np.linalg.norm(through),
                width=float(width), height=float(height), sill=float(centre[2]), size_from=size_from,
                half_depth=half_depth))

    from tools.sim import frame as sim_frame
    seen_structural: set[int] = set()
    for cls in sim_frame.STRUCTURAL:
        for product in ifc.by_type(cls):
            if product.id() in seen_structural:
                continue
            seen_structural.add(product.id())
            # The geometry and the material may sit on the element or on the parts it is made of.
            family = [product, *element.get_decomposition(product)]
            carrying = [p for p in family if p.id() in model.meshes and len(model.meshes[p.id()][2])]
            material = next((m for m in (element.get_material(p) for p in family) if m is not None), None)
            if material is not None and not material.is_a("IfcMaterial"):
                inner = [m for m in ifc.traverse(material) if m.is_a("IfcMaterial")]
                material = inner[0] if inner else None
            model.structural.append({
                "ref": _ref(product, names), "globalId": product.GlobalId, "ifcClass": product.is_a(),
                "meshIds": [p.id() for p in carrying], "parts": [p.GlobalId for p in carrying],
                "material": sim_frame.material_facts(material, element.get_psets(material)) if material is not None else None})

    from tools.sim import heat as sim_heat
    model.thermal = sim_heat.envelope(ifc, element, model.meshes, model.not_solid, scale, lambda p: _ref(p, names))
    model.north = sim_heat.true_north(ifc)

    model.stairs = _stairs(ifc, element, model, lambda p: _ref(p, names))

    for storey in ifc.by_type("IfcBuildingStorey"):
        model.storeys.append({"ref": _ref(storey, names), "globalId": storey.GlobalId,
                              "elevationM": round(float(storey.Elevation or 0.0) * scale, 4)})
    model.storeys.sort(key=lambda s: s["elevationM"])

    for space in ifc.by_type("IfcSpace"):
        mesh = model.meshes.get(space.id())
        if mesh is None or not len(mesh[2]):
            continue
        outline, holes, area = _outline(mesh[1], mesh[2])
        if outline is None:
            continue
        container = element.get_container(space) or element.get_aggregate(space)
        model.spaces.append({
            "ref": _ref(space, names), "globalId": space.GlobalId, "longName": space.LongName,
            "storey": _ref(container, names) if container is not None and container.is_a("IfcBuildingStorey") else None,
            "floorM": round(float(mesh[1][:, 2].min()), 4), "heightM": round(float(np.ptp(mesh[1][:, 2])), 4),
            "areaM2": round(area, 3), "outline": outline, "holes": holes})
    return model


#: What people climb: a stair or a ramp is one thing with its flights and landings; a flight that
#: stands alone is one too.
CLIMBED = ("IfcStair", "IfcRamp")
FLIGHTS = ("IfcStairFlight", "IfcRampFlight")


def _stairs(ifc: Any, element: Any, model: Model, ref_of: Any) -> list[dict]:
    """Every stair and ramp with the pieces of geometry that are its own. A railing is not walked on."""
    found: dict[int, dict] = {}
    for pid in sorted(model.meshes):
        if pid in model.not_solid or not len(model.meshes[pid][2]):
            continue
        part = ifc.by_id(pid)
        if part.is_a("IfcRailing"):
            continue
        owner, at = None, part
        while at is not None:
            if any(at.is_a(cls) for cls in CLIMBED):
                owner = at            # the outermost: a stair of two flights is one stair
            at = element.get_aggregate(at)
        if owner is None and any(part.is_a(cls) for cls in FLIGHTS):
            owner = part
        if owner is None:
            continue
        entry = found.setdefault(owner.id(), {"ref": ref_of(owner), "globalId": owner.GlobalId,
                                              "ifcClass": next(cls for cls in (*CLIMBED, *FLIGHTS) if owner.is_a(cls)), "meshIds": []})
        entry["meshIds"].append(pid)
    return list(found.values())


def _uncut_fillings(ifc: Any, element: Any, model: Model) -> None:
    """Reads a door or a window that fills a hole, and its parts, again with no hole cut out of them.

    Read with everything else, a part has the holes of whatever it is aggregated under cut out of
    it. A door aggregated under its wall stands in that wall's hole, so nothing was left of its
    leaf, nor of a window's pane: a shut door was air, and a window had no surface."""
    import ifcopenshell.geom

    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    settings.set("disable-opening-subtractions", True)
    fillings = [p for cls in ("IfcDoor", "IfcWindow") for p in ifc.by_type(cls)
                if p.FillsVoids and element.get_aggregate(p) is not None]
    for part in [p for filling in fillings for p in (filling, *element.get_decomposition(filling))]:
        if part.id() not in model.meshes or part.Representation is None:
            continue
        try:
            shape = ifcopenshell.geom.create_shape(settings, part)
        except RuntimeError as exc:  # what was read with the rest stays, and it is said
            print(f"warning: {part.Name or part.GlobalId} could not be read without its wall's hole ({exc})", file=sys.stderr)
            continue
        model.meshes[part.id()] = (part.is_a(), np.asarray(shape.geometry.verts, dtype=np.float64).reshape(-1, 3),
                                   np.asarray(shape.geometry.faces, dtype=np.int64).reshape(-1, 3))


def _outline(verts: np.ndarray, tris: np.ndarray) -> tuple[Optional[list], list, float]:
    """A mesh's shadow on the floor: its largest outline, the holes in it, and its area."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    flat = []
    for a, b, c in verts[tris][:, :, :2]:
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) > 1e-9:
            flat.append(Polygon([a, b, c]))
    if not flat:
        return None, [], 0.0
    shadow = unary_union(flat).buffer(0)
    if shadow.geom_type == "MultiPolygon":
        shadow = max(shadow.geoms, key=lambda g: g.area)
    if shadow.is_empty or shadow.geom_type != "Polygon":
        return None, [], 0.0
    ring = lambda r: [[round(float(x), 4), round(float(y), 4)] for x, y in list(r.coords)[:-1]]  # noqa: E731
    return ring(shadow.exterior), [ring(h) for h in shadow.interiors], float(shadow.area)


# ------------------------------------------------------------------------ grids

def _surface_points(tris: np.ndarray, spacing: float) -> Iterable[np.ndarray]:
    """Points on the triangles no further apart than ``spacing``, in chunks of bounded size."""
    if not len(tris):
        return
    edges = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
    steps = np.maximum(1, np.ceil(edges / spacing)).astype(np.int64)
    levels = np.maximum(0, np.ceil(np.log2(steps))).astype(np.int64)
    for level in np.unique(levels):
        k = int(2 ** level)
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = i + j <= k
        u, v = i[keep] / k, j[keep] / k
        weights = np.stack([1 - u - v, u, v], axis=1)            # (p, 3)
        group = tris[levels == level]
        per = max(1, _CHUNK_POINTS // len(weights))
        w0, w1, w2 = (weights[None, :, c, None] for c in range(3))     # (1, p, 1) each
        for start in range(0, len(group), per):
            chunk = group[start:start + per]
            # Multiply-adds in the order einsum summed them (same bytes), without einsum's per-call cost.
            yield (w0 * chunk[:, None, 0] + w1 * chunk[:, None, 1] + w2 * chunk[:, None, 2]).reshape(-1, 3)


def _between(tris: np.ndarray, lo: float, hi: float, cell_m: float) -> np.ndarray:
    """Where the triangles have surface between two heights, in plan: points no further apart than half a cell."""
    if len(tris):
        z = tris[:, :, 2]
        tris = tris[(z.min(axis=1) < hi) & (z.max(axis=1) > lo)]
    hits = []
    for pts in _surface_points(tris, cell_m / 2):
        pts = pts[(pts[:, 2] > lo) & (pts[:, 2] < hi)]
        if len(pts):
            hits.append(pts[:, :2])
    return np.concatenate(hits) if hits else np.zeros((0, 2))


def floor_levels(model: Model) -> list[float]:
    """Every level a room stands on, lowest first; levels within 0.5 m of each other are one."""
    levels: list[float] = []
    for z in sorted(space["floorM"] for space in model.spaces):
        if not levels or z - levels[-1] > SAME_FLOOR_M:
            levels.append(float(z))
    return levels


#: Rooms whose floors are this close in height stand on one floor (metres).
SAME_FLOOR_M = 0.5
#: Above the lowest floor a cell has a floor when something solid lies in this band about the level.
SUPPORT_M = (-0.3, 0.05)
#: A stair's surface this close to a floor's level meets that floor (a riser).
STEP_M = 0.25
#: Faces that look up at least this much are walked on (a stair's treads, a ramp's slope).
LOOKS_UP = 0.5
#: Two heights of one stair in one cell this far apart mean it folds over itself.
FOLD_M = 1.0


def _looking_up(meshes: dict, ids: Iterable[int]) -> np.ndarray:
    """The faces of these solids that look up, whichever way the file wound them."""
    from tools.sim.heat import _outward

    out = [np.zeros((0, 3, 3))]
    for pid in ids:
        tris, normals, _volume = _outward(meshes[pid][1][meshes[pid][2]])
        out.append(tris[normals[:, 2] > LOOKS_UP])
    return np.concatenate(out)


def _check_layers(shape: tuple[int, ...], floors: int, stairs: int, cell_m: float) -> None:
    """A solver lays every floor and every stair side by side, each as a whole grid with a blocked
    column after it: the limit is on all of them together, not on one floor."""
    layers = floors + stairs
    cells = shape[0] * shape[1] if layers == 1 else (shape[0] + 1) * shape[1] * layers
    if cells > MAX_CELLS:
        what = f"{floors} floors" + (f" and {stairs} stairs" if stairs else "")
        raise SimError("walkable", f"{what} of {shape[0]} x {shape[1]} cells of {cell_m} m need {cells} cells: more than {MAX_CELLS}; use a larger cell")


def _stair_heights(treads: np.ndarray, lo: float, hi: float, origin: np.ndarray, shape: tuple[int, int], cell_m: float) -> tuple[np.ndarray, bool]:
    """A stair's walking surface between two floors as a grid of heights (NaN where it has none):
    the lowest of its faces that look up (``treads``), per cell. And whether it folds over itself there."""
    low = np.full(shape, np.inf)
    high = np.full(shape, -np.inf)
    # Drawn a hair into the solid, so a tread that ends on a cell's edge does not count in the next cell.
    for pts in _surface_points(_sunk(treads, cell_m * 1e-3), cell_m / 2):
        pts = pts[(pts[:, 2] > lo - 0.05) & (pts[:, 2] <= hi + 0.05)]
        idx = np.floor((pts[:, :2] - origin) / cell_m).astype(np.int64)
        keep = (idx[:, 0] >= 0) & (idx[:, 1] >= 0) & (idx[:, 0] < shape[0]) & (idx[:, 1] < shape[1])
        idx, z = idx[keep], pts[keep, 2]
        np.minimum.at(low, (idx[:, 0], idx[:, 1]), z)
        np.maximum.at(high, (idx[:, 0], idx[:, 1]), z)
    has = np.isfinite(low)
    folds = bool((has & (high - low > FOLD_M)).any())
    return np.where(has, low, np.nan), folds


def _over_stair(heights: np.ndarray, start: np.ndarray, cell_m: float) -> np.ndarray:
    """How far every cell of a stair is from ``start`` in plan, walking over it: cells are joined
    when they are neighbours and no more than a riser apart."""
    import heapq

    has = np.isfinite(heights)
    dist = np.full(heights.shape, np.inf)
    heap = [(0.0, int(i), int(j)) for i, j in zip(*np.nonzero(start))]
    for _d, i, j in heap:
        dist[i, j] = 0.0
    heapq.heapify(heap)
    while heap:
        d, i, j = heapq.heappop(heap)
        if d > dist[i, j]:
            continue
        for di, dj, step in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                             (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))):
            a, b = i + di, j + dj
            if not (0 <= a < heights.shape[0] and 0 <= b < heights.shape[1]) or not has[a, b]:
                continue
            if abs(heights[a, b] - heights[i, j]) > STEP_M:
                continue
            nd = d + step * cell_m
            if nd < dist[a, b] - 1e-12:
                dist[a, b] = nd
                heapq.heappush(heap, (nd, a, b))
    return dist


def _stair_run(heights: np.ndarray, lo: float, hi: float, cell_m: float) -> tuple[Optional[float], int]:
    """How long a stair is in plan from end to end, walking over it, and how many cells that way
    can reach. None when its surface does not lead from the lower floor to the upper one."""
    has = np.isfinite(heights)
    foot = has & (heights <= lo + STEP_M)
    head = has & (heights >= hi - STEP_M)
    if not foot.any() or not head.any():
        return None, 0
    up, down = _over_stair(heights, foot, cell_m), _over_stair(heights, head, cell_m)
    if not np.isfinite(up[head]).any():
        return None, 0
    reached = np.isfinite(up) & np.isfinite(down)
    # From where it meets one floor to where it meets the other, and the two ends themselves.
    between = float(up[head].min())
    return float(up[reached].max() + down[reached].max() - between), int(reached.sum())


def walkable_floors(model: Model, levels: list[float], *, cell_m: float = 0.1, margin_m: float = 2.0) -> tuple[dict, dict[str, np.ndarray]]:
    """Several floors as grids of one frame, with the stairs that join them (``walkable`` 1.1).

    Above the lowest floor a cell with nothing solid just under the level has no floor (code 2):
    the air beside a balcony, a stairwell. A stair is not floor: it is given as its own grid of heights.
    """
    stair_ids = {pid for stair in model.stairs for pid in stair["meshIds"]}
    solid = model.solid_triangles()
    floor_only = [v[t] for pid, (_cls, v, t) in model.meshes.items()
                  if pid not in model.not_solid and pid not in model.door_parts and pid not in stair_ids and len(t)]
    under = np.concatenate(floor_only) if floor_only else np.zeros((0, 3, 3))
    hits = [_between(solid, z + BAND_M[0], z + BAND_M[1], cell_m) for z in levels]
    if not any(len(xy) for xy in hits):
        raise SimError("walkable", "nothing solid stands on any floor of the model")
    every = np.concatenate([xy for xy in hits if len(xy)])
    origin = np.floor((every.min(axis=0) - margin_m) / cell_m) * cell_m
    shape = tuple(int(v) for v in np.ceil((every.max(axis=0) + margin_m - origin) / cell_m).astype(np.int64) + 1)
    _check_layers(shape, len(levels), 0, cell_m)

    def cells(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = np.floor((xy - origin) / cell_m).astype(np.int64)
        keep = (idx[:, 0] >= 0) & (idx[:, 1] >= 0) & (idx[:, 0] < shape[0]) & (idx[:, 1] < shape[1])
        return idx[keep, 0], idx[keep, 1]

    files: dict[str, np.ndarray] = {}
    floors = []
    for n, (z, xy) in enumerate(zip(levels, hits)):
        grid = np.ones(shape, dtype=np.uint8)
        if n > 0:
            held = np.zeros(shape, dtype=bool)
            held[cells(_between(under, z + SUPPORT_M[0], z + SUPPORT_M[1], cell_m))] = True
            grid[~held] = 2
        grid[cells(xy)] = 0
        near = min(model.storeys, key=lambda s: abs(s["elevationM"] - z), default=None)
        name = f"walkable-{n}.npy"
        files[name] = grid
        floors.append({"floorM": round(z, 4), "file": name,
                       "storey": near["ref"] if near is not None and abs(near["elevationM"] - z) <= SAME_FLOOR_M else None})

    stairs, skipped = [], []
    for stair in model.stairs:
        tris = _looking_up(model.meshes, stair["meshIds"])
        joined = False
        for lo, hi in zip(levels, levels[1:]):
            if not len(tris) or tris[:, :, 2].max() < hi - STEP_M or tris[:, :, 2].min() > lo + STEP_M:
                continue          # it does not span these two floors
            heights, folds = _stair_heights(tris, lo, hi, origin, shape, cell_m)
            if folds:
                skipped.append({"ref": stair["ref"], "globalId": stair["globalId"], "why": f"it folds over itself between {lo:.2f} m and {hi:.2f} m"})
                joined = True
                continue
            run, reached = _stair_run(heights, lo, hi, cell_m)
            if run is None:
                continue
            joined = True
            has = np.isfinite(heights)
            i0, j0 = (int(v.min()) for v in np.nonzero(has))
            i1, j1 = (int(v.max()) + 1 for v in np.nonzero(has))
            name = f"walkable-stair-{len(stairs)}.npy"
            files[name] = heights[i0:i1, j0:j1].astype("<f4")
            run = max(run, cell_m)
            stairs.append({"ref": stair["ref"], "globalId": stair["globalId"], "ifcClass": stair["ifcClass"],
                           "lowerM": round(lo, 4), "upperM": round(hi, 4), "widthM": round(reached * cell_m * cell_m / run, 2),
                           "lengthM": round(run, 2), "at": [i0, j0], "shape": [i1 - i0, j1 - j0], "file": name})
        if not joined:
            skipped.append({"ref": stair["ref"], "globalId": stair["globalId"], "why": "its walking surface does not lead from one floor to the next"})
    _check_layers(shape, len(floors), len(stairs), cell_m)
    record = {"walkable": "1.1", "origin": _r(origin), "cellM": cell_m, "shape": [shape[0], shape[1]],
              "floorM": floors[0]["floorM"], "bandM": list(BAND_M), "file": floors[0]["file"],
              "codes": {"0": "blocked", "1": "free", "2": "no floor"},
              "floors": floors, "stairs": stairs, "skipped": skipped}
    return record, files


def walkable(model: Model, floor_m: float, *, cell_m: float = 0.1, margin_m: float = 2.0) -> tuple[dict, np.ndarray]:
    """One floor as a grid: 1 where a person can stand, 0 where something solid is in the way.

    Doors stand open (they and their parts are left out); windows are obstacles. Nothing is
    widened for a person's body: a solver does that as its method says.
    """
    lo, hi = floor_m + BAND_M[0], floor_m + BAND_M[1]
    xy = _between(model.solid_triangles(), lo, hi, cell_m)
    if not len(xy):
        raise SimError("walkable", f"nothing solid stands between {lo:.2f} m and {hi:.2f} m: no floor at {floor_m:.2f} m?")
    origin = np.floor((xy.min(axis=0) - margin_m) / cell_m) * cell_m
    shape = np.ceil((xy.max(axis=0) + margin_m - origin) / cell_m).astype(np.int64) + 1
    if int(shape[0]) * int(shape[1]) > MAX_CELLS:
        raise SimError("walkable", f"the floor needs {int(shape[0])} x {int(shape[1])} cells of {cell_m} m: more than {MAX_CELLS}; use a larger cell")
    grid = np.ones(tuple(int(s) for s in shape), dtype=np.uint8)
    idx = np.floor((xy - origin) / cell_m).astype(np.int64)
    grid[idx[:, 0], idx[:, 1]] = 0
    record = {"walkable": "1.0", "origin": _r(origin), "cellM": cell_m, "shape": [int(shape[0]), int(shape[1])],
              "floorM": round(floor_m, 4), "bandM": list(BAND_M), "file": "walkable.npy",
              "codes": {"0": "blocked", "1": "free"}}
    return record, grid


def _sunk(tris: np.ndarray, depth: float) -> np.ndarray:
    """The triangles drawn ``depth`` into their own solid: each moved against its normal, and its
    corners drawn that far towards its middle. A face, or the edge of a face, that lies exactly on
    the boundary between two cells then falls in the cell on the solid's side, by rule and not by
    rounding: an opening 300 mm wide on a 100 mm grid is three cells wide, always."""
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    inward = tris.mean(axis=1, keepdims=True) - tris
    reach = np.linalg.norm(inward, axis=2, keepdims=True)
    return tris + inward / np.where(reach > 0, reach, 1.0) * np.minimum(depth, reach * 0.5)         - (normals / np.where(lengths > 0, lengths, 1.0) * depth)[:, None, :]


def _thickness(tris: np.ndarray) -> Optional[float]:
    """The element's smallest extent across its own principal axes (metres): the shortest side of the box
    that holds it, turned with it. Exact for a plate or a block at any angle; an L or a ring is taken by its
    box, so never thinner than it is."""
    if not len(tris):
        return None
    pts = np.unique(np.round(tris.reshape(-1, 3), 9), axis=0)
    if len(pts) < 4:
        return None
    centred = pts - pts.mean(axis=0)
    _w, axes = np.linalg.eigh(centred.T @ centred)
    local = centred @ axes
    extent = local.max(axis=0) - local.min(axis=0)
    return round(float(extent.min()), 6)


def voxels(model: Model, cell_m: float, owners: bool = False) -> tuple[dict, np.ndarray, Optional[np.ndarray]]:
    """The surfaces of everything solid as a grid: 1 where a surface passes through the cell.
    Doors are shut here (their parts are solid). The inside of a solid is not filled.

    With ``owners`` a second grid says whose surface it is: 0, or 1 + the index into the record's
    ``elements`` (where two elements share a cell, one of them)."""
    tris = model.solid_triangles(doors_open=False)
    if not len(tris):
        raise SimError("voxels", "the model has nothing solid")
    flat = tris.reshape(-1, 3)
    origin = np.floor(flat.min(axis=0) / cell_m - 1) * cell_m
    shape = np.ceil((flat.max(axis=0) - origin) / cell_m).astype(np.int64) + 2
    if int(np.prod(shape)) > MAX_CELLS * 8:
        raise SimError("voxels", f"{'x'.join(str(int(s)) for s in shape)} cells of {cell_m} m is more than {MAX_CELLS * 8}; use a larger cell")
    grid = np.zeros(tuple(int(s) for s in shape), dtype=np.uint8)
    record = {"voxels": "1.0", "origin": _r(origin), "cellM": cell_m, "shape": [int(s) for s in shape],
              "file": "voxels.npy", "codes": {"0": "air or the inside of a solid", "1": "a surface"}}
    if not owners:
        for pts in _surface_points(_sunk(tris, cell_m * 1e-3), cell_m / 2):
            idx = np.floor((pts - origin) / cell_m).astype(np.int64)
            grid[idx[:, 0], idx[:, 1], idx[:, 2]] = 1
        return record, grid, None
    whose = np.zeros(grid.shape, dtype=np.uint16)
    elements: list[dict] = []
    for pid, (cls, verts, faces) in model.meshes.items():
        if pid in model.not_solid or not len(faces):
            continue
        if len(elements) >= 65535:
            raise SimError("voxels", "more than 65,535 elements have geometry: owners cannot be numbered")
        ref, global_id = model.named.get(pid, (str(pid), ""))
        elements.append({"ref": ref, "globalId": global_id, "ifcClass": cls, "thicknessM": _thickness(verts[faces])})
        for pts in _surface_points(_sunk(verts[faces], cell_m * 1e-3), cell_m / 2):
            idx = np.floor((pts - origin) / cell_m).astype(np.int64)
            grid[idx[:, 0], idx[:, 1], idx[:, 2]] = 1
            whose[idx[:, 0], idx[:, 1], idx[:, 2]] = len(elements)
    record["elements"] = elements
    record["owners"] = "voxel-owners.npy"
    return record, grid, whose


def floor_of(model: Model, refs: Iterable[str]) -> float:
    """The one floor level the named spaces and storeys share. More than one is refused."""
    levels: dict[float, str] = {}
    spaces = {k: s for s in model.spaces for k in (s["ref"], s["globalId"])}
    storeys = {k: s for s in model.storeys for k in (s["ref"], s["globalId"])}
    for ref in refs:
        if ref in spaces:
            levels[spaces[ref]["floorM"]] = ref
        elif ref in storeys:
            levels[storeys[ref]["elevationM"]] = ref
        else:
            raise SimError("inputs", f"'{ref}' is neither a space nor a storey of this model")
    if not levels:
        if not model.storeys:
            raise SimError("model", "the model has no storey to stand on")
        return float(model.storeys[0]["elevationM"])
    if max(levels) - min(levels) > 0.5:
        raise SimError("inputs", "the scenario names rooms on more than one floor ("
                       + ", ".join(f"{r} at {z:.2f} m" for z, r in sorted(levels.items())) + "): one floor per run")
    return float(min(levels))


def write_exports(model: Model, needs: list[dict], out_dir: Path, *, floor_m: Optional[float] = None,
                  inputs: Optional[dict] = None) -> list[str]:
    """Writes the exports ``needs`` names into ``out_dir``. Returns the files written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for i, need in enumerate(needs):
        kind = need.get("export")
        if kind not in BUILT_EXPORTS:
            raise SimError(f"needs[{i}].export", f"the export '{kind}' is not built yet (built: {', '.join(BUILT_EXPORTS)})")
        if kind == "spaces":
            write_json(out_dir / "spaces.json", {"spaces": "1.0", "units": "m", "frame": "z-up",
                                                 "storeys": model.storeys, "items": model.spaces})
            written.append("spaces.json")
        elif kind == "openings":
            write_json(out_dir / "openings.json", {"openings": "1.0", "units": "m", "frame": "z-up",
                                                   "items": [o.record() for o in model.openings]})
            written.append("openings.json")
        elif kind == "frame":
            from tools.sim import frame as sim_frame
            write_json(out_dir / "frame.json", sim_frame.export(model.structural, model.meshes))
            written.append("frame.json")
        elif kind == "materials":
            from tools.sim import materials as sim_materials
            write_json(out_dir / "materials.json", sim_materials.export(model, need.get("psets")))
            written.append("materials.json")
        elif kind == "thermal":
            from tools.sim import heat as sim_heat
            write_json(out_dir / "thermal.json", sim_heat.export(model))
            written.append("thermal.json")
        elif kind == "walkable":
            levels = floor_levels(model) if need.get("floors") == "all" else []
            if len(levels) > 1:
                record, files = walkable_floors(model, levels, cell_m=float(need.get("cellM", 0.1)))
                write_json(out_dir / "walkable.json", record)
                for name, grid in files.items():
                    (out_dir / name).write_bytes(npy_bytes(grid, "<f4" if grid.dtype.kind == "f" else "|u1"))
                written += ["walkable.json", *files]
                continue
            level = floor_m if floor_m is not None else floor_of(model, [])
            record, grid = walkable(model, level, cell_m=float(need.get("cellM", 0.1)))
            write_json(out_dir / "walkable.json", record)
            (out_dir / "walkable.npy").write_bytes(npy_bytes(grid, "|u1"))
            written += ["walkable.json", "walkable.npy"]
        else:
            cell = need.get("cellM", 0.25)
            if isinstance(cell, dict):
                key = str(cell.get("from", "")).removeprefix("inputs.")
                if not inputs or not isinstance(inputs.get(key), (int, float)):
                    raise SimError(f"needs[{i}].cellM", f"the scenario has no number at inputs.{key}")
                cell = inputs[key] / int(need["cellM"].get("divide", 1))   # 1.15: finer than the solver's cells
            record, grid, whose = voxels(model, float(cell), owners=bool(need.get("owners")))
            write_json(out_dir / "voxels.json", record)
            (out_dir / "voxels.npy").write_bytes(npy_bytes(grid, "|u1"))
            written += ["voxels.json", "voxels.npy"]
            if whose is not None:
                (out_dir / "voxel-owners.npy").write_bytes(npy_bytes(whose, "<u2"))
                written.append("voxel-owners.npy")
    return written


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
