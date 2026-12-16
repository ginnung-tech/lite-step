"""Heat: the rooms of a model and what bounds them, and what each room loses on a cold day.

Two parts, both read from the IFC alone (any IFC: nothing here knows Lite-STEP).

**The export** (``thermal.json``, the ``thermal`` need of a solver). One zone per ``IfcSpace``. A
zone's surfaces are the parts of walls, slabs, coverings, roofs, windows and doors that lie on the
room's own boundary and face it, the nearest where two lie one behind the other:

- the room's boundary is its ``IfcSpace`` solid, face by face; an element's surface is where its
  geometry lies on a face (within ``GAP_M``) looking into the room, measured in the face's plane.
  A wall that runs past two rooms gives each room its own part; a window or a door is a surface
  of its own, and the wall is net of it;
- what is on the other side: another room where one lies behind the surface, the ground under a
  floor on the lowest floor level, else outside;
- what is stacked behind it (the insulation over a ceiling board, the leaf outside a wall's core)
  counts with it, layer by layer, up to a gap or a ventilated layer (``_stack``);
- the U-value: ``ThermalTransmittance`` where IFC states it on the element; else derived from the
  element's material layers, or from its thickness (measured on its geometry) and its one
  material's ``Pset_MaterialThermal.ThermalConductivity``, with the surface resistances of
  EN ISO 6946; else none, which a solver reports and never guesses.

Every step IFC did not state is listed in ``assumptions``: a result names them.

**The solver** (``ginnung.heat-loss``): steady heat loss at a design temperature. Per surface
``Q = U x A x (inside - other side)``; with the air ``Q = 0.34 x air changes x volume x (inside -
outside)``. It writes what each element lets out, each room's total, and events that say what
could not be counted.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from tools.sim.records import SimError, model_storeys, npy_bytes, write_json

#: The IFC classes that bound a room for heat, with the property set that may state a U-value.
#: Windows and doors come first: a door aggregated under its wall is a door.
ENVELOPE = {"IfcWindow": "Pset_WindowCommon", "IfcDoor": "Pset_DoorCommon", "IfcRoof": "Pset_RoofCommon",
            "IfcSlab": "Pset_SlabCommon", "IfcCovering": "Pset_CoveringCommon", "IfcWall": "Pset_WallCommon"}
#: Classes whose kind is read from which way the room sees them: above the room a roof (a ceiling),
#: below it a floor, else a wall.
BY_FACING = ("IfcSlab", "IfcCovering")
OPENINGS = ("IfcWindow", "IfcDoor")
KINDS = ("wall", "roof", "floor", "window", "door")
#: An element's face bounds a room when it lies this close to the room's own face (metres).
GAP_M = 0.05
#: A window or a door may sit this far into its wall, seen from the room.
REVEAL_M = 0.6
#: An element that touches a room face covers it, too, where its own surface curves away from it by up to this
#: much while still looking into the room (metres): a round log touches a flat room only along a line, and the
#: rest of its height is still the wall there (lite-step#193: 37 m2 of the cabin's log walls read as bare).
ROUND_M = 0.3
#: ... looking into the room at least this much (the cosine of the angle off the face's normal, about 70 deg)
ROUND_COS = 0.35
#: At most this many layers are looked for behind a surface.
MAX_LAYERS = 6
#: Another room this close behind a face is on its other side.
ADJACENT_M = 1.0
#: The far side of an element is looked for within this distance.
MAX_THICKNESS_M = 2.0
#: Two directions count as the same within about 18 degrees.
COS = 0.95
#: Slivers smaller than this are no surface (m2).
MIN_AREA_M2 = 0.01
#: A room face with at least this much area that no element covers is said loudly (a missing roof, ceiling,
#: wall or floor, or an element too far off the room's boundary to be read): nothing is counted there.
BARE_M2 = 0.25
#: A room this close above the lowest floor level stands on the ground (metres).
GROUND_BAND_M = 0.5
#: EN ISO 6946 surface resistances (m2K/W): inside by the direction the heat goes, and outside.
RSI = {"wall": 0.13, "window": 0.13, "door": 0.13, "roof": 0.10, "floor": 0.17}
RSE = 0.04
#: what a surface between two rooms is on its far side: a ceiling here is a floor there
FAR_KIND = {"roof": "floor", "floor": "roof"}
#: The loss along the edge of an insulating unit's glass, per metre of edge (W/mK): EN ISO 10077-1's
#: defaults for a conventional spacer, by frame (not metal, metal) and glass (uncoated, coated).
PSI_W_MK = {(False, False): 0.06, (True, False): 0.08, (False, True): 0.08, (True, True): 0.11}
#: A frame material that conducts this well is metal (W/mK).
METAL_W_MK = 10.0
#: A unit whose glass is under this U-value is coated (W/m2K): uncoated double glazing is about 2.8.
COATED_UG = 2.0


def far_rsi(kind: str) -> float:
    """The surface resistance on the far side of a surface between two rooms: that of the kind the
    other room sees, so both rooms count the same construction with the same U-value."""
    return RSI[FAR_KIND.get(kind, kind)]
PLACE_M = 1.0            # a surface is given places on a grid of this step (at least one), for results drawn in the room
PLACE_INSIDE_M = 0.02    # a place lies this far into the room from its surface
MAX_PLACES = 64          # per part of a surface on one face of a room
#: Heat capacity of air by volume (Wh/m3K).
AIR_WH_M3K = 0.34
SERIES_ID_LENGTH = 31
#: The solver's budget, as its ``solver.json`` states it.
MAX_ROOMS = 2000


# ------------------------------------------------------------------- what IFC states of an element

def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return None
    return float(value)


def _owner(product: Any, element: Any) -> Any:
    """The wall, slab, roof, window or door a piece of geometry belongs to: itself, or what it is a part of."""
    at = product
    while at is not None:
        if any(at.is_a(cls) for cls in ENVELOPE):
            return at
        at = element.get_aggregate(at)
    return None


def _stated_u(owner: Any, element: Any) -> tuple[Optional[float], Optional[str]]:
    """``ThermalTransmittance`` of the element itself; a slab that is part of a roof may take the roof's.
    A door or a window never takes its wall's: it is a surface of its own."""
    above = element.get_aggregate(owner)
    roof = [above] if owner.is_a("IfcSlab") and above is not None and above.is_a("IfcRoof") else []
    for at in [owner, *roof]:
        for cls, pset in ENVELOPE.items():
            value = _number(element.get_psets(at).get(pset, {}).get("ThermalTransmittance")) if at.is_a(cls) else None
            if value is not None:
                return value, f"{pset}.ThermalTransmittance"
    return None, None


def _conductivity(material: Any, element: Any) -> Optional[float]:
    return _number(element.get_psets(material).get("Pset_MaterialThermal", {}).get("ThermalConductivity"))


def _stores(material: Any, element: Any) -> dict:
    """What a material says of the heat it stores: its density and its specific heat, each or None."""
    psets = element.get_psets(material)
    return {"densityKgPerM3": _number(psets.get("Pset_MaterialCommon", {}).get("MassDensity")),
            "specificHeatJPerKgK": _number(psets.get("Pset_MaterialThermal", {}).get("SpecificHeatCapacity"))}


NO_STORE = {"densityKgPerM3": None, "specificHeatJPerKgK": None}


def _stated_g(owner: Any, element: Any) -> Optional[float]:
    """A window's stated share of the sun's heat that comes through its glass (0 to 1)."""
    if not any(owner.is_a(cls) for cls in OPENINGS):
        return None
    # 0 is a statement too: glass that lets none of the sun's heat through
    return _share(element.get_psets(owner).get("Pset_DoorWindowGlazingType", {}).get("SolarHeatGainTransmittance"))


def _share(value: Any) -> Optional[float]:
    """A stated number from 0 to 1, or None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        return None
    return float(value)


def _stated_glazing(owner: Any, element: Any) -> dict:
    """What IFC states of a window's or a door's glass apart from its parts: the U-value of the
    glazing itself, and the share of the whole that is glass."""
    if not any(owner.is_a(cls) for cls in OPENINGS):
        return {"paneUStated": None, "glazedStated": None}
    psets = element.get_psets(owner)
    common = psets.get(ENVELOPE["IfcWindow" if owner.is_a("IfcWindow") else "IfcDoor"], {})
    return {"paneUStated": _number(psets.get("Pset_DoorWindowGlazingType", {}).get("ThermalTransmittanceWinter")),
            "glazedStated": _share(common.get("GlazingAreaFraction"))}


def _is_glass(ifc: Any, material: Any) -> bool:
    """A part is glass when its material says so: ``IfcMaterial.Category`` is ``glass``, in any case."""
    if material is None:
        return False
    ones = [material] if material.is_a("IfcMaterial") else [m for m in ifc.traverse(material) if m.is_a("IfcMaterial")]
    return bool(ones) and all(str(getattr(one, "Category", None) or "").strip().lower() == "glass" for one in ones)


def true_north(ifc: Any) -> Optional[list[float]]:
    """Where north is in the model's plan, as IFC states it (``TrueNorth``); None when it does not."""
    for context in ifc.by_type("IfcGeometricRepresentationContext", include_subtypes=False):
        north = getattr(context, "TrueNorth", None)
        if north is not None and len(north.DirectionRatios) >= 2:
            x, y = float(north.DirectionRatios[0]), float(north.DirectionRatios[1])
            length = math.hypot(x, y)
            if length > 1e-9:
                return [x / length, y / length]
    return None


def _layers(material: Any, element: Any, scale: float) -> Optional[list[dict]]:
    """The layers of a layered material, inside out as IFC lists them; None when it is not layered."""
    if material is None or material.is_a() not in ("IfcMaterialLayerSetUsage", "IfcMaterialLayerSet"):
        return None
    layer_set = material.ForLayerSet if material.is_a("IfcMaterialLayerSetUsage") else material
    return [{"name": str(layer.Material.Name or "") if layer.Material is not None else "",
             "thicknessM": float(layer.LayerThickness or 0.0) * scale,
             "ventilated": layer.IsVentilated is True,
             "conductivity": _conductivity(layer.Material, element) if layer.Material is not None else None,
             **(_stores(layer.Material, element) if layer.Material is not None else NO_STORE)}
            for layer in layer_set.MaterialLayers or []]


def _plain_materials(ifc: Any, materials: Iterable[Any], element: Any) -> list[dict]:
    """Every material the parts are of, once each; a part with none counts as one that says nothing."""
    found: dict[int, dict] = {}
    for material in materials:
        if material is None:
            found[0] = {"name": "", "conductivity": None, **NO_STORE}
            continue
        for one in ([material] if material.is_a("IfcMaterial") else [m for m in ifc.traverse(material) if m.is_a("IfcMaterial")]):
            found[one.id()] = {"name": str(one.Name or ""), "conductivity": _conductivity(one, element), **_stores(one, element)}
    return list(found.values())


def envelope(ifc: Any, element: Any, meshes: dict, not_solid: set[int], scale: float, ref_of: Any) -> list[dict]:
    """What bounds rooms, as IFC states it: per wall, slab, roof, window and door the pieces of
    geometry that are its own (``meshIds``), a stated U-value, and its materials. Nothing is derived here."""
    entries: dict[int, dict] = {}
    materials: dict[int, list] = {}
    for pid, (_cls, _verts, faces) in meshes.items():
        if pid in not_solid or not len(faces):
            continue
        part = ifc.by_id(pid)
        owner = _owner(part, element)
        if owner is None:
            continue
        if owner.id() not in entries:
            stated, stated_from = _stated_u(owner, element)
            entries[owner.id()] = {"ref": ref_of(owner), "globalId": owner.GlobalId,
                                   "ifcClass": next(cls for cls in ENVELOPE if owner.is_a(cls)),
                                   "meshIds": [], "uStated": stated, "uStatedFrom": stated_from,
                                   "gStated": _stated_g(owner, element), "paneIds": [],
                                   **_stated_glazing(owner, element)}
            materials[owner.id()] = []
        entries[owner.id()]["meshIds"].append(pid)
        material = element.get_material(part) or element.get_material(owner)
        materials[owner.id()].append(material)
        if entries[owner.id()]["ifcClass"] in OPENINGS and _is_glass(ifc, material):
            entries[owner.id()]["paneIds"].append(pid)
    for key, entry in entries.items():
        panes = set(entry["paneIds"])
        of_pane = [m for pid, m in zip(entry["meshIds"], materials[key]) if pid in panes]
        of_frame = [m for pid, m in zip(entry["meshIds"], materials[key]) if pid not in panes]
        entry["paneMaterials"] = _plain_materials(ifc, of_pane, element)
        entry["frameMaterials"] = _plain_materials(ifc, of_frame, element)
        entry["layers"] = next((layers for layers in (_layers(m, element, scale) for m in materials[key]) if layers), None)
        entry["materials"] = _plain_materials(ifc, materials[key], element)
        # Per piece of geometry, what it is of: a surface of an element of several materials (round logs with
        # moss between them) takes the material of the pieces that lie on it (``_surface_entry``).
        # A list beside meshIds, not a mapping: the read model is kept as JSON, whose keys are text.
        entry["partMaterials"] = [_plain_materials(ifc, [m], element)[0] for m in materials[key]]
    return list(entries.values())


# ------------------------------------------------------------------------------------ the geometry

def _plane_axes(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors that span the plane across ``normal``."""
    across = np.cross([0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0.0, 0.0], normal)
    u = across / np.linalg.norm(across)
    return u, np.cross(normal, u)


def _outward(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """A closed mesh's triangles that have an area, their unit normals pointing out of the solid
    whichever way the file wound them, and the solid's volume."""
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    volume = float(np.einsum("ij,ij->i", tris[:, 0], cross).sum() / 6.0)
    length = np.linalg.norm(cross, axis=1)
    keep = length > 1e-10
    normals = cross[keep] / length[keep, None]
    return tris[keep], (normals if volume >= 0 else -normals), abs(volume)


def _flat(tris: np.ndarray, values: Iterable[float], face: dict) -> list[tuple[Any, float]]:
    """Triangles laid in a face's plane, as shapes, each with its value beside it; those that are a
    line there are left out."""
    from shapely.geometry import Polygon

    out = []
    for tri, value in zip(tris - face["origin"], values):
        shape = Polygon(np.stack([tri @ face["u"], tri @ face["v"]], axis=1))
        if shape.area > 1e-9:
            out.append((shape, float(value)))
    return out


def _region(tris: np.ndarray, face: dict) -> Any:
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    shapes = [shape for shape, _value in _flat(tris, np.zeros(len(tris)), face)]
    return unary_union(shapes) if shapes else Polygon()


def _faces(tris: np.ndarray) -> tuple[list[dict], float]:
    """A room's solid as flat faces, each with its outward normal, a frame in its plane and its
    shape there; and the solid's volume."""
    tris, normals, volume = _outward(tris)
    offsets = np.einsum("ij,ij->i", normals, tris[:, 0])
    groups: dict[tuple, list[int]] = {}
    for i, (n, d) in enumerate(zip(np.round(normals, 3) + 0.0, np.round(offsets, 3) + 0.0)):
        groups.setdefault((*n.tolist(), float(d)), []).append(i)
    faces = []
    for idx in groups.values():
        normal = normals[idx].mean(axis=0)
        normal = normal / np.linalg.norm(normal)
        u, v = _plane_axes(normal)
        face = {"n": normal, "origin": tris[idx[0], 0], "u": u, "v": v, "tris": tris[idx]}
        face["shape"] = _region(face["tris"], face)
        if face["shape"].area >= MIN_AREA_M2:
            faces.append(face)
    return faces, volume


def _soup(entries: list[dict], meshes: dict) -> dict:
    """Every triangle of every bounding element, with whose it is, its outward normal and its middle."""
    tris, normals, owners, pane, part = [np.zeros((0, 3, 3))], [np.zeros((0, 3))], [], [], []
    for i, entry in enumerate(entries):
        panes = set(entry.get("paneIds") or [])
        for pid in entry["meshIds"]:
            _cls, verts, faces = meshes[pid]
            kept, out, _volume = _outward(verts[faces])
            tris.append(kept)
            normals.append(out)
            owners += [i] * len(kept)
            pane += [pid in panes] * len(kept)
            part += [pid] * len(kept)
    all_tris = np.concatenate(tris)
    reach = np.array([REVEAL_M if entries[i]["ifcClass"] in OPENINGS else GAP_M for i in owners], dtype=float)
    return {"tris": all_tris, "normals": np.concatenate(normals), "owner": np.array(owners, dtype=np.int64),
            "pane": np.array(pane, dtype=bool), "part": np.array(part, dtype=np.int64), "middle": all_tris.mean(axis=1), "reach": reach, "lo": all_tris.min(axis=1), "hi": all_tris.max(axis=1)}


def _near(soup: dict, tris: np.ndarray) -> dict:
    """The part of the soup that reaches into the box about a room: what is far away cannot bound it.
    A triangle counts by its own extent, not its middle: a long wall's lie far from a short room."""
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(axis=0) - MAX_THICKNESS_M, pts.max(axis=0) + MAX_THICKNESS_M
    keep = ((soup["hi"] >= lo) & (soup["lo"] <= hi)).all(axis=1)
    return {key: value[keep] for key, value in soup.items()}


def _mean_depth(region: Any, tris: np.ndarray, depth: np.ndarray, face: dict, farthest: bool) -> tuple[Optional[float], float]:
    """How far from a face the triangles lie over ``region``, by area; and the area they cover.
    At each place only the nearest of them counts (or the ``farthest``): where two parts of one
    element meet inside it, the faces between them are not its outside."""
    order = np.argsort(-depth if farthest else depth, kind="stable")
    left, covered, weighted = region, 0.0, 0.0
    for shape, d in _flat(tris[order], depth[order], face):
        if left.is_empty:
            break
        part = shape.intersection(left).area
        if part > 0:
            covered += part
            weighted += part * d
            left = left.difference(shape)
    return (weighted / covered if covered > 0 else None), covered


def _thickness(region: Any, near: dict, mine: np.ndarray, along: np.ndarray, depth: np.ndarray, front: np.ndarray, face: dict) -> Optional[float]:
    """An element's thickness behind ``region``: from its faces that look into the room to its faces
    that look away, where they lie behind most of the region. None when it has no far side there."""
    back = mine & (along > COS) & (depth > 0.0) & (depth <= MAX_THICKNESS_M)
    near_side, _covered = _mean_depth(region, near["tris"][front], depth[front], face, farthest=False)
    far_side, covered = _mean_depth(region, near["tris"][back], depth[back], face, farthest=True)
    if near_side is None or far_side is None or covered < 0.5 * region.area or far_side <= near_side:
        return None
    return far_side - near_side


def _stack(region: Any, first: int, far: float, near: dict, along: np.ndarray, depth: np.ndarray, face: dict,
           skip: np.ndarray) -> list[list[tuple[int, float, float]]]:
    """What lies behind an element over ``region``, layer by layer: the elements that face the room
    within ``GAP_M`` of the far side of the layer before (``far``, from the room's face), and that
    together cover at least half of the region. Per layer ``(owner, share of the layer, thickness,
    thickness of its first solid)``.
    A ceiling's board, the insulation over it; a wall's core, the leaf outside it. It ends at a gap
    wider than ``GAP_M`` (air, a ventilated space), at another room, or where nothing has a far side.
    ``skip`` marks what is never stacked: windows and doors, and a roof's own skin (an ``IfcRoof``
    whose parts are not slabs: tiles or sheets hung on battens over a ventilated space, which EN ISO
    6946 leaves out, and which run to thousands of triangles)."""
    from shapely.ops import unary_union

    layers: list[list[tuple[int, float, float]]] = []
    used = {first}
    # Only what lies over the region (in the face's plane) can be behind it: the rest of a long
    # element, or of a roof of a thousand tiles, is left out before any shape is built.
    x0, y0, x1, y1 = region.bounds
    rel = near["tris"] - face["origin"]
    pu, pv = rel @ face["u"], rel @ face["v"]
    over = (pu.max(axis=1) >= x0) & (pu.min(axis=1) <= x1) & (pv.max(axis=1) >= y0) & (pv.min(axis=1) <= y1)
    while far <= MAX_THICKNESS_M and len(layers) < MAX_LAYERS:
        facing = over & (along < -COS) & (np.abs(depth - far) <= GAP_M) & ~skip & ~np.isin(near["owner"], list(used))
        layer, shapes, far_sides = [], [], []
        for owner in np.unique(near["owner"][facing]).tolist():
            mine = over & (near["owner"] == owner)
            part = _region(near["tris"][facing & mine], face).intersection(region)
            if part.area < MIN_AREA_M2:
                continue
            thickness = _thickness(part, near, mine, along, depth, facing & mine, face)
            if thickness is None:
                continue
            front, _covered = _mean_depth(part, near["tris"][facing & mine], depth[facing & mine], face, farthest=False)
            layer.append((owner, part.area, thickness, _near_slice(part, near, mine, along, depth, facing & mine, face)))
            shapes.append(part)
            far_sides.append((part.area, (front if front is not None else far) + thickness))
        covered = unary_union(shapes).area if shapes else 0.0
        if not layer or covered < 0.5 * region.area:
            break
        total = sum(area for _o, area, _t, _n in layer)
        layers.append([(owner, area / total, thickness, first) for owner, area, thickness, first in layer])
        used.update(owner for owner, _a, _t, _n in layer)
        far = sum(area * side for area, side in far_sides) / total
    return layers


def _near_slice(region: Any, near: dict, mine: np.ndarray, along: np.ndarray, depth: np.ndarray, front: np.ndarray, face: dict) -> Optional[float]:
    """How thick an element's first solid is behind ``region``, from its faces that look into the room
    to the NEAREST faces that look away: the inner leaf of a buildup that is cut through by a gap
    (a ventilated cavity is no solid). None when it has no far side there."""
    back = mine & (along > COS) & (depth > 0.0) & (depth <= MAX_THICKNESS_M)
    near_side, _covered = _mean_depth(region, near["tris"][front], depth[front], face, farthest=False)
    far_side, covered = _mean_depth(region, near["tris"][back], depth[back], face, farthest=False)
    if near_side is None or far_side is None or covered < 0.5 * region.area or far_side <= near_side:
        return None
    return far_side - near_side


def _part_areas(region: Any, near: dict, which: np.ndarray, face: dict) -> dict[int, float]:
    """How much of ``region`` each piece of geometry among ``which`` covers, seen along the face's normal."""
    out: dict[int, float] = {}
    for pid in np.unique(near["part"][which]).tolist():
        area = _region(near["tris"][which & (near["part"] == pid)], face).intersection(region).area
        if area >= MIN_AREA_M2:
            out[int(pid)] = float(area)
    return out


def _on_face(face: dict, near: dict, openings: np.ndarray, skins: Optional[np.ndarray] = None) -> dict[int, dict]:
    """Per bounding element, the part of ``face`` it covers looking into the room, its thickness there
    and what is stacked behind it. Where two elements lie on the face one behind the other (a board
    on a slab), the nearer one is the surface and the other is behind it."""
    from shapely.ops import unary_union

    along = near["normals"] @ face["n"]
    depth = (near["middle"] - face["origin"]) @ face["n"]
    facing = (along < -COS) & (depth >= -GAP_M) & (depth <= near["reach"])
    curving = (along < -ROUND_COS) & (depth >= -GAP_M) & (depth <= ROUND_M)
    seen = []
    for owner in np.unique(near["owner"][facing]).tolist():
        mine = near["owner"] == owner
        region = _region(near["tris"][facing & mine], face).intersection(face["shape"])
        if region.area < MIN_AREA_M2:
            continue
        front, _covered = _mean_depth(region, near["tris"][facing & mine], depth[facing & mine], face, farthest=False)
        seen.append((bool(openings[mine].any()), front if front is not None else 0.0, owner, region))
    found: dict[int, dict] = {}
    taken = []
    for is_opening, front, owner, region in sorted(seen, key=lambda x: (not x[0], x[1], x[2])):
        mine = near["owner"] == owner
        touching = region                   # where it lies on the face: what its thickness is measured over
        if not is_opening:                  # and where it curves away from the face while still looking in
            region = region.union(_region(near["tris"][curving & mine], face).intersection(face["shape"]))
        if not is_opening and taken:
            region = region.difference(unary_union(taken))
            touching = touching.difference(unary_union(taken))
            if region.area < MIN_AREA_M2:
                continue
        if not is_opening:
            taken.append(region)
        thickness = _thickness(touching if touching.area >= MIN_AREA_M2 else region, near, mine, along, depth, facing & mine, face)
        found[owner] = {"region": region, "thicknessM": thickness,
                        "partAreas": _part_areas(region, near, (facing | (curving & ~openings)) & mine, face),
                        "nearSliceM": None if is_opening else _near_slice(region, near, mine, along, depth, facing & mine, face),
                        "behind": [] if is_opening or thickness is None
                        else _stack(region, owner, front + thickness, near, along, depth, face,
                                    openings | (skins if skins is not None else openings))}
        glass = mine & near["pane"]
        if glass.any():
            found[owner].update(_pane_and_frame(region, near, glass, mine & ~near["pane"], along, depth, facing, face))
    return found


def _pane_and_frame(region: Any, near: dict, glass: np.ndarray, frame: np.ndarray, along: np.ndarray, depth: np.ndarray,
                    facing: np.ndarray, face: dict) -> dict:
    """Of a window or a door with a pane: where the room sees glass (the pane, less what the frame
    covers), how thick the pane is there, and how deep the frame is where it is seen."""
    from shapely.geometry import Polygon

    covered = _region(near["tris"][facing & frame], face).intersection(region) if (facing & frame).any() else Polygon()
    seen = _region(near["tris"][facing & glass], face).intersection(region).difference(covered) if (facing & glass).any() else Polygon()
    out = {"pane": seen, "paneThicknessM": None, "frameThicknessM": None}
    if seen.area >= MIN_AREA_M2:
        out["paneThicknessM"] = _thickness(seen, near, glass, along, depth, facing & glass, face)
    if covered.area >= MIN_AREA_M2:
        out["frameThicknessM"] = _thickness(covered, near, frame, along, depth, facing & frame, face)
    return out


def _places(shape: Any, face: dict) -> list[list[float]]:
    """Points on a part of a room's face, in the model's frame: a grid of PLACE_M over the part (its own middle
    when the grid misses it), a little inside the room. They are where a result about the surface is shown."""
    from shapely.geometry import Point as Dot

    if shape.is_empty:
        return []
    x0, y0, x1, y1 = shape.bounds
    nx, ny = max(1, int((x1 - x0) / PLACE_M + 0.5)), max(1, int((y1 - y0) / PLACE_M + 0.5))
    xs, ys = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx, y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny   # evenly, edge to edge
    flat = [(float(x), float(y)) for x in xs for y in ys if shape.contains(Dot(float(x), float(y)))]
    if not flat:
        middle = shape.representative_point()
        flat = [(float(middle.x), float(middle.y))]
    if len(flat) > MAX_PLACES:
        flat = flat[::int(np.ceil(len(flat) / MAX_PLACES))]
    inside = face["origin"] - face["n"] * PLACE_INSIDE_M
    return [[round(float(c), 3) for c in inside + face["u"] * x + face["v"] * y] for x, y in flat]


def _behind(face: dict, zone: int, every: dict) -> list[tuple[int, Any]]:
    """The other rooms that lie behind ``face``, each with the part of the face it lies behind."""
    gap = (every["origin"] - face["origin"]) @ face["n"]
    opposite = (every["n"] @ face["n"] < -COS) & (gap >= -GAP_M) & (gap <= ADJACENT_M) & (every["zone"] != zone)
    out = []
    for other in np.unique(every["zone"][opposite]).tolist():
        tris = np.concatenate([every["faces"][i]["tris"] for i in np.flatnonzero(opposite & (every["zone"] == other))])
        shape = _region(tris, face).intersection(face["shape"])
        if shape.area >= MIN_AREA_M2:
            out.append((other, shape))
    return out


def _kind(ifc_class: str, normal_z: float) -> str:
    """What a surface is, from its element's class; a slab or a covering is a roof above the room and
    a floor below it."""
    if ifc_class not in BY_FACING:
        return {"IfcWindow": "window", "IfcDoor": "door", "IfcRoof": "roof"}.get(ifc_class, "wall")
    if normal_z > 0.5:
        return "roof"
    return "floor" if normal_z < -0.5 else "wall"


def _face_parts(face: dict, zone: int, entries: list[dict], near: dict, every: dict, on_ground: bool) -> list[dict]:
    """The surfaces on one face of a room: per element, split by what lies on the other side."""
    from shapely.ops import unary_union

    openings = np.array([entries[o]["ifcClass"] in OPENINGS for o in near["owner"]], dtype=bool)
    skins = np.array([entries[o]["ifcClass"] == "IfcRoof" for o in near["owner"]], dtype=bool)
    found = _on_face(face, near, openings, skins)
    covered = unary_union([f["region"] for f in found.values()]) if found else None
    face["bareM2"] = float(face["shape"].area if covered is None else face["shape"].difference(covered).area)
    holes = unary_union([f["region"] for owner, f in found.items() if entries[owner]["ifcClass"] in OPENINGS])
    behind = _behind(face, zone, every)
    parts = []
    for owner, hit in found.items():
        kind = _kind(entries[owner]["ifcClass"], float(face["n"][2]))
        left = hit["region"] if entries[owner]["ifcClass"] in OPENINGS else hit["region"].difference(holes)
        glazing = {"paneThicknessM": hit.get("paneThicknessM"), "frameThicknessM": hit.get("frameThicknessM")}
        for other, shape in behind:
            shared = left.intersection(shape)
            parts.append({"owner": owner, "kind": kind, "to": "zone", "toZone": other, "area": shared.area,
                          "thicknessM": hit["thicknessM"], "shape": shared, "n": face["n"], "behind": hit["behind"],
                          "partAreas": hit.get("partAreas") or {},
                          "nearSliceM": hit.get("nearSliceM"), **glazing})
            left = left.difference(shape)
        parts.append({"owner": owner, "kind": kind, "to": "ground" if kind == "floor" and on_ground else "outside",
                      "toZone": None, "area": left.area, "thicknessM": hit["thicknessM"], "shape": left, "n": face["n"],
                      "partAreas": hit.get("partAreas") or {},
                      "behind": hit["behind"], "nearSliceM": hit.get("nearSliceM"), **glazing})
        if "pane" in hit:
            for p in parts:
                if p["owner"] == owner:
                    glass = hit["pane"].intersection(p["shape"])
                    p["paneArea"], p["paneEdge"] = glass.area, glass.length
    kept = [p for p in parts if p["area"] >= MIN_AREA_M2]
    for p in kept:
        p["places"] = _places(p.pop("shape"), face)
    return kept


#: What is measured on the geometry part by part, and kept for a surface as the mean by area.
MEASURED = ("thicknessM", "paneThicknessM", "frameThicknessM")


def _gathered(parts: list[dict]) -> list[dict]:
    """Parts of the same element, kind and other side as one surface: areas added, the thickness
    their mean by area where it could be measured."""
    surfaces: dict[tuple, dict] = {}
    for p in parts:
        # A window on two faces of a room (a bay, a corner) is one surface per face: the sun does not
        # reach both alike. Everything else is one surface per element, whichever way its parts face.
        looks = tuple(np.round(np.asarray(p["n"], dtype=np.float64), 2).tolist()) if p["kind"] == "window" else None
        s = surfaces.setdefault((p["owner"], p["kind"], p["to"], p["toZone"], looks),
                                {**p, "area": 0.0, "places": [], "n": np.zeros(3), "paneArea": None, "paneEdge": None, "partAreas": {},
                                 **{key: [0.0, 0.0] for key in MEASURED}})
        if p["area"] > s.get("_largest", 0.0):
            s["_largest"], s["behind"], s["nearSliceM"] = p["area"], p.get("behind") or [], p.get("nearSliceM")
        for pid, area in (p.get("partAreas") or {}).items():
            s["partAreas"][pid] = s["partAreas"].get(pid, 0.0) + area
        s["area"] += p["area"]
        s["n"] = s["n"] + p["area"] * np.asarray(p["n"], dtype=np.float64)
        s["places"] = s["places"] + p["places"]
        if p.get("paneArea") is not None:
            s["paneArea"] = (s["paneArea"] or 0.0) + p["paneArea"]
            s["paneEdge"] = (s["paneEdge"] or 0.0) + p["paneEdge"]
        for key in MEASURED:
            if p.get(key) is not None:
                s[key][0] += p["area"]
                s[key][1] += p["area"] * p[key]
    for s in surfaces.values():
        s.pop("_largest", None)
        for key in MEASURED:
            over, weighted = s[key]
            s[key] = weighted / over if over > 0 else None
    return list(surfaces.values())


# ------------------------------------------------------------------------------------ the U-value

def glazed_share(entry: dict, s: dict) -> Optional[float]:
    """The share of a window's or a door's surface where the room sees glass: measured where a
    part says it is glass, else as IFC states it for the whole (``GlazingAreaFraction``), else None."""
    if s["kind"] not in ("window", "door"):
        return None
    if s.get("paneArea") is not None and s["area"] > 0:
        return round(min(1.0, s["paneArea"] / s["area"]), 4)
    return entry.get("glazedStated")


def _sheet(materials: list[dict], thickness_m: Optional[float], rsi: float, rse: float) -> tuple[Optional[float], str]:
    """The U-value of one material at a measured thickness, and its description; None when the
    parts are of more than one material, or it states no conductivity, or no thickness was found."""
    if not thickness_m or len(materials) != 1 or not materials[0]["conductivity"]:
        return None, ""
    one = materials[0]
    return (1.0 / (rsi + thickness_m / one["conductivity"] + rse),
            f"{thickness_m * 1000:.0f} mm {one['name']} ({one['conductivity']:g} W/mK)")


def glass_edge_psi(entry: dict, pane_u: float) -> tuple[float, str]:
    """The loss along the edge of an insulating unit's glass (W/mK) and why: EN ISO 10077-1's default
    for a conventional spacer, by whether the frame is metal and whether the glass is coated."""
    frame = entry.get("frameMaterials") or []
    metal = any((m.get("conductivity") or 0.0) >= METAL_W_MK for m in frame)
    coated = pane_u < COATED_UG
    return PSI_W_MK[(metal, coated)], (f"{'a metal' if metal else 'a frame that is not metal'} and "
                                       f"{'coated glass (U under ' + format(COATED_UG, 'g') + ')' if coated else 'uncoated glass'}")


def glass_edge(entry: dict, s: dict) -> Optional[float]:
    """The length of the edge of the glass the room sees on a surface (m), where its U-value is pane
    and frame with a stated pane: an insulating unit, whose spacer loses heat along it. Else None."""
    if entry["uStated"] is not None or entry.get("paneUStated") is None or (s.get("paneArea") or 0.0) < MIN_AREA_M2:
        return None
    return round(float(s.get("paneEdge") or 0.0), 4)


def _pane_and_frame_u(entry: dict, s: dict, rsi: float, rse: float) -> tuple[Optional[float], Optional[str], Optional[str]]:
    """A window or a door with a pane and no stated U-value for the whole: pane and frame by
    area, and for an insulating unit the loss along the edge of its glass (EN ISO 10077-1)."""
    share = glazed_share(entry, s)
    if entry.get("paneUStated") is not None:
        pane_u, pane = entry["paneUStated"], f"glass at U {entry['paneUStated']:g} (Pset_DoorWindowGlazingType.ThermalTransmittanceWinter)"
        solid = ""
    else:
        pane_u, what = _sheet(entry.get("paneMaterials") or [], s.get("paneThicknessM"), rsi, rse)
        pane = f"glass as one solid sheet of {what} at U {pane_u:.3g}" if pane_u is not None else ""
        solid = "; a single pane is counted, so an insulating unit must state its ThermalTransmittanceWinter"
    if pane_u is None:
        return None, None, None
    frame_u, frame = 0.0, ""
    if share < 0.9995:
        frame_u, what = _sheet(entry.get("frameMaterials") or [], s.get("frameThicknessM"), rsi, rse)
        if frame_u is None:
            return None, None, None
        frame = f" and a frame of {what} at U {frame_u:.3g}"
    edge = glass_edge(entry, s)
    if edge:
        psi, why = glass_edge_psi(entry, pane_u)
        u = float(f"{share * pane_u + (1.0 - share) * frame_u + edge * psi / s['area']:.6g}")
        what = f"{share * 100:.0f} % {pane}{frame}"
        return u, f"pane, frame and the edge of the glass: {what}", (
            f"a {s['kind']} of {what}: U {u:.3g} W/m2K by area with {edge:.2f} m of glass edge at psi {psi:g} W/mK "
            f"(EN ISO 10077-1's default for a conventional spacer in {why}), with surface resistances {rsi:g} inside and "
            f"{rse:g} on the other side")
    u = float(f"{share * pane_u + (1.0 - share) * frame_u:.6g}")
    what = f"{share * 100:.0f} % {pane}{frame}"
    edgeless = ("a single sheet has no spacer, so there is no loss along the edge of the glass" if solid
                else "the loss along the edge of the glass is not counted")
    return u, f"pane and frame: {what}", (f"a {s['kind']} of {what}: U {u:.3g} W/m2K by area (EN ISO 10077-1), with surface resistances "
                                          f"{rsi:g} inside and {rse:g} on the other side; {edgeless}{solid}")


def _room_side(layers: list[dict], near_slice_m: Optional[float]) -> Optional[list[dict]]:
    """Of a buildup with a ventilated layer (``IsVentilated``), the layers between the room and it:
    EN ISO 6946 counts nothing past a well-ventilated air layer. Which end of IFC's list faces the
    room is read off the geometry: the end whose layers up to the air layer are as thick as the
    element's first solid seen from the room. None when that cannot be told."""
    gaps = [i for i, layer in enumerate(layers) if layer.get("ventilated")]
    if not gaps or near_slice_m is None:
        return None
    first, last = layers[:gaps[0]], layers[gaps[-1] + 1:]
    sides = [side for side in (first, last) if side]
    if not sides:
        return None
    return min(sides, key=lambda side: abs(sum(layer["thicknessM"] for layer in side) - near_slice_m))


def _resistance(entry: dict, thickness_m: Optional[float],
                near_slice_m: Optional[float] = None) -> Optional[tuple[float, str, str, bool]]:
    """One element's thermal resistance (m2K/W) from its material layers, or from its thickness and its
    one material's conductivity; with what it is of, where that came from, and whether a ventilated
    layer ends it (nothing past it counts, and its far side takes the inside surface resistance).
    None when IFC says too little."""
    layers, materials = entry.get("layers"), entry["materials"]
    vented = False
    if layers and any(layer.get("ventilated") for layer in layers):
        layers = _room_side(layers, near_slice_m)
        vented = layers is not None
    if layers and all(layer["conductivity"] and layer["thicknessM"] > 0 for layer in layers):
        what = " + ".join(f"{layer['thicknessM'] * 1000:.0f} mm {layer['name']} ({layer['conductivity']:g} W/mK)" for layer in layers)
        return (sum(layer["thicknessM"] / layer["conductivity"] for layer in layers),
                what + (" up to a ventilated layer" if vented else ""), "material layers", vented)
    if not entry.get("layers") and thickness_m and len(materials) == 1 and materials[0]["conductivity"]:
        return (thickness_m / materials[0]["conductivity"],
                f"{thickness_m * 1000:.0f} mm {materials[0]['name']} ({materials[0]['conductivity']:g} W/mK)",
                "thickness and Pset_MaterialThermal.ThermalConductivity", False)
    return None


def _behind_resistance(behind: Optional[list]) -> tuple[float, str, list[str], bool]:
    """What the layers stacked behind a surface add to its resistance: per layer the mean of its
    elements' resistances by the share of the layer each covers. With the description, the
    elements that say too little to count (named, never guessed), and whether a ventilated layer
    ended the stack."""
    total, said, unsaid = 0.0, [], []
    for layer in behind or []:
        counted = [(share, _resistance(entry, thickness, first), entry) for entry, share, thickness, first in layer]
        known = [(share, r) for share, r, _e in counted if r is not None]
        unsaid += [entry["ref"] for _s, r, entry in counted if r is None]
        if not known:
            continue
        cover = sum(share for share, _r in known)
        total += sum(share * r[0] for share, r in known) / cover
        names = sorted({entry["ref"] for _s, r, entry in counted if r is not None})
        what = known[0][1][1] if len(names) == 1 else f"{known[0][1][1]} and the like ({len(names)} elements)"
        said.append(f"{what} of {names[0]}" if len(names) == 1 else what)
        if any(r[3] for _share, r in known):
            return total, " + ".join(said), unsaid, True
    return total, " + ".join(said), unsaid, False


def u_value(entry: dict, kind: str, to: str, thickness_m: Optional[float], s: Optional[dict] = None,
            behind: Optional[list] = None) -> tuple[Optional[float], Optional[str], Optional[str]]:
    """A surface's U-value (W/m2K), where it came from, and the assumption made (None when IFC stated it).
    ``(None, None, None)`` when IFC neither states it nor says enough to derive it.

    ``behind``: the elements stacked behind it, layer by layer (``_stack``), each ``(entry, share, thickness,
    first solid)``; their resistances add to the element's own (a ceiling board and the insulation over
    it, a wall's core and the leaf outside it)."""
    if entry["uStated"] is not None:
        return entry["uStated"], entry["uStatedFrom"], None
    rsi = RSI[kind]
    rse = {"ground": 0.0, "zone": far_rsi(kind), "unheated": far_rsi(kind)}.get(to, RSE)
    if s is not None and (s.get("paneArea") or 0.0) >= MIN_AREA_M2:
        return _pane_and_frame_u(entry, s, rsi, rse)
    own = _resistance(entry, thickness_m, (s or {}).get("nearSliceM"))
    if own is None:
        return None, None, None
    resistance, what, source, vented = own
    if not vented:
        more, more_what, unsaid, vented = _behind_resistance(behind)
        if more_what:
            resistance += more
            what = f"{what} + behind it {more_what}"
    else:
        unsaid = []
    if vented and to == "outside":
        rse = rsi                                  # EN ISO 6946: past a well-ventilated layer, Rse = Rsi
    u = float(f"{1.0 / (rsi + resistance + rse):.6g}")
    unsaid_note = (f"; behind it {', '.join(unsaid)} state(s) too little to count and is not counted" if unsaid else "")
    return u, f"{source}: {what}", (f"a {kind} of {what} to {'another room' if to == 'zone' else to}: U {u:.3g} W/m2K, "
                                    f"with surface resistances {rsi:g} inside and {rse:g} on the other side (EN ISO 6946)"
                                    f"{unsaid_note}")


def capacity(entry: dict, kind: str, thickness_m: Optional[float]) -> tuple[Optional[float], Optional[str]]:
    """The heat a construction stores per square metre and kelvin (J/m2K) and where the figure came
    from: thickness x density x specific heat, over its layers or its one material. None where IFC
    does not state both for every layer, and for a window or a door. Of the element that faces the
    room only: what is stacked behind it lies past its insulation as often as not."""
    if kind in ("window", "door"):
        return None, None
    layers, materials = entry.get("layers"), entry["materials"]
    if layers and all(layer["densityKgPerM3"] and layer["specificHeatJPerKgK"] and layer["thicknessM"] > 0 for layer in layers):
        stored = sum(layer["thicknessM"] * layer["densityKgPerM3"] * layer["specificHeatJPerKgK"] for layer in layers)
        return float(f"{stored:.6g}"), "material layers: thickness x MassDensity x SpecificHeatCapacity"
    if not layers and thickness_m and len(materials) == 1 and materials[0]["densityKgPerM3"] and materials[0]["specificHeatJPerKgK"]:
        stored = thickness_m * materials[0]["densityKgPerM3"] * materials[0]["specificHeatJPerKgK"]
        return float(f"{stored:.6g}"), (f"{thickness_m * 1000:.0f} mm {materials[0]['name']}: thickness x MassDensity x "
                                        "SpecificHeatCapacity")
    return None, None


def looks_towards(normal: Any, north: Optional[list[float]]) -> tuple[Optional[float], float]:
    """Which way a surface's side away from the room looks: the compass direction (0 north, 90
    east; None for one that looks straight up or down) and the angle from straight up."""
    n = np.asarray(normal, dtype=np.float64)
    length = float(np.linalg.norm(n))
    if length < 1e-9:
        return None, 90.0
    n = n / length
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(n[2])))))
    if tilt < 1.0 or tilt > 179.0:
        return None, round(tilt, 2)
    nx, ny = north or [0.0, 1.0]
    east = (ny, -nx)
    azimuth = math.degrees(math.atan2(n[0] * east[0] + n[1] * east[1], n[0] * nx + n[1] * ny)) % 360.0
    return round(azimuth, 2) % 360.0, round(tilt, 2)


def _surface_entry(entry: dict, part_areas: dict) -> dict:
    """The element as one surface of it sees it. An element of several materials and no layer set (round logs
    and the moss between them) says nothing as a whole; where the pieces that lie on the surface are of one
    material that states its conductivity, the surface is of that material, and its thickness is measured
    through them. Where they are of several that all state it, the surface is of them side by side
    (``side_by_side``). Else the element as it is."""
    if entry.get("layers") or len(entry["materials"]) <= 1 or not part_areas:
        return entry
    named: dict[str, dict] = {}
    share: dict[str, float] = {}
    kinds = entry.get("partMaterials") or []
    for pid, area in part_areas.items():
        at = entry["meshIds"].index(pid) if pid in entry["meshIds"] else None
        if at is None or at >= len(kinds):
            return entry
        material = kinds[at]
        named[material["name"]] = material
        share[material["name"]] = share.get(material["name"], 0.0) + float(area)
    if len(named) == 1:
        material = next(iter(named.values()))
        return {**entry, "materials": [material]} if material["conductivity"] else entry
    return {**entry, "materials": [side_by_side(named, share)]} if all(m["conductivity"] for m in named.values()) else entry


def side_by_side(named: dict[str, dict], share: dict[str, float]) -> dict:
    """Materials that lie beside each other across a surface (round logs and the moss between them) as one: heat
    goes through each by its share of the area, in parallel (EN ISO 6946's upper limit: the conductivity is the
    area-weighted mean). Density and specific heat are weighted the same way when every one states them."""
    total = sum(share.values())
    w = {k: share[k] / total for k in named}
    order = sorted(named, key=lambda k: -w[k])

    def mean(key):
        vals = [named[k][key] for k in order]
        return float(f"{sum(w[k] * named[k][key] for k in order):.6g}") if all(v is not None for v in vals) else None
    return {"name": " beside ".join(f"{k} {100 * w[k]:.0f}%" for k in order) + " (side by side)",
            "conductivity": mean("conductivity"), "densityKgPerM3": mean("densityKgPerM3"),
            "specificHeatJPerKgK": mean("specificHeatJPerKgK")}


def _surface(s: dict, entries: list[dict], refs: list[str], north: Optional[list[float]]) -> tuple[dict, Optional[str]]:
    entry = _surface_entry(entries[s["owner"]], s.get("partAreas") or {})
    behind = [[(entries[owner], share, thickness, first) for owner, share, thickness, first in layer] for layer in s.get("behind") or []]
    u, u_from, assumed = u_value(entry, s["kind"], s["to"], s["thicknessM"], s, behind)
    glazed = glazed_share(entry, s)
    stored, stored_from = capacity(entry, s["kind"], s["thicknessM"])
    azimuth, tilt = looks_towards(s["n"], north)
    return ({"kind": s["kind"], "ref": entry["ref"], "globalId": entry["globalId"], "areaM2": round(s["area"], 4),
             "to": s["to"], "toZone": refs[s["toZone"]] if s["toZone"] is not None else None,
             "uWPerM2K": u, "uFrom": u_from, "places": s["places"], "azimuthDeg": azimuth, "tiltDeg": tilt,
             "capacityJPerM2K": stored, "capacityFrom": stored_from,
             "gValue": entry.get("gStated") if s["kind"] == "window" or (s["kind"] == "door" and glazed) else None,
             "glazedShare": glazed, "glassEdgeM": glass_edge(entry, s) if u is not None else None,
             # thermal 1.6: where the surface is, for a picture through it (sim-solver 1.11, cloud)
             "normal": [round(float(c), 6) for c in np.asarray(s["n"], dtype=float) / max(float(np.linalg.norm(s["n"])), 1e-12)],
             "thicknessM": round(float(s["thicknessM"]), 4) if s.get("thicknessM") else None}, assumed)


# ---------------------------------------------------------------------------------- what shades a window

#: What shades a window (``thermal`` 1.4): the sun's directions in bins of SHADE_STEP_DEG, SHADE_COLUMNS of
#: azimuth by SHADE_BANDS of altitude, the altitude band first.
SHADE_STEP_DEG = 10
SHADE_COLUMNS, SHADE_BANDS = 36, 9
#: Triangles are tested against a window's rays this many at a time: what bounds the memory.
SHADE_CHUNK = 1024
#: A ray counts what it meets this far along its way and farther (m): not the place it leaves from.
SHADE_START_M = 1e-4


def sun_bins(north: Optional[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """The direction at the middle of every bin of the sun, in the model's axes (the altitude band
    first), and each bin's share of the sky: ``sin`` of its upper altitude less ``sin`` of its lower,
    over the columns."""
    nx, ny = north or [0.0, 1.0]
    length = math.hypot(nx, ny) or 1.0
    nx, ny = nx / length, ny / length
    east = (ny, -nx)
    dirs, weight = [], []
    for band in range(SHADE_BANDS):
        alt = math.radians(SHADE_STEP_DEG * band + SHADE_STEP_DEG / 2)
        share = (math.sin(math.radians(SHADE_STEP_DEG * (band + 1))) - math.sin(math.radians(SHADE_STEP_DEG * band))) / SHADE_COLUMNS
        for column in range(SHADE_COLUMNS):
            az = math.radians(SHADE_STEP_DEG * column + SHADE_STEP_DEG / 2)
            across = (math.sin(az) * east[0] + math.cos(az) * nx, math.sin(az) * east[1] + math.cos(az) * ny)
            dirs.append((math.cos(alt) * across[0], math.cos(alt) * across[1], math.sin(alt)))
            weight.append(share)
    return np.array(dirs, dtype=np.float64), np.array(weight, dtype=np.float64)


def blockers(meshes: dict, not_solid: set[int]) -> tuple[np.ndarray, np.ndarray]:
    """Every triangle that can stand in the sun's way, of the model and the site, and whose it is."""
    tris, owner = [np.zeros((0, 3, 3))], [np.zeros(0, dtype=np.int64)]
    for pid in sorted(meshes):
        _cls, verts, faces = meshes[pid]
        if pid in not_solid or not len(faces):
            continue
        tris.append(np.asarray(verts, dtype=np.float64)[faces])
        owner.append(np.full(len(faces), pid, dtype=np.int64))
    return np.concatenate(tris), np.concatenate(owner)


def hidden(origins: np.ndarray, dirs: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Per ray, whether it meets a triangle on its way (Moller-Trumbore, both faces)."""
    hit = np.zeros(len(origins), dtype=bool)
    for i in range(0, len(tris), SHADE_CHUNK):
        todo = np.flatnonzero(~hit)
        if not len(todo):
            break
        o, d, t = origins[todo], dirs[todo], tris[i:i + SHADE_CHUNK]
        v0, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        pvec = np.cross(d[:, None, :], e2[None, :, :])
        det = np.einsum("rtk,tk->rt", pvec, e1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tvec = o[:, None, :] - v0[None, :, :]
        u = np.einsum("rtk,rtk->rt", tvec, pvec) * inv
        qvec = np.cross(tvec, e1[None, :, :])
        v = np.einsum("rk,rtk->rt", d, qvec) * inv
        along = np.einsum("tk,rtk->rt", e2, qvec) * inv
        hit[todo] = (ok & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (along > SHADE_START_M)).any(axis=1)
    return hit


def shade_of(places: list, normal: Any, own: Iterable[int], solid: tuple[np.ndarray, np.ndarray],
             bins: tuple[np.ndarray, np.ndarray]) -> dict:
    """What hides the sun from a window, by the sun's bin (``sunlit``: the share of its places it reaches)
    and the share of sky it sees (``skyView``), cast from its places against every triangle but its own."""
    dirs, weight = bins
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    facing = dirs @ n
    front = np.flatnonzero(facing > 1e-9)
    sunlit = np.zeros(len(dirs))
    points = np.asarray(places, dtype=np.float64).reshape(-1, 3)
    if len(front) and len(points):
        tris, owner = solid
        # Only what lies (partly) in front of the glass and (partly) above its lowest place can stand in
        # the way of a sun that is above the horizon and in front of it.
        keep = ~np.isin(owner, np.fromiter(own, dtype=np.int64))
        keep &= ((tris - points.mean(axis=0)) @ n).max(axis=1) > 0.0
        keep &= tris[:, :, 2].max(axis=1) > points[:, 2].min()
        origins = np.repeat(points, len(front), axis=0)
        rays = np.tile(dirs[front], (len(points), 1))
        blocked = hidden(origins, rays, tris[keep]).reshape(len(points), len(front))
        sunlit[front] = 1.0 - blocked.mean(axis=0)
    seen = weight[front] * facing[front]
    sky = float((seen * sunlit[front]).sum() / seen.sum()) if len(front) and seen.sum() > 0 else 0.0
    return {"sunlit": [round(float(v), 6) for v in sunlit], "skyView": round(sky, 6)}


# ------------------------------------------------------------------------------------- the export

def _rooms(spaces: list[dict], named: dict, meshes: dict) -> list[dict]:
    """Each room with its solid as faces and its volume."""
    by_global_id = {global_id: pid for pid, (_ref, global_id) in named.items()}
    rooms = []
    for space in spaces:
        _cls, verts, faces = meshes[by_global_id[space["globalId"]]]
        tris = verts[faces]
        flat, volume = _faces(tris)
        rooms.append({"space": space, "tris": tris, "faces": flat, "volume": volume})
    return rooms


def bare_faces(ref: str, faces: list[dict]) -> Optional[str]:
    """What of a room's boundary no element covers, by where it faces, said as one sentence; None when every face
    is covered but for less than ``BARE_M2`` each. A room open to the sky, or whose round logs touch its boundary
    only along a line, loses heat there that no surface counts: a result must say so, not look complete."""
    where: dict[str, float] = {}
    for face in faces:
        area = face.get("bareM2", 0.0)
        if area < BARE_M2:
            continue
        nz = float(face["n"][2])
        if nz > COS:
            side = "top (no roof or ceiling)"
        elif nz < -COS:
            side = "bottom (no floor)"
        else:
            side = "sides (no wall)"
        where[side] = where.get(side, 0.0) + area
    if not where:
        return None
    said = ", ".join(f"{area:.1f} m2 of its {side}" for side, area in sorted(where.items()))
    return (f"{ref}: {said} has no element within {GAP_M * 100:g} cm of the room's boundary facing it, so nothing is "
            "counted there: the heat lost through it is missing from every figure")


def export(model: Any) -> dict:
    """``thermal.json`` for a read model (``tools.sim.model.Model``)."""
    if not model.spaces:
        raise SimError("thermal", "the model has no rooms (IfcSpace): heat is counted per room")
    entries = model.thermal
    rooms = _rooms(model.spaces, model.named, model.meshes)
    refs = [room["space"]["ref"] for room in rooms]
    listed = [(z, face) for z, room in enumerate(rooms) for face in room["faces"]]
    every = {"faces": [face for _z, face in listed], "zone": np.array([z for z, _face in listed], dtype=np.int64),
             "n": np.array([face["n"] for _z, face in listed]).reshape(-1, 3),
             "origin": np.array([face["origin"] for _z, face in listed]).reshape(-1, 3)}
    soup = _soup(entries, model.meshes)
    lowest = min(room["space"]["floorM"] for room in rooms)
    derived: list[str] = []
    bare: list[str] = []
    zones = []
    bins, solid, shaded = sun_bins(model.north), None, 0
    for z, room in enumerate(rooms):
        space = room["space"]
        near = _near(soup, room["tris"])
        on_ground = space["floorM"] <= lowest + GROUND_BAND_M
        parts = [p for face in room["faces"] for p in _face_parts(face, z, entries, near, every, on_ground)]
        surfaces = []
        for s in _gathered(parts):
            record, assumed = _surface(s, entries, refs, model.north)
            record["shade"] = None
            if record["to"] == "outside" and (record["kind"] == "window" or (record["kind"] == "door" and record["glazedShare"])):
                if solid is None:
                    solid = blockers(model.meshes, model.not_solid)
                record["shade"] = shade_of(s["places"], s["n"], entries[s["owner"]]["meshIds"], solid, bins)
                shaded += 1
            surfaces.append(record)
            if assumed is not None and assumed not in derived:
                derived.append(assumed)
        surfaces.sort(key=lambda s: (KINDS.index(s["kind"]), s["ref"], s["to"], s["toZone"] or ""))
        bare_note = bare_faces(space["ref"], room["faces"])
        if bare_note is not None:
            bare.append(bare_note)
            print(f"thermal: WARNING {bare_note}", file=sys.stderr, flush=True)
        corners = room["tris"].reshape(-1, 3)
        zones.append({"ref": space["ref"], "globalId": space["globalId"], "floorM": space["floorM"], "heightM": space["heightM"],
                      "areaM2": space["areaM2"], "volumeM3": round(room["volume"], 3),
                      "boxM": {"min": [round(float(v), 3) for v in corners.min(axis=0)],
                               "max": [round(float(v), 3) for v in corners.max(axis=0)]},
                      "surfaces": surfaces})
    assumptions = [
        f"a room's surfaces are the parts of walls, slabs, coverings, roofs, windows and doors that lie within {GAP_M * 100:g} cm of "
        f"the room's own boundary (its IfcSpace solid) and face it, the nearest where two lie one behind the other; a window or a "
        f"door may sit up to {REVEAL_M:g} m into its wall; an element that touches the boundary also covers it where its surface "
        f"curves up to {ROUND_M:g} m away while still looking into the room (a round log), and materials that lie side by side "
        f"on a surface (logs and moss) conduct in parallel by their shares of it",
        f"what lies behind a surface counts with it, layer by layer: the elements that face the room within {GAP_M * 100:g} cm of "
        "the far side of the layer before and together cover at least half of the surface, each layer by the mean of their "
        "resistances by the share each covers; what covers the rest of a layer (a beam, a batten) is not counted, and a gap "
        f"wider than {GAP_M * 100:g} cm ends the stack",
        "a room's volume is that of its IfcSpace solid",
        f"another room within {ADJACENT_M:g} m behind a surface is on its other side; the floor of a room on the lowest floor "
        "level lies on the ground; every other surface faces outside",
        "which rooms have a heater is not read from the model: IFC has no plain statement of it, so a scenario names the rooms with none",
        "north is as the IFC states it (TrueNorth)" if model.north else "north is along the model's +Y: the IFC states no TrueNorth",
        *sorted(derived), *bare]
    if shaded:
        assumptions.append(f"what shades a window or a glazed door is cast from its places toward the middle of every "
                           f"{SHADE_STEP_DEG}° bin of the sun's direction, against every triangle of the model and the site but its own; "
                           "the light what stands in the way throws back is not counted")
    return {"thermal": "1.6", "units": "m", "zones": zones, "assumptions": assumptions}


# --------------------------------------------------------------------------------------- the solver

PLURAL = {"wall": "walls", "roof": "roof", "window": "windows", "door": "doors", "floor": "floor"}


def _chosen(zones: list[dict], wanted: list[str]) -> list[dict]:
    for i, ref in enumerate(wanted):
        if not any(ref in (z["ref"], z["globalId"]) for z in zones):
            raise SimError(f"inputs.rooms[{i}]", f"the model has no room '{ref}'; its rooms are: {', '.join(z['ref'] for z in zones[:20])}")
    return [z for z in zones if not wanted or z["ref"] in wanted or z["globalId"] in wanted]


def named_zones(zones: list[dict], wanted: list[str], at: str) -> list[str]:
    """The refs of the rooms an input names (by ref or GlobalId), each once however often it is named;
    one the model does not hold is refused."""
    refs: list[str] = []
    for i, ref in enumerate(wanted):
        found = next((z["ref"] for z in zones if ref in (z["ref"], z["globalId"])), None)
        if found is None:
            raise SimError(f"{at}[{i}]", f"the model has no room '{ref}'; its rooms are: {', '.join(z['ref'] for z in zones[:20])}")
        if found not in refs:
            refs.append(found)
    return refs


def other_side_c(surface: dict, own: float, outside: float, ground: float, beside: Optional[dict] = None) -> float:
    """How warm it is on a surface's other side. Another room is as warm as this one unless
    ``beside`` holds its temperature: that of a room with no heater, or of the heated room beside one."""
    if surface["to"] == "zone":
        return (beside or {}).get(surface["toZone"], own)
    if surface["to"] == "unheated":
        return own
    return ground if surface["to"] == "ground" else outside


def surface_loss(surface: dict, inside: float, outside: float, ground: float, beside: Optional[dict] = None) -> Optional[float]:
    """What one surface lets out (W). Nothing to a room that is as warm. None when the surface has
    no U-value and the other side is not as warm: not computed, not guessed."""
    other = other_side_c(surface, inside, outside, ground, beside)
    if other == inside and surface["to"] in ("zone", "unheated"):
        return 0.0
    if surface["uWPerM2K"] is None:
        return None
    return surface["uWPerM2K"] * surface["areaM2"] * (inside - other)


def inside_surface_c(surface: dict, inside: float, outside: float, ground: float, beside: Optional[dict] = None) -> Optional[float]:
    """How warm a surface is on the room's side: the room's air less the drop across the inside surface
    resistance, ``inside - U x Rsi x (inside - other side)``. As warm as the room towards a room that is as
    warm. None with no U-value: not computed, not guessed."""
    other = other_side_c(surface, inside, outside, ground, beside)
    if other == inside and surface["to"] in ("zone", "unheated"):
        return inside
    if surface["uWPerM2K"] is None:
        return None
    return inside - surface["uWPerM2K"] * RSI[surface["kind"]] * (inside - other)


def room_temperatures(zones: list[dict], inputs: dict, unheated: list[str]) -> dict[str, float]:
    """The heated rooms ``room_c`` keeps at their own temperature, by ref. A room named twice, one also
    named as unheated, and one the model does not hold are refused where they are named."""
    kept: dict[str, float] = {}
    for i, said in enumerate(inputs.get("room_c") or []):
        at = f"inputs.room_c[{i}].room"
        ref = next((z["ref"] for z in zones if said["room"] in (z["ref"], z["globalId"])), None)
        if ref is None:
            raise SimError(at, f"the model has no room '{said['room']}'; its rooms are: {', '.join(z['ref'] for z in zones[:20])}")
        if ref in kept:
            raise SimError(at, f"{ref} is given a temperature twice")
        if ref in unheated:
            raise SimError(at, f"{ref} is named as unheated: a room with no heater is not kept at a temperature")
        kept[ref] = float(said["c"])
    return kept


def temperatures(zones: list[dict], inputs: dict, cold: dict, kept: Optional[dict] = None) -> dict[str, float]:
    """Every room's temperature: its own where ``room_c`` keeps it at one, worked out where it has no
    heater, else ``inside_c``."""
    inside = float(inputs["inside_c"])
    return {z["ref"]: cold.get(z["ref"], (kept or {}).get(z["ref"], inside)) for z in zones}


def unheated_temperatures(zones: list[dict], unheated: list[str], inputs: dict, kept: Optional[dict] = None) -> dict[str, float]:
    """The temperature of every room with no heater: the one at which what comes in through its
    surfaces and with the air equals what goes out. Rooms with no heater that adjoin are solved
    together; every other room is at its own temperature (``kept``) or ``inside_c``. A surface with
    no U-value is left out."""
    inside, outside, ground = float(inputs["inside_c"]), float(inputs["outside_c"]), float(inputs["ground_c"])
    kept = kept or {}
    index = {ref: i for i, ref in enumerate(unheated)}
    matrix, rhs = np.zeros((len(unheated), len(unheated))), np.zeros(len(unheated))
    for zone in zones:
        i = index.get(zone["ref"])
        if i is None:
            continue
        air = AIR_WH_M3K * float(inputs["air_changes_per_h"]) * zone["volumeM3"]
        matrix[i, i] += air
        rhs[i] += air * outside
        for s in zone["surfaces"]:
            if s["uWPerM2K"] is None or s["to"] == "unheated":
                continue
            through = s["uWPerM2K"] * s["areaM2"]
            matrix[i, i] += through
            if s["to"] == "zone" and s["toZone"] in index:
                matrix[i, index[s["toZone"]]] -= through
            else:
                rhs[i] += through * (kept.get(s["toZone"], inside) if s["to"] == "zone" else ground if s["to"] == "ground" else outside)
    if len(unheated) and np.linalg.matrix_rank(matrix) < len(unheated):
        alone = next((i for i in range(len(unheated)) if matrix[i, i] <= 0.0), 0)   # what joins a room is never negative
        names = {zone["ref"]: (zone["ref"], zone.get("globalId")) for zone in zones}
        said = next((n for n, ref in enumerate(inputs.get("unheated", [])) if ref in names[unheated[alone]]), alone)
        raise SimError(f"inputs.unheated[{said}]", f"nothing joins {unheated[alone]} to anything: no surface of it has a U-value "
                                                    "and its air does not change, so its temperature cannot be worked out")
    solved = np.linalg.solve(matrix, rhs) if len(unheated) else np.zeros(0)
    return {ref: float(solved[i]) for ref, i in index.items()}


def _surface_samples(zones: list[dict], inside: float, outside: float, ground: float,
                     cold: Optional[dict] = None, every: Optional[dict] = None) -> tuple[list[dict], np.ndarray, np.ndarray, Optional[dict]]:
    """Every place of every surface whose temperature is known, room by room: the owners (each room's box),
    the places as fractions of their room's box, their temperatures, and the coldest surface of a heated
    room. ``cold`` holds the temperature of every room with no heater, ``every`` that of every room."""
    owners, points, temps = [], [], []
    coldest: Optional[dict] = None
    cold = cold or {}
    for zone in zones:
        own = (every or {}).get(zone["ref"], cold.get(zone["ref"], inside))
        # Beside a room with no heater, every room that has one is at ``inside``.
        beside = every if every is not None else cold if zone["ref"] not in cold else {
            s["toZone"]: cold.get(s["toZone"], inside) for s in zone["surfaces"] if s["to"] == "zone"}
        low, high = np.array(zone["boxM"]["min"], dtype=float), np.array(zone["boxM"]["max"], dtype=float)
        size = np.maximum(high - low, 1e-6)
        first = len(points)
        for surface in zone["surfaces"]:
            warm = inside_surface_c(surface, own, outside, ground, beside)
            if warm is None:
                continue
            as_warm = surface["to"] in ("zone", "unheated") and other_side_c(surface, own, outside, ground, beside) == own
            if zone["ref"] not in cold and not as_warm and (coldest is None or warm < coldest["c"]):
                coldest = {"c": warm, "ref": surface["ref"], "room": zone["ref"], "own": own,
                           "at": surface["places"][0] if surface["places"] else None}
            for place in surface["places"]:
                points.append(np.clip((np.array(place, dtype=float) - low) / size, 0.0, 1.0))
                temps.append(warm)
        owners.append({"ref": zone["ref"], "globalId": zone["globalId"], "origin": [float(v) for v in low],
                       "axes": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "sizeM": [round(float(v), 6) for v in size],
                       "first": first, "count": len(points) - first})
    raw = np.round(np.array(points).reshape(-1, 3) * 65535.0).astype("<u2")
    return owners, raw, np.array(temps, dtype="<f4"), coldest


# ------------------------------------------------------------------ the temperatures in walls and rooms

#: The air of a room is laid on a lattice of points about this far apart (m), so its middle reads as its air
#: and only the air near a surface leans to the surface's temperature.
AIR_STEP_M = 1.5
#: At most this many air points per room along each side.
AIR_POINTS = 6
#: What the volume's picture is good to (degC): the steady profile through a construction is drawn straight
#: between its faces, whatever its layers.
VOLUME_TOLERANCE_C = 0.25


def _far_rse(surface: dict) -> float:
    """The surface resistance on a surface's far side: outside, the ground (none), or the other room's."""
    if surface["to"] == "ground":
        return 0.0
    if surface["to"] in ("zone", "unheated"):
        return far_rsi(surface["kind"])
    return RSE


def in_outline(xy: np.ndarray, outline: list) -> np.ndarray:
    """Which plan points lie inside a polygon (even-odd rule; a point on the edge may go either way)."""
    poly = np.asarray(outline, dtype=float)
    x, y = xy[:, 0][:, None], xy[:, 1][:, None]
    x0, y0 = poly[:, 0][None, :], poly[:, 1][None, :]
    x1, y1 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    crosses = (y0 > y) != (y1 > y)
    at = x0 + (y - y0) * (x1 - x0) / np.where(y1 != y0, y1 - y0, 1.0)
    return (crosses & (x < at)).sum(axis=1) % 2 == 1

def _air_lattice(low: np.ndarray, high: np.ndarray, outline: Optional[list]) -> np.ndarray:
    """Points through a room's air: a lattice inside its box, kept within its outline when it has one."""
    size = np.maximum(high - low, 1e-6)
    counts = np.clip(np.round(size / AIR_STEP_M), 1, AIR_POINTS).astype(int)
    axes = [low[k] + (np.arange(counts[k]) + 0.5) * size[k] / counts[k] for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if outline is not None and len(outline) >= 3:
        kept = grid[in_outline(grid[:, :2], outline)]
        grid = kept if len(kept) else ((low + high) / 2)[None, :]
    return grid


def volume_cloud(zones: list[dict], spaces: dict, inside: float, outside: float, ground: float,
                 cold: Optional[dict] = None, every: Optional[dict] = None) -> tuple[Any, dict]:
    """The temperatures in the rooms and through what bounds them, as a ``cloud`` of one frame (sim-solver 1.11).

    A room: a lattice of points through its air at its temperature, and one at every place of its surfaces
    (2 cm into the room) at that surface's inside temperature, so the air near a cold window reads colder and
    room and wall meet at one temperature. An element: at every place of a surface with a U-value and a
    measured thickness, three points along the surface's normal through the construction (room face, middle,
    far face), the steady profile drawn straight between the faces. ``spaces`` maps a room's ref to its
    ``spaces.json`` item (for its outline). Returns the cloud and what was left out, by element ref."""
    from tools.sim.cloud import Cloud, Value, box_around, upright_axes   # noqa: PLC0415
    cloud = Cloud("volume", [Value("t", "temperature", "degC", tolerance=VOLUME_TOLERANCE_C)])
    cold = cold or {}
    points: list[np.ndarray] = []
    owner: list[np.ndarray] = []
    temps: list[np.ndarray] = []
    walls: dict[str, dict] = {}       # globalId -> {ref, normal, points, temps}
    unmeasured: set[str] = set()
    for zone in zones:
        own = (every or {}).get(zone["ref"], cold.get(zone["ref"], inside))
        beside = every if every is not None else cold if zone["ref"] not in cold else {
            s["toZone"]: cold.get(s["toZone"], inside) for s in zone["surfaces"] if s["to"] == "zone"}
        low, high = np.array(zone["boxM"]["min"], dtype=float), np.array(zone["boxM"]["max"], dtype=float)
        outline = (spaces.get(zone["ref"]) or {}).get("outline")
        room = cloud.room(zone["ref"], zone["globalId"], low, high, outline)
        air = _air_lattice(low, high, outline)
        points.append(air)
        owner.append(np.full(len(air), room))
        temps.append(np.full(len(air), own))
        for surface in zone["surfaces"]:
            face = inside_surface_c(surface, own, outside, ground, beside)
            if face is None or not surface["places"]:
                continue
            places = np.asarray(surface["places"], dtype=float).reshape(-1, 3)
            points.append(places)
            owner.append(np.full(len(places), room))
            temps.append(np.full(len(places), face))
            normal, thick = surface.get("normal"), surface.get("thicknessM")
            if normal is None or not thick:
                unmeasured.add(surface["ref"])
                continue
            n = np.asarray(normal, dtype=float)
            other = other_side_c(surface, own, outside, ground, beside)
            u = surface["uWPerM2K"]
            far = other if u is None else other + u * (own - other) * _far_rse(surface)
            if u is None:                      # as warm on both sides (inside_surface_c said so): no flow
                far = face
            on_face = places + n * PLACE_INSIDE_M
            wall = walls.setdefault(surface["globalId"], {"ref": surface["ref"], "normal": n, "points": [], "temps": []})
            for depth, value in ((0.0, face), (thick / 2, (face + far) / 2), (thick, far)):
                wall["points"].append(on_face + n * depth)
                wall["temps"].append(np.full(len(places), value))
    for gid, wall in walls.items():
        pts = np.concatenate(wall["points"])
        index = cloud.element(wall["ref"], gid, box_around(pts, upright_axes(wall["normal"])))
        points.append(pts)
        owner.append(np.full(len(pts), index))
        temps.append(np.concatenate(wall["temps"]))
    cloud.frame(np.concatenate(points), np.concatenate(owner), {"t": np.concatenate(temps)})
    return cloud, {"unmeasured": sorted(unmeasured)}


def _bound(colder_by: list[float]) -> str:
    """What a total is when surfaces are left out of it, from how much colder the other side of each
    is: a surface to a colder side could only add to the total, one to a warmer side only take from it."""
    if not colder_by:
        return "exact"
    if all(d >= 0 for d in colder_by):
        return "least"
    return "most" if all(d <= 0 for d in colder_by) else "open"


#: How a total of each kind is worded: before the number, and after the sentence.
WORDED = {"exact": ("", ""), "least": ("at least ", ""), "most": ("at most ", ""),
          "open": ("", "; the surfaces with no U-value are not counted, and may add to it or take from it")}


def _one_bound(bounds: set[str]) -> str:
    """What the sum of several rooms' totals is, from what each of the hedged ones is."""
    if not bounds:
        return "exact"
    return next(iter(bounds)) if len(bounds) == 1 else "open"


#: What a heated room loses to rooms with no heater, and to heated rooms kept at another temperature,
#: in ``byKind`` beside the kinds of surface.
TO_UNHEATED = "unheated"
TO_ROOMS = "rooms"


def zone_loss(zone: dict, inputs: dict, cold: Optional[dict] = None, every: Optional[dict] = None) -> dict:
    """One heated room: what each surface lets out, the sums by kind (what goes to rooms with no
    heater, and to heated rooms at another temperature, apart), the air's share and the total. ``cold``
    holds the temperature of every room with no heater, ``every`` that of every room (``room_c``)."""
    outside, ground = float(inputs["outside_c"]), float(inputs["ground_c"])
    beside = every if every is not None else cold
    inside = (every or {}).get(zone["ref"], float(inputs["inside_c"]))
    per_surface = [surface_loss(s, inside, outside, ground, beside) for s in zone["surfaces"]]
    missing = [s for s, q in zip(zone["surfaces"], per_surface) if q is None]
    by_kind: dict[str, float] = {}
    for s, q in zip(zone["surfaces"], per_surface):
        if q is not None:
            kind = s["kind"]
            if s["to"] == "zone" and s["toZone"] in (cold or {}):
                kind = TO_UNHEATED
            elif s["to"] == "zone" and other_side_c(s, inside, outside, ground, beside) != inside:
                kind = TO_ROOMS
            by_kind[kind] = by_kind.get(kind, 0.0) + q
    air = AIR_WH_M3K * float(inputs["air_changes_per_h"]) * zone["volumeM3"] * (inside - outside)
    return {"perSurface": per_surface, "byKind": by_kind, "air": air, "total": sum(by_kind.values()) + air, "missing": missing,
            "bound": _bound([inside - other_side_c(s, inside, outside, ground, beside) for s in missing]), "c": inside}


def unheated_room(zone: dict, inputs: dict, cold: dict, kept: Optional[dict] = None) -> dict:
    """One room with no heater: what its surfaces to the outside and the ground let out at its own
    temperature (what passes between rooms is counted from the heated side, once), what comes in
    from the rooms beside it, and its surfaces that could not be counted."""
    inside, outside, ground = float(inputs["inside_c"]), float(inputs["outside_c"]), float(inputs["ground_c"])
    own = cold[zone["ref"]]
    per_surface: list[Optional[float]] = []
    missing, from_beside = [], 0.0
    for s in zone["surfaces"]:
        other = cold.get(s["toZone"], (kept or {}).get(s["toZone"], inside)) if s["to"] == "zone" else other_side_c(s, own, outside, ground)
        if s["uWPerM2K"] is None:
            # Not known, towards a room as well: what a wall with no U-value passes is never shown as nothing.
            per_surface.append(0.0 if s["to"] == "unheated" else None)
            if s["to"] != "unheated":
                missing.append(s)
            continue
        through = s["uWPerM2K"] * s["areaM2"] * (own - other)
        per_surface.append(0.0 if s["to"] in ("zone", "unheated") else through)
        if s["to"] == "zone":
            from_beside -= through
    return {"perSurface": per_surface, "missing": missing, "fromBeside": from_beside, "c": own}


def _series_ids(refs: list[str]) -> list[str]:
    """A series id per room: its ref with ``:`` as ``_``, and whatever else an id cannot hold made ``_`` too."""
    ids: list[str] = []
    for ref in refs:
        plain = "".join(c if c.isascii() and (c.isalnum() or c in "_-") else "_" for c in ref.lower())
        plain = (plain if plain[:1].isalnum() else "r" + plain)[:SERIES_ID_LENGTH]
        n, unique = 1, plain
        while unique in ids:
            n += 1
            unique = f"{plain[:SERIES_ID_LENGTH - len(str(n)) - 1]}-{n}"
        ids.append(unique)
    return ids


def _room_events(zone: dict, lost: dict, outside: float) -> list[dict]:
    before, after = WORDED[lost["bound"]]
    shares = [f"{PLURAL[k]} {lost['byKind'][k]:,.0f}" for k in KINDS if k in lost["byKind"]]
    shares += [f"to unheated rooms {lost['byKind'][TO_UNHEATED]:,.0f}"] if TO_UNHEATED in lost["byKind"] else []
    shares += [f"to other rooms {lost['byKind'][TO_ROOMS]:,.0f}"] if TO_ROOMS in lost["byKind"] else []
    shares += [f"air {lost['air']:,.0f}"]
    own = "" if lost.get("kept") is None else f" and {lost['kept']:g} °C inside"
    events = [{"t": 0.0, "kind": "room", "ref": zone["ref"],
               "text": f"{zone['ref']} loses {before}{lost['total']:,.0f} W at {outside:g} °C outside{own}: {', '.join(shares)}{after}"}]
    events += [{"t": 0.0, "kind": "missing", "ref": s["ref"],
                "text": f"{s['ref']} ({s['kind']}, {s['areaM2']:.1f} m2 of {zone['ref']} to {s['to']}) has no U-value: IFC states none "
                        "and its thickness and material do not give one; what it loses is not counted"} for s in lost["missing"]]
    return events


def _unheated_events(zone: dict, room: dict, outside: float) -> list[dict]:
    box = zone["boxM"]
    without = (f"; worked out without {len(room['missing'])} surface(s) that have no U-value" if room["missing"] else "")
    events = [{"t": 0.0, "kind": "unheated", "ref": zone["ref"], "at": [round((lo + hi) / 2, 3) for lo, hi in zip(box["min"], box["max"])],
               "text": f"{zone['ref']} is not heated: {room['c']:.1f} °C with {outside:g} °C outside, with {room['fromBeside']:,.0f} W "
                       f"from the rooms beside it{without}"}]
    events += [{"t": 0.0, "kind": "missing", "ref": s["ref"],
                "text": f"{s['ref']} ({s['kind']}, {s['areaM2']:.1f} m2 of {zone['ref']} to {s['to']}) has no U-value: IFC states none "
                        "and its thickness and material do not give one; the room's temperature is worked out without it"}
               for s in room["missing"]]
    return events


def _per_element(zones: list[dict], losses: list[dict]) -> tuple[list[str], np.ndarray]:
    """What each element lets out, summed over the rooms it faces; no data for one with nothing computed."""
    sums: dict[str, Optional[float]] = {}
    for zone, lost in zip(zones, losses):
        for s, q in zip(zone["surfaces"], lost["perSurface"]):
            have = sums.get(s["globalId"])
            sums[s["globalId"]] = have if q is None else (have or 0.0) + q
    return list(sums), np.array([np.nan if v is None else v for v in sums.values()], dtype="<f4")


def solve(run: Path) -> dict:
    """Runs the scenario in ``run/in`` and writes ``run/out``. Returns the result record."""
    started = time.perf_counter()
    run = Path(run)
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    info = json.loads((run / "in" / "run.json").read_text(encoding="utf-8"))
    thermal = json.loads((run / "in" / "model" / "thermal.json").read_text(encoding="utf-8"))
    inputs = scenario["inputs"]
    no_heater = named_zones(thermal["zones"], list(inputs.get("unheated", [])), "inputs.unheated")
    chosen = {z["ref"] for z in _chosen(thermal["zones"], list(inputs.get("rooms", [])))}
    every = [z for z in thermal["zones"] if z["ref"] in chosen or z["ref"] in no_heater]   # a room with no heater is always part of the run
    if len(every) > MAX_ROOMS:
        raise SimError("inputs.rooms", f"{len(every)} rooms is over this solver's budget of {MAX_ROOMS}: name the rooms to count")
    inside, outside = float(inputs["inside_c"]), float(inputs["outside_c"])
    kept = room_temperatures(thermal["zones"], inputs, no_heater)
    cold = unheated_temperatures(thermal["zones"], no_heater, inputs, kept)
    at = temperatures(thermal["zones"], inputs, cold, kept)
    zones = [z for z in every if z["ref"] not in cold]
    losses = [zone_loss(zone, inputs, cold, at) for zone in zones]
    for zone, lost in zip(zones, losses):
        lost["kept"] = kept.get(zone["ref"])
    aside = [z for z in every if z["ref"] in cold]
    floating = [unheated_room(zone, inputs, cold, kept) for zone in aside]
    elements, values = _per_element(zones + aside, losses + floating)
    if not elements:
        raise SimError("thermal", "nothing bounds the rooms: no wall, slab, roof, window or door lies on a room's boundary")

    events = [e for zone, lost in zip(zones, losses) for e in _room_events(zone, lost, outside)]
    events += [e for zone, room in zip(aside, floating) for e in _unheated_events(zone, room, outside)]
    if kept:
        events.append({"t": 0.0, "kind": "assumed", "text": f"{len(kept)} heated room(s) are kept at their own temperature, every other one at "
                                                            f"{inside:g} °C: " + ", ".join(f"{ref} {c:g} °C" for ref, c in kept.items())
                                                            + "; what passes between two heated rooms is counted by each, so the total holds it once"})
    events += [{"t": 0.0, "kind": "assumed", "text": text} for text in thermal["assumptions"]]
    total, air = sum(lost["total"] for lost in losses), sum(lost["air"] for lost in losses)
    bounds = {lost["bound"] for lost in losses} - {"exact"}
    before, after = WORDED[_one_bound(bounds)]
    events.append({"t": 0.0, "kind": "total",
                   "text": f"{len(zones)} room(s) lose {before}{total:,.0f} W in all at {outside:g} °C outside and {inside:g} °C inside: "
                           f"{total - air:,.0f} through what bounds them, {air:,.0f} with the air{after}"})

    owners, places, temps, coldest = _surface_samples(every, inside, outside, float(inputs["ground_c"]), cold, at)
    if coldest is not None:
        events.append({"t": 0.0, "kind": "coldest", **({"at": coldest["at"]} if coldest["at"] else {}),
                       "text": f"the coldest surface on the inside is {coldest['ref']} in {coldest['room']}: about {coldest['c']:.1f} °C "
                               f"with {coldest['own']:g} °C in the room"})

    out = run / "out"
    (out / "loss").mkdir(parents=True, exist_ok=True)
    (out / "surfaces" / "temperature").mkdir(parents=True, exist_ok=True)
    write_json(out / "surfaces" / "owners.json", owners)
    if len(temps):
        (out / "surfaces" / "points.npy").write_bytes(npy_bytes(places, "<u2"))
        (out / "surfaces" / "temperature" / "00000.npy").write_bytes(npy_bytes(temps, "<f4"))
    span = [float(np.floor(temps.min())), float(np.ceil(max(temps.max(), inside)))] if len(temps) else [inside - 1.0, inside]
    write_json(out / "loss" / "elements.json", elements)
    (out / "loss" / "00000.npy").write_bytes(npy_bytes(values, "<f4"))
    known = values[np.isfinite(values)].astype(np.float64)
    write_json(out / "rooms.json", {"series": [
        {"id": series_id, "quantity": "heat_flow", "unit": "W", "v": [round(lost["total"], 3)]}
        for series_id, lost in zip(_series_ids([z["ref"] for z in zones]), losses)]})
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    solver = info["solver"]
    record = {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m", "storeys": model_storeys(run),
        "time": {"t0": 0.0, "dt": 1.0, "frames": 1, "complete": True},
        "compression": "none", "grid": None,
        "items": [{"id": "loss", "kind": "field", "on": "element", "quantity": "heat_flow", "unit": "W", "dtype": "<f4",
                   "scale": 1.0, "offset": 0.0, "elements": "loss/elements.json",
                   "range": [float(min(known.min(initial=0.0), 0.0)), float(max(known.max(initial=0.0), 0.0))]},
                  {"id": "surfaces", "kind": "samples", "in": "space", "owners": "surfaces/owners.json", "count": int(len(temps)),
                   "values": [{"id": "temperature", "quantity": "surface_temperature", "unit": "degC", "range": span}]},
                  {"id": "rooms", "kind": "series", "file": "rooms.json"},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]}
    if inputs.get("volume") is not None:               # sim-solver 1.11: a picture of the temperatures, when asked
        spaces_file = run / "in" / "model" / "spaces.json"
        spaces = {item["ref"]: item for item in json.loads(spaces_file.read_text(encoding="utf-8"))["items"]} if spaces_file.is_file() else {}
        cloud, left = volume_cloud(every, spaces, inside, outside, float(inputs["ground_c"]), cold, at)
        record["items"].insert(2, cloud.write(out))
        if left["unmeasured"]:
            with (out / "events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"t": 0.0, "kind": "assumed", "text":
                                     f"{len(left['unmeasured'])} element(s) have no measured thickness, so the picture shows their "
                                     f"room side only, not through them: " + ", ".join(left["unmeasured"][:12])}, ensure_ascii=False) + "\n")
    write_json(out / "result.json", record)
    return record


def ask(run: Path, question: dict) -> dict:
    """Answers a question about a run (sim-solver 1.17): the temperature ``t`` at an element, on a room's side
    or ``depthMm`` into it, from the run's own inputs (a steady run keeps nothing else). The same numbers as
    ``surfaces`` and the ``volume`` picture: straight through the construction between its faces. A question
    about a place this run does not hold is refused at its path; a surface with no U-value answers None, with why."""
    run = Path(run)
    scenario = json.loads((run / "in" / "scenario.json").read_text(encoding="utf-8"))
    thermal = json.loads((run / "in" / "model" / "thermal.json").read_text(encoding="utf-8"))
    inputs = scenario["inputs"]
    no_heater = named_zones(thermal["zones"], list(inputs.get("unheated", [])), "inputs.unheated")
    chosen = {z["ref"] for z in _chosen(thermal["zones"], list(inputs.get("rooms", [])))}
    every = [z for z in thermal["zones"] if z["ref"] in chosen or z["ref"] in no_heater]
    outside, ground = float(inputs["outside_c"]), float(inputs["ground_c"])
    kept = room_temperatures(thermal["zones"], inputs, no_heater)
    cold = unheated_temperatures(thermal["zones"], no_heater, inputs, kept)
    at = temperatures(thermal["zones"], inputs, cold, kept)

    named, room = question["at"]["element"], question["at"].get("room")
    found = [(zone, s) for zone in every for s in zone["surfaces"] if named in (s["ref"], s["globalId"])]
    if not found:
        raise SimError("question.at.element", f"'{named}' bounds no room this run counts")
    if room is not None:
        found = [(zone, s) for zone, s in found if room in (zone["ref"], zone["globalId"])]
        if not found:
            raise SimError("question.at.room", f"'{named}' does not bound the room '{room}' in this run")
    rooms = list(dict.fromkeys(zone["ref"] for zone, _ in found))
    if len(rooms) > 1:
        raise SimError("question.at.room", f"'{named}' bounds {len(rooms)} rooms this run counts: name one of {', '.join(rooms)}")
    zone, surface = found[0]
    own = at[zone["ref"]]
    base = {"ask": "1.0", "unit": "degC", "quantity": "temperature", "t": float(question.get("t", 0.0))}
    depth = question["at"].get("depthMm")
    thick = surface.get("thicknessM")
    if depth is not None and thick and depth > thick * 1000.0 + 0.5:
        raise SimError("question.at.depthMm", f"{surface['ref']} is {thick * 1000.0:.0f} mm thick")
    face = inside_surface_c(surface, own, outside, ground, at)
    side = f"{zone['ref']}'s side"
    if depth is None:
        where = f"{surface['ref']}, on {side}"
    else:
        where = f"{surface['ref']}, {depth:g} mm in from {side}" + (f", of {thick * 1000.0:.0f} mm" if thick else "")
    if face is None:
        return {**base, "value": None, "where": where, "method": "steady: inside - U x Rsi x (inside - other side)",
                "why": f"{surface['ref']} has no U-value: not computed, not guessed"}
    if depth is None:
        return {**base, "value": round(face, 2), "where": where,
                "method": f"steady: the surface on the room's side, inside - U x Rsi x (inside - other side), with {own:g} °C in the room"}
    if not thick:
        return {**base, "value": None, "where": where, "method": "steady; straight through the construction between its faces",
                "why": f"{surface['ref']} has no measured thickness, so the run does not hold its inside"}
    other = other_side_c(surface, own, outside, ground, at)
    u = surface["uWPerM2K"]
    far = face if u is None else other + u * (own - other) * _far_rse(surface)
    value = face + (far - face) * min(depth / (thick * 1000.0), 1.0)
    return {**base, "value": round(value, 2), "where": where,
            "method": f"steady; straight through the construction between its faces, {face:.2f} °C on the room's side "
                      f"and {far:.2f} °C on the far side"}
