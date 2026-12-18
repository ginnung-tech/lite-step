"""Lite-STEP surfaces in Blender: textures on materials, lying the way the compile says.

A Lite-STEP compile writes ``<ifc stem>.surfaces.json`` beside the IFC (the ``surfaces`` contract):
which picture each material shows, how large one repeat is, and the direction it lies in on each
element. This module applies it to a model Bonsai has loaded:

- a UV layer ``LiteStepSurface`` is baked on every textured element with the SAME mapping the
  native app's bundler uses (``lite_step.surfaces.mapping``), so the two look alike;
- each surfaced material becomes one Principled BSDF with the picture on that UV layer.

Nothing here guesses a direction from geometry, downloads anything, or touches Blender's settings.
An element that carries several surfaced materials on one product keeps its flat colour, and says so.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Callable, Optional

UV_LAYER = "LiteStepSurface"
MATERIAL_PREFIX = "LiteStep "
VERSIONS = ("1.0", "1.1")
RESOLUTIONS = ("1k", "2k", "4k")
TOP_KEYS = {"surfaces", "frame", "units", "textures", "materials", "elements"}
MATERIAL_KEYS = {"texture", "sizeMm", "grain", "repeat", "roughness", "metallic", "vary"}
ELEMENT_KEYS = {"lay", "origin", "u", "v", "path"}


class SurfacesError(ValueError):
    """The sidecar cannot be applied; the message names the file or the field."""


def _mapping():
    """``lite_step.surfaces.mapping``: the copy the extension was built with, else the checkout this
    file lives in (a development install)."""
    try:
        from . import surfaces_mapping as mapping    # written into the zip by tools/build.py
        return mapping
    except ImportError:
        pass
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    source = os.path.normpath(os.path.join(here, "..", "..", "lite_step", "surfaces", "mapping.py"))
    if not os.path.isfile(source):
        raise SurfacesError("the surfaces mapping is not in this extension (rebuild it with tools/build.py)")
    spec = importlib.util.spec_from_file_location("lite_step_surfaces_mapping", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sidecar_for(ifc_path: str) -> str:
    """``output.ifc`` -> ``output.surfaces.json``, beside it."""
    return os.path.splitext(ifc_path)[0] + ".surfaces.json"


def read_sidecar(path: str) -> dict:
    """The sidecar, checked for what this reader relies on: its version, frame and units, no key it
    does not know, and paths that stay beside it. (The full contract check is the compile's and the
    bundler's; Blender has no pydantic.)"""
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
    except (OSError, ValueError) as exc:
        raise SurfacesError(f"{os.path.basename(path)} cannot be read: {exc}") from exc
    if not isinstance(doc, dict) or set(doc) - TOP_KEYS:
        raise SurfacesError(f"{os.path.basename(path)}: unknown keys {sorted(set(doc) - TOP_KEYS)}")
    if doc.get("surfaces") not in VERSIONS:
        raise SurfacesError(f"{os.path.basename(path)}: surfaces must be one of {VERSIONS}, got {doc.get('surfaces')!r}")
    for key, want in (("frame", "z-up"), ("units", "mm")):
        if doc.get(key) != want:
            raise SurfacesError(f"{os.path.basename(path)}: {key} must be {want!r}, got {doc.get(key)!r}")
    for name, material in doc.get("materials", {}).items():
        if set(material) - MATERIAL_KEYS or material.get("texture") not in doc.get("textures", {}):
            raise SurfacesError(f"{os.path.basename(path)}: materials.{name} is not a surface material of this contract")
    for gid, by_material in doc.get("elements", {}).items():
        for name, lay in by_material.items():
            if set(lay) - ELEMENT_KEYS or name not in doc["materials"]:
                raise SurfacesError(f"{os.path.basename(path)}: elements.{gid}.{name} is not a lay of this contract")
    return doc


def _checked_file(by_resolution: dict, base: str) -> tuple[Optional[str], Optional[str]]:
    """``(absolute path, None)`` for the lowest listed resolution of one map, or ``(None, why)``."""
    resolution = next((r for r in RESOLUTIONS if r in by_resolution), None)
    if resolution is None:
        return None, "no file at a known resolution"
    rel = by_resolution[resolution].get("path", "")
    parts = rel.split("/")
    if not rel or rel.startswith("/") or "\\" in rel or ":" in rel or ".." in parts:
        return None, f"path {rel!r} leaves the sidecar's folder"
    absolute = os.path.join(base, *parts)
    if not os.path.isfile(absolute):
        return None, f"missing file {rel}"
    with open(absolute, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    if digest != by_resolution[resolution].get("sha256"):
        return None, f"{rel} does not match its sha256"
    return absolute, None


def texture_files(doc: dict, sidecar_path: str) -> tuple[dict, dict]:
    """``({slug: absolute path}, {slug: why refused})``: the colour map of each texture at the lowest
    listed resolution, refused when the file is missing, leaves the folder or does not hash."""
    base = os.path.dirname(os.path.abspath(sidecar_path))
    files, refused = {}, {}
    for slug, texture in doc.get("textures", {}).items():
        by_resolution = texture.get("files", {}).get("diff", {})
        if not by_resolution:
            refused[slug] = "no colour map at a known resolution"
            continue
        absolute, why = _checked_file(by_resolution, base)
        if absolute is None:
            refused[slug] = "no colour map at a known resolution" if why.startswith("no file") else why
            continue
        files[slug] = absolute
    return files, refused


#: The maps beside the colour map that this reader puts on the material.
EXTRA_MAPS = ("nor_gl", "arm")


def extra_map_files(doc: dict, sidecar_path: str) -> tuple[dict, list]:
    """``({slug: {kind: absolute path}}, [(slug, kind, why left out)])`` for the normal and ``arm``
    maps. A map that is missing or does not hash is left out by name; the colour map still applies."""
    base = os.path.dirname(os.path.abspath(sidecar_path))
    found: dict = {}
    left_out: list = []
    for slug, texture in doc.get("textures", {}).items():
        for kind in EXTRA_MAPS:
            by_resolution = texture.get("files", {}).get(kind)
            if not by_resolution:
                continue
            absolute, why = _checked_file(by_resolution, base)
            if absolute is None:
                left_out.append((slug, kind, why))
            else:
                found.setdefault(slug, {})[kind] = absolute
    return found, left_out


def lay_arguments(doc: dict, mapping: Any, global_id: str, material: str) -> dict:
    """The keyword arguments of ``mapping.uv`` for one element and material: the shared
    ``mapping.element_arguments``, so ``per_unit`` and ``vary`` match the native bundler's."""
    entry = doc["materials"][material]
    lay = doc.get("elements", {}).get(global_id, {}).get(material)
    return mapping.element_arguments(entry, lay, global_id, material)


DRAWN_REPEATS = ("plain", "per_unit", "row_offset", "stochastic")


def _tiles(tree, uv, grain):
    """Four lattice corners. Neighbours share the same hash on either side of a seam."""
    import math

    def vector(op, a, b=None):
        n = tree.nodes.new("ShaderNodeVectorMath")
        n.operation = op
        tree.links.new(a, n.inputs[0])
        if isinstance(b, tuple):
            n.inputs[1].default_value = b
        elif b is not None:
            tree.links.new(b, n.inputs[1])
        return n.outputs[0]

    base = vector("FLOOR", uv)
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    tree.links.new(vector("FRACTION", uv), split.inputs[0])
    weights = []
    for axis in "XY":
        ramp = tree.nodes.new("ShaderNodeMapRange")
        ramp.interpolation_type = "SMOOTHSTEP"
        ramp.inputs["From Min"].default_value = 0.25
        ramp.inputs["From Max"].default_value = 0.75
        tree.links.new(split.outputs[axis], ramp.inputs[0])
        weights.append(ramp.outputs[0])
    samples = []
    for x, y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        noise = tree.nodes.new("ShaderNodeTexWhiteNoise")
        noise.noise_dimensions = "3D"
        tree.links.new(vector("ADD", base, (x, y, 0)), noise.inputs["Vector"])
        offset = vector("MULTIPLY", noise.outputs["Color"], (grain != "v", grain != "u", 0))
        angle = None
        if grain == "none":
            # Use a separate hash component for rotation.
            rgb = tree.nodes.new("ShaderNodeSeparateXYZ")
            tree.links.new(noise.outputs["Color"], rgb.inputs[0])
            angle = rgb.outputs["Z"]
            for op, value in (("MULTIPLY", 4), ("FLOOR", 0), ("MULTIPLY", math.pi / 2)):
                m = tree.nodes.new("ShaderNodeMath")
                m.operation = op
                tree.links.new(angle, m.inputs[0])
                m.inputs[1].default_value = value
                angle = m.outputs[0]
        samples.append((vector("ADD", _rotate(tree, uv, angle), offset), angle))
    return samples, weights


def _rotate(tree, source, angle, normal=False):
    if angle is None:
        return source
    n = tree.nodes.new("ShaderNodeVectorRotate")
    n.rotation_type = "Z_AXIS"
    n.invert = normal
    if normal:
        n.inputs["Center"].default_value = (0.5, 0.5, 0.5)
    tree.links.new(source, n.inputs["Vector"])
    tree.links.new(angle, n.inputs["Angle"])
    return n.outputs[0]


def _sample(tree, image, layout, normal=False):
    samples, weights = layout
    colors = []
    for uv, angle in samples:
        n = tree.nodes.new("ShaderNodeTexImage")
        n.image = image
        n.extension = "REPEAT"
        tree.links.new(uv, n.inputs["Vector"])
        color = n.outputs["Color"]
        colors.append(_rotate(tree, color, angle, True) if normal else color)
    for weight in weights:
        row = []
        for i in range(0, len(colors), 2):
            mix = tree.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            tree.links.new(weight, mix.inputs["Factor"])
            tree.links.new(colors[i], mix.inputs["A"])
            tree.links.new(colors[i + 1], mix.inputs["B"])
            row.append(mix.outputs["Result"])
        colors = row
    return colors[0]


# ------------------------------------------------------------------ inside Blender

def _surface_material(bpy: Any, name: str, entry: dict, image_path: str, extra: Optional[dict] = None):
    """One Principled BSDF per surfaced material, with its picture on the baked UV layer, and the
    normal map and the ``arm`` map (roughness in G, metalness in B) when the texture has them. Without
    an ``arm`` map the material's own ``roughness`` and ``metallic`` apply."""
    material = bpy.data.materials.get(MATERIAL_PREFIX + name) or bpy.data.materials.new(MATERIAL_PREFIX + name)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    output.location = (400, 0)
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    bsdf.inputs["Roughness"].default_value = float(entry["roughness"])
    bsdf.inputs["Metallic"].default_value = float(entry["metallic"])
    uv_map = tree.nodes.new("ShaderNodeUVMap")
    uv_map.location = (-900, 0)
    uv_map.uv_map = UV_LAYER
    uv = _row_offset(tree, uv_map, entry["repeat"])
    coords = uv.outputs["UV"]
    layout = (_tiles(tree, coords, entry.get("grain", "none"))
              if entry["repeat"]["kind"] == "stochastic" else ([(coords, None)], []))
    picture = bpy.data.images.load(image_path, check_existing=True)
    tree.links.new(_sample(tree, picture, layout), bsdf.inputs["Base Color"])
    tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    extra = extra or {}
    if "nor_gl" in extra:
        image = bpy.data.images.load(extra["nor_gl"], check_existing=True)
        image.colorspace_settings.name = "Non-Color"
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.location = (-50, -300)
        normal.uv_map = UV_LAYER
        tree.links.new(_sample(tree, image, layout, True), normal.inputs["Color"])
        tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
    if "arm" in extra:
        image = bpy.data.images.load(extra["arm"], check_existing=True)
        image.colorspace_settings.name = "Non-Color"
        split = tree.nodes.new("ShaderNodeSeparateColor")
        split.location = (-50, 300)
        tree.links.new(_sample(tree, image, layout), split.inputs["Color"])
        tree.links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
        tree.links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
    return material


class _Socket:
    """A node and the name of its UV output, as the image nodes are fed."""

    def __init__(self, node: Any, socket: str):
        self.outputs = {"UV": node.outputs[socket]}


def _row_offset(tree: Any, uv_map: Any, repeat: dict) -> Any:
    """``row_offset``: ``U' = U + (num / den) * floor(V)`` before every image reads it (the
    contract's formula; the native engine draws the same). Any other kind: the UVs as baked."""
    if repeat.get("kind") != "row_offset":
        return uv_map
    num, den = repeat["fraction"]
    split = tree.nodes.new("ShaderNodeSeparateXYZ")
    split.location = (-750, 0)
    tree.links.new(uv_map.outputs["UV"], split.inputs["Vector"])
    row = tree.nodes.new("ShaderNodeMath")
    row.operation = "FLOOR"
    row.location = (-600, -100)
    tree.links.new(split.outputs["Y"], row.inputs[0])
    shift = tree.nodes.new("ShaderNodeMath")
    shift.operation = "MULTIPLY_ADD"
    shift.location = (-450, -100)
    tree.links.new(row.outputs["Value"], shift.inputs[0])
    shift.inputs[1].default_value = num / den
    tree.links.new(split.outputs["X"], shift.inputs[2])
    join = tree.nodes.new("ShaderNodeCombineXYZ")
    join.location = (-350, 0)
    tree.links.new(shift.outputs["Value"], join.inputs["X"])
    tree.links.new(split.outputs["Y"], join.inputs["Y"])
    return _Socket(join, "Vector")


def _bake(obj: Any, mapping: Any, kw: dict) -> int:
    """Bake the UV layer on ``obj``: every face corner through the shared mapping, in world
    millimetres (Blender's world is the IFC's frame, metres). Returns the number of corners."""
    mesh = obj.data
    layer = mesh.uv_layers.get(UV_LAYER) or mesh.uv_layers.new(name=UV_LAYER)
    world = obj.matrix_world
    turn = world.to_3x3()
    corners = 0
    for polygon in mesh.polygons:
        normal = (turn @ polygon.normal).normalized()
        n = (normal.x, normal.y, normal.z)
        for loop_index in polygon.loop_indices:
            point = world @ mesh.vertices[mesh.loops[loop_index].vertex_index].co
            layer.data[loop_index].uv = mapping.uv((point.x * 1000.0, point.y * 1000.0, point.z * 1000.0), n, **kw)
            corners += 1
    mesh.uv_layers.active = layer
    return corners


def _surfaced_materials(entity: Any, doc: dict) -> list[str]:
    import ifcopenshell.util.element as element_util

    names = []
    for material in element_util.get_materials(entity):
        name = getattr(material, "Name", None)
        if isinstance(name, str) and name in doc["materials"] and name not in names:
            names.append(name)
    for name in doc.get("elements", {}).get(entity.GlobalId, {}):
        if name not in names:
            names.append(name)
    return names


def apply(sidecar_path: str, log: Callable[[str], None] = print) -> dict:
    """Apply the sidecar to the IFC model Bonsai has loaded in this Blender.

    Returns ``{"textured": n, "flat": [{globalId, reason}], "refused": {slug: why}, "materials": [names]}``.
    Safe to run again: it rebuilds the UV layer and the materials it made, and nothing else.
    """
    import bpy
    import bonsai.tool as tool

    doc = read_sidecar(sidecar_path)
    mapping = _mapping()
    files, refused = texture_files(doc, sidecar_path)
    for slug, why in refused.items():
        log(f"Lite-STEP surfaces: texture {slug!r} refused: {why}; its materials stay flat")
    extras, left_out = extra_map_files(doc, sidecar_path)
    for slug, kind, why in left_out:
        log(f"Lite-STEP surfaces: texture {slug!r}: {kind} map left out: {why}")
    made: dict[str, Any] = {}
    textured, flat = 0, []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        entity = tool.Ifc.get_entity(obj)
        if entity is None or not hasattr(entity, "GlobalId"):
            continue
        names = _surfaced_materials(entity, doc)
        if not names:
            continue
        if len(names) > 1:
            flat.append({"globalId": entity.GlobalId, "reason": f"several surfaced materials on one product: {names}"})
            continue
        name = names[0]
        slug = doc["materials"][name]["texture"]
        kind = doc["materials"][name]["repeat"]["kind"]
        if kind not in DRAWN_REPEATS and name not in made:
            log(f"Lite-STEP surfaces: material {name!r}: repeat {kind!r} is drawn as plain tiling in Blender")
        if slug in refused:
            flat.append({"globalId": entity.GlobalId, "reason": f"texture {slug!r} refused: {refused[slug]}"})
            continue
        if obj.data.users > 1:
            # UVs are baked in world coordinates, so two placements cannot share one mesh.
            obj.data = obj.data.copy()
        _bake(obj, mapping, lay_arguments(doc, mapping, entity.GlobalId, name))
        if name not in made:
            made[name] = _surface_material(bpy, name, doc["materials"][name], files[slug], extras.get(slug))
        slots = obj.data.materials
        if len(slots) == 0:
            slots.append(made[name])
        for index in range(len(slots)):
            current = slots[index]
            if current is None or current.diffuse_color[3] >= 1.0:     # glass keeps its own material
                slots[index] = made[name]
        textured += 1
    for item in flat:
        log(f"Lite-STEP surfaces: {item['globalId']} stays flat: {item['reason']}")
    log(f"Lite-STEP surfaces: {textured} element(s) textured, {len(flat)} left flat, {len(made)} material(s)")
    return {"textured": textured, "flat": flat, "refused": refused, "materials": sorted(made)}


#: Scene properties that hold which surfaces file was applied to which IFC. A push writes the IFC
#: beside the presentation shell (``output.ifc`` arrives as ``model.ifc``) while the sidecar it names
#: stays in the compile's folder, so the loaded IFC's own name does not lead to it.
APPLIED_IFC = "litestep_surfaces_ifc"
APPLIED_SIDECAR = "litestep_surfaces_path"


def _same_file(a: str, b: str) -> bool:
    return os.path.normcase(os.path.normpath(os.path.abspath(a))) == os.path.normcase(os.path.normpath(os.path.abspath(b)))


def remember(scene: Any, ifc_path: str, sidecar_path: str) -> None:
    """Record on the scene that ``sidecar_path`` belongs to the IFC at ``ifc_path``."""
    scene[APPLIED_IFC] = os.path.abspath(ifc_path)
    scene[APPLIED_SIDECAR] = os.path.abspath(sidecar_path)


def current_sidecar(scene: Any, ifc_path: Optional[str]) -> Optional[str]:
    """The surfaces file of the IFC that is loaded: the one recorded for it by the last push or
    apply, else ``<ifc stem>.surfaces.json`` beside it. ``None`` when there is none on disk."""
    if not ifc_path:
        return None
    try:
        recorded_ifc, recorded = scene.get(APPLIED_IFC), scene.get(APPLIED_SIDECAR)
    except AttributeError:
        recorded_ifc = recorded = None
    if isinstance(recorded_ifc, str) and isinstance(recorded, str) and _same_file(recorded_ifc, ifc_path)             and os.path.isfile(recorded):
        return recorded
    beside = sidecar_for(ifc_path)
    return beside if os.path.isfile(beside) else None


def loaded_ifc_path() -> Optional[str]:
    """The IFC file Bonsai has open, or ``None``."""
    import bpy

    props = getattr(bpy.context.scene, "BIMProjectProperties", None)
    path = getattr(props, "ifc_file", "") if props is not None else ""
    return bpy.path.abspath(path) if path else None
