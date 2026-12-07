"""The ``materials`` export (sim-solver 1.12): what every piece of geometry is made of, as IFC states it.

One item per piece of geometry, under the same ``ref`` and ``globalId`` the ``voxels`` export gives its
``elements``, so a solver joins the two by ``globalId``. Each material carries the numbers a solver of
heat and fire reads: density, conductivity, heat capacity, emissivity and how it burns. Every number is
the IFC's own; nothing is derived or filled in here. A number the IFC does not state is ``None``, and a
solver that needs it says so by element.

Where the numbers come from (lite-step's material library, ``lite_step/materials/dk.py``, writes them):

    Pset_MaterialCommon.MassDensity                 densityKgPerM3
    Pset_MaterialThermal.ThermalConductivity        conductivityWPerMK
    Pset_MaterialThermal.SpecificHeatCapacity       specificHeatJPerKgK
    Pset_MaterialOptical.ThermalIrEmissivityFront   emissivity
    DK_Burning.FuelFormula, EffectiveHeatOfCombustion, CharYield, SootYield, COYield   burning
"""
from __future__ import annotations

from typing import Any, Optional

#: The record's own version.
VERSION = "1.0"


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _burning(psets: dict) -> Optional[dict]:
    """How a material burns, or None unless formula, heat of combustion and both yields are stated."""
    said = psets.get("DK_Burning", {})
    formula = said.get("FuelFormula")
    heat = _number(said.get("EffectiveHeatOfCombustion"))
    soot = _number(said.get("SootYield"))
    co = _number(said.get("COYield"))
    if not isinstance(formula, str) or not formula.strip() or heat is None or soot is None or co is None:
        return None
    return {"fuelFormula": formula.strip(), "heatOfCombustionJPerKg": heat,
            "charYield": _number(said.get("CharYield")), "sootYield": soot, "coYield": co}


def facts(material: Any, element: Any, thickness_m: Optional[float] = None) -> dict:
    """One IfcMaterial as the export writes it."""
    psets = element.get_psets(material)
    return {"name": str(material.Name or ""),
            "thicknessM": None if thickness_m is None else round(float(thickness_m), 6),
            "densityKgPerM3": _number(psets.get("Pset_MaterialCommon", {}).get("MassDensity")),
            "conductivityWPerMK": _number(psets.get("Pset_MaterialThermal", {}).get("ThermalConductivity")),
            "specificHeatJPerKgK": _number(psets.get("Pset_MaterialThermal", {}).get("SpecificHeatCapacity")),
            "emissivity": _number(psets.get("Pset_MaterialOptical", {}).get("ThermalIrEmissivityFront")),
            "burning": _burning(psets),
            # Every property set as IFC states it, for a need that names some (``psets``); never written whole.
            "_psets": {name: {k: v for k, v in props.items() if k != "id" and isinstance(v, (bool, int, float, str))}
                       for name, props in psets.items()}}


def of_product(ifc: Any, element: Any, product: Any, scale: float) -> list[dict]:
    """What a product is made of: its own material, else the material of what it is a part of.
    A layer set lists its layers inside out with their thickness; anything else each material once."""
    material = element.get_material(product)
    if material is None:
        whole = element.get_aggregate(product)
        material = element.get_material(whole) if whole is not None else None
    if material is None:
        return []
    if material.is_a("IfcMaterialLayerSetUsage") or material.is_a("IfcMaterialLayerSet"):
        layer_set = material.ForLayerSet if material.is_a("IfcMaterialLayerSetUsage") else material
        return [facts(layer.Material, element, float(layer.LayerThickness or 0.0) * scale)
                for layer in layer_set.MaterialLayers or [] if layer.Material is not None]
    found = [material] if material.is_a("IfcMaterial") else [m for m in ifc.traverse(material) if m.is_a("IfcMaterial")]
    seen: set[int] = set()
    out = []
    for one in found:
        if one.id() not in seen:
            seen.add(one.id())
            out.append(facts(one, element))
    return out


def _written(material: dict, psets: Optional[list[str]]) -> dict:
    out = {k: v for k, v in material.items() if k != "_psets"}
    if psets is not None:
        held = material.get("_psets", {})
        out["psets"] = {name: held[name] for name in psets if name in held}
    return out


def export(model: Any, psets: Optional[list[str]] = None) -> dict:
    """``materials.json`` for a read model (``tools.sim.model.Model``): one item per solid piece of geometry,
    in the order the ``voxels`` export numbers its owners. ``psets`` (the need's) adds those property sets,
    as IFC states them, to every material that has them."""
    items = []
    for pid, (cls, _verts, faces) in model.meshes.items():
        if pid in model.not_solid or not len(faces):
            continue
        ref, global_id = model.named.get(pid, (str(pid), ""))
        items.append({"ref": ref, "globalId": global_id, "ifcClass": cls,
                      "materials": [_written(m, psets) for m in model.materials.get(pid, [])]})
    return {"materials": VERSION, "items": items}
