"""``openfoam.air``: heat and air moving together, as heating, cooling and ventilation studies solve them.

OpenFOAM's ``chtMultiRegionFoam`` (transient conjugate heat transfer), run from a pinned Docker image, on the
model's own voxels:

- the voxel grid, padded with air (``margin_m`` on every side, ``above_m`` above), is one block of cubes;
  a solid is every cell inside the surfaces (what neither the outside air nor a room's air reaches), owned
  by the nearest owned surface cell (as ``fds.fire``);
- every material is one solid region: heat conducted in three dimensions through it and across every
  contact with another region, with the material's density, conductivity and heat capacity;
- all the air is one fluid region: a perfect gas with gravity and buoyancy, k-omega SST turbulence, and
  radiation between the surfaces (fvDOM, the air transparent, each surface's emissivity its material's);
- the ``hot`` elements are not solved: every face they show is held at ``hot_c``; an element of no complete
  material is not solved either, and passes no heat;
- the ground under the model is a wall that passes no heat; the domain's sides and top are open;

Every property of matter is the model's (``materials.json``); the air's are this adapter's, and the record
says so. The result is the air's temperature and velocity on the grid, and every solved element's
temperature as a ``cloud``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage

IMAGE = "opencfd/openfoam-default:2406"
OPENFOAM = "OpenFOAM v2406 (ESI-OpenCFD), Docker image " + IMAGE
#: The air: a perfect gas (the adapter's, not the model's).
AIR = {"molWeight": 28.96, "Cp": 1005.0, "mu": 1.8e-5, "Pr": 0.7}
P0 = 1.0e5
#: About this far apart (m) the points of an element's cloud lie; within this of a hot element, every face cell.
POINT_STEP_M = 0.3
#: A room's air is the air the room's box holds most of.
ROOM_AIR_SHARE = 0.05
TOLERANCE_T = 2.0
#: Turbulence at rest (k-omega SST): small, so the flow starts still.
K0, OMEGA0 = 1.0e-5, 0.1
#: Convection between an element and the air, W/m2K: EN ISO 6946 h_c for horizontal heat flow.
H_WALL = 2.5


class Refused(Exception):
    def __init__(self, at: str, reason: str):
        super().__init__(f"{at}: {reason}")
        self.at, self.reason = at, reason


# ---------------------------------------------------------------------------------- small readers

def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _npy(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=False)


def _npy_bytes(array: np.ndarray, descr: str) -> bytes:
    a = np.ascontiguousarray(np.asarray(array).astype(descr))
    header = "{'descr': '%s', 'fortran_order': False, 'shape': %s, }" % (descr, repr(tuple(a.shape)))
    pad = 64 - (10 + len(header) + 1) % 64
    header = header + " " * pad + "\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode("latin1") + a.tobytes()


def _write_json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")


def _g(x: float) -> str:
    return f"{x:.6g}"


def complete(material: dict) -> bool:
    return all(material.get(k) is not None for k in ("densityKgPerM3", "conductivityWPerMK", "specificHeatJPerKgK", "emissivity"))


# ---------------------------------------------------------------------------------- the solid

def solids(surface: np.ndarray, owners: np.ndarray, room_boxes: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """The solid cells and their owners. Air is what reaches the grid's edge or fills a room's box; the rest
    is solid, each cell owned by the nearest owned surface cell."""
    labels, _n = ndimage.label(surface == 0)
    air_labels = set(np.unique(np.concatenate([labels[0].ravel(), labels[-1].ravel(), labels[:, 0].ravel(),
                                               labels[:, -1].ravel(), labels[:, :, -1].ravel()])).tolist())
    for lo, hi in room_boxes:
        inside = labels[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        found, counts = np.unique(inside[inside > 0], return_counts=True)
        air_labels |= {lab for lab, c in zip(found.tolist(), counts.tolist()) if c >= ROOM_AIR_SHARE * inside.size}
    air_labels.discard(0)
    solid = ~np.isin(labels, list(air_labels))
    _d, idx = ndimage.distance_transform_edt(owners <= 0, return_indices=True)
    whose = np.where(solid, owners[idx[0], idx[1], idx[2]], 0).astype(np.int64)
    return solid, whose


def one_material(mats: list[dict]) -> Optional[dict]:
    """An element's matter as one solid: its one material, or its layers taken together (density by
    thickness, heat capacity by mass, conductivity in series through the layers, emissivity of the first).
    None when any material says too little."""
    if not mats or not all(complete(m) for m in mats):
        return None
    if len(mats) == 1:
        m = mats[0]
        return {"name": m["name"], "rho": m["densityKgPerM3"], "k": m["conductivityWPerMK"], "cp": m["specificHeatJPerKgK"],
                "eps": m["emissivity"]}
    if not all(m.get("thicknessM") for m in mats):
        return None
    t = np.array([m["thicknessM"] for m in mats], dtype=np.float64)
    rho = np.array([m["densityKgPerM3"] for m in mats], dtype=np.float64)
    mass = t * rho
    return {"name": " + ".join(m["name"] for m in mats), "rho": float(mass.sum() / t.sum()),
            "k": float(t.sum() / sum(ti / m["conductivityWPerMK"] for ti, m in zip(t, mats))),
            "cp": float(sum(mi * m["specificHeatJPerKgK"] for mi, m in zip(mass, mats)) / mass.sum()),
            "eps": mats[0]["emissivity"]}


def cloud_cells(mask: np.ndarray, others: np.ndarray, step: int, near: np.ndarray | None = None) -> np.ndarray:
    """An element's cells to show: those facing air or another element, one per ``step``-cell bin, every
    one inside ``near`` (where the heat is steep), and the one deepest inside it. Returns cell indices (n, 3)."""
    inner = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=1)
    face = mask & ~(inner & ~others)
    face = mask & ~inner if face.sum() == 0 else face
    cells = np.argwhere(face)
    bins = cells // max(1, step)
    _u, first = np.unique(bins, axis=0, return_index=True)
    picked = cells[np.sort(first)]
    if near is not None:
        close = cells[near[tuple(cells.T)]]
        if len(close):
            picked = np.unique(np.vstack([picked, close]), axis=0)
    depth = ndimage.distance_transform_edt(mask)
    deepest = np.array(np.unravel_index(int(np.argmax(depth)), mask.shape))
    if not (picked == deepest).all(axis=1).any():
        picked = np.vstack([picked, deepest[None, :]])
    return picked


def plan_axes(points: np.ndarray) -> np.ndarray:
    """Axes for an element's box: its longest direction in plan, across it in plan, and up."""
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    if len(xy) < 3 or np.allclose(xy, 0):
        return np.eye(3)
    w, v = np.linalg.eigh(xy.T @ xy)
    along = np.array([*v[:, int(np.argmax(w))], 0.0])
    along /= np.linalg.norm(along)
    up = np.array([0.0, 0.0, 1.0])
    return np.array([along, np.cross(up, along), up])


def box_record(points: np.ndarray, axes: np.ndarray, grow: float) -> dict:
    local = points @ axes.T
    lo, hi = local.min(axis=0) - grow, local.max(axis=0) + grow
    return {"origin": [round(float(v), 6) for v in lo @ axes], "axes": [[round(float(c), 9) for c in a] for a in axes],
            "sizeM": [round(float(v), 6) for v in np.maximum(hi - lo, 0.01)]}


def raw_in(box: dict, points: np.ndarray) -> np.ndarray:
    axes, origin, size = np.array(box["axes"]), np.array(box["origin"]), np.array(box["sizeM"])
    local = (points - origin) @ axes.T / size
    return np.round(np.clip(local, 0.0, 1.0) * 65535.0).astype("<u2")


# ---------------------------------------------------------------------------------- the OpenFOAM case

def _foam(cls: str, obj: str, body: str, location: str = "") -> str:
    loc = f'    location    "{location}";\n' if location else ""
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {cls};\n{loc}    object      {obj};\n}}\n\n{body}\n")


def _field(cls: str, obj: str, dims: str, internal: str, patches: list[tuple[str, str]]) -> str:
    """A field file; ``patches`` in order of precedence, lowest first (OpenFOAM takes an exact name before a
    pattern, and of the patterns the last that matches)."""
    bf = "".join(f'    {name}\n    {{\n{body}    }}\n' for name, body in patches)
    return _foam(cls, obj, f"dimensions      {dims};\n\ninternalField   {internal};\n\nboundaryField\n{{\n{bf}}}")


def _bc(**kv: str) -> str:
    return "".join(f"        {k:<15} {v};\n" for k, v in kv.items())


def cell_zones(zone_of_cell: np.ndarray, names: list[str]) -> str:
    """``constant/polyMesh/cellZones``: zone ``n`` is ``names[n]``; ``zone_of_cell`` in OpenFOAM's cell order."""
    out = [f"{len(names)}\n("]
    for n, name in enumerate(names):
        cells = np.flatnonzero(zone_of_cell == n)
        listed = "\n".join(" ".join(str(c) for c in cells[i:i + 16]) for i in range(0, len(cells), 16))
        out.append(f"{name}\n{{\n    type cellZone;\ncellLabels      List<label>\n{len(cells)}\n(\n{listed}\n)\n;\n}}")
    out.append(")")
    return _foam("regIOobject", "cellZones", "\n".join(out), "constant/polyMesh")


def h_natural(dt: float) -> float:
    """Turbulent natural convection from a hot surface to air, W/m2K: Nu = 0.1 Ra^(1/3) gives 1.31 dT^(1/3)."""
    return 1.31 * abs(dt) ** (1 / 3)


def wall_alphat(h: float, cell: float) -> float:
    """The alphat that makes the wall's heat flow h (W/m2K) across the half cell to the first air cell centre.

    The real boundary layer is millimetres thick; across a 5 cm half cell the air alone conducts
    0.5 W/m2K, so without this the elements barely give their heat to the air."""
    return max(0.0, h * cell / 2 / AIR["Cp"] - AIR["mu"] / AIR["Pr"])


def faces_between(zone: np.ndarray, a: int, b: int) -> int:
    """How many cell faces have zone a on one side and zone b on the other."""
    n = 0
    for ax in range(zone.ndim):
        lo, hi = np.moveaxis(zone, ax, 0)[:-1], np.moveaxis(zone, ax, 0)[1:]
        n += int(np.sum((lo == a) & (hi == b)) + np.sum((lo == b) & (hi == a)))
    return n


def write_case(case: Path, *, shape: tuple[int, int, int], origin: np.ndarray, cell: float, zone_of_cell: np.ndarray,
               zone_names: list[str], solids_props: dict[str, dict], hot_k: float, start_k: float, ambient_k: float,
               duration: float, frame_s: float, processes: int) -> None:
    """The whole case: mesh, zones, regions, fields, schemes, the run script."""
    nx, ny, nz = shape
    x0, y0, z0 = (float(v) for v in origin)
    x1, y1, z1 = x0 + nx * cell, y0 + ny * cell, z0 + nz * cell
    for sub in ("system", "constant/polyMesh", "0"):
        (case / sub).mkdir(parents=True, exist_ok=True)

    def put(rel: str, text: str) -> None:
        p = case / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")

    put("system/blockMeshDict", _foam("dictionary", "blockMeshDict", f"""scale 1;
vertices
(
    ({_g(x0)} {_g(y0)} {_g(z0)}) ({_g(x1)} {_g(y0)} {_g(z0)}) ({_g(x1)} {_g(y1)} {_g(z0)}) ({_g(x0)} {_g(y1)} {_g(z0)})
    ({_g(x0)} {_g(y0)} {_g(z1)}) ({_g(x1)} {_g(y0)} {_g(z1)}) ({_g(x1)} {_g(y1)} {_g(z1)}) ({_g(x0)} {_g(y1)} {_g(z1)})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
boundary
(
    ground {{ type wall; faces ( (0 3 2 1) ); }}
    open {{ type patch; faces ( (4 5 6 7) (0 4 7 3) (1 2 6 5) (0 1 5 4) (3 7 6 2) ); }}
);"""))
    put("cellZones.pending", cell_zones(zone_of_cell, zone_names))
    solved = [n for n in zone_names if n not in ("hot", "inert")]
    solid_regions = [n for n in solved if n != "air"]
    put("constant/regionProperties", _foam("dictionary", "regionProperties",
                                           f"regions\n(\n    fluid (air)\n    solid ({' '.join(solid_regions)})\n);"))
    put("constant/g", _foam("uniformDimensionedVectorField", "g", "dimensions [0 1 -2 0 0 0 0];\nvalue (0 0 -9.81);"))
    end = _g(duration)
    put("system/controlDict", _foam("dictionary", "controlDict", f"""application     chtMultiRegionFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end};
deltaT          0.01;
writeControl    adjustableRunTime;
writeInterval   {_g(frame_s)};
purgeWrite      0;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;
adjustTimeStep  yes;
maxCo           4;
maxDi           50;
maxDeltaT       {_g(min(1.0, frame_s))};
functions
{{
}}"""))
    put("system/fvSchemes", _foam("dictionary", "fvSchemes", "ddtSchemes {}\ngradSchemes {}\ndivSchemes {}\nlaplacianSchemes {}\ninterpolationSchemes {}\nsnGradSchemes {}"))
    put("system/fvSolution", _foam("dictionary", "fvSolution", "PIMPLE\n{\n    nOuterCorrectors 2;\n}"))
    put("system/decomposeParDict", _foam("dictionary", "decomposeParDict", f"numberOfSubdomains {processes};\nmethod scotch;"))

    # --- the air
    put("constant/air/thermophysicalProperties", _foam("dictionary", "thermophysicalProperties", f"""thermoType
{{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleEnthalpy;
}}
mixture
{{
    specie {{ molWeight {_g(AIR['molWeight'])}; }}
    thermodynamics {{ Cp {_g(AIR['Cp'])}; Hf 0; }}
    transport {{ mu {_g(AIR['mu'])}; Pr {_g(AIR['Pr'])}; }}
}}"""))
    put("constant/air/turbulenceProperties", _foam("dictionary", "turbulenceProperties",
                                                   "simulationType RAS;\nRAS\n{\n    RASModel kOmegaSST;\n    turbulence on;\n    printCoeffs off;\n}"))
    put("constant/air/radiationProperties", _foam("dictionary", "radiationProperties", """radiation       on;
radiationModel  fvDOM;
fvDOMCoeffs
{
    nPhi        3;
    nTheta      4;
    tolerance   1e-3;
    maxIter     5;
}
solverFreq 10;
absorptionEmissionModel constantAbsorptionEmission;
constantAbsorptionEmissionCoeffs
{
    absorptivity    absorptivity    [0 -1 0 0 0 0 0] 0.001;
    emissivity      emissivity      [0 -1 0 0 0 0 0] 0.001;
    E               E               [1 -1 -3 0 0 0 0] 0;
}
scatterModel    none;
sootModel       none;"""))
    rad = ['"open"\n{\n    type lookup;\n    emissivity 1;\n    absorptivity 1;\n    transmissivity 0;\n}',
           '"ground"\n{\n    type lookup;\n    emissivity 0.9;\n    absorptivity 0.9;\n    transmissivity 0;\n}']
    for name in solid_regions + ["hot", "inert"]:
        eps = solids_props[name]["eps"] if name in solids_props else 0.9
        rad.append(f"air_to_{name}\n{{\n    type lookup;\n    emissivity {_g(eps)};\n    absorptivity {_g(eps)};\n    transmissivity 0;\n}}")
    put("constant/air/boundaryRadiationProperties", _foam("dictionary", "boundaryRadiationProperties", "\n".join(rad)))
    put("system/air/fvSchemes", _foam("dictionary", "fvSchemes", """ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      Gauss linearUpwind grad(U);
    div(phi,K)      Gauss upwind;
    div(phi,h)      Gauss upwind;
    div(phi,k)      Gauss upwind;
    div(phi,omega)  Gauss upwind;
    div(Ji,Ii_h)    Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }"""))
    put("system/air/fvSolution", _foam("dictionary", "fvSolution", """solvers
{
    "rho.*" { solver PCG; preconditioner DIC; tolerance 0; relTol 0; }
    p_rgh { solver GAMG; smoother DIC; tolerance 1e-6; relTol 0.05; }
    p_rghFinal { $p_rgh; relTol 0; }
    "(U|h|k|omega)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-6; relTol 0.1; }
    "(U|h|k|omega)Final" { $U; relTol 0; }
    Ii { solver GAMG; smoother symGaussSeidel; tolerance 1e-4; relTol 0.1; maxIter 5; }
}
PIMPLE
{
    momentumPredictor yes;
    nCorrectors     2;
    nNonOrthogonalCorrectors 0;
}
relaxationFactors { equations { ".*" 1; } }"""))

    # --- the solids
    for name in solid_regions:
        p = solids_props[name]
        put(f"constant/{name}/thermophysicalProperties", _foam("dictionary", "thermophysicalProperties", f"""thermoType
{{
    type            heSolidThermo;
    mixture         pureMixture;
    transport       constIso;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}
mixture
{{
    specie {{ molWeight 50; }}
    transport {{ kappa {_g(p['k'])}; }}
    thermodynamics {{ Hf 0; Cp {_g(p['cp'])}; }}
    equationOfState {{ rho {_g(p['rho'])}; }}
}}"""))
        put(f"constant/{name}/radiationProperties", _foam("dictionary", "radiationProperties",
                                                          "radiation off;\nradiationModel none;"))
        put(f"system/{name}/fvSchemes", _foam("dictionary", "fvSchemes", """ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default none; laplacian(alpha,h) Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }"""))
        put(f"system/{name}/fvSolution", _foam("dictionary", "fvSolution", """solvers { "h.*" { solver PCG; preconditioner DIC; tolerance 1e-6; relTol 0; } }
PIMPLE { nNonOrthogonalCorrectors 0; }
relaxationFactors { equations { h 1; } }"""))

    # --- the fields at the start
    tk, hk, ak = _g(start_k), _g(hot_k), _g(ambient_k)
    coupled_air = _bc(type="compressible::turbulentTemperatureRadCoupledMixed", Tnbr="T", kappaMethod="fluidThermo",
                      qrNbr="none", qr="qr", kappa="none", thermalInertia="true", value=f"uniform {tk}")
    fixed_hot = _bc(type="fixedValue", value=f"uniform {hk}")
    no_heat = _bc(type="zeroGradient")
    wall = '"(ground|air_to_.*)"'
    air = "0.pending/air"
    put(f"{air}/T", _field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"uniform {tk}", [
        ("open", _bc(type="inletOutlet", inletValue=f"uniform {ak}", value=f"uniform {ak}")),
        ("ground", no_heat), ('"air_to_.*"', coupled_air), ("air_to_hot", fixed_hot), ("air_to_inert", no_heat)]))
    put(f"{air}/U", _field("volVectorField", "U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", [
        ("open", _bc(type="pressureInletOutletVelocity", value="uniform (0 0 0)")), (wall, _bc(type="noSlip"))]))
    put(f"{air}/p", _field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", f"uniform {_g(P0)}", [
        ('".*"', _bc(type="calculated", value=f"uniform {_g(P0)}"))]))
    put(f"{air}/p_rgh", _field("volScalarField", "p_rgh", "[1 -1 -2 0 0 0 0]", f"uniform {_g(P0)}", [
        ("open", _bc(type="totalPressure", p0=f"uniform {_g(P0)}")), (wall, _bc(type="fixedFluxPressure", value=f"uniform {_g(P0)}"))]))
    put(f"{air}/k", _field("volScalarField", "k", "[0 2 -2 0 0 0 0]", f"uniform {_g(K0)}", [
        ("open", _bc(type="inletOutlet", inletValue=f"uniform {_g(K0)}", value=f"uniform {_g(K0)}")),
        (wall, _bc(type="kqRWallFunction", value=f"uniform {_g(K0)}"))]))
    put(f"{air}/omega", _field("volScalarField", "omega", "[0 0 -1 0 0 0 0]", f"uniform {_g(OMEGA0)}", [
        ("open", _bc(type="inletOutlet", inletValue=f"uniform {_g(OMEGA0)}", value=f"uniform {_g(OMEGA0)}")),
        (wall, _bc(type="omegaWallFunction", value=f"uniform {_g(OMEGA0)}"))]))
    put(f"{air}/nut", _field("volScalarField", "nut", "[0 2 -1 0 0 0 0]", "uniform 0", [
        ("open", _bc(type="calculated", value="uniform 0")), (wall, _bc(type="nutkWallFunction", value="uniform 0"))]))
    put(f"{air}/alphat", _field("volScalarField", "alphat", "[1 -1 -1 0 0 0 0]", "uniform 0", [
        ("open", _bc(type="calculated", value="uniform 0")),
        (wall, _bc(type="compressible::alphatWallFunction", Prt="0.85", value="uniform 0")),
        ('"air_to_.*"', _bc(type="fixedValue", value=f"uniform {_g(wall_alphat(H_WALL, cell))}")),
        ("air_to_hot", _bc(type="fixedValue", value=f"uniform {_g(wall_alphat(h_natural(hot_k - ambient_k), cell))}"))]))
    for name in ("G", "qr"):
        put(f"{air}/{name}", _field("volScalarField", name, "[1 0 -3 0 0 0 0]", "uniform 0", [
            ('".*"', _bc(type="calculated", value="uniform 0"))]))
    put(f"{air}/IDefault", _field("volScalarField", "IDefault", "[1 0 -3 0 0 0 0]", "uniform 0", [
        ('".*"', _bc(type="greyDiffusiveRadiation", value="uniform 0"))]))
    for name in solid_regions:
        coupled = _bc(type="compressible::turbulentTemperatureRadCoupledMixed", Tnbr="T", kappaMethod="solidThermo",
                      qrNbr="none", qr="none", kappa="none", thermalInertia="true", value=f"uniform {tk}")
        to_air = _bc(type="compressible::turbulentTemperatureRadCoupledMixed", Tnbr="T", kappaMethod="solidThermo",
                     qrNbr="qr", qr="none", kappa="none", thermalInertia="true", value=f"uniform {tk}")
        put(f"0.pending/{name}/T", _field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"uniform {tk}", [
            ('".*"', no_heat), (f'"{name}_to_.*"', coupled), (f"{name}_to_air", to_air),
            (f"{name}_to_hot", fixed_hot), (f"{name}_to_inert", no_heat)]))
        put(f"0.pending/{name}/p", _field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", f"uniform {_g(P0)}", [
            ('".*"', _bc(type="calculated", value=f"uniform {_g(P0)}"))]))

    regions = " ".join(solved)
    put("Allrun", f"""#!/bin/bash
# Made by lite-step's openfoam.air adapter. Runs inside {IMAGE}; the case is copied to the container's own
# disk to run (a Windows folder mounted in Docker is slow for OpenFOAM's many small files), and the fields
# the adapter reads are copied back.
set -e
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
rm -rf /tmp/case && cp -r /case /tmp/case && cd /tmp/case
trap 'cp /tmp/case/log.* /case/ 2>/dev/null || true' EXIT
blockMesh > log.blockMesh 2>&1
mv cellZones.pending constant/polyMesh/cellZones
splitMeshRegions -cellZonesOnly -overwrite > log.splitMeshRegions 2>&1
rm -rf constant/hot constant/inert system/hot system/inert 0/hot 0/inert
cp -r 0.pending/* 0/ && rm -rf 0.pending
for r in {regions}; do cp system/decomposeParDict system/$r/; done
if [ {processes} -gt 1 ]; then
  decomposePar -allRegions -force > log.decomposePar 2>&1
  mpirun -np {processes} --oversubscribe chtMultiRegionFoam -parallel > log.solve 2>&1
  reconstructPar -allRegions > log.reconstructPar 2>&1
else
  chtMultiRegionFoam > log.solve 2>&1
fi
mkdir -p /case/out
for t in $(ls -d [0-9]* | grep -E "^[0-9.e+-]+$"); do
  for r in {regions}; do
    mkdir -p /case/out/$t/$r
    for f in T U; do [ -f $t/$r/$f ] && cp $t/$r/$f /case/out/$t/$r/; done
  done
done
for r in {regions}; do
  mkdir -p /case/out/addressing/$r
  cp constant/$r/polyMesh/cellRegionAddressing /case/out/addressing/$r/ 2>/dev/null || cp 0/$r/polyMesh/cellRegionAddressing /case/out/addressing/$r/
  [ $r = air ] || cp constant/$r/polyMesh/owner constant/$r/polyMesh/boundary /case/out/addressing/$r/
done
""")


# ---------------------------------------------------------------------------------- reading it back

_LIST = re.compile(r"internalField\s+nonuniform\s+List<(scalar|vector)>\s*(\d+)\s*\(", re.S)
_UNIFORM = re.compile(r"internalField\s+uniform\s+(\([^)]*\)|[-+0-9.eE]+)\s*;")


def read_internal(path: Path, n: int) -> np.ndarray:
    """A field file's ``internalField``: (n,) for a scalar, (n, 3) for a vector."""
    text = path.read_text(encoding="utf-8", errors="replace")
    m = _LIST.search(text)
    if m:
        kind, count = m.group(1), int(m.group(2))
        body = text[m.end():]
        if kind == "scalar":
            values = np.array(body[:body.index(")")].split(), dtype=np.float64)
            return values[:count]
        end = body.index("\n)")
        values = np.array(body[:end].replace("(", " ").replace(")", " ").split(), dtype=np.float64)
        return values[:3 * count].reshape(count, 3)
    u = _UNIFORM.search(text)
    if not u:
        raise Refused("openfoam", f"cannot read {path.name}'s internalField")
    v = u.group(1)
    if v.startswith("("):
        return np.tile(np.array(v.strip("()").split(), dtype=np.float64), (n, 1))
    return np.full(n, float(v))


def read_patch(path: Path, patch: str, n: int) -> np.ndarray:
    """A field file's ``value`` on one patch, (n,) scalars in the patch's face order."""
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\n\s*" + re.escape(patch) + r"\s*\n\s*\{", text)
    if not m:
        raise Refused("openfoam", f"{path.name} has no patch {patch}")
    body = text[m.end():]
    body = body[:body.index("\n    }")]
    v = re.search(r"\bvalue\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(([^)]*)\)", body, re.S)
    if v:
        return np.array(v.group(2).split(), dtype=np.float64)[:int(v.group(1))]
    u = re.search(r"\bvalue\s+uniform\s+([-+0-9.eE]+)", body)
    if not u:
        raise Refused("openfoam", f"cannot read {patch}'s value in {path.name}")
    return np.full(n, float(u.group(1)))


def patch_faces(boundary: Path, patch: str) -> tuple[int, int]:
    """(startFace, nFaces) of a patch in a region's ``constant/<r>/polyMesh/boundary``."""
    text = boundary.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\n\s*" + re.escape(patch) + r"\s*\n\s*\{([^}]*)\}", text)
    if not m:
        raise Refused("openfoam", f"{boundary} has no patch {patch}")
    return int(re.search(r"startFace\s+(\d+)", m.group(1)).group(1)), int(re.search(r"nFaces\s+(\d+)", m.group(1)).group(1))


def read_labels(path: Path) -> np.ndarray:
    """A ``labelList`` file (``owner``): its labels."""
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\n(\d+)\s*\(", text[text.index("}") + 1:])
    if not m:
        raise Refused("openfoam", f"cannot read {path}")
    body = text[text.index("}") + 1 + m.end():]
    return np.array(body[:body.index(")")].split(), dtype=np.int64)[:int(m.group(1))]


def surface_of(values: np.ndarray, cells: np.ndarray, size: int) -> np.ndarray:
    """Per cell of a region, the hottest of its faces on the air (NaN where it has none)."""
    out = np.full(size, -np.inf)
    np.maximum.at(out, cells, values)
    out[np.isinf(out)] = np.nan
    return out


def read_addressing(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\n(\d+)\s*\(([^)]*)\)", text[text.index("}") + 1:], re.S)
    if not m:
        raise Refused("openfoam", f"cannot read {path}")
    return np.array(m.group(2).split(), dtype=np.int64)


# ---------------------------------------------------------------------------------- the run

def _run_docker(case: Path, run: Path, docker: str) -> None:
    argv = [docker, "run", "--rm", "-v", f"{case.resolve()}:/case", IMAGE, "bash", "/case/Allrun"]
    with (run / "work" / "openfoam.log").open("w", encoding="utf-8", errors="replace") as log:
        done = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, check=False)  # NOSONAR: an argv list, no shell; the person's Docker and a pinned image
    if done.returncode != 0:
        tail = ""
        for name in ("log.solve", "log.splitMeshRegions", "log.blockMesh"):
            if (case / name).is_file():
                tail = (case / name).read_text(encoding="utf-8", errors="replace")[-1500:]
                break
        raise Refused("openfoam", f"OpenFOAM stopped (exit {done.returncode}): {tail or (run / 'work' / 'openfoam.log').read_text(encoding='utf-8', errors='replace')[-1500:]}")


def solve(run: Path, docker: str, read_existing: bool = False) -> None:
    """Writes the case, runs OpenFOAM in Docker, reads the fields back. `read_existing`: a run that was stopped
    (its fields copied to work/case/out by hand, see --read-existing) is read as it stands, its frames ending at the
    last time written, and the result says so (time.complete false, an assumption with the times)."""
    started = time.perf_counter()
    scenario = _json(run / "in" / "scenario.json")
    info = _json(run / "in" / "run.json")
    inputs = scenario["inputs"]
    model = run / "in" / "model"
    vox = _json(model / "voxels.json")
    if "owners" not in vox:
        raise Refused("needs", "voxels must be exported with owners: true")
    surface = _npy(model / vox["file"]).astype(np.uint8)
    owners = _npy(model / vox["owners"]).astype(np.int64)
    items = _json(model / "materials.json")["items"]
    elements = vox["elements"]
    if [e["globalId"] for e in elements] != [m["globalId"] for m in items]:
        raise Refused("materials", "materials.json and voxels.json do not list the same elements in the same order")
    spaces = _json(model / "spaces.json")
    cell = float(vox["cellM"])
    hot_c, start_c, ambient_c = float(inputs["hot_c"]), float(inputs["start_c"]), float(inputs["ambient_c"])
    duration, frame_s = float(inputs["duration_s"]), float(inputs["frame_s"])
    processes = int(inputs["processes"])
    if not 1 <= processes <= 16:
        raise Refused("inputs.processes", f"{processes} processes: from 1 to 16")
    margin, above = float(inputs["margin_m"]), float(inputs["above_m"])
    events: list[dict] = []
    assumptions: list[str] = []

    by_name: dict[str, list[int]] = {}
    for n, e in enumerate(elements, start=1):
        by_name.setdefault(e["ref"], []).append(n)
        by_name.setdefault(e["globalId"], []).append(n)
    hot: list[int] = []
    for i, ref in enumerate(inputs["hot"]):
        if ref not in by_name:
            raise Refused(f"inputs.hot[{i}]", f"the model has no element '{ref}' with geometry")
        hot += by_name[ref]
    hot = sorted(set(hot))

    # --- the grid, padded with air
    pad_side, pad_top = int(round(margin / cell)), int(round(above / cell))
    nx0, ny0, nz0 = surface.shape
    nx, ny, nz = nx0 + 2 * pad_side, ny0 + 2 * pad_side, nz0 + pad_top
    grid_s = np.zeros((nx, ny, nz), dtype=np.uint8)
    grid_o = np.zeros((nx, ny, nz), dtype=np.int64)
    grid_s[pad_side:pad_side + nx0, pad_side:pad_side + ny0, :nz0] = surface
    grid_o[pad_side:pad_side + nx0, pad_side:pad_side + ny0, :nz0] = owners
    origin = np.array(vox["origin"], dtype=np.float64) - np.array([pad_side, pad_side, 0]) * cell

    def cell_of(p: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(p) - origin) / cell).astype(np.int64)

    rooms = []
    for s in spaces["items"]:
        outline = np.array(s["outline"], dtype=np.float64)
        lo = np.array([outline[:, 0].min(), outline[:, 1].min(), s["floorM"]])
        hi = np.array([outline[:, 0].max(), outline[:, 1].max(), s["floorM"] + s["heightM"]])
        rooms.append({"ref": s["ref"], "lo": lo, "hi": hi})
    room_cells = [(np.clip(cell_of(r["lo"]), 0, [nx, ny, nz]), np.clip(cell_of(r["hi"]) + 1, 0, [nx, ny, nz])) for r in rooms]
    solid, whose = solids(grid_s, grid_o, room_cells)

    # --- regions: the air, one per material, the hot elements, what passes no heat
    used = sorted(set(np.unique(whose).tolist()) - {0})
    region_of: dict[int, str] = {}
    props: dict[str, dict] = {}
    key_region: dict[str, str] = {}
    inert: list[str] = []
    for o in used:
        mat = one_material(items[o - 1]["materials"])
        if o in hot:
            region_of[o] = "hot"
            if mat:
                props["hot"] = mat
            continue
        if mat is None:
            region_of[o] = "inert"
            inert.append(elements[o - 1]["ref"])
            continue
        key = json.dumps([mat["rho"], mat["k"], mat["cp"], mat["eps"]])
        if key not in key_region:
            key_region[key] = f"m{len(key_region) + 1}"
            props[key_region[key]] = mat
        region_of[o] = key_region[key]
    if not any(r == "hot" for r in region_of.values()):
        raise Refused("inputs.hot", "the hot elements hold no cell inside the model at this grid")
    zone_names = ["air"] + sorted(set(props) - {"hot"}) + ["hot"] + (["inert"] if inert else [])
    zone_index = {name: n for n, name in enumerate(zone_names)}
    zone = np.zeros(whose.shape, dtype=np.int64)
    for o, r in region_of.items():
        zone[whose == o] = zone_index[r]
    zone_of_cell = zone.ravel(order="F")          # blockMesh numbers x fastest, then y, then z
    hot_area = faces_between(zone, zone_index["hot"], zone_index["air"]) * cell * cell

    case = run / "work" / "case"
    if read_existing:
        if not (case / "out").is_dir():
            raise Refused("read_existing", f"no fields to read: {case / 'out'} is missing")
    else:
        if case.exists():
            shutil.rmtree(case)
        write_case(case, shape=(nx, ny, nz), origin=origin, cell=cell, zone_of_cell=zone_of_cell, zone_names=zone_names,
               solids_props=props, hot_k=hot_c + 273.15, start_k=start_c + 273.15, ambient_k=ambient_c + 273.15,
               duration=duration, frame_s=frame_s, processes=processes)
    if not read_existing:
        _run_docker(case, run, docker)
    print(f"openfoam.air: {nx}x{ny}x{nz} cells of {cell} m ({int((zone == 0).sum())} air), regions "
          + ", ".join(f"{n} ({props[n]['name']})" if n in props else n for n in zone_names)
          + f"; {processes} processes", flush=True)

    # --- read it back
    out_case = case / "out"
    times = sorted((float(p.name), p) for p in out_case.iterdir() if re.fullmatch(r"[0-9.eE+-]+", p.name))
    frames = int(math.floor(duration / frame_s + 1e-9)) + 1
    stopped_at = None
    if read_existing and times and times[-1][0] < duration - frame_s / 2:
        stopped_at = times[-1][0]
        frames = int(math.floor(stopped_at / frame_s + 1e-9)) + 1
        assumptions.append(f"The run was stopped at {stopped_at:g} s of the {duration:g} s asked for: the frames end there.")
    want = [f * frame_s for f in range(frames)]
    picked = [min(times, key=lambda tp: abs(tp[0] - w))[1] for w in want]
    addr = {r: read_addressing(out_case / "addressing" / r / "cellRegionAddressing") for r in ["air"] + [n for n in zone_names if n in props and n != "hot"]}
    ncell = nx * ny * nz

    def on_grid(values: np.ndarray, region: str, fill: float) -> np.ndarray:
        flat = np.full((ncell,) + values.shape[1:], fill, dtype=np.float64)
        flat[addr[region]] = values
        if values.ndim == 1:
            return flat.reshape((nx, ny, nz), order="F")
        return np.stack([flat[:, c].reshape((nx, ny, nz), order="F") for c in range(3)], axis=-1)

    out = run / "out"
    solved_regions = [n for n in zone_names if n in props and n != "hot"]
    # an element's cell on the air is drawn at its surface, the hottest of its faces on the air as OpenFOAM computes
    # them: a cell's centre is up to half a cell into the material, and in wood a centimetre is all the heat reaches
    # in minutes (2026-12-08: the logs beside a 900 °C frame stayed 20 °C at their 5 cm deep centres while
    # their faces reached 375 °C)
    faces_on_air: dict[str, np.ndarray] = {}
    for r in solved_regions:
        where = out_case / "addressing" / r
        if not (where / "owner").is_file() or not (where / "boundary").is_file():
            continue
        if f"{r}_to_air" not in (where / "boundary").read_text(encoding="utf-8", errors="replace"):
            continue
        start, count = patch_faces(where / "boundary", f"{r}_to_air")
        faces_on_air[r] = read_labels(where / "owner")[start:start + count]
    if faces_on_air:
        assumptions.append("An element's cell on the air shows its surface temperature (the hottest of its faces on the air); "
                           "its inner cells show the temperature at their centres.")
    if set(solved_regions) - set(faces_on_air):
        missing = sorted(set(solved_regions) - set(faces_on_air))
        print(f"openfoam.air: WARNING no mesh faces read for {', '.join(missing)}: their cells show centre temperatures", flush=True)
        assumptions.append(f"No surface faces were read for {', '.join(missing)}: those elements show the temperature at their "
                           "cells' centres, which lags their surface.")
    # the cloud of the elements: the solved ones, and the hot ones at the temperature they are held at (an element
    # left out is drawn in its own colours, as if it were not part of the result: 2026-12-08, the 900 °C
    # frame looked "textured")
    owner_rows: list[dict] = []
    cloud_cells_all: list[np.ndarray] = []
    cloud_owner: list[np.ndarray] = []
    step = max(1, int(round(POINT_STEP_M / cell)))
    near_hot = ndimage.binary_dilation(zone == zone_index["hot"], iterations=step)
    for o in used:
        if region_of.get(o) not in solved_regions and region_of.get(o) != "hot":
            continue
        mask = whose == o
        cells = cloud_cells(mask, solid & ~mask, step, near_hot)
        centres = origin + (np.argwhere(mask) + 0.5) * cell
        axes = plan_axes(centres)
        owner_rows.append({"ref": elements[o - 1]["ref"], "globalId": elements[o - 1]["globalId"] or None, "in": "element",
                           **box_record(centres, axes, cell / 2)})
        cloud_cells_all.append(cells)
        cloud_owner.append(np.full(len(cells), len(owner_rows) - 1))
    pcells = np.vstack(cloud_cells_all) if cloud_cells_all else np.zeros((0, 3), dtype=np.int64)
    pown = np.concatenate(cloud_owner) if cloud_owner else np.zeros(0, dtype=np.int64)
    pworld = origin + (pcells + 0.5) * cell
    praw = np.zeros((len(pcells), 3), dtype="<u2")
    for o in np.unique(pown):
        praw[pown == o] = raw_in(owner_rows[int(o)], pworld[pown == o])

    spans = {"air_t": [math.inf, -math.inf], "air_v": [0.0, 0.0], "t": [math.inf, -math.inf]}
    last_air_t = last_v = None
    hottest_el: dict[str, float] = {}
    for f, folder in enumerate(picked):
        n_air = len(addr["air"])
        t_air = on_grid(read_internal(folder / "air" / "T", n_air) - 273.15, "air", np.nan)
        u_air = on_grid(read_internal(folder / "air" / "U", n_air), "air", 0.0)
        solid_t = np.full((nx, ny, nz), np.nan)
        for r in solved_regions:
            inside = read_internal(folder / r / "T", len(addr[r]))
            if r in faces_on_air:
                face_cells = faces_on_air[r]
                skin = surface_of(read_patch(folder / r / "T", f"{r}_to_air", len(face_cells)), face_cells, len(addr[r]))
                inside = np.where(np.isfinite(skin), skin, inside)
            solid_t = np.where(np.isnan(solid_t), on_grid(inside - 273.15, r, np.nan), solid_t)
        solid_t[zone == zone_index["hot"]] = hot_c     # held there from the first frame (fixedValue on air_to_hot)
        for name, data in (("air_t", t_air),):
            known = data[np.isfinite(data)]
            if len(known):
                spans[name] = [min(spans[name][0], float(known.min())), max(spans[name][1], float(known.max()))]
        spans["air_v"][1] = max(spans["air_v"][1], float(np.linalg.norm(u_air, axis=-1).max()))
        for name, data, descr in (("air_t", t_air, "<f4"), ("air_v", u_air, "<f4")):
            target = out / name / f"{f:05d}.npy"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_npy_bytes(data, descr))
        values = solid_t[pcells[:, 0], pcells[:, 1], pcells[:, 2]] if len(pcells) else np.zeros(0)
        known = values[np.isfinite(values)]
        if len(known):
            spans["t"] = [min(spans["t"][0], float(known.min())), max(spans["t"][1], float(known.max()))]
        for n, row in enumerate(owner_rows):
            mine = values[pown == n]
            if len(mine):
                hottest_el[row["ref"]] = max(hottest_el.get(row["ref"], -math.inf), float(np.nanmax(mine)))
        for name, data in (("points", praw), ("owner", pown)):
            target = out / "solids" / name / f"{f:05d}.npy"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_npy_bytes(data, "<u2"))
        target = out / "solids" / "t" / f"{f:05d}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_npy_bytes(values, "<f4"))
        last_air_t, last_v = t_air, u_air
    _write_json(out / "solids" / "owners.json", owner_rows)

    # --- events
    end_t = round(want[-1], 3)
    if last_air_t is not None:
        for r, (lo, hi) in zip(rooms, room_cells):
            box_t = last_air_t[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            box_v = np.linalg.norm(last_v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], axis=-1)
            if np.isfinite(box_t).any():
                events.append({"t": end_t, "kind": "end", "ref": r["ref"],
                               "text": f"{r['ref']}: air {np.nanmin(box_t):.0f} to {np.nanmax(box_t):.0f} °C, fastest {float(box_v.max()):.2f} m/s"})
    for ref, tmax in sorted(hottest_el.items(), key=lambda kv: -kv[1])[:8]:
        events.append({"t": end_t, "kind": "end", "ref": ref, "text": f"{ref}: hottest {tmax:.0f} °C"})
    hot_refs = ", ".join(elements[o - 1]["ref"] for o in hot[:8]) + (" …" if len(hot) > 8 else "")
    assumptions += [
        f"{OPENFOAM}: chtMultiRegionFoam, transient conjugate heat transfer, on a grid of {cell:g} m, the model's voxels, "
        f"with {margin:g} m of air on every side and {above:g} m above, open to the outside there; the ground under the model passes no heat",
        "a solid is every cell inside the surfaces (what neither the air outside nor a room's air reaches), owned by the nearest owned surface",
        "each material is one solid region, heat conducted in three dimensions through it and across every contact; an element of layers is one solid "
        "(density by thickness, heat capacity by mass, conductivity in series through the layers, emissivity of the first)",
        f"the air is a perfect gas (molar mass {AIR['molWeight']:g} g/mol, heat capacity {AIR['Cp']:g} J/kgK, viscosity {AIR['mu']:g} Pa s, "
        f"Prandtl {AIR['Pr']:g}; the adapter's), with gravity, k-omega SST turbulence and radiation between surfaces (fvDOM, the air transparent)",
        f"{hot_refs} held at {hot_c:g} °C on every face for the whole run; at this grid {hot_area:.2f} m² of their faces touch the air",
        f"heat passes between an element and the air at {H_WALL:g} W/m²K (EN ISO 6946, horizontal heat flow) and from the hot elements at "
        f"{h_natural(hot_c - ambient_c):.1f} W/m²K (natural convection, Nu = 0.1 Ra^(1/3)); a grid this coarse cannot resolve the boundary layer itself",
        f"everything starts at {start_c:g} °C with the air at rest; air comes in across the open sides and top at {ambient_c:g} °C",
        "every property of a solid is the model's (materials.json); none is filled in by this adapter",
        "no wind, no sun, no fire",
    ]
    if inert:
        assumptions.append(f"{len(inert)} element(s) state no complete material (density, conductivity, heat capacity, emissivity) and pass no heat: "
                           + ", ".join(inert[:16]) + (" …" if len(inert) > 16 else ""))
    events += [{"t": 0.0, "kind": "assumed", "text": a} for a in assumptions]
    events.sort(key=lambda e: e["t"])
    (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")

    solver = info["solver"]
    storeys = sorted(({"ref": s["ref"], "globalId": s["globalId"], "elevationM": float(s["elevationM"])} for s in spaces.get("storeys", [])),
                     key=lambda s: s["elevationM"])

    def span(s: list[float]) -> list[float]:
        # Outward, so every value stays inside the range it is checked against.
        return [0.0, 0.0] if not math.isfinite(s[0]) else [math.floor(s[0] * 1e4) / 1e4, math.ceil(s[1] * 1e4) / 1e4]

    _write_json(out / "result.json", {
        "result": "1.0", "runId": info["runId"], "title": scenario["title"],
        "sim": {"solver": solver["id"], "version": solver["version"], "solverSha256": solver["sha256"],
                "level": info["level"], "method": solver["method"], "scenario": scenario["name"],
                "scenarioSha256": info["scenarioSha256"], "modelCommit": info["modelCommit"],
                "inputsSha256": info["inputsSha256"], "device": "cpu", "wallS": round(time.perf_counter() - started, 2)},
        "frame": "z-up", "units": "m", "storeys": storeys,
        "time": {"t0": 0.0, "dt": frame_s, "frames": frames, "complete": stopped_at is None},
        "compression": "none",
        "grid": {"origin": [round(float(v), 6) for v in origin], "cellM": cell, "shape": [nx, ny, nz]},
        "items": [{"id": "air_t", "kind": "field", "on": "grid", "quantity": "air_temperature", "unit": "degC", "dtype": "<f4",
                   "scale": 1, "offset": 0, "range": span(spans["air_t"])},
                  {"id": "air_v", "kind": "vectors", "on": "grid", "quantity": "air_velocity", "unit": "m/s", "dtype": "<f4",
                   "range": [0.0, math.ceil(spans["air_v"][1] * 1e4) / 1e4]},
                  {"id": "solids", "kind": "cloud", "owners": "solids/owners.json",
                   "values": [{"id": "t", "quantity": "temperature", "unit": "degC", "range": span(spans["t"]), "tolerance": TOLERANCE_T}]},
                  {"id": "events", "kind": "events", "file": "events.jsonl"}]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docker", required=True)
    ap.add_argument("--read-existing", action="store_true",
                    help="read the fields already in work/case/out (a run stopped by hand) instead of running OpenFOAM")
    a = ap.parse_args()
    try:
        solve(Path.cwd(), a.docker, read_existing=a.read_existing)
    except Refused as exc:
        print(f"refused at {exc.at}: {exc.reason}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
