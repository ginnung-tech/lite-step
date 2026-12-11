"""The resulting model of a marker scene: one plate per marker, placed from the solved graph (tools/factortest/README.md
"The resulting model").

Each plate is a rigid square of the printed size fitted (Umeyama, no scale) to the marker's four solved corners:
the plate is what is really there (a flat print), so the harness can compare it with the original model, and a
plate seen through a solved camera should cover its marker in the photo. The model is written as a Lite-STEP
script (``model.py``) and compiled to IFC: each plate an ``Extrude`` of its four corners (whole millimetres, the
script's unit) by 2 mm, down from the print.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools.factorgraph import se3

THICKNESS_MM = 2


def marker_object(size: float) -> np.ndarray:
    """ArUco's corner order in the marker's own frame (x right, y up as printed, z out of the print)."""
    h = size / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def fit_plates(estimates: dict, size: float) -> dict[int, dict]:
    """``{marker: {"R", "c", "corners", "fitRmsM"}}`` for every marker with all four corners estimated."""
    by_marker: dict[int, dict[int, np.ndarray]] = {}
    for key, v in estimates.items():
        if "p" not in v or not key.startswith("m") or "c" not in key:
            continue
        m, k = key[1:].split("c")
        by_marker.setdefault(int(m), {})[int(k)] = np.asarray(v["p"], dtype=float)
    obj = marker_object(size)
    out = {}
    for m, cs in sorted(by_marker.items()):
        if len(cs) != 4:
            continue
        P = np.stack([cs[k] for k in range(4)])
        _, R, t = se3.umeyama(obj, P, with_scale=False)
        fitted = obj @ R.T + t
        out[m] = {"R": R, "c": t, "corners": fitted,
                  "fitRmsM": float(np.sqrt(np.mean(np.sum((fitted - P) ** 2, axis=1))))}
    return out


def write_model(plates: dict, path: Path, *, name: str) -> Path:
    """The plates as a Lite-STEP script. Corners in whole millimetres, counter-clockwise seen from the print's
    side, moved 2 mm into the board so the plate's top is the print."""
    lines = [
        '"""The resulting model: one plate per marker, placed from the solved factor graph (written by',
        'tools/factorgraph/plates.py; do not edit by hand)."""',
        "from lite_step import compile_main",
        "from lite_step.models import Extrude, Point, Project, Slab, Storey",
        "",
        "PLATES = " + json.dumps({str(m): [[int(round(v * 1000)) for v in (p["corners"][k]
                                                                              - THICKNESS_MM / 1000 * p["R"][:, 2])]
                                           for k in (3, 2, 1, 0)] for m, p in plates.items()}),
        "",
        "",
        "def generate_project():",
        f"    proj = Project(name={json.dumps(name)})",
        '    ground = Storey(name="ground", elevation=0)',
        "    proj.add_storey(ground)",
        "    for marker, corners in PLATES.items():",
        '        plate = Slab(name=f"marker_{marker}")',
        f'        plate.add(Extrude(name="plate", contour=[Point(x=x, y=y, z=z) for x, y, z in corners],'
        f' thickness={THICKNESS_MM}, color="#2E7D32"))',
        "        ground.add(plate)",
        "    return proj",
        "",
        "",
        'if __name__ == "__main__":',
        "    compile_main(generate_project())",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def compile_model(script: Path, lite_step_root: Path) -> Path | None:
    """Compile the script beside itself (``output.ifc``). ``None``, with the error printed, when it fails."""
    import os
    env = {**os.environ, "PYTHONPATH": str(lite_step_root) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.run([sys.executable, str(script)], cwd=script.parent, capture_output=True, text=True,
                          env=env)
    out = script.parent / "output.ifc"
    if proc.returncode != 0 or not out.is_file():
        print(f"the resulting model did not compile:\n{proc.stderr[-2000:]}")
        return None
    return out
