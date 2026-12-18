"""Exercise the examples' joint geometry without running the stacking solver."""
import ast
import math
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from lite_step.models import Mesh, Point


@pytest.fixture(params=["05_log_cabin.py", "05b_log_cabin_log_carve.py"])
def cabin(request):
    path = Path(__file__).resolve().parents[2] / "examples" / request.param
    selected = {"log_section", "raytrace_log_z_surfaces", "build_moss_meshes"}
    funcs = [n for n in ast.parse(path.read_text(encoding="utf-8")).body
             if isinstance(n, ast.FunctionDef) and n.name in selected]
    ns = dict(np=np, math=math, Mesh=Mesh, Point=Point, NUM_X_STATIONS=3, MOSS_WIDTH=120.0,
              MOSS_COLOR=None, I=round, log_camber=lambda log, u: (0, 0), log_raw_radius=Mock(return_value=100))
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_front_and_back_share_one_section(cabin):
    pts = cabin["log_section"]({"length": 1000}, True, 0.3, 250, 0.1, 200)
    for y in (-60, 60):
        assert cabin["raytrace_log_z_surfaces"](pts, y) == pytest.approx((350, 190), abs=0.03)
    assert cabin["log_raw_radius"].call_count == 180


def test_ray_outside_uses_nearest_station_height(cabin):
    assert cabin["raytrace_log_z_surfaces"]([(0, 0), (1, 2), (0, 4)], 5) == (2, 2)


@pytest.mark.parametrize("axis", ["X", "Y"])
def test_moss_uses_previous_top_and_current_bottom(cabin, axis):
    meshes = cabin["build_moss_meshes"](0, [{"length": 1000}] * 2, [1, 0], [False, True], [0, 0],
                                       [(100, 0), (300, 0)], "test", axis, 0, 0, 0, -500, 500)
    assert cabin["log_raw_radius"].call_count == 2 * 3 * 180
    assert [v.z for v in meshes[0].vertices] == [0, 23, 23, 0] * 3
    assert [v.z for v in meshes[1].vertices] == [177, 223, 223, 177] * 3
