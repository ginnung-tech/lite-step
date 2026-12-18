"""Exercise the examples' joint geometry without running the stacking solver."""
from unittest.mock import Mock

import pytest

from lite_step.content.log_joints import build_moss_meshes, log_section, raytrace_log_z_surfaces


def straight(log, u):
    return 0, 0


def test_front_and_back_share_one_section():
    radius = Mock(return_value=100)
    pts = log_section({"length": 1000}, True, 0.3, 250, 0.1, 200, straight, radius)
    for y in (-60, 60):
        assert raytrace_log_z_surfaces(pts, y) == pytest.approx((350, 190), abs=0.03)
    assert radius.call_count == 180


def test_ray_outside_uses_nearest_station_height():
    assert raytrace_log_z_surfaces([(0, 0), (1, 2), (0, 4)], 5) == (2, 2)


@pytest.mark.parametrize("axis", ["X", "Y"])
def test_moss_uses_previous_top_and_current_bottom(axis):
    radius = Mock(return_value=100)
    meshes = build_moss_meshes(0, [{"length": 1000}] * 2, [1, 0], [False, True], [0, 0],
                              [(100, 0), (300, 0)], "test", axis, 0, 0, 0, -500, 500,
                              stations=3, width=120, color="#4A7C3B", camber=straight, radius_at=radius)
    assert radius.call_count == 2 * 3 * 180
    assert [v.z for v in meshes[0].vertices] == [0, 23, 23, 0] * 3
    assert [v.z for v in meshes[1].vertices] == [177, 223, 223, 177] * 3
