"""The villa's loft can be reached on foot, and its dormer fronts are closed at the foot.

Found by walking ``examples/08_murermestervilla.py`` with a person-sized body (1.75 m
tall) and by looking at it:

- the stairwell was cut out of the loft deck and the ceiling only: the bjælkelag ran on
  across it, so ``floor_beam_4`` left 1.74 m over the lower flight and beams 5 and 6
  about 0.7 m over the upper one;
- each dormer's front apron stopped at the front eave line, ~150 mm down the slope from
  the front wall, which left a slot of bare roof at the foot of the front, under its sills.

What is pinned, on the example's own set-out:

- along the whole stair (every tread and the landing) there is at least ``HEADROOM`` to
  the lowest thing above: a beam, a header, the trimmer, or the loft ceiling where the
  well does not open it;
- no beam crosses a stairwell, and every cut beam end lands on a header;
- each dormer's front apron runs in under its front wall's outer face.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "08_murermestervilla.py"
HEADROOM = 2000.0


@pytest.fixture(scope="module")
def villa():
    spec = importlib.util.spec_from_file_location("murermestervilla_stair", _EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    site = mod.Site(name="site")
    _slab, _strips, floor_level, _clearing = mod.build_strip_foundation(
        mod.FOUNDATION_FOOTPRINT_X, mod.FOUNDATION_FOOTPRINT_Y, site)
    loft_level = floor_level + mod.GROUND_STOREY_HEIGHT
    plan = mod.build_ground_plan(mod.FOUNDATION_FOOTPRINT_X, mod.FOUNDATION_FOOTPRINT_Y,
                                 mod.stair_extent_x())
    s = mod.stair_layout(plan, floor_level, loft_level)
    wells = mod.stairwells(s, loft_level)
    beams = mod.build_floor_beams(mod.FOUNDATION_FOOTPRINT_X, mod.FOUNDATION_FOOTPRINT_Y,
                                  loft_level, wells)
    return mod, s, wells, beams, loft_level


def _member_box(mod, sweep):
    """Plan + height box of a straight beam Sweep (FLOOR_BEAM_PROFILE, width across the path)."""
    bw, bd = sweep.material.profile_mm
    (a, b) = sweep.path
    zc = a.z
    if a.x == b.x:      # runs in Y
        return (a.x - bw / 2, a.x + bw / 2, min(a.y, b.y), max(a.y, b.y), zc - bd / 2, zc + bd / 2)
    assert a.y == b.y, sweep.name
    return (min(a.x, b.x), max(a.x, b.x), a.y - bw / 2, a.y + bw / 2, zc - bd / 2, zc + bd / 2)


def _treads(mod, s):
    """``[(name, x0, x1, y0, y1, top)]``: every surface a walker stands on, bottom to top."""
    R, G, W = mod.STAIR_RISER, mod.STAIR_GOING, mod.STAIR_WIDTH
    ax, by, f = s["ax"], s["by"], s["floor_level"]
    out = [(f"lower_{i}", ax, ax + W, by + i * G, by + (i + 1) * G, f + (i + 1) * R)
           for i in range(s["lower"])]
    out.append(("landing", ax, ax + W, s["turn_y"], s["y1"], s["turn_z"]))
    out += [(f"upper_{j}", ax + W + j * G, ax + W + (j + 1) * G, s["turn_y"], s["y1"],
             s["turn_z"] + (j + 1) * R) for j in range(s["upper"])]
    return out


def test_there_is_headroom_along_the_whole_stair(villa):
    mod, s, wells, beams, loft_level = villa
    boxes = [(b.name, _member_box(mod, b)) for b in beams]
    rects = mod._well_rects(wells)
    ceiling_under = loft_level - mod.FLOOR_BEAM_PROFILE[1] - mod.LOFT_CEILING_T
    worst = []
    for name, x0, x1, y0, y1, top in _treads(mod, s):
        for x in np.linspace(x0 + 1, x1 - 1, 7):
            for y in np.linspace(y0 + 1, y1 - 1, 7):
                over = [(bz0, bn) for bn, (bx0, bx1, by0, by1, bz0, _bz1) in boxes
                        if bx0 < x < bx1 and by0 < y < by1 and bz0 > top]
                if not any(rx0 <= x <= rx1 and ry0 <= y <= ry1 for rx0, rx1, ry0, ry1 in rects):
                    over.append((ceiling_under, "loft ceiling"))
                if over:
                    z, what = min(over)
                    worst.append((z - top, name, what))
    worst.sort()
    assert worst, "nothing over the stair at all: the test is not looking at the loft floor"
    assert worst[0][0] >= HEADROOM, f"headroom {worst[0][0]:.0f} mm on {worst[0][1]} under {worst[0][2]}; worst: {worst[:5]}"


def test_no_beam_crosses_the_stairwell_and_cut_ends_land_on_headers(villa):
    mod, _s, wells, beams, _loft = villa
    rects = mod._well_rects(wells)
    boxes = {b.name: _member_box(mod, b) for b in beams}
    for name, (bx0, bx1, by0, by1, _z0, _z1) in boxes.items():
        for rx0, rx1, ry0, ry1 in rects:
            crosses = bx0 < rx1 and bx1 > rx0 and by0 < ry1 and by1 > ry0
            assert not crosses, f"{name} runs through the stairwell {rects}"
    carriers = {n: b for n, b in boxes.items() if n.startswith("stair_")}
    assert any(n.startswith("stair_header") for n in carriers), "no headers round the stairwell"
    inner_y = mod.FOUNDATION_FOOTPRINT_Y / 2 - mod.WALL_CORE_THICKNESS
    for name, (bx0, bx1, by0, by1, _z0, _z1) in boxes.items():
        if not name.startswith("floor_beam_") or name.count("_") != 3:
            continue          # whole beams bear on the walls at both ends
        ends = [by1] if name.endswith("_s") else [by0]
        for y in ends:
            assert abs(y) < inner_y
            landed = [n for n, (cx0, cx1, cy0, cy1, _a, _b) in carriers.items()
                      if cx0 <= bx0 and bx1 <= cx1 and cy0 - 1 <= y <= cy1 + 1]
            assert landed, f"{name}'s cut end at y={y} hangs on nothing"


def _children(node):
    for holder in ("_elements", "elements"):
        for c in getattr(node, holder, None) or []:
            yield c
            yield from _children(c)


def test_each_dormer_front_apron_runs_in_under_the_front_wall(villa):
    mod, *_ = villa
    site = mod.Site(name="site")
    _slab, _strips, floor_level, _clearing = mod.build_strip_foundation(
        mod.FOUNDATION_FOOTPRINT_X, mod.FOUNDATION_FOOTPRINT_Y, site)
    wall_top = floor_level + mod.GROUND_STOREY_HEIGHT + mod.LOFT_WALL_HEIGHT
    ridge_z = mod._ridge_z(mod.FOUNDATION_FOOTPRINT_Y, wall_top)
    for g in mod.build_dormer_geometries(wall_top, ridge_z):
        dormer = mod.build_dormer(g, mod.KVIST, mod.FOUNDATION_FOOTPRINT_Y, wall_top)
        apron = next(c for c in _children(dormer) if getattr(c, "name", None) == "front_apron")
        ey = g["sign"] * mod.EAVE_HALF_Y
        ys = [abs(ey + p.x) for p in apron.profile]
        face = g["abs_y_front"]
        # its up-slope end is in under the wall's face, not short of it (a slot) …
        assert min(ys) <= face, f"dormer {g['tag']}: the apron stops {min(ys) - face:.0f} mm short of the front"
        # … and no further than through the wall's outer zinc and insulation
        assert min(ys) >= face - mod.DORMER_FRONT_T, f"dormer {g['tag']}: the apron runs through the front"
        assert max(ys) >= mod.EAVE_HALF_Y - 1, f"dormer {g['tag']}: the apron does not start at the eave"
