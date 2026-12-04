"""The villa's main-roof tiles close up to its dormers' cheeks.

``examples/08_murermestervilla.py`` splits the main roof's tile courses around each dormer.
Beside a cheek (below the valley) a course used to stop at the dormer roof's OVERHANG line,
90 mm outside the cheek, and a course laid toward the cheek from the far verge stopped at the
nearest whole tile, up to half a tile short of even that: the south dormer showed a strip of
bare underlay down each side, 89 mm wide on the west and 157 mm on the east, and its batten
ends. And the underlay's 150 mm upstand against the cheek ran straight back to where the cheek
meets the roof, so near the valley it stood out through the dormer's side roof.

What is pinned, on the example's own set-out:

- every course beside a cheek whose top the side eave clears ends at the cheek's upstand, on
  both sides; only courses near the valley, under an eave too low to tile under, stop at the
  overhang line (where the overhang covers them);
- a course laid toward a dormer from the far verge reaches past its end and is scribed back to it;
- the upstand never rises above the dormer roof's underside at the cheek.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "08_murermestervilla.py"


@pytest.fixture(scope="module")
def villa():
    spec = importlib.util.spec_from_file_location("murermestervilla_dormer_cheek", _EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    site = mod.Site(name="site")
    _slab, _strips, floor_level, _clearing = mod.build_strip_foundation(
        mod.FOUNDATION_FOOTPRINT_X, mod.FOUNDATION_FOOTPRINT_Y, site)
    wall_top = floor_level + mod.GROUND_STOREY_HEIGHT + mod.LOFT_WALL_HEIGHT
    ridge_z = mod._ridge_z(mod.FOUNDATION_FOOTPRINT_Y, wall_top)
    dormers = mod.build_dormer_geometries(wall_top, ridge_z)
    assert dormers, "the villa has dormers"
    return mod, wall_top, ridge_z, dormers


def _cheek_courses(mod, ridge_z, d):
    """``(s0, s1, y_head)`` of every course on ``d``'s slope that runs beside its cheek."""
    sign = d["sign"]
    _eave, _up, _out, run = mod._slope(mod.EAVE_HALF_Y, ridge_z, mod.ROOF_PITCH_DEG, sign)
    courses, gauge = mod._course_layout(run)
    cosP = math.cos(math.radians(mod.ROOF_PITCH_DEG))
    out = []
    for k in range(courses):
        s0, s1 = k * gauge, k * gauge + gauge + mod.TILE_HEAD_LAP
        y_tail, y_head = mod.EAVE_HALF_Y - s0 * cosP, mod.EAVE_HALF_Y - s1 * cosP
        beside = y_head >= d["u_valley"] and y_tail <= d["u_front"] and y_head <= d["abs_y_front"]
        if beside:
            out.append((s0, s1, y_head))
    return out


def test_courses_beside_a_cheek_end_at_its_upstand(villa):
    mod, _wall_top, ridge_z, dormers = villa
    for d in dormers:
        courses = _cheek_courses(mod, ridge_z, d)
        reaching = [c for c in courses if mod.cheek_reach(d, c[2])]
        assert len(reaching) >= 3, f"dormer {d['tag']}: only {len(reaching)} of {len(courses)} cheek courses reach the cheek"
        for s0, s1, _y in reaching:
            segs = mod.slope_x_segments(d["sign"], s0, s1, dormers)
            ends = sorted(x for lo, hi, _cuts in segs for x in (lo, hi))
            west = max(x for x in ends if x <= d["xc"])
            east = min(x for x in ends if x >= d["xc"])
            assert west == pytest.approx(d["x0"] - mod.UNDERLAY_T), f"dormer {d['tag']} s={s0:.0f}: west end {west}, cheek {d['x0']}"
            assert east == pytest.approx(d["x1"] + mod.UNDERLAY_T), f"dormer {d['tag']} s={s0:.0f}: east end {east}, cheek {d['x1']}"


def test_courses_under_a_low_eave_stop_at_the_overhang(villa):
    mod, _wall_top, ridge_z, dormers = villa
    for d in dormers:
        low = [c for c in _cheek_courses(mod, ridge_z, d) if not mod.cheek_reach(d, c[2])]
        for s0, s1, _y in low:
            segs = mod.slope_x_segments(d["sign"], s0, s1, dormers)
            ends = [x for lo, hi, _cuts in segs for x in (lo, hi)]
            assert d["X0"] in ends and d["X1"] in ends, f"dormer {d['tag']} s={s0:.0f}: {ends}"
        # the eave really is too low there: under it the covering's top would stand above the soffit
        assert not mod.cheek_reach(d, d["u_valley"]), "at the valley the eave meets the roof"


@pytest.mark.parametrize("sign", [-1, 1])
def test_a_course_laid_toward_a_dormer_reaches_it(villa, sign):
    mod, *_ = villa
    verge, cover = mod.VERGE_HALF_X, mod.TILE_COVER_WIDTH
    for cheek in (1752.0, 1700.0, 1608.0, 1840.0):
        if sign < 0:      # south: laid from the east verge westward to the cheek at xlo
            xlo, xhi = cheek, verge
            x_start, width, clip = mod.course_band_span(sign, xlo, xhi, verge)
            reach = x_start - round(width / cover) * cover
            assert reach <= xlo + 1e-6, f"cheek at {cheek}: the course ends at {reach}"
            if reach < xlo - 1e-6:
                assert clip == (xlo, (-1.0, 0.0, 0.0))
        else:             # north: laid from the west verge eastward to the cheek at xhi
            xlo, xhi = -verge, -cheek
            x_start, width, clip = mod.course_band_span(sign, xlo, xhi, verge)
            reach = x_start + round(width / cover) * cover
            assert reach >= xhi - 1e-6, f"cheek at {-cheek}: the course ends at {reach}"
            if reach > xhi + 1e-6:
                assert clip == (xhi, (1.0, 0.0, 0.0))
        assert width % cover == 0, "laid in whole tiles"


def test_a_course_ending_at_the_verge_or_a_valley_is_unchanged(villa):
    mod, *_ = villa
    verge = mod.VERGE_HALF_X
    # far end at the verge: no extra clip, the set-out as before
    assert mod.course_band_span(-1, -verge, -1752.0, verge)[2] is None
    assert mod.course_band_span(1, 1752.0, verge, verge)[2] is None
    # a course in the valley is scribed by the valley plane, not here
    assert mod.course_band_span(-1, 0.0, verge, verge, valley_cut=True)[2] is None


def test_the_upstand_stays_under_the_dormer_roof(villa):
    mod, wall_top, ridge_z, dormers = villa
    cosP = math.cos(math.radians(mod.ROOF_PITCH_DEG))
    tP = math.tan(math.radians(mod.ROOF_PITCH_DEG))
    lift = (mod.RAFTER_PROFILE[1] / 2.0 + mod.UNDERLAY_T) / cosP
    for d in dormers:
        pts = mod.upstand_outline(d, ridge_z, lift)
        soffit = (d["ze"] - mod.DORMER_ROOF_T / math.cos(math.radians(mod.DORMER_PITCH_DEG))
                  + mod.DORMER_EAVE * math.tan(math.radians(mod.DORMER_PITCH_DEG)))
        cap = min(soffit, d["head_z"])
        top = max(z for _u, z in pts)
        assert top <= cap + 1e-6, f"dormer {d['tag']}: upstand top {top:.1f} above the roof {soffit:.1f}"
        # it starts at the front foot, on the underlay, and is UPSTAND_H tall there
        (u0, z0), (u0b, z0b) = pts[0], pts[1]
        assert u0 == u0b == d["abs_y_front"]
        assert z0 == pytest.approx(ridge_z - u0 * tP + lift)
        assert z0b - z0 == pytest.approx(min(mod.UPSTAND_H, cap - z0))
        # and it ends where the underlay meets that underside
        u_end, z_end = pts[-1]
        assert z_end == pytest.approx(ridge_z - u_end * tP + lift)
        assert u_end < u0
