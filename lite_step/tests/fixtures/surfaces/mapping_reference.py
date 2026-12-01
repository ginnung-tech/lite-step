"""surfaces 1.0 - the reference mapping. Standard library only.

This file IS the contract's formula (README "The mapping"). Every implementation
(lite_step.surfaces.mapping, and through it the native bundler and the Blender
extension) must reproduce mapping.json within 1e-6.

    python mapping_reference.py          # rewrites mapping.json beside this file

Units: millimetres in, repeats out. V points up the image (glTF writers store 1 - V).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

EPS = 1e-6

Vec = tuple[float, float, float]


def sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def mul(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a: Vec) -> Vec:
    n = math.sqrt(dot(a, a))
    if n < 1e-12:
        raise ValueError("zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


WORLD_FRAME = {"origin": (0.0, 0.0, 0.0), "u": (1.0, 0.0, 0.0), "v": (0.0, 0.0, 1.0)}


def _project(d: Vec, normal: Vec, u: Vec, v: Vec) -> tuple[float, float]:
    """Box projection in the frame (u, v, n = u x v). Returns millimetres (a, b)."""
    n = cross(u, v)
    dn, dv, du = abs(dot(normal, n)), abs(dot(normal, v)), abs(dot(normal, u))
    if dn >= dv - EPS and dn >= du - EPS:
        return dot(d, u), dot(d, v)      # the face lies in the u-v plane
    if dv >= du - EPS:
        return dot(d, u), dot(d, n)      # the face looks along v (a top, a soffit)
    return dot(d, n), dot(d, v)          # the face looks along u (an end)


def _nearest_on_path(p: Vec, path: list[Vec]) -> tuple[Vec, Vec, float]:
    """Nearest point on the polyline: (point, segment direction, arc length to it).

    The first and the last segment extend without limit, so a two-point path is a
    plain frame. Ties go to the earliest segment.
    """
    best = None
    walked = 0.0
    last = len(path) - 2
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]
        seg = sub(b, a)
        length = math.sqrt(dot(seg, seg))
        t_dir = unit(seg)
        s = dot(sub(p, a), t_dir)
        lo = -math.inf if i == 0 else 0.0
        hi = math.inf if i == last else length
        s = min(max(s, lo), hi)
        q = add(a, mul(t_dir, s))
        dist = math.sqrt(dot(sub(p, q), sub(p, q)))
        if best is None or dist < best[0] - EPS:
            best = (dist, q, t_dir, walked + s)
        walked += length
    assert best is not None
    return best[1], best[2], best[3]


def unit_offset(global_id: str, material: str) -> tuple[float, float]:
    """`per_unit`: a fixed offset per element and material, in repeats, in [0, 1)."""
    h = hashlib.sha256(f"{global_id}|{material}".encode("utf-8")).digest()
    return (int.from_bytes(h[0:4], "big") / 2**32, int.from_bytes(h[4:8], "big") / 2**32)


def uv(point: Vec, normal: Vec, *, size_mm: tuple[float, float], grain: str = "none",
       frame: dict | None = None, path: list[Vec] | None = None, path_v: Vec | None = None,
       offset: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    """One vertex of one face. `normal` is the FACE normal, unit length.

    frame  {"origin", "u", "v"}: a straight lay. None with path None = the world frame.
    path   polyline in mm for `lay: axis`; `path_v` is the reference direction across it.
    offset `per_unit` offset in repeats, added last.
    """
    if path is not None:
        if path_v is None:
            raise ValueError("a path needs path_v")
        q, t_dir, s = _nearest_on_path(point, path)
        v_perp = unit(sub(path_v, mul(t_dir, dot(path_v, t_dir))))
        a, b = _project(sub(point, q), normal, t_dir, v_perp)
        n = cross(t_dir, v_perp)
        # along the path the first coordinate is the arc length, except on an end face
        dn, dv, du = abs(dot(normal, n)), abs(dot(normal, v_perp)), abs(dot(normal, t_dir))
        if not (du > dn + EPS and du > dv + EPS):
            a = s
    else:
        f = frame or WORLD_FRAME
        a, b = _project(sub(point, f["origin"]), normal, f["u"], f["v"])
    su, sv = size_mm
    if grain == "v":
        u_out, v_out = -b / su, a / sv
    else:
        u_out, v_out = a / su, b / sv
    return (u_out + offset[0], v_out + offset[1])


def _cases() -> list[dict]:
    wall = {"origin": (1000.0, 2000.0, 0.0), "u": (1.0, 0.0, 0.0), "v": (0.0, 0.0, 1.0)}
    turned = {"origin": (0.0, 0.0, 0.0),
              "u": (math.sqrt(0.5), math.sqrt(0.5), 0.0), "v": (-math.sqrt(0.5), math.sqrt(0.5), 0.0)}
    rafter = [(0.0, 0.0, 2400.0), (4200.0, 0.0, 3100.0)]
    bent = [(0.0, 0.0, 0.0), (3000.0, 0.0, 0.0), (3000.0, 4000.0, 0.0)]
    raw = [
        ("wall face, run lay, brick", dict(point=(2200.0, 2000.0, 600.0), normal=(0.0, -1.0, 0.0),
                                           size_mm=(1200.0, 600.0), grain="u", frame=wall)),
        ("wall top, run lay", dict(point=(2200.0, 2050.0, 2400.0), normal=(0.0, 0.0, 1.0),
                                   size_mm=(1200.0, 600.0), grain="u", frame=wall)),
        ("wall end, run lay", dict(point=(1000.0, 2050.0, 300.0), normal=(-1.0, 0.0, 0.0),
                                   size_mm=(1200.0, 600.0), grain="u", frame=wall)),
        ("world, floor", dict(point=(2500.0, -750.0, 0.0), normal=(0.0, 0.0, 1.0),
                              size_mm=(2000.0, 2000.0), grain="none")),
        ("world, wall facing east", dict(point=(0.0, 1500.0, 900.0), normal=(1.0, 0.0, 0.0),
                                         size_mm=(2000.0, 2000.0), grain="none")),
        ("floor turned 45 degrees, grain along v of the image",
         dict(point=(1000.0, 1000.0, 0.0), normal=(0.0, 0.0, 1.0),
              size_mm=(300.0, 2000.0), grain="v", frame=turned)),
        ("rafter side, axis lay, grain v", dict(point=(2100.0, -22.5, 2750.0), normal=(0.0, -1.0, 0.0),
                                                size_mm=(300.0, 2000.0), grain="v",
                                                path=rafter, path_v=(0.0, 1.0, 0.0))),
        ("rafter end face", dict(point=(0.0, 10.0, 2420.0), normal=unit((-4200.0, 0.0, -700.0)),
                                 size_mm=(300.0, 2000.0), grain="v",
                                 path=rafter, path_v=(0.0, 1.0, 0.0))),
        ("bent member, second leg, arc length carries over",
         dict(point=(3050.0, 1000.0, 0.0), normal=(1.0, 0.0, 0.0),
              size_mm=(300.0, 2000.0), grain="v", path=bent, path_v=(0.0, 0.0, 1.0))),
        ("bent member, before the start (first segment extends)",
         dict(point=(-500.0, 0.0, 40.0), normal=(0.0, 0.0, 1.0),
              size_mm=(300.0, 2000.0), grain="v", path=bent, path_v=(0.0, 0.0, 1.0))),
        ("per_unit offset", dict(point=(2200.0, 2000.0, 600.0), normal=(0.0, -1.0, 0.0),
                                 size_mm=(1200.0, 600.0), grain="u", frame=wall,
                                 offset=unit_offset("2O2Fr$t4X7Zf8NOew3FLOH", "Brick_Red_DK"))),
    ]
    out = []
    for name, kw in raw:
        u_out, v_out = uv(**kw)
        case = {"name": name, **{k: v for k, v in kw.items()}, "uv": [u_out, v_out],
                "gltf_texcoord": [u_out, 1.0 - v_out]}
        out.append(case)
    return out


def main() -> None:
    doc = {
        "surfaces": "1.0",
        "note": "Generated by mapping_reference.py. Tolerance 1e-6. Lengths in mm, uv in repeats, V up.",
        "unit_offset": {"globalId": "2O2Fr$t4X7Zf8NOew3FLOH", "material": "Brick_Red_DK",
                        "offset": list(unit_offset("2O2Fr$t4X7Zf8NOew3FLOH", "Brick_Red_DK"))},
        "cases": _cases(),
    }
    target = Path(__file__).with_name("mapping.json")
    target.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {target} ({len(doc['cases'])} cases)")


if __name__ == "__main__":
    main()
