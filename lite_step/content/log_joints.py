"""Moss chinking between courses of round logs in the two cabin examples.

The example supplies its own camber(log, u) and radius_at(log, u, angle)
so the joints follow the same profiles as the timber. Dimensions are mm.
"""
import math

import numpy as np

from lite_step.models import Mesh, Point


def log_section(
    log: dict, flip: bool, rot: float, z0: float, s: float, x: float, camber, radius_at
) -> list[tuple[float, float]]:
    u = (x + log["length"] / 2.0) / log["length"]
    u_log = (1.0 - u) if flip else u

    raw_dy, raw_dz = camber(log, u_log)
    cos_rot, sin_rot = math.cos(rot), math.sin(rot)
    yc = raw_dy * cos_rot - raw_dz * sin_rot
    zc = raw_dy * sin_rot + raw_dz * cos_rot + z0 + s * x

    pts = []
    for th in np.linspace(0, 2 * math.pi, 180, endpoint=False):
        radius = radius_at(log, u_log, th - rot)
        pts.append((yc + radius * math.cos(th), zc + radius * math.sin(th)))
    return pts


def raytrace_log_z_surfaces(pts: list[tuple[float, float]], y: float) -> tuple[float, float]:
    z_hits = []
    num_pts = len(pts)
    for i in range(num_pts):
        y1, z1 = pts[i]
        y2, z2 = pts[(i + 1) % num_pts]
        if (y1 <= y <= y2) or (y2 <= y <= y1):
            if abs(y2 - y1) > 1e-6:
                z_hits.append(z1 + (y - y1) / (y2 - y1) * (z2 - z1))
            else:
                z_hits.append(z1)

    if len(z_hits) >= 2:
        return max(z_hits), min(z_hits)
    if len(z_hits) == 1:
        return z_hits[0], z_hits[0]
    cpz = min(pts, key=lambda p: abs(p[0] - y))[1]
    return cpz, cpz


def build_moss_meshes(
    foundation_top: float, logs: list, best_perm: list[int], best_flips: list[bool],
    best_rots: list[float], best_placements: list[tuple[float, float]], prefix: str, axis: str,
    origin_x: float, origin_y: float, origin_z: float, x_min: float, x_max: float,
    *, stations: int, width: float, color: str, camber, radius_at,
) -> list[Mesh]:
    x_vals = np.linspace(x_min, x_max, stations)
    y_front, y_back = -width / 2.0, width / 2.0
    EMBED_MM = 3.0

    moss_meshes = []
    # The upper surface of this tier is the lower boundary of the next
    # joint. Keep just the front/back hits for one row of stations.
    lower = [(foundation_top, foundation_top)] * len(x_vals)
    for cav_idx in range(len(logs)):
        name = f"moss_{prefix}_foundation_joint" if cav_idx == 0 else f"moss_{prefix}_cavity_tier_{cav_idx}_to_{cav_idx + 1}"

        high_log = logs[best_perm[cav_idx]]
        high_flip = best_flips[cav_idx]
        high_rot = best_rots[cav_idx]
        high_z0, high_s = best_placements[cav_idx]

        verts: list[Point] = []
        faces: list[tuple[int, int, int]] = []

        for station, x in enumerate(x_vals):
            pts = log_section(high_log, high_flip, high_rot, high_z0, high_s, x, camber, radius_at)
            top_f, z_high_f = raytrace_log_z_surfaces(pts, y_front)
            top_b, z_high_b = raytrace_log_z_surfaces(pts, y_back)
            z_low_f, z_low_b = lower[station]
            lower[station] = (top_f, top_b)

            z_lf = z_low_f - (0.0 if cav_idx == 0 else EMBED_MM)
            z_lb = z_low_b - (0.0 if cav_idx == 0 else EMBED_MM)
            z_hf = max(z_lf + 1.0, z_high_f + EMBED_MM)
            z_hb = max(z_lb + 1.0, z_high_b + EMBED_MM)

            for py, pz in ((y_front, z_lf), (y_front, z_hf), (y_back, z_hb), (y_back, z_lb)):
                wx = origin_x + (x if axis == "X" else py)
                wy = origin_y + (py if axis == "X" else x)
                verts.append(Point(x=round(wx), y=round(wy), z=round(origin_z + pz)))

        for i in range(stations - 1):
            s0, s1 = i * 4, (i + 1) * 4
            for j in range(4):
                jn = (j + 1) % 4
                if axis == "X":
                    faces.extend([(s0 + j, s1 + j, s1 + jn), (s0 + j, s1 + jn, s0 + jn)])
                else:
                    faces.extend([(s0 + j, s1 + jn, s1 + j), (s0 + j, s0 + jn, s1 + jn)])

        last = (stations - 1) * 4
        if axis == "X":
            faces.extend([(0, 1, 2), (0, 2, 3), (last, last + 3, last + 2), (last, last + 2, last + 1)])
        else:
            faces.extend([(0, 2, 1), (0, 3, 2), (last, last + 2, last + 3), (last, last + 1, last + 2)])

        moss_meshes.append(Mesh(name=name, vertices=verts, faces=faces, is_watertight=True, color=color,
                                material="Moss_Chinking"))

    return moss_meshes
