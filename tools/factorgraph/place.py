"""Each photo's own sun and its own place on the earth, as nodes and factors of the evidence graph.

A survey of a landmark is made of photos taken years apart, by many people, from many places. The graph's
``heading``, ``clock`` and ``geo`` nodes (graph.py) hold one place and one day; this module gives each photo its own:

- ``sun`` (node, 2 numbers): the sun's compass azimuth and elevation, in degrees, when that photo was taken.
- ``sun_direction`` (factor, 3 rows, radians; nodes ``heading, sun, caster, shadow``): a point that casts a shadow
  and the point its shadow falls on, in that photo, line up with that photo's sun:
  unit(caster - shadow) minus the unit vector toward the sun in the project frame. It measures the photo's sun.
- ``sun_ephemeris`` (factor, 2 rows, degrees; nodes ``sun, geo, clock``): the photo's sun is where the almanac
  puts it (``sun.position``) at the project's place and the photo's stated time (``measurement["when"]``, ISO 8601
  with its offset) plus the photo's own ``clock`` node (a camera clock is often off by minutes, or by an hour of
  daylight saving time: give each photo its own clock, with a ``clock_prior`` of that width). The azimuth row is
  scaled by the cosine of the elevation, so both rows are angles on the sky.
- ``camera_geo`` (factor, 3 rows, metres; nodes ``camera, heading, geo``): a camera's place stated on the earth
  (``{"lat", "lon", "h"}``, degrees and metres above the project's z = 0) is where its centre is. A phone's GPS, a
  map pin on a photo's page, a named viewpoint. Such pins are often the object's place, not the camera's: use a
  Huber kernel, and the residual shows which.
- ``camera_height`` (factor, 1 row, metres; node ``camera``): how high the camera stood, in project z (a deck's
  published height, a riverbank, a person in the street). Crown corners alone barely fix a telephoto camera's
  height: it trades against the tilt. Default kind ``prior``.

The project's ``geo`` node is the latitude and longitude of the project's origin; ``heading`` is the compass
bearing of its +Y. A place on the earth is turned into the project frame through WGS84 (geodetic to ECEF to local
east-north-up at the origin, then turned by the heading), so the earth's curvature is in (2 m of drop at 5 km).

``photo_geo`` and ``photo_sun`` read a solution back: each camera's latitude, longitude and height with a 3x3
covariance (east, north, up metres), from the joint covariance of the camera, the heading and the origin; each
photo's sun with its 2x2 covariance.
"""

from __future__ import annotations

import numpy as np

from tools.factorgraph import graph as g
from tools.factorgraph import sun

_A = 6378137.0                    # WGS84 semi-major axis, metres
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)


def ecef(lat: float, lon: float, h: float) -> np.ndarray:
    """WGS84 geodetic (degrees, metres above the ellipsoid) to earth-centred earth-fixed metres."""
    p, l = np.radians(lat), np.radians(lon)
    n = _A / np.sqrt(1.0 - _E2 * np.sin(p) ** 2)
    return np.array([(n + h) * np.cos(p) * np.cos(l), (n + h) * np.cos(p) * np.sin(l), (n * (1 - _E2) + h) * np.sin(p)])


def _enu_basis(lat0: float, lon0: float) -> np.ndarray:
    """Rows: east, north, up at (lat0, lon0), in ECEF."""
    p, l = np.radians(lat0), np.radians(lon0)
    return np.array([[-np.sin(l), np.cos(l), 0.0],
                     [-np.sin(p) * np.cos(l), -np.sin(p) * np.sin(l), np.cos(p)],
                     [np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)]])


def to_project(lat: float, lon: float, h: float, origin, heading: float) -> np.ndarray:
    """A place on the earth in the project frame: origin ``(lat0, lon0)`` at z = 0, +Y at compass ``heading``."""
    lat0, lon0 = float(origin[0]), float(origin[1])
    e, n, u = _enu_basis(lat0, lon0) @ (ecef(lat, lon, h) - ecef(lat0, lon0, 0.0))
    s, c = np.sin(np.radians(heading)), np.cos(np.radians(heading))
    return np.array([e * c - n * s, e * s + n * c, u])


def from_project(p, origin, heading: float) -> tuple[float, float, float]:
    """The inverse of ``to_project``: ``(lat, lon, h)`` of a project point."""
    lat0, lon0 = float(origin[0]), float(origin[1])
    s, c = np.sin(np.radians(heading)), np.cos(np.radians(heading))
    x, y, z = (float(v) for v in p)
    enu = np.array([x * c + y * s, -x * s + y * c, z])
    X = ecef(lat0, lon0, 0.0) + _enu_basis(lat0, lon0).T @ enu
    lon = np.arctan2(X[1], X[0])
    r = np.hypot(X[0], X[1])
    lat = np.arctan2(X[2], r * (1 - _E2))
    for _ in range(6):
        n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
        h = r / np.cos(lat) - n
        lat = np.arctan2(X[2], r * (1 - _E2 * n / (n + h)))
    n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
    return float(np.degrees(lat)), float(np.degrees(lon)), float(r / np.cos(lat) - n)


def _numeric(fn, x, step):
    x = np.atleast_1d(np.asarray(x, float))
    cols = []
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = step
        cols.append((fn(x + d) - fn(x - d)) / (2 * step))
    return np.stack(cols, axis=1)


# -- sun_direction ------------------------------------------------------------------------------------------------

def sun_direction_residual(heading: float, az_el, caster, shadow) -> np.ndarray:
    d = np.asarray(caster, float) - np.asarray(shadow, float)
    return d / max(float(np.linalg.norm(d)), 1e-12) - sun.toward_sun(float(az_el[0]), float(az_el[1]), float(heading))


def _sun_direction_fn(f):
    def fn(vals, with_jac):
        psi, ae = float(vals[0][0]), np.asarray(vals[1], float)
        P, Q = np.asarray(vals[2], float), np.asarray(vals[3], float)
        r = sun_direction_residual(psi, ae, P, Q)
        if not with_jac:
            return r, None
        d = P - Q
        n = max(float(np.linalg.norm(d)), 1e-12)
        u = d / n
        Ju = (np.eye(3) - np.outer(u, u)) / n
        jh = _numeric(lambda h: sun_direction_residual(h[0], ae, P, Q), [psi], 1e-4)
        js = _numeric(lambda a: sun_direction_residual(psi, a, P, Q), ae, 1e-4)
        return r, [jh, js, Ju, -Ju]
    return fn


# -- sun_ephemeris ------------------------------------------------------------------------------------------------

def sun_ephemeris_residual(az_el, geo, clock: float, when: str) -> np.ndarray:
    az, el = sun.position(float(geo[0]), float(geo[1]), when, float(clock))
    daz = (float(az_el[0]) - az + 180.0) % 360.0 - 180.0
    return np.array([daz * np.cos(np.radians(el)), float(az_el[1]) - el])


def _sun_ephemeris_fn(f):
    when = f.measurement["when"]
    sun.parse_time(when)

    def fn(vals, with_jac):
        ae, geo, clk = np.asarray(vals[0], float), np.asarray(vals[1], float), float(vals[2][0])
        r = sun_ephemeris_residual(ae, geo, clk, when)
        if not with_jac:
            return r, None
        return r, [_numeric(lambda a: sun_ephemeris_residual(a, geo, clk, when), ae, 1e-4),
                   _numeric(lambda q: sun_ephemeris_residual(ae, q, clk, when), geo, 1e-5),
                   _numeric(lambda c: sun_ephemeris_residual(ae, geo, c[0], when), [clk], 1.0)]
    return fn


# -- camera_geo ---------------------------------------------------------------------------------------------------

def _camera_geo_fn(f):
    m = f.measurement
    lat, lon, h = float(m["lat"]), float(m["lon"]), float(m.get("h", 0.0))

    def fix(psi, geo):
        return to_project(lat, lon, h, geo, psi)

    def fn(vals, with_jac):
        (R, t), psi, geo = vals[0], float(vals[1][0]), np.asarray(vals[2], float)
        r = np.asarray(t, float) - fix(psi, geo)
        if not with_jac:
            return r, None
        jh = -_numeric(lambda q: fix(q[0], geo), [psi], 1e-5)
        jg = -_numeric(lambda q: fix(psi, q), geo, 1e-7)
        return r, [np.hstack([np.zeros((3, 3)), R]), jh, jg]
    return fn


# -- camera_height ------------------------------------------------------------------------------------------------

def _camera_height_fn(f):
    z0 = float(f.measurement)

    def fn(vals, with_jac):
        R, t = vals[0]
        e = np.array([float(t[2]) - z0])
        return e, ([np.hstack([np.zeros((1, 3)), np.asarray(R)[2:3, :]])] if with_jac else None)   # t + R v
    return fn


g.register_node_type("sun", 2)
g.register_factor_type("sun_direction", _sun_direction_fn, 3)
g.register_factor_type("sun_ephemeris", _sun_ephemeris_fn, 2)
g.register_factor_type("camera_geo", _camera_geo_fn, 3)
g.register_factor_type("camera_height", _camera_height_fn, 1, default_kind="prior")


# -- reading a solution back -------------------------------------------------------------------------------------

def _joint(sol: g.Solution, ids: list) -> np.ndarray:
    if sol.joint is None:
        raise ValueError(f"no covariance: {sol.settings.get('covarianceWhyNot', 'the gauge is not fixed')}")
    idx = np.concatenate([np.arange(*sol.offsets[i]) for i in ids])
    return sol.joint[np.ix_(idx, idx)]


def photo_geo(sol: g.Solution, camera: str, heading: str = "heading", geo: str = "geo") -> dict:
    """A camera's place on the earth: ``lat``, ``lon`` (degrees), ``h`` (metres above the project's z = 0) and
    ``covariance`` (3x3, east, north, up metres), from the joint covariance of the camera's centre, the heading
    and the origin. ``sigmaM``: the square roots of its diagonal."""
    R, c = sol.estimates[camera]["R"], np.asarray(sol.estimates[camera]["c"], float)
    psi, o = float(sol.estimates[heading]["v"][0]), np.asarray(sol.estimates[geo]["v"], float)
    lat, lon, h = from_project(c, o, psi)
    C = _joint(sol, [camera, heading, geo])           # tangent: camera [w, v] (v in its frame), heading, lat, lon

    def enu(x):
        cc = c + R @ x[3:6]
        la, lo, hh = from_project(cc, [o[0] + x[7], o[1] + x[8]], psi + x[6])
        # metres on the earth at the camera, in east, north, up
        dlon = (lo - lon + 180.0) % 360.0 - 180.0     # across the antimeridian too
        return np.array([np.radians(dlon) * 6378137.0 * np.cos(np.radians(lat)),
                         np.radians(la - lat) * 6378137.0, hh - h])
    J = _numeric(enu, np.zeros(9), 1e-6)
    Cg = J @ C @ J.T
    return {"lat": lat, "lon": lon, "h": h, "covariance": Cg.tolist(),
            "sigmaM": [float(np.sqrt(max(v, 0.0))) for v in np.diag(Cg)]}


def photo_sun(sol: g.Solution, node: str) -> dict:
    """A photo's sun: ``azimuth``, ``elevation`` (degrees) and their 2x2 covariance (degrees squared)."""
    v = np.asarray(sol.estimates[node]["v"], float)
    C = np.asarray(sol.covariance[node]) if node in sol.covariance else None
    out = {"azimuth": float(v[0] % 360.0), "elevation": float(v[1])}
    if C is not None:
        out["covariance"] = C.tolist()
        out["sigmaDeg"] = [float(np.sqrt(max(x, 0.0))) for x in np.diag(C)]
    return out
