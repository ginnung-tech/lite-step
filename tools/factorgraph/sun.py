"""Where the sun stands for a place and a time, and which way it points in a project frame.

The scene renders its sun from this, and the factor graph's ``sun_shadow`` factor reads the same function, so the
two can never disagree on a convention. The formula is the Astronomical Almanac's low-precision one (about 0.01 deg
in direction, 1950 to 2050); there is no refraction: it is the geometric direction the light travels, which is
what a shadow follows.

Conventions: azimuth is the compass bearing of the sun, degrees clockwise from north; elevation is degrees above
the horizon. A project frame is right-handed, Z up, and its heading ``psi`` is the compass bearing of its +Y axis
(its +X is at ``psi + 90``).
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np


def parse_time(when: str | datetime) -> datetime:
    """An ISO 8601 time with its offset (``2026-06-21T15:00:00+02:00``); a time without one is refused, because
    the hour alone does not say where the sun was."""
    t = datetime.fromisoformat(when) if isinstance(when, str) else when
    if t.tzinfo is None:
        raise ValueError(f"time {when!r} has no UTC offset")
    return t


def position(latitude: float, longitude: float, when: str | datetime, seconds: float = 0.0) -> tuple[float, float]:
    """``(azimuth, elevation)`` in degrees of the sun seen from ``latitude``, ``longitude`` (degrees, east and
    north positive) at ``when`` plus ``seconds``."""
    t = parse_time(when).astimezone(timezone.utc)
    n = (t.timestamp() + seconds) / 86400.0 + 2440587.5 - 2451545.0       # days since J2000.0
    L = np.radians((280.460 + 0.9856474 * n) % 360.0)                     # mean longitude
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)                     # mean anomaly
    lam = L + np.radians(1.915 * np.sin(g) + 0.020 * np.sin(2 * g))      # ecliptic longitude
    eps = np.radians(23.439 - 0.0000004 * n)
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    gmst_h = (18.697374558 + 24.06570982441908 * n) % 24.0
    H = np.radians(gmst_h * 15.0 + longitude) - ra                       # local hour angle
    phi = np.radians(latitude)
    el = np.arcsin(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(H))
    az = np.arctan2(np.sin(H), np.cos(H) * np.sin(phi) - np.tan(dec) * np.cos(phi)) + np.pi  # from north
    return float(np.degrees(az) % 360.0), float(np.degrees(el))


def toward_sun(azimuth: float, elevation: float, heading: float = 0.0) -> np.ndarray:
    """The unit vector toward the sun in a project frame whose +Y is at compass bearing ``heading`` (degrees)."""
    a, e = np.radians(azimuth - heading), np.radians(elevation)
    return np.array([np.sin(a) * np.cos(e), np.cos(a) * np.cos(e), np.sin(e)])


def godot_light(azimuth: float, elevation: float, heading: float = 0.0) -> dict:
    """A Godot DirectionalLight3D's ``rotation_degrees`` (pitch, yaw; YXZ order) that shines away from the sun:
    the light travels along its -Z, which is ``-toward_sun`` in Godot's axes (project X, Z, -Y)."""
    if elevation <= 0:
        raise ValueError(f"the sun is below the horizon (elevation {elevation:.2f} deg)")
    return {"pitch": -elevation, "yaw": (180.0 - (azimuth - heading)) % 360.0}


# -- the sun as spherical astronomy writes it: latitude, declination, hour angle (spec "Sun and time") ------------

def _almanac(when: str | datetime, seconds: float = 0.0) -> tuple[float, float, float]:
    """``(days since J2000.0, declination deg, equation of time deg)`` at ``when`` plus ``seconds``."""
    t = parse_time(when).astimezone(timezone.utc)
    n = (t.timestamp() + seconds) / 86400.0 + 2440587.5 - 2451545.0
    Ld = (280.460 + 0.9856474 * n) % 360.0
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = np.radians(Ld + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    eps = np.radians(23.439 - 0.0000004 * n)
    ra = np.degrees(np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam)))
    dec = np.degrees(np.arcsin(np.sin(eps) * np.sin(lam)))
    eot = (Ld - ra + 180.0) % 360.0 - 180.0
    return float(n), float(dec), float(eot)


def declination(date: str) -> float:
    """The sun's declination in degrees on ``date`` (``YYYY-MM-DD``, at noon UTC)."""
    return _almanac(f"{date}T12:00:00+00:00")[1]


def equation_of_time(when: str | datetime, seconds: float = 0.0) -> float:
    """Apparent less mean solar time, in minutes."""
    return 4.0 * _almanac(when, seconds)[2]


def hour_angle(longitude: float, when: str | datetime, seconds: float = 0.0) -> float:
    """The local hour angle in degrees (0 at solar noon, west positive) of a clock reading ``when`` that is
    ``seconds`` slow: h = 15 (UTC - 12) + longitude + 0.25 E. The same angle ``position`` uses."""
    t = parse_time(when).astimezone(timezone.utc).timestamp() + seconds
    utc_h = (t / 3600.0) % 24.0
    h = 15.0 * (utc_h - 12.0) + longitude + 0.25 * equation_of_time(when, seconds)
    return (h + 180.0) % 360.0 - 180.0


def angles(latitude: float, declination_deg: float, hour_angle_deg: float) -> tuple[float, float]:
    """``(azimuth, elevation)`` in degrees of the sun at latitude, declination and hour angle (no longitude, time
    zone or date): sin(el) = sin phi sin delta + cos phi cos delta cos h."""
    phi, dec, H = np.radians(latitude), np.radians(declination_deg), np.radians(hour_angle_deg)
    el = np.arcsin(np.clip(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(H), -1.0, 1.0))
    az = np.arctan2(np.sin(H), np.cos(H) * np.sin(phi) - np.tan(dec) * np.cos(phi)) + np.pi
    return float(np.degrees(az) % 360.0), float(np.degrees(el))


def dates_for(declination_deg: float, year: int) -> list[str]:
    """The dates in ``year`` whose noon declination is nearest ``declination_deg``: two (the spring and autumn
    pair, or either side of a solstice), one at a solstice."""
    from datetime import date, timedelta

    days = [date(year, 1, 1) + timedelta(d) for d in range(366 if year % 4 == 0 else 365)]
    dec = np.array([declination(d.isoformat()) for d in days])
    diff = dec - declination_deg
    out = []
    for i in range(len(days) - 1):        # where the declination crosses the value, the nearer of the two days
        if diff[i] == 0 or diff[i] * diff[i + 1] < 0:
            out.append(days[i if abs(diff[i]) <= abs(diff[i + 1]) else i + 1].isoformat())
    if not out:
        out.append(days[int(np.argmin(np.abs(diff)))].isoformat())
    return out
