"""The notched cabin's logs are their own round shape, rounded off whole before they are carved.

``examples/05b_log_cabin_log_carve.py`` forms each log in two steps (see its docstring): the
round log drawn in Python (oval, bark and knobs about a bowed centreline), then lite-step's
``subdivide()`` and ``smooth()`` over the whole log. The carve comes after, at compile.

What is pinned, on the example's own tree (four logs per wall, a fixed seed):

- every round log is its own shape: each vertex on its oval, bark and knobs about its
  bowed centreline, nothing pulled down or cut away (an earlier scribe left a keel);
- the log in the wall is that round log subdivided and smoothed, and nothing else;
- the knobs and the oval are drawn 1.5x as strong as 05's, so smoothing leaves them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLE = _REPO / "examples" / "05b_log_cabin_log_carve.py"

_CHILD = r"""
import json, math, sys
import numpy as np
path = sys.argv[1]
source = open(path, encoding="utf-8").read()
for old, new in (
    ("RANDOM_SEED = int(time.time())", "RANDOM_SEED = 20261204"),
    ('NUM_LOGS_PER_WALL = param(7, "", "Logs per wall")', 'NUM_LOGS_PER_WALL = param(4, "", "Logs per wall")'),
):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
_RECORD = '''
_round, _rounded_as_said, _logs = {}, {}, []
_build_round_log_unrecorded = build_round_log
def build_round_log(*args, **kwargs):
    import inspect
    bound = inspect.signature(_build_round_log_unrecorded).bind(*args, **kwargs)
    bound.apply_defaults()
    mesh = _build_round_log_unrecorded(*args, **kwargs)
    _round[mesh.name] = (dict(bound.arguments), [(p.x, p.y, p.z) for p in mesh.vertices])
    return mesh
_build_log_mesh_unrecorded = build_log_mesh
def build_log_mesh(*args, **kwargs):
    mesh = _build_log_mesh_unrecorded(*args, **kwargs)
    again = round_off(_build_round_log_unrecorded(*args, **kwargs))
    _rounded_as_said[mesh.name] = {
        "same": [(p.x, p.y, p.z) for p in mesh.vertices] == [(p.x, p.y, p.z) for p in again.vertices]
                and list(mesh.faces) == list(again.faces),
        "faces": len(mesh.faces),
    }
    return mesh
'''
_AT = "\nresult = generate_project()\n"
assert source.count(_AT) == 1
source = source.replace(_AT, _RECORD + _AT)
scope = {"__name__": "log_cabin_rounded", "__file__": path}
exec(compile(source, path, "exec"), scope)
n, k = scope["NUM_X_STATIONS"], scope["NUM_THETA_SEGS"]
out = {"rounded_as_said": scope["_rounded_as_said"], "off_shape": {}, "ring_faces": 2 * (n - 1) * k + 2 * k,
       "knob_height": list(scope["KNOB_HEIGHT"]), "ovality": list(scope["OVALITY"])}
# Each round log's ring vertices against its own shape: log_raw_radius about its bowed
# centreline, as stacked. The largest miss per log, in mm.
for name, (a, verts) in scope["_round"].items():
    log = a["log"]
    cos_r, sin_r = math.cos(a["rotation_rad"]), math.sin(a["rotation_rad"])
    worst = 0.0
    for i, x in enumerate(np.linspace(-log["length"] / 2.0, log["length"] / 2.0, n)):
        u = (x + log["length"] / 2.0) / log["length"]
        u_log = (1.0 - u) if a["flip_x"] else u
        dy, dz = scope["log_camber"](log, u_log)
        yc, zc = dy * cos_r - dz * sin_r, dy * sin_r + dz * cos_r + a["z0"] + a["slope_s"] * x
        for t, th in enumerate(np.linspace(0, 2 * math.pi, k, endpoint=False)):
            r = scope["log_raw_radius"](log, u_log, th - a["rotation_rad"])
            py, pz = yc + r * math.cos(th), zc + r * math.sin(th)
            want = (a["origin_x"] + (x if a["axis"] == "X" else py),
                    a["origin_y"] + (py if a["axis"] == "X" else x), a["origin_z"] + pz)
            worst = max(worst, max(abs(g - w) for g, w in zip(verts[i * k + t], want)))
    out["off_shape"][name] = worst
print("CABIN=" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def cabin() -> dict:
    done = subprocess.run([sys.executable, "-c", _CHILD, str(_EXAMPLE)], cwd=_REPO,
                          capture_output=True, text=True, timeout=900,
                          env={**os.environ, "PYTHONPATH": str(_REPO)})
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(line for line in done.stdout.splitlines() if line.startswith("CABIN="))
    return json.loads(line[len("CABIN="):])


def test_every_round_log_is_its_own_shape_with_no_keel_under_it(cabin):
    """Every vertex of every round log lies on the log's own shape, to the millimetre the
    mesh is rounded to. A scribe that pulls the underside down (a keel), or a groove cut
    into it, moves vertices off it."""
    assert len(cabin["off_shape"]) == 16, sorted(cabin["off_shape"])
    off = {name: round(v, 2) for name, v in cabin["off_shape"].items() if v > 1.0}
    assert not off, off


def test_every_log_in_the_wall_is_its_round_log_rounded_off_whole(cabin):
    """What goes into the wall is the round log subdivided (4x the triangles) and smoothed
    as a whole log, and nothing more: no seat, keel or groove added after the rounding."""
    said = cabin["rounded_as_said"]
    assert len(said) == 16, sorted(said)
    assert all(s["same"] for s in said.values()), [n for n, s in said.items() if not s["same"]]
    assert all(s["faces"] == 4 * cabin["ring_faces"] for s in said.values()), \
        {n: s["faces"] for n, s in said.items()}


def test_the_knobs_and_the_oval_are_drawn_strong_enough_to_outlast_the_smoothing(cabin):
    """1.5x 05's knobs (45-75 mm) and oval (0.06-0.11)."""
    assert cabin["knob_height"] == [67.5, 112.5]
    assert cabin["ovality"] == pytest.approx([0.09, 0.165])
