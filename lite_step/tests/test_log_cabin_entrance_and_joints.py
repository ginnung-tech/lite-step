"""The log cabin can be walked into, and its moss chinking is green.

Found by walking ``examples/05_log_cabin.py`` with a person-sized body (risers up to
250 mm): the door sill stood 420 mm above the ground with nothing in front of it.

The logs are production's: round, stacked by rotation and order to close the gaps, with
50 mm of green moss in each joint. No scribing: an earlier one pulled each log's underside
down onto the log below and left a keel under the logs (jagged joints, teardrop log ends).

What is pinned, on the example's own tree (four logs per wall, a fixed seed):

- a stoop stands in front of the door: its landing is level with the door sill and
  against the wall, and no rise from the ground up to the sill is above 250 mm;
- every log is its own round shape: each vertex on its oval, bark and knobs about its
  bowed centreline, nothing pulled down or cut away;
- the chinking is green.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLE = _REPO / "examples" / "05_log_cabin.py"
MAX_RISER = 250.0

_CHILD = r"""
import json, sys
path = sys.argv[1]
source = open(path, encoding="utf-8").read()
for old, new in (
    ("RANDOM_SEED = int(time.time())", "RANDOM_SEED = 20261204"),
    ('NUM_LOGS_PER_WALL = param(7, "", "Logs per wall")', 'NUM_LOGS_PER_WALL = param(4, "", "Logs per wall")'),
):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
# Record what every log is built from, to check its vertices against its own shape.
_RECORD = '''
_log_inputs = {}
_build_log_mesh_unrecorded = build_log_mesh
def build_log_mesh(*args, **kwargs):
    import inspect
    bound = inspect.signature(_build_log_mesh_unrecorded).bind(*args, **kwargs)
    bound.apply_defaults()
    mesh = _build_log_mesh_unrecorded(*args, **kwargs)
    _log_inputs[mesh.name] = dict(bound.arguments)
    return mesh
'''
_AT = "\nresult = generate_project()\n"
assert source.count(_AT) == 1
source = source.replace(_AT, _RECORD + _AT)
scope = {"__name__": "log_cabin_entrance", "__file__": path}
exec(compile(source, path, "exec"), scope)
out = {"meshes": {}, "boxes": [], "const": {}}
for k in ("SLAB_HEIGHT", "WALL_Z_RAISE", "CABIN_LENGTH", "CABIN_WIDTH", "NUM_X_STATIONS",
          "NUM_THETA_SEGS", "MOSS_WIDTH", "MOSS_COLOR", "FRAME_PROFILE", "DOOR_ALONG",
          "DOOR_WIDTH", "LOG_LEN_LONG"):
    # (the door's numbers as the example states them, for a version that did not name them)
    v = scope.get(k, {"FRAME_PROFILE": (45, 120), "DOOR_ALONG": 1200, "DOOR_WIDTH": 1000}.get(k))
    out["const"][k] = list(v) if isinstance(v, tuple) else (v if isinstance(v, str) else float(v))
seen = set()
def walk(node, owner):
    if id(node) in seen:
        return
    seen.add(id(node))
    kind = type(node).__name__
    if kind == "Mesh":
        out["meshes"][node.name] = {"v": [(p.x, p.y, p.z) for p in node.vertices], "color": node.color,
                                    "key": getattr(node.material, "key", None)}
    if kind == "Box" and owner == "door_stoop":
        out["boxes"].append({"name": node.name, "start": [node.start.x, node.start.y, node.start.z],
                             "end": [node.end.x, node.end.y, node.end.z]})
    name = getattr(node, "name", None)
    for holder in ("sites", "storeys", "_elements", "elements"):
        for child in getattr(node, holder, None) or []:
            walk(child, name if kind == "Element" else owner)
walk(scope["result"], None)
# Each log's ring vertices against the log's own round shape: log_raw_radius (oval, bark,
# knobs) about its bowed centreline, as stacked. The largest miss per log, in mm.
import math
import numpy as np
out["off_shape"] = {}
for name, a in scope["_log_inputs"].items():
    log, mesh = a["log"], out["meshes"][name]
    n, k = scope["NUM_X_STATIONS"], scope["NUM_THETA_SEGS"]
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
            got = mesh["v"][i * k + t]
            worst = max(worst, max(abs(g - w) for g, w in zip(got, want)))
    out["off_shape"][name] = worst
out["ground_at_stoop"] = [[b["name"], scope["CLEARING"].height_at(
    x=(b["start"][0] + b["end"][0]) / 2.0, y=min(b["start"][1], b["end"][1]))] for b in out["boxes"]]
print("CABIN=" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def cabin() -> dict:
    done = subprocess.run([sys.executable, "-c", _CHILD, str(_EXAMPLE)], cwd=_REPO,
                          capture_output=True, text=True, timeout=600,
                          env={**os.environ, "PYTHONPATH": str(_REPO)})
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(line for line in done.stdout.splitlines() if line.startswith("CABIN="))
    return json.loads(line[len("CABIN="):])


def test_a_stoop_takes_a_walker_from_the_ground_up_to_the_door_sill(cabin):
    c = cabin["const"]
    boxes = {b["name"]: b for b in cabin["boxes"]}
    assert "landing" in boxes, "no stoop in front of the door"
    sill_z = c["SLAB_HEIGHT"] + c["FRAME_PROFILE"][1]
    landing = boxes["landing"]
    top = max(landing["start"][2], landing["end"][2])
    assert abs(top - sill_z) <= 10.0, (top, sill_z)

    # The landing spans the door and stands against the south wall's outer face.
    door_x0 = -c["LOG_LEN_LONG"] / 2.0 + c["DOOR_ALONG"]
    lx = sorted((landing["start"][0], landing["end"][0]))
    assert lx[0] <= door_x0 and lx[1] >= door_x0 + c["DOOR_WIDTH"], lx
    # Against the wall: the logs' outer face over the landing, below the sill, is within a
    # step-over of its inner edge, and no log pokes into it.
    inner_edge = max(landing["start"][1], landing["end"][1])
    near = [v for name, m in cabin["meshes"].items() if name.startswith("south_tier_")
            for v in m["v"] if lx[0] <= v[0] <= lx[1] and v[2] <= top]
    wall_face = min(v[1] for v in near)
    assert 0.0 <= wall_face - inner_edge <= 100.0, (wall_face, inner_edge)

    # Every rise, ground -> each tread -> the sill, is one a walker takes.
    ground = min(z for _, z in cabin["ground_at_stoop"])
    tops = sorted(max(b["start"][2], b["end"][2]) for b in cabin["boxes"])
    levels = [ground] + tops + [sill_z]
    rises = [b - a for a, b in zip(levels, levels[1:])]
    assert all(r <= MAX_RISER for r in rises), rises



def test_the_chinking_is_green(cabin):
    c = cabin["const"]
    r, g, b = (int(c["MOSS_COLOR"][i:i + 2], 16) for i in (1, 3, 5))
    assert g > r and g > b, f"the moss chinking is green: {c['MOSS_COLOR']}"
    assert any(n.startswith("moss_") for n in cabin["meshes"]), "no moss in the cabin"


def test_every_log_is_its_own_round_shape_with_no_keel_under_it(cabin):
    """Every vertex of every log lies on the log's own shape (oval, bark and knobs about its
    bowed centreline), to the millimetre the mesh is rounded to. A scribe that pulls the
    underside down onto the log below (a keel), or a groove cut into it, moves vertices off it."""
    assert len(cabin["off_shape"]) == 16, sorted(cabin["off_shape"])
    off = {name: round(v, 2) for name, v in cabin["off_shape"].items() if v > 1.0}
    assert not off, off
