"""The log cabin can be walked into, and its log courses meet.

Found by walking ``examples/05_log_cabin.py`` with a person-sized body (risers up to
250 mm) and by looking at it:

- the door sill stood 420 mm above the ground with nothing in front of it;
- every joint between two courses showed a strip of the green moss chinking, because
  round logs stacked on their two highest points touch only there (the gap at the
  wall's centreline was up to 140 mm), and under each gable wall the half-log the gable
  starts up by was a 175 mm band of moss.

What is pinned, on the example's own tree (four logs per wall, a fixed seed):

- a stoop stands in front of the door: its landing is level with the door sill and
  against the wall, and no rise from the ground up to the sill is above 250 mm;
- over the chinking's width, every log's underside is down on what it lies on (the log
  below, the slab or the gable's sill), so no gap shows between courses;
- the chinking is not green, and the gable walls start on a timber sill.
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


def _rings(mesh: dict, c: dict) -> np.ndarray:
    n, k = int(c["NUM_X_STATIONS"]), int(c["NUM_THETA_SEGS"])
    return np.array(mesh["v"][: n * k], dtype=float).reshape(n, k, 3)


def _walls(c: dict):
    """(prefix, along-axis index, across-axis index, wall centreline across)."""
    hx, hy = c["CABIN_LENGTH"] / 2.0, c["CABIN_WIDTH"] / 2.0
    return [("south", 0, 1, -hy), ("north", 0, 1, hy), ("west", 1, 0, -hx), ("east", 1, 0, hx)]


def _surface(ring: np.ndarray, across: int, centre: float, upper: bool, ys: np.ndarray) -> np.ndarray:
    """The ring's top (``upper``) or underside, at offsets ``ys`` from the wall centreline."""
    zc = ring[:, 2].mean()
    pts = ring[(ring[:, 2] > zc) if upper else (ring[:, 2] < zc)]
    order = np.argsort(pts[:, across])
    return np.interp(ys, pts[order, across] - centre, pts[order, 2], left=np.nan, right=np.nan)


def test_every_log_lies_down_on_what_is_below_it_across_the_chinking(cabin):
    c = cabin["const"]
    ys = np.linspace(-c["MOSS_WIDTH"] / 2.0, c["MOSS_WIDTH"] / 2.0, 11)
    worst = {}
    for prefix, _along, across, centre in _walls(c):
        tiers = sorted((n for n in cabin["meshes"] if n.startswith(f"{prefix}_tier_")),
                       key=lambda n: int(n.rsplit("_", 1)[1]))
        assert len(tiers) == 4, tiers
        base = c["SLAB_HEIGHT"] + (0.0 if across == 1 else c["WALL_Z_RAISE"])
        below = None
        for name in tiers:
            rings = _rings(cabin["meshes"][name], c)
            for i, ring in enumerate(rings):
                under = _surface(ring, across, centre, False, ys)
                support = (np.full_like(ys, base) if below is None
                           else _surface(below[i], across, centre, True, ys))
                gap = np.nanmax(under - support)
                worst[(name, i)] = gap
            below = rings
    bad = {k: round(v, 1) for k, v in worst.items() if v > 1.0}
    assert not bad, f"{len(bad)} stations show a gap under a log, e.g. {sorted(bad.items(), key=lambda kv: -kv[1])[:5]}"


def test_the_chinking_is_green_and_the_gables_start_on_a_sill(cabin):
    c = cabin["const"]
    r, g, b = (int(c["MOSS_COLOR"][i:i + 2], 16) for i in (1, 3, 5))
    assert g > r and g > b, f"the moss chinking is green: {c['MOSS_COLOR']}"
    for prefix in ("west", "east"):
        sill = cabin["meshes"].get(f"{prefix}_sill")
        assert sill is not None, f"the {prefix} gable wall has no sill"
        zs = [v[2] for v in sill["v"]]
        assert min(zs) == pytest.approx(c["SLAB_HEIGHT"], abs=1)
        assert max(zs) == pytest.approx(c["SLAB_HEIGHT"] + c["WALL_Z_RAISE"], abs=1)
        assert sill["key"] == "Timber_Log_Pine"
