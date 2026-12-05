"""The log cabin's logs are notched into each other where they cross.

``examples/05b_log_cabin_log_carve.py`` lays its logs course by course into ONE wall: the two long
logs, then the two gable logs that cross them half a log higher. A log added carves the
logs it lands on, so after the compile no two logs share any volume and every log is
still one piece. Laid wall by wall instead, every gable log would come after every long
log and cut it in two or three at each corner.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("manifold3d")

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLE = _REPO / "examples" / "05b_log_cabin_log_carve.py"

_CHILD = r"""
import json, sys
import numpy as np
from manifold3d import Manifold, Mesh as MMesh
path = sys.argv[1]
source = open(path, encoding="utf-8").read()
for old, new in (
    ("RANDOM_SEED = int(time.time())", "RANDOM_SEED = 20261204"),
    ('NUM_LOGS_PER_WALL = param(7, "", "Logs per wall")', 'NUM_LOGS_PER_WALL = param(4, "", "Logs per wall")'),
):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
scope = {"__name__": "log_cabin_joints", "__file__": path}
exec(compile(source, path, "exec"), scope)

from lite_step.compiler.displacement import apply_displacement
from lite_step.compiler.executor import normalize_project_to_meters


def logs_of(project):
    found, seen = [], set()
    def walk(node, parent):
        if id(node) in seen:
            return
        seen.add(id(node))
        name = getattr(node, "name", None) or ""
        if type(node).__name__ == "Mesh" and "_tier_" in name and not name.startswith("moss"):
            v = np.array([[p.x, p.y, p.z] for p in node.vertices], dtype=np.float32)
            f = np.array(node.faces, dtype=np.uint32)
            found.append((name, parent, Manifold(MMesh(vert_properties=v, tri_verts=f))))
        for holder in ("sites", "storeys", "_elements", "elements"):
            for child in getattr(node, holder, None) or []:
                walk(child, name)
    walk(project, None)
    return found


def shared(logs):
    total = Manifold()
    for _, _, m in logs:
        total = total + m
    return sum(m.volume() for _, _, m in logs) - total.volume()


authored = normalize_project_to_meters(scope["result"])
before = logs_of(authored)
# The joints alone: the door and windows saw logs in two, which is not a joint.
def without_holes(node, seen=set()):
    if id(node) in seen:
        return
    seen.add(id(node))
    if getattr(node, "_voids", None):
        node._voids.clear()
    for holder in ("storeys", "_elements", "elements"):
        for child in getattr(node, holder, None) or []:
            without_holes(child)
without_holes(authored)
out = {"shared_authored_m3": shared(before)}
apply_displacement(authored)
after = logs_of(authored)
out["shared_compiled_m3"] = shared(after)
out["order"] = [[name, parent] for name, parent, _ in after]
out["pieces"] = {name: len([p for p in m.decompose() if p.volume() > 1e-6]) for name, _, m in after}
out["kept"] = {name: m.volume() / b.volume() for (name, _, m), (_, _, b) in zip(after, before)}
print("JOINTS=" + json.dumps(out))
"""


@pytest.fixture(scope="module")
def joints() -> dict:
    done = subprocess.run([sys.executable, "-c", _CHILD, str(_EXAMPLE)], cwd=_REPO,
                          capture_output=True, text=True, timeout=600,
                          env={**os.environ, "PYTHONPATH": str(_REPO)})
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(line for line in done.stdout.splitlines() if line.startswith("JOINTS="))
    return json.loads(line[len("JOINTS="):])


def test_the_logs_are_laid_into_one_wall_course_by_course(joints):
    assert {parent for _, parent in joints["order"]} == {"log_walls"}
    assert [name for name, _ in joints["order"]] == [
        f"{wall}_tier_{tier}" for tier in (1, 2, 3, 4) for wall in ("south", "north", "west", "east")]


def test_no_two_logs_share_volume_once_compiled(joints):
    # As authored the round logs run through each other at every corner...
    assert joints["shared_authored_m3"] > 0.1
    # ...and compiled, each crossing is a notch: less than a cupful left in the whole cabin.
    assert joints["shared_compiled_m3"] < 1e-4


def test_every_log_is_still_one_piece_and_keeps_most_of_its_wood(joints):
    assert {name: n for name, n in joints["pieces"].items() if n != 1} == {}
    assert min(joints["kept"].values()) > 0.85, joints["kept"]
