"""The log cabin's logs are Timber_Log_Pine and state their own cambered axis.

A log in ``examples/05_log_cabin.py`` is a freeform ``Mesh``: the compiler cannot
read an axis from it, so without a stated one its texture would lie in the world
frame. Each log states its centreline with ``Lay(path_mm=...)`` and the grain
follows it (``test_surfaces`` holds the mapping round a bend).

What is pinned here, on the example's own tree (three logs per wall, as in
``test_log_cabin_names``): every log carries the log material and a path that
runs from one end of the log to the other through the middle of each of its
rings, so a log that bows bends its grain with it.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLE = _REPO / "examples" / "05_log_cabin.py"

#: Runs in a child process: builds the example's tree and prints, for every log,
#: its material, its stated path and how far each path point is from the centre
#: of the nearest ring of the log's own vertices.
_CHILD = r"""
import json, math, sys
path = sys.argv[1]
source = open(path, encoding="utf-8").read()
for old, new in (
    ("RANDOM_SEED = int(time.time())", "RANDOM_SEED = 20261204"),
    ('NUM_LOGS_PER_WALL = param(7, "", "Logs per wall")', 'NUM_LOGS_PER_WALL = param(3, "", "Logs per wall")'),
):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
scope = {"__name__": "log_cabin_grain", "__file__": path}
exec(compile(source, path, "exec"), scope)
rings_of = scope["NUM_X_STATIONS"]
per_ring = scope["NUM_THETA_SEGS"]

logs = []
seen = set()
def walk(node):
    if id(node) in seen:
        return
    seen.add(id(node))
    if type(node).__name__ == "Mesh" and "_tier_" in (node.name or "") and not node.name.startswith("moss"):
        pts = [(p.x, p.y, p.z) for p in node.vertices[: rings_of * per_ring]]
        centres = [tuple(sum(c[i] for c in pts[r * per_ring:(r + 1) * per_ring]) / per_ring for i in range(3))
                   for r in range(rings_of)]
        material = node.material
        stated = list(material.lay.path_mm) if material is not None and material.lay is not None \
            and not isinstance(material.lay, str) and material.lay.path_mm else None
        off = [min(math.dist(p, c) for c in centres) for p in stated] if stated else None
        logs.append({"name": node.name, "key": getattr(material, "key", material),
                     "path": stated, "off": off, "ends": [centres[0], centres[-1]]})
    for holder in ("sites", "storeys", "_elements", "elements"):
        for child in getattr(node, holder, None) or []:
            walk(child)

walk(scope["result"])
print("LOGS=" + json.dumps(logs))
"""


def _logs() -> list[dict]:
    done = subprocess.run([sys.executable, "-c", _CHILD, str(_EXAMPLE)], cwd=_REPO,
                          capture_output=True, text=True, timeout=600,
                          env={**__import__("os").environ, "PYTHONPATH": str(_REPO)})
    assert done.returncode == 0, done.stderr[-4000:]
    line = next(line for line in done.stdout.splitlines() if line.startswith("LOGS="))
    return json.loads(line[len("LOGS="):])


def test_every_cabin_log_is_log_pine_laid_along_its_own_bowed_centreline():
    logs = _logs()
    names = sorted(log["name"] for log in logs)
    assert len(names) == len(set(names)) == 12, names                 # four walls of three logs
    for log in logs:
        assert log["key"] == "Timber_Log_Pine", log["name"]
        path = log["path"]
        assert path is not None and len(path) == 11, log["name"]
        # every point of the stated axis is in the middle of the log: a ring's
        # radius is 155 to 195 mm, and a ring's vertex centroid sits up to a few
        # centimetres off the camber line where a knob bulges one side of it
        assert max(log["off"]) < 40.0, (log["name"], log["off"])
        # it runs end to end: the first and last points are the end rings' centres
        for point, centre in zip((path[0], path[-1]), log["ends"]):
            assert max(abs(a - b) for a, b in zip(point, centre)) < 25.0, log["name"]
        # and it bows: the camber puts some point off the straight line between the ends
        a, b = path[0], path[-1]
        chord = [b[i] - a[i] for i in range(3)]
        length = sum(c * c for c in chord) ** 0.5

        def off_chord(p):
            d = [p[i] - a[i] for i in range(3)]
            t = sum(d[i] * chord[i] for i in range(3)) / length
            return max(0.0, sum(x * x for x in d) - t * t) ** 0.5

        assert max(off_chord(p) for p in path) > 5.0, log["name"]
