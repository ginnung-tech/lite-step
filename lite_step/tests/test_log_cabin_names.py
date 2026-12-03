"""The log cabin's element names are the same on every compile.

``examples/05_log_cabin.py`` generates a stock of logs from the clock and lets a
solver decide which log goes on which tier, so the stock and the stacking order
differ from one compile to the next. A log's name used to end in its index in
that stock (``south_tier_3_id_0`` one day, ``south_tier_3_id_6`` another), so a
saved view, an issue or a simulation that named a log went stale on the next
compile.

What is pinned here: two builds of the example's tree, in separate processes
with different hash seeds and different stocks of logs, name every element the
same. The builds use three logs per wall instead of seven, which keeps the
solver and the naming code as they are and the test to seconds.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLE = _REPO / "examples" / "05_log_cabin.py"

#: Runs in a child process: builds the example's tree from a given stock of
#: logs and prints the name of every element in it, in tree order.
_CHILD = r"""
import json, sys
path, seed = sys.argv[1], sys.argv[2]
source = open(path, encoding="utf-8").read()
for old, new in (
    ("RANDOM_SEED = int(time.time())", "RANDOM_SEED = " + seed),
    ('NUM_LOGS_PER_WALL = param(7, "", "Logs per wall")', 'NUM_LOGS_PER_WALL = param(3, "", "Logs per wall")'),
):
    assert source.count(old) == 1, old
    source = source.replace(old, new)
scope = {"__name__": "log_cabin_names", "__file__": path}
exec(compile(source, path, "exec"), scope)

names = []

def walk(node):
    names.append([type(node).__name__, getattr(node, "name", None)])
    for holder in ("sites", "storeys", "_elements"):
        for child in getattr(node, holder, None) or []:
            walk(child)
    if type(node).__name__ == "Storey":
        for child in node.elements:
            walk(child)

walk(scope["result"])
print("NAMES=" + json.dumps(names))
"""


def _names(hash_seed: str, log_seed: str) -> list[list[str]]:
    env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=str(_REPO), PYTHONIOENCODING="utf-8")
    run = subprocess.run(
        [sys.executable, "-c", _CHILD, str(_EXAMPLE), log_seed],
        capture_output=True, text=True, encoding="utf-8", env=env, cwd=str(_REPO), timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    line = next(ln for ln in run.stdout.splitlines() if ln.startswith("NAMES="))
    return json.loads(line[len("NAMES="):])


@pytest.fixture(scope="module")
def two_builds():
    pytest.importorskip("numpy")
    return _names("1", "20261130"), _names("2", "20261203")


def test_two_builds_from_different_logs_name_every_element_the_same(two_builds):
    first, second = two_builds
    assert first == second


def test_every_wall_names_its_logs_by_tier(two_builds):
    logs = sorted(name for kind, name in two_builds[0] if kind == "Mesh" and re.fullmatch(r"[a-z]+_tier_\d+", name or ""))
    assert logs == sorted(f"{wall}_tier_{tier}" for wall in ("south", "north", "west", "east") for tier in (1, 2, 3))


def test_no_name_carries_the_solvers_choice_of_log(two_builds):
    assert [name for _, name in two_builds[0] if name and "_id_" in name] == []
